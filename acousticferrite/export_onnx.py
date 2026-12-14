"""
Export AcousticLeakNet-Micro to ONNX and check it against Ferrite's importer.

The check is the point. A graph that exports cleanly from PyTorch can still
contain ops Ferrite has no kernel for, and two of those failures are quiet
rather than loud:

  * ``dilations`` and ``group`` on Conv are not read by importer/onnx.c, so a
    graph using either would run with the attribute ignored rather than being
    rejected.
  * GELU only survives as a single ``Gelu`` node at opset >= 20. Below that
    PyTorch decomposes it into Div/Erf/Add/Mul, and Ferrite has no Erf. The
    export silently produces a graph that fails at load instead of at export.

Both are checked here, before the file is written.

usage:
    python export_onnx.py [--out build/acousticleaknet_micro.onnx]
                          [--signal-length 2000] [--base 16] [--opset 20]
"""

import argparse
import pathlib
import sys
from collections import Counter

import onnx
import torch

import ferrite_ops
from model_micro import AcousticLeakNetMicro

# Below this, torch decomposes nn.GELU into Div/Erf/Add/Mul and Ferrite has no
# Erf kernel. Verified empirically at opsets 13, 17 and 20.
MIN_OPSET_FOR_FUSED_GELU = 20


def strip_identity(graph):
    """Remove Identity nodes by rewiring their consumers.

    ``nn.Dropout`` in eval mode and constant-folding both leave Identity
    nodes behind. They are semantic no-ops, but Ferrite has no Identity
    kernel and would reject the graph, so they are removed here rather than
    by adding a do-nothing kernel to the runtime.

    Rewiring runs in the consumer direction (references to the Identity's
    output become references to its input) except where the Identity feeds a
    graph output, in which case the producer is renamed instead -- otherwise
    the graph would lose its output name.
    """
    graph_outputs = {o.name for o in graph.output}
    removed = 0

    while True:
        node = next((n for n in graph.node if n.op_type == "Identity"), None)
        if node is None:
            break
        src, dst = node.input[0], node.output[0]

        if dst in graph_outputs:
            # Identity terminates the graph: rename whatever produced `src`.
            for other in graph.node:
                other.output[:] = [dst if o == src else o for o in other.output]
                other.input[:] = [dst if i == src else i for i in other.input]
        else:
            for other in graph.node:
                other.input[:] = [src if i == dst else i for i in other.input]

        graph.node.remove(node)
        removed += 1

    # Drop value_info left dangling by the removals.
    live = {i for n in graph.node for i in n.input}
    live |= {o for n in graph.node for o in n.output}
    live |= graph_outputs | {i.name for i in graph.input}
    stale = [v for v in graph.value_info if v.name not in live]
    for v in stale:
        graph.value_info.remove(v)

    return removed


def canonicalize_gemm(graph):
    """Fold ``transB=1`` into the weight initializer.

    ``nn.Linear`` exports as Gemm with the weight stored [out, in] and
    ``transB=1`` asking the runtime to transpose it. Ferrite's Gemm expects
    [in, out] and does not implement the transpose -- importer/onnx.c prints
    "unsupported Gemm transB (mapped to Linear without transpose)" and then
    fails shape inference, because [1,64] x [128,64] does not contract.

    Transposing the initializer and dropping the attribute is exact: the
    models already in tests/ express their linear layers the same way, as
    MatMul against an [in, out] weight.
    """
    inits = {t.name: t for t in graph.initializer}
    fixed = 0

    for node in graph.node:
        if node.op_type != "Gemm":
            continue
        trans_b = next((a for a in node.attribute if a.name == "transB"), None)
        if trans_b is None or trans_b.i == 0:
            continue

        name = node.input[1]
        tensor = inits.get(name)
        if tensor is None:
            raise RuntimeError(
                f"Gemm {node.name!r} has transB=1 but its B input {name!r} is "
                "not an initializer, so it cannot be folded at export time")

        arr = onnx.numpy_helper.to_array(tensor)
        if arr.ndim != 2:
            raise RuntimeError(f"Gemm B {name!r} has rank {arr.ndim}, expected 2")

        transposed = onnx.numpy_helper.from_array(
            arr.T.copy(), name=tensor.name)
        tensor.CopyFrom(transposed)
        node.attribute.remove(trans_b)
        fixed += 1

    return fixed


def export(out_path, signal_length=2000, base=16, opset=20, seed=0,
           residual=False, weights=None):
    if opset < MIN_OPSET_FOR_FUSED_GELU:
        sys.exit(
            f"error: opset {opset} decomposes GELU into Erf, which Ferrite has "
            f"no kernel for. Use opset >= {MIN_OPSET_FOR_FUSED_GELU}.")

    torch.manual_seed(seed)

    if weights:
        ck = torch.load(weights, weights_only=False)
        # The checkpoint owns the geometry: exporting a trained net at the
        # wrong width would load nothing and silently ship noise.
        base = ck.get("base", base)
        signal_length = ck.get("signal_length", signal_length)
        model = AcousticLeakNetMicro(signal_length=signal_length, base=base,
                                     residual=residual)
        model.load_state_dict(ck["model"])
        model.eval()
        print(f"loaded trained weights from {weights} "
              f"(base={base}, window={signal_length}, "
              f"val AUROC {ck.get('val_auroc', float('nan')):.4f})")
    else:
        model = AcousticLeakNetMicro(signal_length=signal_length, base=base,
                                     residual=residual).eval()
        print("NOTE: exporting from random initialisation; pass --weights "
              "to export a trained model")
    dummy = torch.randn(1, 2, signal_length)

    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model, dummy, str(out_path),
        input_names=["signal"], output_names=["raw"],
        opset_version=opset,
        do_constant_folding=True,   # folds BatchNorm into the preceding Conv
        dynamo=False,               # the TorchScript path; shapes stay static
    )

    model_proto = onnx.load(str(out_path))
    graph = model_proto.graph
    n_identity = strip_identity(graph)
    n_gemm = canonicalize_gemm(graph)
    if n_identity or n_gemm:
        onnx.checker.check_model(model_proto)
        onnx.save(model_proto, str(out_path))

    ok, problems = ferrite_ops.check_graph(graph)

    counts = Counter(n.op_type for n in graph.node)
    params = sum(
        int(torch.Size(t.dims).numel()) for t in graph.initializer)

    print(f"wrote {out_path}")
    print(f"  input   signal {[d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]}")
    print(f"  output  raw    {[d.dim_value for d in graph.output[0].type.tensor_type.shape.dim]}")
    print(f"  nodes   {len(graph.node)}  {dict(counts)}"
          + (f"  (stripped {n_identity} Identity)" if n_identity else "")
          + (f"  (folded transB on {n_gemm} Gemm)" if n_gemm else ""))
    print(f"  params  {params:,}  (INT8 {params / 1024:.1f} KB)")

    if ok:
        print("  ferrite importer: every op maps to a kernel")
    else:
        print("  ferrite importer: REJECTED")
        for p in problems:
            print(f"    - {p}")
        sys.exit(1)

    return out_path, counts, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/acousticleaknet_micro.onnx")
    ap.add_argument("--signal-length", type=int, default=2000)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--opset", type=int, default=20)
    ap.add_argument("--weights",
                    help="a checkpoint from train_micro.py; its base and "
                         "window override --base/--signal-length")
    ap.add_argument("--residual", action="store_true",
                    help="emit identity skip connections; Ferrite cannot "
                         "execute these yet (see model_micro docstring)")
    args = ap.parse_args()
    export(args.out, args.signal_length, args.base, args.opset,
           residual=args.residual, weights=args.weights)


if __name__ == "__main__":
    main()
