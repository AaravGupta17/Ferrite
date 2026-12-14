"""
Report the im2col scratch each Conv1d allocates at run time.

Ferrite's FePlan bounds the activation tensors. It does NOT bound this:
ops/conv1d.c:83 calls malloc for a C_in x K x L_out float matrix on every
convolution, from the general heap, outside every arena. On a 2000-sample
window that peaks at 264,000 bytes against a planned activation bound of
49,024 -- the hidden allocation is 5.4x the bounded one.

This matters for the claim Ferrite makes. "The planner computes the exact
peak activation memory ahead of execution" stays true as written, but for a
convolutional model it is not the number that decides whether the model fits.
The MLP the runtime was benchmarked on never exposed this, because MatMul
does not im2col.

usage: python im2col.py [--onnx build/micro_b6.onnx]
"""
import argparse
import onnx


def conv_scratch(graph):
    """Per-Conv im2col bytes, in graph order."""
    shapes = {}
    for vi in list(graph.value_info) + list(graph.input) + list(graph.output):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        shapes[vi.name] = dims
    inits = {t.name: list(t.dims) for t in graph.initializer}

    rows = []
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        w = inits.get(node.input[1])
        if not w or len(w) != 3:
            continue
        c_out, c_in, k = w
        out = shapes.get(node.output[0])
        l_out = out[2] if out and len(out) == 3 else None
        if l_out is None:
            continue
        rows.append((node.name or node.output[0], c_in, k, l_out,
                     c_in * k * l_out * 4))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="build/micro_b6.onnx")
    args = ap.parse_args()

    model = onnx.load(args.onnx)
    model = onnx.shape_inference.infer_shapes(model)
    rows = conv_scratch(model.graph)

    print(f"{'conv':<46} {'C_in':>5} {'K':>3} {'L_out':>6} {'im2col bytes':>13}")
    for name, c_in, k, l_out, b in rows:
        print(f"{name[-46:]:<46} {c_in:>5} {k:>3} {l_out:>6} {b:>13,}")
    peak = max((r[4] for r in rows), default=0)
    print(f"\npeak im2col scratch: {peak:,} bytes ({peak / 1024:.1f} KB)")
    print("allocated with malloc in ops/conv1d.c:83, outside every arena "
          "and outside FePlan.total_activation_bytes")


if __name__ == "__main__":
    main()
