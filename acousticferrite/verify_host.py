"""
Check Ferrite and ONNX Runtime agree on AcousticLeakNet-Micro.

Same protocol as tools/golden_compare.py, narrowed to this model: push the
same seeded float32 windows through both runtimes and compare. Ferrite shares
no code with ONNX Runtime -- its protobuf parser, kernels and planner are all
written from scratch -- so agreement is real evidence that the importer and
the convolution kernels are right, not a tautology.

This matters more than usual here, because the export rewrites the graph
twice (Identity stripping and transB folding). Those rewrites are supposed to
be semantics-preserving; this is what checks that they are.

usage:
    python verify_host.py [--onnx build/micro_b8.onnx]
                          [--run-model build/run_model.exe] [--trials 8]
"""

import argparse
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort


def write_frt1(path, arr):
    """Write a float32 array in run_model's 'FRT1' tensor format."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(b"FRT1")
        f.write(struct.pack("<i", 1))
        f.write(struct.pack("<i", arr.ndim))
        for d in arr.shape:
            f.write(struct.pack("<i", d))
        f.write(arr.tobytes())


def read_frt1(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"FRT1", "bad magic"
        (_version,) = struct.unpack("<i", f.read(4))
        (ndim,) = struct.unpack("<i", f.read(4))
        dims = [struct.unpack("<i", f.read(4))[0] for _ in range(ndim)]
        n = int(np.prod(dims)) if dims else 1
        data = np.frombuffer(f.read(4 * n), dtype=np.float32)
    return data.reshape(dims)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="build/micro_b8.onnx")
    ap.add_argument("--run-model", default="build/run_model.exe")
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--atol", type=float, default=1e-4)
    args = ap.parse_args()

    model = onnx.load(args.onnx)
    in_name = model.graph.input[0].name
    in_shape = [d.dim_value for d in
                model.graph.input[0].type.tensor_type.shape.dim]
    out_shape = [d.dim_value for d in
                 model.graph.output[0].type.tensor_type.shape.dim]

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(0)
    worst = 0.0
    worst_rel = 0.0
    tmp = pathlib.Path(tempfile.mkdtemp())

    print(f"model {args.onnx}   input {in_shape}   output {out_shape}")
    print(f"{'trial':>5}  {'max|diff|':>12}  {'ferrite':>28}  {'onnxruntime':>28}")

    for trial in range(args.trials):
        # Windows scaled like a normalised acoustic frame: zero-mean, unit-ish.
        x = rng.standard_normal(in_shape).astype(np.float32)

        ref = sess.run(None, {in_name: x})[0]

        ib, ob, cfg = tmp / "in.bin", tmp / "out.bin", tmp / "dims.cfg"
        write_frt1(ib, x)
        cfg.write_text(" ".join(str(d) for d in out_shape))
        r = subprocess.run(
            [args.run_model, args.onnx, str(ib), str(ob), str(cfg)],
            capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout)
            print(r.stderr, file=sys.stderr)
            sys.exit(f"run_model failed on trial {trial}")

        got = read_frt1(ob).reshape(ref.shape)
        diff = float(np.max(np.abs(got - ref)))
        scale = max(float(np.max(np.abs(ref))), 1e-9)
        worst = max(worst, diff)
        worst_rel = max(worst_rel, diff / scale)

        fmt = lambda a: "[" + " ".join(f"{v:+.5f}" for v in a.ravel()) + "]"
        print(f"{trial:>5}  {diff:>12.3e}  {fmt(got):>28}  {fmt(ref):>28}")

    print(f"\nworst absolute difference: {worst:.3e}")
    print(f"worst relative difference: {worst_rel:.3e}")

    if worst > args.atol:
        sys.exit(f"FAIL: exceeded atol {args.atol:g}")
    print(f"PASS: Ferrite matches ONNX Runtime within {args.atol:g}")


if __name__ == "__main__":
    main()
