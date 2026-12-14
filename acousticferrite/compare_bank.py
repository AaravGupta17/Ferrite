"""
Run the embedded test bank through ONNX Runtime and Ferrite, and diff the
device against both.

Three runtimes see byte-identical inputs:

  * ONNX Runtime on x86-64        -- the independent reference
  * Ferrite on x86-64             -- same source as the device, different ISA
  * Ferrite on Xtensa LX6         -- captured from the UART as FERRITE_JSON

Host-vs-host checks the kernels against an independent implementation.
Host-vs-device checks that the same C produces the same answers on a
different architecture, with a different FP unit, a different planner
alignment (4 vs 64) and weights read from flash instead of RAM. That second
comparison is the one that would catch an Xtensa-specific bug, and it is not
something a compile gate can do.

usage:
    python compare_bank.py                        # host only
    python compare_bank.py --device device.json   # add the device run
"""

import argparse
import json
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort


def write_frt1(path, arr):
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
        assert f.read(4) == b"FRT1"
        struct.unpack("<i", f.read(4))
        (ndim,) = struct.unpack("<i", f.read(4))
        dims = [struct.unpack("<i", f.read(4))[0] for _ in range(ndim)]
        n = int(np.prod(dims)) if dims else 1
        data = np.frombuffer(f.read(4 * n), dtype=np.float32)
    return data.reshape(dims)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def parse_device(path):
    """Pull the per-window FERRITE_JSON objects out of a captured log."""
    rows, summary = {}, None
    text = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    for m in re.finditer(r"FERRITE_JSON\s+(\{.*?\})\s*$", text, re.M):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if obj.get("summary"):
            summary = obj
        elif "window" in obj:
            rows[obj["window"]] = obj
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="build/micro_trained.onnx")
    ap.add_argument("--bank", default="build/bank_embedded.npy")
    ap.add_argument("--meta", default="build/bank_embedded.json")
    ap.add_argument("--run-model", default="build/run_model.exe")
    ap.add_argument("--device", help="captured UART log with FERRITE_JSON lines")
    ap.add_argument("--out", default="results-bank.json")
    args = ap.parse_args()

    X = np.load(args.bank)
    meta = json.loads(pathlib.Path(args.meta).read_text(encoding="utf-8"))
    model = onnx.load(args.onnx)
    in_name = model.graph.input[0].name
    out_shape = [d.dim_value for d in
                 model.graph.output[0].type.tensor_type.shape.dim]

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    tmp = pathlib.Path(tempfile.mkdtemp())

    dev_rows, dev_summary = ({}, None)
    if args.device:
        dev_rows, dev_summary = parse_device(args.device)

    print(f"{'window':<22} {'truth':>5} {'ORT det':>8} {'Fe det':>8} "
          f"{'dev det':>8} {'|ORT-Fe|':>10} {'|Fe-dev|':>10}")

    records = []
    worst_hh = 0.0     # host onnxruntime vs host ferrite
    worst_hd = 0.0     # host ferrite vs device ferrite

    for w in range(len(X)):
        x = X[w][None, ...].astype(np.float32)
        ref = sess.run(None, {in_name: x})[0].reshape(-1)

        ib, ob, cfg = tmp / "in.bin", tmp / "out.bin", tmp / "dims.cfg"
        write_frt1(ib, x)
        cfg.write_text(" ".join(str(d) for d in out_shape))
        r = subprocess.run([args.run_model, args.onnx, str(ib), str(ob),
                            str(cfg)], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout, r.stderr, file=sys.stderr)
            sys.exit(f"run_model failed on window {w}")
        fe = read_frt1(ob).reshape(-1)

        d_hh = float(np.max(np.abs(fe - ref)))
        worst_hh = max(worst_hh, d_hh)

        label = f"{meta[w]['material']}/{'leak' if meta[w]['leak'] else 'none'}"
        truth = 1.0 if meta[w]["leak"] else 0.0

        dev = dev_rows.get(w)
        if dev:
            dev_raw = np.array(dev["raw"], dtype=np.float64)
            d_hd = float(np.max(np.abs(dev_raw - fe.astype(np.float64))))
            worst_hd = max(worst_hd, d_hd)
            dev_det = dev["det"]
            dev_s = f"{dev_det:>8.4f}"
            hd_s = f"{d_hd:>10.3e}"
        else:
            dev_raw, d_hd, dev_det = None, None, None
            dev_s, hd_s = f"{'-':>8}", f"{'-':>10}"

        print(f"{label:<22} {truth:>5.0f} {sigmoid(ref[0]):>8.4f} "
              f"{sigmoid(fe[0]):>8.4f} {dev_s} {d_hh:>10.3e} {hd_s}")

        records.append({
            "window": w, "label": label, "truth_det": truth,
            "truth_pos": meta[w]["position"], "truth_sev": meta[w]["severity"],
            "wave_speed_m_s": meta[w]["wave_speed_m_s"],
            "tdoa_samples": meta[w]["tdoa_samples"],
            "onnxruntime_raw": ref.tolist(),
            "ferrite_host_raw": fe.tolist(),
            "ferrite_device_raw": dev_raw.tolist() if dev_raw is not None else None,
            "max_abs_diff_ort_vs_ferrite_host": d_hh,
            "max_abs_diff_ferrite_host_vs_device": d_hd,
            "device_latency_us": dev["latency_us"] if dev else None,
            "det_prob": {
                "onnxruntime": float(sigmoid(ref[0])),
                "ferrite_host": float(sigmoid(fe[0])),
                "ferrite_device": dev_det,
            },
        })

    print(f"\nworst |ONNX Runtime - Ferrite host|   {worst_hh:.3e}")
    if dev_rows:
        print(f"worst |Ferrite host - Ferrite device| {worst_hd:.3e}")
        lat = [r["device_latency_us"] for r in records
               if r["device_latency_us"] is not None]
        if lat:
            print(f"\ndevice latency across {len(lat)} windows: "
                  f"mean {np.mean(lat):.1f} us, "
                  f"spread {max(lat) - min(lat):.1f} us "
                  f"({100 * (max(lat) - min(lat)) / np.mean(lat):.3f}% of mean)")
            print("Latency is input-independent if that spread is ~0: the "
                  "graph has no data-dependent branching, so a sensing "
                  "deployment can budget a fixed per-window cost.")

    payload = {
        "onnx": args.onnx,
        "worst_abs_diff_ort_vs_ferrite_host": worst_hh,
        "worst_abs_diff_ferrite_host_vs_device": worst_hd if dev_rows else None,
        "device_summary": dev_summary,
        "windows": records,
        "disclaimer": "Synthetic bank, model trained on the same generator. "
                      "In-domain only; says nothing about real pipes.",
    }
    pathlib.Path(args.out).write_text(json.dumps(payload, indent=1),
                                      encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
