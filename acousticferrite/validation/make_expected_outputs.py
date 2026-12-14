"""Build expected_outputs.csv from the Stage 2 device log and the host
reference log. Reads only; standard library only.

    python make_expected_outputs.py stage2_device_raw.log \
        host_reference_femd_bank_run_devcfg.log > expected_outputs.csv

Device rows: the legacy per-window FERRITE_JSON records ({"window":w,...,
"raw":[det_logit,pos_raw,sev_raw],...}). Host rows: "OUT w 0 a b c" lines.
"""
import json
import sys


def device(path):
    out = {}
    for line in open(path, "rb").read().decode("utf-8", "replace").splitlines():
        i = line.find("FERRITE_JSON ")
        if i < 0:
            continue
        try:
            r = json.loads(line[i + 13:])
        except ValueError:
            continue
        if "window" in r and "raw" in r and "instr" not in r:
            out[r["window"]] = (r["label"], r["raw"])
    return out


def host(path):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) == 6 and p[0] == "OUT":
            out[int(p[1])] = [float(x) for x in p[3:6]]
    return out


def main(dev_path, host_path):
    d, h = device(dev_path), host(host_path)
    print("window,label,device_det_logit,device_pos_raw,device_sev_raw,"
          "host_det_logit,host_pos_raw,host_sev_raw,max_abs_diff,det_sign_agrees")
    worst = 0.0
    for w in sorted(d):
        label, dv = d[w]
        hv = h[w]
        diff = max(abs(a - b) for a, b in zip(dv, hv))
        worst = max(worst, diff)
        print("%d,%s,%.7e,%.7e,%.7e,%.9g,%.9g,%.9g,%.3e,%s" % (
            w, label, dv[0], dv[1], dv[2], hv[0], hv[1], hv[2], diff,
            (dv[0] > 0) == (hv[0] > 0)))
    sys.stderr.write("windows %d, max |device - host| %.3e\n" % (len(d), worst))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
