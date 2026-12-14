"""Validate and evaluate an AcousticLeakNet-Micro ESP32-S3 serial log.

Reads the FERRITE_JSON lines printed by acousticferrite/firmware/main/main.c:
the original records (one per window, plus a summary), and the Stage 2
measurement records ("instr": env / phase / pre / window / summary, schema
"ferrite-s3-instr/1").

    python check_device_log.py DEVICE_LOG [--stage1 STAGE1_LOG] [--host HOST_REF_LOG]

* validate()  -- schema and internal consistency: every record present, array
  lengths, the firmware's own aggregates recomputed from its per-run arrays.
* evaluate()  -- the Stage 2 prospective measurements P1-P5 and I1-I3
  (defined before the run; see the Stage 2 evidence folder).

Exit status: 0 if the log validates and every pass/fail measurement passes,
1 otherwise, 2 on usage errors. Uses only the standard library.
"""
import json
import math
import sys

SCHEMA = "ferrite-s3-instr/1"
PHASES = ("pre_load", "post_load", "pre_workload", "post_workload", "end")
STACK_MIN_HEADROOM = 1024          # P4 threshold, bytes
HOST_ATOL = 1e-4                   # I2 tolerance (established Stage 0)


def parse(text):
    """Return the decoded FERRITE_JSON records, in log order."""
    out = []
    for line in text.splitlines():
        i = line.find("FERRITE_JSON ")
        if i >= 0:
            out.append(json.loads(line[i + len("FERRITE_JSON "):]))
    return out


def _split(records):
    legacy_w = {r["window"]: r for r in records
                if "window" in r and "instr" not in r}
    legacy_s = [r for r in records if r.get("summary") == 1]
    ins = [r for r in records if "instr" in r]
    return legacy_w, legacy_s, ins


def _is_uint_list(v, n):
    return (isinstance(v, list) and len(v) == n
            and all(isinstance(x, int) and x >= 0 for x in v))


def validate(records):
    """Return a list of schema/consistency errors (empty = valid)."""
    err = []
    legacy_w, legacy_s, ins = _split(records)

    env = [r for r in ins if r["instr"] == "env"]
    if len(env) != 1:
        return [f"expected 1 env record, got {len(env)}"]
    env = env[0]
    if env.get("schema") != SCHEMA:
        err.append(f"schema {env.get('schema')!r} != {SCHEMA!r}")
    for k in ("stack_type_bytes", "main_task_stack_bytes", "internal_total",
              "spiram_total", "warmup_runs", "bench_runs", "windows"):
        if not isinstance(env.get(k), int):
            err.append(f"env.{k} missing or not an integer")
    if err:
        return err
    nw, nb, nwu = env["windows"], env["bench_runs"], env["warmup_runs"]
    npre, ntimed = 1 + nwu, nw * nb

    phases = [r.get("phase") for r in ins if r["instr"] == "phase"]
    if tuple(phases) != PHASES:
        err.append(f"phases {phases} != {list(PHASES)}")
    for r in ins:
        if r["instr"] == "phase":
            for k in ("free_internal", "largest_internal",
                      "min_internal_since_boot", "stack_hwm"):
                if not isinstance(r.get(k), int):
                    err.append(f"phase {r.get('phase')}: {k} missing")

    pre = [r for r in ins if r["instr"] == "pre"]
    if len(pre) != 1:
        err.append(f"expected 1 pre record, got {len(pre)}")
    else:
        p = pre[0]
        if not isinstance(p.get("cold_us"), int):
            err.append("pre.cold_us missing")
        if not _is_uint_list(p.get("warmup_us"), nwu):
            err.append(f"pre.warmup_us is not {nwu} unsigned integers")
        for k in ("free_before", "free_after", "local_min"):
            if not _is_uint_list(p.get(k), npre):
                err.append(f"pre.{k} is not {npre} unsigned integers")

    win = {r.get("window"): r for r in ins if r["instr"] == "window"}
    if sorted(win) != list(range(nw)):
        err.append(f"instr windows {sorted(win)} != 0..{nw - 1}")
    for w, r in win.items():
        if not isinstance(r.get("largest_after"), int):
            err.append(f"window {w}: largest_after missing")
        for k in ("lat_us", "free_before", "free_after", "local_min"):
            if not _is_uint_list(r.get(k), nb):
                err.append(f"window {w}: {k} is not {nb} unsigned integers")

    if sorted(legacy_w) != list(range(nw)):
        err.append(f"legacy windows {sorted(legacy_w)} != 0..{nw - 1}")
    if len(legacy_s) != 1:
        err.append(f"expected 1 legacy summary, got {len(legacy_s)}")

    summ = [r for r in ins if r["instr"] == "summary"]
    if len(summ) != 1:
        err.append(f"expected 1 instr summary, got {len(summ)}")
    if err:
        return err

    # Recompute the firmware's aggregates from its own per-run arrays.
    s, p = summ[0], pre[0]
    runs = runs_of(records)
    timed = [win[w]["lat_us"][i] for w in range(nw) for i in range(nb)]
    exp = {
        "run_windows": npre + ntimed,
        "timed_runs": ntimed,
        "runs_net_heap_changed": sum(fa != fb for fb, fa, _ in runs),
        "max_net_heap_change": max(abs(fa - fb) for fb, fa, _ in runs),
        "runs_with_transient_dip": sum(lm < fb for fb, _, lm in runs),
        "max_transient_dip": max([fb - lm for fb, _, lm in runs if lm < fb],
                                 default=0),
        "free_before_min": min(fb for fb, _, _ in runs),
        "free_before_max": max(fb for fb, _, _ in runs),
        "min_free_during_inference": min(lm for _, _, lm in runs),
        "largest_after_window_min": min(win[w]["largest_after"]
                                        for w in range(nw)),
        "cold_us": p["cold_us"],
        "timed_sum_us": sum(timed),
        "timed_min_us": min(timed),
        "timed_max_us": max(timed),
    }
    for k, v in exp.items():
        if s.get(k) != v:
            err.append(f"instr summary {k}={s.get(k)} but recomputed {v}")

    # The legacy table must agree with the per-run latencies (us resolution).
    ls = legacy_s[0]
    if abs(ls["latency_us_min"] - min(timed)) > 0.05:
        err.append("legacy latency_us_min disagrees with per-run lat_us")
    if abs(ls["latency_us_max"] - max(timed)) > 0.05:
        err.append("legacy latency_us_max disagrees with per-run lat_us")
    if abs(ls["latency_us_mean"] - sum(timed) / ntimed) > 0.051:
        err.append("legacy latency_us_mean disagrees with per-run lat_us")
    for w in range(nw):
        m = sum(win[w]["lat_us"]) / nb
        if abs(legacy_w[w]["latency_us"] - m) > 0.051:
            err.append(f"legacy window {w} latency_us disagrees with lat_us")
    return err


def runs_of(records):
    """All run windows in execution order: (free_before, free_after, local_min)."""
    _, _, ins = _split(records)
    p = next(r for r in ins if r["instr"] == "pre")
    win = {r["window"]: r for r in ins if r["instr"] == "window"}
    out = list(zip(p["free_before"], p["free_after"], p["local_min"]))
    for w in sorted(win):
        r = win[w]
        out += list(zip(r["free_before"], r["free_after"], r["local_min"]))
    return out


def _raw_strings(text):
    """Window -> the three raw values exactly as printed (for I1)."""
    out = {}
    for line in text.splitlines():
        i = line.find("FERRITE_JSON ")
        if i < 0:
            continue
        body = line[i + len("FERRITE_JSON "):]
        r = json.loads(body)
        if "window" in r and "instr" not in r:
            a = body.index('"raw":[') + len('"raw":[')
            out[r["window"]] = body[a:body.index("]", a)]
    return out


def _host_outputs(text):
    out = {}
    for line in text.splitlines():
        if line.startswith("OUT "):
            t = line.split()
            out[int(t[1])] = [float(v) for v in t[3:6]]
    return out


def evaluate(text, stage1_text=None, host_text=None):
    """Return [(id, status, detail)] with status PASS / FAIL / REPORT / SKIP."""
    records = parse(text)
    res = []
    errs = validate(records)
    _, legacy_s, ins = _split(records)
    s = next((r for r in ins if r["instr"] == "summary"), None)
    env = next((r for r in ins if r["instr"] == "env"), {})
    ok = not errs and s is not None and s["monitor_failures"] == 0 \
        and env.get("spiram_total") == 0
    res.append(("I3", "PASS" if ok else "FAIL",
                "; ".join(errs) if errs else
                f"schema valid; monitor_failures={s['monitor_failures']}; "
                f"spiram_total={env.get('spiram_total')}"))
    if errs:
        return res

    runs = runs_of(records)
    fb = [r[0] for r in runs]
    res.append(("P1", "PASS" if s["runs_net_heap_changed"] == 0
                and len(set(fb)) == 1 else "FAIL",
                f"{len(runs)} run windows; net change in "
                f"{s['runs_net_heap_changed']} (max {s['max_net_heap_change']} B); "
                f"distinct free_before values {sorted(set(fb))}"))
    res.append(("P2", "PASS" if s["runs_with_transient_dip"] == 0 else "FAIL",
                f"min free internal during inference "
                f"{s['min_free_during_inference']} B; transient dips in "
                f"{s['runs_with_transient_dip']} (max {s['max_transient_dip']} B)"))
    ph = {r["phase"]: r for r in ins if r["instr"] == "phase"}
    res.append(("P3", "REPORT",
                "largest internal block " + ", ".join(
                    f"{k} {ph[k]['largest_internal']}" for k in PHASES)
                + f"; min after any window {s['largest_after_window_min']} B"))
    unit = env["stack_type_bytes"]
    hwm_b = ph["pre_workload"]["stack_hwm"] * unit
    hwm_a = ph["post_workload"]["stack_hwm"] * unit
    hwm_e = ph["end"]["stack_hwm"] * unit
    res.append(("P4", "PASS" if hwm_a >= STACK_MIN_HEADROOM else "FAIL",
                f"stack HWM (unit {unit} B) before workload {hwm_b} B, after "
                f"{hwm_a} B, at end {hwm_e} B, of "
                f"{env['main_task_stack_bytes']} B"))
    p = next(r for r in ins if r["instr"] == "pre")
    t = s["timed_sum_us"] / s["timed_runs"]
    res.append(("P5", "REPORT",
                f"cold {p['cold_us']} us; warm-up {p['warmup_us']} us; "
                f"timed mean {t:.1f} us (min {s['timed_min_us']}, "
                f"max {s['timed_max_us']})"))

    if stage1_text is None:
        res.append(("I1", "SKIP", "no Stage 1 log given"))
    else:
        a, b = _raw_strings(text), _raw_strings(stage1_text)
        same = a == b and len(a) == env["windows"]
        res.append(("I1", "PASS" if same else "FAIL",
                    f"{sum(a.get(w) == b.get(w) for w in a)}/{len(b)} windows "
                    "print identical raw outputs"))
    if host_text is None:
        res.append(("I2", "SKIP", "no host reference given"))
    else:
        h = _host_outputs(host_text)
        dev = {r["window"]: r["raw"] for r in records
               if "window" in r and "instr" not in r}
        d = max(abs(x - y) for w in dev for x, y in zip(dev[w], h[w]))
        signs = all((dev[w][0] > 0) == (h[w][0] > 0) for w in dev)
        finite = all(math.isfinite(x) for w in dev for x in dev[w])
        res.append(("I2", "PASS" if d <= HOST_ATOL and signs and finite
                    else "FAIL",
                    f"max|dev-host| {d:.3e}; signs agree {signs}; "
                    f"finite {finite}"))
    return res


def main(argv):
    args = argv[1:]
    if not args:
        print(__doc__)
        return 2
    opts = {"--stage1": None, "--host": None}
    dev = args.pop(0)
    while args:
        k = args.pop(0)
        if k not in opts or not args:
            print(__doc__)
            return 2
        opts[k] = args.pop(0)

    def rd(p):
        return None if p is None else \
            open(p, "rb").read().decode("utf-8", "replace")
    res = evaluate(rd(dev), rd(opts["--stage1"]), rd(opts["--host"]))
    for i, st, d in res:
        print(f"{st:6s} {i}  {d}")
    bad = any(st == "FAIL" for _, st, _ in res)
    print("OVERALL", "FAIL" if bad else "PASS (pass/fail items)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
