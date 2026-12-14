"""Tests for check_device_log.py: the Stage 2 FERRITE_JSON schema and the
evaluation of the prospective measurements. Synthetic logs are produced with
the same printf formats as acousticferrite/firmware/main/main.c.

    python acousticferrite/test_check_device_log.py -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_device_log as cdl  # noqa: E402

NW, NB, NWU = 12, 30, 5
FREE = 250000


def make_log(*, stack_unit=1, hwm=(5000, 3000, 2900), mon_fail=0,
             net_change_at=None, dip_at=None, raw_base=0.5,
             drop_window=None, tamper=None, spiram=0):
    """Build a log as the firmware prints it. Run windows are numbered 0..365
    in execution order (0 = cold, 1..5 = warm-up, 6.. = timed)."""
    nrun = 1 + NWU + NW * NB
    lat = [47000 + (i * 37) % 900 for i in range(nrun)]
    fb = [FREE] * nrun
    fa = [FREE] * nrun
    lm = [FREE] * nrun
    if net_change_at is not None:
        fa[net_change_at] = FREE - 16
    if dip_at is not None:
        lm[dip_at] = FREE - 128
    L = []
    J = lambda s: L.append("FERRITE_JSON " + s)  # noqa: E731
    J('{"instr":"env","schema":"ferrite-s3-instr/1","stack_type_bytes":%d,'
      '"main_task_stack_bytes":8192,"internal_total":360000,"spiram_total":%d,'
      '"warmup_runs":%d,"bench_runs":%d,"windows":%d}'
      % (stack_unit, spiram, NWU, NB, NW))

    def phase(name, h):
        J('{"instr":"phase","phase":"%s","free_internal":%d,'
          '"largest_internal":200000,"min_internal_since_boot":150000,'
          '"stack_hwm":%d}' % (name, FREE, h))
    phase("pre_load", hwm[0])
    L.append("model ... human-readable table ...")
    phase("post_load", hwm[0])
    phase("pre_workload", hwm[0])
    timed = lat[1 + NWU:]
    for w in range(NW):
        if w == drop_window:
            continue
        m = sum(timed[w * NB:(w + 1) * NB]) / NB
        r = [raw_base + w, -0.01 * w, 0.1]
        J('{"window":%d,"label":"w%d","truth_det":1.0,"truth_pos":0.5,'
          '"truth_sev":1.0,"raw":[%.7e,%.7e,%.7e],"det":0.5,"pos":0.5,'
          '"sev":0.5,"latency_us":%.1f}' % (w, w, r[0], r[1], r[2], m))
    mean = sum(timed) / len(timed)
    J('{"summary":1,"model":"acousticleaknet_micro","windows":12,'
      '"runs_per_window":30,"latency_us_mean":%.1f,"latency_us_min":%.1f,'
      '"latency_us_max":%.1f,"non_finite_outputs":0,"heap_free_before":1,'
      '"heap_free_after":1}' % (mean, min(timed), max(timed)))
    phase("post_workload", hwm[1])

    arr = lambda v: "[" + ",".join(str(x) for x in v) + "]"  # noqa: E731
    pre = slice(0, 1 + NWU)
    J('{"instr":"pre","cold_us":%d,"warmup_us":%s,"free_before":%s,'
      '"free_after":%s,"local_min":%s}'
      % (lat[0], arr(lat[1:1 + NWU]), arr(fb[pre]), arr(fa[pre]), arr(lm[pre])))
    for w in range(NW):
        a = 1 + NWU + w * NB
        s = slice(a, a + NB)
        J('{"instr":"window","window":%d,"largest_after":%d,"lat_us":%s,'
          '"free_before":%s,"free_after":%s,"local_min":%s}'
          % (w, 190000 + w, arr(lat[s]), arr(fb[s]), arr(fa[s]), arr(lm[s])))
    runs = list(zip(fb, fa, lm))
    S = {
        "run_windows": nrun, "timed_runs": NW * NB, "monitor_failures": mon_fail,
        "runs_net_heap_changed": sum(a != b for b, a, _ in runs),
        "max_net_heap_change": max(abs(a - b) for b, a, _ in runs),
        "runs_with_transient_dip": sum(m < b for b, _, m in runs),
        "max_transient_dip": max([b - m for b, _, m in runs if m < b], default=0),
        "free_before_min": min(fb), "free_before_max": max(fb),
        "min_free_during_inference": min(lm),
        "largest_after_window_min": 190000,
        "min_internal_since_boot": 150000, "cold_us": lat[0],
        "timed_sum_us": sum(timed), "timed_min_us": min(timed),
        "timed_max_us": max(timed),
    }
    if tamper:
        S.update(tamper)
    J('{"instr":"summary",' + ",".join('"%s":%d' % kv for kv in S.items()) + "}")
    phase("end", hwm[2])
    L.append("")
    L.append("done.")
    return "\n".join(L) + "\n"


def status(res, ident):
    return next(st for i, st, _ in res if i == ident)


class SchemaTests(unittest.TestCase):
    def test_valid_log_validates(self):
        self.assertEqual(cdl.validate(cdl.parse(make_log())), [])

    def test_stage1_log_without_instr_records_is_rejected(self):
        legacy = "\n".join(l for l in make_log().splitlines()
                           if '"instr"' not in l)
        errs = cdl.validate(cdl.parse(legacy))
        self.assertEqual(errs, ["expected 1 env record, got 0"])

    def test_missing_legacy_window_is_detected(self):
        errs = cdl.validate(cdl.parse(make_log(drop_window=4)))
        self.assertTrue(any("legacy windows" in e for e in errs), errs)

    def test_wrong_array_length_is_detected(self):
        log = make_log().replace('"window":3,"largest_after":190003,"lat_us":[',
                                 '"window":3,"largest_after":190003,"lat_us":[1,')
        errs = cdl.validate(cdl.parse(log))
        self.assertTrue(any("window 3: lat_us" in e for e in errs), errs)

    def test_summary_disagreeing_with_arrays_is_detected(self):
        errs = cdl.validate(cdl.parse(make_log(tamper={"timed_sum_us": 1})))
        self.assertTrue(any("timed_sum_us" in e for e in errs), errs)

    def test_legacy_latency_disagreeing_with_arrays_is_detected(self):
        log = make_log()
        i = log.index('"latency_us_min":') + len('"latency_us_min":')
        log = log[:i] + "1" + log[i:]
        errs = cdl.validate(cdl.parse(log))
        self.assertTrue(any("latency_us_min" in e for e in errs), errs)

    def test_phase_order_is_enforced(self):
        log = make_log().replace('"phase":"post_load"', '"phase":"later"')
        self.assertTrue(any("phases" in e for e in cdl.validate(cdl.parse(log))))


class EvaluationTests(unittest.TestCase):
    def test_clean_run_passes(self):
        res = cdl.evaluate(make_log())
        for ident in ("I3", "P1", "P2", "P4"):
            self.assertEqual(status(res, ident), "PASS", res)
        self.assertEqual(status(res, "P3"), "REPORT")
        self.assertEqual(status(res, "P5"), "REPORT")

    def test_net_heap_change_fails_p1_only(self):
        res = cdl.evaluate(make_log(net_change_at=200))
        self.assertEqual(status(res, "I3"), "PASS", res)
        self.assertEqual(status(res, "P1"), "FAIL")
        self.assertEqual(status(res, "P2"), "PASS")

    def test_transient_dip_fails_p2_only(self):
        res = cdl.evaluate(make_log(dip_at=0))      # the cold run
        self.assertEqual(status(res, "P1"), "PASS")
        self.assertEqual(status(res, "P2"), "FAIL")

    def test_stack_unit_is_applied(self):
        # 300 words x 4 B = 1200 B passes; the same count in bytes would fail.
        self.assertEqual(status(cdl.evaluate(
            make_log(stack_unit=4, hwm=(400, 300, 300))), "P4"), "PASS")
        self.assertEqual(status(cdl.evaluate(
            make_log(stack_unit=1, hwm=(400, 300, 300))), "P4"), "FAIL")

    def test_monitor_failure_or_psram_fails_i3(self):
        self.assertEqual(status(cdl.evaluate(make_log(mon_fail=1)), "I3"), "FAIL")
        self.assertEqual(status(cdl.evaluate(make_log(spiram=8 << 20)), "I3"),
                         "FAIL")

    def test_i1_compares_printed_raw_outputs(self):
        self.assertEqual(status(cdl.evaluate(make_log(), stage1_text=make_log()),
                                "I1"), "PASS")
        self.assertEqual(status(cdl.evaluate(
            make_log(), stage1_text=make_log(raw_base=0.5000001)), "I1"), "FAIL")

    def test_i2_against_host_reference(self):
        host = "\n".join("OUT %d 0 %.9g %.9g 0.1" % (w, 0.5 + w, -0.01 * w)
                         for w in range(NW))
        self.assertEqual(status(cdl.evaluate(make_log(), host_text=host), "I2"),
                         "PASS")
        far = host.replace("OUT 7 0 7.5", "OUT 7 0 7.6")
        self.assertEqual(status(cdl.evaluate(make_log(), host_text=far), "I2"),
                         "FAIL")


if __name__ == "__main__":
    unittest.main()
