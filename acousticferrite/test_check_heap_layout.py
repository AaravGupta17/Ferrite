"""Tests for check_heap_layout.py: the "ferrite-s3-heaplayout/1" records
printed by hl_report() in acousticferrite/firmware/main/main.c. Synthetic logs
use the same printf formats, and a small model of the allocator's accounting
(free counter -= payload + 4 per allocation). Also checks that the Stage 2
checker, check_device_log.py, is unaffected by the new records.

    python acousticferrite/test_check_heap_layout.py -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_heap_layout as chl  # noqa: E402
import check_device_log as cdl  # noqa: E402
import test_check_device_log as tcdl  # noqa: E402

H0, H0_END = 0x3FC9F000, 0x3FCEA000          # one 300 KB heap
H1, H1_END = 0x3FCF0000, 0x3FCF8000          # one 32 KB heap
FREE0 = 340000

PROBE = (0x3FCA2040, 93324)
WEIGHT = (0x3FCB8E00, 1456)
ACT = (0x3FCB9400, 96256)
MP = (0x3FCA1000, 16)
FREELIST = (0x3FCA1014, 132)
BIG1 = (0x3FCA109C, 28)
BIG0 = (0x3FCA10BC, 24)
BOOT = [(0x3FC9F000, 2000), (0x3FCF0000, 400)]     # pre-existing used blocks


def snap_blocks(used):
    """Walk order: used blocks plus one free block filling each heap."""
    out = []
    for lo, hi in ((H0, H0_END), (H1, H1_END)):
        mine = sorted(b for b in used if lo <= b[0] < hi)
        out += [[a, s, 1] for a, s in mine]
        out.append([hi - (hi - lo) // 4, (hi - lo) // 8, 0])
    return out


def make_log(*, used_sets=None, free_skew=None, events=None, overflow=0,
             dtoa_freelist=None, extra_at=None, drop_snapshot=None,
             parts=24):
    """Print a log the way hl_report() does."""
    s0 = list(BOOT)
    s1 = s0 + [PROBE]
    s2 = s1 + [WEIGHT]
    s3 = [b for b in s2 if b != PROBE]
    s4 = s3 + [MP, FREELIST, BIG1, BIG0]
    s5 = s4 + [ACT]
    s6 = list(s5)
    sets = used_sets or [s0, s1, s2, s3, s4, s5, s6]
    if extra_at is not None:
        sets = [list(u) for u in sets]
        for i in range(extra_at, len(sets)):
            sets[i].append((0x3FCA3000 + 0x10000, 40))
    base_cost = sum(s + 4 for _, s in sets[0])
    free = [FREE0 - (sum(s + 4 for _, s in u) - base_cost) for u in sets]
    if free_skew:
        i, d = free_skew
        free[i] += d
    ev = events or [("alloc", "probe", 64, PROBE, 1),
                    ("alloc", "weight_arena", 64, WEIGHT, 2),
                    ("free", "probe", 0, PROBE, 3),
                    ("alloc", "act_arena", 64, ACT, 5)]
    L = []
    J = lambda s: L.append("FERRITE_JSON " + s)  # noqa: E731
    J('{"heaplayout":"env","schema":"ferrite-s3-heaplayout/1","caps":%u,'
      '"snapshots":%d,"pool_capacity":%d,"pool_used":%u,"pool_overflow":%u,'
      '"duplicate_snapshots":%u,"events":%u,"events_dropped":%u,"heaps":%u,'
      '"heaps_dropped":%u,"wa_alloc_calls":%u}'
      % (6144, 7, 896, 100, overflow, 0, len(ev), 0, 2, 0, 2))
    for i, (a, b) in enumerate(((H0, H0_END), (H1, H1_END))):
        J('{"heaplayout":"heap","index":%u,"start":%u,"end":%u}' % (i, a, b))
    for i, (kind, site, align, (p, size), si) in enumerate(ev):
        pa = 1
        while p and not p & pa and pa < 4096:
            pa <<= 1
        J('{"heaplayout":"event","seq":%u,"kind":"%s","site":"%s",'
          '"align":%u,"size":%u,"ptr":%u,"ptr_align":%u,"block_size":%u,'
          '"free_after":%u}' % (i, kind, site, align,
                                size if kind == "alloc" else 0, p, pa,
                                size if kind == "alloc" else 0, free[si]))
    for i, name in enumerate(chl.SNAPS):
        if i == drop_snapshot:
            continue
        blocks = snap_blocks(sets[i])
        used = [b for b in blocks if b[2]]
        mp = (MP[0], FREELIST[0], BIG0[0], 0) if i >= 4 else (0, 0, 0, 0)
        J('{"heaplayout":"snapshot","id":%d,"name":"%s","taken":%u,'
          '"t_us":%u,"walk_us":%u,"free_internal":%u,"largest_internal":%u,'
          '"min_internal_since_boot":%u,"blocks_seen":%u,"blocks_stored":%u,'
          '"used_blocks":%u,"free_blocks":%u,"used_bytes":%u,"free_bytes":%u,'
          '"mp":%u,"mp_freelist":%u,"mp_result":%u,"mp_p5s":%u}'
          % ((i, name, 1, 1000 + i, 90, free[i], 40000, 250000, len(blocks),
              len(blocks), len(used), len(blocks) - len(used),
              sum(b[1] for b in used),
              sum(b[1] for b in blocks if not b[2])) + mp))
        for part, j in enumerate(range(0, len(blocks), parts)):
            J('{"heaplayout":"blocks","id":%d,"part":%u,"blocks":[%s]}'
              % (i, part, ",".join("[%u,%u,%u]" % tuple(b)
                                   for b in blocks[j:j + parts])))
    fl = dtoa_freelist if dtoa_freelist is not None else [(1, BIG1[0])]
    J('{"heaplayout":"dtoa_cache","result_k":0,"dropped":0,"freelist":[%s],'
      '"p5s":[]}' % ",".join("[%u,%u]" % kv for kv in fl))
    L.append("")
    L.append("done.")
    return "\n".join(L)


def status(res, ident):
    return next(st for i, st, _ in res if i == ident)


class SchemaTests(unittest.TestCase):
    def test_valid_log(self):
        self.assertEqual(chl.validate(chl.parse(make_log())), [])

    def test_small_block_parts_reassemble(self):
        self.assertEqual(chl.validate(chl.parse(make_log(parts=1))), [])

    def test_pool_overflow_rejected(self):
        errs = chl.validate(chl.parse(make_log(overflow=3)))
        self.assertTrue(any("pool_overflow" in e for e in errs))

    def test_missing_snapshot_rejected(self):
        errs = chl.validate(chl.parse(make_log(drop_snapshot=4)))
        self.assertTrue(any("snapshot ids" in e for e in errs))

    def test_accounting_invariant(self):
        errs = chl.validate(chl.parse(make_log(free_skew=(4, 8))))
        self.assertTrue(any("free counter moved" in e for e in errs), errs)

    def test_event_order(self):
        ev = [("alloc", "weight_arena", 64, WEIGHT, 1),
              ("alloc", "probe", 64, PROBE, 2),
              ("free", "probe", 0, PROBE, 3),
              ("alloc", "act_arena", 64, ACT, 5)]
        errs = chl.validate(chl.parse(make_log(events=ev)))
        self.assertTrue(any(e.startswith("events ") for e in errs))

    def test_no_heaplayout_records(self):
        errs = chl.validate(chl.parse(tcdl.make_log()))
        self.assertEqual(errs, ["expected 1 env record, got 0"])


class EvaluationTests(unittest.TestCase):
    def test_all_pass(self):
        res, _ = chl.evaluate(make_log())
        for ident in ("H1", "H2", "H3", "H4"):
            self.assertEqual(status(res, ident), "PASS", res)
        self.assertEqual(status(res, "H5"), "REPORT")
        h3 = next(d for i, _, d in res if i == "H3")
        self.assertIn("216 B in 4 new used blocks", h3)

    def test_unattributed_block_fails_h3(self):
        res, _ = chl.evaluate(make_log(dtoa_freelist=[]))
        self.assertEqual(status(res, "H3"), "FAIL")

    def test_foreign_block_during_setup_fails_h4(self):
        res, _ = chl.evaluate(make_log(extra_at=6))
        self.assertEqual(status(res, "H4"), "FAIL")

    def test_foreign_block_during_load_fails_h2(self):
        res, _ = chl.evaluate(make_log(extra_at=2))
        self.assertEqual(status(res, "H2"), "FAIL")


class Stage2CheckerUnaffected(unittest.TestCase):
    def test_stage2_validate_ignores_heaplayout(self):
        combined = tcdl.make_log() + "\n" + make_log()
        self.assertEqual(cdl.validate(cdl.parse(combined)), [])
        res = cdl.evaluate(combined)
        for ident in ("I3", "P1", "P2", "P4"):
            self.assertEqual(status(res, ident), "PASS", res)


if __name__ == "__main__":
    unittest.main()
