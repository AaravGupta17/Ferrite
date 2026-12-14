"""Validate and analyse the heap-layout records of an ESP32-S3 serial log.

Reads the "heaplayout" FERRITE_JSON records printed by hl_report() in
acousticferrite/firmware/main/main.c (schema "ferrite-s3-heaplayout/1"). The
Stage 2 records ("instr", legacy "window"/"summary") are left to
check_device_log.py, which this tool does not replace or modify.

    python check_heap_layout.py DEVICE_LOG

* validate()  -- schema and internal consistency: env, heaps, the four
  allocation events, seven snapshots with every walked block stored, block
  arrays that add up to the snapshot's own totals, blocks inside their heap,
  event pointers present (used) in the following snapshot, and the
  allocator-accounting invariant between every pair of consecutive snapshots:

      free_internal[b] - free_internal[a] == -(U[b] - U[a]),
      U = sum over used blocks of (payload size + 4)

  which holds because ESP-IDF's multi_heap moves the free counter by exactly
  tlsf_block_size + tlsf_alloc_overhead() (4 B) on every malloc and free
  (multi_heap.c, multi_heap_malloc_impl / _free_impl / _aligned_alloc_impl_offs).
  A walk that missed or misread a block would break it.

* evaluate()  -- the heap-layout measurements H1-H5 (see the evidence folder's
  PROSPECTIVE_CRITERIA.md) and a per-interval block diff.

Exit status: 0 if the log validates and every pass/fail item passes, 1
otherwise, 2 on usage errors. Uses only the standard library.
"""
import json
import sys

SCHEMA = "ferrite-s3-heaplayout/1"
SNAPS = ("pre_probe_alloc", "post_probe_alloc", "post_weight_arena_alloc",
         "post_probe_free", "pre_act_alloc", "post_act_alloc",
         "post_workload_setup")
EVENTS = (("alloc", "probe"), ("alloc", "weight_arena"), ("free", "probe"),
          ("alloc", "act_arena"))
# Snapshot taken immediately after each event (no allocation in between).
EVENT_SNAP = (1, 2, 3, 5)
TLSF_OVERHEAD = 4          # tlsf_alloc_overhead() == block_header_overhead
TLSF_MAX_TAIL = 12         # unsplittable tail a used block may absorb
# Device sizes of the main task's newlib dtoa objects (newlib 4.3.0,
# _REENT_SMALL, ILP32): struct _mprec, the 33-entry freelist, Bigint(k).
MP_BYTES, FREELIST_BYTES = 16, 132


def bigint_bytes(k):
    return 24 + ((1 << k) - 1) * 4


def parse(text):
    """Return the decoded heaplayout records, in log order."""
    out = []
    for line in text.splitlines():
        i = line.find("FERRITE_JSON ")
        if i >= 0:
            r = json.loads(line[i + len("FERRITE_JSON "):])
            if "heaplayout" in r:
                out.append(r)
    return out


def _uint(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def collect(records):
    """Group records: env, heaps, events, snapshots (each with 'blocks')."""
    g = {"env": [], "heap": [], "event": [], "snapshot": [], "blocks": [],
         "dtoa_cache": [], "unknown": []}
    for r in records:
        g.get(r["heaplayout"], g["unknown"]).append(r)
    snaps = {}
    for s in g["snapshot"]:
        snaps[s.get("id")] = dict(s, blocks=[])
    parts = {}
    for b in g["blocks"]:
        parts.setdefault(b.get("id"), []).append(b)
    for sid, ps in parts.items():
        if sid in snaps:
            for p in sorted(ps, key=lambda p: p.get("part", -1)):
                snaps[sid]["blocks"].extend(p.get("blocks", []))
                snaps[sid].setdefault("_parts", []).append(p.get("part"))
    g["snaps"] = snaps
    return g


def used_set(snap):
    return {(a, s) for a, s, u in snap["blocks"] if u}


def used_cost(snap):
    return sum(s + TLSF_OVERHEAD for a, s, u in snap["blocks"] if u)


def validate(records):
    """Return a list of schema/consistency errors (empty = valid)."""
    err = []
    g = collect(records)
    if g["unknown"]:
        err.append(f"unknown heaplayout kinds "
                   f"{sorted({r['heaplayout'] for r in g['unknown']})}")
    if len(g["env"]) != 1:
        return err + [f"expected 1 env record, got {len(g['env'])}"]
    env = g["env"][0]
    if env.get("schema") != SCHEMA:
        err.append(f"schema {env.get('schema')!r} != {SCHEMA!r}")
    for k in ("caps", "snapshots", "pool_capacity", "pool_used",
              "pool_overflow", "duplicate_snapshots", "events",
              "events_dropped", "heaps", "heaps_dropped", "wa_alloc_calls"):
        if not _uint(env.get(k)):
            err.append(f"env.{k} missing or not an unsigned integer")
    if err:
        return err
    for k in ("pool_overflow", "duplicate_snapshots", "events_dropped",
              "heaps_dropped"):
        if env[k] != 0:
            err.append(f"env.{k} = {env[k]} (must be 0)")
    if env["snapshots"] != len(SNAPS):
        err.append(f"env.snapshots {env['snapshots']} != {len(SNAPS)}")
    if env["wa_alloc_calls"] != 2:
        err.append(f"wa_alloc called {env['wa_alloc_calls']} times, not 2")

    heaps = sorted(g["heap"], key=lambda h: h.get("index", -1))
    if [h.get("index") for h in heaps] != list(range(env["heaps"])):
        err.append("heap records do not match env.heaps")
    for h in heaps:
        if not (_uint(h.get("start")) and _uint(h.get("end"))
                and h["start"] < h["end"]):
            err.append(f"heap {h.get('index')}: bad bounds")

    ev = sorted(g["event"], key=lambda e: e.get("seq", -1))
    if [e.get("seq") for e in ev] != list(range(env["events"])):
        err.append("event records do not match env.events")
    if tuple((e.get("kind"), e.get("site")) for e in ev) != EVENTS:
        err.append(f"events {[(e.get('kind'), e.get('site')) for e in ev]} "
                   f"!= {list(EVENTS)}")
    for e in ev:
        for k in ("align", "size", "ptr", "ptr_align", "block_size",
                  "free_after"):
            if not _uint(e.get(k)):
                err.append(f"event {e.get('seq')}: {k} missing")

    sn = g["snaps"]
    if sorted(sn) != list(range(len(SNAPS))):
        err.append(f"snapshot ids {sorted(sn)} != 0..{len(SNAPS) - 1}")
    if err:
        return err
    for i, name in enumerate(SNAPS):
        s = sn[i]
        if s.get("name") != name:
            err.append(f"snapshot {i} name {s.get('name')!r} != {name!r}")
        if s.get("taken") != 1:
            err.append(f"snapshot {i} ({name}) was not taken")
        for k in ("t_us", "walk_us", "free_internal", "largest_internal",
                  "min_internal_since_boot", "blocks_seen", "blocks_stored",
                  "used_blocks", "free_blocks", "used_bytes", "free_bytes",
                  "mp", "mp_freelist", "mp_result", "mp_p5s"):
            if not _uint(s.get(k)):
                err.append(f"snapshot {i}: {k} missing")
        if err:
            continue
        b = s["blocks"]
        if s.get("_parts", []) != list(range(len(s.get("_parts", [])))):
            err.append(f"snapshot {i}: block parts {s.get('_parts')} "
                       "not 0..n-1")
        if len(b) != s["blocks_stored"] or s["blocks_stored"] != \
                s["blocks_seen"]:
            err.append(f"snapshot {i}: {len(b)} blocks printed, "
                       f"{s['blocks_stored']} stored, {s['blocks_seen']} seen")
        if not all(isinstance(x, list) and len(x) == 3 and _uint(x[0])
                   and _uint(x[1]) and x[2] in (0, 1) for x in b):
            err.append(f"snapshot {i}: malformed block entries")
            continue
        if s["used_blocks"] + s["free_blocks"] != s["blocks_seen"]:
            err.append(f"snapshot {i}: used+free != blocks_seen")
        if sum(x[1] for x in b if x[2]) != s["used_bytes"] or \
                sum(x[1] for x in b if not x[2]) != s["free_bytes"] or \
                sum(1 for x in b if x[2]) != s["used_blocks"]:
            err.append(f"snapshot {i}: block array disagrees with totals")
        for a, size, _u in b:
            if not any(h["start"] <= a and a + size <= h["end"]
                       for h in heaps):
                err.append(f"snapshot {i}: block {a}+{size} outside every "
                           "heap")
                break
    if err:
        return err

    # Events against the snapshot taken right after each of them.
    for e, si in zip(ev, EVENT_SNAP):
        s = sn[si]
        if e["free_after"] != s["free_internal"]:
            err.append(f"event {e['seq']}: free_after {e['free_after']} != "
                       f"snapshot {si} free_internal {s['free_internal']}")
        pa = 1
        while e["ptr"] and not e["ptr"] & pa and pa < 4096:
            pa <<= 1
        if e["ptr"] and e["ptr_align"] != pa:
            err.append(f"event {e['seq']}: ptr_align {e['ptr_align']} != {pa}")
        if e["kind"] == "alloc":
            if not e["ptr"]:
                err.append(f"event {e['seq']}: allocation failed")
                continue
            if e["ptr"] % e["align"]:
                err.append(f"event {e['seq']}: ptr not {e['align']}-aligned")
            if not 0 <= e["block_size"] - e["size"] <= TLSF_MAX_TAIL:
                err.append(f"event {e['seq']}: block_size {e['block_size']} "
                           f"vs size {e['size']}")
            if (e["ptr"], e["block_size"]) not in used_set(s):
                err.append(f"event {e['seq']}: {e['ptr']}+{e['block_size']} "
                           f"not a used block in snapshot {si}")
        else:
            if any(a == e["ptr"] for a, _ in used_set(s)):
                err.append(f"event {e['seq']}: freed block still used in "
                           f"snapshot {si}")

    # Allocator-accounting invariant between consecutive snapshots.
    for i in range(len(SNAPS) - 1):
        a, b = sn[i], sn[i + 1]
        d_free = b["free_internal"] - a["free_internal"]
        d_used = used_cost(b) - used_cost(a)
        if d_free != -d_used:
            err.append(f"{SNAPS[i]}->{SNAPS[i + 1]}: free counter moved "
                       f"{d_free:+d} but used blocks (+4 B each) moved "
                       f"{d_used:+d}")
    if len(g["dtoa_cache"]) != 1:
        err.append(f"expected 1 dtoa_cache record, got {len(g['dtoa_cache'])}")
    else:
        c = g["dtoa_cache"][0]
        if c.get("dropped") != 0:
            err.append("dtoa_cache.dropped != 0")
        if not (isinstance(c.get("freelist"), list)
                and isinstance(c.get("p5s"), list)):
            err.append("dtoa_cache arrays missing")
    return err


def interval_diff(a, b):
    """Used blocks that appeared / disappeared between two snapshots."""
    ua, ub = used_set(a), used_set(b)
    return sorted(ub - ua), sorted(ua - ub)


def dtoa_objects(g):
    """address -> (label, expected payload) for the main task's dtoa cache,
    as the firmware read it at post_workload_setup."""
    s = g["snaps"][len(SNAPS) - 1]
    c = g["dtoa_cache"][0]
    out = {}
    if s["mp"]:
        out[s["mp"]] = ("_mprec", MP_BYTES)
    if s["mp_freelist"]:
        out[s["mp_freelist"]] = ("freelist[33]", FREELIST_BYTES)
    for k, a in c["freelist"]:
        out[a] = (f"Bigint k={k} (free list)", bigint_bytes(k))
    if s["mp_result"]:
        k = c["result_k"]
        out[s["mp_result"]] = (f"Bigint k={k} (_result)", bigint_bytes(k))
    for n, a in enumerate(c["p5s"]):
        out.setdefault(a, (f"Bigint (_p5s[{n}])", None))
    return out


def evaluate(text):
    """Return ([(id, status, detail)], [analysis lines])."""
    records = parse(text)
    res, lines = [], []
    errs = validate(records)
    res.append(("H1", "PASS" if not errs else "FAIL",
                "; ".join(errs) if errs else
                "schema valid; 7 snapshots complete; events match snapshots; "
                "accounting invariant holds on all 6 intervals"))
    if errs:
        return res, lines
    g = collect(records)
    sn = {i: g["snaps"][i] for i in range(len(SNAPS))}
    ev = sorted(g["event"], key=lambda e: e["seq"])
    probe, weight, _, act = ev

    for i in range(len(SNAPS)):
        s = sn[i]
        largest_raw = max([x[1] for x in s["blocks"] if not x[2]], default=0)
        lines.append(f"[{i}] {SNAPS[i]:24s} free {s['free_internal']:7d}  "
                     f"largest(API) {s['largest_internal']:7d}  largest(walk) "
                     f"{largest_raw:7d}  blocks {s['used_blocks']:3d} used / "
                     f"{s['free_blocks']:3d} free  walk {s['walk_us']} us")
    diffs = {}
    for i in range(len(SNAPS) - 1):
        add, rem = interval_diff(sn[i], sn[i + 1])
        diffs[i] = (add, rem)
        d = sn[i + 1]["free_internal"] - sn[i]["free_internal"]
        lines.append(f"{SNAPS[i]} -> {SNAPS[i + 1]}: free {d:+d}; "
                     f"+{[(hex(a), s) for a, s in add]} "
                     f"-{[(hex(a), s) for a, s in rem]}")

    def only(i, want_add, want_rem):
        add, rem = diffs[i]
        return sorted(add) == sorted(want_add) and \
            sorted(rem) == sorted(want_rem)
    ok = (only(0, [(probe["ptr"], probe["block_size"])], [])
          and only(1, [(weight["ptr"], weight["block_size"])], [])
          and only(2, [], [(probe["ptr"], probe["block_size"])])
          and only(4, [(act["ptr"], act["block_size"])], []))
    res.append(("H2", "PASS" if ok else "FAIL",
                "each allocation interval changes exactly its own block"
                if ok else "an allocation interval changed other blocks"))

    add, rem = diffs[3]
    objs = dtoa_objects(g)
    labelled = [(a, s, objs.get(a)) for a, s in add]
    dtoa_ok = (not rem and all(o is not None and o[1] in (None, s)
                               for a, s, o in labelled))
    drop = sn[3]["free_internal"] - sn[4]["free_internal"]
    cost = sum(s + TLSF_OVERHEAD for a, s in add)
    res.append(("H3", "PASS" if dtoa_ok and drop == cost else "FAIL",
                f"post_probe_free->pre_act_alloc: {drop} B in "
                f"{len(add)} new used blocks: " + ", ".join(
                    f"{hex(a)}+{s} {o[0] if o else 'UNATTRIBUTED'}"
                    for a, s, o in labelled)))
    a5, r5 = diffs[5]
    d5 = sn[5]["free_internal"] - sn[6]["free_internal"]
    res.append(("H4", "PASS" if not a5 and not r5 and d5 == 0 else "FAIL",
                f"post_act_alloc->post_workload_setup: {d5} B, "
                f"+{len(a5)}/-{len(r5)} used blocks"))
    hole = [x for x in sn[3]["blocks"]
            if not x[2] and x[0] <= probe["ptr"] < x[0] + x[1] + 64]
    res.append(("H5", "REPORT",
                f"probe {hex(probe['ptr'])}+{probe['size']} "
                f"(align {probe['ptr_align']}), weight arena "
                f"{hex(weight['ptr'])}+{weight['size']} "
                f"(align {weight['ptr_align']}), act arena "
                f"{hex(act['ptr'])}+{act['size']} (align {act['ptr_align']}); "
                f"free block covering the released probe: "
                f"{[(hex(a), s) for a, s, _ in hole]}; largest(API) "
                f"post_probe_free {sn[3]['largest_internal']} -> "
                f"post_act_alloc {sn[5]['largest_internal']}"))
    return res, lines


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    text = open(argv[1], "rb").read().decode("utf-8", "replace")
    res, lines = evaluate(text)
    for ln in lines:
        print(ln)
    for i, st, d in res:
        print(f"{st:6s} {i}  {d}")
    bad = any(st == "FAIL" for _, st, _ in res)
    print("OVERALL", "FAIL" if bad else "PASS (pass/fail items)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
