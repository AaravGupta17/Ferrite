# Heap-layout experiment -- measurements fixed before the instrumented firmware runs

Written 2026-12-08 after the source change and before any flash or run. Separate from the Stage 1
and Stage 2 criteria; **Stage 1 C5 stays a historical FAIL** and nothing here revises Stage 1 or
Stage 2 results. Evaluated by `acousticferrite/check_heap_layout.py` (new) and the unchanged
`acousticferrite/check_device_log.py` (byte-identical to the Stage 2 evidence copy).

"Internal heap" = `MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT`, as in Stage 2.

| ID | Measurement | Rule |
|---|---|---|
| H1 | Record validity and walk completeness | PASS if the heaplayout schema validates: 7 snapshots taken once each, 4 events in the order alloc probe / alloc weight_arena / free probe / alloc act_arena, no pool overflow or dropped records, every walked block stored and printed, block arrays equal the snapshot totals, every block inside a heap, and between every consecutive pair of snapshots `delta free_internal == -delta sum(used payload + 4)`. |
| H2 | Allocation intervals touch only their own block | PASS if pre_probe->post_probe adds only the probe block, post_probe->post_weight adds only the weight-arena block, post_weight->post_probe_free removes only the probe block, and pre_act->post_act adds only the activation block. A FAIL means another task allocated or freed internal heap inside one of those intervals. |
| H3 | The bytes allocated between `post_load` and `pre_workload`, excluding the activation arena | PASS if every used block that appears between post_probe_free and pre_act_alloc is a newlib dtoa object of the main task, identified **by address** from `__getreent()->_mp` (struct _mprec, 16 B), `_mp->_freelist` (33 x 4 = 132 B) and the Bigints on the freelists / `_result` / `_p5s` (24 + (2^k - 1) x 4 B), and the free-counter drop equals their size + 4 B each. Report the total. |
| H4 | Workload setup allocates nothing | PASS if post_act_alloc->post_workload_setup changes no used block and no byte of the free counter. |
| H5 | Layout | Report only: addresses, requested sizes, TLSF block sizes and pointer alignment of probe, weight arena and activation arena; the free block left where the probe was; largest free block at each snapshot. |
| S2 | Stage 2 measurements still hold | I1, I2, I3, P1, P2, P4 PASS under the unchanged Stage 2 checker, with `--stage1` and `--host` as in Stage 2. |

## Predictions recorded before the run (from source and host replay; not device evidence)

* H3 total: **216 B** = _mprec 20 + freelist 136 + Bigint k=1 32 + Bigint k=0 28 (each
  size + 4 B header), created by the first `%.1f` (`copied to RAM ... %`) after the load.
  Exception: if this boot's load time in microseconds ends in 5, `%.2f` of `load_ms` lands on
  a decimal tie, dtoa leaves its fast path, and the cache grows further -- 368 B for 192 and
  280 B for 8 of the 200 such values between 1,000 and 2,999 us (`dtoa_replay/sweep_load_us.txt`).
  This build's load_ms includes the cost of snapshots 0-3, so its value differs from Stage 2.
* H2, H4: PASS.

## What a result can and cannot show

One boot, one board, the same 12-window bank. H3 identifies what allocated the bytes in this
build; the 152 B Stage 1/Stage 2 difference is explained by the host replay of the same newlib
source against the load times both logs printed (1.805 ms vs 1.806 ms). Reproducing the 368 B
case on the device would need a boot whose load time ends in 5 us; this run is not designed to.
The instrumentation adds ~8 KB of .bss, which moves the heap start and therefore every address;
addresses here are not those of the Stage 2 image.
