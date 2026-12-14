# Stage 2 prospective measurements -- fixed before the instrumented firmware exists

Written 2026-12-08, before any Stage 2 source change, build or run. These are separate
from the Stage 1 criteria. **Stage 1 C5 stays recorded as FAIL**; nothing here revises it.

"Internal heap" = `heap_caps_*(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)`. PSRAM stays disabled;
the run must show `heap_caps_get_total_size(MALLOC_CAP_SPIRAM) == 0`.

A "run window" is one `fe_model_run` call bracketed by
`heap_caps_monitor_local_minimum_free_size_start()` -> free sample -> timed call -> free sample
-> local-minimum read -> `..._stop()`. There are 366 run windows: 1 cold, 5 warm-up and 360 timed.

| ID | Measurement | Pass rule (or report-only) |
|---|---|---|
| P1 | Heap stability across repeated calls | PASS if `free_after == free_before` for all 366 windows **and** `free_before` has the same value at every window (no drift across the 366 calls). |
| P2 | Minimum free internal heap during inference | PASS if `local_min == free_before` for all 366 windows, i.e. no allocation by any task inside any inference window, even transiently. Value reported. |
| P3 | Largest contiguous free internal block | Report-only: sampled at the phases and after each window of 30 runs. |
| P4 | Main-task stack headroom | PASS if the high-water mark after the workload is >= 1,024 B (12.5% of 8,192), with units established at runtime (`sizeof(StackType_t)`). Values before and after the workload reported. |
| P5 | Cold-start latency | Report-only: first `fe_model_run` after load, then 5 warm-up latencies, against the 360 timed runs. |
| I1 | Instrumentation did not change inference | PASS if all 36 raw outputs printed by the existing `FERRITE_JSON` window lines are textually identical to Stage 1 `device_raw.log`. |
| I2 | Host agreement still holds | PASS if max abs(device - host_ref/femd_exact_run_devcfg.log) <= 1e-4 and 12/12 signs agree. |
| I3 | Instrumentation self-consistency | PASS if the log validates against the schema (`acousticferrite/check_device_log.py`), the C summary matches recomputation from the per-run arrays, and monitor start/stop failures == 0. |

## Interpretation rule

No single measurement establishes "no leak". P1 shows no net change per call over 366 calls.
P2 shows no transient allocation within the calls. Together, and with stable phase samples
(P3), they show only that **this workload, on this input bank, made no heap allocations
during inference**. They do not cover other inputs, longer runs, or allocations outside the
internal-heap capability set.
