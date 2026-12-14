# ESP32-S3 Stage 1 run -- 2026-12-08

Board: ESP32-S3 QFN56 rev v0.2, 16 MB Boya flash, 8 MB PSRAM (disabled), COM5 (CH343).
Firmware: acoustic_micro 1ae3d3b-dirty, IDF v5.4.4, bin sha256 cbb541d2...6f131 (unmodified main.c).
Artifact: acoustic_model.femd sha256 18b6fad0...e84c. Reference: host_ref/femd_exact_run_devcfg.log.

Criteria (fixed in Stage 0; compare.py written and hashed before flashing):
- C1 load/run FE_OK ............ PASS
- C2 max|dev-host| <= 1e-4 ..... PASS (1.140e-05; max rel 1.873e-06)
- C3 12 detection signs agree .. PASS
- C4 non-finite outputs = 0 .... PASS
- C5 heap before == after ...... FAIL as written. Criterion was mis-specified: the firmware samples
  "before" prior to allocating its arenas and "after" while both are still held (never freed by design).
  Delta 98,088 B = activation arena 96,256 + weight arena 1,456 + 376 B allocator overhead/alignment.
  This run therefore cannot show presence or absence of a per-inference leak.
- C6 act arena peak <= 96,256 .. PASS (81,380)
Overall per the literal criteria: FAIL (C5). Numerical/functional validation: PASS.

Measured: load 1.805 ms (two passes); latency mean 47,366.5 us, min 46,300, max 51,469 (12 x 30 runs,
after 5 warm-ups); weight arena 1,456 B (probe 93,324); planned 79,872 B; heap at app start 358,064 B,
largest block 294,912 B.
Not measured: stack high-water mark, minimum free heap during inference, cold first-inference latency.
