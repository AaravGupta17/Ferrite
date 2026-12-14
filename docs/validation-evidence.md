# Validation evidence index

This page lists the evidence behind the v0.1.0 claims. It records what each piece of evidence shows and what it does not show. The release tree was assembled from commit `93ff0ca` of the authors' development repository (see `PROVENANCE.md`).

**Where the evidence is.**

* **In this repository.** Files with a repository path below, for example the raw device logs, the criteria fixed before the runs and the reference manifests in `acousticferrite/validation/reference/`.
* **In the authors' unpublished evidence archive.** Items marked *unpublished archive: …* are folders in the authors' evidence archive, which is **not published** and is not part of this repository. They cannot be checked from this repository. Each folder carries its own `SHA256SUMS.txt` or `MANIFEST.sha256`. The authors can provide them on request.

**No result on this page is an independent reproduction.** Every run was made by the authors.

## 1. ESP32-S3: hardware runs (one board)

Every device run used the same physical board (ESP32-S3 QFN56 rev v0.2, 16 MB flash, PSRAM not used), the same model (AcousticLeakNet-Micro) and the same 12 synthetic windows.

There are two firmware builds:
* **2026-12-08 runs.** Firmware built on 2026-12-08, before the release was assembled, from development commit `1ae3d3b` plus uncommitted changes (app version `1ae3d3b-dirty`).
* **2026-12-14 run.** Firmware built on 2026-12-13 (UTC) with ESP-IDF v5.4.4 from a clean checkout of the release source tree (app image sha256 `8a3a384e…`). The 74 files the firmware is built from match the reference manifest shipped in this tree (`validated_source_manifest_lf.tsv`).

| Run | What it shows | Result | Evidence |
|---|---|---|---|
| Stage 1 (2026-12-08) | Unmodified firmware against criteria C1–C6, fixed before the run | C1–C4 and C6 pass. C5 fails as written because the criterion was mis-specified; the verdict was kept. Max \|device − host\| 1.140e-05 | `acousticferrite/validation/reference/stage1_RESULT.md`, `stage1_device_raw.log`; unpublished archive: `esp32s3-stage1-2026-12-08` |
| Stage 2 (2026-12-08) | Instrumented firmware, per-call criteria fixed in advance (I1–I3, P1–P5) | I1–I3 and P1, P2, P4 pass. P3 and P5 are reported values. Free heap is constant at 253,940 B over 366 calls. Mean latency 47,365.8 µs | `reference/stage2_device_raw.log`, `stage2_PROSPECTIVE_CRITERIA.md`, `expected_outputs.csv`; unpublished archive: `esp32s3-stage2-2026-12-08` |
| Stage 2 repeat (2026-12-08) | Same board and image, one more boot by EN reset (not a power cycle) | Every pass criterion passes again. Outputs are identical. Per-call latency is within 5 µs of Stage 2 | unpublished archive: `esp32s3-stage2-repeat-2026-12-08` |
| Heap layout (2026-12-08) | Instrumentation variant. It is not the release firmware | Reported separately | `reference/heaplayout_*`, `main.c.heaplayout`; unpublished archive: `esp32s3-heaplayout-2026-12-08` |
| **Release-source firmware (2026-12-14)** | Firmware built from the release source, flashed (verify_flash: all 3 regions match) and checked with the unchanged step-7 checker (`docs/esp32s3/REPRODUCE.md`) against the Stage 2 reference log | **OVERALL PASS.** I1: 12/12 windows print identical raw outputs. I2: max \|device − host\| 1.140e-05, signs agree, all finite. I3 passes. P1: free heap constant at 253,788 B over 366 calls. P2: no transient dips. P3 and the plan and arena values are identical to Stage 2. P4: 4,232 of 8,192 B stack free. P5: mean latency 47,365.9 µs (+0.0002%); each window's median within ±0.001% of Stage 2; window 10 slowest in both | unpublished archive: `esp32s3-v3-hw-20261214T141246Z` (run), `v3-phaseB-20261213T212929Z` (build) |

**The 152 B heap offset.** Free heap in the 2026-12-14 run is 152 B lower than in Stage 2, and constant across every call, so P1 passes as written. `REPRODUCE.md` documents this offset: the pre-load → pre-workload drop depends on newlib's `dtoa` cache, whose size depends on the printed load time. The 2026-12-14 run printed `load time 1.80 ms` and Stage 2 printed `1.81 ms`. The drop was 98,088 B against 97,936 B, a difference of exactly 152 B.

**Not shown:** other boards, power cycles, temperatures, models or input distributions.

## 2. ESP32-S3: build-level checks (no device)

| Check (date) | What it shows | Result | Evidence |
|---|---|---|---|
| Reproducibility audit (2026-12-09/10) | `docs/esp32s3/REPRODUCE.md` steps 1–4 from a fresh Linux clone at `93ff0ca` | Steps 1–4 pass. FEMD and header regenerate byte-identically on Linux GCC 15.2. The host reference differs from the MinGW reference log by at most 4.8e-06 (within tolerance) | unpublished archive: `esp32s3-repro-audit-20261209T184844Z` |
| Post-commit firmware rebuild (2026-12-10) | Firmware built from a fresh clone at `93ff0ca` with the validated ESP-IDF 5.4.4 install, compared with the Stage 2 firmware | All five comparisons pass: 133/133 Ferrite functions and both dispatch tables are identical (`check_ferrite_code.py` PASS); embedded model and test-bank data identical; configuration and flags identical; 0 warnings. The image is 16 B larger, from its embedded path and version string. This image was not flashed | unpublished archive: `rebuild-20261210-061143` |
| Release-source firmware build (2026-12-13) | The firmware flashed on 2026-12-14 (section 1), built with ESP-IDF v5.4.4 from a clean checkout of the release source | 1076/1076 build steps, 0 warnings. FEMD and test-bank symbols identical to Stage 2. `check_ferrite_code.py`: 133/133 functions `SAME_RAW`, both dispatch tables `SAME`, OVERALL PASS. `sdkconfig` and all 57 Ferrite translation units' flags identical. The app is 32 B larger than Stage 2, all in one embedded source path | unpublished archive: `v3-phaseB-20261213T212929Z` |
| Code checker (2026-12-10) | `check_ferrite_code.py` and its reference manifest | 36 tests (1 optional, skipped by default). Tested on Windows only | `acousticferrite/validation/check_ferrite_code.py`, `test_check_ferrite_code.py`, `reference/ferrite_code_stage2.json` |

## 3. Host (x86-64)

| Evidence | What it shows | Where |
|---|---|---|
| Release AVX2 MatMul 256³, paired, protocol written before the run (2026-12-10) | 2.444× (95% CI 2.408–2.471×) over the `-O3` auto-vectorised naive loop. One kernel and one host (i5-1035G7, WSL2). Every statistic was recomputed separately from the raw samples by the authors, and matched. The protocol is not published | `docs/benchmarks.md`; unpublished archive: `avx2-release-benchmark-20261209T183338Z` (protocol), `avx2-release-benchmark-run-20261210T013212Z` (run), `avx2-release-benchmark-audit-20261210T013748Z` (recomputation) |
| Withdrawn 13.4× | It came from a sanitizer build with the baseline at `-O0`. Do not quote it | `docs/benchmarks.md` |
| Golden comparison against ONNX Runtime | 14 models within `atol`/`rtol` 1e-4 (`atol` 1e-6 for the AcousticLeakNet logits). The CI `golden` job does not install `torch`, so it compares 12 and reports the two PyTorch-exported models as `SKIP`. All 14 passed in a local Linux run with torch 2.15.0 (2026-12-14) | `tools/golden_compare.py`, `.github/workflows/ci.yml`; unpublished archive: `v4-staging-20261214T144453Z` |
| Host test suite on the release tree (2026-12-14, local) | Windows MSYS2 UCRT64 GCC 16.2 Release: 45/45. Linux GCC and Clang, Debug with ASan/UBSan and coverage: 44/44 each, 0 warnings. Line coverage 92.6% (GCC) and 92.5% (Clang). libFuzzer, the CI job's steps for 120 s: 49,300 runs, 0 crashes. These are local reproductions of the CI jobs, **not GitHub Actions runs** | unpublished archive: `v4-staging-20261214T144453Z` |
| Host test suite at `93ff0ca` | 44/44 on Linux x86-64 Release, from a fresh clone (reproducibility audit, above) | unpublished archive: `esp32s3-repro-audit-20261209T184844Z` |
| AcousticLeakNet latency against ONNX Runtime (2026-12-14) | Release, one thread, three alternating runs on one Intel Core i5-1035G7 laptop: Ferrite 10.8–12.1 ms, ONNX Runtime 1.30.0 5.0–6.1 ms, so ONNX Runtime was 1.8–2.2× faster. One model, one machine. The earlier Ryzen 5 5600 figures (2.42 against 1.06 ms) are withdrawn: no raw output was kept | `docs/benchmarks.md`; unpublished archive: `v4-website-evidence-cleanup-20261214T160433Z` (`runs/bench_model_*.out`, `runs/bench_ort_*.out`) |
| MNIST accuracy (2026-12-14) | 97.52% (9752/10000) from `mnist_eval` with the shipped `tests/mnist.onnx` on the canonical t10k files (MD5-checked). `demo_mnist`: 10/10 on the embedded samples | unpublished archive: `v4-website-evidence-cleanup-20261214T160433Z` (`runs/mnist_eval.out`, `runs/demo_mnist.out`, `mnist/md5.txt`) |
| Planner figures for AcousticLeakNet (2026-12-14) | 896.00 KB planned against 1153.69 KB without reuse (22.3%), identical in three runs. M=1 GEMV: tiled AVX2 0.3–0.4× of the `-O3` loop | unpublished archive: `v4-website-evidence-cleanup-20261214T160433Z` (`runs/bench_model_*.out`) |
| ESP32-WROOM-32 MLP (2026-09) | 690 µs/inference; output equal to the host to 5 decimal places | `docs/results/results-esp32.json` (historical; see `docs/results/README.md`) |

## 4. Open items

* **No independent reproduction** on another board or host.
* **No GitHub Actions run on the release tree yet.** Its jobs were reproduced locally (section 3), except: the `windows` job (MSYS2 UCRT64 was used locally; CI uses MINGW64), and the `esp` job in its `espressif/idf:v5.4.4` container (a native ESP-IDF v5.4.4 build of `idf/demo` passed instead). The `pi` job is experimental and known to fail.
* **Checker platform.** `check_ferrite_code.py` has been tested on Windows only.
* **Evidence archive not published.** The archive folders above are referenced by name only.
