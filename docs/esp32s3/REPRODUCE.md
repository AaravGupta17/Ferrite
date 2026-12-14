# Reproducing the ESP32-S3 validation

This page reproduces, on your own ESP32-S3, the results the Ferrite authors measured on 2026-12-08 and again on 2026-12-14.

**Scope and status:**
* The results cover **one physical ESP32-S3 board, one model** (AcousticLeakNet-Micro, a 28-node 1-D CNN; it is a runtime workload, not a leak detector) **and a 12-window synthetic input bank**.
* They were produced by the authors. **No independent reproduction has been reported yet.**
* **Provenance.**
  * The reference runs (Stage 1 and Stage 2, 2026-12-08) used firmware built before the release was assembled, from development commit `1ae3d3b` plus uncommitted changes (`1ae3d3b-dirty`). The reference log used in step 7 comes from Stage 2.
  * On 2026-12-14, firmware built from a clean checkout of the release source with ESP-IDF v5.4.4 was flashed to the same board. The unchanged step-7 checker gave **OVERALL PASS** against the Stage 2 reference. The raw outputs were identical on all 12 windows, and the free heap was constant at 253,788 B: 152 B below Stage 2, an offset explained under step 7.
  * Details: `docs/validation-evidence.md`. How this release tree maps to the development history: `PROVENANCE.md`.

Versions: `docs/esp32s3/TOOLCHAIN.md`. Artifact format: `docs/FEMD_FORMAT.md`.

## 0. What you need

* An ESP32-S3 board with ≥ 4 MB flash, and a USB-UART bridge with DTR/RTS auto-reset (or a BOOT button).
* A Linux, macOS or Windows host with git, a C11 compiler (GCC or Clang), CMake ≥ 3.16, Ninja and Python ≥ 3.11.
* ESP-IDF **v5.4.4**.

Steps 1–4 need no hardware. Steps 5–7 need the board.

## 1. Check out and verify the source

```sh
git clone https://github.com/AaravGupta17/Ferrite.git ferrite && cd ferrite
git checkout v0.1.0
git status --porcelain            # must be empty
python3 acousticferrite/validation/make_source_manifest.py . > /tmp/manifest.tsv
```

* Run `make_source_manifest.py` after step 3 (it also hashes the generated `acoustic_model.femd` and `.femd.h`).
* Compare the first two columns: `diff <(cut -f1,2 acousticferrite/validation/reference/validated_source_manifest_lf.tsv) <(cut -f1,2 /tmp/manifest.tsv)`.
  The only expected output is one added row: `> acousticferrite/firmware/sdkconfig.s3 f73e73aed04ea520aad0d587134bfc4e29dd54ffff7efb9e60057e288ecec274`. That is the pinned configuration, added to the repository with this release; at validation time it lived outside the tree. Any other line is a D-src deviation.
* The third column records the state of each file relative to the commit the validation was run on. It is expected to differ.

## 2. Host build and tests

```sh
cmake -S . -B ../ferrite-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFERRITE_SANITIZE=OFF
cmake --build ../ferrite-build
ctest --test-dir ../ferrite-build --output-on-failure
```

* **Expected:** all entries pass. The count is platform-dependent:
  * 45 on Windows/MinGW x86-64 (includes `test_windows_header`);
  * 44 on Linux x86-64 with AVX2;
  * one fewer again without AVX2 (`test_simd`).
* The default configuration (Debug, ASan/UBSan) is also expected to pass. CI runs it.
* Note: the tests run with the source root as working directory, and `test_artifact` writes eight git-ignored files `tests/test_artifact*.femd` into the checkout.

## 3. Verify and regenerate the model artifacts

The release ships both artifacts in `acousticferrite/artifacts/`:

```sh
(cd acousticferrite/artifacts && sha256sum -c SHA256SUMS)
#   acoustic_model.femd: OK   (81,708 B, 18b6fad0d1f13be61645b5c79791ea06ad69edeb21b4fcadaad009415a8fe84c)
#   micro_trained.onnx:  OK   (84,086 B, 1c8ab7f28421a115c9835650c03d9a1ee1686918803b8f858c6d62c3b3c8fd89)
```

Generate the firmware header from the ONNX file. This is deterministic for a given Ferrite source; the header is not stored in git.

```sh
../ferrite-build/ferrite_compile acousticferrite/artifacts/micro_trained.onnx \
    acousticferrite/firmware/main/acoustic_model.femd \
    --target esp32 --symbol acoustic_model_femd --emit-header
cmp acousticferrite/firmware/main/acoustic_model.femd acousticferrite/artifacts/acoustic_model.femd   # must match
```

`acoustic_model.femd.h` must have LF-normalised sha256 `fc67e873b2105173460bd0493467462eea0fc89dadd609c0c71f2718e7734490`.

**Optional: regenerate the ONNX file from the checkpoint.** This depends on the pinned torch/onnx versions; see `TOOLCHAIN.md`.

```sh
python3 -m venv ../venv-export && . ../venv-export/bin/activate
pip install -r acousticferrite/requirements-export.txt --extra-index-url https://download.pytorch.org/whl/cpu
cd acousticferrite && python export_onnx.py --base 6 --signal-length 512 \
    --weights measurements/micro-trained.pt --out /tmp/micro_trained.onnx && cd ..
sha256sum /tmp/micro_trained.onnx       # 1c8ab7f2… with the pinned versions
```

A different ONNX hash from different package versions is a deviation to report, not necessarily an error. Always build the firmware from the shipped ONNX/FEMD.

## 4. Host reference outputs (no hardware)

```sh
sh acousticferrite/validation/build_hostref.sh ../ferrite-build/femd_bank_run
../ferrite-build/femd_bank_run acousticferrite/artifacts/acoustic_model.femd > /tmp/host_ref.log
python3 acousticferrite/validation/compare_host_ref.py /tmp/host_ref.log \
    acousticferrite/validation/reference/host_reference_femd_bank_run_devcfg.log
```

This runs Ferrite on the host with the **device configuration** (ceilings, planner alignment 4) and `fe_model_load_mem`, as the firmware does.

* Judge the result numerically, not textually. `compare_host_ref.py` exits 0 when the same windows are present and every value is finite; it reports the maximum difference without judging it. Acceptable agreement is a maximum difference within the I2 tolerance of **1e-4** (step 7). Textual identity is not expected across compilers, operating systems or C libraries.
* Ours, built with GCC 15.2.0 under MinGW (the reference log's toolchain), is textually identical to the reference log. An earlier host build differed by up to 1.3e-05 (unexplained), so treat about 1e-5 as observed host-to-host variation.

## 5. Build the firmware (ESP-IDF v5.4.4)

```sh
. $IDF_PATH/export.sh
export IDF_COMPONENT_MANAGER=0
B=$PWD/../acoustic_s3 && mkdir -p "$B"
cp acousticferrite/firmware/sdkconfig.s3 "$B/sdkconfig.s3"
(cd acousticferrite/firmware && \
 idf.py --no-ccache -B "$B" -D SDKCONFIG="$B/sdkconfig.s3" -D IDF_TARGET=esp32s3 reconfigure && \
 ninja -C "$B" all && \
 idf.py --no-ccache -B "$B" -D SDKCONFIG="$B/sdkconfig.s3" size)
tr -d '\r' < "$B/sdkconfig.s3" | sha256sum   # must be f73e73ae…c274 (configure must not change it)
```

The IDF writes `sdkconfig` with the platform's line endings. Compare LF-normalised hashes: `f73e73aed04ea520aad0d587134bfc4e29dd54ffff7efb9e60057e288ecec274`. The validated Windows build's CRLF file was `b443d666…c525`.

Expected:
* no compiler warnings;
* app size 381,840 B for the reference build (yours may differ by a few bytes through embedded paths and version strings; the authors' 2026-12-14 release build was 381,872 B, 32 B larger because of one longer embedded source path).

Check the embedded data with any ELF tool. `python3 acousticferrite/validation/elf_symbol_sha256.py "$B/acoustic_micro.elf" acoustic_model_femd test_bank` must print:

| Symbol | Size | sha256 |
|---|---|---|
| `acoustic_model_femd` | 81,708 | `18b6fad0d1f13be61645b5c79791ea06ad69edeb21b4fcadaad009415a8fe84c` |
| `test_bank` | 49,152 | `0597b0cbea5bfe57009345fa82aafb80f30375762d10743c874788c6cc12a42b` |

Image hashes are **not** expected to match ours: build paths and the app descriptor are embedded. Reference: app `f2adadd5…7548`, ELF `7f3e0fb0…05b3`.

Instead, compare the Ferrite library code in your build with ours (Python standard library only, no board):

```sh
python3 acousticferrite/validation/check_ferrite_code.py check \
    --elf     "$B/acoustic_micro.elf" \
    --archive "$B/esp-idf/ferrite/libferrite.a"
```

* **Exit status:** 0 `OVERALL PASS`, 1 `OVERALL FAIL`, 2 `OVERALL INCONCLUSIVE`.
* **Expected:** PASS. Every one of the 229 library functions is accounted for: 133 linked functions match (`SAME_RAW`, `SAME_SYMBOLIC` or `SAME_AFTER_PATH_NORMALISATION`), and 96 are `UNLINKED_AS_EXPECTED`. The dispatch tables `k_fns` and `k_scalar_ops` report `SAME`.
* **FAIL** names the differing function or table entry.
* **INCONCLUSIVE** most often means a different toolchain or ESP-IDF version (the `PRECOND FAILED` line says which).
* **Scope:** a PASS covers the Ferrite library, its two dispatch tables and the values it loads. It does **not** show that `main.c`, ESP-IDF, the model data or the complete firmware are equivalent.
* Details and the list of unlinked functions: `acousticferrite/validation/README.md`. The checker has been tested on Windows only.

## 6. Flash and capture

```sh
cd "$B"
python -m esptool --chip esp32s3 -p <PORT> -b 921600 write_flash \
    --flash_mode dio --flash_freq 80m --flash_size 2MB \
    0x0 bootloader/bootloader.bin 0x8000 partition_table/partition-table.bin 0x10000 acoustic_micro.bin
python -m esptool --chip esp32s3 -p <PORT> verify_flash \
    0x0 bootloader/bootloader.bin 0x8000 partition_table/partition-table.bin 0x10000 acoustic_micro.bin
cd -
pip install -r acousticferrite/requirements-validation.txt
python3 acousticferrite/validation/capture.py <PORT> device_raw.log 120
sha256sum device_raw.log && chmod a-w device_raw.log
```

* This overwrites the board's flash.
* If the board does not enter download mode automatically: hold BOOT, tap EN, release BOOT.
* `capture.py` resets the board through RTS (EN) with DTR (IO0) high, records raw bytes until `done.`, and never overwrites an existing file. The reference capture is 21,498 B and takes about 20 s.
* Do not touch the board during the run. Hash the log before running anything on it.

## 7. Check the log

```sh
python3 acousticferrite/check_device_log.py device_raw.log \
    --stage1 acousticferrite/validation/reference/stage2_device_raw.log \
    --host   acousticferrite/validation/reference/host_reference_femd_bank_run_devcfg.log
python3 acousticferrite/validation/make_expected_outputs.py device_raw.log \
    acousticferrite/validation/reference/host_reference_femd_bank_run_devcfg.log
```

The criteria were fixed before our runs (`validation/reference/stage2_PROSPECTIVE_CRITERIA.md`) and are applied unchanged. That file names its inputs by their names at the time; see `acousticferrite/validation/README.md` for the shipped file names.

"Stage 2" is the reference run (2026-12-08). "Release build" is the 2026-12-14 run of firmware built from the release source, on the same board, checked with this command unchanged.

| ID | Criterion | Stage 2 (reference) | Release build (2026-12-14) |
|---|---|---|---|
| I1 | raw outputs textually identical to the reference log (`--stage1`) | reference | 12/12 windows identical |
| I2 | max \|device − host\| ≤ **1e-4**; 12/12 detection signs agree; all finite | 1.140e-05 (window 9) | 1.140e-05 |
| I3 | log schema valid; summaries recompute; monitor failures 0; PSRAM 0 | pass | pass |
| P1 | free internal heap identical before and after each of 366 inference calls; constant across calls | 0 B change; 253,940 B every call | 0 B change; 253,788 B every call (−152 B offset; see below) |
| P2 | no transient heap dip inside any call | none | none |
| P3 | largest free block (report) | 286,720 → 192,512 → 98,304 B | identical |
| P4 | main-task stack high-water mark after the workload ≥ 1,024 B free | 4,232 of 8,192 B | 4,232 of 8,192 B |
| P5 | latency (report) | cold 47,067 µs; timed mean 47,365.8 µs (min 46,299, max 51,518); window 10 slowest (median 51,068 µs) | cold 47,072 µs; timed mean 47,365.9 µs (min 46,299, max 51,538); window 10 slowest; every window's median within ±0.001% of Stage 2 |

**I1 on another board.** A failure of I1 alone on a different board is a deviation to report, not a failed reproduction. The checker does not apply this rule: any FAIL, I1 included, makes it print `OVERALL FAIL` and exit 1. If I1 is the only FAIL, report the run as a deviation.

Exact for the same artifact and firmware: planned activations 79,872 B; arena peak 81,380 B; weight arena 1,456 B (probe 93,324 B).
Heap totals depend on the IDF build and the chip; a constant offset from ours is expected. The pre-load → pre-workload drop should be 97,936 B ± 152 B.
The ±152 B is newlib's `dtoa` cache, which depends on the printed load time.
The 2026-12-14 release-build run shows exactly this: it printed `load time 1.80 ms` (Stage 2: `1.81 ms`), its drop was 98,088 B (Stage 2: 97,936 B), and its free heap was 152 B lower than Stage 2 on every call.

History, preserved as recorded:
* **Stage 1** used the unmodified firmware and pre-registered criteria C1–C6 (`validation/reference/stage1_RESULT.md`).
  * C1–C4 and C6 passed. Its max device–host difference was the same 1.140e-05.
  * **C5 failed as written**: the criterion was mis-specified. It compared heap before allocating the arenas with heap while they were still held.
  * Stage 2's per-call criteria P1/P2 replaced it **for later runs**. The Stage 1 verdict was not changed.
* **Heap-layout run:** `validation/reference/heaplayout_*`, `main.c.heaplayout`. It is instrumentation only (not the release firmware). Criteria H1–H4 passed.

## 8. Report

Fill in `docs/esp32s3/DEVIATION_REPORT_TEMPLATE.md`, one copy per run. Classify each deviation:
* **D-src:** tree or artifact differs from the manifest. Stop: this is not a reproduction of our build.
* **D-env:** different chip revision, board, IDF, toolchain or host. This includes `check_ferrite_code.py` INCONCLUSIVE because of a toolchain or IDF precondition. Report a `check_ferrite_code.py` FAIL with a clean step 1 and matching `sdkconfig.s3` hash as D-env too, with its output.
* **D-num:** outside the tolerance, a sign flip, or non-finite output.
* **D-mem:** P1/P2/P4 fail, or plan/arena values differ.
* **D-lat:** latency more than ±2% from ours, or a different slowest window.
* **D-proc:** a step on this page that was wrong, unclear or impossible as written.

Send it as an issue on https://github.com/AaravGupta17/Ferrite/issues, attaching:
* the raw log and its sha256;
* the checker output;
* the `check_ferrite_code.py` output (step 5);
* the `verify_flash` output;
* `sdkconfig.s3` after configure;
* the `size` output;
* the source manifest;
* your board and chip revision.

Report passes as well as deviations.
