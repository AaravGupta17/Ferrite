# Toolchain and dependency manifest — ESP32-S3 validation release candidate

These are the versions used to produce the validated ESP32-S3 results (2026-12-08) and the release artifacts. "Required" means the reproduction protocol expects exactly this version. "Used" means it is what we ran; other versions are expected to work, and any difference should be reported.

## Device build

| Component | Version | Status | Notes |
|---|---|---|---|
| ESP-IDF | **v5.4.4** | required | CI's compile check uses the Docker image `espressif/idf:v5.4.4` (the same IDF release). The validated firmware was built with a native install, not in that image |
| Xtensa GCC | **14.2.0**, `esp-14.2.0_20260121` | required (pinned by ESP-IDF v5.4.4 `tools/tools.json`) | installed by `install.sh esp32s3` |
| CMake (IDF) | 3.30.2 | used | from the IDF tool set |
| Ninja (IDF) | 1.12.1 | used | from the IDF tool set |
| esptool | v4.14.0 | used (ships with IDF v5.4.4) | |
| IDF Python | 3.13.17 | used | |
| `sdkconfig.s3` | LF-normalised sha256 `f73e73aed04ea520aad0d587134bfc4e29dd54ffff7efb9e60057e288ecec274`. The validated Windows build's CRLF bytes: `b443d6660ead79bf270afbb2e6e02c119e11dd963b012d512320eeb25647c525`. | required | `acousticferrite/firmware/sdkconfig.s3`. The IDF rewrites it with platform line endings. |

Key configuration in `sdkconfig.s3`:
* target esp32s3, CPU 240 MHz;
* flash DIO 80 MHz, configured size 2 MB;
* partition table "single factory app, large" (factory app at 0x10000, 1,500 KiB);
* PSRAM disabled;
* console UART0 at 115200 baud;
* `-O2` (`CONFIG_COMPILER_OPTIMIZATION_PERF`).

Ferrite device ceilings (`idf/ferrite/config/config.h`):
* `FERRITE_MAX_DIMS` 4;
* `FE_MAX_NODES` 48;
* `FE_MAX_TENSORS` 96;
* `FE_MAX_ALLOCS` 96;
* `FERRITE_PLANNER_ALIGN` 4.

## Host build and tests

| Component | Version used | Status |
|---|---|---|
| C compiler | GCC 15.2.0 (MinGW-w64, Windows 11 x86-64) | any C11 GCC or Clang; MSVC is rejected |
| CMake / Ninja | 4.4.2 / 1.13.2 (CLion bundle) | CMake ≥ 3.16 |

The CI configuration (`.github/workflows/ci.yml`) additionally builds on Linux with sanitizers, TSan, coverage and libFuzzer.
**The validated tree has not been through CI**, because it was never pushed.

## Model pipeline (only needed to regenerate artifacts)

| Component | Version | Notes |
|---|---|---|
| Python | 3.13.17 | |
| torch | 2.9.1 (CPU wheel) | TorchScript ONNX exporter (`dynamo=False`), deprecated upstream |
| onnx | 1.23.0 | |
| onnxruntime | 1.30.0 | cross-check only |
| numpy | 2.5.5 | |
| full pin list | `acousticferrite/requirements-export.txt` | |

## Validation tools

| Tool | Requirement |
|---|---|
| `acousticferrite/validation/capture.py` | Python ≥ 3.11, pyserial 3.5 (`acousticferrite/requirements-validation.txt`) |
| `check_device_log.py`, `check_heap_layout.py`, their tests, `make_expected_outputs.py`, `make_source_manifest.py` | Python ≥ 3.11 standard library only. `make_source_manifest.py` also calls `git` read-only. |
| `femd_bank_run.c` (host reference) | the host C compiler above |

## Determinism of artifact regeneration

| Step | Input → output | Determinism |
|---|---|---|
| Export | `measurements/micro-trained.pt` → `micro_trained.onnx` (`1c8ab7f2…`) | Byte-identical across repeated runs **with the pinned torch/onnx versions** (verified twice on 2026-12-08: from the working tree and from the proposed snapshot). Not expected to be stable across torch or onnx versions: the serialised graph can change even when it computes the same function. |
| Compile | `micro_trained.onnx` → `acoustic_model.femd` (`18b6fad0…`) + `.femd.h` | Byte-identical across repeated runs **with the same Ferrite source**: verified from a clean HEAD export, the working tree and the proposed snapshot, all with GCC 15.2.0 MinGW. Ferrite's compiler and planner use no randomness or wall-clock input. Also byte-identical from a fresh clone at `93ff0ca` built with GCC 15.2.0 on Linux (WSL2 Ubuntu 26.04; 2026-12-09/10 reproducibility audit). No other compiler or OS has been tried. |
| Header | `.femd.h` | LF-normalised sha256 `fc67e873b2105173460bd0493467462eea0fc89dadd609c0c71f2718e7734490`. The raw hash depends on the platform's line endings (the Windows build writes CRLF). |
| Firmware | sources + `.femd.h` + `sdkconfig.s3` → app image | **Not** byte-reproducible across machines: build paths and the app descriptor are embedded. Check equivalence at the level of the embedded model and test-bank symbols plus the Ferrite library's code sections (see `REPRODUCE.md`). |
