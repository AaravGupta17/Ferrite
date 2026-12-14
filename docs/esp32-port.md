# ESP32 port

Target: the ESP32 family. Verified on an ESP32-WROOM-32 (dual-core Xtensa
LX6, 520 KB SRAM, no PSRAM); the component also builds for ESP32-S3
(Xtensa LX7, SRAM + PSRAM), which is what CI compiles. Models arrive as
FEMD artifacts (`ferrite-compile`), never as `.onnx`.

ESP32-S3 hardware results for one model, and how to reproduce them:
[`esp32s3/REPRODUCE.md`](esp32s3/REPRODUCE.md).

## What ships

- `idf/ferrite/` — an ESP-IDF component compiling the **device runtime**
  (scalar kernels + graph + planner + quant + engine + `model_ser`) with the
  host subsystems and FLOAT64 compiled out. Includes `config/config.h`, an
  include-path-first override of `core/config.h` with device ceilings
  (48 nodes / 96 tensors / rank 4 / natural alignment).
- `core/platform_esp32.c` — the platform layer for Xtensa: monotonic time
  via `esp_timer_get_time()`, ROM printf logging, threads declared
  unsupported (single-task runtime; pool calls fall back to in-thread work).
  Fails with `#error` if compiled on a non-Xtensa host.
- `cmake/esp32.toolchain.cmake` — plain-CMake device-only build preset that
  mirrors the component's `FERRITE_ENABLE_*` gating and ceilings, so CI can
  compile-check the same surface without the IDF build system when desired.
- `idf/demo/` — buildable project (relu smoke test) that compiles the
  component; run it on hardware to validate the runtime.
- `ferrite-compile --target esp32` — load-time model gate: rejects FLOAT64
  tensors (device kernels are FP32/FP16/BF16/INT8/INT16) and enforces the
  device ceilings (`--max-nodes`, `--max-tensors`).

## Deviations from the host build (all fail loudly)

| Host | ESP32 | Failure mode |
|---|---|---|
| FP32 graph, FLOAT64 allowed | FLOAT64 rejected | `fe_model_load` returns `FE_ERR_DTYPE` (`FERRITE_NO_FLOAT64`); compile-time gate for new artifacts |
| graph up to 512 nodes / rank 8 | 48 nodes / rank 4 | load-time `FE_ERR_SHAPE`; `ferrite-compile --target esp32` rejects at build |
| importer / optimizer / IR | compiled out | build-time `FERRITE_NO_*` |
| thread pool, row-parallel GEMM | absent | kernel falls back to scalar; pool "unsupported" |
| CLOCK_MONOTONIC + stderr | esp_timer + ROM printk | n/a |
| profiler | compiled out | n/a |

## Build

```sh
cd idf/demo
idf.py set-target esp32s3
idf.py build flash monitor
```

Standalone device-only library (no IDF):

```sh
cmake -S . -B build-esp32 -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE=cmake/esp32.toolchain.cmake
cmake --build build-esp32 --target ferrite_device
```

## Memory notes

- `FERRITE_PLANNER_ALIGN=4`: scalar-only, so the planner stops padding every
  tensor to 64 bytes. The SIMD-backed desktop default stays 64.
- Weights are flash-mapped: `--emit-header` output can be `const`
  (XIP/flash-cached) and the weight arena given that memory; activations stay
  in SRAM/PSRAM.

## Verification status

**Hardware-verified** on an ESP32-WROOM-32 at 240 MHz, ESP-IDF v5.4.4,
`idf.py set-target esp32`:

| | |
|---|---|
| relu smoke test | passes; plan reused on a same-shape rerun |
| 64-128-64-10 MLP | 690.1 us/inference (min 685.0, max 699.0), 1449 inf/s |
| activations | 1280 B planned vs 1832 B naive — 30.1% saved |
| arena high-water | 1592 B |
| agreement with host | identical to 5 dp across x86-64 and Xtensa LX6 |

Reproduce with `idf.py -p <PORT> flash`, then
`python tools/device_bench.py --port <PORT>`; the numbers above are
`docs/results/results-esp32.json` (historical; see `docs/results/README.md`).

Still not verified on hardware: **quantized FEMD output against the host**.
INT8 FEMD artifacts have loaded and run on this board, in a demo application
that is not part of this release; only load and inference times were recorded
(`zero_copy_weights` in `docs/results/results-esp32.json`), and the outputs
were not compared with a host run. INT16 artifacts have not run on a board.
The v0.1.0 ESP32-S3 validation (`docs/esp32s3/REPRODUCE.md`) uses a float32
FEMD artifact.

CI remains a compile gate and cannot replace this: the `esp` leg builds
`idf/demo` inside the `espressif/idf:v5.4.4` container, linking every object the
component ships, but never executes them. That gap is not theoretical — it is
why the demo shipped with a stack overflow that only a board could find.

> **Flashing note.** Some NodeMCU-style boards have a working RTS->EN reset but
> a broken DTR->IO0 line, so esptool cannot enter download mode on its own and
> fails with `Wrong boot mode detected (0x13)`. Hold BOOT, tap EN, release
> BOOT, then flash with `--before no_reset`.