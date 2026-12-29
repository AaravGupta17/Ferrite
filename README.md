# Ferrite

[![CI](https://github.com/AaravGupta17/Ferrite/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AaravGupta17/Ferrite/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**A neural-network inference runtime in C11, with no third-party dependencies.**

Project page: <https://ferrite-c11.github.io/FerriteWebsite/>

Ferrite loads ONNX models and runs them on a CPU using only the C standard library.
It has its own protobuf wire parser, its own graph optimiser, a lifetime-aware
activation-memory planner and hand-written kernels. It has no BLAS, no protobuf
library and no SIMD wrapper. The same runtime compiles for x86-64 desktops and, as
an ESP-IDF component, for ESP32 microcontrollers.

Ferrite is for people who want to embed inference in a C program, or read how an
inference runtime works end to end, without pulling in a large dependency tree. It
is not a replacement for ONNX Runtime: ONNX Runtime is faster (see
[Performance](#performance)).

**Status:** v0.1.0 is the first public release. It is pre-1.0 software. Its
validation is real but narrow, and the [limitations](#limitations) are stated
below.

| | Ferrite | ONNX Runtime |
|---|---|---|
| Third-party dependencies | **none** | many |
| MNIST test accuracy (same model and weights) | **97.52%** (9752/10000) | — |
| AcousticLeakNet latency, 1 thread, one Intel Core i5-1035G7 laptop (3 runs) | 10.8–12.1 ms | **5.0–6.1 ms** |
| Agreement with ONNX Runtime | within `atol`/`rtol` 1e-4 on 14 test models | reference |

---

## Features

- **ONNX import with no dependencies.** A hand-written protobuf reader maps 27 ONNX
  operators ([list below](#supported-onnx-operators)). An unsupported operator, a
  truncated tensor or an over-rank shape is an error, never a silent reshape.
- **Graph optimisation.** Shape inference, simplification, constant folding,
  Conv+BatchNorm fusion, common-subexpression elimination and dead-code elimination.
- **Planned memory.** Weights and activations live in buffers the caller provides.
  Lifetime analysis gives every activation an offset in one activation buffer.
- **Static execution plan.** Kernels are resolved once. A rerun with the same input
  shape walks a flat array of kernel calls with no re-analysis.
- **Kernels.** Scalar reference kernels, plus AVX2/FMA kernels selected at run time
  by CPUID.
- **Quantisation and reduced precision.** Symmetric INT8 and INT16 (per-tensor or
  per-channel, dynamic or calibrated static scales). FP16 and BF16 weight storage.
- **Device deployment.** `ferrite_compile` turns an ONNX model into an FEMD
  artifact. The ESP-IDF component runs FEMD artifacts without the ONNX parser.
- **Testing.** A CTest suite, mandatory ASan/UBSan in CI, libFuzzer on the ONNX
  parser, a coverage floor and a comparison against ONNX Runtime.

### Supported ONNX operators

These are the operators `importer/onnx.c` maps. Some forms of them are not
implemented and fail at load (see [Limitations](#limitations)).

| Group | Operators |
|---|---|
| Linear algebra | `MatMul`, `Gemm`, `Transpose`, `Flatten` |
| Convolution and pooling | `Conv` (1-D and 2-D), `MaxPool`, `AveragePool` |
| Normalisation | `BatchNormalization`, `LayerNormalization`, `GroupNormalization` |
| Elementwise math | `Add`, `Sub`, `Mul`, `Div`, `Neg`, `Exp`, `Log`, `Pow` |
| Activations | `Relu`, `LeakyRelu`, `Elu`, `Sigmoid`, `Tanh`, `Gelu`, `Swish`, `Softmax` |
| Attention | `MultiHeadAttention` (contrib opset) |

---

## Quick start

You need CMake 3.16 or later, Ninja and GCC or Clang with C11. MSVC is not
supported. Setup for each OS: [`docs/install.md`](docs/install.md).

```sh
git clone https://github.com/AaravGupta17/Ferrite.git
cd Ferrite
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

The suite has 47 entries on Windows/MinGW and 46 on Linux x86-64. The default
build enables ASan/UBSan when the toolchain provides them. On Windows/MinGW,
binaries are `*.exe` files in `build/`.

Run the MNIST demo:

```sh
cmake --build build --target demo_mnist
./build/demo_mnist
```

```
                        ++@@##..
                      ..@@@@@@==
                    ..##@@@@@@==
                  ==##@@@@@@@@**==::
                  @@@@@@@@@@@@@@@@%%::
                **@@@@@@@@@@%%%%@@@@@@
              ::%%@@@@@@@@++--::++@@@@==
            ..%%@@@@@@%%++      ..%%@@@@==
            ..@@@@@@##..          ==@@@@@@..
            ..@@@@##..            ..##@@@@..

    Ferrite says: 0   (100.0% confident)   truth: 0  OK
    1.925 ms

    [... 9 more digits ...]

---------------------------------------------
  10/10 correct on the embedded samples
  1.339 ms/inference (mean of 10)

  model load    6.2 ms
  weights       398 KB
  activations   1.5 KB peak
  dependencies  none
```

The model is a 784-128-10 MLP trained in PyTorch and exported to ONNX. Ferrite runs
it without PyTorch or ONNX Runtime. The output above was recorded on an Intel Core
i5-1035G7 laptop with the default (Debug) build; your timings will differ. The
"activations" line is the activation arena's peak use; the input and output tensors
the caller supplies are not included.

To train the model, export it and score all 10,000 test images:

```sh
pip install torch                    # torchvision is not required
python tools/train_mnist.py          # trains, reports 97.52%, writes tests/mnist.onnx
cmake --build build --target mnist_eval
./build/mnist_eval tests/mnist.onnx build/mnist-data/test_images.bin build/mnist-data/test_labels.bin
```

```
Ferrite MNIST accuracy: 97.52% (9752/10000)
```

Ferrite's count of 9752 correct comes from its own run over the test set (reproduced
on 2026-12-14 with the canonical MNIST test files). It equals the count PyTorch
reported for the same weights when the model was trained. Per-image predictions were
not compared.

More detail, including the other tools: [`docs/getting-started.md`](docs/getting-started.md).

---

## Using Ferrite from C

This program loads an ONNX model, runs one inference and reads the output. It is a
shortened form of [`tools/run_model.c`](tools/run_model.c). It uses the importer
(`importer/onnx.h`), the engine (`runtime/engine.h`) and tensors (`core/tensor.h`).

```c
#include <stdio.h>
#include "tensor.h"
#include "allocator.h"
#include "graph.h"
#include "engine.h"
#include "onnx.h"

/* The caller owns all memory: one buffer for weights, one for activations. */
static unsigned char weights[4 << 20] __attribute__((aligned(64)));
static unsigned char scratch[1 << 20] __attribute__((aligned(64)));

int main(void) {
    FeGraph g;
    FeArena arena;
    FeRuntime rt;

    fe_arena_init(&arena, weights, sizeof weights);
    if (fe_onnx_load(&g, &arena, "tests/mnist.onnx") != FE_OK) return 1;
    if (fe_runtime_init(&rt, &g, weights, sizeof weights,
                        scratch, sizeof scratch) != FE_OK) return 1;

    int in_shape[] = {1, 784}, out_shape[] = {1, 10};
    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 2, in_shape);
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, out_shape);
    if (!in || !out) return 1;

    float *x = in->data;                 /* fill with a 28x28 image, 0..1 */
    for (int i = 0; i < 784; i++) x[i] = 0.0f;

    if (fe_runtime_run(&rt, in, out) != FE_OK) return 1;

    const float *logits = out->data;
    int best = 0;
    for (int i = 1; i < 10; i++) if (logits[i] > logits[best]) best = i;
    printf("predicted digit: %d\n", best);

    fe_tensor_free(in);
    fe_tensor_free(out);
    return 0;
}
```

Every call returns an `FeStatus`; `FE_OK` is success. Run the program from the
repository root, so that `tests/mnist.onnx` resolves.

v0.1.0 has no install target. To build a program against Ferrite, add the source
tree as a CMake subdirectory. Its headers are included by bare name, so add its
source directories to your include path:

```cmake
add_subdirectory(path/to/Ferrite ferrite)
add_executable(hello main.c)
target_link_libraries(hello PRIVATE ferrite_runtime ferrite_importer)
foreach(dir core graph ops simd planner runtime importer optim tools)
  target_include_directories(hello PRIVATE path/to/Ferrite/${dir})
endforeach()
target_include_directories(hello PRIVATE ${CMAKE_BINARY_DIR}/ferrite/generated)
```

To run a model on a microcontroller, compile it to an FEMD artifact with
`ferrite_compile`. Then load the artifact with `fe_model_load_mem` and run it with
`fe_model_run` (`runtime/model_ser.h`). See [`docs/esp32-port.md`](docs/esp32-port.md)
and the format specification, [`docs/FEMD_FORMAT.md`](docs/FEMD_FORMAT.md).

---

## How it works

An `.onnx` file goes in; a flat array of kernel calls comes out.

1. **Parse.** A protobuf wire reader builds the computation graph. Unsupported
   operators fail with an error. A truncated or over-rank tensor is refused.
2. **Optimise.** Shape inference, simplify, constant-fold, Conv+BN fusion, CSE and
   dead-code elimination.
3. **Plan.** Lifetime analysis assigns every activation an offset in one buffer. For
   AcousticLeakNet (32 MB of weights) the planner places **896 KB** of activations,
   22% less than allocating each one separately. That is the planned buffer, not
   measured memory use: a run also uses heap outside the planned arena.
4. **Execute.** Each node is resolved to a kernel function once. A rerun with the
   same input shape does no dispatch and no re-planning.

| Directory | Contents |
|---|---|
| `core/` | strided tensors, arena allocator, serialisation, FP16/BF16, platform layer |
| `graph/` | computation-graph IR, tensor registry, topological sort |
| `ops/` | matmul, GEMM, elementwise, activations, conv1d/conv2d (im2col), normalisation, pooling, attention |
| `simd/` | AVX2 matmul and elementwise kernels behind run-time CPUID, scalar fallback |
| `planner/` | tensor-lifetime analysis and buffer reuse |
| `optim/` | shape inference, folding, fusion, CSE, DCE |
| `runtime/` | the engine, its static execution plan, and the FEMD loader and runner |
| `importer/` | the ONNX protobuf parser |
| `quantization/` | INT8/INT16 quantisation |
| `parallel/`, `compiler/` | a thread pool with row-parallel GEMM, and a linear IR (both tested, both opt-in) |
| `tools/` | demos, benchmarks, `ferrite_compile` and the ONNX Runtime comparison scripts |
| `tests/` | the CTest suite and its test models |
| `fuzz/` | libFuzzer harnesses and seed corpora for the ONNX parser and the FEMD loader |
| `idf/` | the ESP-IDF component and a demo project |
| `acousticferrite/` | the ESP32-S3 validation model, firmware and checkers |
| `docs/` | guides, format specification, benchmarks and validation evidence |

Library dependencies point downward only. The full walkthrough is
[`docs/guide.md`](docs/guide.md).

---

## Correctness

Ferrite's outputs are compared with ONNX Runtime's on the same models and the same
seeded inputs:

```sh
pip install onnxruntime onnx numpy
python tools/golden_gen.py
cmake --build build --target run_model
python tools/golden_compare.py --run-model build/run_model
```

The set has **14 models**:
- an MLP, a mini-CNN, a Conv+BN network and a LayerNorm MLP;
- the MNIST model;
- a 32 MB 1-D CNN (AcousticLeakNet), compared on both softmax and logits;
- five Gemm-attribute variants;
- two PyTorch `nn.Linear` exports.

A model passes when its outputs are within `atol` 1e-4 and `rtol` 1e-4 of ONNX
Runtime's (`atol` 1e-6 for the AcousticLeakNet logits). Bit-identical output is not
claimed.

The two PyTorch-exported models are generated only when `torch` and `onnxscript`
are installed. The CI `golden` job does not install them, so in CI those two are
reported as `SKIP` and 12 models are compared. All 14 passed in a local run with
`torch` installed.

CI runs on every push to `main` and on every pull request. Its jobs:
- Debug build and tests with GCC and with Clang;
- a mandatory ASan/UBSan job;
- a ThreadSanitizer job for concurrent planning;
- a Windows/MinGW job;
- a Release `-Werror` job;
- libFuzzer runs on the ONNX parser and on the FEMD loader;
- a coverage floor: 70% of lines in `core/`, `graph/` and `ops/`;
- the ONNX Runtime comparison above;
- a perf check, which compares against a committed baseline only on runner CPUs
  that have one, and is skipped on others;
- an ESP32-S3 compile check in the `espressif/idf:v5.4.4` container.

A Raspberry Pi job also runs. It is experimental and does not gate the workflow.

---

## Performance

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DFERRITE_SANITIZE=OFF
cmake --build build-release --target bench_model
./build-release/bench_model
python tools/bench_onnxruntime.py     # the same model, input and timing method
```

**Ferrite against ONNX Runtime.** AcousticLeakNet, Release build, one thread, mean of
20 runs after one warm-up. Measured on one Intel Core i5-1035G7 laptop (Windows,
MinGW GCC 16.2.0, ONNX Runtime 1.30.0) on 2026-12-14, three times, alternating the
two runtimes:

| | Ferrite | ONNX Runtime |
|---|---|---|
| Latency, range over 3 runs | 10.8–12.1 ms | **5.0–6.1 ms** |

ONNX Runtime was 1.8–2.2× faster in these runs, which is expected from a mature,
heavily tuned runtime. Ferrite aims to stay within a small factor of it, with
outputs inside the comparison tolerance and no dependencies. Laptop timings vary
from run to run, and the ratio on other machines will differ; re-run the commands
above on yours.

**AVX2 kernels against Ferrite's scalar reference.** `bench_avx2`, Release, measured on a
GitHub-hosted `ubuntu-latest` runner. These values are the committed perf baseline
(`bench/baseline.json`). The "naive" side is pinned scalar code that the compiler
cannot vectorise.

| Kernel | naive | AVX2 | ratio |
|---|---|---|---|
| MatMul 256³ | 6.92 ms | 1.45 ms | **4.78×** |
| Elementwise add, 1M floats | 0.75 ms | 0.19 ms | **3.92×** |
| GEMM, AVX2 vs scalar transB | 22.09 ms | 1.41 ms | **15.65×** |

AVX2 does not always help. On the `[1 × 65536 × 128]` GEMV in AcousticLeakNet the
tiled AVX2 kernel ran at **0.3–0.4×** the speed of the `-O3` scalar loop in the
same three runs (Release, i5-1035G7). With one output row, the packing cost has
nothing to amortise against. The dispatcher routes `M == 1` to scalar for this reason.

**AVX2 against compiler-optimised code.** Against the same naive loop compiled at
`-O3` (which GCC auto-vectorises with SSE), the AVX2 MatMul 256³ kernel was
**2.444×** faster (95% CI 2.408–2.471×). That is the median of 150 paired samples,
measured under a protocol written before the run. Every statistic was recomputed
separately from the raw samples. It covers one kernel on one Intel Core i5-1035G7
laptop under WSL2, and it is not an end-to-end figure.

Methods, all recorded numbers and the hardware for each:
[`docs/benchmarks.md`](docs/benchmarks.md).

---

## Platforms

| Platform | Status in v0.1.0 |
|---|---|
| Linux x86-64 (GCC, Clang) | Supported. Full test suite in the CI workflow. |
| Windows x86-64 (MinGW-w64 GCC) | Supported. Full test suite in the CI workflow. MSVC is not supported. |
| ESP32-S3 (ESP-IDF v5.4.4) | Device runtime validated on one board (below). Compile check in the CI workflow. |
| ESP32 (ESP32-WROOM-32) | One MLP run on one board in September 2026 (historical result: [`docs/results/`](docs/results/README.md)). |
| Raspberry Pi Zero W | **Experimental, not validated.** The cross-build currently fails, and the toolchain produces ARMv7 code, not ARMv6. See [`docs/pi-zero-w-port.md`](docs/pi-zero-w-port.md). |

AVX2 kernels are used when the CPU supports them; otherwise the scalar kernels run.
On ESP32 targets only the device runtime is compiled: scalar kernels, planner,
engine and quantisation. Models arrive as FEMD artifacts, not ONNX
([`docs/esp32-port.md`](docs/esp32-port.md)).

### ESP32-S3 validation

The authors validated **one model on one physical ESP32-S3 board**:
- the board: ESP32-S3 (QFN56, rev v0.2, 16 MB flash, PSRAM not used);
- the model: AcousticLeakNet-Micro, a 28-node 1-D CNN;
- the input: a 12-window synthetic input bank.

On 2026-12-14, firmware built with ESP-IDF v5.4.4 from the release source was flashed
to that board. Its log was checked against criteria fixed in advance, on 2026-12-08.
The checker was not changed. Result: **OVERALL PASS**.

| Check | Result on 2026-12-14 |
|---|---|
| Raw outputs, 12 windows | identical to the reference run |
| Max \|device − host\| | 1.140e-05 (tolerance 1e-4); all signs agree |
| Free heap across 366 inference calls | constant, 253,788 B |
| Main-task stack, minimum free | 4,232 of 8,192 B |
| Mean latency per inference | 47,365.9 µs (reference run: 47,365.8 µs) |

The earlier runs on 2026-12-08 used the same board, with firmware built before the
release was assembled. They gave the same outputs. The free heap is 152 B lower than
in those runs. The offset comes from a C-library cache whose size depends on how the
printed load time is formatted.

This shows that one board reproduces its own results with firmware built from the
release source. It does not cover other boards, power cycles, temperatures, models
or input distributions, and no independent reproduction has been reported.
- To reproduce it on your own board: [`docs/esp32s3/REPRODUCE.md`](docs/esp32s3/REPRODUCE.md).
- Evidence index: [`docs/validation-evidence.md`](docs/validation-evidence.md).

---

## Limitations

- **ONNX Runtime is faster:** 1.8–2.2× in the authors' runs on one laptop. Ferrite trades speed for simplicity and zero dependencies.
- **Operator coverage** is the 27 mapped ONNX operators
  ([list](#supported-onnx-operators)). Any other operator fails
  at load with `FE_ERR_SHAPE`. So do forms of a mapped operator that no kernel
  implements: pool padding, `ceil_mode` and dilations, 1-D pooling, dilated or
  grouped (non-depthwise) convolution, batched MatMul, N-D Transpose, and Softmax
  over an axis other than the last.
- **One input, one output** per model.
- **SIMD is AVX2 only.** There is no NEON and no AVX-512.
- **Fixed capacities:** 512 nodes, 1024 tensors and 8 dimensions by default.
  - Raise them with `-DFE_MAX_NODES=`, `-DFE_MAX_TENSORS=` and `-DFERRITE_MAX_DIMS=`.
  - Exceeding one is a load-time error that names the setting.
- **Single-threaded engine.** The thread pool and the linear-IR compiler are tested
  but opt-in.
- **No install target or packaged headers.** Build against the source tree (see
  [Using Ferrite from C](#using-ferrite-from-c)).
- **Untrusted FEMD artifacts are not supported.** The FEMD loader validates
  structure and is fuzzed, but does not validate node attributes ([`SECURITY.md`](SECURITY.md)).
- **Hardware validation is narrow.**
  - The ESP32-S3 validation covers one board and one model.
  - In CI, ESP32 is a compile check only.
  - The Raspberry Pi Zero W port is experimental.
- **Benchmarks come from single machines.** Each is labelled with the hardware it ran
  on.

---

## Documentation

| Document | What it covers |
|---|---|
| [`docs/install.md`](docs/install.md) | Installing the toolchain on Windows, Linux and macOS |
| [`docs/getting-started.md`](docs/getting-started.md) | Building, testing, and running the demos and benchmarks |
| [`docs/requirements.md`](docs/requirements.md) | Compiler, CMake and sanitizer requirements |
| [`docs/guide.md`](docs/guide.md) | How every subsystem works and connects |
| [`docs/deep-dive.md`](docs/deep-dive.md) | Long-form internals, down to byte layouts |
| [`docs/FEMD_FORMAT.md`](docs/FEMD_FORMAT.md) | The FEMD model-artifact format |
| [`docs/esp32-port.md`](docs/esp32-port.md) | The ESP-IDF component and ESP32 deployment |
| [`docs/esp32s3/REPRODUCE.md`](docs/esp32s3/REPRODUCE.md) | Reproducing the ESP32-S3 validation |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Benchmark methods and recorded results |
| [`docs/validation-evidence.md`](docs/validation-evidence.md) | What each piece of evidence shows, and what it does not |
| [`CHANGELOG.md`](CHANGELOG.md) | Changes in this release and the versioning policy |

The public API is declared in the headers. [`tests/test_engine.c`](tests/test_engine.c)
is a complete end-to-end example.

## Contributing and security

Contributions are welcome. [`CONTRIBUTING.md`](CONTRIBUTING.md) covers the build,
the tests, the coding rules and how to report a model that will not load. Report
security vulnerabilities privately, as described in [`SECURITY.md`](SECURITY.md).

## License

MIT. See [LICENSE](LICENSE). Authors: Aarav Gupta and Armaan Guha.

How this release tree relates to the development history: [`PROVENANCE.md`](PROVENANCE.md).
