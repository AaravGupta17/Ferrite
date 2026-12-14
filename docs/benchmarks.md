# Ferrite Benchmark Results

Recorded benchmark numbers. Each section shows the command that produced its
numbers; re-running it measures your build on your machine, so timings will
differ from the recorded ones. Build modes matter: the **Debug** build compiles the ops
library at `-O0`, so `fe_matmul` is a true scalar reference; the **Release**
build lets GCC auto-vectorize the naive loops, which changes the
naive-vs-SIMD ratios (*bench_avx2* compensates — its scalar side is pinned
down with volatile stores, see the micro-benchmarks section). State the mode
whenever you compare.

Hardware. Every section names the machine its numbers come from. Timings from
one machine do not transfer to another.

**Withdrawn figures.** Earlier versions of this page and of the README quoted
timings from an AMD Ryzen 5 5600 desktop: Ferrite 2.42 ms against ONNX Runtime
1.06 ms on AcousticLeakNet ("2.3x slower"), MNIST at 0.303 ms/image, a Debug
model-level table and a `bench_avx2` table from a sanitizer build, plus binary
sizes measured at an older commit. Their raw output was not kept, and they have
not been reproduced, so they are no longer quoted. The sections below that carry
timings were re-measured on 2026-12-14 and their raw logs are kept in the
authors' evidence archive (unpublished archive:
`v4-website-evidence-cleanup-20261214T160433Z`, folder `runs/`).

---

## Ferrite vs ONNX Runtime (Release, single thread, Intel Core i5-1035G7)

Same model, same input, same timing method (1 warmup, then the mean of 20 runs):
`tools/bench_onnxruntime.py` mirrors `bench_model.c` deliberately so the two are
comparable.

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DFERRITE_SANITIZE=OFF
cmake --build build-release --target bench_model && ./build-release/bench_model
python tools/bench_onnxruntime.py
```

Machine: Intel Core i5-1035G7 laptop (Surface Laptop 3), Windows, MSYS2 UCRT64
GCC 16.2.0, ONNX Runtime 1.30.0 (CPU), 2026-12-14. The two benchmarks were run
alternately, three times each.

| `tests/acousticleaknet.onnx`, 1 thread | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Ferrite | 10.774 ms | 12.143 ms | 10.898 ms |
| ONNX Runtime 1.30.0 | **6.110 ms** | **6.057 ms** | **4.976 ms** |
| Ratio (Ferrite / ONNX Runtime) | 1.76 | 2.00 | 2.19 |

**ONNX Runtime was 1.8–2.2x faster single-threaded in these runs.** That is the
expected result against a mature, heavily tuned runtime, and it is reported here
rather than buried. Ferrite's argument is elsewhere: no dependencies, and outputs
checked against ONNX Runtime within the `tools/golden_compare.py` tolerance.

Limits of this measurement:
- It covers one model on one laptop, with three runs of each runtime.
- Laptop timings vary between runs (power state, thermal limits, background
  load), so treat the range as indicative, not as a stable figure.
- `bench_onnxruntime.py` also prints an all-core ONNX Runtime figure. It is not
  quoted here, because Ferrite's engine hot path is single-threaded on purpose.

### Binary size

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DFERRITE_SANITIZE=OFF
cmake --build build-release --target run_model
strip -o /tmp/rm_stripped build-release/run_model && ls -l /tmp/rm_stripped
```

Sizes depend on the commit, compiler and flags. No size is recorded for v0.1.0;
run the commands above to measure yours.

---

## MNIST end-to-end

Ferrite's own accuracy over the full 10,000-image test set, not a figure copied
from the training script.

```sh
python tools/train_mnist.py
cmake --build build --target mnist_eval
./build/mnist_eval tests/mnist.onnx build/mnist-data/test_images.bin build/mnist-data/test_labels.bin
```

| Metric | Value |
|---|---|
| Model | 784-128-10 MLP (`tests/mnist.onnx`), trained in PyTorch, exported to ONNX |
| **Ferrite test accuracy** | **97.52% (9752/10000)** |
| PyTorch test accuracy | 97.52% (9752/10000), reported by `train_mnist.py` when the model was trained; the same count as Ferrite's. Per-image predictions were not compared |
| Weights | 398 KB fp32 |
| Activation arena peak | 1.5 KB (excludes the caller's input and output tensors) |

Reproduced on 2026-12-14 with the shipped `tests/mnist.onnx` and the canonical
MNIST t10k files (MD5 `9fb629c4…` images, `ec29112d…` labels), converted exactly as
`train_mnist.py` does (float32, divided by 255). Accuracy does not depend on the
machine; latency does, and none is recorded here.

---

## Model-level (Release build, Intel Core i5-1035G7)

`./build-release/bench_model` (built as in the ONNX Runtime section above), same
three runs.

Memory figures. These are deterministic for a given model and source; all three
runs agree:

| Metric | Value |
|---|---|
| Model | `tests/acousticleaknet.onnx` (13 nodes after import) |
| Weights | 32.04 MB |
| Planned activations | 896.00 KB |
| Naive activations (no reuse) | 1153.69 KB |
| Memory savings from planning | 22.3% |
| Peak used (incl. metadata) | 897.22 KB |

These are the activation planner's figures. They do not include the weights, the
caller's input and output tensors, or other heap a run uses.

`bench_model` also times the model's MatMul shapes with the naive loop and with
the tiled AVX2 kernel:

| M x K x N | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| 1 x 65536 x 128, AVX2 / naive | 0.4x | 0.4x | 0.3x |

GCC auto-vectorizes the "naive" loop with 4-wide SSE at `-O3` (`ferrite_ops`
is built without `-mavx2`; only `ferrite_simd` gets it). On the memory-bound
M=1 shape the tiled AVX2 kernel is therefore slower: one output row leaves the
packing cost nothing to amortise against. `fe_matmul` routes `M == 1` to the
scalar path for this reason (`ops/matmul.c`).

---

## Micro-benchmarks (`bench_avx2`, Release)

`cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DFERRITE_SANITIZE=OFF && cmake --build build-release --target bench_avx2 && ./build-release/bench_avx2`

The "naive" timings are pinned-down scalar references. `fe_matmul` routes to
the AVX2 backend at run time and `-O3` auto-vectorizes a plain naive loop, so
measuring either would be AVX2-vs-AVX2 (this bit the first Linux baseline:
matmul "speedup" 1.08x, elementwise 0.09x). The bench instead mirrors the
i-k-j matmul and a plain add loop with volatile stores — un-vectorizable,
un-foldable — and prints a naive-vs-AVX2 checksum agreement bar as a
measurement-integrity check (that bar is not a test; `test_simd.c` is).

### Linux CI runner (GitHub-hosted ubuntu-latest, Release, committed gate baseline)

Recorded as `bench/baseline.json` via `check_perf.py --seed`; the
`perf` CI leg compares against these with a 30% threshold and uploads each
run's JSON for re-seeding on runner/hardware changes.

| Benchmark | naive (pinned scalar) | AVX2 | ratio |
|---|---|---|---|
| MatMul 256x256x256 | 6.92 ms | 1.45 ms | 4.78x |
| Elementwise add, 1M floats | 0.75 ms | 0.19 ms | 3.92x |
| GEMM base (AVX2) vs transB (scalar) | 22.09 ms (scalar) | 1.41 ms | 15.65x |

- The GEMM row is the cleanest AVX2-vs-scalar picture: the transB path
  (column access on B) cannot be auto-vectorized and is a genuine scalar
  fallback, so the 15.65x gap is the tiling and SIMD win without
  auto-vectorisation muddying the baseline.
- Elementwise at 3.9x is memory-bound headroom on 1M float buffers.
- All three checksums agree between the pinned scalar and AVX2 kernels (the
  bar is printed in non-JSON mode and echoed in `--json` output).

---

## MatMul 256x256x256: AVX2 vs compiler-optimised baseline (paired Release benchmark, Intel i5-1035G7, 2026-12-10)

**Result at `93ff0ca`: the AVX2 kernel is 2.444x faster (95% CI 2.408–2.471x)**
than the compiler-optimised baseline. The figure is the median of 150 per-pair
ratios. Every statistic was recomputed separately from the raw samples, by a
separate script, and matched. The authors did the recomputation; it is not a
third-party audit.

**What this number covers:**

- **Kernel.** One kernel only: a 256x256x256 float32 matrix multiply. The
  timed region contains each kernel's own argument validation, its memset of
  C, the AVX2 packing step, and the multiply. **It is not an end-to-end or
  model-level figure.**
- **Baseline.** The baseline is `fe_matmul_scalar`, the naive i-k-j loop. It
  is built with GCC 15.2.0 at `-O3` for generic x86-64, and GCC
  auto-vectorises it with SSE (packed `mulps`/`addps`). It is a
  compiler-optimised baseline, not scalar code.
- **AVX2 side.** The AVX2 side is `fe_matmul_avx2`, compiled with
  `-mavx2 -mfma`. Neither side uses sanitizers, LTO or `-march=native`.
- **Dispatch.** Every process confirmed that the public `fe_matmul` dispatches
  to `fe_matmul_avx2`.
- **Host.** One host: an Intel Core i5-1035G7 laptop running WSL2, pinned to
  one logical CPU. It was on AC power in Windows "Best performance" mode, with
  turbo enabled throughout. Other CPUs, compilers and workloads were not
  measured.

**Method.** The method was fixed in a written protocol before any timed run.
The protocol is in the authors' unpublished evidence archive:

- 10 independent processes, each running 15 pairs, for 150 paired samples.
- A 2 s warm-up per process, alternating the two kernels.
- Within each pair, a seeded PRNG chose which kernel ran first.
- One sample is the mean of 20 back-to-back calls.
- Before timing, every process checked each kernel's output against an f64
  reference.
- No sample was excluded.
- The CI comes from a two-stage cluster bootstrap with 10,000 resamples: it
  resamples processes, then pairs within each process.

| | Median | Q1 | Q3 | IQR |
|---|---|---|---|---|
| Baseline `fe_matmul_scalar` | 2.685 ms | 2.600 | 2.812 | 0.212 |
| AVX2 `fe_matmul_avx2` | 1.105 ms | 1.072 | 1.144 | 0.072 |
| Paired ratio (baseline / AVX2) | **2.444x** | 2.334 | 2.530 | 0.195 |

The per-process median ratios ranged from 2.364x to 2.502x.

**Conditions and caveats:**

- **Departure from the protocol.** CLion remained open, though idle,
  during the run. The protocol required IDEs to be closed.
- **Idle CPU.** Before the run, idle Windows CPU averaged 9.1%. The
  protocol's limit was about 10%.
- **Slow samples.** In one process, the last two pairs were slow: their
  baseline samples took 5.51 ms and 5.96 ms. A spike in Windows CPU use to
  43.5%, from a once-per-second monitor, coincided with them, but **it has not
  been shown to have caused them**. The samples are included in every figure
  above. As a sensitivity check only, excluding them gives 2.438x.

**Comparison with other figures:**

- **The 4.78x `bench_avx2` row.** That figure is not comparable with this one:
  its baseline uses volatile stores so that it cannot be vectorised, while this
  one is the `-O3` SSE-vectorised loop.
- **13.4x is withdrawn.** The "13.4x speedup" in the subject line of
  development-repository commit `552a3a5` (not in this repository's history) was measured on a build instrumented with ASan/UBSan and compiled
  without optimisation. It should not be quoted.
- **The same comparison on the June kernel.** The same session also timed binaries
  built from the `552a3a5` sources under the same protocol: 2.400x (95% CI
  2.329–2.456x). An earlier measurement on 2026-12-08 gave 2.75x. That was a ratio
  of medians, without a protocol fixed in advance, with the power plan on
  "Balanced". The result above supersedes it.

**Evidence (unpublished).** The protocol, raw samples, scripts and recomputation are in the authors' evidence archive,
which is **not published** and is not in this repository (see `docs/validation-evidence.md`):

- **Protocol.** Unpublished archive folder `avx2-release-benchmark-20261209T183338Z`
  (`PREREGISTRATION.md`, written before the run).
- **Run.** Unpublished archive folder `avx2-release-benchmark-run-20261210T013212Z`.
  - `REPORT.md`, sha256 `4b279e7f…6fba8`.
  - Per-process sample CSVs, the run sequence, the host monitor, the analysis,
    the binary verification, the dispatch proof and the run conditions.
  - `MANIFEST.sha256`: 64 entries.
- **Recomputation.** Unpublished archive folder
  `avx2-release-benchmark-audit-20261210T013748Z` (verdict PASS).
  - The statistics were recomputed by a separate script, by the authors.
  - Integrity checks: 172 of 172 pass. Manifest: 64 of 64 OK.
  - It records four minor notes. The two that bear on the result are under
    *Conditions and caveats* above.
- **Earlier measurement (2.75x).** Kept by the authors; not published.

---

## Quantization

INT8/INT16 correctness is asserted by `tests/test_quant.c`. No quantization
figures are recorded here: the two previously listed were attributed to tests
that do not exist in the tree.

Latency/throughput of INT8 inference is not yet measured; the engine branch
(`ex_matmul`/`ex_linear` on weight dtype) is covered for correctness only.

---

## Parser / runtime robustness (no bench)

`test_parser_fuzz`: every truncated prefix (596) plus 400 random byte flips
load cleanly or fail loudly — no crash, no hang.
`test_chain_stress`: 256-node MatMul chain (258 tensors) runs through the
planner + static plan with an exact identity oracle.
`test_linear_chain_remainder`: 12 Linear+ReLU pairs, K=N=19 (N%8!=0),
exercises the scalar remainder path end-to-end.