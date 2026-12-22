# Changelog

All notable changes to Ferrite's public C API are documented here, per the
[semantic versioning][semver] rules below. The public API surface is every
`fe_*` function, type, enum, and macro declared in a public `*.h` in `core/`,
`graph/`, `ops/`, `simd/`, `planner/`, `parallel/`, `compiler/`, `optim/`,
`runtime/`, `importer/`, and `quantization/`.

[semver]: https://semver.org/

## Versioning policy

- **Breaking change** (MAJOR bump): a change that breaks a downstream caller
  at compile time. Concretely: `FeTensor`/`FeNode`/`FeGraph`/`FePlan`/`FeRuntime`
  struct layout changes, `FeOpType`/`FeDtype`/`FeStatus` enum value
  re-ordering or renumbering, function signature changes, removal of any
  public symbol, or a change to a `FERRITE_*`/`FE_*` API macro's meaning.
- **Non-breaking change** (MINOR bump): new public functions, types, or
  entries appended to existing enums (appended at the end only — never
  inserted or renumbered), new compile-time options, or documentation changes.
- **Patch** (PATCH bump): internal fixes that do not touch the public API.

## [Unreleased]

**Added**

- `fe_sub_broadcast`, `fe_mul_broadcast`, `fe_div_broadcast` and
  `fe_pow_broadcast`; the engine and constant folding broadcast all five binary
  operators.
- `FeNode.attrs.flatten.axis_code` (a union member; `FeNode` keeps its size).
- ONNX: scalar (0-D) initializers, `Conv` without `kernel_shape`, `Conv`
  `auto_pad` (`VALID`; `SAME_*` with stride 1 and an odd kernel), `Flatten` `axis`.
- An FEMD fuzzer (`fuzz/fuzz_femd.c`) and its seed corpus.

**Fixed**

- A zero stride in a Conv or pool divided by zero while loading.
- The declared graph output is returned even when dead nodes sort after it.
- `fe_runtime_init`, given the buffer the weights were loaded into, no longer
  overwrites them (seen with FP16/BF16 weights).
- ReLU, MaxPool and the INT8/INT16 matmuls no longer hide a NaN.
- Dead-code elimination no longer copies the whole graph onto the stack.
- `fe_graph_add_tensor`, `fe_graph_add_node` and `fe_graph_topo_sort` refuse
  out-of-range ranks, counts and indices.
- Builds with quantization, the profiler, the importer, the optimiser, the thread
  pool or FLOAT64 switched off build and pass their tests.

**Changed**

- The importer refuses models it used to load and compute differently from ONNX:
  see "Limitations" in the README.
- `fe_quantize*` return `FE_ERR_BOUNDS` for input holding a NaN or an infinity.

## [0.1.0] - 2026-12-14

Tagged as `v0.1.0` (commit `b15bacb`).

This is the first public release. Ferrite is pre-1.0 software: its validation
is real but narrow (see "Known issues" and `docs/validation-evidence.md`).
From this release on, changes to the public API are recorded under the
versioning policy above.

**Summary**

- Zero-dependency ONNX import, graph optimisation, lifetime-based activation
  planning and a static execution plan, with scalar and AVX2 kernels.
- INT8/INT16 quantisation and FP16/BF16 weight storage.
- FEMD model artifacts (`ferrite_compile`, `docs/FEMD_FORMAT.md`) with a loader
  that validates graph structure and plan lifetimes.
- An ESP-IDF component, validated with one model on one ESP32-S3 board
  (2026-12-08, and on 2026-12-14 with firmware built from the release source).
- Outputs compared with ONNX Runtime on 14 models (12 in CI).
- CI workflow: GCC and Clang builds, mandatory ASan/UBSan, ThreadSanitizer,
  libFuzzer, coverage floor, perf check, Windows/MinGW, Release `-Werror`, and
  an ESP32-S3 compile check in the `espressif/idf:v5.4.4` container.
- The Raspberry Pi Zero W port is experimental and not validated.

The detailed entries follow.

### Added

- **Reentrant memory planning (F-04)**: the v2 planner kept all of its
  scratch (about 128 KiB with the desktop ceilings) in file-scope statics,
  so two concurrent `fe_plan_memory_ex` / `fe_plan_place` calls corrupted
  each other's plans -- including overlapping live buffers that
  `fe_plan_verify` rejects. The scratch now lives in a caller-owned
  `FePlanWorkspace`, used by the new `fe_plan_memory_ws`, `fe_plan_place_ws`
  and `fe_plan_workspace_buffers` (`fe_plan_workspace_init` is optional for
  zero-filled storage). Calls with distinct workspaces may run concurrently,
  on different graphs or on the same graph as long as nothing modifies that
  graph meanwhile. A workspace is about 128 KiB with the desktop ceilings and
  about 8 KiB with the ESP32 preset: give it static or heap storage, not the
  stack. The `qsort` whose comparator read globals is replaced by an
  in-place heapsort; the comparator is a total order, so plans are
  byte-identical (verified against golden digests of the planner before the
  change). `fe_plan_memory` (v1, used by the runtime) was already reentrant
  and is unchanged. `fe_plan_memory_ex`, `fe_plan_place` and
  `fe_plan_last_buffers` remain, as wrappers over one private workspace, and
  are still not reentrant. Behaviour change: `fe_plan_last_buffers` now
  returns 0 after a failed `fe_plan_memory_ex` (or any `fe_plan_place`)
  instead of the previous plan's buffers. A budget search that fails with
  `FE_ERR_NOMEM` still reports the buffers of the plan it returns. CI gains a
  ThreadSanitizer job for the new concurrency test (`tests/test_plan_ws.c`).
- **CI pipeline** (`.github/workflows/ci.yml`): test (Debug), sanitize (ASan/
  UBSan mandatory — the job fails if the toolchain silently disables them),
  fuzz (libFuzzer, time-boxed, persistent corpus), perf (Release `bench_avx2`
  vs committed baseline), and coverage (gcovr, `--fail-under-line 70` on
  core/graph/ops) legs.
- **Continuous-fuzz harness** (`fuzz/fuzz_onnx.c`, `fuzz/fuzz_main.c`,
  `fuzz/corpus/`, `fuzz/fuzz_onnx.h`): the ONNX parser entry point wrapped
  for libFuzzer (`LLVMFuzzerTestOneInput`) with a standalone corpus-replay
  driver for non-Clang toolchains; the `fuzz_runner` CTest replays the seed
  corpus. Complements the existing fixed-corpus `test_parser_fuzz`.
- **Performance regression gate** (`tools/check_perf.py`, `bench_avx2
  --json`, `bench/baseline.json`): model-independent AVX2 microbench
  numbers compared against a committed baseline with a default 20% threshold
  and a `--seed` mode for regenerating the baseline. (Deliberately not wired
  to the acoustic `bench_model`; that stays a manual tool.)
- **Error-contract audit** (`tests/test_error_contract.c`): a checklist test
  that deliberately triggers every documented `FE_ERR_*` path across the
  public API and asserts outputs are untouched on failure (no partial
  mutation, no caller-memory freeing on error). Sweeps tensor, arena, ops,
  graph, planner, serialization, runtime, FEMD, and ONNX entry points.
- **Raspberry Pi Zero W port (Section 3), experimental and not validated**:
  `cmake/raspberry-pi-zero-w.toolchain.cmake` cross preset (intended for
  ARMv6 hard-float; device gates) with a QEMU cross-emulation hook, and a CI
  `pi` leg. The leg does not pass and is non-gating; see "Known issues"
  below. `-mavx2 -mfma` is now emitted only
  with the AVX2 backend on, and requesting AVX2 on a non-x86 target is a
  CMake-time `FATAL_ERROR` instead of a silent scalar downgrade. Doc:
  `docs/pi-zero-w-port.md`.
- **ESP32 port (Section 4)**: `idf/ferrite/` ESP-IDF component (device
  runtime only) + `config/config.h` device ceilings override +
  `core/platform_esp32.c` (esp_timer clock, ROM printf, threads
  unsupported) + `cmake/esp32.toolchain.cmake` plain-CMake preset +
  `idf/demo` hardware smoke project; CI `esp` leg compile-gates the
  component in the `espressif/idf` container. Docs: `idf/README.md`,
  `docs/esp32-port.md`.
- **Device-target compile gate for FEMD artifacts**: `ferrite-compile
  --target esp32` rejects FLOAT64 models and enforces the ESP32
  node/tensor ceilings at build time.
- **`FERRITE_ENABLE_FLOAT64`** compile-time option (default ON): when off,
  `fe_model_load` rejects `DTYPE_FLOAT64` entries with `FE_ERR_DTYPE`,
  keeping software-emulated doubles off devices that can't do them.
- **`FERRITE_PLANNER_ALIGN`** build-time macro (generated `core/config.h`):
  the planner's activation-buffer alignment was a hardcoded 64; it is now
  per-target (64 for SIMD backends, 4 for scalar-only devices), threading
  through `core/config.h.in` and the committed Makefile copy.
- **CHANGELOG.md and semver policy** (this file): establishes what counts as
  a breaking change for the public C API.
- **Static activation scales** (`fe_runtime_calibrate_pct`, `act_scale`,
  static INT8/INT16 kernels): per-run dynamic activation quantization can now
  be replaced with calibrated, percentile-smoothed static scales set at
  model-quantization time.
- **Engine-wired INT16 quantization**: `fe_quantize_int16` /
  `fe_matmul_int16_dyn` / `fe_linear_int16` reachable from the exec-plan
  dispatch; the INT16 activation scale now uses `max/32767` instead of the
  INT8-style `max/127`.
- **Engine-wired FP16/BF16 storage**: `core/fp16.[ch]` conversions backed by
  a model-level weight-repack step and upconvert-on-read kernel dispatch
  (half-precision weights stored as FLOAT16/BFLOAT16, upconverted to FP32 at
  run time).
- **AVX2 vectorized-prefix/scalar-tail matmul**: shapes with `N % 8 != 0`
  keep most of the SIMD win instead of falling back to scalar wholesale;
  `tests/test_simd.c` covers shapes crossing the KC=256 tile boundary.
- **Host/device toolchain split (Section 2)**:
  - `ferrite_device` library (`runtime/kernels.c` + `runtime/model_ser.c`):
    kernel dispatch table + FEMD artifact parse/run. The only library an
    embedded target compiles; optionally linked by the host runtime too.
  - `ferrite_compile` host tool (`tools/ferrite_compile.c`): ONNX →
    optimize → plan → bind weights → serialize to a self-contained FEMD
    artifact, with `--in-shape` and `--emit-header` (C byte-array output for
    filesystem-less targets).
  - FEMD artifact format (magic `"FEMD"`, version 1): strict little-endian
    fixed-width reader/writer, per-tensor registry entries with inline weight
    payloads, node attrs, resolved memory plan including lifetimes, per-node
    kernel resolution at load, and a trailing-EOF check.
  - `tests/test_artifact.c`: save→load→run equivalence with the engine plus
    corruption rejection (bad magic/version/truncation/trailing garbage).
- **CMake subsystem gating** (`FERRITE_ENABLE_IMPORTER/OPTIM/COMPILER/
  PARALLEL/QUANT/PROFILER/AVX2/NEON`), defaulting all ON. Verified
  `ferrite-runtime`-only builds (host subsystems OFF, QUANT either way)
  compile the device library with no host references.
- **Configurable capacity ceilings**: `FE_MAX_NODES`, `FE_MAX_TENSORS`,
  `FERRITE_MAX_DIMS`, `FE_MAX_ALLOCS` are now CMake cache variables threaded
  through a generated `core/config.h`. Defaults unchanged.
- **Generalized SIMD dispatch** (`simd/backend.[ch]`, `simd/scalar.c`):
  `fe_matmul`/`fe_relu`/`fe_add`/`fe_mul`/`fe_gemm` route through a
  backend table (`fe_simd_ops`) instead of per-op CPUID branches; NEON or a
  scalar-only backend slot in without touching `ops/`.
- **Platform abstraction seam** (`core/platform.[ch]`): monotonic-time,
  logging-sink, and threading-primitive hooks (`fe_platform_*`) backing the
  profiler, `core/log.c`, and the thread pool, so a non-POSIX target swaps
  in `esp_timer_get_time()` / `ESP_LOGx` / FreeRTOS without `#ifdef` litter.
- `fe_graph_find_input` / `fe_graph_find_output` public graph helpers
  (`graph/graph.c`), extracted from the runtime's private helper.

### Changed (behaviour; validated by the authors on one ESP32-S3 board on 2026-12-08 and 2026-12-14; not independently reproduced)

No signature or struct changes. Callers that relied on the old behaviour can see new refusals.

- **`fe_model_load` / `fe_model_load_mem` validate graph structure and plan
  lifetimes** (`FE_ERR_SHAPE`):
  - node input/output counts;
  - execution order;
  - a single producer per tensor;
  - a lifetime for every node output;
  - no two tensors live at a common step sharing bytes, except the planner's in-place pair;
  - workspaces disjoint from live tensors.

  Live ranges are derived from node order, and the stored `first_use`/`last_use` are not trusted. Artifacts that violate these rules, which earlier loaders accepted, are now refused.
  Node attributes and operator dtype/shape signatures are still not validated (`runtime/model_ser.h`).
- **`fe_model_save` refuses what the loader would refuse.** It serialises into memory, parses its own output with the loader's checks, and writes nothing on refusal.
  - It requires `out_tidx == fe_graph_find_output(g)`.
  - It costs about the artifact's size in heap.
  - It needs `ftell` on `f` for a version-2 artifact with weights.
- **`fe_model_run` no longer allocates an unbound graph output** from the activation arena. It returns `FE_ERR_SHAPE`, so `fe_plan_required_arena` is the whole activation need. Only a model the loader did not produce can reach this case.
- **Planner: the graph output stays live to the last step under v1 options too** (`fe_plan_memory`, `FE_PLAN_GREEDY_V1`). Previously, a later dead node could reuse its bytes before the runtime copied it out.
  Plans, and so FEMD bytes, are unchanged for graphs whose output is the last node's. The ESP32-S3 reference artifact (sha256 `18b6fad0…`) is byte-identical with and without this change.

### Fixed

- **libFuzzer coverage of the ONNX parser** (`CMakeLists.txt`, CI `fuzz`
  leg, `CONTRIBUTING.md`). Previously only the fuzz harness was built with
  `-fsanitize=fuzzer`. The parser and its dependencies were compiled without
  coverage instrumentation, so libFuzzer had almost no feedback from the code
  under test. The new opt-in `FERRITE_FUZZ` option (Clang only; requires
  `FERRITE_SANITIZE=ON` and `FERRITE_ENABLE_IMPORTER=ON`) compiles every
  target with `-fsanitize=fuzzer-no-link` and defines `fuzz_onnx_fuzzer`.
  The target is no longer created implicitly in Clang builds. The CI fuzz leg
  configures with `-DFERRITE_FUZZ=ON`. Default builds are unchanged.
- **Coverage gate: negative gcov counts** (`CMakeLists.txt`). The threaded
  tests (`test_parallel`, `test_plan_ws`) raced on GCC's non-atomic profile
  counters (GCC PR 68080), which can produce negative branch counts. gcovr
  rejects those, so the coverage leg could fail intermittently.
  `FERRITE_COVERAGE=ON` now adds `-fprofile-update=atomic` when a probe shows
  the toolchain can compile and link it, and warns otherwise. Builds without
  `FERRITE_COVERAGE` are unchanged.
- **Golden zoo: PyTorch exports with external data** (`tools/golden_gen.py`).
  Since torch 2.9 the default exporter writes weights to a `.onnx.data`
  sidecar, which Ferrite rejects by design, so both optional `torch_linear_*`
  models failed to load. The export now passes `external_data=False`.

- **ONNX Gelu `approximate`**: every `Gelu` ran the tanh approximation and
  the importer never read `approximate`, so a graph asking for the exact
  form (`approximate="none"`, the ONNX default and what `torch.nn.GELU()`
  exports) was off by up to 4.7e-4 per layer without a word -- 9.4e-3 on
  AcousticLeakNet-Micro's logits after 13 layers, failing
  `acousticferrite/verify_host.py` at 1e-4. The importer now maps absent or
  `"none"` to the new `FE_OP_GELU_ERF` (appended, value 35) and `"tanh"` to
  `FE_OP_GELU`, and refuses any other value. New public kernel
  `fe_gelu_erf`. `FE_OP_GELU` keeps its tanh meaning, so FEMD files written
  earlier load and run exactly as before; FEMD readers that predate op 35
  refuse files containing it (`FE_ERR_DTYPE`) rather than misrun them.
  Behaviour change: re-importing a default `Gelu` now gives the exact form,
  which is slower where `erff` is slow (host MinGW: about +1.5 ms on that
  model).
- **ONNX Gemm attributes (F-01)**: the importer mapped every Gemm to
  `FE_OP_LINEAR` and only printed a warning for `transA`/`transB`/`alpha`/
  `beta`, so `transB=1` (every `nn.Linear` export), `alpha` and `beta`
  silently produced wrong results whenever the weight was square. A load-time
  canonicalisation now folds `transB`, `alpha` and `beta` into the weights
  (copy-on-write when an initializer is shared or declared as graph I/O),
  normalises C (`[N]`, `[1,N]`, `[1]`, `[1,1]`) to a `[N]` bias, and turns an
  omitted or `""` C (or `beta=0`) into a zero bias. `transA=1`, per-row C
  (`[M,1]`, `[M,N]`), computed B/C needing a transform, non-float32 B/C,
  non-finite `alpha`/`beta` and unknown Gemm attributes are refused at load
  with the node name. `fe_linear` now requires a `[N]` bias, as the INT8/INT16
  linear kernels already did.
- **ONNX initializer data types (F-02)**: `data_type` was parsed but never
  checked, so an INT32 or UINT32 initializer (4 bytes per element, like
  FLOAT) loaded with its integers reinterpreted as float32 bit patterns, and
  a missing (UNDEFINED) type loaded as float. Other types failed only when
  their byte count happened not to match, with no message. Only FLOAT
  initializers are now loaded; every other type is refused with the
  initializer's name and the ONNX type id and name. `float_data` was read
  from field 7 (which is `int64_data`) instead of field 4, so standard
  `float_data` initializers could not load at all; it is now read from field
  4, packed or unpacked. The payload must be exactly one of `raw_data` or
  `float_data` with one value per element; conflicting or duplicated
  payloads, typed fields of other types, external or segmented storage,
  duplicate initializer names and empty names are refused. Each dim is
  range-checked as a 64-bit value before narrowing (a dim of 2^32+2 used to
  load as 2), packed `dims` are read, and every check runs before the
  tensor is registered, so a refused initializer leaves no weight entry.
- **ONNX protobuf framing (F-02)**: malformed framing is now a load error
  instead of the end of a message. An invalid wire type (3, 4, 6, 7) used
  to end the enclosing message silently, so a later node or initializer
  could be dropped and never validated, while the load returned success.
  A truncated varint used its partial value (`data_type` `0x10 0x81` loaded
  as FLOAT), a field number at or above 2^32 was truncated to a valid one
  (2^32 + 9 read as `raw_data`), and a truncated unknown field was clamped.
  Field numbers outside [1, 2^29 - 1] are refused, as are wrong wire types
  on `TensorProto.name` / `raw_data` / `data_location`, `GraphProto.node` /
  `initializer` / `input` / `output` / `value_info` and `ModelProto.graph`.
  Unknown fields with valid wire types are still skipped. A failed
  `fe_arena_alloc_tensor` now gives back its header, and a full registry is
  detected before an initializer is allocated, so a refused initializer
  leaves the weight arena as it was.
- **Arena allocator safety (F-06)**: `fe_arena_alloc` formed
  `aligned - base + size` before its bounds check, so a size near
  `SIZE_MAX` wrapped to a small offset: the call succeeded and moved the
  bump pointer backwards (offset 40 with `SIZE_MAX` returned `base + 40`
  and left offset 39), letting later allocations overlap live ones. Its
  alignment checks were `assert`s, gone under `NDEBUG`, so in Release an
  alignment of 3 returned a misaligned pointer, an alignment of 0 masked the
  address to 0, and a huge alignment could wrap the end-offset calculation.
  The padding is now computed from the address
  modulo the alignment, and the bounds check subtracts from the remaining
  space, so no sum can wrap. An alignment that is 0 or not a power of two,
  a NULL or zero-initialised arena, and an arena whose offset exceeds its size
  now return NULL. Every NULL return leaves offset, peak and contents
  unchanged: `fe_arena_alloc_tensor` now also restores the peak when it
  gives back its header, and no longer dereferences a NULL arena.
  `fe_arena_reset`, `fe_arena_used` and `fe_arena_peak` accept NULL. The
  header now documents the zero-byte, reset, threading and field-writing
  rules. Valid requests get the same addresses as before.
- **FEMD sizes and plan bounds (F-07)**: the FEMD loader stored the u64
  `total_activation_bytes` and offsets with a plain `(size_t)` cast but
  checked offsets against the untruncated total, so on a 32-bit device a
  total of 2^32 + 100 became 100 while an offset of 2^31 was accepted;
  `fe_model_run` then wrote at buffer + 2^31 (reproduced on i386). Sizes
  and offsets that do not fit `size_t` are now refused; the all-ones
  "unplanned" offset a 64-bit host writes still loads on 32-bit devices, as
  `SIZE_MAX`. A lifetime's `size_bytes` was never compared with its
  tensor's shape: a smaller value let a kernel write past its slot and past
  the activation buffer (an ASan heap-buffer-overflow from a crafted file on
  any host), and a planned ndim-0 tensor made `fe_plan_apply` write
  `strides[-1]`. Each planned tensor must now be a non-weight tensor whose
  `size_bytes` equals its shape's bytes; lifetime fields above `INT32_MAX`
  are refused rather than converted. A rejected artifact now gives back
  the weight arena (offset and peak) and zeroes the model, which previously
  kept the rejected plan and could still be run. `fe_plan_apply` formed
  `data_bytes + meta_bytes` and `ws_offset + ws_bytes` before comparing,
  and both could wrap (a workspace near `SIZE_MAX` was pointed before the
  buffer); it never checked lifetime ranges against the data region, so a
  plan offset of 2^40 was bound as-is; and an alignment shortfall failed it
  half-way, with the arena advanced and some tensors rebound. It now
  validates every lifetime (index, shape, size, range) and rehearses its
  arena allocations on a copy before writing anything, so it fails with no
  side effects. Valid artifacts and plans load and run with bit-identical
  output (the four committed device artifacts, on 64-bit and i386).
  `fe_plan_apply` costs roughly 40-80 ns more per planned tensor per run.
- **Kernel contracts behind a valid plan (F-07 follow-up)**: two crafted
  FEMD files passed every F-07 check and still overran a buffer at run
  time. `fe_relu` checked its input dtype and element counts but not its
  output dtype, so a RELU into an INT8 tensor stored four bytes per
  element into a one-byte-per-element slot (ASan heap-buffer-overflow WRITE
  in `fe_relu_avx2`); it now requires float32 on both sides and `nbytes`
  covering the element count on both, before either dispatch path runs,
  and writes nothing on error. The loader accepted any `n_scales` up to
  `FEMD_MAX_SCALES`, while the INT8/INT16 MATMUL/LINEAR kernels read one
  scale per output column (an ASan heap-buffer-overflow READ in
  `matmul_int8_core` for a one-scale [8,64] weight); scales on an
  INT8/INT16 tensor must now number exactly `shape[1]` of a 2-D tensor, as
  `fe_quantize_model[_int16]` writes them (zero scales stay legal; other
  dtypes are unaffected). `fe_plan_apply`'s rehearsal and commit now run
  one shared allocation sequence instead of two copies, so the commit
  cannot drift from what was rehearsed. The `fe_model_load` contract now
  says what is and is not validated: node attributes and operator tensor
  signatures are not. No API, ABI or format change; valid artifacts load
  and run as before.
- **Workspace sizes and planned-offset alignment (F-07C)**: the im2col
  workspace size (`fe_node_workspace_bytes`, `fe_conv1d_ws`,
  `fe_conv2d_ws`) was a `size_t` product, so on a 32-bit target 32768 rows
  x 32772 columns of floats (2^32 + 524288 bytes) wrapped to 524288: the
  loader accepted a 512 KiB v2 workspace for it, and a v1 conv let the
  kernel allocate 512 KiB, and both overran (ASan heap-buffer-overflow
  WRITE in `fe_conv1d_ws`, i386). The size now comes from one shared
  helper (`ops/im2col_ws.h`) that forms each product and sum in 64 bits,
  checks every step and refuses a size that does not fit `size_t`:
  `fe_node_workspace_bytes` returns 0 (no workspace; the loader refuses one
  for that node) and the kernels return `FE_ERR_SHAPE` before allocating,
  comparing or writing. The row and position counts, `int` products of
  shape fields, are checked too. Planned offsets were bounds-checked but
  not aligned, so an offset of 1 bound a float32 tensor at a misaligned
  address; the loader and `fe_plan_apply` now require every planned offset
  to be a multiple of its tensor's element size, and the loader requires
  workspace offsets to be multiples of 4 (`fe_plan_apply` leaves such a
  workspace NULL, as it does one out of range). Plans made with
  `FePlanOptions.align` below a planned tensor's element size are now
  refused. Valid artifacts load and run with identical output.
- **ONNX importer robustness**: tensor names of `FE_NAME_LEN` bytes or more
  are refused instead of truncated (two long names could collapse into one
  registry entry); an empty (`""`) node input or output name no longer
  registers a tensor named `""`. Each slot is judged against the operator's
  ONNX signature: an empty required slot is refused, trailing empty optional
  slots are dropped, and an empty optional slot before a present one is
  refused with a diagnostic, since node slots are positional; a graph
  input / value_info declaration no longer overwrites an initializer's shape
  (symbolic dims are ignored, conflicting static dims refused); a 0-D
  initializer is refused with a message instead of silently. A named
  optional output Ferrite does not compute (LayerNormalization `Mean` /
  `InvStdDev`, MaxPool `Indices`, BatchNormalization running stats) is
  refused instead of becoming a never-written tensor, and so is a declared
  graph output that no node, graph input or initializer provides. A model
  declaring more than one graph output is refused, since the runtime
  returns a single output and the rest would silently go missing. A node
  naming more inputs or outputs than `FE_MAX_NODE_INPUTS` /
  `FE_MAX_NODE_OUTPUTS` is refused instead of having its later slots
  silently dropped.
- **ONNX attribute encodings**: a packed `ints` attribute (wire type 2,
  legal protobuf) had its length byte read as the first value and its
  payload parsed as tags, so packed `kernel_shape=[16,16]` loaded as a 2x2
  kernel. Both packed and unpacked `ints` are now decoded, in order. A float
  attribute (`f`) with the wrong wire type or truncated bytes used to load
  with the operator default (LeakyRelu `alpha` became 0.01); it is now
  refused. An `ints` list longer than 8 values, or a value outside the int
  range, used to be cut or narrowed; for `pads`, `strides`, `kernel_shape`
  and `dilations` it is now refused.
- **ONNX MultiHeadAttention refused**: the importer mapped the
  `com.microsoft` op onto Ferrite's MHA kernel, but the contrib op takes
  `(query, key, value, bias, key_padding_mask, ...)` with no projection
  weights while the kernel takes `(x, Wq, Wk, Wv, Wo)`; key/value/bias were
  treated as weight matrices. The op now fails to load with that reason. The
  kernel itself is unchanged.
- **Tensor copy contract (R-1)**: `fe_tensor_copy` checked only dtype and
  element count, then on the contiguous path copied `src->nbytes` bytes, so
  a source whose `nbytes` exceeded its shape, or a destination smaller than
  its shape, was overrun; NULL tensors or data pointers reached `memcpy`,
  overlapping buffers went to `memcpy`, and the strided path trusted any
  stride. Both sides are now validated before anything is written, and an
  overlap other than an exact alias is refused. `fe_model_run`'s final
  output copy and the constant-folding FLATTEN go through the same
  contract (`tests/test_r1_tensor_copy.c`).
- **Slice view size (R-1B)**: R-1 had made a slice's `nbytes` the parent's
  remaining bytes, so `fe_tensor_save` wrote parent rows after a contiguous
  slice (a file the loader refused) and `fe_model_run` refused a row slice
  as a planned input. `fe_tensor_slice` now sets `nbytes` to the view's
  reach, capped at the parent's bytes past the slice start
  (`tests/test_r1b_slice_views.c`).
- **Model input contract (S1)**: `fe_model_run` copied the caller's input
  into a v2 artifact's planned slot whenever the two `nbytes` matched, in
  memory order, so a transposed, broadcast or strided view, or an INT32
  input to a FLOAT32 model, ran with `FE_OK` and wrong output; a v1 artifact
  bound such an input in place. The input must now have the planned shape,
  the graph input's dtype, a dense row-major layout and no element inside
  the activation buffer, checked before any runtime state changes
  (`tests/test_model_input.c`). The loader also checks the header's input
  shape against the tensor registry.
- **Node outputs in FEMD artifacts (N4)**: the loader checked only that a
  node's output index was in range, so a node writing a weight wrote into
  the caller's artifact buffer (or the arena copy, changing the model for
  later runs) and a node writing the graph input wrote into the caller's
  input. Both, including a weight as a node's second output and the graph
  input registered as a weight, are now refused at load with `FE_ERR_SHAPE`
  (`tests/test_femd_node_outputs.c`).
- **Multi-head attention output (D1)**: `fe_multihead_attention` projected
  the heads with `raw_matmul(o, wo, o)`, which zeroes its output before
  reading its input, so every output element was 0. Fixed in
  `ops/sequence.c` and checked against an independent double-precision
  reference (`tests/test_attention.c`).
- **ReLU on strided views (D4)**: `fe_relu` did not check strides, so a
  transpose, column slice or broadcast view was read in memory order with
  `FE_OK`; the host engine binds the caller's input in place, so this gave
  wrong inference. Both sides must now be row-major contiguous; exact in
  place is allowed, partial overlap refused (`tests/test_relu_views.c`).
- **Kernel contract regressions (N3B)**: CONV1D with an empty input or
  weight but non-empty output, runtime FLATTEN dtype/count/layout/overlap,
  BATCHNORM/GROUPNORM/LAYERNORM per-channel parameters that are not exactly
  C dense float32 values, and `fe_im2col` with `C_in * K` beyond `int` are
  refused with nothing written (`tests/test_n3b_contracts.c`).
- **Elementwise output/input overlap (NEW-4, NEW-7)**: `fe_add`, `fe_sub`,
  `fe_mul`, `fe_div` and the scalar-operand family (`fe_add_scalar`,
  `fe_sub_scalar`, `fe_mul_scalar`, `fe_div_scalar`, `fe_neg`) read and wrote
  index by index with no overlap check, so an output starting inside an
  input returned `FE_OK` with wrong values that differed between AVX2 and
  scalar builds. An output disjoint from the inputs or exactly an input is
  accepted; any other overlap is `FE_ERR_SHAPE` with nothing written
  (`tests/test_new4_overlap.c`, `tests/test_new7_scalar_overlap.c`).
- **Broadcast Add**: `fe_infer_shapes` gave `FE_OP_ADD` the NumPy/ONNX
  broadcast shape, but the runtime sent every unequal pair to
  `fe_bias_add`, so e.g. `[2,1] + [1,4]` passed inference and failed at run
  time. A new public kernel `fe_add_broadcast` executes the general case;
  equal shapes keep `fe_add` and a last-axis `[C]` bias keeps `fe_bias_add`,
  in both the host engine and the device runtime
  (`tests/test_broadcast_add.c`).
- **Folded constants and graph inputs (NEW-2, NEW-5, NEW-5B)**: constant
  folding left a zero-input `FE_OP_INPUT` feed of weights that dead-code
  elimination kept, so `fe_graph_find_input` took the folded weight as the
  graph input and `fe_model_save` wrote an artifact the loader refused.
  Dead-code elimination now reclaims such feeds, and `fe_model_save`
  refuses a folded feed or a weight as the graph input before writing
  (`tests/test_new2_fold.c`). A genuine explicit `FE_OP_INPUT` node (no
  inputs, one output, the graph input) is now written, loaded and run as a
  no-op instead of being refused at load; a second such node, or one with
  several outputs or naming another tensor, is refused by both writer and
  loader (`tests/test_new5_explicit_input.c`). The writer also refuses a
  zero-input, zero-output `FE_OP_INPUT` node, so a successful save implies a
  successful load (`tests/test_new5b_writer_guard.c`).
- **FP16/BF16 weight shadows (NEW-3)**: `fe_model_run` gave the kernels a
  by-value copy of the caller's weight arena, so the FP32 shadow allocated
  on the first run lay past the caller's offset and the caller's next
  allocation could overwrite it, giving wrong output on the next run. The
  shadow is now allocated from the caller's arena (offset and peak cover
  it), a shadow the caller released is rebuilt, and a run whose
  half-precision weights were released is refused with `FE_ERR_BOUNDS`
  (`tests/test_fp16_shadow.c`).
- **FLATTEN shape inference (NEW-6, NEW-8)**: `rule_flatten` set the output
  dtype to FLOAT32, so every non-float32 FLATTEN failed with
  `FE_ERR_DTYPE` in the host engine, constant folding or at run time; the
  output now keeps the input dtype (`tests/test_new6_flatten_dtype.c`). It
  also formed the element count as an unchecked `int` product, so
  `[4, 1073741825]` overflowed (undefined behaviour) and inferred `[4, 1]`;
  an input or output shape `fe_shape_bytes` refuses is now `FE_ERR_SHAPE`
  with nothing written (`tests/test_new8_flatten_overflow.c`). Mutation
  testing of the NEW-8 fix is incomplete.
- **Planned tensor size cap (A2)**: the planner cast each tensor's
  unchecked `size_t` byte count to `int`, so a 2^31-byte tensor planned as
  -2^31 and a 2^32-byte one as 0; `fe_plan_verify`, `fe_model_save` and
  `ferrite_compile` accepted these and only `fe_model_load` refused the
  artifact. Plans are now refused when a tensor exceeds
  `FE_PLAN_MAX_TENSOR_BYTES` (`INT32_MAX`) or its sizes do not fit
  (`tests/test_a2_plan_size.c`).
- **Planner header on Windows (F-04 follow-up)**: a `FePlanWorkspace` field
  named `near` collided with the empty `near` macro from `<windows.h>`;
  `tests/test_windows_header.c` (WIN32 only) keeps the header compiling
  after `<windows.h>`.
- **`ferrite_compile --in-shape` (NEW-8B)**: the override was written into
  the graph input after shapes had already been inferred, and the result of
  re-running `fe_infer_shapes` was ignored, so an overflowing shape reached
  planning and `fe_model_save` (exit 0, an artifact only the loader
  refused), and a valid override of a static input saved stale downstream
  shapes. `tools/in_shape.h` now validates the shape where it enters the
  graph (rank, extents, and count/stride/byte overflow), refuses to reshape
  a static input, and requires shape inference to succeed
  (`tests/test_new8b_in_shape.c`).
- **AcousticLeakNet-Micro firmware weight arena**: the firmware allocated a
  fixed 112 KB weight arena sized from a v1 artifact. `femd_load_exact`
  (`acousticferrite/firmware/main/weight_arena.h`) loads into a proven upper
  bound (`femd_weight_arena_bound`), then allocates exactly what the load
  used plus any FP32 shadows (`femd_weight_run_extra`) and reloads
  (`tests/test_weight_arena.c`, host only). Run on one ESP32-S3 by the authors in the
  Stage 2 validation (2026-12-08): the Stage 2 log records the weight arena
  (1,456 B, probe bound 93,324 B). That firmware was built from development
  commit `1ae3d3b` plus uncommitted changes (`App version: 1ae3d3b-dirty`).
  On 2026-12-10, firmware was rebuilt in a fresh clone of development commit
  `93ff0ca`, from which this release was assembled (see `PROVENANCE.md`).
  - Its Ferrite code matches Stage 2: 133/133 functions and both dispatch
    tables (`check_ferrite_code.py`).
  - Its embedded model and test-bank data, configuration and flags are
    identical.
  - It is 16 B larger, because of the embedded paths and version string.

  The 2026-12-10 rebuild was not flashed. On 2026-12-14, firmware built
  from a clean checkout of the release source was flashed to the same
  board and passed the unchanged Stage 2 checker: identical outputs on
  12/12 windows, and the same weight arena. See
  `docs/validation-evidence.md`.
- **INT16 activation scale**: `max/32767` (was reusing the INT8 `max/127`).
- **QUANT=OFF device build**: half-precision upconversion paths in
  `runtime/kernels.c` previously triggered an implicit-declaration error;
  they now fail loudly with `FE_ERR_DTYPE` + log when FLOAT16/BFLOAT16
  storage is requested on a build without quantization.
- **FEMD plan lifetimes**: the artifact serializes plan lifetimes; omitting
  them made `fe_plan_apply` fail to bind activation pointers after load
  (`fe_model_run` reported `FE_ERR_NULL` on every node).
- **CI legs repaired** (reported green in the development repository at the time; not re-verified on this release tree, and the `pi` leg cannot build this tree; see "Known issues"):
  - *Fuzzer → libFuzzer bridge* (`fuzz/fuzz_onnx_libfuzzer.c`): the parser
    entry is `fuzz_onnx_input`; a new shim exports `LLVMFuzzerTestOneInput`
    (the symbol libFuzzer's `main()` calls), and the CMake probe now detects
    Clang libFuzzer instead of always failing a duplicate-`main` link.
  - *Perf gate honesty* (`tools/bench_avx2.c`): the bench timed the AVX2
    kernel against itself (`fe_matmul` dispatches via CPUID) and against a
    naive loop `-O3` optimizes away entirely. The scalar side is now pinned
    down — `fe_matmul_scalar`'s i-k-j kernel and a plain add loop, both with
    volatile stores so neither can be vectorized or folded — and the output
    carries a naive-vs-AVX2 checksum agreement bar as a measurement-integrity
    check. The baseline was re-seeded from the Linux Release runner
    (matmul 4.78x / elementwise 3.92x / gemm 15.65x) at a 30% threshold,
    with a 200-pass elementwise window to average out shared-runner jitter.
  - *ESP32 component* (`idf/ferrite/CMakeLists.txt`): `FERRITE_ROOT`
    resolution with a fallback for deeper component copies; `optim/
    shape_infer.c` compiled on the device (the runtime re-infers shapes on
    every plan build); `esp_timer` linked through the `PRIV_REQUIRES`
    dependency graph instead of a bare `-lesp_timer` that no search path
    resolved.

### Known issues

- **Raspberry Pi Zero W is experimental and not validated.** A local
  reproduction of the `pi` leg (2026-12-14) found:
  - the cross-build fails: `tools/bench.c` includes the x86-only
    `<cpuid.h>`;
  - the tests that build abort under qemu-user, because LeakSanitizer cannot
    run there;
  - the Ubuntu armhf toolchain and libc produce ARMv7 code, which stops with
    SIGILL on an ARM1176 (ARMv6) CPU model.

  The `pi` leg is non-gating (`continue-on-error`). Claims of a working or
  CI-verified Pi build were removed from `README.md`, `docs/roadmap.md` and
  `docs/pi-zero-w-port.md`.
- **CI on the release tree.** The workflow has not yet run on this release
  tree. Its jobs were reproduced locally; the results are recorded in
  `docs/roadmap.md`.

### Notes

- MSVC is still rejected at configure time (profiler/threadpool POSIX clock
  plumbing predates the platform seam); lifting the rejection is tracked as
  a follow-up once winpthread plumbing lands.
- The legacy `Makefile` is synced for the new targets but is not CI-verified;
  CMake is canonical.
- The CI legs were reported green in the development repository at the
  time. CI has not yet run on the release tree. On 2026-12-14 the job
  commands were reproduced locally on this tree, except the `windows` job
  (MSYS2 UCRT64 used instead of MINGW64) and the `esp` job in its container
  (a native ESP-IDF v5.4.4 build passed instead); the `pi` leg fails (see
  "Known issues"). The perf baseline is seeded from the Ubuntu runner, and
  the ESP32 leg is a compile gate only (flashing is a documented manual
  step in `docs/esp32s3/REPRODUCE.md`).
- Validation status of the reliability hardening series: every change
  builds and passes its registered tests in a local Windows MinGW Debug
  build and a Release `-Werror` build with sanitizers off. Since then the
  host suite passed 44/44 from a fresh Linux clone, and firmware with the
  same Ferrite code ran on one ESP32-S3 (`docs/validation-evidence.md`).
  On 2026-12-14 the suite also passed under ASan/UBSan with GCC and Clang
  on Linux, and firmware built from the release source ran on that
  ESP32-S3. Not yet done: the CI legs on GitHub Actions for this tree,
  32-bit runs, the ONNX Runtime comparison on the artifact path in CI,
  and mutation testing of the FLATTEN overflow fix (NEW-8, above).