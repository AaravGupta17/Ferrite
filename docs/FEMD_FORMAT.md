# FEMD model artifact format (version 2)

FEMD is the file `ferrite_compile` writes and the device loads. It contains:
* the graph (tensors and nodes in execution order);
* the weights inline;
* the activation memory plan resolved on the host.

The device does no shape inference or planning.

This page describes the format as implemented in `runtime/model_ser.c` (header comment, `fe_model_save` and the parser) and `runtime/model_ser.h`. **If this page and the code disagree, the code is authoritative**; please report the discrepancy.

## Conventions

* All integers and floats are **little-endian**, fixed width. `f32` is an IEEE-754 binary32.
* `shape[]` means `ndim` values of `u32`.
* There is no padding between fields, except the v2 weight-payload pad described below.
* No checksum is stored. Integrity is checked by the reader's structural validation plus, in the reproduction procedure, a sha256 of the whole file.

## Layout

| Field | Type | Notes |
|---|---|---|
| magic | 4 bytes | `"FEMD"` |
| version | u32 | 1 or 2. Readers accept `1 ≤ version ≤ FERRITE_MODEL_VERSION` (currently 2). The writer emits 1 when the plan has no v2 content, byte-identical to the pre-v2 writer. |
| n_tensors | u32 | ≤ `FE_MAX_TENSORS` of the reading build |
| n_nodes | u32 | ≤ `FE_MAX_NODES` |
| in_tidx | u32 | graph input tensor |
| out_tidx | u32 | graph output tensor |
| input_ndim | u8 | ≤ `FERRITE_MAX_DIMS` |
| input shape | u32 × input_ndim | fixed input shape |
| **tensors** | × n_tensors | registry order, see below |
| **nodes** | × n_nodes | topological (execution) order, see below |
| total_activation_bytes | u64 | size of the planned activation region |
| n_lifetimes | u32 | |
| lifetimes | × n_lifetimes | `i32 tensor_idx, i32 first_use, i32 last_use, i32 size_bytes`. The loader **re-derives** live ranges from node order; the stored `first_use`/`last_use` are not trusted. |
| offsets | u64 × n_tensors | plan offset of each tensor. All-ones means unplanned. |
| *v2 only:* input_planned | u8 | the graph input has a lifetime and is copied into the arena at the start of a run |
| *v2 only:* n_ws | u32 | number of per-node workspaces |
| *v2 only:* workspaces | × n_ws | `u32 node (topological position), u64 offset, u64 bytes, u32 tile` |
| (end) | — | **EOF required**: trailing bytes are rejected |

### Tensor record

| Field | Type | Notes |
|---|---|---|
| is_weight | u8 | |
| dtype | u8 | 0 FLOAT32, 1 INT8, 2 INT32, 3 FLOAT64, 4 FLOAT16, 5 INT16, 6 BFLOAT16 (`core/types.h`) |
| ndim | u8 | |
| shape | u32 × ndim | |
| act_scale | f32 | 0 = dynamic |
| n_scales | u32 | per-channel weight scales |
| scales | f32 × n_scales | for INT8/INT16, must equal `shape[1]` of a 2-D tensor |
| *weights only:* nbytes | u64 | must equal the shape's byte count |
| *weights only, v2:* pad | u8 (≤ 15), then `pad` bytes | makes the payload start 16-byte aligned **in the file**. The writer emits zeros; the reader skips the bytes without checking their value. |
| *weights only:* payload | nbytes | raw little-endian data |

### Node record

| Field | Type | Notes |
|---|---|---|
| op | u8 | `FE_OP_*` value from `graph/graph.h` |
| n_inputs, n_outputs | u8, u8 | |
| inputs, outputs | u32 × n_inputs, u32 × n_outputs | tensor indices |
| attrs | op-dependent | see the next table |

| Op | Attributes |
|---|---|
| CONV1D | `i32 stride, i32 pad` |
| CONV2D, DWCONV2D | `i32 sh, sw, ph, pw` |
| MAXPOOL, AVGPOOL | `i32 kh, kw, sh, sw` |
| BATCHNORM, LAYERNORM | `f32 eps` |
| GROUPNORM | `i32 groups, f32 eps` |
| MULTIHEAD_ATTN | `i32 num_heads` |
| GEMM | `i32 transA, transB, f32 alpha, f32 beta` |
| LEAKY_RELU | `f32 negative_slope` |
| ELU | `f32 alpha` |
| all others | none |

## Alignment and in-place weights

`fe_model_load_mem` aliases each weight payload in place when the payload's address is aligned for its dtype. Otherwise it copies the payload into the weight arena. Correctness does not depend on which happens; only RAM cost does.

v2 pads payloads to 16-byte file offsets, so an artifact embedded at a 16-byte-aligned address aliases every weight. `ferrite_compile --emit-header` emits such an array.

The buffer must outlive the model and must not be modified.

## What the loader validates, and what it does not

Validated (`model_ser.h`, `fe_model_load` contract):
* magic and version;
* every count and extent against the build's ceilings;
* weight `nbytes` against shape;
* plan offsets fit `size_t`, lie inside `total_activation_bytes`, and are aligned to the element size;
* workspaces in bounds and 4-byte aligned;
* graph structure: input counts per op; one output per node; execution order; single producer; output reachable;
* **plan lifetimes**: tensors live at a common step occupy disjoint bytes, except the planner's declared in-place pair;
* EOF.

On failure, the arena is restored and the model is zeroed.

**Not validated:**
* node attributes, which are narrowed from u32 to `int` unchecked;
* whether a node's tensors match its operator's dtype or shape signature.

The kernels' own argument checks are the only guard there. **Treat FEMD files from untrusted sources as untrusted code input** (see `SECURITY.md`).

## Example: the validated ESP32-S3 artifact

`acousticferrite` AcousticLeakNet-Micro, `acoustic_model.femd`:

| Property | Value |
|---|---|
| Size | 81,708 B |
| sha256 | `18b6fad0d1f13be61645b5c79791ea06ad69edeb21b4fcadaad009415a8fe84c` |
| Header | version 2; 57 tensors; 28 nodes; in_tidx 0; out_tidx 56; input `[1,2,512]` |
| Plan | planned activations 79,872 B |

## Compatibility

* Readers accept v1 and v2.
* A v2 writer writes v1 whenever no v2 field is needed.
* There is no forward compatibility: a reader rejects `version > FERRITE_MODEL_VERSION`.
* Ceilings (`FE_MAX_NODES`, `FE_MAX_TENSORS`, `FERRITE_MAX_DIMS`) are properties of the **reading build**. An artifact valid on the host (default config) can be rejected by a device build with lower ceilings. The ESP-IDF component uses 48 / 96 / 4 (`idf/ferrite/config/config.h`).
