// runtime/model_ser.h — FEMD model artifact save/load (Section 2.2).
//
// ferrite-compile serializes a fully-planned model to one self-contained
// artifact (magic "FEMD"): per-tensor registry entries (shape, dtype,
// is_weight, per-channel scales, static act_scale) with each weight's bytes
// inline, nodes in topological order (op + tensor indices + attrs), and the
// resolved memory plan (arena total + per-tensor offsets). The loader
// (femd_load) reconstructs a FeGraph + FePlan and resolves every node to a
// kernel through fe_kernels_get — no protobuf, no shape inference, no
// optimizer reach the device.
//
// The reader is deliberately strict: little-endian fixed-width fields,
// magic + version check, every count bounds-checked against config.h
// ceilings, and a trailing-byte check (nothing may follow the payload).
// This is a no-sandbox device input, so it is at least as defensive as the
// ONNX parser.
#ifndef FERRITE_MODEL_SER_H
#define FERRITE_MODEL_SER_H

#include "types.h"
#include "graph.h"
#include "allocator.h"
#include "memory_planner.h"
#include "exec_plan.h"
#include <stdio.h>

#define FERRITE_MODEL_MAGIC     "FEMD"
/* Highest version written/read. 2 adds the planned input and kernel
 * workspace; plans without them are still written as version 1. */
#define FERRITE_MODEL_VERSION   2u

/* A femd_load'd model: self-contained graph metadata, cached plan, and the
 * pre-resolved flat step array (kernel fns, not op codes). */
typedef struct {
    FeGraph    graph;
    FePlan     plan;
    int        n_steps;       /* == graph.n_nodes */
    FeExecStep steps[FE_MAX_NODES];
    int        in_tidx;       /* graph input tensor index  */
    int        out_tidx;      /* graph output tensor index */
    int        in_ndim;       /* the input shape the artifact was planned
                               * for; a different shape is rejected loudly */
    int        in_shape[FERRITE_MAX_DIMS];
} FeModel;

/*
 * Serialize a fully-planned model to `f`. The graph must already be
 * topologically sorted and memory-planned (fe_onnx_load + fe_optimize +
 * fe_plan_memory), with weight data bound to the weight tensors
 * (fe_runtime_alloc_weights); `in_tidx`/`out_tidx` are the graph
 * input/output tensor indices. Weights are serialized inline per tensor.
 *
 * Graph input (NEW-5): the header's in_tidx is the one graph input. A
 * hand-built graph may also carry one explicit FE_OP_INPUT node with no
 * inputs whose single output is in_tidx; it is written as is and executes
 * as a no-op (the run binds the caller's input to in_tidx). Refused with
 * FE_ERR_SHAPE before any byte is written: a weight as in_tidx; an
 * FE_OP_INPUT node with no inputs whose outputs are weights (a constant
 * left by folding, NEW-2); a second such node, one with several outputs
 * or with none (NEW-5B), or one naming another tensor (an input the
 * format cannot describe).
 *
 * Graph output (R1): `out_tidx` must be fe_graph_find_output(g), the tensor
 * the planner keeps live to the last step and fe_runtime_run copies out;
 * any other index is refused with FE_ERR_SHAPE (never substituted).
 *
 * Writer/loader contract: the artifact is serialized into memory and parsed
 * by the loader's own validation (fe_model_load's structure, plan-bounds and
 * lifetime/overlap rules) before any byte reaches `f`. Whatever the loader
 * would refuse is refused here with the loader's status, except that a
 * loader FE_ERR_IO (bytes that do not parse, e.g. a weight whose nbytes
 * disagrees with its shape) is reported as FE_ERR_SHAPE. On any refusal --
 * and on FE_ERR_NOMEM, if the in-memory copy cannot be allocated -- nothing
 * is written: `f`, the graph and the plan are untouched. The artifact is
 * written with one fwrite; an I/O error there (FE_ERR_IO) may leave part of
 * it in `f`. The in-memory copy costs about the artifact's size in heap.
 * For a version-2 artifact with weights, `f` must support ftell (read once,
 * before writing; the weight padding depends on the absolute position).
 */
FeStatus fe_model_save(FILE *f, const FeGraph *g, const FePlan *plan,
                       int in_tidx, int out_tidx);

/*
 * Parse a FEMD artifact. Weight bytes are arena-allocated from
 * `weight_arena`; activation data is not read (the device supplies its own
 * buffer at run time and fe_plan_apply assigns offsets). Every node is
 * resolved to a kernel wrapper; an op without a kernel fails loudly.
 *
 * What is validated: counts against their ceilings (tensors, nodes,
 * lifetimes, workspaces, scales), at least one input per node except at
 * most one FE_OP_INPUT feed with no inputs and exactly one output, which
 * must be in_tidx (NEW-5), tensor and node indices, dtypes, shapes
 * (rank, positive extents, element count fits int), weight payload sizes
 * against their shapes, and the memory plan: total_activation_bytes and
 * every offset must fit this target's size_t (refused, never truncated;
 * the all-ones "unplanned" offset is the one value mapped, to SIZE_MAX),
 * each planned tensor must be a non-weight tensor whose size_bytes equals
 * its shape's byte count, whose range lies inside the total and whose
 * offset is a multiple of its element size, and each v2 workspace must lie
 * inside the total at a 4-byte-aligned offset and cover its node's need
 * (computed in 64 bits, so it cannot wrap on a 32-bit target). Scales
 * on an INT8/INT16 tensor must number exactly shape[1] of a 2-D tensor.
 * Graph structure (FE_ERR_SHAPE): every node other than the feed has the
 * input count its kernel reads (2 or 3 for the convolutions, whose third
 * input is the optional bias; one fixed count for every other operator)
 * and exactly one output; FE_OP_OUTPUT nodes and FE_OP_INPUT nodes other
 * than the feed are refused; nodes are in execution order, so every node
 * input is a weight, in_tidx or the output of an earlier node; no tensor
 * has two producers; and out_tidx is a weight, in_tidx or a node's output.
 * Plan lifetimes (FE_ERR_SHAPE), from intervals the loader derives from the
 * node order -- the stored first_use/last_use are never used: no tensor has
 * two lifetimes; each names a tensor a node produces, or the graph input
 * (when input_planned, or, unplanned, when an FE_OP_INPUT feed names it);
 * every tensor a node produces (intermediate, dead tail or graph output)
 * has one, so fe_model_run allocates nothing beyond what
 * fe_plan_required_arena counts; two tensors live at a common step (inclusive [producer, last reader]; a
 * planned input from step 0; the graph output to the last step, since it is
 * copied out afterwards) occupy disjoint bytes, except the planner's
 * in-place pair (an elementwise unary op or FLATTEN whose FLOAT32 input,
 * not the graph output, has it as last reader and the output's size, at
 * the same offset); and no workspace shares a byte with a tensor live at
 * its node. An unplanned graph input is the caller's buffer and is not
 * checked.
 *
 * What is not: node attributes (strides, pads, pool sizes, groups, heads,
 * ...) are narrowed from u32 to int unchecked, and a node's tensors are not
 * checked against its operator's dtype or shape signature; the kernels'
 * own argument checks are what stand between such a file and the buffers.
 * Treat artifacts from untrusted sources accordingly.
 *
 * On any failure the weight arena's offset and peak are restored and *m is
 * zeroed, so nothing of a rejected artifact can be used.
 */
FeStatus fe_model_load(FILE *f, FeArena *weight_arena, FeModel *m);

/*
 * Load from an artifact already in memory, aliasing its weights instead of
 * copying them.
 *
 * `buf` must outlive the model and stay unmodified. Weight tensors become
 * views onto it, so the arena pays only for metadata and the scale arrays:
 * a model whose weights exceed RAM still loads, provided the bytes are
 * addressable. On an ESP32 a `const` array from
 * `ferrite-compile --emit-header` is XIP/flash-cached and qualifies, which
 * is what lets weights execute in place out of flash with only activations
 * in SRAM.
 *
 * Aliasing is per tensor and best-effort: the payload lies at whatever
 * offset the writer produced, so a tensor is aliased only when that offset
 * is aligned for its dtype, and copied into the arena otherwise. INT8
 * always aliases. Correctness never depends on which path a tensor takes --
 * only how much arena it costs. Compare fe_arena_used() against the weight
 * bytes to see how much was aliased.
 *
 * Validation and failure behaviour are those of fe_model_load.
 *
 * Nothing writes through these tensors, so read-only memory is fine.
 * Quantizing or repacking a model loaded this way is not: those rewrite
 * weights in place and must be done on the host, before the artifact is
 * written.
 */
FeStatus fe_model_load_mem(const void *buf, size_t n,
                           FeArena *weight_arena, FeModel *m);

/*
 * Execute one inference from the in-memory model. Mirrors the runtime's
 * static-plan loop but performs zero shape analysis: an input whose shape
 * differs from the artifact's planned input shape is rejected (the artifact
 * is fixed-shape by construction). The input must also have the graph
 * input's dtype (FE_ERR_DTYPE), be dense -- row-major contiguous with nbytes
 * covering its shape and data present (FE_ERR_SHAPE / FE_ERR_NULL); a
 * transpose, column or other strided view is refused whatever its nbytes,
 * so pack one first with fe_tensor_contiguous -- have data aligned to its
 * element size, and lie outside the activation buffer, data and FeTensor
 * header alike (FE_ERR_SHAPE); the activation arena must have a buffer
 * (FE_ERR_NULL). These are checked before the arena or any binding
 * changes: a run refused for its input leaves the input, the activation
 * buffer, the arena and the model as they were. (An arena too small for
 * the plan, or a kernel's own refusal, is reported after the reset.) `weight_arena`/`activation_arena` are
 * the caller's arenas (weights on device live in RAM or flash-mapped
 * memory; activations must be >= plan.total_activation_bytes plus the
 * FeTensor metadata overhead fe_plan_apply needs).
 *
 * The activation arena's base (activation_arena->base) must be aligned to
 * FERRITE_PLANNER_ALIGN. Each planned tensor sits at base + its plan offset
 * and must land on a multiple of its element size; a run whose base breaks
 * that for any planned tensor fails with FE_ERR_BOUNDS before any kernel
 * runs or any activation byte is written. A v2 workspace is used only where base + its offset is a
 * multiple of 4; otherwise the kernel allocates its own scratch.
 *
 * Weight arena ownership (NEW-3): pass the weight arena the model was
 * loaded into, on every run. The first run that needs the FP32 upconvert of
 * a FLOAT16/BFLOAT16 weight allocates it from that arena and caches it in
 * the model; the arena's offset (and peak) advance to cover it, on a failed
 * run too, so later fe_arena_alloc calls by the caller never overlap it.
 * Each such shadow costs one FeTensor header plus 4 bytes per element,
 * once. A shadow allocation that does not fit fails the run with
 * FE_ERR_NOMEM, leaving the offset, the cache and the arena's bytes as they
 * were for that weight; shadows built earlier in the run stay cached and
 * counted. The model never releases arena space itself; a shadow lives as
 * long as the model's weights. Moving the offset back over the model's
 * storage (fe_arena_reset, or restoring an offset saved before a run that
 * built a shadow) ends the model, as it always has for its weights: reload
 * it, which starts with no shadows. A run refuses with FE_ERR_BOUNDS,
 * before any state changes, when a half-precision weight or a cached
 * shadow lies in the arena's buffer but not below its offset; once the
 * caller has allocated over that space again, the release can no longer be
 * detected and the run's result is undefined. A model is not reentrant:
 * runs on one model (or one weight arena) must not overlap.
 */
FeStatus fe_model_run(FeModel *m, FeArena *weight_arena,
                      FeArena *activation_arena,
                      const FeTensor *input, FeTensor *output);

#endif /* FERRITE_MODEL_SER_H */