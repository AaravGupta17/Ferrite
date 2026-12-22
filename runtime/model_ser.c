/* runtime/model_ser.c — FEMD model artifact serialization (Section 2.2).
 *
 * The counterpart to core/tensor_ser.c's strict little-endian field I/O.
 * Format, all fields little-endian fixed-width:
 *
 *   magic[4] = "FEMD"
 *   u32 version
 *   u32 n_tensors, u32 n_nodes
 *   u32 in_tidx, u32 out_tidx
 *   u8  input_ndim; input shape[]
 *   per tensor (n_tensors), in registry order:
 *       u8 is_weight
 *       u8 dtype
 *       u8 ndim
 *       shape[]
 *       f32 act_scale           (0 = dynamic)
 *       u32 n_scales            (per-channel weight scales)
 *       f32 scales[]
 *       if is_weight: u64 nbytes, [v2: u8 pad + pad zero bytes], raw data
 *           (v2 pads so every payload starts 16-byte aligned in the file;
 *           an artifact embedded at a 16-byte-aligned address then aliases
 *           every weight in place instead of one FP32 tensor in four)
 *           (weights carry their payload
 *           inline so the reader stream is self-describing and no blob
 *           offsets need computing)
 *   per node (n_nodes, in topological order):
 *       u8  op
 *       u8  n_inputs, n_outputs
 *       u32 inputs[], outputs[]
 *       attrs (op-dependent)
 *   u64 total_activation_bytes
 *   u32 n_lifetimes
 *   per lifetime (n_lifetimes): i32 tensor_idx, i32 first_use,
 *       i32 last_use, i32 size_bytes   (fe_plan_apply re-reads these)
 *   u64 offsets[n_tensors]      (the resolved memory plan)
 *   version 2 only -- the parts of a v2 plan a v1 plan does not have:
 *       u8  input_planned       (the graph input has a lifetime above and is
 *                                copied into the arena at the start of a run)
 *       u32 n_ws
 *       per workspace: u32 node (topological position), u64 offset,
 *                      u64 bytes, u32 tile
 *   trailing check: EOF required
 *
 * A plan with no v2 contents is written as version 1, byte for byte what
 * the pre-v2 writer produced, so earlier artifacts reproduce exactly.
 *
 * Attrs encoding (per node, after inputs/outputs):
 *   CONV1D       i32 stride, i32 pad
 *   CONV2D       i32 sh, sw, ph, pw
 *   DWCONV2D     i32 sh, sw, ph, pw   (channels come from the weight shape)
 *   MAXPOOL/AVGPOOL i32 kh, kw, sh, sw
 *   BATNORM      f32 eps
 *   LAYERNORM    f32 eps
 *   GROUPNORM    i32 groups, f32 eps
 *   MULTIHEAD    i32 num_heads
 *   GEMM         i32 transA, transB, f32 alpha, f32 beta
 *   LEAKY_RELU   f32 negative_slope
 *   ELU          f32 alpha
 *   others: no attrs
 *
 * The reader is deliberately strict: magic + version check, every count and
 * extent bounds-checked against config.h ceilings, and a trailing-byte
 * check. This file is read by devices with no filesystem sandboxing, so it
 * is at least as defensive as the ONNX parser.
 */

#include "model_ser.h"
#include "kernels.h"
#include "engine.h"
#include "op_check.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* --- Little-endian fixed-width field I/O (format is LE on all hosts) --- */

/*
 * The writer's sink: a growable heap buffer. fe_model_save serializes the
 * whole artifact here, has the loader's own parser validate it, and only
 * then hands it to the caller's stream, so a refused model writes nothing.
 */
typedef struct {
    unsigned char *buf;
    size_t         len, cap;
} FeWr;

static FeStatus wr_bytes(FeWr *w, const void *p, size_t n) {
    if (n > w->cap - w->len) {
        if (n > SIZE_MAX - w->len) return FE_ERR_NOMEM;
        size_t cap = w->cap ? w->cap : 4096;
        while (cap - w->len < n)
            cap = cap > SIZE_MAX / 2 ? SIZE_MAX : cap * 2;
        unsigned char *nb = (unsigned char *)realloc(w->buf, cap);
        if (!nb) return FE_ERR_NOMEM;
        w->buf = nb;
        w->cap = cap;
    }
    if (n) memcpy(w->buf + w->len, p, n);
    w->len += n;
    return FE_OK;
}

static FeStatus write_u8(FeWr *f, uint8_t v) {
    return wr_bytes(f, &v, 1);
}
static FeStatus write_u32le(FeWr *f, uint32_t v) {
    unsigned char b[4] = {
        (unsigned char)(v        & 0xFF),
        (unsigned char)((v >> 8)  & 0xFF),
        (unsigned char)((v >> 16) & 0xFF),
        (unsigned char)((v >> 24) & 0xFF),
    };
    return wr_bytes(f, b, 4);
}
static FeStatus write_u64le(FeWr *f, uint64_t v) {
    unsigned char b[8];
    for (int i = 0; i < 8; i++) b[i] = (unsigned char)((v >> (8 * i)) & 0xFF);
    return wr_bytes(f, b, 8);
}
static FeStatus write_f32le(FeWr *f, float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    return write_u32le(f, u);
}

/*
 * Reader over either a FILE or a caller's buffer.
 *
 * The buffer case is not just an optimisation: it is what lets weights
 * be aliased in place rather than copied, and it avoids fmemopen, which
 * MinGW does not provide.
 */
typedef struct {
    FILE                *fp;    /* exactly one of fp / buf is set */
    const unsigned char *buf;
    size_t               n, pos;
    /* fe_model_save's validation parse of its own buffer: every weight
     * becomes a view, aligned or not, because the parse never reads weight
     * data and the model is discarded; nothing is copied. */
    int                  validate_only;
} FeRd;

static FeStatus rd_bytes(FeRd *r, void *dst, size_t n) {
    if (r->fp) return fread(dst, 1, n, r->fp) == n ? FE_OK : FE_ERR_IO;
    if (n > r->n - r->pos) return FE_ERR_IO;
    memcpy(dst, r->buf + r->pos, n);
    r->pos += n;
    return FE_OK;
}
static FeStatus rd_skip(FeRd *r, size_t n) {
    if (r->fp)
        return fseek(r->fp, (long)n, SEEK_CUR) == 0 ? FE_OK : FE_ERR_IO;
    if (n > r->n - r->pos) return FE_ERR_IO;
    r->pos += n;
    return FE_OK;
}
static int rd_at_end(FeRd *r) {
    return r->fp ? (fgetc(r->fp) == EOF) : (r->pos >= r->n);
}

static FeStatus read_u8(FeRd *f, uint8_t *v) {
    return rd_bytes(f, v, 1);
}
static FeStatus read_u32le(FeRd *f, uint32_t *v) {
    unsigned char b[4];
    FeStatus s = rd_bytes(f, b, 4);
    if (s != FE_OK) return s;
    *v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
         ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return FE_OK;
}
static FeStatus read_u64le(FeRd *f, uint64_t *v) {
    unsigned char b[8];
    FeStatus s = rd_bytes(f, b, 8);
    if (s != FE_OK) return s;
    uint64_t out = 0;
    for (int i = 0; i < 8; i++) out |= (uint64_t)b[i] << (8 * i);
    *v = out;
    return FE_OK;
}
static FeStatus read_f32le(FeRd *f, float *v) {
    uint32_t u;
    FeStatus s = read_u32le(f, &u);
    if (s != FE_OK) return s;
    memcpy(v, &u, 4);
    return FE_OK;
}

/* A serialized 64-bit size or offset as a size_t, refused rather than
 * truncated when this target's size_t cannot hold it: on a 32-bit device a
 * total of 2^32 + 100 would otherwise become 100 while offsets were still
 * checked against the full value. */
static int u64_to_size(uint64_t v, size_t *out) {
#if SIZE_MAX < UINT64_MAX
    if (v > (uint64_t)SIZE_MAX) return 0;
#endif
    *out = (size_t)v;
    return 1;
}

/* Sanity cap for per-tensor scale counts and dimension extents.
 *
 * Per-channel quantization emits one scale per output channel, so this
 * bounds the width of a quantized layer. It was 64, which no real model
 * meets: the MNIST classifier's first layer is 784->128 and needs 128.
 * Every quantized artifact was therefore rejected at save time with
 * FE_ERR_SHAPE, which is why none had ever been written.
 *
 * This is a parse-time sanity bound on untrusted input, not a storage
 * limit -- the scale array is arena-allocated, and the arena returns
 * FE_ERR_NOMEM long before this cap matters on a device. Overridable so a
 * target can tighten it. */
#ifndef FEMD_MAX_SCALES
#define FEMD_MAX_SCALES 2048
#endif

static FeStatus write_attrs(FeWr *f, const FeNode *n) {
    FeStatus s;
    switch (n->op) {
        case FE_OP_CONV1D:
            s = write_u32le(f, (uint32_t)n->attrs.conv1d.stride);
            if (s != FE_OK) return s;
            return write_u32le(f, (uint32_t)n->attrs.conv1d.pad);
        case FE_OP_DWCONV2D:
        case FE_OP_CONV2D:
            s = write_u32le(f, (uint32_t)n->attrs.conv2d.stride_h);
            if (s != FE_OK) return s;
            s = write_u32le(f, (uint32_t)n->attrs.conv2d.stride_w);
            if (s != FE_OK) return s;
            s = write_u32le(f, (uint32_t)n->attrs.conv2d.pad_h);
            if (s != FE_OK) return s;
            return write_u32le(f, (uint32_t)n->attrs.conv2d.pad_w);
        case FE_OP_MAXPOOL:
        case FE_OP_AVGPOOL:
            s = write_u32le(f, (uint32_t)n->attrs.pool.kh);
            if (s != FE_OK) return s;
            s = write_u32le(f, (uint32_t)n->attrs.pool.kw);
            if (s != FE_OK) return s;
            s = write_u32le(f, (uint32_t)n->attrs.pool.sh);
            if (s != FE_OK) return s;
            return write_u32le(f, (uint32_t)n->attrs.pool.sw);
        case FE_OP_BATCHNORM:
            return write_f32le(f, n->attrs.batchnorm.eps);
        case FE_OP_LAYERNORM:
            return write_f32le(f, n->attrs.layernorm.eps);
        case FE_OP_GROUPNORM:
            s = write_u32le(f, (uint32_t)n->attrs.groupnorm.groups);
            if (s != FE_OK) return s;
            return write_f32le(f, n->attrs.groupnorm.eps);
        case FE_OP_MULTIHEAD_ATTN:
            return write_u32le(f, (uint32_t)n->attrs.multihead.num_heads);
        case FE_OP_GEMM:
            s = write_u32le(f, (uint32_t)n->attrs.gemm.transA);
            if (s != FE_OK) return s;
            s = write_u32le(f, (uint32_t)n->attrs.gemm.transB);
            if (s != FE_OK) return s;
            s = write_f32le(f, n->attrs.gemm.alpha);
            if (s != FE_OK) return s;
            return write_f32le(f, n->attrs.gemm.beta);
        case FE_OP_LEAKY_RELU:
            return write_f32le(f, n->attrs.leaky_relu.negative_slope);
        case FE_OP_ELU:
            return write_f32le(f, n->attrs.elu.alpha);
        default:
            return FE_OK;
    }
}

static FeStatus read_attrs(FeRd *f, FeNode *n) {
    FeStatus s;
    switch (n->op) {
        case FE_OP_CONV1D: {
            uint32_t stride, pad;
            if ((s = read_u32le(f, &stride)) != FE_OK) return s;
            if ((s = read_u32le(f, &pad)) != FE_OK) return s;
            n->attrs.conv1d.stride = (int)stride;
            n->attrs.conv1d.pad    = (int)pad;
            return FE_OK;
        }
        case FE_OP_DWCONV2D:
        case FE_OP_CONV2D: {
            uint32_t sh, sw, ph, pw;
            if ((s = read_u32le(f, &sh)) != FE_OK) return s;
            if ((s = read_u32le(f, &sw)) != FE_OK) return s;
            if ((s = read_u32le(f, &ph)) != FE_OK) return s;
            if ((s = read_u32le(f, &pw)) != FE_OK) return s;
            n->attrs.conv2d.stride_h = (int)sh;
            n->attrs.conv2d.stride_w = (int)sw;
            n->attrs.conv2d.pad_h    = (int)ph;
            n->attrs.conv2d.pad_w    = (int)pw;
            return FE_OK;
        }
        case FE_OP_MAXPOOL:
        case FE_OP_AVGPOOL: {
            uint32_t kh, kw, sh, sw;
            if ((s = read_u32le(f, &kh)) != FE_OK) return s;
            if ((s = read_u32le(f, &kw)) != FE_OK) return s;
            if ((s = read_u32le(f, &sh)) != FE_OK) return s;
            if ((s = read_u32le(f, &sw)) != FE_OK) return s;
            n->attrs.pool.kh = (int)kh; n->attrs.pool.kw = (int)kw;
            n->attrs.pool.sh = (int)sh; n->attrs.pool.sw = (int)sw;
            return FE_OK;
        }
        case FE_OP_BATCHNORM:
            return read_f32le(f, &n->attrs.batchnorm.eps);
        case FE_OP_LAYERNORM:
            return read_f32le(f, &n->attrs.layernorm.eps);
        case FE_OP_GROUPNORM: {
            uint32_t groups;
            if ((s = read_u32le(f, &groups)) != FE_OK) return s;
            if ((s = read_f32le(f, &n->attrs.groupnorm.eps)) != FE_OK) return s;
            n->attrs.groupnorm.groups = (int)groups;
            return FE_OK;
        }
        case FE_OP_MULTIHEAD_ATTN: {
            uint32_t heads;
            if ((s = read_u32le(f, &heads)) != FE_OK) return s;
            n->attrs.multihead.num_heads = (int)heads;
            return FE_OK;
        }
        case FE_OP_GEMM: {
            uint32_t ta, tb;
            if ((s = read_u32le(f, &ta)) != FE_OK) return s;
            if ((s = read_u32le(f, &tb)) != FE_OK) return s;
            if ((s = read_f32le(f, &n->attrs.gemm.alpha)) != FE_OK) return s;
            if ((s = read_f32le(f, &n->attrs.gemm.beta)) != FE_OK) return s;
            n->attrs.gemm.transA = (int)ta;
            n->attrs.gemm.transB = (int)tb;
            return FE_OK;
        }
        case FE_OP_LEAKY_RELU:
            return read_f32le(f, &n->attrs.leaky_relu.negative_slope);
        case FE_OP_ELU:
            return read_f32le(f, &n->attrs.elu.alpha);
        default:
            return FE_OK;
    }
}

/*
 * Input counts a loaded node may have, per operator: the inputs its kernel
 * wrapper in runtime/kernels.c reads (ex_*: IN(0) .. IN(max-1)). The wrappers
 * index node->inputs[] without consulting n_inputs, so a node with fewer
 * inputs read a slot the loader had zeroed -- tensor 0 -- as the missing
 * operand, and a node with more had the extra ones silently ignored (a third,
 * bias input on GEMM, which fe_gemm never reads). Only the convolutions take
 * an optional third input (the bias; NULL when absent). The norms, LINEAR and
 * the attention ops require every input, as the ONNX importer does (Gemm's
 * omitted C becomes an explicit zero bias, so LINEAR always has three).
 * Every kernel writes exactly outputs[0]; that rule is applied by the caller.
 *
 * FE_OP_INPUT and FE_OP_OUTPUT have no runnable form here: both dispatch to
 * a no-op, so their outputs would be declared but never written. The one
 * accepted FE_OP_INPUT node, the graph-input feed (no inputs, NEW-5), is
 * handled by the caller before this table is consulted. Returns 0 for any
 * operator or count outside the table. Keep in step with kernels.c.
 */
static int femd_inputs_ok(uint8_t op, uint8_t ni) {
    switch ((FeOpType)op) {
        case FE_OP_RELU: case FE_OP_SOFTMAX: case FE_OP_FLATTEN:
        case FE_OP_NEG: case FE_OP_EXP: case FE_OP_LOG: case FE_OP_SIGMOID:
        case FE_OP_TANH: case FE_OP_GELU: case FE_OP_LEAKY_RELU: case FE_OP_ELU:
        case FE_OP_SWISH: case FE_OP_TRANSPOSE: case FE_OP_MAXPOOL:
        case FE_OP_AVGPOOL: case FE_OP_POSITIONAL_ENCOD: case FE_OP_GELU_ERF:
            return ni == 1;
        case FE_OP_MATMUL: case FE_OP_ADD: case FE_OP_SUB: case FE_OP_MUL:
        case FE_OP_DIV: case FE_OP_POW: case FE_OP_GEMM: case FE_OP_EMBEDDING:
            return ni == 2;
        case FE_OP_CONV1D: case FE_OP_CONV2D: case FE_OP_DWCONV2D:
            return ni == 2 || ni == 3;
        case FE_OP_LINEAR: case FE_OP_LAYERNORM: case FE_OP_GROUPNORM:
        case FE_OP_ATTENTION:
            return ni == 3;
        case FE_OP_BATCHNORM: case FE_OP_MULTIHEAD_ATTN:
            return ni == 5;
        default:
            return 0;
    }
}

/*
 * Operators the planner may run in place: the output written over its
 * input's bytes. Exactly op_is_inplace_safe in planner/memory_planner.c
 * (elementwise unary ops that read x[i] and write y[i] only; FLATTEN, whose
 * kernel is a memmove, or nothing when the two coincide). Keep in step.
 */
static int femd_op_inplace(FeOpType op) {
    switch (op) {
        case FE_OP_RELU: case FE_OP_SIGMOID: case FE_OP_TANH: case FE_OP_GELU:
        case FE_OP_GELU_ERF: case FE_OP_LEAKY_RELU: case FE_OP_ELU:
        case FE_OP_SWISH: case FE_OP_NEG: case FE_OP_EXP: case FE_OP_LOG:
        case FE_OP_FLATTEN:
            return 1;
        default:
            return 0;
    }
}

/* [a, a + an) and [b, b + bn) share a byte. Compared by distance, so no end
 * is formed (the callers' ranges lie inside the data region anyway, which
 * the loader has checked without forming an end either). Empty ranges
 * share nothing, and adjacent ranges ([0,16) and [16,32)) do not overlap. */
static int femd_bytes_overlap(size_t a, size_t an, size_t b, size_t bn) {
    return a >= b ? a - b < bn : b - a < an;
}

/*
 * The memory plan's lifetimes, checked against the graph (FE_ERR_SHAPE).
 *
 * The loader has already bounded every plan field: each lifetime names a
 * non-weight tensor below n_tensors with size_bytes equal to its shape's
 * bytes, whose [offset, offset + size) lies inside total_activation_bytes;
 * each workspace lies inside it too. None of that says two tensors live at
 * the same time occupy different bytes: a plan that put them on the same
 * bytes stayed in bounds and returned FE_OK with corrupted results. This is
 * the check fe_plan_verify makes on the host, rebuilt for untrusted input:
 * fe_plan_verify trusts the plan's own first_use/last_use (which a file can
 * set to anything, and which it uses to index topo_order), so here they are
 * never read. Intervals come from the graph as fe_model_run executes it:
 *
 *   - node i runs at step i (topo_order is the identity for an artifact);
 *     a tensor is live over the inclusive interval [producer step, step of
 *     its last reader], so a node's inputs and its output are live together
 *     at its step;
 *   - a planned graph input (input_planned) is copied in before step 0 and
 *     lives from 0 to its last reader. An unplanned graph input is bound to
 *     the caller's own buffer, outside the arena: the lifetime a v1 planner
 *     gives it when an explicit FE_OP_INPUT feed names it is an arena slot
 *     fe_model_run rebinds before any node runs, so it is never touched and
 *     takes no part in the overlap checks (and is accepted only when a feed
 *     is there to explain it, the one way a planner writes it);
 *   - the graph output is copied out after the last node, so it lives to
 *     step n_nodes - 1;
 *   - a workspace is live at its node's step only, so two never coexist;
 *   - weights live in the weight arena and are never planned.
 *
 * Rules: no tensor has two lifetimes; every lifetime names a tensor some
 * node produces (or the graph input, as above); every tensor a node produces
 * -- an intermediate, a dead tail, the graph output -- has a lifetime
 * (fe_plan_apply binds only planned tensors, so one without had no storage:
 * its producer failed with FE_ERR_NULL on every run, and a graph output was
 * allocated outside the plan); two tensors live at a common
 * step occupy disjoint bytes; a workspace shares no byte with a tensor live
 * at its step. The single exemption is the planner's in-place pair
 * (plan_once): a femd_op_inplace node with one output whose inputs[0] has
 * that node as its last reader, is not the graph output, has the output's
 * size and is FLOAT32 as the output is, may have its output at exactly its
 * own offset. Nothing else may overlap, at the same offset or otherwise.
 *
 * Storage is three FE_MAX_TENSORS-sized stack tables (interval ends and a
 * seen bitmap); no allocation, and nothing in the model, the plan or any
 * arena is written. O(n_lifetimes^2 + n_ws * n_lifetimes).
 */
static FeStatus femd_check_lifetimes(const FeModel *m) {
    const FeGraph *g = &m->graph;
    const FePlan *p = &m->plan;
    const int n_nodes = g->n_nodes, n_lt = p->n_lifetimes;
    const int in_t = m->in_tidx, out_t = m->out_tidx;
    int first[FE_MAX_TENSORS], last[FE_MAX_TENSORS];   /* -1: no value */
    unsigned char seen[(FE_MAX_TENSORS + 7) / 8];
    memset(seen, 0, sizeof seen);
    for (int t = 0; t < g->n_tensors; t++) first[t] = last[t] = -1;

    if (p->input_planned) first[in_t] = last[in_t] = 0;
    int has_feed = 0;
    for (int step = 0; step < n_nodes; step++) {
        const FeNode *node = &g->nodes[step];
        if (node->op == FE_OP_INPUT && node->n_inputs == 0) {
            has_feed = 1;          /* writes nothing; its output is in_t */
            continue;
        }
        /* Exactly one output, never a weight or in_t, produced once
         * (femd_parse's structure checks). */
        const int o = node->outputs[0];
        first[o] = last[o] = step;
        for (int k = 0; k < node->n_inputs; k++) {
            const int t = node->inputs[k];
            if (first[t] >= 0) last[t] = step;   /* weights have none */
        }
    }
    /* Copied out after the last node runs. A weight output has no
     * interval; an unplanned graph input as output is the caller's. */
    if (first[out_t] >= 0) last[out_t] = n_nodes - 1;

    for (int i = 0; i < n_lt; i++) {
        const int t = p->lifetimes[i].tensor_idx;
        const unsigned char bit = (unsigned char)(1u << (t & 7));
        if (seen[t >> 3] & bit) return FE_ERR_SHAPE;           /* duplicate */
        seen[t >> 3] |= bit;
        if (t == in_t && !p->input_planned) {
            if (!has_feed) return FE_ERR_SHAPE;
        } else if (first[t] < 0) {
            return FE_ERR_SHAPE;                    /* nothing produces it */
        }
    }
    /* And the converse: every node output has a lifetime (the feed writes
     * nothing; its output is the graph input, handled above). */
    for (int step = 0; step < n_nodes; step++) {
        const FeNode *node = &g->nodes[step];
        if (node->op == FE_OP_INPUT && node->n_inputs == 0) continue;
        const int o = node->outputs[0];
        if (!(seen[o >> 3] & (1u << (o & 7)))) return FE_ERR_SHAPE;
    }

/* Lifetime i is in the arena when the run touches it. */
#define FEMD_LT_ACTIVE(i) \
    (p->lifetimes[i].tensor_idx != in_t || p->input_planned)

    for (int i = 0; i < n_lt; i++) {
        if (!FEMD_LT_ACTIVE(i)) continue;
        const int ta = p->lifetimes[i].tensor_idx;
        const size_t ao = p->offsets[ta];
        const size_t an = (size_t)p->lifetimes[i].size_bytes;
        for (int j = i + 1; j < n_lt; j++) {
            if (!FEMD_LT_ACTIVE(j)) continue;
            const int tb = p->lifetimes[j].tensor_idx;
            if (last[ta] < first[tb] || last[tb] < first[ta]) continue;
            const size_t bo = p->offsets[tb];
            const size_t bn = (size_t)p->lifetimes[j].size_bytes;
            if (!femd_bytes_overlap(ao, an, bo, bn)) continue;
            /* The planner's in-place pair, in either order: src's bytes
             * become dst's at dst's producer, src's last reader. */
            int inplace = 0;
            for (int dir = 0; dir < 2 && !inplace; dir++) {
                const int src = dir ? tb : ta, dst = dir ? ta : tb;
                const FeNode *node = &g->nodes[first[dst]];
                inplace = ao == bo && an == bn &&
                          femd_op_inplace(node->op) &&
                          node->n_inputs >= 1 && node->n_outputs == 1 &&
                          node->inputs[0] == src && node->outputs[0] == dst &&
                          last[src] == first[dst] && src != out_t &&
                          g->tensors[src].dtype == DTYPE_FLOAT32 &&
                          g->tensors[dst].dtype == DTYPE_FLOAT32;
            }
            if (!inplace) return FE_ERR_SHAPE;
        }
    }

    for (int step = 0; step < n_nodes; step++) {
        const size_t wb = p->ws_bytes[step];
        if (!wb) continue;
        const size_t wo = p->ws_offset[step];
        for (int i = 0; i < n_lt; i++) {
            if (!FEMD_LT_ACTIVE(i)) continue;
            const int t = p->lifetimes[i].tensor_idx;
            if (step < first[t] || step > last[t]) continue;
            if (femd_bytes_overlap(wo, wb, p->offsets[t],
                                   (size_t)p->lifetimes[i].size_bytes))
                return FE_ERR_SHAPE;
        }
    }
#undef FEMD_LT_ACTIVE
    return FE_OK;
}

/* --- Save --- */

static FeStatus femd_parse(FeRd *f, FeArena *weight_arena, FeModel *m);
static FeStatus femd_serialize(FeWr *f, long base, const FeGraph *g,
                               const FePlan *plan, int in_tidx,
                               int out_tidx, uint32_t version, int n_ws);

/*
 * The writer/loader contract: fe_model_save writes only what fe_model_load
 * accepts. Rather than restate the loader's checks for in-memory structures
 * (femd_check_lifetimes relies on the field checks femd_parse makes before
 * it -- tensor indices, size_bytes against shape, offsets inside the data
 * region -- and would index its tables with an unchecked tensor_idx), the
 * serialized bytes are parsed by femd_parse itself: the same structure,
 * plan-bounds and lifetime/overlap rules, applied to exactly the bytes the
 * caller will receive. The parse runs with validate_only, so weights are
 * views onto the buffer and nothing is copied; the arena below holds only
 * tensor headers and scale arrays, and is sized for them. A loader refusal
 * of FE_ERR_IO (a byte stream that does not parse -- e.g. a weight whose
 * nbytes disagrees with its shape) is the model's fault here, not the
 * stream's, and is reported as FE_ERR_SHAPE; other codes are kept.
 */
static FeStatus femd_validate_written(const FeWr *w, const FeGraph *g) {
    size_t asz = 64;
    for (int i = 0; i < g->n_tensors; i++) {
        const int ns = g->tensors[i].n_scales;      /* <= FEMD_MAX_SCALES */
        asz += sizeof(FeTensor) + _Alignof(FeTensor) + sizeof(float) +
               (size_t)(ns > 0 ? ns : 0) * sizeof(float);
    }
    FeModel *m = (FeModel *)malloc(sizeof *m);
    void *mem = malloc(asz);
    FeStatus s = FE_ERR_NOMEM;
    if (m && mem) {
        FeArena a;
        s = fe_arena_init(&a, mem, asz);
        if (s == FE_OK) {
            FeRd r = { .fp = NULL, .buf = w->buf, .n = w->len, .pos = 0,
                       .validate_only = 1 };
            s = femd_parse(&r, &a, m);
            if (s == FE_ERR_IO) s = FE_ERR_SHAPE;
        }
    }
    free(mem);
    free(m);
    return s;
}

FeStatus fe_model_save(FILE *f, const FeGraph *g, const FePlan *plan,
                       int in_tidx, int out_tidx) {
    if (!f || !g || !plan) return FE_ERR_NULL;
    if (in_tidx < 0 || in_tidx >= g->n_tensors ||
        out_tidx < 0 || out_tidx >= g->n_tensors) return FE_ERR_BOUNDS;
    if (!g->topo_valid) return FE_ERR_SHAPE;

    /* Fields written as one byte must hold a value the byte can carry: a
     * cast to uint8_t keeps only the low eight bits, so op 260 was written
     * as 4 (RELU) and dtype 259 as 3 (FLOAT64) -- valid values, so the
     * loader (and the parse-back below) accepted an artifact whose meaning
     * differed from the graph's. Checked before anything is written:
     *   - is_weight is 0 or 1 (FE_ERR_SHAPE); 256 was written as 0, while
     *     the weight's payload still followed;
     *   - dtype is one fe_dtype_size knows, the loader's own test
     *     (FE_ERR_DTYPE);
     *   - a weight's bound tensor has its entry's dtype (FE_ERR_DTYPE): the
     *     entry's is written, but the payload and the kernels follow the
     *     tensor's;
     *   - op is a FeOpType the loader reads, 0..FE_OP_GELU_ERF
     *     (FE_ERR_SHAPE). The cast to int keeps the test meaningful whatever
     *     the enum's underlying type. */
    for (int i = 0; i < g->n_tensors; i++) {
        const FeTensorEntry *e = &g->tensors[i];
        if (e->is_weight != 0 && e->is_weight != 1) return FE_ERR_SHAPE;
        if (fe_dtype_size(e->dtype) == 0) return FE_ERR_DTYPE;
        if (e->is_weight && e->tensor && e->tensor->dtype != e->dtype)
            return FE_ERR_DTYPE;
    }
    for (int i = 0; i < g->n_nodes; i++) {
        const int op = (int)g->nodes[i].op;
        if (op < 0 || op > (int)FE_OP_GELU_ERF) return FE_ERR_SHAPE;
    }

    /* NEW-2 safeguard, checked before any byte is written: refuse two
     * structures femd_parse is certain to refuse, so a compile fails here
     * instead of reporting success for an artifact that cannot load.
     *   - the graph input is a weight (femd_parse: ie->is_weight);
     *   - a constant-folded feed: an FE_OP_INPUT node with no inputs whose
     *     outputs are all weights holding data (femd_parse: ni < 1, and a
     *     node output that is a weight). fe_pass_dead_elim removes these;
     *     one reaching the writer means the graph was not optimized to
     *     completion.
     * NEW-5: an explicit FE_OP_INPUT feed whose output is the graph input
     * is a valid node and is written as it is; femd_parse now accepts it.
     * Exactly the feeds femd_parse refuses are refused here too: a second
     * feed, or one with more than one output, or one naming any tensor but
     * in_tidx (a graph input the single in_tidx cannot describe and
     * fe_model_run could never bind). Everything refused here is also
     * refused by the loader.
     * NEW-5B: a feed with no output at all (femd_parse: no != 1) was
     * skipped by the check below and written, so the save succeeded and
     * the load failed; it is refused here too. */
    if (g->tensors[in_tidx].is_weight) return FE_ERR_SHAPE;
    int n_feeds = 0;
    for (int i = 0; i < g->n_nodes; i++) {
        const FeNode *n = &g->nodes[i];
        if (n->op == FE_OP_INPUT && n->n_inputs == 0 && n->n_outputs < 1)
            return FE_ERR_SHAPE;
        if (n->op != FE_OP_INPUT || n->n_inputs != 0 || n->n_outputs < 1 ||
            n->n_outputs > FE_MAX_NODE_OUTPUTS)
            continue;
        int all_weights = 1;
        for (int o = 0; o < n->n_outputs; o++) {
            const int t = n->outputs[o];
            if (t < 0 || t >= g->n_tensors) { all_weights = 0; break; }
            const FeTensorEntry *e = &g->tensors[t];
            if (!e->is_weight || !e->tensor || !e->tensor->data) {
                all_weights = 0;
                break;
            }
        }
        if (all_weights) return FE_ERR_SHAPE;
        if (n->n_outputs != 1 || n->outputs[0] != in_tidx || ++n_feeds > 1)
            return FE_ERR_SHAPE;
    }

    /* R1: the header's out_tidx is what fe_model_run copies to the caller,
     * and the planner protects (keeps live to the last step) the tensor
     * fe_graph_find_output names -- the rule fe_runtime_run copies by. A
     * different out_tidx would name a tensor the plan may already have
     * reused; it is refused, never substituted. */
    if (out_tidx != fe_graph_find_output(g)) return FE_ERR_SHAPE;

    int n_ws = 0;
    for (int i = 0; i < g->n_nodes; i++)
        if (plan->ws_bytes[g->topo_order[i]]) n_ws++;
    uint32_t version = (plan->input_planned || n_ws) ? FERRITE_MODEL_VERSION
                                                     : 1u;

    /* A v2 weight payload is padded to 16 bytes of the stream's absolute
     * position (as it always was), so the start position is read once,
     * before anything is written, and only when a weight needs it. */
    long base = 0;
    if (version >= 2) {
        int has_weight = 0;
        for (int i = 0; i < g->n_tensors; i++)
            if (g->tensors[i].is_weight) has_weight = 1;
        if (has_weight && (base = ftell(f)) < 0) return FE_ERR_IO;
    }

    /* Serialize into memory, validate with the loader, then write it all:
     * a refused model leaves the stream exactly as it was. */
    FeWr w = { NULL, 0, 0 };
    FeStatus s = femd_serialize(&w, base, g, plan, in_tidx, out_tidx,
                                version, n_ws);
    if (s == FE_OK) s = femd_validate_written(&w, g);
    if (s == FE_OK && w.len > 0 && fwrite(w.buf, 1, w.len, f) != w.len)
        s = FE_ERR_IO;
    free(w.buf);
    return s;
}

static FeStatus femd_serialize(FeWr *f, long base, const FeGraph *g,
                               const FePlan *plan, int in_tidx,
                               int out_tidx, uint32_t version, int n_ws) {
    FeStatus s = FE_OK;
    if (s == FE_OK) s = wr_bytes(f, FERRITE_MODEL_MAGIC, 4);
    if (s == FE_OK) s = write_u32le(f, version);
    if (s == FE_OK) s = write_u32le(f, (uint32_t)g->n_tensors);
    if (s == FE_OK) s = write_u32le(f, (uint32_t)g->n_nodes);
    if (s == FE_OK) s = write_u32le(f, (uint32_t)in_tidx);
    if (s == FE_OK) s = write_u32le(f, (uint32_t)out_tidx);

    /* Fixed input shape the artifact is planned for. */
    const FeTensorEntry *ie = &g->tensors[in_tidx];
    /* Checked before shape[] is read (the per-tensor check below came too
     * late: ndim 20 read shape[8..19], past the array). */
    if (ie->ndim < 0 || ie->ndim > FERRITE_MAX_DIMS) return FE_ERR_SHAPE;
    if (s == FE_OK) s = write_u8(f, (uint8_t)ie->ndim);
    for (int d = 0; s == FE_OK && d < ie->ndim; d++)
        s = write_u32le(f, (uint32_t)ie->shape[d]);

    /* Per-tensor entries, weights carrying their data inline. */
    for (int i = 0; i < g->n_tensors && s == FE_OK; i++) {
        const FeTensorEntry *e = &g->tensors[i];
        if (e->ndim < 0 || e->ndim > FERRITE_MAX_DIMS) return FE_ERR_SHAPE;
        s = write_u8(f, (uint8_t)e->is_weight);
        if (s != FE_OK) break;
        s = write_u8(f, (uint8_t)e->dtype);
        if (s != FE_OK) break;
        s = write_u8(f, (uint8_t)e->ndim);
        if (s != FE_OK) break;
        for (int d = 0; s == FE_OK && d < e->ndim; d++)
            s = write_u32le(f, (uint32_t)e->shape[d]);
        s = write_f32le(f, e->act_scale);
        if (s != FE_OK) break;
        if (e->n_scales < 0 || e->n_scales > FEMD_MAX_SCALES)
            return FE_ERR_SHAPE;
        s = write_u32le(f, (uint32_t)e->n_scales);
        if (s != FE_OK) break;
        for (int k = 0; s == FE_OK && k < e->n_scales; k++)
            s = write_f32le(f, e->scales[k]);
        if (s != FE_OK) break;
        if (e->is_weight) {
            if (!e->tensor || !e->tensor->data) return FE_ERR_NULL;
            s = write_u64le(f, (uint64_t)e->tensor->nbytes);
            if (s != FE_OK) break;
            if (version >= 2) {
                /* The stream position this byte will land at; only its low
                 * four bits are used, so the unsigned sum may wrap. */
                const size_t at = (size_t)base + f->len;
                uint8_t pad = (uint8_t)((16 - ((at + 1) & 15)) & 15);
                s = write_u8(f, pad);
                for (int k = 0; s == FE_OK && k < pad; k++)
                    s = write_u8(f, 0);
                if (s != FE_OK) break;
            }
            s = wr_bytes(f, e->tensor->data, e->tensor->nbytes);
        }
    }

    /* Per-node entries (topological order). */
    for (int i = 0; s == FE_OK && i < g->n_nodes; i++) {
        const FeNode *n = &g->nodes[g->topo_order[i]];
        if (n->n_inputs < 0 || n->n_inputs > FE_MAX_NODE_INPUTS ||
            n->n_outputs < 0 || n->n_outputs > FE_MAX_NODE_OUTPUTS)
            return FE_ERR_SHAPE;
        /* The format has no Softmax axis (the kernel takes the last one), so
         * another axis cannot be written: it would be lost, not honoured.
         * <= 0 is "unset", as in ex_softmax. */
        if (n->op == FE_OP_SOFTMAX && n->n_inputs > 0 &&
            n->attrs.softmax.axis > 0 &&
            n->attrs.softmax.axis != g->tensors[n->inputs[0]].ndim - 1)
            return FE_ERR_SHAPE;
        s = write_u8(f, (uint8_t)n->op);
        if (s != FE_OK) break;
        s = write_u8(f, (uint8_t)n->n_inputs);
        if (s != FE_OK) break;
        s = write_u8(f, (uint8_t)n->n_outputs);
        if (s != FE_OK) break;
        for (int k = 0; s == FE_OK && k < n->n_inputs; k++)
            s = write_u32le(f, (uint32_t)n->inputs[k]);
        for (int k = 0; s == FE_OK && k < n->n_outputs; k++)
            s = write_u32le(f, (uint32_t)n->outputs[k]);
        s = write_attrs(f, n);
    }

    /* Resolved memory plan (byte offsets + arena total + lifetimes). */
    if (s == FE_OK)
        s = write_u64le(f, (uint64_t)plan->total_activation_bytes);
    if (s == FE_OK)
        s = write_u32le(f, (uint32_t)plan->n_lifetimes);
    for (int i = 0; s == FE_OK && i < plan->n_lifetimes; i++) {
        const FeTensorLifetime *lt = &plan->lifetimes[i];
        s = write_u32le(f, (uint32_t)lt->tensor_idx);
        if (s != FE_OK) break;
        s = write_u32le(f, (uint32_t)lt->first_use);
        if (s != FE_OK) break;
        s = write_u32le(f, (uint32_t)lt->last_use);
        if (s != FE_OK) break;
        s = write_u32le(f, (uint32_t)lt->size_bytes);
    }
    for (int i = 0; s == FE_OK && i < g->n_tensors; i++)
        s = write_u64le(f, (uint64_t)plan->offsets[i]);

    if (version >= 2) {
        if (s == FE_OK) s = write_u8(f, (uint8_t)(plan->input_planned != 0));
        if (s == FE_OK) s = write_u32le(f, (uint32_t)n_ws);
        for (int i = 0; s == FE_OK && i < g->n_nodes; i++) {
            int nidx = g->topo_order[i];
            if (!plan->ws_bytes[nidx]) continue;
            s = write_u32le(f, (uint32_t)i);
            if (s == FE_OK) s = write_u64le(f, (uint64_t)plan->ws_offset[nidx]);
            if (s == FE_OK) s = write_u64le(f, (uint64_t)plan->ws_bytes[nidx]);
            if (s == FE_OK) s = write_u32le(f, (uint32_t)plan->ws_tile[nidx]);
        }
    }

    return s;
}

/* --- Load --- */

/*
 * The one loader. `base` is NULL for a stream of unknown provenance, in
 * which case weights are copied into the arena as they always were. When the
 * caller knows the stream is an fmemopen over `base`, weight tensors become
 * views onto those bytes instead -- see fe_model_load_mem.
 */
static FeStatus femd_parse(FeRd *f, FeArena *weight_arena, FeModel *m) {
    memset(m, 0, sizeof(*m));

    char magic[4];
    if (rd_bytes(f, magic, 4) != FE_OK ||
        memcmp(magic, FERRITE_MODEL_MAGIC, 4) != 0) return FE_ERR_IO;

    uint32_t version, n_tensors, n_nodes, in_tidx, out_tidx;
    FeStatus s;
    if ((s = read_u32le(f, &version)) != FE_OK) return s;
    if (version < 1 || version > FERRITE_MODEL_VERSION) return FE_ERR_IO;
    if ((s = read_u32le(f, &n_tensors)) != FE_OK) return s;
    if ((s = read_u32le(f, &n_nodes)) != FE_OK) return s;
    if ((s = read_u32le(f, &in_tidx)) != FE_OK) return s;
    if ((s = read_u32le(f, &out_tidx)) != FE_OK) return s;
    if (n_tensors == 0 || n_tensors > FE_MAX_TENSORS ||
        n_nodes == 0 || n_nodes > FE_MAX_NODES ||
        in_tidx >= n_tensors || out_tidx >= n_tensors)
        return FE_ERR_SHAPE;
    m->in_tidx = (int)in_tidx;
    m->out_tidx = (int)out_tidx;

    uint8_t in_ndim;
    if ((s = read_u8(f, &in_ndim)) != FE_OK) return s;
    if (in_ndim < 1 || in_ndim > FERRITE_MAX_DIMS) return FE_ERR_SHAPE;
    m->in_ndim = (int)in_ndim;
    for (int d = 0; d < m->in_ndim; d++) {
        uint32_t dim;
        if ((s = read_u32le(f, &dim)) != FE_OK) return s;
        if (dim < 1 || dim > (uint32_t)-1 / 2) return FE_ERR_SHAPE;
        m->in_shape[d] = (int)dim;
    }

    /* Tensor registry. Weights get arena-allocated buffers immediately
     * (shape/dtype known); activations stay metadata-only. */
    for (uint32_t i = 0; i < n_tensors; i++) {
        FeTensorEntry *e = &m->graph.tensors[i];
        uint8_t is_w, dt, nd;
        if ((s = read_u8(f, &is_w)) != FE_OK) return s;
        if ((s = read_u8(f, &dt)) != FE_OK) return s;
        if ((s = read_u8(f, &nd)) != FE_OK) return s;
        if (nd > FERRITE_MAX_DIMS) return FE_ERR_SHAPE;
        if (fe_dtype_size((FeDtype)dt) == 0) return FE_ERR_DTYPE;
#ifdef FERRITE_NO_FLOAT64
        /* Device kernels (Section 4.2) ship FP32/FP16/BF16/INT8/INT16 only;
         * a double-precision model is a load-time error, not a silent
         * downcast at inference time. */
        if (dt == DTYPE_FLOAT64) return FE_ERR_DTYPE;
#endif
        e->is_weight = is_w ? 1 : 0;
        e->dtype = (FeDtype)dt;
        e->ndim = (int)nd;
        int numel = 1;
        for (int d = 0; d < e->ndim; d++) {
            uint32_t dim;
            if ((s = read_u32le(f, &dim)) != FE_OK) return s;
            if (dim < 1 || dim > (uint32_t)-1 / 2) return FE_ERR_SHAPE;
            /* Overflow guard on the running element count. */
            if ((uint64_t)numel * dim > (uint64_t)0x7FFFFFFF)
                return FE_ERR_SHAPE;
            e->shape[d] = (int)dim;
            numel *= (int)dim;
        }
        if ((s = read_f32le(f, &e->act_scale)) != FE_OK) return s;
        uint32_t n_scales;
        if ((s = read_u32le(f, &n_scales)) != FE_OK) return s;
        if (n_scales > FEMD_MAX_SCALES) return FE_ERR_SHAPE;
        /* Scales on an INT8/INT16 tensor are per-output-channel, one per
         * column of a 2-D [K, N] matrix, as fe_quantize_model[_int16]
         * writes them: the MATMUL/LINEAR kernels read w_scales[0..N), so
         * any other count let them read past the scale array (and the
         * weight arena). Refused before the array is allocated. Zero
         * scales stay legal (per-tensor INT8, which those kernels refuse
         * at run time); other dtypes never have their scales read. */
        if (n_scales > 0 &&
            (e->dtype == DTYPE_INT8 || e->dtype == DTYPE_INT16) &&
            (e->ndim != 2 || n_scales != (uint32_t)e->shape[1]))
            return FE_ERR_SHAPE;
        e->n_scales = (int)n_scales;
        if (e->n_scales > 0) {
            e->scales = (float *)fe_arena_alloc(weight_arena,
                                                (size_t)e->n_scales *
                                                    sizeof(float),
                                                sizeof(float));
            if (!e->scales) return FE_ERR_NOMEM;
            for (int k = 0; k < e->n_scales; k++)
                if ((s = read_f32le(f, &e->scales[k])) != FE_OK) return s;
        }
        if (e->is_weight) {
            uint64_t nbytes;
            if ((s = read_u64le(f, &nbytes)) != FE_OK) return s;
            if (version >= 2) {
                uint8_t pad;
                if ((s = read_u8(f, &pad)) != FE_OK) return s;
                if (pad > 15) return FE_ERR_SHAPE;
                if (pad && rd_skip(f, pad) != FE_OK) return FE_ERR_IO;
            }
            /* The payload starts here. Kept as a size_t: it was a long from
             * ftell-style rd_tell, which is 32 bits on Win64 and wrapped
             * for a buffer past 2 GiB. Only meaningful for a buffer. */
            const size_t at = f->pos;

            /*
             * Alias the bytes where we can. A v1 payload sits at whatever
             * offset the writer left it, so a tensor is only aliasable when
             * that offset happens to satisfy the dtype's alignment -- INT8
             * always does, FLOAT32 one time in four. A v2 payload is padded
             * to 16 bytes, so from an aligned buffer every tensor aliases. An unaligned load
             * traps or is silently slow on Xtensa, so the rest fall back to
             * the copy and correctness never depends on the layout.
             */
            const size_t esz = fe_dtype_size(e->dtype);
            const int aliasable =
                f->buf && esz > 0 &&
                (f->validate_only || ((uintptr_t)(f->buf + at) % esz) == 0);

            if (aliasable) {
                e->tensor = fe_arena_alloc_tensor_view(
                    weight_arena, e->dtype, e->ndim, e->shape,
                    (void *)(f->buf + at));
                if (!e->tensor) return FE_ERR_NOMEM;
                if (nbytes != (uint64_t)e->tensor->nbytes) return FE_ERR_IO;
                if (nbytes > 0 && rd_skip(f, (size_t)nbytes) != FE_OK)
                    return FE_ERR_IO;
            } else {
                e->tensor = fe_arena_alloc_tensor(weight_arena, e->dtype,
                                                  e->ndim, e->shape);
                if (!e->tensor) return FE_ERR_NOMEM;
                if (nbytes != (uint64_t)e->tensor->nbytes) return FE_ERR_IO;
                if (nbytes > 0 &&
                    rd_bytes(f, e->tensor->data, (size_t)nbytes) != FE_OK)
                    return FE_ERR_IO;
            }
        }
    }
    m->graph.n_tensors = (int)n_tensors;

    /* The header's input shape is what fe_model_run checks a caller's input
     * against; the registry entry is what the plan binds (v1) or plans a
     * slot for (v2). fe_model_save writes the first from the second, so
     * they must agree, and the input is never a weight (a v1 run would
     * rebind the weight to the caller's tensor for good). Day 2: neither
     * was checked, so a mismatched artifact passed fe_model_run's input
     * check and then failed -- or silently reshaped -- after the arena had
     * been reset. */
    {
        const FeTensorEntry *ie = &m->graph.tensors[in_tidx];
        if (ie->is_weight || ie->ndim != m->in_ndim) return FE_ERR_SHAPE;
        for (int d = 0; d < m->in_ndim; d++)
            if (ie->shape[d] != m->in_shape[d]) return FE_ERR_SHAPE;
    }

    /* Nodes in topological order: node i is topo_order[i].
     *
     * NEW-5: one node may have no inputs -- the graph-input feed of a
     * hand-built graph: FE_OP_INPUT, no inputs, exactly one output, and that
     * output is the header's in_tidx. It computes nothing (fe_kernels_get
     * maps FE_OP_INPUT to a no-op); fe_model_run binds or copies the
     * caller's input into in_tidx itself. fe_model_save writes such graphs
     * as they are, and this loader refused every one (ni < 1, then N4's
     * "no node writes the graph input"). Exactly that form is accepted, at
     * most once; any other zero-input node is still refused -- in
     * particular a constant-folded feed (output = a weight, NEW-2), or an
     * FE_OP_INPUT for a second input, which the single in_tidx and
     * fe_model_run's single input tensor could never bind. */
    /*
     * Structure, checked as the nodes are read (all FE_ERR_SHAPE):
     *   - each node has the input count its kernel reads (femd_inputs_ok)
     *     and exactly one output, the one every kernel writes;
     *   - nodes run in file order (topo_order[i] = i below), so every input
     *     must already hold a value when its node runs: a weight, the graph
     *     input, or the output of an EARLIER node. A tensor produced later,
     *     by the node itself, or by no node at all was read as whatever the
     *     plan's slot held (uninitialised arena bytes, or another tensor's
     *     data where the plan reuses the slot). This also refuses every
     *     cycle, which a linear order can only express as a forward read;
     *   - a tensor has at most one producer, as fe_graph_validate requires
     *     of host graphs and the planner's lifetimes assume.
     * `produced` is one bit per tensor (FE_MAX_TENSORS bits on the stack, no
     * allocation). The graph-input feed writes nothing and is not a producer;
     * the graph input itself is available from the start. */
    unsigned char produced[(FE_MAX_TENSORS + 7) / 8];
    memset(produced, 0, sizeof produced);
#define FEMD_PRODUCED(t) ((produced[(t) >> 3] >> ((t) & 7)) & 1u)
    int n_feeds = 0;
    for (uint32_t i = 0; i < n_nodes; i++) {
        FeNode *n = &m->graph.nodes[i];
        uint8_t op, ni, no;
        if ((s = read_u8(f, &op)) != FE_OK) return s;
        if ((s = read_u8(f, &ni)) != FE_OK) return s;
        if ((s = read_u8(f, &no)) != FE_OK) return s;
        const int feed = op == FE_OP_INPUT && ni == 0;
        if (feed && (no != 1 || n_feeds++ > 0)) return FE_ERR_SHAPE;
        if ((ni < 1 && !feed) || ni > FE_MAX_NODE_INPUTS ||
            no < 1 || no > FE_MAX_NODE_OUTPUTS) return FE_ERR_SHAPE;
        if ((int)op > FE_OP_GELU_ERF) return FE_ERR_DTYPE;
        if (!feed && (!femd_inputs_ok(op, ni) || no != 1)) return FE_ERR_SHAPE;
        n->op = (FeOpType)op;
        n->n_inputs = (int)ni;
        n->n_outputs = (int)no;
        for (int k = 0; k < ni; k++) {
            uint32_t idx;
            if ((s = read_u32le(f, &idx)) != FE_OK) return s;
            if (idx >= n_tensors) return FE_ERR_BOUNDS;
            if (!m->graph.tensors[idx].is_weight && idx != in_tidx &&
                !FEMD_PRODUCED(idx))
                return FE_ERR_SHAPE;
            n->inputs[k] = (int)idx;
        }
        for (int k = 0; k < no; k++) {
            uint32_t idx;
            if ((s = read_u32le(f, &idx)) != FE_OK) return s;
            if (idx >= n_tensors) return FE_ERR_BOUNDS;
            /* N4: a node writes its outputs. A weight's data is the
             * artifact's own bytes (aliased by fe_model_load_mem, which
             * promises never to write them; flash on a device) or a copy
             * every run must see unchanged; the graph input is the
             * caller's tensor (bound in place by a v1 plan). A runnable
             * node never needs to write either, so either is refused
             * (FE_ERR_SHAPE) before the plan is read; weights as node
             * inputs are unaffected. fe_model_save does not enforce this in
             * general: an explicit FE_OP_INPUT feed (output = the graph
             * input) can be written (NEW-5), and before NEW-2 so could a
             * constant-folded node relabelled FE_OP_INPUT (output = the new
             * weight; dead-elim now removes it and the writer refuses it),
             * but those have no inputs and were
             * already refused above (ni < 1); a 45-model compile/load
             * sweep loads identically with and without this check.
             * NEW-5: the one graph-input feed names the input instead
             * (it writes nothing), and must name exactly it. */
            if (feed) {
                if (idx != in_tidx) return FE_ERR_SHAPE;
            } else if (m->graph.tensors[idx].is_weight || idx == in_tidx) {
                return FE_ERR_SHAPE;
            } else {
                if (FEMD_PRODUCED(idx)) return FE_ERR_SHAPE;
                produced[idx >> 3] |= (unsigned char)(1u << (idx & 7));
            }
            n->outputs[k] = (int)idx;
        }
        if ((s = read_attrs(f, n)) != FE_OK) return s;
    }
    /* The graph output is what fe_model_run copies to the caller: it must
     * hold a value too (a weight, the graph input, or a node's output), not
     * an arena slot no node writes. */
    if (!m->graph.tensors[out_tidx].is_weight && out_tidx != in_tidx &&
        !FEMD_PRODUCED(out_tidx))
        return FE_ERR_SHAPE;
#undef FEMD_PRODUCED
    m->graph.n_nodes = (int)n_nodes;
    m->graph.topo_valid = 1;             /* artifacts are pre-sorted */
    for (int i = 0; i < (int)n_nodes; i++) m->graph.topo_order[i] = i;

    /* Resolved memory plan: total, lifetimes (fe_plan_apply re-reads them),
     * then per-tensor byte offsets. */
    uint64_t total64;
    size_t total;
    if ((s = read_u64le(f, &total64)) != FE_OK) return s;
    if (!u64_to_size(total64, &total)) return FE_ERR_SHAPE;
    m->plan.total_activation_bytes = total;
    uint32_t n_lifetimes;
    if ((s = read_u32le(f, &n_lifetimes)) != FE_OK) return s;
    if (n_lifetimes > FE_MAX_ALLOCS) return FE_ERR_SHAPE;
    m->plan.n_lifetimes = (int)n_lifetimes;
    for (uint32_t i = 0; i < n_lifetimes; i++) {
        FeTensorLifetime *lt = &m->plan.lifetimes[i];
        uint32_t tidx, first, last, bytes;
        if ((s = read_u32le(f, &tidx)) != FE_OK) return s;
        if ((s = read_u32le(f, &first)) != FE_OK) return s;
        if ((s = read_u32le(f, &last)) != FE_OK) return s;
        if ((s = read_u32le(f, &bytes)) != FE_OK) return s;
        /* Each field becomes an int: refuse what an int cannot hold
         * instead of relying on an implementation-defined conversion. */
        if (tidx >= n_tensors || first > last ||
            last > (uint32_t)INT32_MAX || bytes > (uint32_t)INT32_MAX)
            return FE_ERR_SHAPE;
        /* A planned tensor is never a weight, and its bytes are exactly its
         * shape's: kernels write by shape, so a smaller size_bytes let a
         * kernel run past its slot (and past the buffer), and fe_tensor_copy
         * copies nbytes, so a larger one overran the caller's output. The
         * shape check also refuses ndim 0, which fe_plan_apply would index
         * as strides[-1]. */
        const FeTensorEntry *te = &m->graph.tensors[tidx];
        size_t shape_bytes;
        if (te->is_weight ||
            fe_shape_bytes(te->dtype, te->ndim, te->shape, &shape_bytes) != FE_OK ||
            shape_bytes != (size_t)bytes)
            return FE_ERR_SHAPE;
        lt->tensor_idx = (int)tidx;
        lt->first_use  = (int)first;
        lt->last_use   = (int)last;
        lt->size_bytes = (int)bytes;
    }
    for (uint32_t i = 0; i < n_tensors; i++) {
        uint64_t off64;
        size_t off;
        if ((s = read_u64le(f, &off64)) != FE_OK) return s;
        /* The planner marks an unplanned tensor with an all-ones offset. A
         * 64-bit writer's is UINT64_MAX; on a 32-bit device that becomes
         * SIZE_MAX, the device's own marker, so host-compiled artifacts keep
         * loading. Any other value size_t cannot hold is refused. */
        if (off64 == UINT64_MAX) off = SIZE_MAX;
        else if (!u64_to_size(off64, &off)) return FE_ERR_SHAPE;
        m->plan.offsets[i] = off;
    }
    /* Every planned tensor must lie inside the data region, or
     * fe_plan_apply would hand a kernel a pointer past the arena. Checked
     * on the values actually stored, against the stored total, without
     * forming off + size. */
    for (uint32_t i = 0; i < n_lifetimes; i++) {
        const FeTensorLifetime *lt = &m->plan.lifetimes[i];
        const size_t off = m->plan.offsets[lt->tensor_idx];
        if (off > total || (size_t)lt->size_bytes > total - off)
            return FE_ERR_SHAPE;
        /* And aligned: an in-range offset of 1 put a float32 tensor at a
         * misaligned address (undefined behaviour; a trap on Xtensa). */
        if (off % fe_dtype_size(m->graph.tensors[lt->tensor_idx].dtype) != 0)
            return FE_ERR_SHAPE;
    }

    if (version >= 2) {
        uint8_t input_planned;
        uint32_t n_ws;
        if ((s = read_u8(f, &input_planned)) != FE_OK) return s;
        if (input_planned > 1) return FE_ERR_SHAPE;
        if (input_planned) {
            int found = 0;
            for (uint32_t i = 0; i < n_lifetimes; i++)
                if (m->plan.lifetimes[i].tensor_idx == (int)in_tidx) found = 1;
            if (!found) return FE_ERR_SHAPE;
        }
        m->plan.input_planned = input_planned;
        if ((s = read_u32le(f, &n_ws)) != FE_OK) return s;
        if (n_ws > n_nodes) return FE_ERR_SHAPE;
        for (uint32_t k = 0; k < n_ws; k++) {
            uint32_t node, tile;
            uint64_t off, bytes;
            if ((s = read_u32le(f, &node)) != FE_OK) return s;
            if ((s = read_u64le(f, &off)) != FE_OK) return s;
            if ((s = read_u64le(f, &bytes)) != FE_OK) return s;
            if ((s = read_u32le(f, &tile)) != FE_OK) return s;
            /* total fits size_t, so off <= total and bytes <= total - off
             * make both conversions below exact. */
            if (node >= n_nodes || bytes == 0 || off > (uint64_t)total ||
                bytes > (uint64_t)total - off || tile > (uint32_t)INT32_MAX ||
                off % sizeof(float) != 0)        /* the kernels' float array */
                return FE_ERR_SHAPE;
            /* The kernel must never be handed less than it will use. */
            size_t need = fe_node_workspace_bytes(&m->graph,
                                                  &m->graph.nodes[node],
                                                  (int)tile, NULL);
            if (need == 0 || bytes < need) return FE_ERR_SHAPE;
            m->plan.ws_offset[node] = (size_t)off;
            m->plan.ws_bytes[node]  = (size_t)bytes;
            m->plan.ws_tile[node]   = (int)tile;
        }
    }

    /* Strict: nothing may follow the payload. */
    if (!rd_at_end(f)) return FE_ERR_IO;

    /* Lifetimes: two tensors live at once, or a workspace and a tensor live
     * at its node, must not share bytes. Every field it reads has been
     * validated above; it writes nothing. */
    if ((s = femd_check_lifetimes(m)) != FE_OK) return s;

    /* Resolve kernels after the whole payload parsed (fail loudly on an op
     * the device build ships no kernel for). */
    m->n_steps = (int)n_nodes;
    for (int i = 0; i < m->n_steps; i++) {
        FeExecFn fn = fe_kernels_get(m->graph.nodes[i].op);
        if (!fn) {
            fprintf(stderr, "femload: no kernel for op %d\n",
                    m->graph.nodes[i].op);
            return FE_ERR_SHAPE;
        }
        m->steps[i].fn = fn;
        m->steps[i].node_index = i;
    }

    return FE_OK;
}

/*
 * A rejected artifact leaves nothing behind. The weight arena gets back
 * everything the parse took (weights, scale arrays and tensor headers are
 * reachable only through the model), and the model is zeroed: a part-loaded
 * plan may hold offsets that failed validation, and fe_model_run on it would
 * have trusted them. A zeroed model has no input shape, so running it is
 * refused with FE_ERR_SHAPE.
 */
static FeStatus femd_load(FeRd *f, FeArena *weight_arena, FeModel *m) {
    if (!f || !weight_arena || !m) return FE_ERR_NULL;
    const size_t offset = weight_arena->offset, peak = weight_arena->peak;
    FeStatus s = femd_parse(f, weight_arena, m);
    if (s != FE_OK) {
        weight_arena->offset = offset;
        weight_arena->peak   = peak;
        memset(m, 0, sizeof(*m));
    }
    return s;
}

FeStatus fe_model_load(FILE *fp, FeArena *weight_arena, FeModel *m) {
    if (!fp) return FE_ERR_NULL;
    FeRd r = { .fp = fp, .buf = NULL, .n = 0, .pos = 0 };
    return femd_load(&r, weight_arena, m);
}

FeStatus fe_model_load_mem(const void *buf, size_t n,
                           FeArena *weight_arena, FeModel *m) {
    if (!buf) return FE_ERR_NULL;
    FeRd r = { .fp = NULL, .buf = (const unsigned char *)buf,
               .n = n, .pos = 0 };
    return femd_load(&r, weight_arena, m);
}

/* --- Device run loop --- */

static int shape_matches(const FeTensor *t, int ndim, const int *shape) {
    if (!t) return 0;
    if (t->ndim != ndim) return 0;
    for (int d = 0; d < ndim; d++)
        if (t->shape[d] != shape[d]) return 0;
    return 1;
}

/*
 * The caller's input, checked against the artifact before anything in the
 * runtime changes (sprint day 1). A v2 plan used to accept any input whose
 * nbytes equalled its planned slot's and memcpy those bytes as if the input
 * were dense: a strided view whose reach happened to equal its logical size
 * (the full transpose of a square tensor) passed and was fed to the model in
 * memory order, not logical order; a dtype of the same width passed too; and
 * the check ran after the arena had been reset and the plan applied.
 *
 * A v1 plan binds the input in place, so a strided view reached the first
 * kernel as is; RELU (fe_relu) walks a flat index without checking
 * contiguity and read a transpose in memory order too.
 *
 * The input contract, for both versions:
 *   - the planned shape (FE_ERR_SHAPE, as before);
 *   - the graph input's dtype (FE_ERR_DTYPE);
 *   - dense under fe_op_dense: row-major contiguous, nbytes covering the
 *     shape (extra capacity is fine; only the logical bytes are read), data
 *     present (FE_ERR_NULL). Any other view -- a transpose, a column, a
 *     strided slice -- is refused with FE_ERR_SHAPE whatever its nbytes;
 *     contiguous slices (rows, nested rows) are accepted. A caller with a
 *     strided view packs it first (fe_tensor_contiguous / fe_tensor_copy);
 *   - no element inside the activation buffer (FE_ERR_SHAPE): fe_plan_apply
 *     writes tensor metadata there and the plan owns every byte of it, so
 *     such an input could be overwritten before (v2) or while (v1) it is
 *     read.
 * A v2 input is then moved into its slot by fe_tensor_copy (exactly its
 * logical bytes); a v1 input is bound as given.
 *
 *
 * Day 2 (independent review), also refused before any state changes:
 *   - data not aligned to the element size (FE_ERR_SHAPE): a v1 input is
 *     dereferenced in place as its dtype, and fe_plan_apply refuses the same
 *     misalignment for planned tensors (undefined behaviour; a trap on
 *     Xtensa);
 *   - the FeTensor header itself inside the activation buffer (FE_ERR_SHAPE):
 *     fe_arena_alloc_tensor_view can put a header there over outside data,
 *     and the reset and plan then overwrite the metadata that the copy (v2)
 *     or the kernels (v1) read;
 *   - an activation arena with no buffer (FE_ERR_NULL), which fe_plan_apply
 *     would refuse only after the reset.
 *
 * Every refusal here happens before the arena is reset or a graph binding
 * changes, so a run refused for its input leaves the input, the activation
 * buffer, the arena's offset and peak, and the model's bindings as they
 * were. (Failures after this point are not input checks: an arena too small
 * for the plan, or a kernel's own refusal.)
 */

/* [a, a + an) and [b, b + bn) intersect, both lengths > 0: the later start
 * lies before the earlier range's end. Compared by distance, so neither end
 * is formed and ranges near the top of the address space cannot wrap. */
static int ranges_overlap(uintptr_t a, size_t an, uintptr_t b, size_t bn) {
    return a >= b ? a - b < bn : b - a < an;
}

static FeStatus check_input(const FeModel *m, const FeArena *act,
                            const FeTensor *input) {
    if (!shape_matches(input, m->in_ndim, m->in_shape)) return FE_ERR_SHAPE;
    const FeDtype dt = m->graph.tensors[m->in_tidx].dtype;
    if (input->dtype != dt) return FE_ERR_DTYPE;
    int n = 0;
    const FeStatus s = fe_op_dense(input, dt, m->in_ndim, &n);
    if (s != FE_OK) return s;
    if (!act->base) return FE_ERR_NULL;
    const size_t esz = fe_dtype_size(dt);
    const uintptr_t b = (uintptr_t)act->base;
    if (act->size &&
        ranges_overlap((uintptr_t)input, sizeof *input, b, act->size))
        return FE_ERR_SHAPE;
    if (n == 0) return FE_OK;
    if ((uintptr_t)input->data % esz != 0) return FE_ERR_SHAPE;
    /* fe_op_dense bounded n * element size inside nbytes: no wrap. */
    if (act->size &&
        ranges_overlap((uintptr_t)input->data, (size_t)n * esz, b, act->size))
        return FE_ERR_SHAPE;
    return FE_OK;
}

/*
 * NEW-3: FP32 shadows of FLOAT16/BFLOAT16 weights (fe_ensure_f32_weight)
 * are allocated from the caller's weight arena on the first run that needs
 * them and cached in the model's registry (FeTensorEntry.shadow). The run
 * used to allocate them from a by-value copy of the arena, so the caller's
 * offset never covered them and its next fe_arena_alloc handed the cached
 * shadow's bytes out again: a later run then failed or returned FE_OK with
 * wrong output.
 *
 * Ownership: a shadow is part of the model, stored in the caller's weight
 * arena exactly like the weights and metadata fe_model_load put there, and
 * lives as long as they do. fe_model_run hands every weight-arena
 * allocation of a run back to the caller (on success and on failure), so
 * a shadow lies in [base, base + offset) and nothing the caller allocates
 * later can overlap it.
 *
 * Release: moving the offset back over the model's storage (fe_arena_reset,
 * or restoring an offset saved earlier) ends the model, shadows included,
 * as it always has for the weights; reload it. A run refuses (FE_ERR_BOUNDS,
 * before anything changes) when a half-precision weight or a cached shadow
 * lies in this arena's buffer but not below its offset: following the
 * shadow would read freed bytes, and rebuilding it would allocate over the
 * model's own metadata. This catches a release only while the offset is
 * still below that storage; once the caller has allocated over it again,
 * nothing in the arena records that it happened.
 */
static int arena_holds(const FeArena *a, const void *p, size_t n) {
    if (!a->base || !p) return 0;
    const uintptr_t b = (uintptr_t)a->base, q = (uintptr_t)p;
    const size_t live = a->offset <= a->size ? a->offset : a->size;
    return q >= b && q - b <= live && n <= live - (q - b);
}

static int arena_contains(const FeArena *a, const void *p) {
    if (!a->base || !p) return 0;
    const uintptr_t b = (uintptr_t)a->base, q = (uintptr_t)p;
    return q >= b && q - b < a->size;
}

/* 1 if `t` (header, then data) lies in `wa`'s buffer but not below its
 * offset. The header is read only once it is known to be live; storage
 * outside the buffer (aliased artifact bytes, another arena) is not judged. */
static int storage_released(const FeArena *wa, const FeTensor *t) {
    if (!arena_contains(wa, t)) return 0;
    if (!arena_holds(wa, t, sizeof *t)) return 1;
    return arena_contains(wa, t->data) && !arena_holds(wa, t->data, t->nbytes);
}

static FeStatus check_half_storage(const FeGraph *g, const FeArena *wa) {
    for (int i = 0; i < g->n_tensors; i++) {
        const FeTensorEntry *e = &g->tensors[i];
        if (e->is_weight && e->tensor &&
            (e->dtype == DTYPE_FLOAT16 || e->dtype == DTYPE_BFLOAT16) &&
            storage_released(wa, e->tensor))
            return FE_ERR_BOUNDS;
        if (e->shadow && storage_released(wa, e->shadow))
            return FE_ERR_BOUNDS;
    }
    return FE_OK;
}

FeStatus fe_model_run(FeModel *m, FeArena *weight_arena,
                      FeArena *activation_arena,
                      const FeTensor *input, FeTensor *output) {
    if (!m || !weight_arena || !activation_arena || !input || !output)
        return FE_ERR_NULL;

    /* Fixed-shape artifact: any deviation is a loud error, not a replan.
     * Validated in full before any runtime state changes. */
    FeStatus s = check_input(m, activation_arena, input);
    if (s != FE_OK) return s;

    FeGraph *g = &m->graph;

    /* NEW-3: half-precision weights and cached shadows must still be held
     * by the caller's weight arena (see above); refused before any change. */
    s = check_half_storage(g, weight_arena);
    if (s != FE_OK) return s;

    fe_arena_reset(activation_arena);
    for (int i = 0; i < g->n_tensors; i++) {
        FeTensorEntry *e = &g->tensors[i];
        if (!e->is_weight) e->tensor = NULL;
    }

    s = fe_plan_apply(g, &m->plan,
                      activation_arena->base,
                      activation_arena->size,
                      activation_arena);
    if (s != FE_OK) return s;

    /* A v2 plan gives the input a slot in the arena, reused once its last
     * reader has run; a v1 plan binds the caller's buffer directly. */
    if (m->plan.input_planned) {
        FeTensor *slot = g->tensors[m->in_tidx].tensor;
        if (!slot) return FE_ERR_SHAPE;
        /* check_input admitted only a dense input outside the activation
         * buffer: this moves exactly its logical bytes into the slot. */
        s = fe_tensor_copy(slot, input);
        if (s != FE_OK) return s;
    } else {
        g->tensors[m->in_tidx].tensor = (FeTensor *)input;
    }

    /* The output is bound by now: the loader requires a lifetime for every
     * node output, the graph output included, and a weight or the graph
     * input is bound above. Nothing is allocated outside the plan, so
     * fe_plan_required_arena is the whole need. Only a model the loader
     * did not produce can get here unbound. */
    FeTensorEntry *oe = &g->tensors[m->out_tidx];
    if (!oe->tensor) return FE_ERR_SHAPE;

    /* The flat execution loop — identical to fe_exec_run's. Kernels are the
     * same FeExecFn signature; profiling compiles out of kernels.c on
     * FERRITE_NO_PROFILER builds, leaving the profiler slot unused here. */
    FeRuntime rt;
    memset(&rt, 0, sizeof(rt));
    rt.graph         = g;
    rt.weight_arena  = *weight_arena;
    rt.activation_arena = *activation_arena;

    for (int i = 0; i < m->n_steps; i++) {
        s = m->steps[i].fn(&rt, &g->nodes[m->steps[i].node_index]);
        if (s != FE_OK) {
            fprintf(stderr, "femodel run: node '%s' failed (%d)\n",
                    g->nodes[m->steps[i].node_index].name, s);
            break;
        }
    }

    /* NEW-3: shadows the kernels cached this run were allocated from rt's
     * copy of the weight arena; hand that space to the caller's arena, on
     * failure too (a shadow built before the failing node stays cached). A
     * failed shadow allocation itself leaves the copy unchanged. */
    weight_arena->offset = rt.weight_arena.offset;
    weight_arena->peak   = rt.weight_arena.peak;
    if (s != FE_OK) return s;

    return fe_tensor_copy(output, oe->tensor);
}