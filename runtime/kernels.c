/* runtime/kernels.c — per-op execution kernel wrappers (Stage 13 split).
 *
 * Holds every ex_* wrapper and the FeOpType -> FeExecFn resolution table.
 * Deliberately free of any dependency on optim/ (shape inference): the
 * device runtime links this file for kernel dispatch and never needs the
 * optimizer, so a "host-only" subsystem stays genuinely host-only.
 */

#include "kernels.h"
#include "engine.h"
#include "ops.h"
#include "op_check.h"
#include "log.h"
#include <string.h>

#ifndef FERRITE_NO_PROFILER
#include "profiler.h"
#endif
#ifndef FERRITE_NO_QUANT
#include "quant.h"
#endif

#ifndef FERRITE_NO_PROFILER
#define EXEC_BEGIN() uint64_t t0 = rt->profiler ? fe_profiler_now_ns() : 0
#define EXEC_END()                                              \
    do {                                                        \
        if (rt->profiler && t0)                                 \
            fe_profiler_record(rt->profiler, node->name,        \
                               fe_profiler_now_ns() - t0);      \
    } while (0)
#else
#define EXEC_BEGIN() (void)0
#define EXEC_END()   do {} while (0)
#endif

#define IN(i)  (g->tensors[node->inputs [i]].tensor)
#define OUT(i) (g->tensors[node->outputs[i]].tensor)

static FeStatus ex_noop(FeRuntime *rt, FeNode *node) {
    (void)rt; (void)node;
    return FE_OK;
}

static FeStatus ex_matmul(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    /* A per-channel-quantized INT8/INT16 weight (fe_quantize_model[-_int16])
     * routes to the matching engine-path kernel; a half-precision weight is
     * upconverted to an FP32 shadow once and runs the float kernel; anything
     * else stays float. The activation input's recorded static scale selects
     * the single-pass static kernel over per-run dynamic quantization. */
    FeTensorEntry *we  = &g->tensors[node->inputs[1]];
    FeTensorEntry *ae  = &g->tensors[node->inputs[0]];
    FeTensor       *C   = OUT(0);
    FeStatus s;
    (void)ae;                            /* unused without quantization */

    if (we->tensor && we->tensor->dtype == DTYPE_INT8) {
#ifndef FERRITE_NO_QUANT
        if (!we->scales) {
            fe_log_error("Exec plan: INT8 weight '%s' has no recorded scales",
                         we->name);
            EXEC_END();
            return FE_ERR_SHAPE;
        }
        if (ae->act_scale > 0.0f)
            s = fe_matmul_int8_static(IN(0), we->tensor, we->scales,
                                      ae->act_scale, C);
        else
            s = fe_matmul_int8_dyn(IN(0), we->tensor, we->scales, C);
#else
        fe_log_error("Exec plan: INT8 weight '%s' but quantization "
                     "is compiled out", we->name);
        EXEC_END();
        return FE_ERR_DTYPE;
#endif
    } else if (we->tensor && we->tensor->dtype == DTYPE_INT16) {
#ifndef FERRITE_NO_QUANT
        if (!we->scales) {
            fe_log_error("Exec plan: INT16 weight '%s' has no recorded scales",
                         we->name);
            EXEC_END();
            return FE_ERR_SHAPE;
        }
        if (ae->act_scale > 0.0f)
            s = fe_matmul_int16_static(IN(0), we->tensor, we->scales,
                                       ae->act_scale, C);
        else
            s = fe_matmul_int16_dyn(IN(0), we->tensor, we->scales, C);
#else
        fe_log_error("Exec plan: INT16 weight '%s' but quantization "
                     "is compiled out", we->name);
        EXEC_END();
        return FE_ERR_DTYPE;
#endif
    } else if (we->tensor &&
               (we->tensor->dtype == DTYPE_FLOAT16 ||
                we->tensor->dtype == DTYPE_BFLOAT16)) {
#ifdef FERRITE_NO_QUANT
        fe_log_error("Exec plan: half-precision weight '%s' but FP32 "
                     "upconversion is compiled out", we->name);
        EXEC_END();
        return FE_ERR_DTYPE;
#else
        s = fe_ensure_f32_weight(g, &rt->weight_arena, node->inputs[1]);
        if (s != FE_OK) { EXEC_END(); return s; }
        s = fe_matmul(IN(0), we->shadow, C);
#endif
    } else {
        s = fe_matmul(IN(0), IN(1), C);
    }
    EXEC_END();
    return s;
}

static FeStatus ex_linear(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeTensorEntry *we  = &g->tensors[node->inputs[1]];
    FeTensorEntry *ae  = &g->tensors[node->inputs[0]];
    FeTensor       *C   = OUT(0);
    FeStatus s;
    (void)ae;                            /* unused without quantization */
    if (we->tensor && we->tensor->dtype == DTYPE_INT8) {
#ifndef FERRITE_NO_QUANT
        if (!we->scales) {
            fe_log_error("Exec plan: INT8 weight '%s' has no recorded scales",
                         we->name);
            EXEC_END();
            return FE_ERR_SHAPE;
        }
        if (ae->act_scale > 0.0f)
            s = fe_linear_int8_static(IN(0), we->tensor, we->scales, IN(2),
                                      ae->act_scale, C);
        else
            s = fe_linear_int8(IN(0), we->tensor, we->scales, IN(2), C);
#else
        fe_log_error("Exec plan: INT8 weight '%s' but quantization "
                     "is compiled out", we->name);
        EXEC_END();
        return FE_ERR_DTYPE;
#endif
    } else if (we->tensor && we->tensor->dtype == DTYPE_INT16) {
#ifndef FERRITE_NO_QUANT
        if (!we->scales) {
            fe_log_error("Exec plan: INT16 weight '%s' has no recorded scales",
                         we->name);
            EXEC_END();
            return FE_ERR_SHAPE;
        }
        if (ae->act_scale > 0.0f)
            s = fe_linear_int16_static(IN(0), we->tensor, we->scales, IN(2),
                                       ae->act_scale, C);
        else
            s = fe_linear_int16(IN(0), we->tensor, we->scales, IN(2), C);
#else
        fe_log_error("Exec plan: INT16 weight '%s' but quantization "
                     "is compiled out", we->name);
        EXEC_END();
        return FE_ERR_DTYPE;
#endif
    } else if (we->tensor &&
               (we->tensor->dtype == DTYPE_FLOAT16 ||
                we->tensor->dtype == DTYPE_BFLOAT16)) {
#ifdef FERRITE_NO_QUANT
        fe_log_error("Exec plan: half-precision weight '%s' but FP32 "
                     "upconversion is compiled out", we->name);
        EXEC_END();
        return FE_ERR_DTYPE;
#else
        s = fe_ensure_f32_weight(g, &rt->weight_arena, node->inputs[1]);
        if (s != FE_OK) { EXEC_END(); return s; }
        s = fe_linear(IN(0), we->shadow, IN(2), C);
#endif
    } else {
        s = fe_linear(IN(0), IN(1), IN(2), C);
    }
    EXEC_END();
    return s;
}

static FeStatus ex_relu(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_relu(IN(0), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_softmax(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    /* fe_softmax reduces the last axis. The importer refuses any other axis
     * it can judge; one whose rank was unknown at load is judged here. An
     * axis <= 0 is "unset" (0: a zeroed union; -1: last). */
    const int axis = node->attrs.softmax.axis;
    if (axis > 0 && IN(0) && axis != IN(0)->ndim - 1) {
        fe_log_error("Softmax '%s': axis %d is not the last of %d axes; only "
                     "the last is supported", node->name, axis, IN(0)->ndim);
        EXEC_END();
        return FE_ERR_SHAPE;
    }
    FeStatus s = fe_softmax(IN(0), OUT(0));
    EXEC_END();
    return s;
}

/* Both inputs bound, valid ranks and equal shapes. An unbound input or an
 * invalid rank is "not the same": the broadcast kernel then refuses it. */
static int same_shape(const FeTensor *a, const FeTensor *b) {
    if (!a || !b || a->ndim != b->ndim || a->ndim < 0 ||
        a->ndim > FERRITE_MAX_DIMS) return 0;
    for (int d = 0; d < a->ndim; d++)
        if (a->shape[d] != b->shape[d]) return 0;
    return 1;
}

/* ONNX Add is both a bias add (a [C] vector broadcast over the last axis)
 * and a tensor sum -- a residual connection adds two activations of one
 * shape. Mapping every Add to the broadcast made residual networks
 * unrunnable, so dispatch on the shapes.
 *
 * Shape inference accepts any multidirectional broadcast (e.g. [2,1] +
 * [1,4] -> [2,4]), but every unequal pair used to go to fe_bias_add, which
 * only takes a [C] bias matching a's last axis: such a graph passed
 * inference and failed here. Equal shapes and that bias keep their
 * kernels; every other pair goes to fe_add_broadcast, which executes the
 * inference rule (and refuses what it refuses). */
static FeStatus ex_add(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    const FeTensor *a = IN(0), *b = IN(1);
    /* An unbound input reached a->ndim before any NULL check, and a rank
     * outside [0, FERRITE_MAX_DIMS] indexed shape[] past its end. Either is
     * left to the kernel (fe_add / fe_bias_add), which refuses it. */
    const int same = same_shape(a, b);
    /* the existing last-axis bias: b is [C] with C = a's last extent */
    const int bias = !same && a && b && a->ndim >= 1 &&
                     a->ndim <= FERRITE_MAX_DIMS && b->ndim == 1 &&
                     b->shape[0] == a->shape[a->ndim - 1];
    FeStatus s = same ? fe_add(a, b, OUT(0))
               : bias ? fe_bias_add(a, b, OUT(0))
                      : fe_add_broadcast(a, b, OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_conv1d(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    int stride = node->attrs.conv1d.stride > 0 ? node->attrs.conv1d.stride : 1;
    /* node->ws is the planner's workspace (NULL for a v1 plan). */
    FeStatus s = fe_conv1d_ws(IN(0), IN(1), node->n_inputs > 2 ? IN(2) : NULL,
                              OUT(0), stride, node->attrs.conv1d.pad,
                              node->ws, node->ws_bytes, node->ws_tile);
    EXEC_END();
    return s;
}

static FeStatus ex_flatten(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    /* Flatten changes the shape, never the bytes: a plain copy, or nothing
     * at all when the planner ran it in place. No view is allocated.
     *
     * Only the two nbytes were compared (N3B, M27), so each tensor's own
     * metadata was trusted: a NULL data pointer went to memcpy (with a
     * nonzero size a crash, with zero undefined), a dtype change
     * reinterpreted the bytes, a different element count or a shape larger
     * than nbytes was accepted whenever the two nbytes agreed, a
     * non-row-major view was byte-copied, and partially overlapping
     * buffers were memcpy'd. Both must be dense tensors of one dtype and
     * one element count whose nbytes cover their shapes, with equal nbytes
     * as before; exactly the shape's bytes are moved, by memmove. */
    FeTensor *src = IN(0), *dst = OUT(0);
    FeStatus s = FE_OK;
    int n_src = 0, n_dst = 0;
    if (!src || !dst)                s = FE_ERR_NULL;
    else if ((s = fe_op_dense(src, src->dtype, 0, &n_src)) != FE_OK) {}
    else if ((s = fe_op_dense(dst, src->dtype, 0, &n_dst)) != FE_OK) {}
    else if (n_src != n_dst)         s = FE_ERR_SHAPE;
    else if (src->nbytes != dst->nbytes)  s = FE_ERR_SHAPE;
    else {
        /* fe_op_dense: both data pointers are non-NULL when this is > 0 */
        const size_t bytes = (size_t)n_src * fe_dtype_size(src->dtype);
        if (bytes && src->data != dst->data)
            memmove(dst->data, src->data, bytes);
    }
    EXEC_END();
    return s;
}

static FeStatus ex_sub(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = same_shape(IN(0), IN(1))
               ? fe_sub(IN(0), IN(1), OUT(0))
               : fe_sub_broadcast(IN(0), IN(1), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_mul(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = same_shape(IN(0), IN(1))
               ? fe_mul(IN(0), IN(1), OUT(0))
               : fe_mul_broadcast(IN(0), IN(1), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_div(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = same_shape(IN(0), IN(1))
               ? fe_div(IN(0), IN(1), OUT(0))
               : fe_div_broadcast(IN(0), IN(1), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_neg(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_neg(IN(0), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_exp(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_exp(IN(0), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_log(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_ln(IN(0), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_pow(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = same_shape(IN(0), IN(1))
               ? fe_pow(IN(0), IN(1), OUT(0))
               : fe_pow_broadcast(IN(0), IN(1), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_sigmoid(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_sigmoid(IN(0), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_tanh(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_tanh(IN(0), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_gelu(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_gelu(IN(0), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_gelu_erf(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_gelu_erf(IN(0), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_leaky_relu(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_leaky_relu(IN(0), OUT(0),
                               node->attrs.leaky_relu.negative_slope);
    EXEC_END();
    return s;
}

static FeStatus ex_elu(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_elu(IN(0), OUT(0), node->attrs.elu.alpha);
    EXEC_END();
    return s;
}

static FeStatus ex_swish(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_swish(IN(0), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_gemm(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_gemm(IN(0), node->attrs.gemm.transA,
                         IN(1), node->attrs.gemm.transB,
                         OUT(0), node->attrs.gemm.alpha,
                         node->attrs.gemm.beta);
    EXEC_END();
    return s;
}

static FeStatus ex_transpose(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_transpose(IN(0), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_conv2d(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_conv2d_ws(IN(0), IN(1), node->n_inputs > 2 ? IN(2) : NULL,
                              OUT(0),
                              node->attrs.conv2d.stride_h, node->attrs.conv2d.stride_w,
                              node->attrs.conv2d.pad_h,    node->attrs.conv2d.pad_w,
                              node->ws, node->ws_bytes, node->ws_tile);
    EXEC_END();
    return s;
}

static FeStatus ex_dwconv2d(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_dwconv2d(IN(0), IN(1), node->n_inputs > 2 ? IN(2) : NULL,
                             OUT(0),
                             node->attrs.conv2d.stride_h, node->attrs.conv2d.stride_w,
                             node->attrs.conv2d.pad_h,    node->attrs.conv2d.pad_w);
    EXEC_END();
    return s;
}

static FeStatus ex_maxpool(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_maxpool(IN(0), OUT(0), node->attrs.pool.kh,
                            node->attrs.pool.kw, node->attrs.pool.sh,
                            node->attrs.pool.sw);
    EXEC_END();
    return s;
}

static FeStatus ex_avgpool(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_avgpool(IN(0), OUT(0), node->attrs.pool.kh,
                            node->attrs.pool.kw, node->attrs.pool.sh,
                            node->attrs.pool.sw);
    EXEC_END();
    return s;
}

static FeStatus ex_batchnorm(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_batchnorm(IN(0), IN(1), IN(2), IN(3), IN(4), OUT(0),
                              node->attrs.batchnorm.eps);
    EXEC_END();
    return s;
}

static FeStatus ex_layernorm(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_layernorm(IN(0), IN(1), IN(2), OUT(0),
                              node->attrs.layernorm.eps);
    EXEC_END();
    return s;
}

static FeStatus ex_groupnorm(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_groupnorm(IN(0), IN(1), IN(2), OUT(0),
                              node->attrs.groupnorm.groups,
                              node->attrs.groupnorm.eps);
    EXEC_END();
    return s;
}

static FeStatus ex_attention(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_attention(IN(0), IN(1), IN(2), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_multihead(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_multihead_attention(IN(0), IN(1), IN(2), IN(3), IN(4),
                                        OUT(0), node->attrs.multihead.num_heads);
    EXEC_END();
    return s;
}

static FeStatus ex_embedding(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_embedding(IN(0), IN(1), OUT(0));
    EXEC_END();
    return s;
}

static FeStatus ex_posenc(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    EXEC_BEGIN();
    FeStatus s = fe_positional_encoding(IN(0), OUT(0));
    EXEC_END();
    return s;
}

#undef IN
#undef OUT

/* Resolver: FeOpType -> kernel wrapper. Indexed by the enum value so the
 * plan build is a table load, not a scan. Unlisted ops map to NULL. */
static FeExecFn const k_fns[] = {
    [FE_OP_INPUT]              = ex_noop,
    [FE_OP_OUTPUT]             = ex_noop,
    [FE_OP_MATMUL]             = ex_matmul,
    [FE_OP_LINEAR]             = ex_linear,
    [FE_OP_RELU]               = ex_relu,
    [FE_OP_SOFTMAX]            = ex_softmax,
    [FE_OP_CONV1D]             = ex_conv1d,
    [FE_OP_BATCHNORM]          = ex_batchnorm,
    [FE_OP_ADD]                = ex_add,
    [FE_OP_FLATTEN]            = ex_flatten,
    [FE_OP_SUB]                = ex_sub,
    [FE_OP_MUL]                = ex_mul,
    [FE_OP_DIV]                = ex_div,
    [FE_OP_NEG]                = ex_neg,
    [FE_OP_EXP]                = ex_exp,
    [FE_OP_LOG]                = ex_log,
    [FE_OP_POW]                = ex_pow,
    [FE_OP_SIGMOID]            = ex_sigmoid,
    [FE_OP_TANH]               = ex_tanh,
    [FE_OP_GELU]               = ex_gelu,
    [FE_OP_LEAKY_RELU]         = ex_leaky_relu,
    [FE_OP_ELU]                = ex_elu,
    [FE_OP_SWISH]              = ex_swish,
    [FE_OP_GEMM]               = ex_gemm,
    [FE_OP_TRANSPOSE]          = ex_transpose,
    [FE_OP_CONV2D]             = ex_conv2d,
    [FE_OP_MAXPOOL]            = ex_maxpool,
    [FE_OP_AVGPOOL]            = ex_avgpool,
    [FE_OP_LAYERNORM]          = ex_layernorm,
    [FE_OP_GROUPNORM]          = ex_groupnorm,
    [FE_OP_ATTENTION]          = ex_attention,
    [FE_OP_MULTIHEAD_ATTN]     = ex_multihead,
    [FE_OP_EMBEDDING]          = ex_embedding,
    [FE_OP_POSITIONAL_ENCOD]   = ex_posenc,
    [FE_OP_DWCONV2D]           = ex_dwconv2d,
    [FE_OP_GELU_ERF]           = ex_gelu_erf,
};

FeExecFn fe_kernels_get(int op) {
    if (op < 0 || (size_t)op >= sizeof(k_fns) / sizeof(k_fns[0]))
        return NULL;
    if (k_fns[op] == NULL)
        return NULL;
    return k_fns[op];
}