/* optim/shape_infer.c — per-op shape-inference pass (Stage 12.1). */
#include "shape_infer.h"
#include "types.h"
#include "im2col_ws.h"
#include "log.h"
#include <stdio.h>
#include <string.h>

static int is_known(const FeTensorEntry *e) {
    if (e->ndim <= 0) return 0;
    for (int i = 0; i < e->ndim; i++)
        if (e->shape[i] <= 0) return 0;
    return 1;
}

/* Last-dims broadcast (NumPy rules). Returns 0 if incompatible/unknown. */
static int broadcast_shape(const FeTensorEntry *a, const FeTensorEntry *b,
                           FeTensorEntry *out) {
    if (!is_known(a) || !is_known(b)) return 0;
    int nd = a->ndim > b->ndim ? a->ndim : b->ndim;
    int rs[FERRITE_MAX_DIMS];
    for (int i = 0; i < nd; i++) {
        int da = i < a->ndim ? a->shape[a->ndim - 1 - i] : 1;
        int db = i < b->ndim ? b->shape[b->ndim - 1 - i] : 1;
        if (da == db)            rs[nd - 1 - i] = da;
        else if (da == 1)        rs[nd - 1 - i] = db;
        else if (db == 1)        rs[nd - 1 - i] = da;
        else return 0;           /* e.g. [4] vs [3] */
    }
    out->ndim = nd;
    memcpy(out->shape, rs, nd * sizeof(int));
    out->dtype = DTYPE_FLOAT32;
    return 1;
}

static void copy_shape(const FeTensorEntry *in, FeTensorEntry *out) {
    out->ndim = in->ndim;
    memcpy(out->shape, in->shape, in->ndim * sizeof(int));
    out->dtype = in->dtype;
}

static void set_shape(FeTensorEntry *out, int ndim, const int *shape) {
    out->ndim = ndim;
    memcpy(out->shape, shape, ndim * sizeof(int));
    out->dtype = DTYPE_FLOAT32;
}

/* Same-shape producers: activations, norms, attention, positional encoding. */
static int rule_same_shape(FeGraph *g, FeNode *node) {
    FeTensorEntry *in  = &g->tensors[node->inputs[0]];
    FeTensorEntry *out = &g->tensors[node->outputs[0]];
    if (is_known(out) || !is_known(in)) return 0;
    copy_shape(in, out);
    return 1;
}

static int rule_broadcast(FeGraph *g, FeNode *node) {
    FeTensorEntry *out = &g->tensors[node->outputs[0]];
    FeTensorEntry *a = &g->tensors[node->inputs[0]];
    FeTensorEntry *b = &g->tensors[node->inputs[1]];
    if (!is_known(a) || !is_known(b)) return 0;
    /* Inputs that cannot broadcast are an error whatever shape the output
     * declares, so they are checked even when there is nothing to infer. */
    FeTensorEntry r = {0};
    if (!broadcast_shape(a, b, &r)) return -1;
    if (is_known(out)) return 0;
    copy_shape(&r, out);
    return 1;
}

static int rule_matmul(FeGraph *g, FeNode *node) {
    FeTensorEntry *A   = &g->tensors[node->inputs[0]];
    FeTensorEntry *B   = &g->tensors[node->inputs[1]];
    FeTensorEntry *out = &g->tensors[node->outputs[0]];
    if (is_known(out) || !is_known(A) || !is_known(B)) return 0;
    /* The kernel is rank-2 only. A higher rank used to be inferred from its
     * first two extents, a shape MatMul does not have. */
    if (A->ndim != 2 || B->ndim != 2 || A->shape[1] != B->shape[0])
        return -1;                       /* K mismatch is a real error */
    int rs[2] = {A->shape[0], B->shape[1]};
    set_shape(out, 2, rs);
    return 1;
}

static int rule_linear(FeGraph *g, FeNode *node) {
    FeTensorEntry *A   = &g->tensors[node->inputs[0]];
    FeTensorEntry *W   = &g->tensors[node->inputs[1]];
    FeTensorEntry *out = &g->tensors[node->outputs[0]];
    if (is_known(out) || !is_known(A) || !is_known(W)) return 0;
    if (A->ndim != 2 || W->ndim != 2 || A->shape[1] != W->shape[0]) return -1;
    int rs[2] = {A->shape[0], W->shape[1]};
    set_shape(out, 2, rs);
    return 1;
}

static int rule_gemm(FeGraph *g, FeNode *node) {
    FeTensorEntry *A   = &g->tensors[node->inputs[0]];
    FeTensorEntry *B   = &g->tensors[node->inputs[1]];
    FeTensorEntry *out = &g->tensors[node->outputs[0]];
    if (is_known(out) || !is_known(A) || !is_known(B)) return 0;
    if (A->ndim != 2 || B->ndim != 2) return -1;

    int transA = node->attrs.gemm.transA;
    int transB = node->attrs.gemm.transB;
    int M = transA ? A->shape[1] : A->shape[0];
    int K_A = transA ? A->shape[0] : A->shape[1];
    int K_B = transB ? B->shape[1] : B->shape[0];
    int N = transB ? B->shape[0] : B->shape[1];
    if (K_A != K_B) return -1;

    int rs[2] = {M, N};
    set_shape(out, 2, rs);
    return 1;
}

static int rule_transpose(FeGraph *g, FeNode *node) {
    FeTensorEntry *in  = &g->tensors[node->inputs[0]];
    FeTensorEntry *out = &g->tensors[node->outputs[0]];
    if (is_known(out) || !is_known(in) || in->ndim != 2) return 0;
    int rs[2] = {in->shape[1], in->shape[0]};
    set_shape(out, 2, rs);
    return 1;
}

static int rule_conv1d(FeGraph *g, FeNode *node) {
    FeTensorEntry *in  = &g->tensors[node->inputs[0]];
    FeTensorEntry *w   = &g->tensors[node->inputs[1]];
    FeTensorEntry *out = &g->tensors[node->outputs[0]];
    if (is_known(out) || !is_known(in) || !is_known(w)) return 0;
    if (in->ndim != 3 || w->ndim != 3) return -1;
    int pad    = node->attrs.conv1d.pad;
    int stride = node->attrs.conv1d.stride > 0 ? node->attrs.conv1d.stride : 1;
    int ol;
    if (!fe_conv_out_len(in->shape[2], w->shape[2], stride, pad, &ol))
        return -1;
    int rs[3] = { in->shape[0], w->shape[0], ol };
    set_shape(out, 3, rs);
    return 1;
}

static int rule_conv2d(FeGraph *g, FeNode *node) {
    FeTensorEntry *in  = &g->tensors[node->inputs[0]];
    FeTensorEntry *w   = &g->tensors[node->inputs[1]];
    FeTensorEntry *out = &g->tensors[node->outputs[0]];
    if (is_known(out) || !is_known(in) || !is_known(w)) return 0;
    if (in->ndim != 4 || w->ndim != 4) return -1;
    int sh = node->attrs.conv2d.stride_h, sw = node->attrs.conv2d.stride_w;
    int ph = node->attrs.conv2d.pad_h,    pw = node->attrs.conv2d.pad_w;
    /* A zero stride used to divide by zero here, so a crafted model killed
     * the process at load. fe_conv_out_len refuses it, a kernel larger than
     * the padded input and int overflow, exactly as the kernels do. */
    int oh, ow;
    if (!fe_conv_out_len(in->shape[2], w->shape[2], sh, ph, &oh) ||
        !fe_conv_out_len(in->shape[3], w->shape[3], sw, pw, &ow)) return -1;
    int rs[4] = { in->shape[0], w->shape[0], oh, ow };
    set_shape(out, 4, rs);
    return 1;
}

static int rule_pool(FeGraph *g, FeNode *node) {
    /* In [N,C,H,W] or [C,H,W]; pool the last two dims without padding. */
    FeTensorEntry *in  = &g->tensors[node->inputs[0]];
    FeTensorEntry *out = &g->tensors[node->outputs[0]];
    if (is_known(out) || !is_known(in) || (in->ndim != 3 && in->ndim != 4))
        return 0;
    int H = in->shape[in->ndim - 2], W = in->shape[in->ndim - 1];
    int oh, ow;
    if (node->attrs.pool.kh < 1 || node->attrs.pool.kw < 1 ||
        !fe_conv_out_len(H, node->attrs.pool.kh, node->attrs.pool.sh, 0, &oh) ||
        !fe_conv_out_len(W, node->attrs.pool.kw, node->attrs.pool.sw, 0, &ow))
        return -1;
    int rs[FERRITE_MAX_DIMS];
    if (in->ndim == 4) {
        rs[0] = in->shape[0]; rs[1] = in->shape[1]; rs[2] = oh; rs[3] = ow;
    } else {
        rs[0] = in->shape[0]; rs[1] = oh; rs[2] = ow;
    }
    set_shape(out, in->ndim, rs);
    return 1;
}

static int rule_flatten(FeGraph *g, FeNode *node) {
    FeTensorEntry *in  = &g->tensors[node->inputs[0]];
    FeTensorEntry *out = &g->tensors[node->outputs[0]];
    if (is_known(out) || !is_known(in) || in->shape[0] == 0) return 0;
    /* NEW-8: the element count was an unchecked int product of declared
     * dims, which nothing bounds (fe_graph_add_tensor, ONNX value_info dims,
     * a broadcast intermediate): [4, 1073741825] overflowed (undefined
     * behaviour) and wrapped to 4, so FE_OK came back with y = [4, 1], and
     * other dims gave [65536, 0] or negative extents, which the planner and
     * fe_model_save accepted and only the loader refused. fe_shape_bytes,
     * the one checked shape helper, validates the input (count and strides
     * within int, bytes within size_t) before the product is formed, then
     * the output; a shape it refuses is FE_ERR_SHAPE, out untouched. An
     * unknown dtype is counted with element size 1: its count is still
     * checked, and the dtype is carried on (NEW-6) and refused where used. */
    const FeDtype cdt = fe_dtype_size(in->dtype) ? in->dtype : DTYPE_INT8;
    size_t bytes;
    if (fe_shape_bytes(cdt, in->ndim, in->shape, &bytes) != FE_OK) return -1;
    int axis = node->attrs.flatten.axis_code;
    axis = axis == 0 ? 1 : axis > 0 ? axis - 1 : axis + in->ndim;
    if (axis < 0 || axis > in->ndim) return -1;
    int rs[2] = { 1, 1 };                          /* products fit: checked */
    for (int d = 0; d < in->ndim; d++) rs[d >= axis] *= in->shape[d];
    if (fe_shape_bytes(cdt, 2, rs, &bytes) != FE_OK) return -1;
    set_shape(out, 2, rs);
    /* NEW-6: FLATTEN moves bytes and never converts them, so the output
     * keeps the input's dtype, as copy_shape does for same-shape ops.
     * set_shape alone retyped it to FLOAT32: an INT8/INT32 (any non-float32)
     * FLATTEN then failed with FE_ERR_DTYPE in the host engine (ex_flatten)
     * and in constant folding, and a compiled artifact recorded the wrong
     * output dtype. An invalid dtype is carried through unchanged and refused
     * where it is used (fe_shape_bytes: planner, allocator, loader). */
    out->dtype = in->dtype;
    return 1;
}

static int rule_embedding(FeGraph *g, FeNode *node) {
    /* indices [..., idx], table [vocab, d_model] -> indices + [d_model]. */
    FeTensorEntry *idx   = &g->tensors[node->inputs[0]];
    FeTensorEntry *table = &g->tensors[node->inputs[1]];
    FeTensorEntry *out   = &g->tensors[node->outputs[0]];
    if (is_known(out) || !is_known(idx) || !is_known(table)) return 0;
    if (table->ndim != 2 || idx->ndim >= FERRITE_MAX_DIMS) return -1;
    int rs[FERRITE_MAX_DIMS];
    memcpy(rs, idx->shape, idx->ndim * sizeof(int));
    rs[idx->ndim] = table->shape[1];
    set_shape(out, idx->ndim + 1, rs);
    return 1;
}

/* "[d0,d1,...]" for diagnostics; cut short if it does not fit. */
static const char *shape_str(const FeTensorEntry *e, char *buf, size_t cap) {
    size_t n = (size_t)snprintf(buf, cap, "[");
    for (int d = 0; d < e->ndim && n < cap; d++)
        n += (size_t)snprintf(buf + n, cap - n, d ? ",%d" : "%d", e->shape[d]);
    if (n < cap) snprintf(buf + n, cap - n, "]");
    return buf;
}

FeStatus fe_infer_shapes(FeGraph *g) {
    if (!g) return FE_ERR_NULL;
    if (!g->topo_valid) {
        FeStatus s = fe_graph_topo_sort(g);
        if (s != FE_OK) return s;
    }

    int changed = 1;
    for (int pass = 0; changed && pass <= g->n_nodes; pass++) {
        changed = 0;
        for (int i = 0; i < g->n_nodes; i++) {
            FeNode *node = &g->nodes[g->topo_order[i]];
            int r = 0;
            switch (node->op) {
                case FE_OP_INPUT:
                case FE_OP_OUTPUT:
                    break;
                /* Same-shape: activations, norms, attention, pos-enc */
                case FE_OP_RELU:
                case FE_OP_SOFTMAX:
                case FE_OP_SIGMOID:
                case FE_OP_TANH:
                case FE_OP_GELU:
                case FE_OP_GELU_ERF:
                case FE_OP_LEAKY_RELU:
                case FE_OP_ELU:
                case FE_OP_SWISH:
                case FE_OP_EXP:
                case FE_OP_LOG:
                case FE_OP_NEG:
                case FE_OP_BATCHNORM:
                case FE_OP_LAYERNORM:
                case FE_OP_GROUPNORM:
                case FE_OP_ATTENTION:
                case FE_OP_POSITIONAL_ENCOD:
                    r = rule_same_shape(g, node);
                    break;
                /* Elementwise broadcast */
                case FE_OP_ADD:
                case FE_OP_SUB:
                case FE_OP_MUL:
                case FE_OP_DIV:
                case FE_OP_POW:
                    r = rule_broadcast(g, node);
                    break;
                case FE_OP_MATMUL:      r = rule_matmul(g, node);     break;
                case FE_OP_LINEAR:      r = rule_linear(g, node);     break;
                case FE_OP_GEMM:        r = rule_gemm(g, node);       break;
                case FE_OP_TRANSPOSE:   r = rule_transpose(g, node);  break;
                case FE_OP_CONV1D:      r = rule_conv1d(g, node);     break;
                case FE_OP_CONV2D:      r = rule_conv2d(g, node);     break;
                case FE_OP_DWCONV2D:    r = rule_conv2d(g, node);     break;
                case FE_OP_MAXPOOL:
                case FE_OP_AVGPOOL:     r = rule_pool(g, node);       break;
                case FE_OP_FLATTEN:     r = rule_flatten(g, node);    break;
                case FE_OP_EMBEDDING:   r = rule_embedding(g, node);  break;
                case FE_OP_MULTIHEAD_ATTN:
                    r = rule_same_shape(g, node);
                    break;
            }
            if (r < 0) {                      /* geometry contradiction */
                char s[2][96];
                const FeTensorEntry *a = &g->tensors[node->inputs[0]];
                const FeTensorEntry *b = &g->tensors[node->inputs[
                    node->n_inputs > 1 ? 1 : 0]];
                fe_log_error("shape inference: node '%s' cannot take inputs "
                             "%s%s%s", node->name,
                             shape_str(a, s[0], sizeof s[0]),
                             node->n_inputs > 1 ? " and " : "",
                             node->n_inputs > 1
                                 ? shape_str(b, s[1], sizeof s[1]) : "");
                return FE_ERR_SHAPE;
            }
            if (r > 0) changed = 1;
        }
    }
    return FE_OK;
}