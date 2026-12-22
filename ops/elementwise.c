/* ops/elementwise.c (new file) */
#include "ops.h"
#include "backend.h"
#include "op_check.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef enum { OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_POW } ElemOp;

/*
 * NEW-4: the output's n floats [o, o + span) against one input's
 * [x, x + span) (same span: shapes are equal and both are dense). 1 when
 * they share a byte without being the same range. Compared by distance, so
 * no end pointer is formed: a - b or b - a of two uintptr_t, then < span.
 * span = n * sizeof(float) cannot wrap: fe_op_dense proved each nbytes
 * (a size_t) holds the n floats.
 */
static int partial_overlap(const float *o, const float *x, size_t span) {
    if (o == x) return 0;                       /* exact alias: allowed */
    const uintptr_t a = (uintptr_t)o, b = (uintptr_t)x;
    return a >= b ? a - b < span : b - a < span;
}

static FeStatus elementwise_binary(const FeTensor *a, const FeTensor *b,
                                    FeTensor *out, ElemOp op) {
    if (!a || !b || !out) return FE_ERR_NULL;
    if (a->ndim != b->ndim || a->ndim != out->ndim) return FE_ERR_SHAPE;
    /* before shape[] is indexed by it */
    if (a->ndim < 1 || a->ndim > FERRITE_MAX_DIMS) return FE_ERR_SHAPE;
    for (int i = 0; i < a->ndim; i++) {
        if (a->shape[i] != b->shape[i] || a->shape[i] != out->shape[i])
            return FE_ERR_SHAPE;
    }
    if (a->dtype != DTYPE_FLOAT32 || b->dtype != DTYPE_FLOAT32 ||
        out->dtype != DTYPE_FLOAT32) return FE_ERR_DTYPE;
    /* Equal shapes are not enough: each buffer is walked for numel floats
     * (the SIMD kernels included), so each nbytes must hold them. */
    int n;
    FeStatus s = fe_op_dense(a, DTYPE_FLOAT32, 0, &n);
    if (s != FE_OK) return s;
    s = fe_op_dense(b, DTYPE_FLOAT32, 0, NULL);
    if (s != FE_OK) return s;
    s = fe_op_dense(out, DTYPE_FLOAT32, 0, NULL);
    if (s != FE_OK) return s;

    const float *pa = (const float *)a->data;
    const float *pb = (const float *)b->data;
    float       *po = (float *)out->data;

    /* NEW-4: every path walks i = 0..n-1 reading a[i], b[i] and then
     * writing out[i] (the AVX2 kernels 8 at a time: 8 loads, then 8
     * stores). An output that starts after an input but inside it
     * therefore overwrites input elements before they are read (scalar:
     * nearly every element; AVX2: only across 8-float blocks), and FE_OK was
     * returned with wrong values that differed by backend. Refused here,
     * once, before the dispatch and before any byte is written, so every
     * backend has the same contract: disjoint buffers and an output that is
     * exactly an input (in place) are accepted; any other overlap of the
     * output with either input is FE_ERR_SHAPE, output untouched. The
     * inputs may overlap each other (both are only read). */
    if (n > 0) {
        const size_t span = (size_t)n * sizeof(float);
        if (partial_overlap(po, pa, span) || partial_overlap(po, pb, span))
            return FE_ERR_SHAPE;
    }

    const FeSimdOps *ops = fe_simd_ops();
    switch (op) {
        case OP_ADD:
            if (ops->add) ops->add(pa, pb, po, n);
            else          for (int i = 0; i < n; i++) po[i] = pa[i] + pb[i];
            break;
        case OP_SUB: for (int i = 0; i < n; i++) po[i] = pa[i] - pb[i]; break;
        case OP_MUL:
            if (ops->mul) ops->mul(pa, pb, po, n);
            else          for (int i = 0; i < n; i++) po[i] = pa[i] * pb[i];
            break;
        case OP_DIV: for (int i = 0; i < n; i++) po[i] = pa[i] / pb[i]; break;
        case OP_POW: return FE_ERR_SHAPE;   /* equal shapes: fe_pow (math.c) */
    }
    return FE_OK;
}

FeStatus fe_add(const FeTensor *a, const FeTensor *b, FeTensor *out) {
    return elementwise_binary(a, b, out, OP_ADD);
}
FeStatus fe_sub(const FeTensor *a, const FeTensor *b, FeTensor *out) {
    return elementwise_binary(a, b, out, OP_SUB);
}
FeStatus fe_mul(const FeTensor *a, const FeTensor *b, FeTensor *out) {
    return elementwise_binary(a, b, out, OP_MUL);
}
FeStatus fe_div(const FeTensor *a, const FeTensor *b, FeTensor *out) {
    return elementwise_binary(a, b, out, OP_DIV);
}

/* [p, p + sp) and [q, q + sq) share a byte. By distance, as
 * partial_overlap: no end pointer is formed. */
static int ranges_overlap(const void *p, size_t sp, const void *q, size_t sq) {
    const uintptr_t a = (uintptr_t)p, b = (uintptr_t)q;
    return a >= b ? a - b < sq : b - a < sp;
}

/*
 * Multidirectional (NumPy / ONNX) broadcast a (op) b: the shape rule
 * fe_infer_shapes applies to ADD, SUB, MUL, DIV and POW (optim/shape_infer.c,
 * broadcast_shape), executed. Shapes are aligned from the right, a missing
 * leading axis counts as 1, two extents are compatible when equal or when
 * either is 1, and the output extent is the other one (so 1 with 0 gives
 * 0). out must have exactly that rank and shape. A singleton or missing
 * input axis is read with stride 0.
 *
 * All three are dense float32 (fe_op_dense), so every element count and
 * row-major stride fits in int. The input offsets are sums of
 * stride * index terms bounded by that input's own element count, so they
 * cannot overflow. Indexing uses stack arrays only.
 *
 * Aliasing, as fe_add (NEW-4): out may be disjoint from an input, or be
 * exactly an input whose element count equals out's (its index is then
 * the output index, read before it is written). Any other overlap is
 * FE_ERR_SHAPE before anything is written.
 */
static FeStatus broadcast_binary(const FeTensor *a, const FeTensor *b,
                                 FeTensor *out, ElemOp op) {
    if (!a || !b || !out) return FE_ERR_NULL;
    int na, nb, no;
    FeStatus s = fe_op_dense(a, DTYPE_FLOAT32, 0, &na);
    if (s != FE_OK) return s;
    s = fe_op_dense(b, DTYPE_FLOAT32, 0, &nb);
    if (s != FE_OK) return s;
    s = fe_op_dense(out, DTYPE_FLOAT32, 0, &no);
    if (s != FE_OK) return s;

    /* fe_op_dense: every rank is in [1, FERRITE_MAX_DIMS] */
    const int nd = out->ndim;
    if (nd != (a->ndim > b->ndim ? a->ndim : b->ndim)) return FE_ERR_SHAPE;
    const int lead_a = nd - a->ndim, lead_b = nd - b->ndim;   /* leading pads */
    for (int d = 0; d < nd; d++) {
        const int da = d >= lead_a ? a->shape[d - lead_a] : 1;
        const int db = d >= lead_b ? b->shape[d - lead_b] : 1;
        int r;
        if (da == db)      r = da;
        else if (da == 1)  r = db;
        else if (db == 1)  r = da;
        else return FE_ERR_SHAPE;                  /* e.g. 3 vs 4, 0 vs 2 */
        if (out->shape[d] != r) return FE_ERR_SHAPE;
    }
    if (no == 0) return FE_OK;          /* nothing to read or write */

    const float *pa = (const float *)a->data;
    const float *pb = (const float *)b->data;
    float       *po = (float *)out->data;
    const size_t so = (size_t)no * sizeof(float);
    if (ranges_overlap(po, so, pa, (size_t)na * sizeof(float)) &&
        !(pa == po && na == no)) return FE_ERR_SHAPE;
    if (ranges_overlap(po, so, pb, (size_t)nb * sizeof(float)) &&
        !(pb == po && nb == no)) return FE_ERR_SHAPE;

    /* Effective strides: row-major over the input's own shape, 0 on a
     * missing or singleton axis. no > 0, so no extent is 0 and each running
     * product stays <= the input's element count <= INT_MAX. */
    size_t sa[FERRITE_MAX_DIMS], sb[FERRITE_MAX_DIMS];
    size_t ra = 1, rb = 1;
    for (int d = nd - 1; d >= 0; d--) {
        const int da = d >= lead_a ? a->shape[d - lead_a] : 1;
        const int db = d >= lead_b ? b->shape[d - lead_b] : 1;
        sa[d] = da == 1 ? 0 : ra;
        sb[d] = db == 1 ? 0 : rb;
        ra *= (size_t)da;
        rb *= (size_t)db;
    }

    /* Row by row over the last axis (stride 0 or 1 for each input); the
     * outer axes advance an odometer. */
    const int inner = out->shape[nd - 1];
    const size_t ia = sa[nd - 1], ib = sb[nd - 1];
    int idx[FERRITE_MAX_DIMS] = {0};
    size_t oa = 0, ob = 0;
    for (int base = 0; base < no; base += inner) {
        const float *ra_row = pa + oa, *rb_row = pb + ob;
        float *ro = po + base;
#define ROW(expr) do {                                                  \
            if (ia && ib)                                               \
                for (int j = 0; j < inner; j++) {                       \
                    const float x = ra_row[j], y = rb_row[j];           \
                    ro[j] = (expr);                                     \
                }                                                       \
            else                                                        \
                for (int j = 0; j < inner; j++) {                       \
                    const float x = ra_row[(size_t)j * ia];             \
                    const float y = rb_row[(size_t)j * ib];             \
                    ro[j] = (expr);                                     \
                }                                                       \
        } while (0)
        switch (op) {
            case OP_ADD: ROW(x + y);      break;
            case OP_SUB: ROW(x - y);      break;
            case OP_MUL: ROW(x * y);      break;
            case OP_DIV: ROW(x / y);      break;
            case OP_POW: ROW(powf(x, y)); break;
        }
#undef ROW
        for (int d = nd - 2; d >= 0; d--) {
            oa += sa[d];
            ob += sb[d];
            if (++idx[d] < out->shape[d]) break;
            oa -= sa[d] * (size_t)out->shape[d];
            ob -= sb[d] * (size_t)out->shape[d];
            idx[d] = 0;
        }
    }
    return FE_OK;
}

FeStatus fe_add_broadcast(const FeTensor *a, const FeTensor *b, FeTensor *out) {
    return broadcast_binary(a, b, out, OP_ADD);
}
FeStatus fe_sub_broadcast(const FeTensor *a, const FeTensor *b, FeTensor *out) {
    return broadcast_binary(a, b, out, OP_SUB);
}
FeStatus fe_mul_broadcast(const FeTensor *a, const FeTensor *b, FeTensor *out) {
    return broadcast_binary(a, b, out, OP_MUL);
}
FeStatus fe_div_broadcast(const FeTensor *a, const FeTensor *b, FeTensor *out) {
    return broadcast_binary(a, b, out, OP_DIV);
}
FeStatus fe_pow_broadcast(const FeTensor *a, const FeTensor *b, FeTensor *out) {
    return broadcast_binary(a, b, out, OP_POW);
}

/* in ops/elementwise.c, alongside the tensor-tensor versions */

typedef enum { SOP_ADD, SOP_SUB, SOP_MUL, SOP_DIV } ScalarOp;

static FeStatus scalar_binary(const FeTensor *a, float scalar,
                               FeTensor *out, ScalarOp op) {
    if (!a || !out) return FE_ERR_NULL;
    if (a->ndim != out->ndim) return FE_ERR_SHAPE;
    if (a->ndim < 1 || a->ndim > FERRITE_MAX_DIMS) return FE_ERR_SHAPE;
    for (int i = 0; i < a->ndim; i++) {
        if (a->shape[i] != out->shape[i]) return FE_ERR_SHAPE;
    }
    if (a->dtype != DTYPE_FLOAT32 || out->dtype != DTYPE_FLOAT32)
        return FE_ERR_DTYPE;
    int n;
    FeStatus s = fe_op_dense(a, DTYPE_FLOAT32, 0, &n);
    if (s != FE_OK) return s;
    s = fe_op_dense(out, DTYPE_FLOAT32, 0, NULL);
    if (s != FE_OK) return s;

    const float *pa = (const float *)a->data;
    float       *po = (float *)out->data;

    /* NEW-7: the loops below read a[i] and then write out[i], i ascending
     * (a release build vectorises them, falling back to this order when
     * the buffers may alias). An output that starts after a but inside it
     * overwrote a's elements before they were read, and FE_OK was returned
     * with 16 - k of 16 elements wrong for out = a + k, on every backend.
     * NEW-4's contract and check, before any byte is written: out disjoint
     * from a, or exactly a (in place, which the v2 planner gives NEG), is
     * accepted; any other overlap is FE_ERR_SHAPE, out untouched. The
     * scalar operand is a value, not a buffer. */
    if (n > 0 && partial_overlap(po, pa, (size_t)n * sizeof(float)))
        return FE_ERR_SHAPE;

    switch (op) {
        case SOP_ADD: for (int i = 0; i < n; i++) po[i] = pa[i] + scalar; break;
        case SOP_SUB: for (int i = 0; i < n; i++) po[i] = pa[i] - scalar; break;
        case SOP_MUL: for (int i = 0; i < n; i++) po[i] = pa[i] * scalar; break;
        case SOP_DIV: for (int i = 0; i < n; i++) po[i] = pa[i] / scalar; break;
    }
    return FE_OK;
}

FeStatus fe_add_scalar(const FeTensor *a, float s, FeTensor *out) {
    return scalar_binary(a, s, out, SOP_ADD);
}
FeStatus fe_sub_scalar(const FeTensor *a, float s, FeTensor *out) {
    return scalar_binary(a, s, out, SOP_SUB);
}
FeStatus fe_mul_scalar(const FeTensor *a, float s, FeTensor *out) {
    return scalar_binary(a, s, out, SOP_MUL);
}
FeStatus fe_div_scalar(const FeTensor *a, float s, FeTensor *out) {
    return scalar_binary(a, s, out, SOP_DIV);
}

/* Also worth adding while we're here — negation is just mul by -1,
 * but a dedicated function reads clearer at call sites */
FeStatus fe_neg(const FeTensor *a, FeTensor *out) {
    return scalar_binary(a, -1.0f, out, SOP_MUL);
}