// core/tensor.c
#include "tensor.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>
#include <limits.h>
#include <stdint.h>

/* Element count of a shape, or -1 if a dimension is negative or the count
 * does not fit in int. A zero extent makes the count 0 whatever the other
 * dimensions are. ndim must already lie in [0, FERRITE_MAX_DIMS]; rank 0
 * gives 1 (the empty product). */
static int shape_numel(int ndim, const int *shape) {
    int has_zero = 0;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] < 0) return -1;
        if (shape[i] == 0) has_zero = 1;
    }
    if (has_zero) return 0;
    int n = 1;
    for (int i = 0; i < ndim; i++) {
        if (n > INT_MAX / shape[i]) return -1;      /* checked before forming */
        n *= shape[i];
    }
    return n;
}

/* True if every row-major stride of a shape with non-negative dimensions
 * fits in int: strides[i] = shape[i+1] * ... * shape[ndim-1]. Not implied
 * by the element count: {0, 65536, 32768} has 0 elements, but its leading
 * stride would be 2^31. */
static bool strides_fit(int ndim, const int *shape) {
    int s = 1;
    for (int i = ndim - 1; i >= 1; i--) {
        if (shape[i] != 0 && s > INT_MAX / shape[i]) return false;
        s *= shape[i];
    }
    return true;
}

FeStatus fe_shape_bytes(FeDtype dtype, int ndim, const int *shape,
                        size_t *nbytes) {
    if (!shape || !nbytes) return FE_ERR_NULL;
    size_t elem = fe_dtype_size(dtype);
    if (elem == 0) return FE_ERR_DTYPE;
    if (ndim < 1 || ndim > FERRITE_MAX_DIMS) return FE_ERR_SHAPE;
    int n = shape_numel(ndim, shape);
    if (n < 0 || !strides_fit(ndim, shape)) return FE_ERR_SHAPE;
    if ((size_t)n > SIZE_MAX / elem) return FE_ERR_SHAPE;  /* 32-bit size_t */
    *nbytes = (size_t)n * elem;
    return FE_OK;
}

/* Compute row-major strides from shape. strides[i] = product(shape[i+1..ndim-1])
 * Only call on a shape fe_shape_bytes accepted: that guarantees
 * 1 <= ndim <= FERRITE_MAX_DIMS and that every product here fits in int. */
static void compute_strides(int ndim, const int *shape, int *strides) {
    strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
}

FeTensor *fe_tensor_alloc(FeDtype dtype, int ndim, const int *shape) {
    /* Validate everything before allocating anything: a rejected shape
     * returns NULL with nothing to free. */
    size_t nbytes;
    if (fe_shape_bytes(dtype, ndim, shape, &nbytes) != FE_OK) return NULL;

    FeTensor *t = calloc(1, sizeof(FeTensor));
    if (!t) return NULL;

    t->dtype = dtype;
    t->ndim  = ndim;
    memcpy(t->shape, shape, (size_t)ndim * sizeof(int));
    compute_strides(ndim, shape, t->strides);
    t->nbytes = nbytes;

    /* A zero-extent tensor is valid, but malloc(0) may return NULL. */
    t->data = malloc(nbytes ? nbytes : 1);
    if (!t->data) { free(t); return NULL; }

    t->owns_data = true;
    return t;
}

FeTensor *fe_tensor_from_data(void *data, FeDtype dtype,
                               int ndim, const int *shape) {
    if (!data) return NULL;
    size_t nbytes;
    if (fe_shape_bytes(dtype, ndim, shape, &nbytes) != FE_OK) return NULL;

    FeTensor *t = calloc(1, sizeof(FeTensor));
    if (!t) return NULL;

    t->data  = data;
    t->dtype = dtype;
    t->ndim  = ndim;
    memcpy(t->shape, shape, (size_t)ndim * sizeof(int));
    compute_strides(ndim, shape, t->strides);
    t->nbytes = nbytes;

    t->owns_data = false;
    return t;
}

void fe_tensor_free(FeTensor *t) {
    if (!t) return;
    if (t->owns_data && t->data) free(t->data);
    free(t);
}

FeTensor *fe_tensor_transpose(const FeTensor *t, int ax0, int ax1) {
    assert(ax0 >= 0 && ax0 < t->ndim);
    assert(ax1 >= 0 && ax1 < t->ndim);

    /* Allocate metadata only — no data copy */
    FeTensor *view = calloc(1, sizeof(FeTensor));
    if (!view) return NULL;

    *view = *t;                     /* copy all fields including data pointer */
    view->owns_data = false;        /* view never owns */

    /* Swap shape and strides for the two axes */
    int tmp_shape   = view->shape  [ax0]; view->shape  [ax0] = view->shape  [ax1]; view->shape  [ax1] = tmp_shape;
    int tmp_stride  = view->strides[ax0]; view->strides[ax0] = view->strides[ax1]; view->strides[ax1] = tmp_stride;

    return view;
}

bool fe_tensor_is_contiguous(const FeTensor *t) {
    if (t->ndim < 0 || t->ndim > FERRITE_MAX_DIMS) return false;
    int expected = 1;
    for (int i = t->ndim - 1; i >= 0; i--) {
        if (t->strides[i] != expected) return false;
        if (i == 0) break;              /* the last product is never used */
        /* A next stride that does not fit in int cannot match any stride. */
        if (t->shape[i] < 0 ||
            (t->shape[i] != 0 && expected > INT_MAX / t->shape[i]))
            return false;
        expected *= t->shape[i];
    }
    return true;
}

int fe_tensor_numel(const FeTensor *t) {
    if (!t || t->ndim < 0 || t->ndim > FERRITE_MAX_DIMS) return -1;
    return shape_numel(t->ndim, t->shape);
}

FeTensor *fe_tensor_contiguous(const FeTensor *t) {
    if (fe_tensor_is_contiguous(t)) {
        /* Already contiguous: return a new owning copy */
        FeTensor *copy = fe_tensor_alloc(t->dtype, t->ndim, t->shape);
        if (!copy) return NULL;
        memcpy(copy->data, t->data, copy->nbytes);   /* the validated size */
        return copy;
    }

    /* Non-contiguous: must copy element by element to repack */
    FeTensor *out = fe_tensor_alloc(t->dtype, t->ndim, t->shape);
    if (!out) return NULL;

    int numel = fe_tensor_numel(t);
    int idx[FERRITE_MAX_DIMS] = {0};

    for (int i = 0; i < numel; i++) {
        /* Compute source offset from multi-dimensional index */
        ptrdiff_t src_off = 0;
        for (int d = 0; d < t->ndim; d++)
            src_off += (ptrdiff_t)idx[d] * t->strides[d];

        /* Destination is always contiguous */
        size_t elem = fe_dtype_size(t->dtype);
        memcpy((char *)out->data + (size_t)i * elem,
               (char *)t->data  + src_off * (ptrdiff_t)elem, elem);

        /* Increment multi-dimensional index */
        for (int d = t->ndim - 1; d >= 0; d--) {
            if (++idx[d] < t->shape[d]) break;
            idx[d] = 0;
        }
    }
    return out;
}

FeTensor *fe_tensor_reshape(const FeTensor *t, int ndim, const int *shape) {
    if (!fe_tensor_is_contiguous(t)) return NULL;  /* must be contiguous */

    /* The new shape must be constructible (rank, signs, int strides) and
     * hold exactly as many elements: an unchecked product could wrap to
     * the old count and describe far more memory than the buffer has. */
    size_t new_bytes;
    if (fe_shape_bytes(t->dtype, ndim, shape, &new_bytes) != FE_OK) return NULL;
    int old_numel = fe_tensor_numel(t);
    if (old_numel < 0 || shape_numel(ndim, shape) != old_numel) return NULL;

    FeTensor *view = calloc(1, sizeof(FeTensor));
    if (!view) return NULL;

    view->data      = t->data;
    view->dtype     = t->dtype;
    view->nbytes    = t->nbytes;
    view->ndim      = ndim;
    view->owns_data = false;
    memcpy(view->shape, shape, (size_t)ndim * sizeof(int));
    compute_strides(ndim, shape, view->strides);
    return view;
}

float fe_tensor_get_f32(const FeTensor *t, const int *idx) {
    assert(t->dtype == DTYPE_FLOAT32);
    ptrdiff_t off = 0;
    for (int d = 0; d < t->ndim; d++) off += (ptrdiff_t)idx[d] * t->strides[d];
    return ((float *)t->data)[off];
}

void fe_tensor_set_f32(FeTensor *t, const int *idx, float val) {
    assert(t->dtype == DTYPE_FLOAT32);
    ptrdiff_t off = 0;
    for (int d = 0; d < t->ndim; d++) off += (ptrdiff_t)idx[d] * t->strides[d];
    ((float *)t->data)[off] = val;
}

/*
 * One side of fe_tensor_copy, checked on its own metadata alone (R-1): a
 * countable shape (rank 0 is one element, as fe_tensor_numel has it; any
 * other rank must pass fe_shape_bytes), a data pointer whenever there is an
 * element, and an nbytes covering every byte the copy will touch. For a
 * contiguous tensor that is exactly numel * element size; for a strided one
 * it is the farthest element any index reaches, sum((shape[d]-1)*strides[d])
 * with non-negative strides, formed in 64 bits and checked so it cannot
 * wrap (the rule fe_op_strided applies in the kernels). On success *numel is
 * the element count and *span the byte extent [data, data + span) touched,
 * 0 when there are no elements. The dtype was checked by the caller.
 */
static FeStatus copy_side(const FeTensor *t, int *numel, size_t *span) {
    const size_t elem = fe_dtype_size(t->dtype);
    size_t bytes;
    if (t->ndim == 0) bytes = elem;
    else if (fe_shape_bytes(t->dtype, t->ndim, t->shape, &bytes) != FE_OK)
        return FE_ERR_SHAPE;
    const int n = (int)(bytes / elem);
    *numel = n;
    *span  = 0;
    if (n == 0) return FE_OK;
    if (!t->data) return FE_ERR_NULL;
    if (fe_tensor_is_contiguous(t)) {
        if (bytes > t->nbytes) return FE_ERR_SHAPE;
        *span = bytes;
        return FE_OK;
    }
    uint64_t last = 0;
    for (int d = 0; d < t->ndim; d++) {
        if (t->strides[d] < 0) return FE_ERR_SHAPE;
        /* each term < 2^31 * 2^31; the running sum is checked */
        const uint64_t term = (uint64_t)(t->shape[d] - 1) *
                              (uint64_t)t->strides[d];
        if (term > UINT64_MAX - last) return FE_ERR_SHAPE;
        last += term;
    }
    if (last >= (uint64_t)(t->nbytes / elem)) return FE_ERR_SHAPE;
    *span = ((size_t)last + 1) * elem;      /* <= nbytes: cannot wrap */
    return FE_OK;
}

static int same_layout(const FeTensor *a, const FeTensor *b) {
    if (a->data != b->data || a->ndim != b->ndim) return 0;
    for (int d = 0; d < a->ndim; d++)
        if (a->shape[d] != b->shape[d] || a->strides[d] != b->strides[d])
            return 0;
    return 1;
}

FeStatus fe_tensor_copy(FeTensor *dst, const FeTensor *src) {
    /*
     * R-1: the contiguous path copied src->nbytes into dst->data, trusting
     * that field on both sides: a source whose nbytes exceeded its shape, or
     * a destination whose buffer (nbytes) was smaller than its shape, was
     * overrun. Neither pointer, nor either data pointer, was checked, and
     * the strided path trusted any stride. Everything is now validated
     * before the first byte moves, and the length copied is the validated
     * element count times the element size, never an nbytes field.
     */
    if (!dst || !src) return FE_ERR_NULL;
    if (dst->dtype != src->dtype || fe_dtype_size(src->dtype) == 0)
        return FE_ERR_DTYPE;
    int n_src, n_dst;
    size_t s_span, d_span;
    FeStatus s = copy_side(src, &n_src, &s_span);
    if (s != FE_OK) return s;
    if ((s = copy_side(dst, &n_dst, &d_span)) != FE_OK) return s;
    if (n_dst != n_src) return FE_ERR_SHAPE;
    if (n_src == 0) return FE_OK;           /* nothing to move */

    if (fe_tensor_is_contiguous(dst) && fe_tensor_is_contiguous(src)) {
        /* Equal counts and dtypes: s_span == d_span. memmove, so buffers
         * that overlap (or coincide) are copied as if through a temporary. */
        if (dst->data != src->data) memmove(dst->data, src->data, s_span);
        return FE_OK;
    }
    /* A strided walk over overlapping memory would read elements it had
     * already overwritten. The one overlap that is harmless is the same
     * view twice; any other is refused. Compared as integers, so unrelated
     * buffers are never compared as pointers. */
    if (same_layout(dst, src)) return FE_OK;
    {
        const uintptr_t a = (uintptr_t)dst->data, b = (uintptr_t)src->data;
        if (a < b + s_span && b < a + d_span) return FE_ERR_SHAPE;
    }
    /* Fall back to element-wise copy for non-contiguous tensors. Element i
     * of the row-major flattening of src goes to element i of the row-major
     * flattening of dst. The shapes may differ (only the counts must match),
     * so each side keeps its own multi-index, advanced over its own shape and
     * turned into an offset with its own strides: a src coordinate is never
     * applied to dst. Both counts are valid, so both ranks are in range. */
    int numel = n_src;
    int sidx[FERRITE_MAX_DIMS] = {0}, didx[FERRITE_MAX_DIMS] = {0};
    size_t elem = fe_dtype_size(src->dtype);

    for (int i = 0; i < numel; i++) {
        ptrdiff_t src_off = 0, dst_off = 0;
        for (int d = 0; d < src->ndim; d++)
            src_off += (ptrdiff_t)sidx[d] * src->strides[d];
        for (int d = 0; d < dst->ndim; d++)
            dst_off += (ptrdiff_t)didx[d] * dst->strides[d];
        memcpy((char *)dst->data + dst_off * (ptrdiff_t)elem,
               (char *)src->data + src_off * (ptrdiff_t)elem, elem);
        for (int d = src->ndim - 1; d >= 0; d--) {
            if (++sidx[d] < src->shape[d]) break;
            sidx[d] = 0;
        }
        for (int d = dst->ndim - 1; d >= 0; d--) {
            if (++didx[d] < dst->shape[d]) break;
            didx[d] = 0;
        }
    }
    return FE_OK;
}

void fe_tensor_print(const FeTensor *t) {
    printf("Tensor[dtype=%d, ndim=%d, shape=(", t->dtype, t->ndim);
    for (int i = 0; i < t->ndim; i++) {
        printf("%d%s", t->shape[i], i < t->ndim - 1 ? ", " : "");
    }
    printf("), strides=(");
    for (int i = 0; i < t->ndim; i++) {
        printf("%d%s", t->strides[i], i < t->ndim - 1 ? ", " : "");
    }
    printf("), contiguous=%s, nbytes=%zu]\n",
           fe_tensor_is_contiguous(t) ? "true" : "false", t->nbytes);
}

FeTensor *fe_tensor_slice(const FeTensor *t, int axis, int start, int len) {
    assert(t && axis >= 0 && axis < t->ndim);
    assert(start >= 0 && len > 0 && len <= t->shape[axis] &&
           start <= t->shape[axis] - len);
    /* The same conditions without assert (NDEBUG builds), checked before
     * anything is formed from them, in a form that cannot overflow. */
    if (!t || t->ndim < 1 || t->ndim > FERRITE_MAX_DIMS ||
        axis < 0 || axis >= t->ndim || start < 0 || len <= 0 ||
        len > t->shape[axis] || start > t->shape[axis] - len)
        return NULL;
    const size_t elem = fe_dtype_size(t->dtype);
    if (elem == 0) return NULL;

    /*
     * R-1B: nbytes is the view's reach, the bytes from its data pointer to
     * the end of its farthest element, (1 + sum((shape[d]-1)*strides[d]))
     * * elem, never more than the parent has left past the slice start. A
     * contiguous slice so reports exactly its logical size (what consumers
     * such as fe_tensor_save and fe_model_run's input copy read nbytes as)
     * and a strided one enough to cover its last element (what
     * fe_tensor_copy checks). R-1 had set it to the parent's remaining
     * bytes, which fe_tensor_save wrote out as the slice's payload.
     *
     * Every term is formed in 64 bits: (shape-1) and strides are both below
     * 2^31, so each product is below 2^62, and the running sum is checked.
     * Negative strides are refused, as fe_tensor_copy refuses them.
     */
    int empty = 0;
    uint64_t last = 0;
    for (int d = 0; d < t->ndim; d++) {
        const int n = d == axis ? len : t->shape[d];
        if (n < 0 || t->strides[d] < 0) return NULL;
        if (n == 0) { empty = 1; continue; }
        const uint64_t term = (uint64_t)(n - 1) * (uint64_t)t->strides[d];
        if (term > UINT64_MAX - last) return NULL;
        last += term;
    }

    FeTensor *view = calloc(1, sizeof(FeTensor));
    if (!view) return NULL;
    *view = *t;                 /* copy all fields, including strides (unchanged) */
    view->owns_data = false;    /* a view never owns memory */
    view->shape[axis] = len;    /* only this axis's shape changes */

    if (empty) {
        /* No element: nothing is reachable, as for a zero-extent tensor
         * from fe_tensor_alloc. The data pointer is left as the parent's
         * rather than advanced past memory it may not have. */
        view->nbytes = 0;
        return view;
    }

    /* Shift the data pointer forward by `start` steps along `axis`, in
     * elements first: the offset must lie inside the parent's nbytes, so
     * it is checked before any byte offset or pointer is formed. */
    const uint64_t off_el = (uint64_t)start * (uint64_t)t->strides[axis];
    if (!t->data || off_el > (uint64_t)(t->nbytes / elem)) {
        free(view);
        return NULL;
    }
    const size_t off = (size_t)off_el * elem;           /* <= nbytes */
    view->data = (char *)t->data + off;

    /* reach = (last + 1) * elem, if size_t holds it; capped at what the
     * parent has left. A reach above the cap (a parent whose nbytes is
     * below its own extent) keeps the cap, so fe_tensor_copy refuses it. */
    const size_t cap = t->nbytes - off;
    if (last >= (uint64_t)(SIZE_MAX / elem)) {
        free(view);
        return NULL;
    }
    const size_t reach = ((size_t)last + 1) * elem;
    view->nbytes = reach < cap ? reach : cap;
    return view;
}

FeTensor *fe_tensor_broadcast_to(const FeTensor *t, int ndim, const int *target_shape) {
    if (!t || !target_shape) return NULL;
    /* can only broadcast to equal or more dims, and no more than fit */
    if (ndim < t->ndim || ndim > FERRITE_MAX_DIMS) return NULL;
    /* no negative extents, and the view's element count must fit in int */
    if (shape_numel(ndim, target_shape) < 0) return NULL;

    FeTensor *view = calloc(1, sizeof(FeTensor));
    if (!view) return NULL;

    *view = *t;
    view->owns_data = false;
    view->ndim = ndim;

    /* Walk both shapes from the trailing dimension backward */
    int diff = ndim - t->ndim;   /* how many leading dims t is missing */

    for (int i = ndim - 1; i >= 0; i--) {
        int t_axis = i - diff;   /* corresponding axis in t, or "doesn't exist" if < 0 */
        int t_size = (t_axis >= 0) ? t->shape[t_axis] : 1;

        view->shape[i] = target_shape[i];

        if (t_size == target_shape[i]) {
            /* Sizes already match — keep t's real stride (or 0 if t_axis doesn't exist) */
            view->strides[i] = (t_axis >= 0) ? t->strides[t_axis] : 0;
        } else if (t_size == 1) {
            /* Broadcast this axis: same memory read repeatedly */
            view->strides[i] = 0;
        } else {
            free(view);
            return NULL;   /* incompatible shapes */
        }
    }

    return view;
}

bool fe_tensor_allclose(const FeTensor *a, const FeTensor *b, float tol) {
    if (a->ndim != b->ndim) return false;
    for (int i = 0; i < a->ndim; i++) {
        if (a->shape[i] != b->shape[i]) return false;
    }
    if (a->dtype != b->dtype || a->dtype != DTYPE_FLOAT32) return false;

    int numel = fe_tensor_numel(a);
    if (numel < 0) return false;
    int idx[FERRITE_MAX_DIMS] = {0};

    for (int i = 0; i < numel; i++) {
        float va = fe_tensor_get_f32(a, idx);
        float vb = fe_tensor_get_f32(b, idx);
        if (fabsf(va - vb) > tol) return false;

        for (int d = a->ndim - 1; d >= 0; d--) {
            if (++idx[d] < a->shape[d]) break;
            idx[d] = 0;
        }
    }
    return true;
}

