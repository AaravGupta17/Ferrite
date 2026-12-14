// ops/op_check.h — tensor-contract checks shared by the kernels (internal).
//
// A kernel indexes its tensors' data pointers from their shapes, so before
// it reads or writes anything each tensor's metadata must agree with
// itself: the dtype the kernel reads and writes, a shape fe_shape_bytes
// accepts (rank 1..FERRITE_MAX_DIMS, no negative extent, element count and
// row-major strides within int, byte count within size_t), an nbytes that
// covers that shape, and a data pointer whenever there is a byte to touch.
// Each was trusted on its own before: a float32 kernel wrote 4-byte floats
// into an INT8 output, a shape larger than nbytes ran off the buffer, and
// a stride the shape did not account for read past it.
//
// Error codes follow fe_relu, the first kernel hardened this way:
// FE_ERR_NULL for a missing tensor or data pointer, FE_ERR_DTYPE for the
// wrong dtype, FE_ERR_SHAPE for everything else. Neither check writes.
#ifndef FERRITE_OP_CHECK_H
#define FERRITE_OP_CHECK_H

#include "tensor.h"
#include <stdint.h>

/*
 * A dense tensor: dtype `dt`, rank `ndim` (any valid rank when ndim is 0),
 * row-major contiguous, nbytes covering its shape, data non-NULL unless it
 * has no elements. The kernels that walk a flat index use this: a view whose
 * strides are not the row-major ones would be silently reinterpreted.
 * Writes the element count (0 .. INT_MAX) to *numel when given.
 */
static inline FeStatus fe_op_dense(const FeTensor *t, FeDtype dt, int ndim,
                                   int *numel) {
    if (!t) return FE_ERR_NULL;
    if (t->dtype != dt) return FE_ERR_DTYPE;
    if (ndim > 0 && t->ndim != ndim) return FE_ERR_SHAPE;
    size_t bytes;
    if (fe_shape_bytes(dt, t->ndim, t->shape, &bytes) != FE_OK)
        return FE_ERR_SHAPE;
    if (bytes > t->nbytes || !fe_tensor_is_contiguous(t)) return FE_ERR_SHAPE;
    if (bytes && !t->data) return FE_ERR_NULL;
    if (numel) *numel = fe_tensor_numel(t);
    return FE_OK;
}

/*
 * A strided tensor, read and written element by element through its own
 * strides (fe_tensor_get_f32 / fe_tensor_set_f32): dtype, rank and shape as
 * above, strides non-negative, and the farthest element any index can reach,
 * sum((shape[d] - 1) * strides[d]), inside nbytes. Formed in 64 bits and
 * checked, so it cannot wrap; since it then fits nbytes / element size,
 * every partial offset the accessors form fits ptrdiff_t as well.
 */
static inline FeStatus fe_op_strided(const FeTensor *t, FeDtype dt, int ndim,
                                     int *numel) {
    if (!t) return FE_ERR_NULL;
    if (t->dtype != dt) return FE_ERR_DTYPE;
    if (ndim > 0 && t->ndim != ndim) return FE_ERR_SHAPE;
    size_t bytes;
    if (fe_shape_bytes(dt, t->ndim, t->shape, &bytes) != FE_OK)
        return FE_ERR_SHAPE;
    const int n = fe_tensor_numel(t);
    if (n > 0) {
        if (!t->data) return FE_ERR_NULL;
        uint64_t last = 0;
        for (int d = 0; d < t->ndim; d++) {
            if (t->strides[d] < 0) return FE_ERR_SHAPE;
            /* each term < 2^31 * 2^31; the running sum is checked */
            const uint64_t term = (uint64_t)(t->shape[d] - 1) *
                                  (uint64_t)t->strides[d];
            if (term > UINT64_MAX - last) return FE_ERR_SHAPE;
            last += term;
        }
        if (last >= (uint64_t)(t->nbytes / fe_dtype_size(dt)))
            return FE_ERR_SHAPE;
    }
    if (numel) *numel = n;
    return FE_OK;
}

/*
 * C[M,N] = A[M,K] @ B[K,N], all dense float32 rank 2: the one contract the
 * scalar matmul, the public dispatcher and the AVX2 kernel each check, so
 * neither path relies on the other's validation. Writes M, K, N.
 */
static inline FeStatus fe_op_matmul_check(const FeTensor *A, const FeTensor *B,
                                          const FeTensor *C,
                                          int *M, int *K, int *N) {
    if (!A || !B || !C) return FE_ERR_NULL;
    FeStatus s = fe_op_dense(A, DTYPE_FLOAT32, 2, NULL);
    if (s != FE_OK) return s;
    s = fe_op_dense(B, DTYPE_FLOAT32, 2, NULL);
    if (s != FE_OK) return s;
    s = fe_op_dense(C, DTYPE_FLOAT32, 2, NULL);
    if (s != FE_OK) return s;
    if (B->shape[0] != A->shape[1] || C->shape[0] != A->shape[0] ||
        C->shape[1] != B->shape[1]) return FE_ERR_SHAPE;
    *M = A->shape[0]; *K = A->shape[1]; *N = B->shape[1];
    return FE_OK;
}

#endif /* FERRITE_OP_CHECK_H */
