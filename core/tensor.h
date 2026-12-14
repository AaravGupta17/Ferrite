// core/tensor.h
#ifndef FERRITE_TENSOR_H
#define FERRITE_TENSOR_H

#include "types.h"
#include <stdbool.h>
#include <math.h>

/*
 * FeTensor — the universal data structure in Ferrite.
 *
 * A tensor is a strided view into a flat memory buffer.
 * The same buffer can be viewed as different shapes (reshape),
 * in different orders (transpose), or as a subset (slice) —
 * all without copying data.
 *
 * Ownership: a tensor with owns_data=true is responsible for
 * freeing its buffer. Views (owns_data=false) never free.
 */
typedef struct {
    void    *data;
    FeDtype  dtype;
    int      ndim;
    int      shape  [FERRITE_MAX_DIMS];
    int      strides[FERRITE_MAX_DIMS];  /* in elements, not bytes */
    size_t   nbytes;
    bool     owns_data;
} FeTensor;

/* --- Shape validation --- */

/*
 * Validate a shape for a tensor constructor and compute its byte size.
 *
 * A shape is valid when:
 *   - 1 <= ndim <= FERRITE_MAX_DIMS (rank 0 is not constructible);
 *   - every dimension is >= 0 (a zero extent is valid and gives 0 bytes);
 *   - the element count and every row-major stride fit in int, the types
 *     FeTensor and fe_tensor_numel use for them;
 *   - the byte count fe_dtype_size(dtype) * element count fits in size_t.
 *
 * Every product is checked before it is formed. Returns FE_OK and writes
 * *nbytes; FE_ERR_NULL if shape or nbytes is NULL; FE_ERR_DTYPE for an
 * unknown dtype; FE_ERR_SHAPE for anything else above. On failure *nbytes
 * is left untouched. Pure: no allocation, no side effects.
 */
FeStatus fe_shape_bytes(FeDtype dtype, int ndim, const int *shape,
                        size_t *nbytes);

/* --- Lifecycle --- */

/*
 * Allocate a new tensor with a freshly malloc'd buffer.
 * strides are computed row-major (C order).
 * Returns NULL if fe_shape_bytes rejects (dtype, ndim, shape), or on
 * allocation failure; nothing is allocated or leaked in either case.
 * A zero-extent shape gives a valid tensor with nbytes == 0.
 */
FeTensor *fe_tensor_alloc(FeDtype dtype, int ndim, const int *shape);

/*
 * Create a non-owning view of an existing buffer.
 * Caller retains ownership of data, which must hold at least nbytes
 * (fe_shape_bytes) bytes; that size cannot be checked here.
 * Returns NULL if data is NULL, if fe_shape_bytes rejects the shape, or on
 * allocation failure.
 */
FeTensor *fe_tensor_from_data(void *data, FeDtype dtype,
                               int ndim, const int *shape);

/*
 * View of t[start : start + len] along `axis` (strides unchanged, not
 * owning). Requires 0 <= axis < t->ndim, len > 0 and start + len <=
 * t->shape[axis] (asserted; NULL in NDEBUG builds).
 *
 * Its nbytes is its reach: the bytes from its data pointer to the end of its
 * farthest element, (1 + sum((shape[d]-1) * strides[d])) * element size,
 * capped at the parent's nbytes left past the slice start. A contiguous
 * slice reports exactly its logical size; a strided one covers its last
 * element. A slice with no elements (another axis of extent 0) has nbytes 0
 * and the parent's data pointer.
 *
 * Returns NULL, with nothing allocated, for a NULL t, invalid boundaries, an
 * unknown dtype, a negative stride or extent, a start offset past the
 * parent's nbytes (or a NULL parent data pointer) on a nonempty slice, a
 * reach that does not fit in size_t, or allocation failure.
 */
FeTensor *fe_tensor_slice(const FeTensor *t, int axis, int start, int len);
/* Stride-0 view of t at target_shape. NULL if the shapes are incompatible,
 * ndim is below t->ndim or above FERRITE_MAX_DIMS, a target extent is
 * negative, or the target element count does not fit in int. */
FeTensor *fe_tensor_broadcast_to(const FeTensor *t, int ndim, const int *target_shape);
bool fe_tensor_allclose(const FeTensor *a, const FeTensor *b, float tol);
/*
 * Free tensor metadata. If owns_data, also frees the buffer.
 */
void fe_tensor_free(FeTensor *t);

/* --- Shape operations (never copy data) --- */

/*
 * Return a new view with axes ax0 and ax1 swapped.
 * No data movement. O(1).
 */
FeTensor *fe_tensor_transpose(const FeTensor *t, int ax0, int ax1);

/*
 * Attempt to reshape. Succeeds only if tensor is contiguous, the new shape
 * passes fe_shape_bytes, and it holds the same number of elements.
 * Returns a new view on success, NULL on failure.
 */
FeTensor *fe_tensor_reshape(const FeTensor *t, int ndim, const int *shape);

/* --- Memory layout queries --- */

/* True if strides match row-major C order with no gaps. */
bool fe_tensor_is_contiguous(const FeTensor *t);

/*
 * Return a contiguous copy. If already contiguous, returns a
 * new owning tensor with copied data. Caller must free.
 */
FeTensor *fe_tensor_contiguous(const FeTensor *t);

/*
 * Total number of elements (1 for a rank-0 tensor). Returns -1 if t is NULL,
 * its rank is outside [0, FERRITE_MAX_DIMS], a dimension is negative, or the
 * count does not fit in int. Tensors from the constructors never give -1;
 * only a hand-built FeTensor can.
 */
int fe_tensor_numel(const FeTensor *t);

/* --- Element access (for testing/debugging only, not hot path) --- */

float   fe_tensor_get_f32(const FeTensor *t, const int *idx);
void    fe_tensor_set_f32(FeTensor *t, const int *idx, float val);

/* --- Utilities --- */
void    fe_tensor_print(const FeTensor *t);  /* debug printing */

/*
 * Copy src's elements into dst, element i of src's row-major order to
 * element i of dst's. The dtypes must be equal (no conversion) and the
 * element counts equal; the shapes may differ (a reshape). Either side may
 * be a strided view.
 *
 * Each side must describe memory it owns: a countable shape (rank 0 is one
 * element), data non-NULL unless it has no elements, and an nbytes covering
 * what the copy touches -- numel * element size for a contiguous tensor,
 * the farthest strided element for a view (non-negative strides only). An
 * nbytes larger than that is allowed and the bytes past it are left alone;
 * exactly numel * element size bytes are written, never an nbytes field.
 *
 * Overlap: two contiguous tensors may overlap or coincide (memmove). With a
 * strided side, only the same view twice is accepted (a no-op); any other
 * overlap is refused.
 *
 * Returns FE_ERR_NULL for a NULL tensor or a NULL data pointer on a tensor
 * with elements, FE_ERR_DTYPE for differing or unknown dtypes, FE_ERR_SHAPE
 * for everything else. Everything is checked before anything is written:
 * on any error neither tensor, nor any byte of either buffer, is changed.
 * Zero elements on both sides is FE_OK and touches nothing.
 */
FeStatus fe_tensor_copy(FeTensor *dst, const FeTensor *src);

#endif // FERRITE_TENSOR_H