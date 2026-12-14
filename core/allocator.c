// core/allocator.c
#include "allocator.h"
#include <string.h>
#include <stdio.h>
#include <stdint.h>

FeStatus fe_arena_init(FeArena *a, void *buffer, size_t size) {
    if (!a || !buffer || size == 0) return FE_ERR_NULL;
    a->base   = (unsigned char *)buffer;
    a->size   = size;
    a->offset = 0;
    a->peak   = 0;
    return FE_OK;
}

void *fe_arena_alloc(FeArena *a, size_t size, size_t align) {
    /*
     * Every check runs before the arena is written, so a NULL return leaves
     * offset, peak and the buffer exactly as they were. These used to be
     * asserts, which vanish under NDEBUG: align 3 then returned a misaligned
     * pointer, align 0 masked the address down to 0, and a size
     * near SIZE_MAX wrapped `aligned - base + size` to a small offset that
     * passed the bounds check and moved the bump pointer backwards.
     */
    if (!a || !a->base) return NULL;
    if (align == 0 || (align & (align - 1)) != 0) return NULL;
    if (a->offset > a->size) return NULL;   /* corrupt metadata: no room to trust */

    /*
     * Pad the actual address, not just the offset, so the result is aligned
     * whatever the base's own alignment. Only the low bits matter, so the
     * unsigned sum is exact for them even if it were to wrap; pad < align.
     */
    const size_t mis = (size_t)(((uintptr_t)a->base + a->offset) &
                                (uintptr_t)(align - 1));
    const size_t pad = mis ? align - mis : 0;

    /* Bounds check by subtraction: remaining cannot underflow (offset <= size
     * above), and neither comparison forms a sum that could wrap. */
    const size_t remaining = a->size - a->offset;
    if (pad > remaining || size > remaining - pad) return NULL;

    unsigned char *p = a->base + a->offset + pad;
    a->offset += pad + size;                /* <= a->size, proved above */
    if (a->offset > a->peak) a->peak = a->offset;

    return p;
}

void fe_arena_reset(FeArena *a) {
    if (!a) return;
    a->offset = 0;
    /* peak is intentionally preserved across resets for profiling */
}

FeTensor *fe_arena_alloc_tensor(FeArena *a, FeDtype dtype,
                                 int ndim, const int *shape) {
    /*
     * Validate the shape and compute the buffer size before touching the
     * arena. Shapes reach here straight from the ONNX importer and the FEMD
     * loader, so a hostile or corrupt file could otherwise wrap the byte
     * count (4 dims of 2^20 wrap to 0), overflow an int stride, or pass a
     * rank that indexes past shape[]/strides[]. fe_shape_bytes checks every
     * product before forming it; a zero extent still gives nbytes == 0.
     */
    size_t nbytes;
    if (fe_shape_bytes(dtype, ndim, shape, &nbytes) != FE_OK) return NULL;

    if (!a) return NULL;

    /* Every failure below returns NULL after the header was allocated.
     * Nothing else can have seen the header, so the offset is put back
     * rather than leaving those bytes stranded in a bump arena — and the
     * peak too, so a failed call never shows up as usage. The header was
     * never written, so the arena's bytes are unchanged as well. */
    const size_t start = a->offset, start_peak = a->peak;

    /* Allocate the metadata struct from the arena */
    FeTensor *t = fe_arena_alloc(a, sizeof(FeTensor), _Alignof(FeTensor));
    if (!t) return NULL;

    /* Allocate the data buffer from the same arena */
    void *data = fe_arena_alloc(a, nbytes, 64);  /* 64-byte align for SIMD */
    if (!data) { a->offset = start; a->peak = start_peak; return NULL; }

    /* Initialise the tensor struct in-place */
    t->data      = data;
    t->dtype     = dtype;
    t->ndim      = ndim;
    t->nbytes    = nbytes;
    t->owns_data = false;  /* arena owns everything */

    memcpy(t->shape, shape, (size_t)ndim * sizeof(int));

    /* Compute row-major strides (fe_shape_bytes proved they fit in int) */
    t->strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--) {
        t->strides[i] = t->strides[i + 1] * shape[i + 1];
    }

    return t;
}

FeTensor *fe_arena_alloc_tensor_view(FeArena *a, FeDtype dtype,
                                      int ndim, const int *shape, void *data) {
    if (!data) return NULL;

    /* Same validation as fe_arena_alloc_tensor: the shape still arrives
     * from a file, and a wrapped byte count would promise far more memory
     * than the caller's buffer holds. Checked before the arena is touched,
     * so a rejected shape leaves it unchanged. */
    size_t nbytes;
    if (fe_shape_bytes(dtype, ndim, shape, &nbytes) != FE_OK) return NULL;

    FeTensor *t = fe_arena_alloc(a, sizeof(FeTensor), _Alignof(FeTensor));
    if (!t) return NULL;

    t->data      = data;
    t->dtype     = dtype;
    t->ndim      = ndim;
    t->nbytes    = nbytes;
    t->owns_data = false;   /* the caller's memory; never freed through this */

    memcpy(t->shape, shape, (size_t)ndim * sizeof(int));

    t->strides[ndim - 1] = 1;   /* fits in int: fe_shape_bytes checked it */
    for (int i = ndim - 2; i >= 0; i--)
        t->strides[i] = t->strides[i + 1] * shape[i + 1];

    return t;
}

size_t fe_arena_used(const FeArena *a) { return a ? a->offset : 0; }
size_t fe_arena_peak(const FeArena *a) { return a ? a->peak   : 0; }