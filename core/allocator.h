// core/allocator.h
#ifndef FERRITE_ALLOCATOR_H
#define FERRITE_ALLOCATOR_H

#include "types.h"
#include "tensor.h"
#include <stddef.h>

/*
 * FeArena — a bump-pointer memory arena.
 *
 * All allocations are O(1). Deallocation is all-or-nothing:
 * call fe_arena_reset() to free everything at once.
 *
 * Two intended uses:
 *   - Weight arena:     allocated at model load, never reset
 *   - Activation arena: reset after every inference call
 *
 * Threading: an arena has no internal synchronisation. One arena must not
 * be used from two threads at once unless the caller serialises access;
 * distinct arenas are independent.
 *
 * Failure atomicity: every allocation function that returns NULL leaves
 * offset, peak and the buffer's contents exactly as they were.
 *
 * The fields are public (tools read and reset `peak`), but code that writes
 * `offset` must keep it <= `size`; an arena whose offset exceeds its size
 * refuses every allocation rather than trusting it.
 */
typedef struct {
    unsigned char *base;    /* start of the buffer          */
    size_t         size;    /* total capacity in bytes       */
    size_t         offset;  /* current bump pointer          */
    size_t         peak;    /* high-water mark (for profiling) */
} FeArena;

/*
 * Initialise an arena backed by a caller-supplied buffer.
 * The arena does NOT own the buffer — caller manages its lifetime.
 * Returns FE_ERR_NULL if a or buffer is NULL or size is 0 (a zero-capacity
 * arena cannot be initialised).
 */
FeStatus fe_arena_init(FeArena *a, void *buffer, size_t size);

/*
 * Allocate `size` bytes aligned to `align` bytes.
 * The returned address itself is a multiple of align, whatever the
 * buffer's own alignment, and [p, p + size) lies inside the buffer.
 * align must be a nonzero power of two; any other value returns NULL.
 * A size of 0 succeeds while the aligned position is within the buffer and
 * returns a pointer that must not be dereferenced (it may be one past the
 * end); it can still advance the offset by the alignment padding.
 * Returns NULL, changing nothing, if a is NULL or zero-initialised, align is
 * invalid, or the request (padding included) exceeds the remaining space.
 */
void *fe_arena_alloc(FeArena *a, size_t size, size_t align);

/*
 * Reset the bump pointer to zero.
 * All previously allocated memory is considered free: every pointer and
 * tensor the arena handed out is invalid from here on, and later
 * allocations reuse the same addresses. The peak is kept. A NULL arena is
 * ignored.
 * Does NOT zero the buffer — callers must not rely on zeroed memory.
 */
void fe_arena_reset(FeArena *a);

/*
 * Allocate a tensor whose buffer comes from the arena.
 * The FeTensor metadata struct itself is also arena-allocated.
 * The tensor must NOT be passed to fe_tensor_free() —
 * its memory is owned by the arena.
 * Returns NULL if fe_shape_bytes rejects (dtype, ndim, shape) — checked
 * before the arena is touched — if a is NULL, or if the arena is exhausted.
 * On failure (NULL) the arena's offset, peak and contents are unchanged.
 */
FeTensor *fe_arena_alloc_tensor(FeArena *a, FeDtype dtype,
                                 int ndim, const int *shape);

/*
 * Allocate only a tensor's metadata from the arena and point it at `data`,
 * which the caller owns and must outlive the tensor. The arena pays for the
 * FeTensor struct and nothing else.
 *
 * This exists so weights can execute in place out of memory-mapped flash
 * instead of being copied into RAM: on an ESP32 a `const` array is
 * XIP/flash-cached and directly readable, and a 1 MB model that cannot fit
 * in 290 KB of DRAM costs only its metadata this way.
 *
 * `data` must be aligned for `dtype` and hold at least the shape's bytes.
 * The tensor is a view (owns_data = false); nothing here ever writes through
 * it, so read-only memory is fine. Returns NULL if a or data is NULL, if
 * fe_shape_bytes rejects the shape (arena untouched), or on exhaustion;
 * on failure the arena's offset, peak and contents are unchanged.
 */
FeTensor *fe_arena_alloc_tensor_view(FeArena *a, FeDtype dtype,
                                      int ndim, const int *shape, void *data);

/* Diagnostic: bytes used and peak usage (0 for a NULL arena). */
size_t fe_arena_used(const FeArena *a);
size_t fe_arena_peak(const FeArena *a);

#endif // FERRITE_ALLOCATOR_H