/* acousticferrite/firmware/main/weight_arena.h -- size the weight arena from
 * the artifact instead of a constant.
 *
 * WHY. The firmware used to allocate a fixed 112 KB weight arena. That
 * figure was measured on a v1 FEMD, where 99.2% of the weight payloads had
 * to be copied to RAM because they sat at unaligned file offsets. A v2 FEMD
 * pads every payload to 16 bytes, so from a 16-aligned embedded array every
 * weight aliases the flash copy in place and the arena holds only FeTensor
 * headers -- about 1.5 KB on the ESP32 for AcousticLeakNet-Micro. The other
 * ~110 KB was a contiguous heap block that did nothing.
 *
 * HOW. Whether a payload aliases or is copied depends on the address of the
 * artifact at run time (runtime/model_ser.c, femd_parse), so the requirement
 * cannot be read from FEMD metadata without re-implementing the loader.
 * Instead the loader itself measures it:
 *
 *   1. allocate a probe arena of femd_weight_arena_bound() bytes -- a proven
 *      upper bound (below), not a guess;
 *   2. fe_model_load_mem into it. This validates the whole artifact before
 *      anything is sized from it;
 *   3. need = bytes the load used + femd_weight_run_extra() (FP32 shadows
 *      fe_model_run adds for FLOAT16/BFLOAT16 weights; 0 for FP32 models);
 *   4. allocate exactly `need`, load again into it, free the probe.
 *
 * The probe and the final arena are both allocated with the same 64-byte
 * alignment, so the second load lays out byte-for-byte as the first and
 * uses exactly what the first measured. The probe is freed before the
 * caller allocates its activation arena, so the two large blocks are never
 * live together.
 *
 * Only public API is used: fe_model_load_mem, fe_arena_*, and the FeModel
 * tensor registry. Allocation goes through caller-supplied functions so the
 * same code runs on the device (heap_caps) and in the host test
 * (tests/test_weight_arena.c).
 */
#ifndef ACOUSTIC_WEIGHT_ARENA_H
#define ACOUSTIC_WEIGHT_ARENA_H

#include <stddef.h>
#include <stdint.h>
#include "allocator.h"
#include "tensor.h"
#include "model_ser.h"

/* fe_arena_alloc_tensor aligns copied payloads to 64 (core/allocator.c);
 * the arenas here are allocated at this alignment too. */
#define FEMD_WA_DATA_ALIGN 64u

typedef void *(*femd_wa_alloc_fn)(size_t align, size_t size);
typedef void  (*femd_wa_free_fn)(void *p);

/* Per-tensor overhead femd_parse can add beyond bytes that come from the
 * file itself: a scales array (pad < _Alignof(float)), and for a weight one
 * FeTensor header (pad < _Alignof(FeTensor)) plus, when the payload is
 * copied rather than aliased, a data pad < FEMD_WA_DATA_ALIGN. */
static inline size_t femd_wa_per_tensor_overhead(void) {
    return (_Alignof(float) - 1u) + (_Alignof(FeTensor) - 1u) +
           sizeof(FeTensor) + (FEMD_WA_DATA_ALIGN - 1u);
}

/*
 * Upper bound on what fe_model_load_mem can take from a weight arena for a
 * VALID artifact of femd_bytes bytes, whatever its address:
 *
 *   - femd_parse refuses n_tensors > FE_MAX_TENSORS before allocating;
 *   - the only allocations are, per tensor, a scales array and, per weight,
 *     a header (view) or header + payload (copy);
 *   - scale values and copied payloads are read from distinct byte ranges
 *     of the artifact, so together they total at most femd_bytes.
 *
 * Returns 0 if the bound does not fit in size_t.
 */
static inline size_t femd_weight_arena_bound(size_t femd_bytes) {
    const size_t per = femd_wa_per_tensor_overhead();
    const size_t meta = (size_t)FE_MAX_TENSORS * per;
    if (femd_bytes > SIZE_MAX - meta) return 0;
    return femd_bytes + meta;
}

/*
 * Bytes fe_model_run may add to the weight arena after the load: an FP32
 * shadow (fe_ensure_f32_weight -> fe_arena_alloc_tensor) per FLOAT16 or
 * BFLOAT16 weight. Counted for every half-precision weight, which bounds
 * the set the kernels actually shadow. 0 for an all-FP32 model. Returns
 * SIZE_MAX on overflow.
 */
static inline size_t femd_weight_run_extra(const FeModel *m) {
    size_t extra = 0;
    for (int i = 0; i < m->graph.n_tensors; i++) {
        const FeTensorEntry *e = &m->graph.tensors[i];
        if (!e->is_weight || !e->tensor) continue;
        if (e->dtype != DTYPE_FLOAT16 && e->dtype != DTYPE_BFLOAT16) continue;
        const size_t numel = e->tensor->nbytes / 2u;      /* 2-byte elements */
        if (numel > (SIZE_MAX - 4096u) / 4u) return SIZE_MAX;
        const size_t one = (_Alignof(FeTensor) - 1u) + sizeof(FeTensor) +
                           (FEMD_WA_DATA_ALIGN - 1u) + numel * 4u;
        if (extra > SIZE_MAX - one) return SIZE_MAX;
        extra += one;
    }
    return extra;
}

/* What femd_load_exact measured, for the caller to report. */
typedef struct {
    size_t probe_bytes;   /* femd_weight_arena_bound(femd_bytes)        */
    size_t load_bytes;    /* weight-arena bytes the validating load used */
    size_t run_extra;     /* femd_weight_run_extra()                     */
    size_t arena_bytes;   /* final arena size = load_bytes + run_extra   */
} FemdWeightSizing;

/*
 * Load `femd` into a weight arena sized from the artifact. On FE_OK,
 * *weight_arena covers exactly sizing->arena_bytes of memory from
 * alloc_fn (the caller owns it; release with free_fn(weight_arena->base))
 * and *m is loaded from that arena. On any error nothing is left allocated
 * and the status is the loader's own (or FE_ERR_NOMEM for an allocation).
 */
static inline FeStatus femd_load_exact(const void *femd, size_t femd_bytes,
                                       femd_wa_alloc_fn alloc_fn,
                                       femd_wa_free_fn free_fn,
                                       FeArena *weight_arena, FeModel *m,
                                       FemdWeightSizing *sizing) {
    if (!femd || !alloc_fn || !free_fn || !weight_arena || !m || !sizing)
        return FE_ERR_NULL;
    sizing->probe_bytes = femd_weight_arena_bound(femd_bytes);
    sizing->load_bytes = sizing->run_extra = sizing->arena_bytes = 0;
    if (sizing->probe_bytes == 0) return FE_ERR_NOMEM;

    /* 1-2: validating load into the bound-sized probe. */
    void *probe = alloc_fn(FEMD_WA_DATA_ALIGN, sizing->probe_bytes);
    if (!probe) return FE_ERR_NOMEM;
    FeArena pa;
    FeStatus s = fe_arena_init(&pa, probe, sizing->probe_bytes);
    if (s == FE_OK) s = fe_model_load_mem(femd, femd_bytes, &pa, m);
    if (s != FE_OK) { free_fn(probe); return s; }

    /* 3: the measured requirement. */
    sizing->load_bytes = fe_arena_used(&pa);
    sizing->run_extra  = femd_weight_run_extra(m);
    if (sizing->run_extra == SIZE_MAX ||
        sizing->load_bytes > SIZE_MAX - sizing->run_extra) {
        free_fn(probe);
        return FE_ERR_NOMEM;
    }
    size_t need = sizing->load_bytes + sizing->run_extra;
    if (need < FEMD_WA_DATA_ALIGN) need = FEMD_WA_DATA_ALIGN;  /* arena size > 0 */
    sizing->arena_bytes = need;

    /* 4: exact arena, same alignment as the probe, then reload. The probe
     * is still live here so the model is never left without storage. */
    void *buf = alloc_fn(FEMD_WA_DATA_ALIGN, need);
    if (!buf) { free_fn(probe); return FE_ERR_NOMEM; }
    FeArena ea;
    s = fe_arena_init(&ea, buf, need);
    if (s == FE_OK) s = fe_model_load_mem(femd, femd_bytes, &ea, m);
    free_fn(probe);
    if (s != FE_OK) { free_fn(buf); return s; }

    *weight_arena = ea;
    return FE_OK;
}

#endif /* ACOUSTIC_WEIGHT_ARENA_H */
