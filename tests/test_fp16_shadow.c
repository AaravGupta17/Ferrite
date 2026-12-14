/*
 * tests/test_fp16_shadow.c — NEW-3: lifetime and ownership of the FP32
 * shadow fe_model_run caches for a FLOAT16/BFLOAT16 MATMUL weight.
 *
 * The defect: fe_model_run gave the kernels a by-value copy of the caller's
 * weight arena, so the shadow fe_ensure_f32_weight allocated on the first
 * run lay past the caller's offset. The caller's next fe_arena_alloc handed
 * those bytes out again; writing them changed the cached weights, and the
 * next run returned FE_OK with wrong output (new3_b_reproduction: y = 20
 * instead of 10) or failed outright.
 *
 * The contract under test (runtime/model_ser.h, fe_model_run): a shadow is
 * allocated once from the caller's weight arena, the caller's offset and
 * peak cover it (after a failed run too), and a shadow whose bytes the
 * caller released by moving the offset back is dropped and rebuilt; a run
 * whose half-precision weights were themselves released is refused with
 * FE_ERR_BOUNDS before anything changes.
 *
 * Every check compares values -- the output (pre-filled with NaN), the
 * shadow's bytes against an independent upconversion, the shadow's place
 * inside [base, base + offset) -- never a status alone. Models are v1 FEMD
 * artifacts built here byte by byte and loaded with fe_model_load_mem.
 * Runs on whichever SIMD backend the build selects (printed); the matrix
 * builds it with AVX2 and scalar-only.
 *
 *   test_fp16_shadow [group]   groups: new3b create reuse caller sizes
 *                              nomem invalidate destroy  (default: all)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../core/fp16.h"
#include "../runtime/model_ser.h"
#include "../simd/backend.h"

static int g_cases, g_fail;

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        g_cases++;                                                          \
        if (!(cond)) {                                                      \
            g_fail++;                                                       \
            printf("FAIL %s:%d: ", __func__, __LINE__);                     \
            printf(__VA_ARGS__);                                            \
            printf("\n");                                                   \
        }                                                                   \
    } while (0)

/* ---- artifact builder --------------------------------------------------- */

static size_t put(unsigned char *b, size_t at, const void *p, size_t n) {
    memcpy(b + at, p, n);
    return at + n;
}
static size_t u8(unsigned char *b, size_t at, uint8_t v) { return put(b, at, &v, 1); }
static size_t u32(unsigned char *b, size_t at, uint32_t v) {
    unsigned char x[4];
    for (int i = 0; i < 4; i++) x[i] = (unsigned char)(v >> (8 * i));
    return put(b, at, x, 4);
}
static size_t u64(unsigned char *b, size_t at, uint64_t v) {
    unsigned char x[8];
    for (int i = 0; i < 8; i++) x[i] = (unsigned char)(v >> (8 * i));
    return put(b, at, x, 8);
}

static uint16_t to_half(FeDtype dt, float v) {
    return dt == DTYPE_FLOAT16 ? fe_f32_to_fp16(v) : fe_f32_to_bf16(v);
}
static float from_half(FeDtype dt, uint16_t h) {
    return dt == DTYPE_FLOAT16 ? fe_fp16_to_f32(h) : fe_bf16_to_f32(h);
}

/* Activation tensor [1,4] entry (not a weight, no scales). */
static size_t act14(unsigned char *b, size_t at) {
    at = u8(b, at, 0); at = u8(b, at, DTYPE_FLOAT32); at = u8(b, at, 2);
    at = u32(b, at, 1); at = u32(b, at, 4);
    at = u32(b, at, 0); return u32(b, at, 0);
}
/* Half-precision weight [4,4] entry with its 32 payload bytes. */
static size_t half44(unsigned char *b, size_t at, FeDtype dt, const float *w) {
    at = u8(b, at, 1); at = u8(b, at, (uint8_t)dt); at = u8(b, at, 2);
    at = u32(b, at, 4); at = u32(b, at, 4);
    at = u32(b, at, 0); at = u32(b, at, 0);
    at = u64(b, at, 32);
    for (int i = 0; i < 16; i++) {
        const uint16_t h = to_half(dt, w[i]);
        at = u8(b, at, (uint8_t)(h & 0xFF)); at = u8(b, at, (uint8_t)(h >> 8));
    }
    return at;
}
static size_t matmul_node(unsigned char *b, size_t at, uint32_t x, uint32_t w, uint32_t y) {
    at = u8(b, at, FE_OP_MATMUL); at = u8(b, at, 2); at = u8(b, at, 1);
    at = u32(b, at, x); at = u32(b, at, w); return u32(b, at, y);
}

/* One node: y[1,4] = x[1,4] MATMUL W[4,4]. t0 x, t1 W, t2 y (y at 0). */
static size_t femd1(unsigned char *b, FeDtype dt, const float *w) {
    size_t at = put(b, 0, "FEMD", 4);
    at = u32(b, at, 1); at = u32(b, at, 3); at = u32(b, at, 1);
    at = u32(b, at, 0); at = u32(b, at, 2);
    at = u8(b, at, 2); at = u32(b, at, 1); at = u32(b, at, 4);
    at = act14(b, at); at = half44(b, at, dt, w); at = act14(b, at);
    at = matmul_node(b, at, 0, 1, 2);
    at = u64(b, at, 16); at = u32(b, at, 1);
    at = u32(b, at, 2); at = u32(b, at, 0); at = u32(b, at, 0); at = u32(b, at, 16);
    at = u64(b, at, UINT64_MAX); at = u64(b, at, UINT64_MAX); return u64(b, at, 0);
}

/* Two nodes: h = x MATMUL W1, y = h MATMUL W2.
 * t0 x, t1 W1, t2 h (at 0), t3 W2, t4 y (at 16). */
static size_t femd2(unsigned char *b, FeDtype dt, const float *w1, const float *w2) {
    size_t at = put(b, 0, "FEMD", 4);
    at = u32(b, at, 1); at = u32(b, at, 5); at = u32(b, at, 2);
    at = u32(b, at, 0); at = u32(b, at, 4);
    at = u8(b, at, 2); at = u32(b, at, 1); at = u32(b, at, 4);
    at = act14(b, at); at = half44(b, at, dt, w1); at = act14(b, at);
    at = half44(b, at, dt, w2); at = act14(b, at);
    at = matmul_node(b, at, 0, 1, 2);
    at = matmul_node(b, at, 2, 3, 4);
    at = u64(b, at, 32); at = u32(b, at, 2);
    at = u32(b, at, 2); at = u32(b, at, 0); at = u32(b, at, 1); at = u32(b, at, 16);
    at = u32(b, at, 4); at = u32(b, at, 1); at = u32(b, at, 1); at = u32(b, at, 16);
    at = u64(b, at, UINT64_MAX); at = u64(b, at, UINT64_MAX); at = u64(b, at, 0);
    at = u64(b, at, UINT64_MAX); return u64(b, at, 16);
}

/* ---- fixtures ----------------------------------------------------------- */

#define WBUF 16384
static unsigned char g_art[2048] __attribute__((aligned(64)));
static unsigned char g_wbuf[WBUF] __attribute__((aligned(64)));
static unsigned char g_abuf[4096] __attribute__((aligned(64)));
static FeModel g_m;
static size_t g_art_n;

static const float X[4] = {1, 2, 3, 4};
static const float W_ONES[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static float W_A[16], W_B[16];

static void init_weights(void) {
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            W_A[i * 4 + j] = 0.5f * (float)(i + 1) + (float)j;          /* exact in FP16/BF16 */
            W_B[i * 4 + j] = i == j ? (float)(j + 1) : (i + j == 3 ? 0.25f : 0.0f);
        }
}

/* y = v MATMUL W with W as stored (the half value upconverted). */
static void ref_matmul(FeDtype dt, const float *v, const float *w, float *y) {
    for (int j = 0; j < 4; j++) {
        float acc = 0;
        for (int i = 0; i < 4; i++) acc += v[i] * from_half(dt, to_half(dt, w[i * 4 + j]));
        y[j] = acc;
    }
}

static FeStatus run(FeArena *wa, float y[4]) {
    FeArena aa;
    fe_arena_init(&aa, g_abuf, sizeof g_abuf);
    const int s14[] = {1, 4};
    FeTensor *x = fe_tensor_alloc(DTYPE_FLOAT32, 2, s14);
    FeTensor *o = fe_tensor_alloc(DTYPE_FLOAT32, 2, s14);
    if (!x || !o) { printf("host alloc failed\n"); exit(2); }
    memcpy(x->data, X, 16);
    for (int i = 0; i < 4; i++) ((float *)o->data)[i] = NAN;
    const FeStatus s = fe_model_run(&g_m, wa, &aa, x, o);
    memcpy(y, o->data, 16);
    fe_tensor_free(x);
    fe_tensor_free(o);
    return s;
}

static int same4(const float *a, const float *b) {
    for (int i = 0; i < 4; i++) if (!(a[i] == b[i])) return 0;
    return 1;
}

/* [p, p + n) inside [base, base + offset). */
static int live(const FeArena *wa, const void *p, size_t n) {
    const uintptr_t b = (uintptr_t)wa->base, q = (uintptr_t)p;
    return p && q >= b && q - b <= wa->offset && n <= wa->offset - (q - b);
}
static int overlap(const void *a, size_t an, const void *b, size_t bn) {
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x < y + bn && y < x + an;
}

/* The cached shadow of weight tensor `t`: present, FP32 [4,4], header and
 * data inside the caller's live region, and its 16 values exactly the
 * upconversion of `w` as stored. */
static int shadow_ok(const FeArena *wa, int t, FeDtype dt, const float *w, const char *when) {
    const FeTensor *sh = g_m.graph.tensors[t].shadow;
    if (!sh) { printf("  [%s] t%d: no shadow cached\n", when, t); return 0; }
    if (!live(wa, sh, sizeof *sh)) {
        printf("  [%s] t%d: shadow header @+%td outside live [0,%zu)\n", when, t,
               (const unsigned char *)sh - wa->base, wa->offset);
        return 0;
    }
    if (sh->dtype != DTYPE_FLOAT32 || sh->ndim != 2 || sh->shape[0] != 4 || sh->shape[1] != 4 ||
        sh->nbytes != 64) {
        printf("  [%s] t%d: shadow header fields wrong\n", when, t);
        return 0;
    }
    if (!live(wa, sh->data, 64)) {
        printf("  [%s] t%d: shadow data outside live [0,%zu)\n", when, t, wa->offset);
        return 0;
    }
    for (int i = 0; i < 16; i++) {
        const float want = from_half(dt, to_half(dt, w[i]));
        if (memcmp(&((const float *)sh->data)[i], &want, 4) != 0) {
            printf("  [%s] t%d: shadow[%d] = %g, want %g\n", when, t, i,
                   (double)((const float *)sh->data)[i], (double)want);
            return 0;
        }
    }
    return 1;
}

static FeStatus load1(FeArena *wa, size_t size, FeDtype dt, const float *w) {
    memset(g_wbuf, 0xEE, sizeof g_wbuf);
    fe_arena_init(wa, g_wbuf, size);
    g_art_n = femd1(g_art, dt, w);
    return fe_model_load_mem(g_art, g_art_n, wa, &g_m);
}
static FeStatus load2(FeArena *wa, size_t size, FeDtype dt, const float *w1, const float *w2) {
    memset(g_wbuf, 0xEE, sizeof g_wbuf);
    fe_arena_init(wa, g_wbuf, size);
    g_art_n = femd2(g_art, dt, w1, w2);
    return fe_model_load_mem(g_art, g_art_n, wa, &g_m);
}

static const char *dname(FeDtype dt) { return dt == DTYPE_FLOAT16 ? "fp16" : "bf16"; }

/* ---- 1. the NEW-3(b) reproduction (primary regression) ------------------ */

/* Exactly harness/day2c/new3_probe2 `split`: after run 1 the caller takes
 * one allocation up to the shadow data's old address and a second of 64
 * bytes, fills the second with 2.0f, and runs again. Before the fix the
 * second allocation was the cached shadow's data and run 2 returned FE_OK
 * with y = 20 instead of 10. */
static void case_new3b(FeDtype dt) {
    FeArena wa;
    CHECK(load1(&wa, WBUF, dt, W_ONES) == FE_OK, "%s load", dname(dt));
    float y[4], want[4] = {10, 10, 10, 10};
    CHECK(run(&wa, y) == FE_OK && same4(y, want), "%s run 1 y=[%g %g %g %g]", dname(dt), y[0], y[1], y[2], y[3]);
    const FeTensor *sh = g_m.graph.tensors[1].shadow;
    CHECK(shadow_ok(&wa, 1, dt, W_ONES, "after run 1"), "%s shadow after run 1", dname(dt));
    if (!sh) return;
    const size_t old_data = (size_t)((const unsigned char *)sh->data - g_wbuf);
    const size_t a_len = old_data > wa.offset ? old_data - wa.offset : 16;
    unsigned char *a = fe_arena_alloc(&wa, a_len, 16);
    float *b = fe_arena_alloc(&wa, 64, 16);
    CHECK(a && b, "%s caller allocations", dname(dt));
    if (!a || !b) return;
    CHECK(!overlap(a, a_len, sh, sizeof *sh) && !overlap(a, a_len, sh->data, 64) &&
          !overlap(b, 64, sh, sizeof *sh) && !overlap(b, 64, sh->data, 64),
          "%s caller allocation overlaps the cached shadow (A @+%td, B @+%td, shadow @+%td/+%zu)",
          dname(dt), a - g_wbuf, (unsigned char *)b - g_wbuf, (const unsigned char *)sh - g_wbuf, old_data);
    for (int i = 0; i < 16; i++) b[i] = 2.0f;
    CHECK(shadow_ok(&wa, 1, dt, W_ONES, "after caller writes"), "%s shadow after caller writes", dname(dt));
    const FeStatus s = run(&wa, y);
    CHECK(s == FE_OK && same4(y, want), "%s run 2 status %d y=[%g %g %g %g], want 10 each",
          dname(dt), (int)s, y[0], y[1], y[2], y[3]);
    CHECK(g_m.graph.tensors[1].shadow == sh, "%s run 2 rebuilt the shadow", dname(dt));
}

/* ---- 2. first run creates, 3. second run reuses --------------------------- */

static void case_create_reuse(FeDtype dt, int reuse) {
    FeArena wa;
    CHECK(load1(&wa, WBUF, dt, W_A) == FE_OK, "%s load", dname(dt));
    const size_t off_load = wa.offset;
    CHECK(g_m.graph.tensors[1].shadow == NULL, "%s shadow before any run", dname(dt));
    float y[4], want[4];
    ref_matmul(dt, X, W_A, want);
    CHECK(run(&wa, y) == FE_OK && same4(y, want), "%s run 1 y=[%g %g %g %g] want [%g %g %g %g]", dname(dt),
          y[0], y[1], y[2], y[3], want[0], want[1], want[2], want[3]);
    CHECK(shadow_ok(&wa, 1, dt, W_A, "run 1"), "%s shadow after run 1", dname(dt));
    const FeTensor *sh = g_m.graph.tensors[1].shadow;
    /* The offset advanced by exactly the shadow's footprint: header + data
     * (alignment padding at most 63 bytes before the 64-aligned data). */
    const size_t grew = wa.offset - off_load;
    CHECK(grew >= sizeof(FeTensor) + 64 && grew <= sizeof(FeTensor) + 64 + 63 + _Alignof(FeTensor),
          "%s offset grew by %zu", dname(dt), grew);
    CHECK(wa.peak >= wa.offset, "%s peak %zu < offset %zu", dname(dt), wa.peak, wa.offset);
    if (!reuse) return;
    const size_t off1 = wa.offset;
    unsigned char snap[64];
    if (sh) memcpy(snap, sh->data, 64);
    for (int r = 0; r < 5; r++) {
        float y2[4];
        CHECK(run(&wa, y2) == FE_OK && memcmp(y2, y, 16) == 0, "%s run %d not bit-identical", dname(dt), r + 2);
        CHECK(g_m.graph.tensors[1].shadow == sh, "%s run %d replaced the shadow", dname(dt), r + 2);
        CHECK(wa.offset == off1, "%s run %d moved the offset %zu -> %zu", dname(dt), r + 2, off1, wa.offset);
        CHECK(sh && memcmp(snap, sh->data, 64) == 0, "%s run %d changed shadow bytes", dname(dt), r + 2);
    }
}

/* ---- 4. repeated caller allocations ------------------------------------- */

static void case_caller_repeated(FeDtype dt) {
    FeArena wa;
    CHECK(load1(&wa, WBUF, dt, W_A) == FE_OK, "%s load", dname(dt));
    float y[4], want[4];
    ref_matmul(dt, X, W_A, want);
    CHECK(run(&wa, y) == FE_OK && same4(y, want), "%s run 1", dname(dt));
    const FeTensor *sh = g_m.graph.tensors[1].shadow;
    for (int k = 0; k < 24; k++) {
        const size_t n = (size_t)(16 + 24 * k);
        unsigned char *p = fe_arena_alloc(&wa, n, 16);
        CHECK(p != NULL, "%s alloc %d", dname(dt), k);
        if (!p) return;
        CHECK(!overlap(p, n, sh, sizeof *sh) && (!sh || !overlap(p, n, sh->data, 64)),
              "%s alloc %d [%td,+%zu) overlaps the shadow", dname(dt), k, p - g_wbuf, n);
        memset(p, 0x40 + k, n);   /* plausible float bytes */
        const FeStatus s = run(&wa, y);
        CHECK(s == FE_OK && same4(y, want), "%s after alloc %d: status %d y=[%g %g %g %g]", dname(dt), k,
              (int)s, y[0], y[1], y[2], y[3]);
        CHECK(shadow_ok(&wa, 1, dt, W_A, "repeated"), "%s shadow after alloc %d", dname(dt), k);
        CHECK(g_m.graph.tensors[1].shadow == sh, "%s shadow replaced after alloc %d", dname(dt), k);
    }
}

/* ---- 5. caller allocation sizes and alignments --------------------------- */

static void case_sizes(FeDtype dt) {
    static const size_t sizes[] = {1, 3, 8, 16, 63, 64, 95, 96, 97, 160, 255, 511};
    static const size_t aligns[] = {1, 2, 4, 8, 16, 32, 64, 128, 256};
    float want[4];
    ref_matmul(dt, X, W_B, want);
    for (size_t si = 0; si < sizeof sizes / sizeof *sizes; si++)
        for (size_t ai = 0; ai < sizeof aligns / sizeof *aligns; ai++) {
            FeArena wa;
            float y[4];
            if (load1(&wa, WBUF, dt, W_B) != FE_OK || run(&wa, y) != FE_OK) {
                CHECK(0, "%s setup size %zu align %zu", dname(dt), sizes[si], aligns[ai]);
                continue;
            }
            const FeTensor *sh = g_m.graph.tensors[1].shadow;
            /* Two allocations of this size: the first may land right at the
             * offset, the second right after it. */
            for (int rep = 0; rep < 2; rep++) {
                unsigned char *p = fe_arena_alloc(&wa, sizes[si], aligns[ai]);
                CHECK(p && ((uintptr_t)p % aligns[ai]) == 0, "%s size %zu align %zu rep %d", dname(dt),
                      sizes[si], aligns[ai], rep);
                if (!p) break;
                CHECK(!overlap(p, sizes[si], sh, sizeof *sh) && !overlap(p, sizes[si], sh->data, 64),
                      "%s size %zu align %zu overlaps the shadow", dname(dt), sizes[si], aligns[ai]);
                memset(p, 0xFF, sizes[si]);   /* NaN bytes */
            }
            const FeStatus s = run(&wa, y);
            CHECK(s == FE_OK && same4(y, want), "%s size %zu align %zu: status %d y=[%g %g %g %g]", dname(dt),
                  sizes[si], aligns[ai], (int)s, y[0], y[1], y[2], y[3]);
            CHECK(shadow_ok(&wa, 1, dt, W_B, "sizes"), "%s size %zu align %zu shadow", dname(dt), sizes[si],
                  aligns[ai]);
        }
}

/* ---- 6. allocation failure during shadow creation ------------------------ */

static int region_is(const unsigned char *p, size_t n, unsigned char v) {
    for (size_t i = 0; i < n; i++) if (p[i] != v) return 0;
    return 1;
}

static void case_nomem(FeDtype dt) {
    FeArena wa;
    float y[4], want1[4], h[4], want2[4];
    ref_matmul(dt, X, W_A, want1);

    /* (a) one weight, no room for its shadow: refused, nothing changes. */
    CHECK(load1(&wa, WBUF, dt, W_A) == FE_OK, "%s probe load", dname(dt));
    const size_t L = wa.offset;
    CHECK(load1(&wa, L + 100, dt, W_A) == FE_OK && wa.offset == L, "%s tight load", dname(dt));
    const size_t pk = wa.peak;
    for (int r = 0; r < 3; r++) {
        const FeStatus s = run(&wa, y);
        CHECK(s == FE_ERR_NOMEM, "%s tight run %d status %d, want FE_ERR_NOMEM", dname(dt), r, (int)s);
        CHECK(g_m.graph.tensors[1].shadow == NULL, "%s tight run %d cached a shadow", dname(dt), r);
        CHECK(wa.offset == L && wa.peak == pk, "%s tight run %d offset %zu peak %zu (want %zu %zu)", dname(dt),
              r, wa.offset, wa.peak, L, pk);
        CHECK(region_is(g_wbuf + L, WBUF - L, 0xEE), "%s tight run %d wrote past the offset", dname(dt), r);
    }
    wa.size = WBUF;   /* the caller grows the arena (public field) */
    CHECK(run(&wa, y) == FE_OK && same4(y, want1), "%s run after growing", dname(dt));
    CHECK(shadow_ok(&wa, 1, dt, W_A, "after grow"), "%s shadow after growing", dname(dt));

    /* (b) two weights; W1's shadow fits, W2's does not. The run fails at
     * node 2 with W1's shadow cached -- and counted in the caller's offset. */
    ref_matmul(dt, X, W_A, h);
    ref_matmul(dt, h, W_B, want2);
    CHECK(load2(&wa, WBUF, dt, W_A, W_B) == FE_OK, "%s probe load2", dname(dt));
    CHECK(run(&wa, y) == FE_OK && same4(y, want2), "%s probe run2 y=[%g %g %g %g]", dname(dt), y[0], y[1],
          y[2], y[3]);
    const FeTensor *s1 = g_m.graph.tensors[1].shadow, *s3 = g_m.graph.tensors[3].shadow;
    if (!s1 || !s3) { CHECK(0, "%s probe shadows", dname(dt)); return; }
    const size_t end1 = (size_t)((const unsigned char *)s1->data - g_wbuf) + 64;
    const size_t end3 = (size_t)((const unsigned char *)s3->data - g_wbuf) + 64;
    const size_t mid = end1 + (end3 - end1) / 2;
    CHECK(load2(&wa, mid, dt, W_A, W_B) == FE_OK, "%s mid load2", dname(dt));
    const size_t L2 = wa.offset;
    for (int r = 0; r < 3; r++) {
        const FeStatus s = run(&wa, y);
        CHECK(s == FE_ERR_NOMEM, "%s partial run %d status %d", dname(dt), r, (int)s);
        CHECK(shadow_ok(&wa, 1, dt, W_A, "partial"), "%s partial run %d: W1 shadow not owned", dname(dt), r);
        CHECK(g_m.graph.tensors[3].shadow == NULL, "%s partial run %d: W2 shadow cached", dname(dt), r);
        CHECK(wa.offset == end1, "%s partial run %d offset %zu, want %zu (load %zu)", dname(dt), r,
              wa.offset, end1, L2);
        CHECK(wa.peak == wa.offset, "%s partial run %d peak %zu offset %zu", dname(dt), r, wa.peak, wa.offset);
    }
    /* The caller takes the rest of the arena and fills it; W1 survives. */
    const FeTensor *k1 = g_m.graph.tensors[1].shadow;
    const size_t rest = wa.size - wa.offset;
    unsigned char *p = fe_arena_alloc(&wa, rest, 1);
    CHECK(p != NULL && (!k1 || !overlap(p, rest, k1->data, 64)), "%s rest alloc", dname(dt));
    if (p) memset(p, 0x3F, rest);
    CHECK(shadow_ok(&wa, 1, dt, W_A, "rest filled"), "%s W1 shadow after caller fill", dname(dt));
    wa.size = WBUF;
    const FeStatus s = run(&wa, y);
    CHECK(s == FE_OK && same4(y, want2), "%s run after growing: status %d y=[%g %g %g %g]", dname(dt), (int)s,
          y[0], y[1], y[2], y[3]);
    CHECK(g_m.graph.tensors[1].shadow == k1, "%s W1 shadow rebuilt", dname(dt));
    CHECK(shadow_ok(&wa, 1, dt, W_A, "final") && shadow_ok(&wa, 3, dt, W_B, "final"), "%s final shadows",
          dname(dt));
}

/* ---- 7/8. invalidation: released shadow refused; reload; repeated runs --- */

static unsigned char g_snap[WBUF];

/* A run refused for released storage: FE_ERR_BOUNDS, and the weight arena's
 * bytes, offset and peak and the model's cache exactly as they were. */
static void expect_refused(FeArena *wa, FeDtype dt, const char *what) {
    float y[4];
    memcpy(g_snap, g_wbuf, WBUF);
    const size_t off = wa->offset, pk = wa->peak;
    const FeTensor *sh = g_m.graph.tensors[1].shadow;
    const FeStatus s = run(wa, y);
    CHECK(s == FE_ERR_BOUNDS, "%s %s: status %d, want FE_ERR_BOUNDS", dname(dt), what, (int)s);
    CHECK(memcmp(g_snap, g_wbuf, WBUF) == 0, "%s %s: refused run wrote the weight arena", dname(dt), what);
    CHECK(wa->offset == off && wa->peak == pk, "%s %s: refused run moved offset/peak", dname(dt), what);
    CHECK(g_m.graph.tensors[1].shadow == sh, "%s %s: refused run changed the cache", dname(dt), what);
}

static void case_invalidate(FeDtype dt) {
    FeArena wa;
    float y[4], want[4];
    ref_matmul(dt, X, W_A, want);

    /* (a) offset restored to the post-load mark: the shadow's header and
     * data are released while the weights are still held. */
    CHECK(load1(&wa, WBUF, dt, W_A) == FE_OK, "%s load", dname(dt));
    const size_t L = wa.offset;
    CHECK(run(&wa, y) == FE_OK && same4(y, want), "%s run 1", dname(dt));
    const size_t F = wa.offset;
    wa.offset = L;
    expect_refused(&wa, dt, "shadow released");

    /* (b) offset restored to the shadow's data: header still held, data
     * released. The data must not be trusted on the header's account. */
    CHECK(load1(&wa, WBUF, dt, W_A) == FE_OK, "%s load (b)", dname(dt));
    CHECK(run(&wa, y) == FE_OK && same4(y, want), "%s run 1 (b)", dname(dt));
    const FeTensor *old = g_m.graph.tensors[1].shadow;
    if (!old) return;
    wa.offset = (size_t)((const unsigned char *)old->data - g_wbuf);
    expect_refused(&wa, dt, "shadow data released");

    /* Invalidation is a reload: the model starts with no shadow, the first
     * run builds one at the same place for the same cost, and repeated runs
     * are bit-identical and allocate nothing more. */
    wa.offset = 0;
    g_art_n = femd1(g_art, dt, W_A);
    CHECK(fe_model_load_mem(g_art, g_art_n, &wa, &g_m) == FE_OK && wa.offset == L, "%s reload", dname(dt));
    CHECK(g_m.graph.tensors[1].shadow == NULL, "%s reloaded model has a shadow", dname(dt));
    CHECK(run(&wa, y) == FE_OK && same4(y, want) && wa.offset == F, "%s run after reload offset %zu want %zu",
          dname(dt), wa.offset, F);
    const FeTensor *nw = g_m.graph.tensors[1].shadow;
    CHECK(shadow_ok(&wa, 1, dt, W_A, "reloaded"), "%s shadow after reload", dname(dt));
    for (int r = 0; r < 4; r++) {
        float y2[4];
        CHECK(run(&wa, y2) == FE_OK && memcmp(y2, y, 16) == 0, "%s repeat %d after reload", dname(dt), r);
        CHECK(g_m.graph.tensors[1].shadow == nw && wa.offset == F, "%s repeat %d changed cache/offset",
              dname(dt), r);
    }
}

/* ---- 7. model destruction: weight arena reset, reload ------------------- */

static void case_destroy(FeDtype dt) {
    FeArena wa;
    float y[4], want[4];
    ref_matmul(dt, X, W_A, want);
    CHECK(load1(&wa, WBUF, dt, W_A) == FE_OK, "%s load", dname(dt));
    const size_t L = wa.offset;
    CHECK(run(&wa, y) == FE_OK && same4(y, want), "%s run 1", dname(dt));
    const size_t F = wa.offset;

    fe_arena_reset(&wa);                    /* the model's storage is released */
    expect_refused(&wa, dt, "arena reset");

    /* Weights still held, only the shadow past the offset: also refused
     * (this is the case where the half-weight check alone would pass). */
    CHECK(load1(&wa, WBUF, dt, W_A) == FE_OK && run(&wa, y) == FE_OK, "%s load/run (shadow only)", dname(dt));
    wa.offset = L + 8;
    expect_refused(&wa, dt, "shadow header partly released");

    /* No shadow yet, the weights' own storage released: refused on the
     * weights alone (otherwise the first run would build the shadow at
     * offset 0, over the weight's FeTensor header). Mutation S06. */
    CHECK(load1(&wa, WBUF, dt, W_A) == FE_OK && g_m.graph.tensors[1].shadow == NULL, "%s load (no run)",
          dname(dt));
    fe_arena_reset(&wa);
    expect_refused(&wa, dt, "weights released before first run");
    CHECK(g_m.graph.tensors[1].shadow == NULL, "%s refused run cached a shadow", dname(dt));
    wa.offset = 0;

    /* Reload into the same arena: same footprint as the first time, so
     * nothing of the first model or its shadow is left behind. */
    g_art_n = femd1(g_art, dt, W_A);
    CHECK(fe_model_load_mem(g_art, g_art_n, &wa, &g_m) == FE_OK && wa.offset == L, "%s reload offset %zu want %zu",
          dname(dt), wa.offset, L);
    CHECK(g_m.graph.tensors[1].shadow == NULL, "%s reloaded model has a shadow", dname(dt));
    CHECK(run(&wa, y) == FE_OK && same4(y, want) && wa.offset == F, "%s run after reload: offset %zu want %zu",
          dname(dt), wa.offset, F);
    CHECK(shadow_ok(&wa, 1, dt, W_A, "reloaded"), "%s shadow after reload", dname(dt));
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_weights();
    const FeSimdBackend be = fe_simd_backend();
    printf("test_fp16_shadow: backend %s\n", be == FE_SIMD_AVX2 ? "AVX2" : be == FE_SIMD_SCALAR ? "scalar" : "other");
    const char *grp = argc > 1 ? argv[1] : "all";
    const int all = !strcmp(grp, "all");
    static const FeDtype dts[] = {DTYPE_FLOAT16, DTYPE_BFLOAT16};
    for (int d = 0; d < 2; d++) {
        const FeDtype dt = dts[d];
        if (all || !strcmp(grp, "new3b"))      case_new3b(dt);
        if (all || !strcmp(grp, "create"))     case_create_reuse(dt, 0);
        if (all || !strcmp(grp, "reuse"))      case_create_reuse(dt, 1);
        if (all || !strcmp(grp, "caller"))     case_caller_repeated(dt);
        if (all || !strcmp(grp, "sizes"))      case_sizes(dt);
        if (all || !strcmp(grp, "nomem"))      case_nomem(dt);
        if (all || !strcmp(grp, "invalidate")) case_invalidate(dt);
        if (all || !strcmp(grp, "destroy"))    case_destroy(dt);
    }
    if (g_cases == 0) { printf("FAIL: unknown group '%s'\n", grp); return 1; }
    printf("%s %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
