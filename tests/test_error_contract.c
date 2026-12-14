/*
 * tests/test_error_contract.c — public-API error contract audit (1.4).
 *
 * The API contract expressed in every header:
 *   - constructors return NULL on failure and never touch caller outputs
 *   - fe_* returning FeStatus validate pointers/dtypes/shapes BEFORE
 *     touching outputs, so a failed call leaves outputs unchanged
 *   - no failed call frees or reallocates caller memory
 *
 * This test deliberately triggers each documented error path and asserts
 * that behaviour, with outputs sentinel-filled first and verified untouched
 * afterwards. It is a sweep over the stable public surface (tensor, arena,
 * ops, graph, planner, ser, runtime, FEMD) — the training wheels for the
 * "FE_OK ⇒ all outputs written" invariant, not a substitute for it.
 */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../core/tensor_ser.h"
#include "../graph/graph.h"
#include "../planner/memory_planner.h"
#include "../runtime/engine.h"
#include "../runtime/model_ser.h"
#include "../ops/ops.h"
#include "../importer/onnx.h"
#include "../simd/backend.h"
#ifndef FERRITE_NO_QUANT
#include "../quantization/quant.h"
#endif
#include <stdlib.h>

#define SENTINEL 0xDEADBEEFu

static void fill_sentinel(FeTensor *t) {
    uint32_t *p = (uint32_t *)t->data;
    size_t n = t->nbytes / sizeof(uint32_t);
    for (size_t i = 0; i < n; i++) p[i] = SENTINEL;
}

static void assert_sentinel_intact(const FeTensor *t) {
    const uint32_t *p = (const uint32_t *)t->data;
    size_t n = t->nbytes / sizeof(uint32_t);
    for (size_t i = 0; i < n; i++)
        assert(p[i] == SENTINEL);
}

/* --- tensor --- */

static void test_tensor_contract(void) {
    int s4[] = {4}, s6[] = {6};
    FeTensor *src = fe_tensor_alloc(DTYPE_FLOAT32, 1, s4);
    FeTensor *dst = fe_tensor_alloc(DTYPE_FLOAT32, 1, s6);
    FeTensor *dst_i32 = fe_tensor_alloc(DTYPE_INT32, 1, s4);
    assert(src && dst && dst_i32);
    for (int i = 0; i < 4; i++) ((float *)src->data)[i] = (float)i;

    /* Shape mismatch: FE_ERR_SHAPE, dst untouched. */
    fill_sentinel(dst);
    assert(fe_tensor_copy(dst, src) == FE_ERR_SHAPE);
    assert_sentinel_intact(dst);

    /* Dtype mismatch: FE_ERR_DTYPE, dst untouched. */
    fill_sentinel(dst_i32);
    assert(fe_tensor_copy(dst_i32, src) == FE_ERR_DTYPE);
    assert_sentinel_intact(dst_i32);

    /* View constructors: reshape/non-contiguous and element-count mismatch
     * return NULL; transpose never copies and views never own. */
    int s22[] = {2, 2};
    FeTensor *sq = fe_tensor_alloc(DTYPE_FLOAT32, 2, s22);
    FeTensor *tp = fe_tensor_transpose(sq, 0, 1);
    assert(tp && tp->owns_data == false);
    assert(fe_tensor_reshape(tp, 1, s4) == NULL);   /* non-contiguous view */
    assert(fe_tensor_reshape(sq, 1, s6) == NULL);   /* numel mismatch */
    fe_tensor_free(tp);
    fe_tensor_free(sq);

    fe_tensor_free(src);
    fe_tensor_free(dst);
    fe_tensor_free(dst_i32);
    printf("PASS test_tensor_contract\n");
}

/* --- arena --- */

static void test_arena_contract(void) {
    FeArena a;
    assert(fe_arena_init(&a, NULL, 64) == FE_ERR_NULL);
    assert(fe_arena_init(NULL, &a, 64) == FE_ERR_NULL);
    assert(fe_arena_init(&a, &a, 0) == FE_ERR_NULL);

    unsigned char buf[64];
    assert(fe_arena_init(&a, buf, 64) == FE_OK);

    /* Exhaustion returns NULL, arena offset unchanged. */
    size_t before = fe_arena_used(&a);
    assert(fe_arena_alloc(&a, 4096, 64) == NULL);
    assert(fe_arena_used(&a) == before);

    /* Tensor allocation exhaustion returns NULL. */
    assert(fe_arena_alloc_tensor(&a, DTYPE_FLOAT32, 2, (int[]){8, 8}) == NULL);
    printf("PASS test_arena_contract\n");
}

/* --- ops kernels --- */

static void test_ops_contract(void) {
    int s23[] = {2, 3}, s44[] = {4, 4}, s25[] = {2, 5}, s35[] = {3, 5}, s3[] = {3};
    FeTensor *A = fe_tensor_alloc(DTYPE_FLOAT32, 2, s23);
    FeTensor *B = fe_tensor_alloc(DTYPE_FLOAT32, 2, s44);
    FeTensor *B35 = fe_tensor_alloc(DTYPE_FLOAT32, 2, s35);
    FeTensor *C = fe_tensor_alloc(DTYPE_FLOAT32, 2, s25);
    FeTensor *A_i8 = fe_tensor_alloc(DTYPE_INT8, 2, s23);
    FeTensor *u = fe_tensor_alloc(DTYPE_FLOAT32, 1, s3);
    FeTensor *in = fe_tensor_alloc(DTYPE_FLOAT32, 1, s3);
    FeTensor *soft = fe_tensor_alloc(DTYPE_FLOAT32, 2, s25);
    assert(A && B && B35 && C && A_i8 && u && in && soft);

    /* fe_matmul: NULL args. */
    assert(fe_matmul(NULL, B, C) == FE_ERR_NULL);
    assert(fe_matmul(A, NULL, C) == FE_ERR_NULL);
    assert(fe_matmul(A, B, NULL) == FE_ERR_NULL);

    /* Shape mismatch: FE_ERR_SHAPE, C untouched. */
    fill_sentinel(C);
    assert(fe_matmul(A, B, C) == FE_ERR_SHAPE);
    assert_sentinel_intact(C);

    /* Dtype mismatch: FE_ERR_DTYPE, C untouched. */
    fill_sentinel(C);
    assert(fe_matmul(A_i8, B35, C) == FE_ERR_DTYPE);
    assert_sentinel_intact(C);

    /* fe_relu: dtype mismatch leaves out untouched. */
    assert(fe_relu(A_i8, u) == FE_ERR_DTYPE);
    fill_sentinel(u);
    assert(fe_relu(A_i8, u) == FE_ERR_DTYPE);
    assert_sentinel_intact(u);

    /* fe_relu shape mismatch (numel differs) leaves out untouched. */
    fill_sentinel(C);
    assert(fe_relu(in, C) == FE_ERR_SHAPE);
    assert_sentinel_intact(C);

    /* fe_softmax: wrong output size. */
    fill_sentinel(C);
    assert(fe_softmax(A, C) == FE_ERR_SHAPE);
    assert_sentinel_intact(C);

    /* fe_softmax NULL. */
    assert(fe_softmax(NULL, soft) == FE_ERR_NULL);

    fe_tensor_free(A); fe_tensor_free(B); fe_tensor_free(B35); fe_tensor_free(C);
    fe_tensor_free(A_i8); fe_tensor_free(u); fe_tensor_free(in);
    fe_tensor_free(soft);
    printf("PASS test_ops_contract\n");
}

/*
 * fe_relu's tensor contract (F-07 follow-up). Both sides are float32 and
 * hold the same element count within their nbytes; anything else is refused
 * before dispatch, so neither the SIMD kernel nor the scalar loop runs.
 * Outputs sit in a guarded buffer sized exactly for their own dtype, so a
 * float32-sized store into an INT8 output shows up in the guard bytes (and
 * as an ASan report on the heap-allocated variants).
 */
static unsigned char g_relu_buf[64 + 4 * 64 + 64];

static FeTensor *relu_out_guarded(FeDtype dt, int ndim, const int *shape) {
    memset(g_relu_buf, 0xA5, sizeof g_relu_buf);
    return fe_tensor_from_data(g_relu_buf + 64, dt, ndim, shape);
}

static void relu_guard_intact(void) {
    for (size_t i = 0; i < sizeof g_relu_buf; i++) assert(g_relu_buf[i] == 0xA5);
}

static void test_relu_contract(void) {
    /* Valid float32 -> float32 is unchanged, across the vector width and
     * its tail (n % 8), and in place. */
    const int ns[] = {0, 1, 7, 8, 13, 64};
    for (size_t t = 0; t < sizeof ns / sizeof ns[0]; t++) {
        const int n = ns[t];
        FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 1, (int[]){n});
        FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 1, (int[]){n});
        assert(in && out);
        for (int i = 0; i < n; i++) ((float *)in->data)[i] = (float)(i - n / 2);
        assert(fe_relu(in, out) == FE_OK);
        for (int i = 0; i < n; i++)
            assert(((float *)out->data)[i] == (i - n / 2 > 0 ? (float)(i - n / 2) : 0.0f));
        assert(fe_relu(in, in) == FE_OK);
        assert(n == 0 || memcmp(in->data, out->data, in->nbytes) == 0);
        fe_tensor_free(in);
        fe_tensor_free(out);
    }

    int s64[] = {64}, s32[] = {32}, s8x8[] = {8, 8};
    FeTensor *f32  = fe_tensor_alloc(DTYPE_FLOAT32, 1, s64);
    FeTensor *i8   = fe_tensor_alloc(DTYPE_INT8, 1, s64);
    FeTensor *i8o  = fe_tensor_alloc(DTYPE_INT8, 1, s64);   /* exact heap block */
    FeTensor *f32o = fe_tensor_alloc(DTYPE_FLOAT32, 1, s64);
    assert(f32 && i8 && i8o && f32o);
    for (int i = 0; i < 64; i++) ((float *)f32->data)[i] = (float)i - 31.5f;

    /* Wrong dtype on either side, including same-size INT32 and smaller
     * FLOAT16 outputs: FE_ERR_DTYPE, nothing written. */
    const FeDtype bad_out[] = {DTYPE_INT8, DTYPE_INT16, DTYPE_INT32,
                               DTYPE_FLOAT16, DTYPE_BFLOAT16, DTYPE_FLOAT64};
    for (size_t i = 0; i < sizeof bad_out / sizeof bad_out[0]; i++) {
        FeTensor *o = relu_out_guarded(bad_out[i], 1, s64);
        assert(o);
        assert(fe_relu(f32, o) == FE_ERR_DTYPE);
        relu_guard_intact();
        fe_tensor_free(o);
    }
    memset(i8o->data, 0x5A, i8o->nbytes);
    assert(fe_relu(f32, i8o) == FE_ERR_DTYPE);               /* the audit case */
    for (size_t i = 0; i < i8o->nbytes; i++) assert(((unsigned char *)i8o->data)[i] == 0x5A);
    FeTensor *o = relu_out_guarded(DTYPE_FLOAT32, 1, s64);
    assert(fe_relu(i8, o) == FE_ERR_DTYPE);                  /* INT8 -> f32 */
    relu_guard_intact();
    fe_tensor_free(o);
    o = relu_out_guarded(DTYPE_INT8, 1, s64);
    assert(fe_relu(i8, o) == FE_ERR_DTYPE);                  /* INT8 -> INT8 */
    relu_guard_intact();
    fe_tensor_free(o);

    /* Element counts differ (64 vs 32); a different rank with the same
     * count is fine. */
    o = relu_out_guarded(DTYPE_FLOAT32, 1, s32);
    assert(fe_relu(f32, o) == FE_ERR_SHAPE);
    relu_guard_intact();
    fe_tensor_free(o);
    o = relu_out_guarded(DTYPE_FLOAT32, 2, s8x8);            /* same count: fine */
    assert(fe_relu(f32, o) == FE_OK);
    fe_tensor_free(o);

    /* Hand-built metadata. A copy of a valid output with one field broken. */
    FeTensor h;
    const FeTensor *src = f32o;
    memset(f32o->data, 0x5A, f32o->nbytes);
    h = *src; h.nbytes = 64;                    /* shape says 256 bytes */
    assert(fe_relu(f32, &h) == FE_ERR_SHAPE);
    h = *src; h.nbytes = 255;
    assert(fe_relu(f32, &h) == FE_ERR_SHAPE);
    h = *src; h.ndim = -1;                      /* numel -1 */
    assert(fe_relu(f32, &h) == FE_ERR_SHAPE);
    h = *src; h.ndim = FERRITE_MAX_DIMS + 1;
    assert(fe_relu(f32, &h) == FE_ERR_SHAPE);
    h = *src; h.shape[0] = -64;
    assert(fe_relu(f32, &h) == FE_ERR_SHAPE);
    h = *src; h.data = NULL;
    assert(fe_relu(f32, &h) == FE_ERR_NULL);
    for (size_t i = 0; i < f32o->nbytes; i++) assert(((unsigned char *)f32o->data)[i] == 0x5A);
    /* Both counts -1 used to compare equal and dispatch with n = -1. */
    FeTensor hi = *f32; hi.ndim = -1;
    h = *src; h.ndim = -1;
    assert(fe_relu(&hi, &h) == FE_ERR_SHAPE);
    /* The input's nbytes too: the kernel reads n floats from it. */
    hi = *f32; hi.nbytes = 4;
    assert(fe_relu(&hi, f32o) == FE_ERR_SHAPE);
    for (size_t i = 0; i < f32o->nbytes; i++) assert(((unsigned char *)f32o->data)[i] == 0x5A);
    assert(fe_relu(NULL, f32o) == FE_ERR_NULL && fe_relu(f32, NULL) == FE_ERR_NULL);

    fe_tensor_free(f32); fe_tensor_free(i8); fe_tensor_free(i8o); fe_tensor_free(f32o);
    printf("PASS test_relu_contract (backend: %s)\n",
           fe_simd_backend() == FE_SIMD_AVX2 ? "AVX2" : "scalar");
}

/* ------------------------------------------------------------------------
 * N3: every operator validates its tensors' dtype, shape, nbytes, data
 * pointer and layout before it reads or writes. Each case below used to
 * read or write out of bounds (ASan heap-buffer-overflow, a divide by
 * zero, or a signed overflow) on the pre-N3 source.
 *
 * Tensors are exact-size heap blocks, so an overrun is an ASan report, and
 * every byte of every tensor -- inputs included -- is 0x5A before the call
 * and checked after a refusal: nothing written, anywhere.
 * ------------------------------------------------------------------------ */

#define N3_MAXT 16
static FeTensor *g_n3[N3_MAXT];
static int g_n3n;

static FeTensor *n3_track(FeTensor *t) {
    assert(t && g_n3n < N3_MAXT);
    if (t->nbytes) memset(t->data, 0x5A, t->nbytes);
    return g_n3[g_n3n++] = t;
}

/* An exact-size tensor of `dt`. */
static FeTensor *n3(FeDtype dt, int ndim, const int *shape) {
    return n3_track(fe_tensor_alloc(dt, ndim, shape));
}
#define N3F(...) n3(DTYPE_FLOAT32, (int)(sizeof((int[]){__VA_ARGS__}) / sizeof(int)), (int[]){__VA_ARGS__})

/* A float32 tensor whose heap block -- and nbytes -- is one element short
 * of its shape: metadata that disagrees with itself. */
static FeTensor *n3_short(int ndim, const int *shape) {
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, ndim, shape);
    assert(t && t->nbytes >= 4);
    t->nbytes -= 4;
    void *p = realloc(t->data, t->nbytes ? t->nbytes : 1);
    assert(p);
    t->data = p;
    return n3_track(t);
}
#define N3S(...) n3_short((int)(sizeof((int[]){__VA_ARGS__}) / sizeof(int)), (int[]){__VA_ARGS__})

/* A transposed (non-contiguous) view of a float32 [a, b] tensor: shape
 * [b, a], strides [1, b]. In bounds, but not the row-major layout the
 * flat kernels assume. */
static FeTensor *n3_tview(int a, int b) {
    FeTensor *t = n3(DTYPE_FLOAT32, 2, (int[]){a, b});
    t->shape[0] = b; t->shape[1] = a;
    t->strides[0] = 1; t->strides[1] = b;
    return t;
}

/* `got` is `want` and every tracked tensor is untouched; frees them all. */
static void n3_done(FeStatus got, FeStatus want, const char *what) {
    if (got != want) printf("  %s: got %d, want %d\n", what, got, want);
    assert(got == want);
    for (int i = 0; i < g_n3n; i++) {
        const unsigned char *p = (const unsigned char *)g_n3[i]->data;
        if (got != FE_OK)
            for (size_t j = 0; j < g_n3[i]->nbytes; j++) assert(p[j] == 0x5A);
        fe_tensor_free(g_n3[i]);
    }
    g_n3n = 0;
}

/* Frees the tracked tensors without checking their bytes (FE_OK cases). */
static void n3_free(void) { n3_done(FE_OK, FE_OK, "free"); }

static const FeDtype k_n3_bad[] = {DTYPE_INT8, DTYPE_INT16, DTYPE_INT32,
                                   DTYPE_FLOAT16, DTYPE_BFLOAT16, DTYPE_FLOAT64};
#define N3_NBAD (sizeof k_n3_bad / sizeof k_n3_bad[0])

/* The unary float32 -> float32 ops share one battery of cases. */
typedef FeStatus (*N3Unary)(const FeTensor *, FeTensor *);
static FeStatus n3_softmax(const FeTensor *a, FeTensor *o) { return fe_softmax(a, o); }
static FeStatus n3_sigmoid(const FeTensor *a, FeTensor *o) { return fe_sigmoid(a, o); }
static FeStatus n3_tanh(const FeTensor *a, FeTensor *o)    { return fe_tanh(a, o); }
static FeStatus n3_gelu(const FeTensor *a, FeTensor *o)    { return fe_gelu(a, o); }
static FeStatus n3_gelu_erf(const FeTensor *a, FeTensor *o) { return fe_gelu_erf(a, o); }
static FeStatus n3_swish(const FeTensor *a, FeTensor *o)   { return fe_swish(a, o); }
static FeStatus n3_leaky(const FeTensor *a, FeTensor *o)   { return fe_leaky_relu(a, o, 0.1f); }
static FeStatus n3_elu(const FeTensor *a, FeTensor *o)     { return fe_elu(a, o, 1.0f); }
static FeStatus n3_exp(const FeTensor *a, FeTensor *o)     { return fe_exp(a, o); }
static FeStatus n3_ln(const FeTensor *a, FeTensor *o)      { return fe_ln(a, o); }
static FeStatus n3_neg(const FeTensor *a, FeTensor *o)     { return fe_neg(a, o); }
static FeStatus n3_adds(const FeTensor *a, FeTensor *o)    { return fe_add_scalar(a, 1.0f, o); }
static FeStatus n3_divs(const FeTensor *a, FeTensor *o)    { return fe_div_scalar(a, 2.0f, o); }

static void n3_unary_battery(const char *name, N3Unary fn) {
    /* Every other output dtype (SOFTMAX's was never checked: N3-A), and
     * every other input dtype. */
    for (size_t i = 0; i < N3_NBAD; i++) {
        FeTensor *a = N3F(4, 16);
        FeTensor *o = n3(k_n3_bad[i], 2, (int[]){4, 16});
        n3_done(fn(a, o), FE_ERR_DTYPE, name);
        a = n3(k_n3_bad[i], 2, (int[]){4, 16});
        o = N3F(4, 16);
        n3_done(fn(a, o), FE_ERR_DTYPE, name);
    }
    /* nbytes one element short of the shape, on either side. */
    { FeTensor *a = N3F(4, 16), *o = N3S(4, 16); n3_done(fn(a, o), FE_ERR_SHAPE, name); }
    { FeTensor *a = N3S(4, 16), *o = N3F(4, 16); n3_done(fn(a, o), FE_ERR_SHAPE, name); }
    /* Element counts that differ. */
    { FeTensor *a = N3F(4, 16), *o = N3F(4, 15); n3_done(fn(a, o), FE_ERR_SHAPE, name); }
    /* A non-contiguous view on either side. */
    { FeTensor *a = n3_tview(16, 4), *o = N3F(4, 16); n3_done(fn(a, o), FE_ERR_SHAPE, name); }
    { FeTensor *a = N3F(4, 16), *o = n3_tview(16, 4); n3_done(fn(a, o), FE_ERR_SHAPE, name); }
    /* Corrupt rank and a negative extent. */
    { FeTensor *a = N3F(4, 16), *o = N3F(4, 16); o->ndim = FERRITE_MAX_DIMS + 1;
      n3_done(fn(a, o), FE_ERR_SHAPE, name); }
    { FeTensor *a = N3F(4, 16), *o = N3F(4, 16); a->shape[0] = -4;
      n3_done(fn(a, o), FE_ERR_SHAPE, name); }
    /* NULL data under a non-empty shape. */
    { FeTensor *a = N3F(4, 16), *o = N3F(4, 16); void *d = o->data; o->data = NULL;
      FeStatus s = fn(a, o); o->data = d; n3_done(s, FE_ERR_NULL, name); }
    { FeTensor *a = N3F(4, 16), *o = N3F(4, 16); void *d = a->data; a->data = NULL;
      FeStatus s = fn(a, o); a->data = d; n3_done(s, FE_ERR_NULL, name); }
    /* Valid: runs. Every vector width and tail, in place too, and an
     * empty tensor (zero extent, nothing written). */
    const int ns[] = {1, 7, 8, 13, 64};
    for (size_t i = 0; i < sizeof ns / sizeof ns[0]; i++) {
        FeTensor *a = N3F(ns[i]), *o = N3F(ns[i]);
        for (int j = 0; j < ns[i]; j++) ((float *)a->data)[j] = 0.25f * (float)(j + 1);
        assert(fn(a, o) == FE_OK);
        assert(fn(a, a) == FE_OK);
        n3_free();
    }
    { FeTensor *a = N3F(2, 0), *o = N3F(2, 0); n3_done(fn(a, o), FE_OK, name); }
}

typedef FeStatus (*N3Binary)(const FeTensor *, const FeTensor *, FeTensor *);

static void n3_binary_battery(const char *name, N3Binary fn) {
    for (size_t i = 0; i < N3_NBAD; i++) {
        FeTensor *a = N3F(4, 16), *b = N3F(4, 16);
        FeTensor *o = n3(k_n3_bad[i], 2, (int[]){4, 16});
        n3_done(fn(a, b, o), FE_ERR_DTYPE, name);
        a = N3F(4, 16); o = N3F(4, 16);
        b = n3(k_n3_bad[i], 2, (int[]){4, 16});
        n3_done(fn(a, b, o), FE_ERR_DTYPE, name);
    }
    /* Each of the three one element short (the SIMD add/mul included). */
    for (int w = 0; w < 3; w++) {
        FeTensor *a = w == 0 ? N3S(4, 16) : N3F(4, 16);
        FeTensor *b = w == 1 ? N3S(4, 16) : N3F(4, 16);
        FeTensor *o = w == 2 ? N3S(4, 16) : N3F(4, 16);
        n3_done(fn(a, b, o), FE_ERR_SHAPE, name);
    }
    { FeTensor *a = N3F(4, 16), *b = N3F(4, 16), *o = N3F(4, 15);
      n3_done(fn(a, b, o), FE_ERR_SHAPE, name); }
    { FeTensor *a = N3F(4, 16), *b = N3F(4, 16), *o = N3F(4, 16);
      a->ndim = b->ndim = o->ndim = FERRITE_MAX_DIMS + 1;
      n3_done(fn(a, b, o), FE_ERR_SHAPE, name); }
    { FeTensor *a = n3_tview(4, 4), *b = N3F(4, 4), *o = N3F(4, 4);
      n3_done(fn(a, b, o), FE_ERR_SHAPE, name); }
    { FeTensor *a = N3F(4, 16), *b = N3F(4, 16), *o = N3F(4, 16);
      void *d = b->data; b->data = NULL;
      FeStatus s = fn(a, b, o); b->data = d; n3_done(s, FE_ERR_NULL, name); }
    const int ns[] = {1, 7, 8, 13, 64};
    for (size_t i = 0; i < sizeof ns / sizeof ns[0]; i++) {
        FeTensor *a = N3F(ns[i]), *b = N3F(ns[i]), *o = N3F(ns[i]);
        for (int j = 0; j < ns[i]; j++)
            ((float *)a->data)[j] = ((float *)b->data)[j] = 1.0f + (float)j;
        assert(fn(a, b, o) == FE_OK);
        n3_free();
    }
}

static void test_n3_elementwise_contracts(void) {
    const struct { const char *name; N3Unary fn; } un[] = {
        {"softmax", n3_softmax}, {"sigmoid", n3_sigmoid}, {"tanh", n3_tanh},
        {"gelu", n3_gelu}, {"gelu_erf", n3_gelu_erf},
        {"swish", n3_swish}, {"leaky_relu", n3_leaky},
        {"elu", n3_elu}, {"exp", n3_exp}, {"ln", n3_ln}, {"neg", n3_neg},
        {"add_scalar", n3_adds}, {"div_scalar", n3_divs},
    };
    for (size_t i = 0; i < sizeof un / sizeof un[0]; i++)
        n3_unary_battery(un[i].name, un[i].fn);
    const struct { const char *name; N3Binary fn; } bin[] = {
        {"add", fe_add}, {"sub", fe_sub}, {"mul", fe_mul}, {"div", fe_div},
        {"pow", fe_pow},
    };
    for (size_t i = 0; i < sizeof bin / sizeof bin[0]; i++)
        n3_binary_battery(bin[i].name, bin[i].fn);

    /* SOFTMAX still computes: each row of [3, 5] sums to 1. */
    FeTensor *a = N3F(3, 5), *o = N3F(3, 5);
    for (int i = 0; i < 15; i++) ((float *)a->data)[i] = (float)(i % 4);
    assert(fe_softmax(a, o) == FE_OK);
    for (int r = 0; r < 3; r++) {
        float s = 0.0f;
        for (int c = 0; c < 5; c++) s += ((float *)o->data)[r * 5 + c];
        assert(fabsf(s - 1.0f) < 1e-5f);
    }
    n3_free();
    printf("PASS test_n3_elementwise_contracts (backend: %s)\n",
           fe_simd_backend() == FE_SIMD_AVX2 ? "AVX2" : "scalar");
}

/* BIAS_ADD and LINEAR: bias dtype/length, output dtype/size, cols == 0. */
static void test_n3_bias_contracts(void) {
    for (size_t i = 0; i < N3_NBAD; i++) {
        FeTensor *a = N3F(2, 8), *b = n3(k_n3_bad[i], 1, (int[]){8}), *o = N3F(2, 8);
        n3_done(fe_bias_add(a, b, o), FE_ERR_DTYPE, "bias_add bias dtype");
        a = N3F(2, 8); b = N3F(8); o = n3(k_n3_bad[i], 2, (int[]){2, 8});
        n3_done(fe_bias_add(a, b, o), FE_ERR_DTYPE, "bias_add out dtype");
        /* LINEAR: an INT8 bias was found only after the matmul wrote C. */
        a = N3F(2, 8); FeTensor *w = N3F(8, 8); b = n3(k_n3_bad[i], 1, (int[]){8});
        o = N3F(2, 8);
        n3_done(fe_linear(a, w, b, o), FE_ERR_DTYPE, "linear bias dtype");
    }
    { FeTensor *a = N3F(2, 8), *b = N3F(8), *o = N3F(8);         /* small out */
      n3_done(fe_bias_add(a, b, o), FE_ERR_SHAPE, "bias_add out size"); }
    { FeTensor *a = N3F(2, 8), *b = N3S(8), *o = N3F(2, 8);
      n3_done(fe_bias_add(a, b, o), FE_ERR_SHAPE, "bias_add bias nbytes"); }
    { FeTensor *a = N3F(2, 8), *b = N3F(8, 2), *o = N3F(2, 8);   /* [cols, k] */
      n3_done(fe_bias_add(a, b, o), FE_ERR_SHAPE, "bias_add [cols,k] bias"); }
    { FeTensor *a = N3F(2, 8), *w = N3F(8, 8), *b = N3S(8), *o = N3F(2, 8);
      n3_done(fe_linear(a, w, b, o), FE_ERR_SHAPE, "linear bias nbytes"); }
    /* cols == 0 divided by zero; an empty tensor is a no-op. */
    { FeTensor *a = N3F(2, 0), *b = N3F(0), *o = N3F(2, 0);
      n3_done(fe_bias_add(a, b, o), FE_OK, "bias_add cols 0"); }
    /* Valid, in place. */
    FeTensor *a = N3F(2, 3), *b = N3F(3);
    for (int i = 0; i < 6; i++) ((float *)a->data)[i] = (float)i;
    for (int i = 0; i < 3; i++) ((float *)b->data)[i] = 10.0f;
    assert(fe_bias_add(a, b, a) == FE_OK);
    for (int i = 0; i < 6; i++) assert(((float *)a->data)[i] == 10.0f + (float)i);
    n3_free();
    printf("PASS test_n3_bias_contracts\n");
}

/* MATMUL on every path -- scalar entry, M == 1 (scalar), M > 1 (the SIMD
 * backend's kernel where there is one), the backend table directly -- and
 * GEMM, TRANSPOSE. */
static void test_n3_matmul_contracts(void) {
    const FeSimdOps *ops = fe_simd_ops();
    typedef FeStatus (*Mm)(const FeTensor *, const FeTensor *, FeTensor *);
    Mm fns[3] = {fe_matmul, fe_matmul_scalar, ops->matmul};
    const char *names[3] = {"matmul", "matmul_scalar", "simd matmul"};
    for (int f = 0; f < 3; f++) {
        if (!fns[f]) continue;               /* scalar-only build: no table kernel */
        for (int M = 1; M <= 9; M += 8) {    /* 1: scalar route; 9: SIMD route */
            for (int w = 0; w < 3; w++) {
                FeTensor *A = w == 0 ? N3S(M, 4) : N3F(M, 4);
                FeTensor *B = w == 1 ? N3S(4, 16) : N3F(4, 16);
                FeTensor *C = w == 2 ? N3S(M, 16) : N3F(M, 16);
                n3_done(fns[f](A, B, C), FE_ERR_SHAPE, names[f]);
            }
            for (size_t i = 0; i < N3_NBAD; i++) {
                FeTensor *A = N3F(M, 4), *B = N3F(4, 16);
                FeTensor *C = n3(k_n3_bad[i], 2, (int[]){M, 16});
                n3_done(fns[f](A, B, C), FE_ERR_DTYPE, names[f]);
            }
            { FeTensor *A = N3F(M, 4), *B = n3_tview(16, 4), *C = N3F(M, 16);
              n3_done(fns[f](A, B, C), FE_ERR_SHAPE, names[f]); }
            /* C with fewer rows (or columns) than A @ B has: each is sized
             * exactly, so writing M rows would run past C. */
            { FeTensor *A = N3F(M + 1, 4), *B = N3F(4, 16), *C = N3F(M, 16);
              n3_done(fns[f](A, B, C), FE_ERR_SHAPE, names[f]); }
            { FeTensor *A = N3F(M, 4), *B = N3F(4, 16), *C = N3F(M, 15);
              n3_done(fns[f](A, B, C), FE_ERR_SHAPE, names[f]); }
            { FeTensor *A = N3F(M, 4), *B = N3F(4, 16), *C = N3F(M, 16);
              void *d = C->data; C->data = NULL;
              FeStatus s = fns[f](A, B, C); C->data = d;
              n3_done(s, FE_ERR_NULL, names[f]); }
        }
        /* Empty products: M == 0 writes nothing; K == 0 zero-fills C. */
        { FeTensor *A = N3F(0, 4), *B = N3F(4, 3), *C = N3F(0, 3);
          n3_done(fns[f](A, B, C), FE_OK, names[f]); }
        { FeTensor *A = N3F(2, 0), *B = N3F(0, 3), *C = N3F(2, 3);
          assert(fns[f](A, B, C) == FE_OK);
          for (int i = 0; i < 6; i++) assert(((float *)C->data)[i] == 0.0f);
          n3_free(); }
    }
    /* GEMM: a rank-1 A (its stale shape[1] was used as the row length),
     * each operand short, a bad C dtype, transposed and not. */
    { FeTensor *A = N3F(4), *B = N3F(64, 2), *C = N3F(4, 2); A->shape[1] = 64;
      n3_done(fe_gemm(A, 0, B, 0, C, 1.0f, 0.5f), FE_ERR_SHAPE, "gemm rank-1 A"); }
    for (int t = 0; t < 2; t++)
        for (int w = 0; w < 3; w++) {
            FeTensor *A = w == 0 ? N3S(4, 4) : N3F(4, 4);
            FeTensor *B = w == 1 ? N3S(4, 4) : N3F(4, 4);
            FeTensor *C = w == 2 ? N3S(4, 4) : N3F(4, 4);
            n3_done(fe_gemm(A, t, B, t, C, 1.0f, 0.5f), FE_ERR_SHAPE, "gemm nbytes");
        }
    { FeTensor *A = N3F(4, 4), *B = N3F(4, 4), *C = n3(DTYPE_INT8, 2, (int[]){4, 4});
      n3_done(fe_gemm(A, 0, B, 0, C, 1.0f, 0.0f), FE_ERR_DTYPE, "gemm C dtype"); }
    /* TRANSPOSE. */
    { FeTensor *a = N3F(4, 4), *o = N3S(4, 4);
      n3_done(fe_transpose(a, o), FE_ERR_SHAPE, "transpose nbytes"); }
    { FeTensor *a = N3S(3, 5), *o = N3F(5, 3);
      n3_done(fe_transpose(a, o), FE_ERR_SHAPE, "transpose in nbytes"); }
    printf("PASS test_n3_matmul_contracts (%s table kernel)\n",
           ops->matmul ? "with" : "no");
}

/* CONV1D (N3-B) on every path, CONV2D, depthwise, im2col. */
typedef FeStatus (*N3Conv1d)(const FeTensor *, const FeTensor *, const FeTensor *,
                             FeTensor *, int, int);
static float g_n3_ws[256];
static int g_n3_tile;
static FeStatus n3_c1_plain(const FeTensor *i, const FeTensor *w, const FeTensor *b,
                            FeTensor *o, int s, int p) {
    return fe_conv1d(i, w, b, o, s, p);
}
static FeStatus n3_c1_ws(const FeTensor *i, const FeTensor *w, const FeTensor *b,
                         FeTensor *o, int s, int p) {
    for (size_t k = 0; k < 256; k++) g_n3_ws[k] = -7.0f;
    FeStatus st = fe_conv1d_ws(i, w, b, o, s, p, g_n3_ws, sizeof g_n3_ws, g_n3_tile);
    if (st != FE_OK)                        /* the workspace too is untouched */
        for (size_t k = 0; k < 256; k++) assert(g_n3_ws[k] == -7.0f);
    return st;
}

static void n3_conv1d_battery(const char *name, N3Conv1d fn) {
    for (size_t i = 0; i < N3_NBAD; i++) {
        /* The audit case: a float32 conv into a smaller output. */
        FeTensor *in = N3F(1, 2, 8), *w = N3F(4, 2, 3), *o = n3(k_n3_bad[i], 3, (int[]){1, 4, 6});
        n3_done(fn(in, w, NULL, o, 1, 0), FE_ERR_DTYPE, name);
        in = n3(k_n3_bad[i], 3, (int[]){1, 2, 8}); w = N3F(4, 2, 3); o = N3F(1, 4, 6);
        n3_done(fn(in, w, NULL, o, 1, 0), FE_ERR_DTYPE, name);
        in = N3F(1, 2, 8); w = n3(k_n3_bad[i], 3, (int[]){4, 2, 3}); o = N3F(1, 4, 6);
        n3_done(fn(in, w, NULL, o, 1, 0), FE_ERR_DTYPE, name);
        in = N3F(1, 2, 8); w = N3F(4, 2, 3); o = N3F(1, 4, 6);
        FeTensor *b = n3(k_n3_bad[i], 1, (int[]){4});
        n3_done(fn(in, w, b, o, 1, 0), FE_ERR_DTYPE, name);
    }
    /* Each tensor one element short; a bias of the wrong length or rank. */
    for (int k = 0; k < 4; k++) {
        FeTensor *in = k == 0 ? N3S(1, 2, 8) : N3F(1, 2, 8);
        FeTensor *w  = k == 1 ? N3S(4, 2, 3) : N3F(4, 2, 3);
        FeTensor *o  = k == 2 ? N3S(1, 4, 6) : N3F(1, 4, 6);
        FeTensor *b  = k == 3 ? N3S(4) : N3F(4);
        n3_done(fn(in, w, b, o, 1, 0), FE_ERR_SHAPE, name);
    }
    { FeTensor *in = N3F(1, 2, 8), *w = N3F(4, 2, 3), *o = N3F(1, 4, 6), *b = N3F(1);
      n3_done(fn(in, w, b, o, 1, 0), FE_ERR_SHAPE, name); }
    { FeTensor *in = N3F(1, 2, 8), *w = N3F(4, 2, 3), *o = N3F(1, 4, 6), *b = N3F(4, 1);
      n3_done(fn(in, w, b, o, 1, 0), FE_ERR_SHAPE, name); }
    /* Output shape that disagrees with the computed length. */
    { FeTensor *in = N3F(1, 2, 8), *w = N3F(4, 2, 3), *o = N3F(1, 4, 7);
      n3_done(fn(in, w, NULL, o, 1, 0), FE_ERR_SHAPE, name); }
    /* stride 0 divided by zero; 2 * pad overflowed int; a negative pad;
     * a kernel wider than the padded input. */
    { FeTensor *in = N3F(1, 2, 8), *w = N3F(4, 2, 3), *o = N3F(1, 4, 6);
      n3_done(fn(in, w, NULL, o, 0, 0), FE_ERR_SHAPE, name); }
    { FeTensor *in = N3F(1, 2, 8), *w = N3F(4, 2, 3), *o = N3F(1, 4, 6);
      n3_done(fn(in, w, NULL, o, 1, 0x40000000), FE_ERR_SHAPE, name); }
    { FeTensor *in = N3F(1, 2, 8), *w = N3F(4, 2, 3), *o = N3F(1, 4, 6);
      n3_done(fn(in, w, NULL, o, 1, -1), FE_ERR_SHAPE, name); }
    { FeTensor *in = N3F(1, 2, 2), *w = N3F(4, 2, 3), *o = N3F(1, 4, 1);
      n3_done(fn(in, w, NULL, o, 2, 0), FE_ERR_SHAPE, name); }
    /* Valid, with bias: out = 3 * x-window-sum... checked against direct. */
    FeTensor *in = N3F(1, 2, 8), *w = N3F(4, 2, 3), *o = N3F(1, 4, 6), *b = N3F(4);
    for (int i = 0; i < 16; i++) ((float *)in->data)[i] = (float)(i % 5) - 2.0f;
    for (int i = 0; i < 24; i++) ((float *)w->data)[i] = 0.5f * (float)((i % 3) - 1);
    for (int i = 0; i < 4; i++) ((float *)b->data)[i] = (float)i;
    assert(fn(in, w, b, o, 1, 0) == FE_OK);
    for (int oc = 0; oc < 4; oc++)
        for (int p = 0; p < 6; p++) {
            float want = (float)oc;
            for (int ic = 0; ic < 2; ic++)
                for (int k = 0; k < 3; k++)
                    want += ((float *)in->data)[ic * 8 + p + k] *
                            ((float *)w->data)[(oc * 2 + ic) * 3 + k];
            assert(fabsf(((float *)o->data)[oc * 6 + p] - want) < 1e-5f);
        }
    n3_free();
    /* An empty batch writes nothing and succeeds. */
    { FeTensor *in = N3F(0, 2, 8), *w = N3F(4, 2, 3), *o = N3F(0, 4, 6);
      n3_done(fn(in, w, NULL, o, 1, 0), FE_OK, name); }
}

static void test_n3_conv_contracts(void) {
    n3_conv1d_battery("conv1d", n3_c1_plain);
    g_n3_tile = 0; n3_conv1d_battery("conv1d_ws", n3_c1_ws);
    g_n3_tile = 2; n3_conv1d_battery("conv1d_ws tiled", n3_c1_ws);
    /* A misaligned workspace is refused (it is used as a float array). */
    { FeTensor *in = N3F(1, 2, 8), *w = N3F(4, 2, 3), *o = N3F(1, 4, 6);
      n3_done(fe_conv1d_ws(in, w, NULL, o, 1, 0, (char *)g_n3_ws + 1,
                           sizeof g_n3_ws - 4, 0), FE_ERR_BOUNDS, "conv1d_ws misaligned"); }

    /* CONV2D (dtype was checked; nbytes, bias and pad were not). */
    for (int k = 0; k < 4; k++) {
        FeTensor *in = k == 0 ? N3S(1, 1, 4, 4) : N3F(1, 1, 4, 4);
        FeTensor *w  = k == 1 ? N3S(2, 1, 2, 2) : N3F(2, 1, 2, 2);
        FeTensor *o  = k == 2 ? N3S(1, 2, 3, 3) : N3F(1, 2, 3, 3);
        FeTensor *b  = k == 3 ? N3S(2) : N3F(2);
        n3_done(fe_conv2d(in, w, b, o, 1, 1, 0, 0), FE_ERR_SHAPE, "conv2d nbytes");
    }
    { FeTensor *in = N3F(1, 1, 4, 4), *w = N3F(2, 1, 2, 2), *o = N3F(1, 2, 3, 3);
      FeTensor *b = n3(DTYPE_INT8, 1, (int[]){2});
      n3_done(fe_conv2d(in, w, b, o, 1, 1, 0, 0), FE_ERR_DTYPE, "conv2d bias dtype"); }
    { FeTensor *in = N3F(1, 1, 4, 4), *w = N3F(2, 1, 2, 2), *o = N3F(1, 2, 3, 3);
      n3_done(fe_conv2d(in, w, NULL, o, 1, 1, 0x40000000, 0), FE_ERR_SHAPE, "conv2d pad"); }
    for (int t = 0; t < 2; t++) {           /* workspace, untiled and tiled */
        FeTensor *in = N3F(1, 1, 4, 4), *w = N3F(2, 1, 2, 2), *o = N3S(1, 2, 3, 3);
        n3_done(fe_conv2d_ws(in, w, NULL, o, 1, 1, 0, 0, g_n3_ws, sizeof g_n3_ws, t * 2),
                FE_ERR_SHAPE, "conv2d_ws nbytes");
    }
    /* DWCONV2D: the bias was read for C floats unchecked. */
    { FeTensor *in = N3F(1, 4, 4, 4), *w = N3F(4, 1, 1, 1), *o = N3F(1, 4, 4, 4), *b = N3F(1);
      n3_done(fe_dwconv2d(in, w, b, o, 1, 1, 0, 0), FE_ERR_SHAPE, "dwconv bias length"); }
    { FeTensor *in = N3F(1, 4, 4, 4), *w = N3F(4, 1, 1, 1), *o = N3S(1, 4, 4, 4);
      n3_done(fe_dwconv2d(in, w, NULL, o, 1, 1, 0, 0), FE_ERR_SHAPE, "dwconv out nbytes"); }

    /* IM2COL: nothing was validated. */
    { FeTensor *in = N3F(1, 2, 8), *col = N3F(2, 1);
      n3_done(fe_im2col(in, col, 3, 1, 0, 0), FE_ERR_SHAPE, "im2col col shape"); }
    { FeTensor *in = N3F(1, 1, 8), *col = N3F(1, 8);
      n3_done(fe_im2col(in, col, 1, 1, 0, 5), FE_ERR_BOUNDS, "im2col batch"); }
    { FeTensor *in = N3F(1, 2, 8), *col = n3(DTYPE_INT8, 2, (int[]){6, 6});
      n3_done(fe_im2col(in, col, 3, 1, 0, 0), FE_ERR_DTYPE, "im2col col dtype"); }
    { FeTensor *in = N3F(1, 2, 8), *col = N3F(6, 6);
      assert(fe_im2col(in, col, 3, 1, 0, 0) == FE_OK); n3_free(); }
    printf("PASS test_n3_conv_contracts\n");
}

/* Pooling, the three norms. */
static void test_n3_pool_norm_contracts(void) {
    { FeTensor *in = N3S(1, 1, 4, 4), *o = N3F(1, 1, 2, 2);
      n3_done(fe_maxpool(in, o, 2, 2, 2, 2), FE_ERR_SHAPE, "maxpool in nbytes"); }
    { FeTensor *in = N3F(1, 1, 4, 4), *o = N3S(1, 1, 2, 2);
      n3_done(fe_avgpool(in, o, 2, 2, 2, 2), FE_ERR_SHAPE, "avgpool out nbytes"); }
    /* A window taller than the input: (3 - 4) / 2 + 1 truncated to 1 and
     * the window read a row past the input. */
    { FeTensor *in = N3F(1, 1, 3, 3), *o = N3F(1, 1, 1, 3);   /* OH "1", OW 3 */
      n3_done(fe_maxpool(in, o, 4, 1, 2, 1), FE_ERR_SHAPE, "maxpool window > input"); }
    { FeTensor *in = N3F(1, 1, 4, 4), *o = n3(DTYPE_INT8, 4, (int[]){1, 1, 2, 2});
      n3_done(fe_maxpool(in, o, 2, 2, 2, 2), FE_ERR_DTYPE, "maxpool out dtype"); }

    /* BATCHNORM: the output's shape was never compared; params by shape[0]
     * alone. */
    { FeTensor *in = N3F(1, 2, 8), *c = N3F(2), *o = N3F(1, 1, 1);
      n3_done(fe_batchnorm(in, c, c, c, c, o, 1e-5f), FE_ERR_SHAPE, "batchnorm small out"); }
    for (int p = 0; p < 4; p++) {
        FeTensor *in = N3F(1, 16, 2), *o = N3F(1, 16, 2), *c = N3F(16);
        FeTensor *bad = n3(DTYPE_INT8, 1, (int[]){16});
        FeTensor *ps[4] = {c, c, c, c};
        ps[p] = bad;
        n3_done(fe_batchnorm(in, ps[0], ps[1], ps[2], ps[3], o, 1e-5f),
                FE_ERR_DTYPE, "batchnorm param dtype");
    }
    { FeTensor *in = N3F(1, 16, 2), *o = N3F(1, 16, 2), *c = N3F(16), *s = N3S(16);
      n3_done(fe_batchnorm(in, c, c, s, c, o, 1e-5f), FE_ERR_SHAPE, "batchnorm param nbytes"); }
    /* LAYERNORM: gamma/beta only had their rank used. */
    { FeTensor *in = N3F(2, 8), *g = N3F(1), *o = N3F(2, 8);
      n3_done(fe_layernorm(in, g, g, o, 1e-5f), FE_ERR_SHAPE, "layernorm short gamma"); }
    { FeTensor *in = N3F(2, 8), *g = N3F(8), *b = N3F(4), *o = N3F(2, 8);
      n3_done(fe_layernorm(in, g, b, o, 1e-5f), FE_ERR_SHAPE, "layernorm short beta"); }
    { FeTensor *in = N3F(2, 8), *g = N3F(8), *o = N3F(8);
      n3_done(fe_layernorm(in, g, g, o, 1e-5f), FE_ERR_SHAPE, "layernorm small out"); }
    { FeTensor *in = N3F(2, 8), *g = n3(DTYPE_INT8, 1, (int[]){8}), *b = N3F(8), *o = N3F(2, 8);
      n3_done(fe_layernorm(in, g, b, o, 1e-5f), FE_ERR_DTYPE, "layernorm gamma dtype"); }
    /* GROUPNORM. */
    { FeTensor *in = N3F(1, 4, 4), *g = N3F(4), *o = N3F(1, 1, 1);
      n3_done(fe_groupnorm(in, g, g, o, 2, 1e-5f), FE_ERR_SHAPE, "groupnorm small out"); }
    { FeTensor *in = N3F(1, 16, 2), *g = n3(DTYPE_INT8, 1, (int[]){16}), *b = N3F(16),
               *o = N3F(1, 16, 2);
      n3_done(fe_groupnorm(in, g, b, o, 2, 1e-5f), FE_ERR_DTYPE, "groupnorm gamma dtype"); }
    /* Valid norms still run. */
    { FeTensor *in = N3F(2, 8), *g = N3F(8), *b = N3F(8), *o = N3F(2, 8);
      for (int i = 0; i < 16; i++) ((float *)in->data)[i] = (float)i;
      for (int i = 0; i < 8; i++) { ((float *)g->data)[i] = 1.0f; ((float *)b->data)[i] = 0.0f; }
      assert(fe_layernorm(in, g, b, o, 1e-5f) == FE_OK);
      n3_free(); }
    printf("PASS test_n3_pool_norm_contracts\n");
}

/* The strided readers (reduce, dot, logsumexp, stable normalize): every
 * element any index can reach must be inside nbytes. */
static void test_n3_strided_contracts(void) {
    { FeTensor *t = N3F(2, 3), *o = N3F(2); t->strides[0] = 1000;
      n3_done(fe_sum(t, 1, o), FE_ERR_SHAPE, "sum stride past nbytes"); }
    { FeTensor *t = N3F(2, 3), *o = N3F(2); t->strides[1] = -1;
      n3_done(fe_max(t, 1, o), FE_ERR_SHAPE, "max negative stride"); }
    { FeTensor *t = N3F(16, 3), *o = N3S(16);
      n3_done(fe_min(t, 1, o), FE_ERR_SHAPE, "min out nbytes"); }
    { FeTensor *a = N3F(4), *b = N3F(4); a->strides[0] = 1000; float r = 0.0f;
      n3_done(fe_dot(a, b, &r), FE_ERR_SHAPE, "dot stride"); }
    { FeTensor *a = N3S(16); float r = 0.0f;
      n3_done(fe_logsumexp(a, &r), FE_ERR_SHAPE, "logsumexp nbytes"); }
    { FeTensor *a = N3F(16), *o = N3S(16);
      n3_done(fe_stable_exp_normalize(a, o), FE_ERR_SHAPE, "stable normalize nbytes"); }
    /* Strided views inside their buffer are still fine: a transposed view
     * summed over its axis, and a rank-1 input reduced to a scalar. */
    { FeTensor *t = n3_tview(2, 3), *o = N3F(3);   /* [3,2] view of [2,3] */
      for (int i = 0; i < 6; i++) ((float *)t->data)[i] = (float)i;
      assert(fe_sum(t, 1, o) == FE_OK);
      for (int j = 0; j < 3; j++)
          assert(((float *)o->data)[j] == (float)j + (float)(3 + j));
      n3_free(); }
    { FeTensor *t = N3F(4), *o = N3F(1);
      for (int i = 0; i < 4; i++) ((float *)t->data)[i] = (float)i;
      o->ndim = 0;
      assert(fe_sum(t, 0, o) == FE_OK && ((float *)o->data)[0] == 6.0f);
      o->ndim = 1;
      n3_free(); }
    printf("PASS test_n3_strided_contracts\n");
}

/* Attention, multi-head attention, embedding, positional encoding, rand. */
static void test_n3_sequence_contracts(void) {
    /* MULTIHEAD: scores were allocated hd x hd but filled seq x seq, so
     * any seq > hd overran the heap block. d_model 2 over 2 heads (hd 1)
     * with 8 tokens: now a valid call that succeeds. */
    { FeTensor *x = N3F(1, 8, 2), *w = N3F(2, 2), *o = N3F(1, 8, 2);
      for (int i = 0; i < 16; i++) ((float *)x->data)[i] = 0.1f * (float)i;
      for (int i = 0; i < 4; i++) ((float *)w->data)[i] = (i % 3 == 0) ? 1.0f : 0.0f;
      assert(fe_multihead_attention(x, w, w, w, w, o, 2) == FE_OK);
      for (int i = 0; i < 16; i++) assert(isfinite(((float *)o->data)[i]));
      n3_free(); }
    { FeTensor *x = N3F(1, 2, 4), *w = N3F(4, 4), *o = N3S(1, 2, 4);
      n3_done(fe_multihead_attention(x, w, w, w, w, o, 2), FE_ERR_SHAPE, "mha out nbytes"); }
    { FeTensor *x = N3F(1, 2, 4), *w = N3F(4, 4), *ws = N3S(4, 4), *o = N3F(1, 2, 4);
      n3_done(fe_multihead_attention(x, w, ws, w, w, o, 2), FE_ERR_SHAPE, "mha Wk nbytes"); }
    /* ATTENTION. */
    { FeTensor *q = N3F(4, 4), *o = N3S(4, 4);
      n3_done(fe_attention(q, q, q, o), FE_ERR_SHAPE, "attention out nbytes"); }
    { FeTensor *q = N3F(4, 4), *v = N3S(4, 4), *o = N3F(4, 4);
      n3_done(fe_attention(q, q, v, o), FE_ERR_SHAPE, "attention V nbytes"); }
    { FeTensor *q = N3F(4, 4), *o = N3F(4, 4, 1);  /* out rank was not compared */
      n3_done(fe_attention(q, q, q, o), FE_ERR_SHAPE, "attention out rank"); }
    /* seq * seq * 4 as a size_t product wrapped to 0 on a 32-bit target
     * (seq 65536) and the scores went into a 0-byte block. On 64-bit the
     * 16 GiB request is real, so this runs where size_t is 32 bits. */
    if (sizeof(size_t) < 8) {
        FeTensor *q = N3F(65536, 1), *o = N3F(65536, 1);
        n3_done(fe_attention(q, q, q, o), FE_ERR_SHAPE, "attention scores wrap");
    }
    /* EMBEDDING: each buffer's nbytes; an index out of range is found
     * before any row is written. */
    { FeTensor *ix = n3(DTYPE_INT32, 2, (int[]){1, 4}); memset(ix->data, 0, ix->nbytes);
      FeTensor *tab = N3F(4, 8), *o = N3S(1, 4, 8);
      FeStatus s = fe_embedding(ix, tab, o);
      memset(ix->data, 0x5A, ix->nbytes);
      n3_done(s, FE_ERR_SHAPE, "embedding out nbytes"); }
    { FeTensor *ix = n3(DTYPE_INT32, 2, (int[]){1, 4}); memset(ix->data, 0, ix->nbytes);
      ((int32_t *)ix->data)[3] = 3;
      FeTensor *tab = N3S(4, 8), *o = N3F(1, 4, 8);
      FeStatus s = fe_embedding(ix, tab, o);
      memset(ix->data, 0x5A, ix->nbytes);
      n3_done(s, FE_ERR_SHAPE, "embedding table nbytes"); }
    { FeTensor *ix = n3(DTYPE_INT32, 2, (int[]){1, 4}); memset(ix->data, 0, ix->nbytes);
      ((int32_t *)ix->data)[3] = 4;                 /* vocab is 4 */
      FeTensor *tab = N3F(4, 8), *o = N3F(1, 4, 8);
      FeStatus s = fe_embedding(ix, tab, o);
      memset(ix->data, 0x5A, ix->nbytes);
      n3_done(s, FE_ERR_BOUNDS, "embedding late bad index"); }
    /* POSITIONAL ENCODING, RAND. */
    { FeTensor *in = N3F(1, 4, 8), *o = N3S(1, 4, 8);
      n3_done(fe_positional_encoding(in, o), FE_ERR_SHAPE, "posenc out nbytes"); }
    { FeTensor *o = N3S(16);
      n3_done(fe_rand_uniform(o, 0.0f, 1.0f, 7), FE_ERR_SHAPE, "rand_uniform nbytes"); }
    { FeTensor *o = N3S(16);
      n3_done(fe_rand_normal(o, 0.0f, 1.0f, 7), FE_ERR_SHAPE, "rand_normal nbytes"); }
    printf("PASS test_n3_sequence_contracts (size_t is %u bits)\n",
           (unsigned)(sizeof(size_t) * 8));
}

#ifndef FERRITE_NO_QUANT
/* The quantization kernels, the INT8/INT16 engine path included. */
static void test_n3_quant_contracts(void) {
    float sc[16];
    for (int i = 0; i < 16; i++) sc[i] = 0.01f;
    for (int w = 0; w < 2; w++) {
        FeTensor *A  = w == 0 ? N3S(4, 4) : N3F(4, 4);
        FeTensor *Wq = n3(DTYPE_INT8, 2, (int[]){4, 16});
        FeTensor *C  = w == 1 ? N3S(4, 16) : N3F(4, 16);
        n3_done(fe_matmul_int8_dyn(A, Wq, sc, C), FE_ERR_SHAPE, "matmul_int8_dyn nbytes");
    }
    { /* A weight whose shape claims 4 x 16 over a 4 x 15 block. */
      FeTensor *A = N3F(4, 4), *Wq = n3(DTYPE_INT8, 2, (int[]){4, 15}), *C = N3F(4, 16);
      Wq->shape[1] = 16; Wq->strides[0] = 16;
      FeStatus s = fe_matmul_int8_dyn(A, Wq, sc, C);
      n3_done(s, FE_ERR_SHAPE, "matmul_int8_dyn weight nbytes"); }
    { FeTensor *A = N3F(4, 4), *Wq = n3(DTYPE_INT16, 2, (int[]){4, 16}), *C = N3S(4, 16);
      n3_done(fe_matmul_int16_dyn(A, Wq, sc, C), FE_ERR_SHAPE, "matmul_int16_dyn nbytes"); }
    { FeTensor *A = N3F(1, 4), *b = N3F(4), *C = N3F(1, 4);
      n3_done(fe_linear_int8(A, NULL, sc, b, C), FE_ERR_NULL, "linear_int8 NULL weight"); }
    { FeTensor *A = N3F(1, 4), *Wq = n3(DTYPE_INT8, 2, (int[]){4, 4}), *b = N3S(4), *C = N3F(1, 4);
      n3_done(fe_linear_int8(A, Wq, sc, b, C), FE_ERR_SHAPE, "linear_int8 bias nbytes"); }
    { FeTensor *A = N3F(1, 4), *Wq = n3(DTYPE_INT16, 2, (int[]){4, 4}), *b = N3S(4), *C = N3F(1, 4);
      n3_done(fe_linear_int16_static(A, Wq, sc, b, 0.5f, C), FE_ERR_SHAPE,
              "linear_int16_static bias nbytes"); }
    { FeQuantParams p; FeTensor *in = N3F(64), *o = n3(DTYPE_INT8, 1, (int[]){1});
      o->shape[0] = 64;                           /* one byte backing 64 */
      FeStatus s = fe_quantize(in, o, &p); o->shape[0] = 1;
      n3_done(s, FE_ERR_SHAPE, "quantize out nbytes"); }
    { FeQuantParams p = {0.5f, 0}; FeTensor *in = n3(DTYPE_INT8, 1, (int[]){16}), *o = N3S(16);
      n3_done(fe_dequantize(in, &p, o), FE_ERR_SHAPE, "dequantize out nbytes"); }
    { FeTensor *A = N3F(4, 4), *B = N3F(4, 4), *C = N3S(4, 4);
      n3_done(fe_matmul_int8(A, B, C), FE_ERR_SHAPE, "matmul_int8 C nbytes"); }
    printf("PASS test_n3_quant_contracts\n");
}
#endif

/* --- graph --- */

static void test_graph_contract(void) {
    FeGraph g;
    memset(&g, 0, sizeof(g));

    /* Validate: node referencing a tensor outside the registry. */
    int t_in = fe_graph_add_tensor(&g, "in", DTYPE_FLOAT32, 1, (int[]){4}, 0);
    int t_out = fe_graph_add_tensor(&g, "out", DTYPE_FLOAT32, 1, (int[]){4}, 0);
    assert(t_in == 0 && t_out == 1);
    int bad_ref[] = {7};
    fe_graph_add_node(&g, "bad", FE_OP_RELU, &t_in, 1, bad_ref, 1);
    assert(fe_graph_validate(&g) == FE_ERR_BOUNDS);

    /* Cycle: A produces t0 consumed by B, B produces t1 consumed by A. */
    FeGraph cyc;
    memset(&cyc, 0, sizeof(cyc));
    int c0 = fe_graph_add_tensor(&cyc, "t0", DTYPE_FLOAT32, 1, (int[]){4}, 0);
    int c1 = fe_graph_add_tensor(&cyc, "t1", DTYPE_FLOAT32, 1, (int[]){4}, 0);
    fe_graph_add_node(&cyc, "a", FE_OP_RELU, &c1, 1, &c0, 1);
    fe_graph_add_node(&cyc, "b", FE_OP_RELU, &c0, 1, &c1, 1);
    assert(fe_graph_topo_sort(&cyc) == FE_ERR_SHAPE);

    /* Planner refuses an un-sorted graph. */
    assert(fe_plan_memory(&g, &(FePlan){0}) == FE_ERR_SHAPE);
    printf("PASS test_graph_contract\n");
}

/* --- planner --- */

static void test_planner_contract(void) {
    /* Valid MLP graph (matmul + add), sorted, then plan-apply against an
     * undersized buffer. */
    FeGraph g;
    memset(&g, 0, sizeof(g));
    int t_in  = fe_graph_add_tensor(&g, "in", DTYPE_FLOAT32, 2, (int[]){1, 4}, 0);
    int t_w   = fe_graph_add_tensor(&g, "w",  DTYPE_FLOAT32, 2, (int[]){4, 3}, 1);
    int t_b   = fe_graph_add_tensor(&g, "b",  DTYPE_FLOAT32, 1, (int[]){3}, 1);
    int t_m   = fe_graph_add_tensor(&g, "m",  DTYPE_FLOAT32, 2, (int[]){1, 3}, 0);
    int t_y   = fe_graph_add_tensor(&g, "y",  DTYPE_FLOAT32, 2, (int[]){1, 3}, 0);
    int lin_in[2] = {t_in, t_w};
    int relu_in[2] = {t_m, t_b};
    fe_graph_add_node(&g, "lin", FE_OP_LINEAR, lin_in, 2, &t_m, 1);
    fe_graph_add_node(&g, "bias", FE_OP_ADD, relu_in, 2, &t_y, 1);
    fe_graph_add_node(&g, "out", FE_OP_OUTPUT, &t_y, 1, NULL, 0);
    assert(fe_graph_topo_sort(&g) == FE_OK);

    FePlan plan;
    assert(fe_plan_memory(&g, &plan) == FE_OK);

    /* Undersized data region must be rejected, not silently overflow. */
    unsigned char tiny[8];
    FeArena meta;
    fe_arena_init(&meta, tiny, sizeof(tiny));
    assert(fe_plan_apply(&g, &plan, tiny, sizeof(tiny), &meta) == FE_ERR_NOMEM);
    printf("PASS test_planner_contract (%zu B activations)\n",
           plan.total_activation_bytes);
}

/* --- serialization --- */

static void test_ser_contract(void) {
    assert(fe_tensor_save(NULL, "tests/error_contract.ftn") == FE_ERR_NULL);

    int s4[] = {4};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 1, s4);
    assert(t);
    assert(fe_tensor_save(t, "tests/error_contract.ftn") == FE_OK);

    FeTensor *out = NULL;
    assert(fe_tensor_load("tests/no_such_file_xyz.ftn", &out) != FE_OK);
    assert(out == NULL);   /* untouched on failure */

    /* Corrupt: wrong magic. */
    FILE *f = fopen("tests/error_contract_bad.ftn", "wb");
    fwrite("XYZZ", 1, 4, f);
    fclose(f);
    assert(fe_tensor_load("tests/error_contract_bad.ftn", &out) != FE_OK);
    assert(out == NULL);

    fe_tensor_free(t);
    remove("tests/error_contract.ftn");
    remove("tests/error_contract_bad.ftn");
    printf("PASS test_ser_contract\n");
}

/* --- runtime + FEMD --- */

static void test_runtime_contract(void) {
    assert(fe_runtime_run(NULL, NULL, NULL) == FE_ERR_NULL);

    /* FEMD save/load/run NULL args. */
    assert(fe_model_save(NULL, NULL, NULL, 0, 0) == FE_ERR_NULL);
    assert(fe_model_load(NULL, NULL, NULL) == FE_ERR_NULL);
    assert(fe_model_run(NULL, NULL, NULL, NULL, NULL) == FE_ERR_NULL);
    printf("PASS test_runtime_contract\n");
}

static void test_onnx_contract(void) {
    /* Load failure must be loud, not a silent partial graph. */
    FeGraph g;
    FeArena wa;
    unsigned char buf[4096];
    fe_arena_init(&wa, buf, sizeof(buf));
    assert(fe_onnx_load(&g, &wa, "tests/does_not_exist.onnx") != FE_OK);
    printf("PASS test_onnx_contract\n");
}

int main(void) {
    test_tensor_contract();
    test_arena_contract();
    test_ops_contract();
    test_relu_contract();
    test_n3_elementwise_contracts();
    test_n3_bias_contracts();
    test_n3_matmul_contracts();
    test_n3_conv_contracts();
    test_n3_pool_norm_contracts();
    test_n3_strided_contracts();
    test_n3_sequence_contracts();
#ifndef FERRITE_NO_QUANT
    test_n3_quant_contracts();
#endif
    test_graph_contract();
    test_planner_contract();
    test_ser_contract();
    test_runtime_contract();
    test_onnx_contract();
    printf("ALL ERROR-CONTRACT TESTS PASSED\n");
    return 0;
}