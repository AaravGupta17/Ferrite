#include <stdio.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include "../core/tensor.h"
#include "../core/fp16.h"

static void test_alloc_strides(void) {
    int shape[] = {3, 4};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape);
    assert(t != NULL);
    assert(t->strides[0] == 4);
    assert(t->strides[1] == 1);
    assert(t->owns_data == true);
    fe_tensor_free(t);
    printf("PASS test_alloc_strides\n");
}

static void test_transpose_no_copy(void) {
    int shape[] = {3, 4};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape);
    FeTensor *tr = fe_tensor_transpose(t, 0, 1);

    assert(tr->data == t->data);       /* same buffer, no copy */
    assert(tr->shape[0]   == 4);
    assert(tr->shape[1]   == 3);
    assert(tr->strides[0] == 1);
    assert(tr->strides[1] == 4);
    assert(tr->owns_data  == false);

    fe_tensor_free(tr);
    fe_tensor_free(t);
    printf("PASS test_transpose_no_copy\n");
}

static void test_reshape(void) {
    int shape[] = {12};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 1, shape);

    int new_shape[] = {3, 4};
    FeTensor *r = fe_tensor_reshape(t, 2, new_shape);
    assert(r != NULL);
    assert(r->shape[0] == 3);
    assert(r->shape[1] == 4);
    assert(r->data == t->data);   /* view, no copy */

    fe_tensor_free(r);
    fe_tensor_free(t);
    printf("PASS test_reshape\n");
}


static void test_slice(void) {
    int shape[] = {4, 3};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape);
    for (int i = 0; i < 12; i++) ((float *)t->data)[i] = (float)i;

    FeTensor *s = fe_tensor_slice(t, 0, 1, 2);   /* rows 1..2 of a 4x3 tensor */
    assert(s->shape[0] == 2 && s->shape[1] == 3);

    int idx[] = {0, 0};
    assert(fe_tensor_get_f32(s, idx) == 3.0f);   /* row 1, col 0 of original = element 3 */
    idx[0] = 1; idx[1] = 2;
    assert(fe_tensor_get_f32(s, idx) == 8.0f);   /* row 2, col 2 of original = element 8 */

    fe_tensor_free(s);
    fe_tensor_free(t);
    printf("test_slice passed\n");
}

static void test_slice_noncontiguous(void) {
    /* Slicing a transposed (non-contiguous) tensor must shift the data
     * pointer by `start * strides[axis]` and keep the parent's strides —
     * the view still reads through the transposed layout. */
    int shape[] = {2, 3};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape);
    for (int i = 0; i < 6; i++) ((float *)t->data)[i] = (float)i;
    /* A[0] = 0 1 2 ; A[1] = 3 4 5, strides {3,1} */
    FeTensor *tr = fe_tensor_transpose(t, 0, 1);
    /* T shape {3,2}, strides {1,3}: T = [0 3; 1 4; 2 5] */

    /* Outer-axis slice: T[1:2, :] = [1 4] — non-contiguous in memory
     * (elements at byte offsets 4 and 16). */
    FeTensor *s1 = fe_tensor_slice(tr, 0, 1, 1);
    assert(s1->shape[0] == 1 && s1->shape[1] == 2);
    assert(s1->strides[0] == 1 && s1->strides[1] == 3);
    assert((char *)s1->data == (char *)t->data + 4);   /* start * stride0 * 4 */
    int idx[] = {0, 0};
    assert(fe_tensor_get_f32(s1, idx) == 1.0f);
    idx[1] = 1;
    assert(fe_tensor_get_f32(s1, idx) == 4.0f);
    fe_tensor_free(s1);

    /* Inner-axis slice: T[:, 1:2] = [3; 4; 5] (single column of the view). */
    FeTensor *s2 = fe_tensor_slice(tr, 1, 1, 1);
    assert(s2->shape[0] == 3 && s2->shape[1] == 1);
    assert(s2->strides[0] == 1 && s2->strides[1] == 3);
    assert((char *)s2->data == (char *)t->data + 1 * 3 * 4);   /* start*stride1*4 */
    int i2[] = {2, 0};
    assert(fe_tensor_get_f32(s2, i2) == 5.0f);
    fe_tensor_free(s2);

    fe_tensor_free(tr);
    fe_tensor_free(t);
    printf("PASS test_slice_noncontiguous\n");
}

static void test_int_dtype_sizing(void) {
    /* Strides are element counts for every dtype; nbytes must scale with
     * fe_dtype_size. INT8/INT32/FLOAT64 are exercised here explicitly. */
    int shape[] = {3, 5};

    FeTensor *i8 = fe_tensor_alloc(DTYPE_INT8, 2, shape);
    FeTensor *i32 = fe_tensor_alloc(DTYPE_INT32, 2, shape);
    FeTensor *f64 = fe_tensor_alloc(DTYPE_FLOAT64, 2, shape);
    assert(i8 && i32 && f64);
    assert(fe_dtype_size(DTYPE_INT8) == 1 && fe_dtype_size(DTYPE_INT32) == 4 &&
           fe_dtype_size(DTYPE_FLOAT64) == 8);
    assert(i8->nbytes == 15);    /* 15 * 1 */
    assert(i32->nbytes == 60);   /* 15 * 4 */
    assert(f64->nbytes == 120);  /* 15 * 8 */
    assert(i32->strides[0] == 5 && i32->strides[1] == 1);
    assert(fe_tensor_numel(i32) == 15);

    /* fe_tensor_copy is dtype-preserving and must round-trip INT32. */
    for (int i = 0; i < 15; i++) ((int32_t *)i32->data)[i] = i * 1000;
    FeTensor *dst = fe_tensor_alloc(DTYPE_INT32, 2, shape);
    assert(fe_tensor_copy(dst, i32) == FE_OK);
    assert(memcmp(dst->data, i32->data, 60) == 0);
    assert(fe_tensor_copy(dst, f64) == FE_ERR_DTYPE);   /* dtype mismatch */

    fe_tensor_free(i8); fe_tensor_free(i32); fe_tensor_free(f64);
    fe_tensor_free(dst);
    printf("PASS test_int_dtype_sizing\n");
}

static void test_broadcast(void) {
    int shape[] = {1, 3};                 /* a "row" of 3 values */
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape);
    ((float *)t->data)[0] = 10.0f;
    ((float *)t->data)[1] = 20.0f;
    ((float *)t->data)[2] = 30.0f;

    int target[] = {4, 3};
    FeTensor *b = fe_tensor_broadcast_to(t, 2, target);
    assert(b != NULL);
    assert(b->shape[0] == 4 && b->shape[1] == 3);
    assert(b->strides[0] == 0);   /* broadcast axis */
    assert(b->strides[1] == t->strides[1]);

    /* Every "row" should read back the same 10/20/30 */
    for (int row = 0; row < 4; row++) {
        int idx[] = {row, 1};
        assert(fe_tensor_get_f32(b, idx) == 20.0f);
    }

    fe_tensor_free(b);
    fe_tensor_free(t);
    printf("PASS test_broadcast\n");
}

static void test_broadcast_view_equals_copy(void) {
    /* A stride==0 broadcast view must behave identically to its
     * materialized copy. This is the invariant kernels rely on. */
    int shape[] = {1, 3};
    FeTensor *t  = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape);
    ((float *)t->data)[0] = 1.0f;
    ((float *)t->data)[1] = 2.0f;
    ((float *)t->data)[2] = 3.0f;

    int target[] = {4, 3};
    FeTensor *b = fe_tensor_broadcast_to(t, 2, target);
    assert(b->strides[0] == 0);            /* view, not a copy */
    assert(b->owns_data == false);
    assert(b->data == t->data);

    /* Materialize: fe_tensor_contiguous copies to a dense buffer. */
    FeTensor *materialized = fe_tensor_contiguous(b);
    assert(materialized != NULL);
    assert(materialized->strides[0] == 3);  /* dense, not broadcast */
    assert(materialized->strides[1] == 1);
    assert(materialized->owns_data == true);

    /* The dense copy must reproduce the broadcast pattern:
     * each row is [1,2,3]. */
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 3; c++)
            assert(((float *)materialized->data)[r * 3 + c] == (float)(c + 1));

    fe_tensor_free(b);
    fe_tensor_free(materialized);
    fe_tensor_free(t);
    printf("PASS test_broadcast_view_equals_copy\n");
}

static void test_numel_and_contiguous(void) {
    int shape[] = {2, 3, 4};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 3, shape);
    assert(fe_tensor_numel(t) == 24);
    assert(fe_tensor_is_contiguous(t) == true);

    /* A transpose makes it non-contiguous. */
    FeTensor *tr = fe_tensor_transpose(t, 0, 2);
    assert(fe_tensor_is_contiguous(tr) == false);
    assert(fe_tensor_numel(tr) == 24);   /* numel unchanged by view */

    fe_tensor_free(tr);
    fe_tensor_free(t);
    printf("PASS test_numel_and_contiguous\n");
}

static void test_copy_ownership(void) {
    /* fe_tensor_copy writes into a caller-allocated output. */
    int shape[] = {2, 3};
    FeTensor *src = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape);
    FeTensor *dst = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape);
    for (int i = 0; i < 6; i++) ((float *)src->data)[i] = (float)(i + 1);

    assert(fe_tensor_copy(dst, src) == FE_OK);
    for (int i = 0; i < 6; i++)
        assert(((float *)dst->data)[i] == (float)(i + 1));

    /* Element-count mismatch must fail, not silently truncate. */
    int bad_shape[] = {3, 3};   /* 9 elements vs src's 6 */
    FeTensor *bad = fe_tensor_alloc(DTYPE_FLOAT32, 2, bad_shape);
    assert(fe_tensor_copy(bad, src) == FE_ERR_SHAPE);

    fe_tensor_free(src); fe_tensor_free(dst); fe_tensor_free(bad);
    printf("PASS test_copy_ownership\n");
}

static void test_reshape_noncontiguous_fails(void) {
    int shape[] = {3, 4};
    FeTensor *t  = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape);
    FeTensor *tr = fe_tensor_transpose(t, 0, 1);  /* non-contiguous */

    int new_shape[] = {12};
    FeTensor *r = fe_tensor_reshape(tr, 1, new_shape);
    assert(r == NULL);   /* must fail */

    fe_tensor_free(tr);
    fe_tensor_free(t);
    printf("PASS test_reshape_noncontiguous_fails\n");
}

static void test_get_set_after_transpose(void) {
    int shape[] = {3, 4};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape);

    /* Fill with row*10 + col */
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 4; j++) {
            int idx[] = {i, j};
            fe_tensor_set_f32(t, idx, (float)(i * 10 + j));
        }
    }

    FeTensor *tr = fe_tensor_transpose(t, 0, 1);  /* 4x3 view */

    /* tr[2][1] should equal t[1][2] = 1*10+2 = 12 */
    int idx[] = {2, 1};
    float val = fe_tensor_get_f32(tr, idx);
    assert(val == 12.0f);

    fe_tensor_free(tr);
    fe_tensor_free(t);
    printf("PASS test_get_set_after_transpose\n");
}

static void test_allclose(void) {
    int shape[] = {2, 2};
    FeTensor *a = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape);
    FeTensor *b = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape);

    for (int i = 0; i < 4; i++) {
        ((float *)a->data)[i] = (float)i;
        ((float *)b->data)[i] = (float)i + 0.0001f;   /* tiny diff */
    }

    assert(fe_tensor_allclose(a, b, 0.001f) == true);
    assert(fe_tensor_allclose(a, b, 0.00001f) == false);

    int shape2[] = {2, 3};
    FeTensor *c = fe_tensor_alloc(DTYPE_FLOAT32, 2, shape2);
    assert(fe_tensor_allclose(a, c, 0.1f) == false);   /* shape mismatch */

    fe_tensor_free(a);
    fe_tensor_free(b);
    fe_tensor_free(c);
    printf("PASS test_allclose\n");
}

static void test_float64(void) {
    /* The dtype enum must cover float64 with the correct element size,
     * and the tensor machinery (alloc, contiguous repack, copy) must
     * treat it as an opaque 8-byte element just like any other dtype. */
    assert(fe_dtype_size(DTYPE_FLOAT64) == 8);

    int shape[] = {2, 3};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT64, 2, shape);
    assert(t != NULL);
    assert(t->dtype == DTYPE_FLOAT64);
    assert(t->nbytes == 2 * 3 * 8);

    for (int i = 0; i < 6; i++)
        ((double *)t->data)[i] = 0.5 * i;

    /* Copy preserves bytes across dtypes. */
    FeTensor *u = fe_tensor_alloc(DTYPE_FLOAT64, 2, shape);
    assert(fe_tensor_copy(u, t) == FE_OK);
    for (int i = 0; i < 6; i++)
        assert(((double *)u->data)[i] == 0.5 * i);

    fe_tensor_free(u);
    fe_tensor_free(t);
    printf("PASS test_float64\n");
}

/*
 * Stage 15: FP16 storage support. DTYPE_FLOAT16 is a storage format —
 * compute happens in FP32 after upconvert. Check known bit patterns, the
 * dtype size, and a bulk round-trip against a host-side oracle sweep.
 */
static void test_fp16_roundtrip(void) {
    assert(fe_dtype_size(DTYPE_FLOAT16) == 2);

    /* Exact representable values: bit pattern + round-trip. */
    struct { float v; uint16_t bits; } cases[] = {
        {  1.0f, 0x3C00 }, { -2.0f, 0xC000 }, {  0.5f, 0x3800 },
        {  0.0f, 0x0000 }, { -0.0f, 0x8000 }, { 65504.0f, 0x7BFF },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        uint16_t h = fe_f32_to_fp16(cases[i].v);
        assert(h == cases[i].bits);
        float back = fe_fp16_to_f32(h);
        assert(back == cases[i].v);
    }

    /* Inf saturates to half Inf; NaN keeps the NaN class. */
    assert(fe_f32_to_fp16((float)INFINITY) == 0x7C00);
    assert(fe_f32_to_fp16(-(float)INFINITY) == 0xFC00);
    assert((fe_f32_to_fp16((float)NAN) & 0x7C00) == 0x7C00);

    /* Sweep values through round-trip; FP16 precision <= 2^-10 relative. */
    float vals[] = {0.1f, 0.333f, 3.14159f, 100.0f, -42.5f, 1.0e-4f, 6.1e-5f};
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); i++) {
        float back = fe_fp16_to_f32(fe_f32_to_fp16(vals[i]));
        float rel = back != 0.0f ? fabsf(back - vals[i]) / fabsf(vals[i]) : 0.0f;
        assert(rel < 0.000978f);           /* 2^-10 + slack */
    }

    /* Bulk conversion with matched position (in place tolerant). */
    float src[4] = {1.0f, 2.0f, -3.5f, 0.25f};
    uint16_t hb[4];
    float dst[4];
    fe_f32_to_fp16_buf(src, hb, 4);
    fe_fp16_to_f32_buf(hb, dst, 4);
    for (int i = 0; i < 4; i++) assert(dst[i] == src[i]);
    printf("PASS test_fp16_roundtrip\n");
}

static void test_bf16_roundtrip(void) {
    assert(fe_dtype_size(DTYPE_BFLOAT16) == 2);

    /* BF16 keeps the FP32 exponent, 8 mantissa bits. Exact values. */
    struct { float v; uint16_t bits; } bcases[] = {
        {  1.0f, 0x3F80 }, { -2.0f, 0xC000 }, {  0.5f, 0x3F00 },
        {  0.0f, 0x0000 }, { -0.0f, 0x8000 },
    };
    for (size_t i = 0; i < sizeof(bcases) / sizeof(bcases[0]); i++) {
        uint16_t b = fe_f32_to_bf16(bcases[i].v);
        assert(b == bcases[i].bits);
        assert(fe_bf16_to_f32(b) == bcases[i].v);
    }

    /* 3.14159f = 0x40490FDB -> bf16 0x4049 (RNE on low 16 bits: 0x0FDB). */
    assert(fe_f32_to_bf16(3.14159f) == 0x4049);
    assert(fe_f32_to_bf16((float)INFINITY) == 0x7F80);

    /* 8 mantissa bits -> relative error <= 2^-8. */
    float bvals[] = {0.1f, 0.333f, 100.0f, -42.5f, 1.0e-4f, 65536.0f};
    for (size_t i = 0; i < sizeof(bvals) / sizeof(bvals[0]); i++) {
        float back = fe_bf16_to_f32(fe_f32_to_bf16(bvals[i]));
        float rel = back != 0.0f ? fabsf(back - bvals[i]) / fabsf(bvals[i]) : 0.0f;
        assert(rel < 0.0039f);              /* 2^-8 + slack */
    }

    float src[4] = {1.0f, 2.0f, -3.5f, 0.25f};
    uint16_t bb[4];
    float dst[4];
    fe_f32_to_bf16_buf(src, bb, 4);
    fe_bf16_to_f32_buf(bb, dst, 4);
    for (int i = 0; i < 4; i++) assert(dst[i] == src[i]);
    printf("PASS test_bf16_roundtrip\n");
}

/* ---- F-05: shape validation and checked arithmetic ---------------------- */

#define SENTINEL ((size_t)0xC0FFEEu)

/* fe_shape_bytes must reject (want) and leave *nbytes untouched; the
 * constructors must return NULL for the same input. */
static void expect_rejected(FeDtype dt, int ndim, const int *shape, FeStatus want) {
    static float buf[4];
    size_t nb = SENTINEL;
    assert(fe_shape_bytes(dt, ndim, shape, &nb) == want);
    assert(nb == SENTINEL);
    assert(fe_tensor_alloc(dt, ndim, shape) == NULL);
    assert(fe_tensor_from_data(buf, dt, ndim, shape) == NULL);
}

static size_t shape_bytes_ok(FeDtype dt, int ndim, const int *shape) {
    size_t nb = SENTINEL;
    assert(fe_shape_bytes(dt, ndim, shape, &nb) == FE_OK);
    return nb;
}

static void test_shape_rank_validation(void) {
    /* Larger than any rank tried, so a bad rank can only fail in the code
     * under test, never in this array. */
    int shape[FERRITE_MAX_DIMS + 1];
    for (int i = 0; i <= FERRITE_MAX_DIMS; i++) shape[i] = 2;

    const int bad[] = {INT_MIN, -1, 0, FERRITE_MAX_DIMS + 1, INT_MAX};
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++)
        expect_rejected(DTYPE_FLOAT32, bad[i], shape, FE_ERR_SHAPE);

    /* Both ends of the supported range still work. */
    assert(shape_bytes_ok(DTYPE_FLOAT32, 1, shape) == 8);
    FeTensor *t = fe_tensor_alloc(DTYPE_INT8, FERRITE_MAX_DIMS, shape);
    assert(t && t->ndim == FERRITE_MAX_DIMS);
    assert(t->nbytes == (size_t)1 << FERRITE_MAX_DIMS);
    assert(t->strides[FERRITE_MAX_DIMS - 1] == 1 && t->strides[0] == 1 << (FERRITE_MAX_DIMS - 1));
    fe_tensor_free(t);

    /* NULL pointers and unknown dtypes. */
    size_t nb = SENTINEL;
    assert(fe_shape_bytes(DTYPE_FLOAT32, 2, NULL, &nb) == FE_ERR_NULL && nb == SENTINEL);
    assert(fe_shape_bytes(DTYPE_FLOAT32, 2, shape, NULL) == FE_ERR_NULL);
    assert(fe_tensor_alloc(DTYPE_FLOAT32, 2, NULL) == NULL);
    expect_rejected((FeDtype)99, 2, shape, FE_ERR_DTYPE);
    expect_rejected((FeDtype)-1, 2, shape, FE_ERR_DTYPE);
    printf("PASS test_shape_rank_validation\n");
}

static void test_shape_dims_validation(void) {
    /* Zero extents are valid: 0 bytes, ordinary strides, a usable tensor. */
    int z[] = {0, 4};
    assert(shape_bytes_ok(DTYPE_FLOAT32, 2, z) == 0);
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 2, z);
    assert(t && t->data && t->nbytes == 0 && t->owns_data);
    assert(t->strides[0] == 4 && t->strides[1] == 1);
    assert(fe_tensor_numel(t) == 0 && fe_tensor_is_contiguous(t));
    fe_tensor_free(t);
    int zm[] = {3, 0, 5};
    t = fe_tensor_alloc(DTYPE_INT32, 3, zm);
    assert(t && t->nbytes == 0 && t->strides[0] == 0 && t->strides[1] == 5 && t->strides[2] == 1);
    fe_tensor_free(t);

    /* Negative extents, alone or next to a zero that would hide them. */
    int n1[] = {-1}, n2[] = {4, -1}, n3[] = {INT_MIN, 2}, n4[] = {0, -3}, n5[] = {-2, -2};
    expect_rejected(DTYPE_FLOAT32, 1, n1, FE_ERR_SHAPE);
    expect_rejected(DTYPE_FLOAT32, 2, n2, FE_ERR_SHAPE);
    expect_rejected(DTYPE_FLOAT32, 2, n3, FE_ERR_SHAPE);
    expect_rejected(DTYPE_FLOAT32, 2, n4, FE_ERR_SHAPE);
    expect_rejected(DTYPE_FLOAT32, 2, n5, FE_ERR_SHAPE);   /* product +4 */

    /* Ordinary shapes, every dtype size. */
    int s[] = {2, 3, 4};
    assert(shape_bytes_ok(DTYPE_FLOAT32, 3, s) == 96);
    assert(shape_bytes_ok(DTYPE_INT8, 3, s) == 24);
    assert(shape_bytes_ok(DTYPE_FLOAT16, 3, s) == 48);
    assert(shape_bytes_ok(DTYPE_FLOAT64, 3, s) == 192);
    printf("PASS test_shape_dims_validation\n");
}

static void test_shape_count_and_stride_limits(void) {
    /* Element count: the largest int is accepted, one past it is not.
     * (Shape-level only: nothing this large is allocated.) */
    int m[] = {INT_MAX};
    assert(shape_bytes_ok(DTYPE_INT8, 1, m) == (size_t)INT_MAX);
    int a_ok[] = {65535, 32768}, a_bad[] = {65536, 32768};          /* 2^31 - 32768, 2^31 */
    int b_ok[] = {46340, 46341}, b_bad[] = {46341, 46341};
    int c_ok[] = {2, 1073741823}, c_bad[] = {2, 1073741824};        /* 2^31 - 2, 2^31 */
    int d_ok[] = {16, 16, 16, 16, 16, 16, 16, 7};                    /* 7 * 2^28 */
    int d_bad[] = {16, 16, 16, 16, 16, 16, 16, 8};                   /* 2^31 */
    int e_bad[] = {65536, 65536};                                    /* 2^32: wraps to 0 */
    assert(shape_bytes_ok(DTYPE_INT8, 2, a_ok) == (size_t)2147450880u);
    assert(shape_bytes_ok(DTYPE_INT8, 2, b_ok) == (size_t)2147441940u);
    assert(shape_bytes_ok(DTYPE_INT8, 2, c_ok) == (size_t)2147483646u);
    expect_rejected(DTYPE_INT8, 2, a_bad, FE_ERR_SHAPE);
    expect_rejected(DTYPE_INT8, 2, b_bad, FE_ERR_SHAPE);
    expect_rejected(DTYPE_INT8, 2, c_bad, FE_ERR_SHAPE);
    expect_rejected(DTYPE_FLOAT32, 2, e_bad, FE_ERR_SHAPE);
#if FERRITE_MAX_DIMS >= 8
    assert(shape_bytes_ok(DTYPE_INT8, 8, d_ok) == (size_t)7 << 28);
    expect_rejected(DTYPE_INT8, 8, d_bad, FE_ERR_SHAPE);
#else
    (void)d_ok; (void)d_bad;
#endif

    /* Strides: a zero extent makes the count 0, but the other strides must
     * still fit in int. {0, 65536, 32768} would need strides[0] = 2^31. */
    int s_bad[] = {0, 65536, 32768}, s_ok[] = {0, 65535, 32768};
    expect_rejected(DTYPE_FLOAT32, 3, s_bad, FE_ERR_SHAPE);
    assert(shape_bytes_ok(DTYPE_FLOAT32, 3, s_ok) == 0);
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 3, s_ok);
    assert(t && t->nbytes == 0);
    assert(t->strides[0] == 2147450880 && t->strides[1] == 32768 && t->strides[2] == 1);
    fe_tensor_free(t);

    /* Byte count: fe_dtype_size * count must fit in size_t. With count <=
     * INT_MAX that can only fail where size_t is 32 bits. */
#if SIZE_MAX <= UINT32_MAX
    int f_ok[] = {536870911}, f_bad[] = {536870912};    /* 8 * 2^29 = 2^32 */
    int g_ok[] = {1073741823}, g_bad[] = {1073741824};  /* 4 * 2^30 = 2^32 */
    assert(shape_bytes_ok(DTYPE_FLOAT64, 1, f_ok) == (size_t)4294967288u);
    assert(shape_bytes_ok(DTYPE_FLOAT32, 1, g_ok) == (size_t)4294967292u);
    expect_rejected(DTYPE_FLOAT64, 1, f_bad, FE_ERR_SHAPE);
    expect_rejected(DTYPE_FLOAT32, 1, g_bad, FE_ERR_SHAPE);
    expect_rejected(DTYPE_FLOAT64, 1, m, FE_ERR_SHAPE);
#else
    assert((size_t)INT_MAX * 8u / 8u == (size_t)INT_MAX);   /* cannot wrap here */
    assert(shape_bytes_ok(DTYPE_FLOAT64, 1, m) == (size_t)INT_MAX * 8u);
#endif
    printf("PASS test_shape_count_and_stride_limits\n");
}

static void test_from_data_contract(void) {
    float buf[6] = {0};
    int s[] = {2, 3};
    assert(fe_tensor_from_data(NULL, DTYPE_FLOAT32, 2, s) == NULL);
    FeTensor *v = fe_tensor_from_data(buf, DTYPE_FLOAT32, 2, s);
    assert(v && v->data == buf && !v->owns_data && v->nbytes == sizeof buf);
    assert(v->strides[0] == 3 && v->strides[1] == 1);
    fe_tensor_free(v);              /* must not free buf (stack memory) */
    buf[5] = 1.0f;                  /* still ours */
    printf("PASS test_from_data_contract\n");
}

static void test_reshape_validation(void) {
    /* An unchecked int product can wrap to the old element count:
     * 6 * 715827883 = 2^32 + 2 wraps to 2, and 65536 * 65536 wraps to 0. */
    int s2[] = {2}, wrap2[] = {6, 715827883};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 1, s2);
    assert(fe_tensor_reshape(t, 2, wrap2) == NULL);
    int neg[] = {-1, -2};                       /* product +2 */
    assert(fe_tensor_reshape(t, 2, neg) == NULL);
    int r[FERRITE_MAX_DIMS + 1];
    for (int i = 0; i <= FERRITE_MAX_DIMS; i++) r[i] = 1;
    r[0] = 2;
    assert(fe_tensor_reshape(t, 0, r) == NULL);                     /* rank 0 */
    assert(fe_tensor_reshape(t, -1, r) == NULL);
    assert(fe_tensor_reshape(t, FERRITE_MAX_DIMS + 1, r) == NULL);
    FeTensor *ok = fe_tensor_reshape(t, FERRITE_MAX_DIMS, r);       /* 2,1,1,... */
    assert(ok && ok->ndim == FERRITE_MAX_DIMS && ok->data == t->data && ok->nbytes == 8);
    fe_tensor_free(ok);
    fe_tensor_free(t);

    int z[] = {0, 4}, wrap0[] = {65536, 65536};
    t = fe_tensor_alloc(DTYPE_FLOAT32, 2, z);
    assert(fe_tensor_reshape(t, 2, wrap0) == NULL);
    int z2[] = {4, 0, 2};
    ok = fe_tensor_reshape(t, 3, z2);                               /* 0 -> 0 */
    assert(ok && fe_tensor_numel(ok) == 0);
    fe_tensor_free(ok);
    fe_tensor_free(t);
    printf("PASS test_reshape_validation\n");
}

static void test_broadcast_validation(void) {
    int one[] = {1};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 1, one);
    int tgt[FERRITE_MAX_DIMS + 1];
    for (int i = 0; i <= FERRITE_MAX_DIMS; i++) tgt[i] = 2;
    assert(fe_tensor_broadcast_to(t, FERRITE_MAX_DIMS + 1, tgt) == NULL);
    assert(fe_tensor_broadcast_to(t, 0, tgt) == NULL);               /* below t->ndim */
    assert(fe_tensor_broadcast_to(t, 1, NULL) == NULL);
    int neg[] = {-1}, huge[] = {65536, 65536}, big_ok[] = {46340, 46340};
    assert(fe_tensor_broadcast_to(t, 1, neg) == NULL);
    assert(fe_tensor_broadcast_to(t, 2, huge) == NULL);              /* count 2^32 */
    FeTensor *v = fe_tensor_broadcast_to(t, 2, big_ok);
    assert(v && fe_tensor_numel(v) == 46340 * 46340);
    assert(v->strides[0] == 0 && v->strides[1] == 0 && !v->owns_data);
    fe_tensor_free(v);
    v = fe_tensor_broadcast_to(t, FERRITE_MAX_DIMS, tgt);
    assert(v && fe_tensor_numel(v) == 1 << FERRITE_MAX_DIMS);
    fe_tensor_free(v);
    fe_tensor_free(t);
    printf("PASS test_broadcast_validation\n");
}

/* A hand-built FeTensor is not validated by any constructor; the queries
 * must still be defined for it. */
static void test_hand_built_tensors(void) {
    float dummy[4] = {0};
    FeTensor h;
    memset(&h, 0, sizeof h);
    h.dtype = DTYPE_FLOAT32;
    h.data = dummy;
    h.nbytes = sizeof dummy;

    h.ndim = 0;
    assert(fe_tensor_numel(&h) == 1);           /* rank 0: empty product */
    assert(fe_tensor_is_contiguous(&h));
    h.ndim = -1;
    assert(fe_tensor_numel(&h) == -1 && !fe_tensor_is_contiguous(&h));
    h.ndim = FERRITE_MAX_DIMS + 1;
    assert(fe_tensor_numel(&h) == -1 && !fe_tensor_is_contiguous(&h));
    assert(fe_tensor_numel(NULL) == -1);

    h.ndim = 2; h.shape[0] = 65536; h.shape[1] = 65536;
    h.strides[0] = 65536; h.strides[1] = 1;
    assert(fe_tensor_numel(&h) == -1);          /* 2^32 does not fit */
    h.shape[0] = -1; h.shape[1] = 4;
    assert(fe_tensor_numel(&h) == -1);
    h.ndim = 3; h.shape[0] = 0; h.shape[1] = 70000; h.shape[2] = 70000;
    assert(fe_tensor_numel(&h) == 0);           /* zero extent wins */

    /* is_contiguous must not overflow forming the next expected stride */
    h.ndim = 3; h.shape[0] = 2; h.shape[1] = 65536; h.shape[2] = 65536;
    h.strides[0] = 0; h.strides[1] = 65536; h.strides[2] = 1;
    assert(!fe_tensor_is_contiguous(&h));

    /* copy / allclose refuse an uncountable tensor instead of comparing
     * two garbage counts as equal */
    h.ndim = 2; h.shape[0] = 65536; h.shape[1] = 65536;
    h.strides[0] = 65536; h.strides[1] = 1;
    FeTensor h2 = h;
    int s1[] = {1};
    FeTensor *small = fe_tensor_alloc(DTYPE_FLOAT32, 1, s1);
    assert(fe_tensor_copy(small, &h) == FE_ERR_SHAPE);
    assert(fe_tensor_copy(&h2, &h) == FE_ERR_SHAPE);
    assert(!fe_tensor_allclose(&h, &h2, 0.0f));
    fe_tensor_free(small);
    printf("PASS test_hand_built_tensors\n");
}

/* ---- F-05 follow-up: fe_tensor_copy across shapes ----------------------- */

/* Each destination is a 6-float view in the middle of a guard region, so a
 * write outside it is caught. Only element counts must match; the strided
 * path must walk src and dst each in its own row-major order. */
#define CG_PAD 8
static float cg_buf[CG_PAD + 6 + CG_PAD];

static void cg_reset(void) {
    for (int i = 0; i < CG_PAD + 6 + CG_PAD; i++) cg_buf[i] = -999.0f;
}

static void cg_check_guards(void) {
    for (int i = 0; i < CG_PAD; i++) {
        assert(cg_buf[i] == -999.0f);                   /* before dst */
        assert(cg_buf[CG_PAD + 6 + i] == -999.0f);      /* after dst  */
    }
}

/* Read t in its own logical row-major order and compare with want[]. */
static void cg_check_logical(const FeTensor *t, const float *want) {
    int idx[FERRITE_MAX_DIMS] = {0};
    int n = fe_tensor_numel(t);
    for (int i = 0; i < n; i++) {
        assert(fe_tensor_get_f32(t, idx) == want[i]);
        for (int d = t->ndim - 1; d >= 0; d--) {
            if (++idx[d] < t->shape[d]) break;
            idx[d] = 0;
        }
    }
}

static void test_copy_across_shapes(void) {
    int s23[] = {2, 3}, s32[] = {3, 2}, s6[] = {6}, s1[] = {1};
    float *dmem = cg_buf + CG_PAD;

    FeTensor *base = fe_tensor_alloc(DTYPE_FLOAT32, 2, s23);    /* 1 2 3 / 4 5 6 */
    for (int i = 0; i < 6; i++) ((float *)base->data)[i] = (float)(i + 1);
    FeTensor *tr = fe_tensor_transpose(base, 0, 1);              /* 3x2 view */
    assert(!fe_tensor_is_contiguous(tr));
    const float tr_order[6] = {1, 4, 2, 5, 3, 6};                /* tr, row-major */
    const float seq[6] = {1, 2, 3, 4, 5, 6};

    /* 1. 3x2 transpose view -> contiguous 2x3 */
    cg_reset();
    FeTensor *d = fe_tensor_from_data(dmem, DTYPE_FLOAT32, 2, s23);
    assert(fe_tensor_copy(d, tr) == FE_OK);
    for (int i = 0; i < 6; i++) assert(dmem[i] == tr_order[i]);
    cg_check_guards();
    fe_tensor_free(d);

    /* 2. [6] broadcast of [1] (stride 0) -> contiguous 2x3 */
    FeTensor *one = fe_tensor_alloc(DTYPE_FLOAT32, 1, s1);
    ((float *)one->data)[0] = 7.0f;
    FeTensor *bc = fe_tensor_broadcast_to(one, 1, s6);
    assert(bc && !fe_tensor_is_contiguous(bc));
    cg_reset();
    d = fe_tensor_from_data(dmem, DTYPE_FLOAT32, 2, s23);
    assert(fe_tensor_copy(d, bc) == FE_OK);
    for (int i = 0; i < 6; i++) assert(dmem[i] == 7.0f);
    cg_check_guards();
    fe_tensor_free(d);

    /* 3. contiguous 2x3 -> 3x2 transpose view of a 2x3 destination.
     * The view's row-major order receives 1..6; in memory that is
     * view[r][c] at r + 3c, i.e. 1 3 5 / 2 4 6. */
    cg_reset();
    FeTensor *d23 = fe_tensor_from_data(dmem, DTYPE_FLOAT32, 2, s23);
    FeTensor *dv = fe_tensor_transpose(d23, 0, 1);
    assert(!fe_tensor_is_contiguous(dv));
    assert(fe_tensor_copy(dv, base) == FE_OK);
    cg_check_logical(dv, seq);
    const float mem3[6] = {1, 3, 5, 2, 4, 6};
    for (int i = 0; i < 6; i++) assert(dmem[i] == mem3[i]);
    cg_check_guards();
    fe_tensor_free(dv);
    fe_tensor_free(d23);

    /* 4. 3x2 transpose view -> rank-1 [6] (rank differs) */
    cg_reset();
    d = fe_tensor_from_data(dmem, DTYPE_FLOAT32, 1, s6);
    assert(fe_tensor_copy(d, tr) == FE_OK);
    for (int i = 0; i < 6; i++) assert(dmem[i] == tr_order[i]);
    cg_check_guards();
    fe_tensor_free(d);

    /* 5. both strided, different shapes: 3x2 view -> 2x3 transpose view of a
     * 3x2 destination (view[r][c] at r + 2c). */
    cg_reset();
    FeTensor *d32 = fe_tensor_from_data(dmem, DTYPE_FLOAT32, 2, s32);
    dv = fe_tensor_transpose(d32, 0, 1);
    assert(!fe_tensor_is_contiguous(dv));
    assert(fe_tensor_copy(dv, tr) == FE_OK);
    cg_check_logical(dv, tr_order);
    cg_check_guards();
    fe_tensor_free(dv);
    fe_tensor_free(d32);

    /* Control: 3x2 transpose view -> contiguous 3x2 (same shape) */
    cg_reset();
    d = fe_tensor_from_data(dmem, DTYPE_FLOAT32, 2, s32);
    assert(fe_tensor_copy(d, tr) == FE_OK);
    for (int i = 0; i < 6; i++) assert(dmem[i] == tr_order[i]);
    cg_check_guards();
    fe_tensor_free(d);

    /* Contiguous fast path with differing shapes is unchanged: 2x3 -> [6] */
    cg_reset();
    d = fe_tensor_from_data(dmem, DTYPE_FLOAT32, 1, s6);
    assert(fe_tensor_copy(d, base) == FE_OK);
    for (int i = 0; i < 6; i++) assert(dmem[i] == seq[i]);
    cg_check_guards();
    fe_tensor_free(d);

    fe_tensor_free(bc); fe_tensor_free(one);
    fe_tensor_free(tr); fe_tensor_free(base);
    printf("PASS test_copy_across_shapes\n");
}

int main(void) {
    test_alloc_strides();
    test_transpose_no_copy();
    test_reshape();
    test_reshape_noncontiguous_fails();
    test_get_set_after_transpose();
    test_slice();
    test_slice_noncontiguous();
    test_int_dtype_sizing();
    test_broadcast();
    test_broadcast_view_equals_copy();
    test_numel_and_contiguous();
    test_copy_ownership();
    test_allclose();
    test_float64();
    test_fp16_roundtrip();
    test_bf16_roundtrip();
    test_shape_rank_validation();
    test_shape_dims_validation();
    test_shape_count_and_stride_limits();
    test_from_data_contract();
    test_reshape_validation();
    test_broadcast_validation();
    test_hand_built_tensors();
    test_copy_across_shapes();
    printf("\nAll tests passed.\n");
    return 0;
}