/*
 * tests/test_r1_tensor_copy.c — R-1: the fe_tensor_copy contract.
 *
 * fe_tensor_copy checked only dtype and element count, then on the
 * contiguous path copied src->nbytes bytes into dst->data: a source whose
 * nbytes exceeded its shape, or a destination whose buffer (nbytes) was
 * smaller than its shape, was overrun. NULL tensors and NULL data pointers
 * reached memcpy, overlapping buffers went to memcpy, and the strided path
 * trusted any stride.
 *
 * Three levels, each with exact-size heap blocks between 32-byte guards
 * (ASan's redzones follow every block):
 *   1. fe_tensor_copy directly, on hand-built tensors (the struct is
 *      public, so their metadata is whatever a caller wrote);
 *   2. fe_model_run's final copy into the caller's output;
 *   3. the constant-folding FLATTEN, which copies a reshape view of a
 *      weight into a fresh arena tensor.
 * For every refusal: the status, and both blocks (guards included) and
 * both FeTensor headers byte-identical to what they were before the call.
 *
 * R-1B: fe_tensor_slice's nbytes is the view's reach. R-1 had made it the
 * parent's remaining bytes, so fe_tensor_save wrote a contiguous slice's
 * parent rows after it (a file the loader refused) and fe_model_run refused
 * a row slice as a planned input. Slice metadata (exhaustive, nested,
 * hand-built and overflow cases), save/load of slices and a planned-input
 * run are checked below. `test_r1_tensor_copy <group>` runs one group.
 */
#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/tensor_ser.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../optim/optim.h"
#include "../runtime/model_ser.h"

#define GUARD 32
static int g_cases;

/* ---- guarded blocks ----------------------------------------------------- */

typedef struct { unsigned char *p; size_t n; } Blk;

/* GUARD bytes of 0xA5, `payload` bytes of a position pattern, GUARD 0xA5. */
static Blk blk_new(size_t payload) {
    Blk b;
    b.n = GUARD + payload + GUARD;
    b.p = malloc(b.n);
    assert(b.p);
    memset(b.p, 0xA5, b.n);
    for (size_t i = 0; i < payload; i++)
        b.p[GUARD + i] = (unsigned char)(i * 7 + 1);
    return b;
}
static void *pay(Blk b) { return b.p + GUARD; }
static void blk_free(Blk b) { free(b.p); }

static void guards_ok(Blk b) {
    for (size_t i = 0; i < GUARD; i++) {
        assert(b.p[i] == 0xA5);
        assert(b.p[b.n - 1 - i] == 0xA5);
    }
}

/* A hand-built tensor: row-major strides, nbytes as given. */
static FeTensor mk(void *data, FeDtype dt, int ndim, const int *shape,
                   size_t nbytes) {
    FeTensor t;
    memset(&t, 0, sizeof t);
    t.data = data; t.dtype = dt; t.ndim = ndim; t.nbytes = nbytes;
    if (ndim > 0 && ndim <= FERRITE_MAX_DIMS) {
        memcpy(t.shape, shape, (size_t)ndim * sizeof(int));
        int s = 1;
        for (int d = ndim - 1; d >= 0; d--) {
            t.strides[d] = s;
            if (shape[d] > 0 && s <= INT_MAX / shape[d]) s *= shape[d];
        }
    }
    return t;
}

/* Run one copy. Refusal: everything byte-identical. Success: guards and
 * headers intact, and the source block too unless it is the destination's. */
static void run_case(const char *name, FeTensor *dst, const FeTensor *src,
                     Blk bd, Blk bs, FeStatus want) {
    unsigned char *sd = malloc(bd.n), *ss = malloc(bs.n);
    assert(sd && ss);
    memcpy(sd, bd.p, bd.n);
    memcpy(ss, bs.p, bs.n);
    FeTensor d0, s0;
    memcpy(&d0, dst, sizeof d0);
    memcpy(&s0, src, sizeof s0);
    const FeStatus s = fe_tensor_copy(dst, src);
    if (s != want) printf("  %s: got %d, want %d\n", name, (int)s, (int)want);
    assert(s == want);
    guards_ok(bd);
    guards_ok(bs);
    assert(memcmp(&d0, dst, sizeof d0) == 0);
    assert(memcmp(&s0, src, sizeof s0) == 0);
    if (want != FE_OK) {
        assert(memcmp(sd, bd.p, bd.n) == 0);
        assert(memcmp(ss, bs.p, bs.n) == 0);
    } else if (bs.p != bd.p) {
        assert(memcmp(ss, bs.p, bs.n) == 0);
    }
    free(sd);
    free(ss);
    g_cases++;
    printf("  ok %-34s %d\n", name, (int)want);
}

static void fill_f32(Blk b, size_t n, float base) {
    for (size_t i = 0; i < n; i++) ((float *)pay(b))[i] = base + (float)i;
}

/* ---- 1. fe_tensor_copy directly ----------------------------------------- */

static void test_direct(void) {
    const int s23[] = {2, 3}, s32[] = {3, 2}, s6[] = {6}, s16[] = {1, 6},
              s4[] = {4}, s8[] = {8}, s16b[] = {16}, s03[] = {0, 3},
              s0[] = {0}, s1[] = {1};

    /* Matching tensors. */
    {
        Blk bs = blk_new(24), bd = blk_new(24);
        fill_f32(bs, 6, 1.0f);
        FeTensor src = mk(pay(bs), DTYPE_FLOAT32, 2, s23, 24);
        FeTensor dst = mk(pay(bd), DTYPE_FLOAT32, 2, s23, 24);
        run_case("match", &dst, &src, bd, bs, FE_OK);
        assert(memcmp(pay(bd), pay(bs), 24) == 0);
        blk_free(bs); blk_free(bd);
    }
    /* Different shapes, equal counts: a reshape, as before. */
    {
        const int *shp[] = {s32, s6, s16};
        const int nd[] = {2, 1, 2};
        for (int k = 0; k < 3; k++) {
            Blk bs = blk_new(24), bd = blk_new(24);
            fill_f32(bs, 6, 1.0f);
            FeTensor src = mk(pay(bs), DTYPE_FLOAT32, 2, s23, 24);
            FeTensor dst = mk(pay(bd), DTYPE_FLOAT32, nd[k], shp[k], 24);
            run_case("reshape_equal_count", &dst, &src, bd, bs, FE_OK);
            assert(memcmp(pay(bd), pay(bs), 24) == 0);
            blk_free(bs); blk_free(bd);
        }
    }
    /* Source larger than destination: the destination's buffer (and its
     * nbytes) holds 16 bytes but its shape claims 24. The old code wrote
     * src->nbytes = 24 bytes into it. */
    {
        Blk bs = blk_new(24), bd = blk_new(16);
        fill_f32(bs, 6, 1.0f);
        FeTensor src = mk(pay(bs), DTYPE_FLOAT32, 2, s23, 24);
        FeTensor dst = mk(pay(bd), DTYPE_FLOAT32, 1, s6, 16);
        run_case("dst_capacity_below_shape", &dst, &src, bd, bs, FE_ERR_SHAPE);
        blk_free(bs); blk_free(bd);
    }
    /* Source nbytes larger than its shape (a 48-byte buffer holding a
     * [2,3] tensor): legal, 24 bytes are copied. The old code copied 48
     * into the 24-byte destination. */
    {
        Blk bs = blk_new(48), bd = blk_new(24);
        fill_f32(bs, 12, 1.0f);
        FeTensor src = mk(pay(bs), DTYPE_FLOAT32, 2, s23, 48);
        FeTensor dst = mk(pay(bd), DTYPE_FLOAT32, 1, s6, 24);
        run_case("src_nbytes_slack", &dst, &src, bd, bs, FE_OK);
        assert(memcmp(pay(bd), pay(bs), 24) == 0);
        blk_free(bs); blk_free(bd);
    }
    /* Destination larger (bytes): 40-byte buffer, [6] shape. 24 bytes are
     * written, the 16 after them are not. */
    {
        Blk bs = blk_new(24), bd = blk_new(40);
        fill_f32(bs, 6, 1.0f);
        unsigned char tail[16];
        memcpy(tail, (unsigned char *)pay(bd) + 24, 16);
        FeTensor src = mk(pay(bs), DTYPE_FLOAT32, 2, s23, 24);
        FeTensor dst = mk(pay(bd), DTYPE_FLOAT32, 1, s6, 40);
        run_case("dst_nbytes_slack", &dst, &src, bd, bs, FE_OK);
        assert(memcmp(pay(bd), pay(bs), 24) == 0);
        assert(memcmp((unsigned char *)pay(bd) + 24, tail, 16) == 0);
        blk_free(bs); blk_free(bd);
    }
    /* Destination with more elements, and with fewer. */
    {
        Blk bs = blk_new(16), bd = blk_new(32);
        FeTensor src = mk(pay(bs), DTYPE_FLOAT32, 1, s4, 16);
        FeTensor dst = mk(pay(bd), DTYPE_FLOAT32, 1, s8, 32);
        run_case("dst_more_elements", &dst, &src, bd, bs, FE_ERR_SHAPE);
        run_case("dst_fewer_elements", &src, &dst, bs, bd, FE_ERR_SHAPE);
        blk_free(bs); blk_free(bd);
    }
    /* Different dtypes with equal byte counts. */
    {
        Blk bs = blk_new(16), bd = blk_new(16);
        FeTensor src = mk(pay(bs), DTYPE_FLOAT32, 1, s4, 16);
        FeTensor d32 = mk(pay(bd), DTYPE_INT32, 1, s4, 16);
        FeTensor d8  = mk(pay(bd), DTYPE_INT8, 1, s16b, 16);
        run_case("dtype_int32_equal_bytes", &d32, &src, bd, bs, FE_ERR_DTYPE);
        run_case("dtype_int8_equal_bytes", &d8, &src, bd, bs, FE_ERR_DTYPE);
        /* An unknown dtype on both sides. */
        FeTensor u1 = mk(pay(bs), (FeDtype)77, 1, s4, 16);
        FeTensor u2 = mk(pay(bd), (FeDtype)77, 1, s4, 16);
        run_case("dtype_unknown_both", &u2, &u1, bd, bs, FE_ERR_DTYPE);
        blk_free(bs); blk_free(bd);
    }
    /* Source nbytes below its shape (inconsistent metadata): refused. The
     * old code copied 20 of the 24 bytes and returned FE_OK. */
    {
        Blk bs = blk_new(20), bd = blk_new(24);
        FeTensor src = mk(pay(bs), DTYPE_FLOAT32, 2, s23, 20);
        FeTensor dst = mk(pay(bd), DTYPE_FLOAT32, 1, s6, 24);
        run_case("src_nbytes_below_shape", &dst, &src, bd, bs, FE_ERR_SHAPE);
        blk_free(bs); blk_free(bd);
    }
    /* NULL data on a tensor with elements; NULL tensors. */
    {
        Blk bs = blk_new(24), bd = blk_new(24);
        FeTensor src = mk(pay(bs), DTYPE_FLOAT32, 1, s6, 24);
        FeTensor dst = mk(pay(bd), DTYPE_FLOAT32, 1, s6, 24);
        FeTensor sn = mk(NULL, DTYPE_FLOAT32, 1, s6, 24);
        FeTensor dn = mk(NULL, DTYPE_FLOAT32, 1, s6, 24);
        run_case("src_data_null", &dst, &sn, bd, bs, FE_ERR_NULL);
        run_case("dst_data_null", &dn, &src, bd, bs, FE_ERR_NULL);
        assert(fe_tensor_copy(NULL, &src) == FE_ERR_NULL);
        assert(fe_tensor_copy(&dst, NULL) == FE_ERR_NULL);
        assert(fe_tensor_copy(NULL, NULL) == FE_ERR_NULL);
        guards_ok(bs); guards_ok(bd);
        g_cases += 3;
        printf("  ok %-34s %d\n", "null_tensor_pointers", (int)FE_ERR_NULL);
        blk_free(bs); blk_free(bd);
    }
    /* Zero elements: FE_OK, NULL data allowed, nothing touched. */
    {
        Blk bs = blk_new(8), bd = blk_new(8);
        FeTensor zs = mk(NULL, DTYPE_FLOAT32, 2, s03, 0);
        FeTensor zd = mk(NULL, DTYPE_FLOAT32, 1, s0, 0);
        unsigned char before[8];
        memcpy(before, pay(bd), 8);
        run_case("zero_elements_null_data", &zd, &zs, bd, bs, FE_OK);
        FeTensor zs2 = mk(pay(bs), DTYPE_FLOAT32, 2, s03, 8);
        FeTensor zd2 = mk(pay(bd), DTYPE_FLOAT32, 1, s0, 8);
        run_case("zero_elements_with_data", &zd2, &zs2, bd, bs, FE_OK);
        assert(memcmp(before, pay(bd), 8) == 0);
        /* One side NULL, the other not: still nothing to move, and no
         * NULL pointer may reach memmove even with a zero length. */
        run_case("zero_elements_one_null", &zd2, &zs, bd, bs, FE_OK);
        run_case("zero_elements_other_null", &zd, &zs2, bd, bs, FE_OK);
        FeTensor one = mk(pay(bd), DTYPE_FLOAT32, 1, s1, 8);
        run_case("zero_into_one", &one, &zs2, bd, bs, FE_ERR_SHAPE);
        blk_free(bs); blk_free(bd);
    }
    /* Identical source and destination; and two headers, one layout. */
    {
        Blk b = blk_new(24);
        fill_f32(b, 6, 1.0f);
        unsigned char before[24];
        memcpy(before, pay(b), 24);
        FeTensor t = mk(pay(b), DTYPE_FLOAT32, 2, s23, 24);
        run_case("identical_tensor", &t, &t, b, b, FE_OK);
        FeTensor u = mk(pay(b), DTYPE_FLOAT32, 1, s6, 24);
        run_case("same_buffer_reshaped", &u, &t, b, b, FE_OK);
        FeTensor tr = t;            /* the same transposed view, twice */
        tr.ndim = 2; tr.shape[0] = 3; tr.shape[1] = 2;
        tr.strides[0] = 1; tr.strides[1] = 3;
        FeTensor tr2 = tr;
        run_case("identical_strided_view", &tr2, &tr, b, b, FE_OK);
        assert(memcmp(before, pay(b), 24) == 0);
        blk_free(b);
    }
    /* Partially overlapping contiguous buffers: memmove semantics. The old
     * code passed them to memcpy. */
    {
        Blk b = blk_new(40);
        fill_f32(b, 10, 1.0f);
        float *f = pay(b);
        FeTensor src = mk(f, DTYPE_FLOAT32, 1, s6, 24);
        FeTensor dst = mk(f + 2, DTYPE_FLOAT32, 2, s23, 24);
        run_case("overlap_forward", &dst, &src, b, b, FE_OK);
        for (int i = 0; i < 6; i++) assert(f[2 + i] == 1.0f + (float)i);
        fill_f32(b, 10, 1.0f);
        FeTensor src2 = mk(f + 2, DTYPE_FLOAT32, 1, s6, 24);
        FeTensor dst2 = mk(f, DTYPE_FLOAT32, 1, s6, 24);
        run_case("overlap_backward", &dst2, &src2, b, b, FE_OK);
        for (int i = 0; i < 6; i++) assert(f[i] == 3.0f + (float)i);
        /* A strided view overlapping its destination is refused. */
        fill_f32(b, 10, 1.0f);
        FeTensor tv = mk(f, DTYPE_FLOAT32, 2, s32, 24);
        tv.strides[0] = 1; tv.strides[1] = 3;     /* transpose of [2,3] */
        FeTensor od = mk(f + 1, DTYPE_FLOAT32, 2, s32, 24);
        run_case("overlap_strided_refused", &od, &tv, b, b, FE_ERR_SHAPE);
        blk_free(b);
    }
    /* Non-contiguous views: supported, within nbytes. */
    {
        Blk bs = blk_new(24), bd = blk_new(24);
        fill_f32(bs, 6, 1.0f);
        FeTensor tv = mk(pay(bs), DTYPE_FLOAT32, 2, s32, 24);
        tv.strides[0] = 1; tv.strides[1] = 3;
        FeTensor dst = mk(pay(bd), DTYPE_FLOAT32, 2, s32, 24);
        run_case("strided_src_ok", &dst, &tv, bd, bs, FE_OK);
        const float want[6] = {1, 4, 2, 5, 3, 6};
        for (int i = 0; i < 6; i++) assert(((float *)pay(bd))[i] == want[i]);

        /* A stride reaching past nbytes: element 1*6 + 2*1 = 8 of 6. The
         * old strided path read it. */
        FeTensor far = mk(pay(bs), DTYPE_FLOAT32, 2, s23, 24);
        far.strides[0] = 6;
        run_case("strided_src_past_nbytes", &dst, &far, bd, bs, FE_ERR_SHAPE);
        FeTensor fard = mk(pay(bd), DTYPE_FLOAT32, 2, s23, 24);
        fard.strides[0] = 6;
        FeTensor c = mk(pay(bs), DTYPE_FLOAT32, 1, s6, 24);
        run_case("strided_dst_past_nbytes", &fard, &c, bd, bs, FE_ERR_SHAPE);
        FeTensor neg = mk(pay(bs), DTYPE_FLOAT32, 2, s23, 24);
        neg.strides[1] = -1;
        run_case("strided_negative", &dst, &neg, bd, bs, FE_ERR_SHAPE);
        /* A negative stride with an nbytes claiming (nearly) the whole
         * address space: the extent check alone would accept it on a 64-bit
         * target (stride -2 makes the 64-bit term 2^64 - 2, below SIZE_MAX),
         * and element 1 would be read from 2 bytes before the data. Only
         * the sign check refuses it there. */
        {
            const int s2[] = {2};
            Blk b8 = blk_new(4), d8 = blk_new(2);
            FeTensor nh = mk((unsigned char *)pay(b8) + 2, DTYPE_INT8, 1, s2,
                             SIZE_MAX);
            nh.strides[0] = -2;
            FeTensor dd = mk(pay(d8), DTYPE_INT8, 1, s2, 2);
            run_case("strided_negative_huge_nbytes", &dd, &nh, d8, b8,
                     FE_ERR_SHAPE);
            blk_free(b8); blk_free(d8);
        }
        /* Strides whose products overflow int arithmetic but not uint64. */
        FeTensor big = mk(pay(bs), DTYPE_FLOAT32, 2, s23, 24);
        big.strides[0] = INT_MAX; big.strides[1] = INT_MAX;
        run_case("strided_huge", &dst, &big, bd, bs, FE_ERR_SHAPE);
        blk_free(bs); blk_free(bd);
    }
    /* Invalid ranks and dimensions; arithmetic boundaries. */
    {
        Blk bs = blk_new(24), bd = blk_new(24);
        FeTensor dst = mk(pay(bd), DTYPE_FLOAT32, 1, s6, 24);
        FeTensor r = mk(pay(bs), DTYPE_FLOAT32, 1, s6, 24);
        r.ndim = -1;
        run_case("rank_negative", &dst, &r, bd, bs, FE_ERR_SHAPE);
        r.ndim = FERRITE_MAX_DIMS + 1;
        run_case("rank_too_large", &dst, &r, bd, bs, FE_ERR_SHAPE);
        const int sneg[] = {-2, -3};
        FeTensor nd = mk(pay(bs), DTYPE_FLOAT32, 2, sneg, 24);
        run_case("dim_negative", &dst, &nd, bd, bs, FE_ERR_SHAPE);
        /* 2^32 elements: the count does not fit int. */
        const int s2p32[] = {65536, 65536};
        FeTensor ov = mk(pay(bs), DTYPE_FLOAT32, 2, s2p32, 24);
        run_case("numel_overflow", &dst, &ov, bd, bs, FE_ERR_SHAPE);
        run_case("numel_overflow_dst", &ov, &dst, bs, bd, FE_ERR_SHAPE);
        /* 2^29 float32 = 2^31 bytes on a 24-byte buffer: a byte count that
         * is fine in size_t on every target, refused by capacity. And 2^30
         * float32 = 2^32 bytes, which a 32-bit size_t cannot hold. */
        const int s2p29[] = {1 << 29}, s2p30[] = {1 << 30};
        FeTensor b29 = mk(pay(bs), DTYPE_FLOAT32, 1, s2p29, 24);
        FeTensor b30 = mk(pay(bs), DTYPE_FLOAT32, 1, s2p30, 24);
        FeTensor d29 = mk(pay(bd), DTYPE_FLOAT32, 1, s2p29, 24);
        FeTensor d30 = mk(pay(bd), DTYPE_FLOAT32, 1, s2p30, 24);
        run_case("bytes_2p31_capacity", &d29, &b29, bd, bs, FE_ERR_SHAPE);
        run_case("bytes_2p32_boundary", &d30, &b30, bd, bs, FE_ERR_SHAPE);
        /* Rank 0 is one element (fe_tensor_numel), as before. */
        FeTensor r0s = mk(pay(bs), DTYPE_FLOAT32, 0, NULL, 4);
        FeTensor r0d = mk(pay(bd), DTYPE_FLOAT32, 0, NULL, 4);
        run_case("rank0", &r0d, &r0s, bd, bs, FE_OK);
        assert(memcmp(pay(bd), pay(bs), 4) == 0);
        FeTensor r0small = r0s;
        r0small.nbytes = 2;
        run_case("rank0_nbytes_short", &r0d, &r0small, bd, bs, FE_ERR_SHAPE);
        blk_free(bs); blk_free(bd);
    }
    printf("PASS test_direct\n");
}

/* Views from the constructors stay copyable: a row slice (contiguous), a
 * column slice and a slice of a transpose (strided). A slice's nbytes was
 * the dense size of its shape, which the strided extent check refused; R-1
 * made it the parent's remaining bytes, which fe_tensor_save then wrote out
 * (R-1B); it is now the view's reach. */
static void test_slice_views(void) {
    const int s34[] = {3, 4}, s23[] = {2, 3}, d4[] = {4}, d3[] = {3}, d2[] = {2};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 2, s34);
    assert(t);
    for (int i = 0; i < 12; i++) ((float *)t->data)[i] = (float)i;

    FeTensor *row = fe_tensor_slice(t, 0, 1, 1);    /* [1,4]: 4 5 6 7 */
    FeTensor *col = fe_tensor_slice(t, 1, 2, 1);    /* [3,1]: 2 6 10  */
    assert(row && col && !fe_tensor_is_contiguous(col));
    /* row: its 4 floats; col: elements 2..10 of the parent, 9 floats */
    assert(row->nbytes == 16 && col->nbytes == 36);
    FeTensor *o4 = fe_tensor_alloc(DTYPE_FLOAT32, 1, d4);
    FeTensor *o3 = fe_tensor_alloc(DTYPE_FLOAT32, 1, d3);
    assert(o4 && o3);
    assert(fe_tensor_copy(o4, row) == FE_OK);
    for (int i = 0; i < 4; i++) assert(((float *)o4->data)[i] == (float)(4 + i));
    assert(fe_tensor_copy(o3, col) == FE_OK);
    for (int i = 0; i < 3; i++) assert(((float *)o3->data)[i] == (float)(2 + 4 * i));
    /* Nested: rows 1..2 of the column, [2,1] strided: 6 10, reach 5 floats. */
    FeTensor *cc = fe_tensor_slice(col, 0, 1, 2);
    FeTensor *o2n = fe_tensor_alloc(DTYPE_FLOAT32, 1, d2);
    assert(cc && o2n && cc->nbytes == 20);
    assert(fe_tensor_copy(o2n, cc) == FE_OK);
    assert(((float *)o2n->data)[0] == 6.0f && ((float *)o2n->data)[1] == 10.0f);
    fe_tensor_free(o2n); fe_tensor_free(cc);
    g_cases++;

    /* Slice [1:2, :] of the [3,2] transpose of [[0 1 2],[3 4 5]]: 1 4. */
    FeTensor *b = fe_tensor_alloc(DTYPE_FLOAT32, 2, s23);
    assert(b);
    for (int i = 0; i < 6; i++) ((float *)b->data)[i] = (float)i;
    FeTensor *tr = fe_tensor_transpose(b, 0, 1);
    FeTensor *s1 = fe_tensor_slice(tr, 0, 1, 1);
    FeTensor *o2 = fe_tensor_alloc(DTYPE_FLOAT32, 1, d2);
    assert(tr && s1 && o2);
    assert(s1->nbytes == 16);                       /* elements 1..4 of b */
    assert(fe_tensor_copy(o2, s1) == FE_OK);
    assert(((float *)o2->data)[0] == 1.0f && ((float *)o2->data)[1] == 4.0f);

    fe_tensor_free(o2); fe_tensor_free(s1); fe_tensor_free(tr); fe_tensor_free(b);
    fe_tensor_free(o3); fe_tensor_free(o4); fe_tensor_free(col);
    fe_tensor_free(row); fe_tensor_free(t);
    g_cases += 3;
    printf("PASS test_slice_views\n");
}

/* ---- R-1B: slice capacity metadata ---------------------------------------- */

/* The reach of a nonempty view, from its own shape and strides, computed
 * here independently of fe_tensor_slice. */
static size_t reach_of(const FeTensor *v) {
    size_t last = 0;
    for (int d = 0; d < v->ndim; d++)
        last += (size_t)(v->shape[d] - 1) * (size_t)v->strides[d];
    return (last + 1) * fe_dtype_size(v->dtype);
}
static size_t count_of(const FeTensor *v) {
    size_t n = 1;
    for (int d = 0; d < v->ndim; d++) n *= (size_t)v->shape[d];
    return n;
}
/* Byte offset, from v->data, of v's row-major element i. */
static size_t off_of(const FeTensor *v, size_t i) {
    size_t off = 0;
    for (int d = v->ndim - 1; d >= 0; d--) {
        off += (i % (size_t)v->shape[d]) * (size_t)v->strides[d];
        i /= (size_t)v->shape[d];
    }
    return off * fe_dtype_size(v->dtype);
}

/* v, sliced from `parent` (itself inside `root`) at (axis, start): its data
 * pointer is start steps along axis, its nbytes is exactly its reach and
 * never beyond either the parent's remaining bytes or root's allocation, a
 * contiguous one reports exactly its logical size, and a copy of it out
 * reproduces each element. */
static void check_slice(const FeTensor *root, const FeTensor *parent,
                        const FeTensor *v, int axis, int start) {
    const size_t e = fe_dtype_size(v->dtype);
    const char *pd = parent->data, *vd = v->data;
    assert(vd == pd + (size_t)start * (size_t)parent->strides[axis] * e);
    assert(v->nbytes == reach_of(v));
    assert(v->nbytes <= parent->nbytes - (size_t)(vd - pd));
    assert(vd >= (const char *)root->data &&
           vd + v->nbytes <= (const char *)root->data + root->nbytes);
    if (fe_tensor_is_contiguous(v)) assert(v->nbytes == count_of(v) * e);
    FeTensor *o = fe_tensor_alloc(v->dtype, v->ndim, v->shape);
    assert(o);
    assert(fe_tensor_copy(o, v) == FE_OK);
    for (size_t i = 0; i < count_of(v); i++)
        assert(memcmp((char *)o->data + i * e, vd + off_of(v, i), e) == 0);
    fe_tensor_free(o);
}

static void test_slice_metadata(void) {
    static const FeDtype dts[] = { DTYPE_FLOAT32, DTYPE_INT8, DTYPE_INT32,
        DTYPE_FLOAT64, DTYPE_FLOAT16, DTYPE_INT16, DTYPE_BFLOAT16 };
    const int shapes[3][3] = { {3, 4, 0}, {2, 3, 4}, {5, 1, 3} };
    const int ranks[3] = { 2, 3, 3 };
    long direct = 0, nested = 0, trans = 0;

    /* Every axis, start and length, every element size; every slice of each
     * of those (nested); and slices of a transpose (strided parents). */
    for (size_t k = 0; k < sizeof dts / sizeof dts[0]; k++)
    for (int si = 0; si < 3; si++) {
        FeTensor *p = fe_tensor_alloc(dts[k], ranks[si], shapes[si]);
        assert(p);
        for (size_t b = 0; b < p->nbytes; b++)
            ((unsigned char *)p->data)[b] = (unsigned char)(b * 7 + 1);
        FeTensor *tp = fe_tensor_transpose(p, 0, p->ndim - 1);
        assert(tp);
        for (int ax = 0; ax < p->ndim; ax++)
        for (int st = 0; st < p->shape[ax]; st++)
        for (int ln = 1; st + ln <= p->shape[ax]; ln++) {
            FeTensor *v = fe_tensor_slice(p, ax, st, ln);
            assert(v);
            check_slice(p, p, v, ax, st);
            direct++;
            for (int a2 = 0; a2 < v->ndim; a2++)
            for (int s2 = 0; s2 < v->shape[a2]; s2++)
            for (int l2 = 1; s2 + l2 <= v->shape[a2]; l2++) {
                FeTensor *w = fe_tensor_slice(v, a2, s2, l2);
                assert(w);
                check_slice(p, v, w, a2, s2);
                nested++;
                fe_tensor_free(w);
            }
            fe_tensor_free(v);
            if (st + ln <= tp->shape[ax]) {
                FeTensor *tv = fe_tensor_slice(tp, ax, st, ln);
                assert(tv);
                check_slice(p, tp, tv, ax, st);
                trans++;
                fe_tensor_free(tv);
            }
        }
        fe_tensor_free(tp);
        fe_tensor_free(p);
    }
    printf("  ok slices: %ld direct, %ld nested, %ld of transposes\n",
           direct, nested, trans);
    g_cases += 3;

    /* Named boundaries on a [3,4] float32. */
    const int s34[] = {3, 4};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 2, s34);
    assert(t);
    char *end = (char *)t->data + 48;
    FeTensor *r0 = fe_tensor_slice(t, 0, 0, 1);       /* first row        */
    FeTensor *r2 = fe_tensor_slice(t, 0, 2, 1);       /* last row         */
    FeTensor *c3 = fe_tensor_slice(t, 1, 3, 1);       /* last column      */
    FeTensor *e1 = fe_tensor_slice(r2, 1, 3, 1);      /* the last element */
    FeTensor *all = fe_tensor_slice(t, 0, 0, 3);      /* the whole tensor */
    assert(r0 && r2 && c3 && e1 && all);
    assert(r0->nbytes == 16 && r0->data == t->data);
    assert(r2->nbytes == 16 && (char *)r2->data + 16 == end);
    assert(c3->nbytes == 36 && (char *)c3->data + 36 == end);
    assert(e1->nbytes == 4 && (char *)e1->data + 4 == end);
    assert(all->nbytes == 48);
    fe_tensor_free(all); fe_tensor_free(e1); fe_tensor_free(c3);
    fe_tensor_free(r2); fe_tensor_free(r0);
    g_cases += 5;
    printf("  ok %-34s\n", "first/last row, last column/element");

    /* Zero elements: [0,4] sliced along its other axis. nbytes 0, the
     * parent's data pointer, and copyable as zero elements. */
    {
        const int s04[] = {0, 4}, s0[] = {0};
        FeTensor *z = fe_tensor_alloc(DTYPE_FLOAT32, 2, s04);
        assert(z);
        FeTensor *zv = fe_tensor_slice(z, 1, 2, 2);
        assert(zv && zv->nbytes == 0 && zv->data == z->data);
        assert(zv->shape[0] == 0 && zv->shape[1] == 2);
        FeTensor *zo = fe_tensor_alloc(DTYPE_FLOAT32, 1, s0);
        assert(zo && fe_tensor_copy(zo, zv) == FE_OK);
        fe_tensor_free(zo); fe_tensor_free(zv); fe_tensor_free(z);
        g_cases++;
        printf("  ok %-34s\n", "zero_element_slice");
    }

    /* Hand-built parents (the struct is public). */
    {
        float buf[16] = {0};
        const int s4x4[] = {4, 4};
        FeTensor h = mk(buf, DTYPE_FLOAT32, 2, s4x4, 64);
        FeTensor *v;
        /* nbytes below the parent's own extent: the slice keeps the cap,
         * never its reach, so a copy refuses it. */
        h.nbytes = 24;
        v = fe_tensor_slice(&h, 0, 0, 2);               /* reach 32 */
        assert(v && v->nbytes == 24);
        {
            const int s8[] = {8};
            FeTensor *o = fe_tensor_alloc(DTYPE_FLOAT32, 1, s8);
            assert(o && fe_tensor_copy(o, v) == FE_ERR_SHAPE);
            fe_tensor_free(o);
        }
        fe_tensor_free(v);
        /* A start past the parent's nbytes: refused, no pointer formed. */
        v = fe_tensor_slice(&h, 0, 3, 1);               /* offset 48 > 24 */
        assert(v == NULL);
        h.nbytes = 64;
        /* Negative stride; unknown dtype; NULL data with elements. */
        h.strides[1] = -1;
        assert(fe_tensor_slice(&h, 0, 0, 1) == NULL);
        h.strides[1] = 1;
        /* Also on an axis the slice reduces to one element, where the
         * stride adds nothing to the reach: refused all the same. */
        h.strides[0] = -4;
        assert(fe_tensor_slice(&h, 0, 0, 1) == NULL);
        h.strides[0] = 4;
        h.dtype = (FeDtype)77;
        assert(fe_tensor_slice(&h, 0, 0, 1) == NULL);
        h.dtype = DTYPE_FLOAT32;
        h.data = NULL;
        assert(fe_tensor_slice(&h, 0, 0, 1) == NULL);
        h.data = buf;
        /* The reach's 64-bit sum would wrap: seven terms of ~2^62. */
        FeTensor w8 = h;
        w8.ndim = FERRITE_MAX_DIMS;
        for (int d = 0; d < FERRITE_MAX_DIMS; d++) {
            w8.shape[d] = INT_MAX;
            w8.strides[d] = INT_MAX;
        }
        w8.nbytes = SIZE_MAX;
        assert(fe_tensor_slice(&w8, 0, 0, 1) == NULL);
        /* A sum that wraps to a small reach: four terms (2^31-2)(2^31-1)
         * and 24 * 2^30 add to exactly 2^64 + 8, so a wrapped sum would
         * claim 9 elements and pass every later check. */
        FeTensor w5 = w8;
        w5.ndim = 5;
        w5.shape[0] = 25; w5.strides[0] = 1 << 30;
        assert(fe_tensor_slice(&w5, 0, 0, 25) == NULL);
        /* A reach of ~2^63 float64 bytes: no size_t holds it. */
        FeTensor w3 = w8;
        w3.ndim = 3;
        w3.dtype = DTYPE_FLOAT64;
        assert(fe_tensor_slice(&w3, 0, 0, 1) == NULL);
        /* (2^32 - 1) float64 elements reach 2^35 - 8 bytes: refused where
         * size_t is 32 bits, the exact reach where it holds it. */
        FeTensor w2 = w3;
        w2.ndim = 2;
        w2.shape[0] = 2; w2.shape[1] = 2;
        v = fe_tensor_slice(&w2, 0, 0, 2);
        if ((uint64_t)SIZE_MAX < (UINT64_C(1) << 35)) {
            assert(v == NULL);
        } else {
            assert(v && (uint64_t)v->nbytes == ((uint64_t)2 * INT_MAX + 1) * 8);
            fe_tensor_free(v);
        }
        g_cases += 9;
        printf("  ok %-34s\n", "hand_built_parents");
    }
    fe_tensor_free(t);
    printf("PASS test_slice_metadata\n");
}

/* ---- R-1B: serialization of slices ---------------------------------------- */

#define R1B_TMP "test_r1b_slice_tmp.bin"

static long file_size(const char *path, unsigned char *buf, size_t cap) {
    FILE *f = fopen(path, "rb");
    assert(f);
    size_t n = fread(buf, 1, cap, f);
    assert(fgetc(f) == EOF);
    fclose(f);
    return (long)n;
}

/* Save v, check the file byte for byte (header, then exactly the slice's
 * elements in row-major order, nothing after), load it back. */
static void ser_case(const char *name, const FeTensor *v, const float *want,
                     int n) {
    unsigned char fb[256];
    remove(R1B_TMP);
    assert(fe_tensor_save(v, R1B_TMP) == FE_OK);
    const long sz = file_size(R1B_TMP, fb, sizeof fb);
    const long hdr = 16 + 4L * v->ndim + 8;
    if (sz != hdr + 4L * n)
        printf("  %s: file %ld bytes, want %ld\n", name, sz, hdr + 4L * n);
    assert(sz == hdr + 4L * n);
    uint64_t len = 0;
    for (int i = 0; i < 8; i++) len |= (uint64_t)fb[hdr - 8 + i] << (8 * i);
    assert(len == (uint64_t)(4 * n));
    assert(memcmp(fb + hdr, want, (size_t)(4 * n)) == 0);
    FeTensor *back = NULL;
    assert(fe_tensor_load(R1B_TMP, &back) == FE_OK && back);
    assert(back->dtype == DTYPE_FLOAT32 && back->ndim == v->ndim);
    for (int d = 0; d < v->ndim; d++) assert(back->shape[d] == v->shape[d]);
    assert(back->nbytes == (size_t)(4 * n));
    assert(memcmp(back->data, want, (size_t)(4 * n)) == 0);
    fe_tensor_free(back);
    remove(R1B_TMP);
    g_cases++;
    printf("  ok %-34s %ld bytes\n", name, sz);
}

static void test_slice_serialization(void) {
    const int s34[] = {3, 4};
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, 2, s34);
    assert(t);
    for (int i = 0; i < 12; i++) ((float *)t->data)[i] = (float)i;
    const float w_r0[] = {0, 1, 2, 3}, w_r2[] = {8, 9, 10, 11},
                w_c1[] = {1, 5, 9}, w_rr[] = {4, 5, 6, 7, 8, 9, 10, 11},
                w_cc[] = {5, 9};
    FeTensor *r0 = fe_tensor_slice(t, 0, 0, 1);
    FeTensor *r2 = fe_tensor_slice(t, 0, 2, 1);
    FeTensor *c1 = fe_tensor_slice(t, 1, 1, 1);
    FeTensor *rr = fe_tensor_slice(t, 0, 1, 2);
    assert(r0 && r2 && c1 && rr);
    FeTensor *cc = fe_tensor_slice(c1, 0, 1, 2);       /* nested, strided */
    assert(cc);
    /* The first row was written with rows 1-2 after it (80 bytes, R-1)
     * and failed to load. */
    ser_case("save_first_row", r0, w_r0, 4);
    ser_case("save_last_row", r2, w_r2, 4);
    ser_case("save_column", c1, w_c1, 3);
    ser_case("save_rows_1_2", rr, w_rr, 8);
    ser_case("save_nested_column", cc, w_cc, 2);
    fe_tensor_free(cc); fe_tensor_free(rr); fe_tensor_free(c1);
    fe_tensor_free(r2); fe_tensor_free(r0); fe_tensor_free(t);
    printf("PASS test_slice_serialization\n");
}

/* ---- 2. fe_model_run's output copy -------------------------------------- */

/* The smallest artifact: t0[4] --RELU--> t1[4], version 1, t1 planned at
 * offset 0 of a 16-byte data region, the input bound to the caller's
 * tensor. (The F-07 builder of test_artifact.c, fixed to these values.) */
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
static size_t femd_relu4(unsigned char *b) {
    size_t at = put(b, 0, "FEMD", 4);
    at = u32(b, at, 1);                     /* version */
    at = u32(b, at, 2);                     /* tensors */
    at = u32(b, at, 1);                     /* nodes */
    at = u32(b, at, 0);                     /* in_tidx */
    at = u32(b, at, 1);                     /* out_tidx */
    at = u8(b, at, 1); at = u32(b, at, 4);  /* planned input shape [4] */
    for (int t = 0; t < 2; t++) {
        at = u8(b, at, 0);                  /* not a weight */
        at = u8(b, at, DTYPE_FLOAT32);
        at = u8(b, at, 1); at = u32(b, at, 4);
        at = u32(b, at, 0);                 /* act_scale */
        at = u32(b, at, 0);                 /* n_scales */
    }
    at = u8(b, at, FE_OP_RELU);
    at = u8(b, at, 1); at = u8(b, at, 1);
    at = u32(b, at, 0); at = u32(b, at, 1);
    at = u64(b, at, 16);                    /* total_activation_bytes */
    at = u32(b, at, 1);                     /* one lifetime: t1 */
    at = u32(b, at, 1); at = u32(b, at, 0); at = u32(b, at, 0); at = u32(b, at, 16);
    at = u64(b, at, UINT64_MAX);            /* t0 unplanned */
    at = u64(b, at, 0);                     /* t1 at 0 */
    return at;
}

static unsigned char m_wbuf[4096] __attribute__((aligned(64)));
static unsigned char m_abuf[1024] __attribute__((aligned(64)));
static FeModel m_model;

static void run_model_case(const char *name, FeTensor *out, Blk bo,
                           FeStatus want, const FeTensor *in) {
    FeArena wa, aa;
    fe_arena_init(&wa, m_wbuf, sizeof m_wbuf);
    fe_arena_init(&aa, m_abuf, sizeof m_abuf);
    unsigned char *so = malloc(bo.n);
    assert(so);
    memcpy(so, bo.p, bo.n);
    FeTensor o0;
    memcpy(&o0, out, sizeof o0);
    const FeStatus s = fe_model_run(&m_model, &wa, &aa, in, out);
    if (s != want) printf("  %s: got %d, want %d\n", name, (int)s, (int)want);
    assert(s == want);
    guards_ok(bo);
    assert(memcmp(&o0, out, sizeof o0) == 0);
    if (want != FE_OK) assert(memcmp(so, bo.p, bo.n) == 0);
    free(so);
    g_cases++;
    printf("  ok %-34s %d\n", name, (int)want);
}

static void test_model_run_output(void) {
    static unsigned char art[512];
    const size_t n = femd_relu4(art);
    FeArena wa;
    fe_arena_init(&wa, m_wbuf, sizeof m_wbuf);
    assert(fe_model_load_mem(art, n, &wa, &m_model) == FE_OK);

    const int s4[] = {4}, s22[] = {2, 2}, s5[] = {5};
    FeTensor *in = fe_tensor_alloc(DTYPE_FLOAT32, 1, s4);
    assert(in);
    const float x[4] = {-2.0f, -1.0f, 0.5f, 3.0f}, y[4] = {0, 0, 0.5f, 3.0f};
    memcpy(in->data, x, sizeof x);

    /* Valid output; and a [2,2] output (reshape semantics, as before). */
    Blk bo = blk_new(16);
    FeTensor out = mk(pay(bo), DTYPE_FLOAT32, 1, s4, 16);
    run_model_case("run_valid", &out, bo, FE_OK, in);
    assert(memcmp(pay(bo), y, 16) == 0);
    FeTensor out22 = mk(pay(bo), DTYPE_FLOAT32, 2, s22, 16);
    memset(pay(bo), 0, 16);
    run_model_case("run_output_reshaped", &out22, bo, FE_OK, in);
    assert(memcmp(pay(bo), y, 16) == 0);
    blk_free(bo);

    /* The caller's output buffer holds 8 bytes; its shape claims 16. The
     * old copy wrote src->nbytes = 16 into it. */
    Blk bs = blk_new(8);
    FeTensor small = mk(pay(bs), DTYPE_FLOAT32, 1, s4, 8);
    run_model_case("run_output_capacity_short", &small, bs, FE_ERR_SHAPE, in);
    blk_free(bs);

    Blk b5 = blk_new(20);
    FeTensor o5 = mk(pay(b5), DTYPE_FLOAT32, 1, s5, 20);
    run_model_case("run_output_count_mismatch", &o5, b5, FE_ERR_SHAPE, in);
    blk_free(b5);

    Blk bi = blk_new(16);
    FeTensor oi = mk(pay(bi), DTYPE_INT32, 1, s4, 16);
    run_model_case("run_output_dtype_mismatch", &oi, bi, FE_ERR_DTYPE, in);
    FeTensor on = mk(NULL, DTYPE_FLOAT32, 1, s4, 16);
    run_model_case("run_output_data_null", &on, bi, FE_ERR_NULL, in);
    blk_free(bi);

    fe_tensor_free(in);
    printf("PASS test_model_run_output\n");
}

/* R-1B: RELU on [1,4] as version 2 with the input planned into the arena
 * (t0 at 0, t1 at 16), so fe_model_run copies the caller's input into its
 * slot, which requires slot->nbytes == input->nbytes (and the input's shape
 * to be exactly [1,4]: a row of a [3,4]). */
static size_t femd_relu14_v2(unsigned char *b) {
    size_t at = put(b, 0, "FEMD", 4);
    at = u32(b, at, 2);                     /* version */
    at = u32(b, at, 2);                     /* tensors */
    at = u32(b, at, 1);                     /* nodes */
    at = u32(b, at, 0);                     /* in_tidx */
    at = u32(b, at, 1);                     /* out_tidx */
    at = u8(b, at, 2); at = u32(b, at, 1); at = u32(b, at, 4);  /* [1,4] */
    for (int t = 0; t < 2; t++) {
        at = u8(b, at, 0);
        at = u8(b, at, DTYPE_FLOAT32);
        at = u8(b, at, 2); at = u32(b, at, 1); at = u32(b, at, 4);
        at = u32(b, at, 0);
        at = u32(b, at, 0);
    }
    at = u8(b, at, FE_OP_RELU);
    at = u8(b, at, 1); at = u8(b, at, 1);
    at = u32(b, at, 0); at = u32(b, at, 1);
    at = u64(b, at, 32);                    /* total_activation_bytes */
    at = u32(b, at, 2);                     /* lifetimes: t0, t1 */
    at = u32(b, at, 0); at = u32(b, at, 0); at = u32(b, at, 0); at = u32(b, at, 16);
    at = u32(b, at, 1); at = u32(b, at, 0); at = u32(b, at, 0); at = u32(b, at, 16);
    at = u64(b, at, 0);                     /* t0 at 0 */
    at = u64(b, at, 16);                    /* t1 at 16 */
    at = u8(b, at, 1);                      /* input_planned */
    at = u32(b, at, 0);                     /* n_ws */
    return at;
}

static void test_model_run_input_slice(void) {
    static unsigned char art[512];
    const size_t n = femd_relu14_v2(art);
    FeArena wa;
    fe_arena_init(&wa, m_wbuf, sizeof m_wbuf);
    assert(fe_model_load_mem(art, n, &wa, &m_model) == FE_OK);
    assert(m_model.plan.input_planned == 1);

    const int s34[] = {3, 4}, s44[] = {4, 4}, s4[] = {4};
    FeTensor *p = fe_tensor_alloc(DTYPE_FLOAT32, 2, s34);
    assert(p);
    for (int i = 0; i < 12; i++) ((float *)p->data)[i] = (float)(i - 6);
    /* Rows 0 and 1 of p as the input: their nbytes is their own 16 bytes,
     * as the slot's is. R-1 gave them 48 and 32 and the run refused them. */
    for (int r = 0; r < 2; r++) {
        FeTensor *row = fe_tensor_slice(p, 0, r, 1);
        assert(row && row->nbytes == 16);
        Blk bo = blk_new(16);
        FeTensor out = mk(pay(bo), DTYPE_FLOAT32, 1, s4, 16);
        run_model_case(r ? "run_input_row1_slice" : "run_input_row0_slice",
                       &out, bo, FE_OK, row);
        for (int i = 0; i < 4; i++) {
            const float x = (float)(4 * r + i - 6);
            assert(((float *)pay(bo))[i] == (x > 0 ? x : 0.0f));
        }
        blk_free(bo);
        fe_tensor_free(row);
    }
    /* Column 0 of a [4,4] as a [1,4] (row 0 of its transpose, strides
     * [1,4]): its reach is 13 floats, so the exact-nbytes check refuses it
     * rather than byte-copying elements 0..3 of the parent, a row. Before
     * R-1 its nbytes was 16 and that happened. (fe_model_run copies a
     * planned input as raw bytes; a strided input whose reach equals its
     * logical size, such as a full transpose, is a separate, pre-existing
     * issue.) */
    FeTensor *q = fe_tensor_alloc(DTYPE_FLOAT32, 2, s44);
    assert(q);
    FeTensor *qt = fe_tensor_transpose(q, 0, 1);
    assert(qt);
    FeTensor *col = fe_tensor_slice(qt, 0, 0, 1);
    assert(col && col->shape[0] == 1 && col->shape[1] == 4);
    assert(!fe_tensor_is_contiguous(col) && col->nbytes == 52);
    Blk bo = blk_new(16);
    FeTensor out = mk(pay(bo), DTYPE_FLOAT32, 1, s4, 16);
    run_model_case("run_input_column_slice", &out, bo, FE_ERR_SHAPE, col);
    blk_free(bo);
    fe_tensor_free(col); fe_tensor_free(qt); fe_tensor_free(q); fe_tensor_free(p);
    printf("PASS test_model_run_input_slice\n");
}

/* ---- 3. constant-folding FLATTEN ---------------------------------------- */

static unsigned char f_arena[4096] __attribute__((aligned(64)));

/* w (a weight, the hand-built tensor *wt) --FLATTEN--> out (out_dt, [2,3]).
 * Returns the fold's status; on success *pub is the published tensor. */
static FeStatus fold_flatten(FeTensor *wt, FeDtype out_dt, FeGraph *g,
                             FeArena *arena, int *t_out) {
    const int s23[] = {2, 3};
    fe_graph_init(g);
    int t_w = fe_graph_add_tensor(g, "w", wt->dtype, 2, s23, 0);
    *t_out  = fe_graph_add_tensor(g, "out", out_dt, 2, s23, 0);
    g->tensors[t_w].is_weight = 1;
    g->tensors[t_w].tensor = wt;
    int q_in[] = {t_w}, q_out[] = {*t_out};
    assert(fe_graph_add_node(g, "flat", FE_OP_FLATTEN, q_in, 1, q_out, 1) >= 0);
    memset(f_arena, 0xA5, sizeof f_arena);
    fe_arena_init(arena, f_arena, sizeof f_arena);
    return fe_pass_fold_constants(g, arena);
}

static void fold_case(const char *name, size_t w_bytes, size_t w_nbytes,
                      FeDtype out_dt, FeStatus want) {
    static FeGraph g;
    const int s23[] = {2, 3};
    Blk bw = blk_new(w_bytes);
    fill_f32(bw, w_bytes / 4, 1.0f);
    unsigned char *sw = malloc(bw.n);
    assert(sw);
    memcpy(sw, bw.p, bw.n);
    FeTensor w = mk(pay(bw), DTYPE_FLOAT32, 2, s23, w_nbytes);
    FeTensor w0;
    memcpy(&w0, &w, sizeof w0);
    FeArena arena;
    int t_out;
    const FeStatus s = fold_flatten(&w, out_dt, &g, &arena, &t_out);
    if (s != want) printf("  %s: got %d, want %d\n", name, (int)s, (int)want);
    assert(s == want);
    guards_ok(bw);
    assert(memcmp(sw, bw.p, bw.n) == 0);            /* the weight is read only */
    assert(memcmp(&w0, &w, sizeof w) == 0);
    const FeNode *node = &g.nodes[0];
    if (want == FE_OK) {
        /* Published: a constant [2,3] holding the weight's six floats, and
         * nothing in the arena after its 24 bytes. */
        const FeTensor *o = g.tensors[t_out].tensor;
        assert(g.tensors[t_out].is_weight == 1 && o);
        assert(node->op == FE_OP_INPUT);
        assert(memcmp(o->data, pay(bw), 24) == 0);
        const unsigned char *end = (const unsigned char *)o->data + 24;
        for (const unsigned char *p = end; p < f_arena + sizeof f_arena; p++)
            assert(*p == 0xA5);
    } else {
        /* Graph state unchanged: the node is still FLATTEN, the output is
         * not published, and no data byte of the arena was written (only
         * the output's header, at the arena's start). */
        assert(node->op == FE_OP_FLATTEN && node->n_inputs == 1);
        assert(g.tensors[t_out].is_weight == 0 && !g.tensors[t_out].tensor);
        for (size_t i = sizeof(FeTensor); i < sizeof f_arena; i++)
            assert(f_arena[i] == 0xA5);
    }
    free(sw);
    blk_free(bw);
    g_cases++;
    printf("  ok %-34s %d\n", name, (int)want);
}

static void test_fold_flatten(void) {
    fold_case("fold_valid", 24, 24, DTYPE_FLOAT32, FE_OK);
    /* A weight in a 48-byte buffer: the reshape view inherits nbytes 48 and
     * the old copy wrote 48 bytes into the 24-byte arena output. */
    fold_case("fold_weight_nbytes_slack", 48, 48, DTYPE_FLOAT32, FE_OK);
    /* nbytes below the shape: refused, graph untouched (the old copy moved
     * 20 bytes and published a constant with 4 bytes of arena garbage). */
    fold_case("fold_weight_nbytes_short", 24, 20, DTYPE_FLOAT32, FE_ERR_SHAPE);
    fold_case("fold_output_dtype", 24, 24, DTYPE_INT32, FE_ERR_DTYPE);
    printf("PASS test_fold_flatten\n");
}

/* With no argument every group runs (ctest). With one, only the named group
 * runs, so a mutant can be checked against one regression on its own. */
int main(int argc, char **argv) {
    static const struct { const char *name; void (*fn)(void); } groups[] = {
        {"direct", test_direct},
        {"slice_views", test_slice_views},
        {"slice_metadata", test_slice_metadata},
        {"slice_serialization", test_slice_serialization},
        {"model_run_output", test_model_run_output},
        {"model_run_input_slice", test_model_run_input_slice},
        {"fold_flatten", test_fold_flatten},
    };
    const int ng = (int)(sizeof groups / sizeof groups[0]);
    setvbuf(stdout, NULL, _IONBF, 0);
    int ran = 0;
    for (int i = 0; i < ng; i++) {
        if (argc > 1 && strcmp(argv[1], groups[i].name) != 0) continue;
        groups[i].fn();
        ran++;
    }
    if (ran == 0) {
        printf("unknown group '%s'\n", argv[1]);
        return 2;
    }
    printf("PASS test_r1_tensor_copy (%d cases)\n", g_cases);
    return 0;
}
