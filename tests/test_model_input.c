/*
 * tests/test_model_input.c — sprint day 1: fe_model_run's input contract.
 *
 * A v2 artifact plans the graph input into the activation arena, and
 * fe_model_run copied the caller's input into that slot with
 *     if (slot->nbytes != input->nbytes) refuse;  memcpy(slot, input, nbytes)
 * so any view whose nbytes equalled the slot's was copied in memory order,
 * not logical order: the full transpose of a square tensor (reach == logical
 * size), a broadcast or strided view whose nbytes a caller set to the
 * logical size, and an INT32 input to a FLOAT32 model all ran and produced
 * wrong inference with FE_OK. The check also ran after the arena had been
 * reset and the plan applied. A v1 artifact binds the input in place, and
 * the first kernel (RELU here) walked it as a flat array.
 *
 * Contract now (runtime/model_ser.h): planned shape, graph-input dtype,
 * dense (row-major contiguous, nbytes covering the shape, data present),
 * and no element inside the activation buffer; checked before any runtime
 * state changes. Every case runs on a v2 (planned input) and a v1 (bound
 * input) RELU [4,4] artifact. For every case the caller's input header and
 * backing bytes are unchanged; for every refusal the activation buffer, the
 * arena struct, the whole FeModel and the caller's output are unchanged
 * too; for every success the output is RELU of the input in logical order.
 *
 * Failures are counted, not asserted, so one run lists every case a build
 * gets wrong (the pre-fix evidence); the exit status is 1 if any failed.
 * `test_model_input <group>` runs one group: supported, rejected_views,
 * malformed, arena_overlap.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../runtime/model_ser.h"

#define R 4
#define C 4
#define NE (R * C)
#define BYTES (NE * 4)
#define ACT_SIZE 4096

static int g_cases, g_fail;

/* ---- FEMD builder -------------------------------------------------------- */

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

/* t0[4,4] --RELU--> t1[4,4], float32. Version 2: t0 planned at 0 and t1 at
 * 64, input_planned. Version 1: t0 bound to the caller, t1 at 0. */
static size_t femd_relu44(unsigned char *b, int version) {
    size_t at = put(b, 0, "FEMD", 4);
    at = u32(b, at, (uint32_t)version);
    at = u32(b, at, 2);                     /* tensors */
    at = u32(b, at, 1);                     /* nodes */
    at = u32(b, at, 0);                     /* in_tidx */
    at = u32(b, at, 1);                     /* out_tidx */
    at = u8(b, at, 2); at = u32(b, at, R); at = u32(b, at, C);
    for (int t = 0; t < 2; t++) {
        at = u8(b, at, 0);                  /* not a weight */
        at = u8(b, at, DTYPE_FLOAT32);
        at = u8(b, at, 2); at = u32(b, at, R); at = u32(b, at, C);
        at = u32(b, at, 0);                 /* act_scale */
        at = u32(b, at, 0);                 /* n_scales */
    }
    at = u8(b, at, FE_OP_RELU);
    at = u8(b, at, 1); at = u8(b, at, 1);
    at = u32(b, at, 0); at = u32(b, at, 1);
    if (version == 2) {
        at = u64(b, at, 2 * BYTES);
        at = u32(b, at, 2);
        at = u32(b, at, 0); at = u32(b, at, 0); at = u32(b, at, 0); at = u32(b, at, BYTES);
        at = u32(b, at, 1); at = u32(b, at, 0); at = u32(b, at, 0); at = u32(b, at, BYTES);
        at = u64(b, at, 0);
        at = u64(b, at, BYTES);
        at = u8(b, at, 1);                  /* input_planned */
        at = u32(b, at, 0);                 /* n_ws */
    } else {
        at = u64(b, at, BYTES);
        at = u32(b, at, 1);
        at = u32(b, at, 1); at = u32(b, at, 0); at = u32(b, at, 0); at = u32(b, at, BYTES);
        at = u64(b, at, UINT64_MAX);        /* t0: the caller's */
        at = u64(b, at, 0);
    }
    return at;
}

/* ---- model, arenas and snapshots ----------------------------------------- */

static unsigned char g_wbuf[4096] __attribute__((aligned(64)));
/* The activation arena is ACT_SIZE bytes starting PRE bytes into g_abuf;
 * the bytes before and after it are outside it (inputs placed there must be
 * accepted). Day 2: the arena used to start at g_abuf[0], so no input could
 * lie before it or straddle its start. */
#define PRE 256
static unsigned char g_abuf[PRE + 2 * ACT_SIZE] __attribute__((aligned(64)));
static unsigned char g_abuf_snap[PRE + 2 * ACT_SIZE];
#define ARENA (g_abuf + PRE)
static FeModel g_m, g_m_snap;
static FeArena g_wa, g_aa;
static int g_version;

static void load(int version) {
    static unsigned char art[1024];
    const size_t n = femd_relu44(art, version);
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    if (fe_model_load_mem(art, n, &g_wa, &g_m) != FE_OK ||
        g_m.plan.input_planned != (version == 2)) {
        printf("FATAL: v%d artifact did not load\n", version);
        exit(2);
    }
    memset(g_abuf, 0xA5, sizeof g_abuf);
    fe_arena_init(&g_aa, ARENA, ACT_SIZE);
    g_version = version;
}

/* A hand-built view: the struct is public, so this is any caller's tensor. */
static FeTensor mk(void *data, FeDtype dt, int ndim, const int *shape,
                   const int *strides, size_t nbytes) {
    FeTensor t;
    memset(&t, 0, sizeof t);
    t.data = data; t.dtype = dt; t.ndim = ndim; t.nbytes = nbytes;
    for (int d = 0; d < ndim; d++) { t.shape[d] = shape[d]; t.strides[d] = strides[d]; }
    return t;
}

static float logical(const FeTensor *in, int i, int j) {
    const int idx[2] = {i, j};
    return fe_tensor_get_f32(in, idx);
}

/*
 * Run `in` through the loaded model. `back`/`back_n` is the caller's whole
 * backing block (checked unchanged). want == FE_OK: the output must be
 * RELU of in's logical elements. want != FE_OK: nothing may change.
 */
static void run_case(const char *name, const FeTensor *in,
                     const void *back, size_t back_n, FeStatus want) {
    const int s44[] = {R, C};
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, s44);
    if (!out) { printf("FATAL: alloc\n"); exit(2); }
    memset(out->data, 0x5A, BYTES);
    unsigned char out_snap[BYTES];
    memcpy(out_snap, out->data, BYTES);
    unsigned char *back_snap = malloc(back_n ? back_n : 1);
    if (!back_snap) { printf("FATAL: alloc\n"); exit(2); }
    if (back_n) memcpy(back_snap, back, back_n);
    FeTensor in_snap = *in;
    memcpy(g_abuf_snap, g_abuf, sizeof g_abuf);
    const FeArena aa_snap = g_aa;
    memcpy(&g_m_snap, &g_m, sizeof g_m);

    const FeStatus s = fe_model_run(&g_m, &g_wa, &g_aa, in, out);
    int ok = (s == want);
    char why[160] = "";

    if (memcmp(&in_snap, in, sizeof in_snap) != 0 ||
        (back_n && memcmp(back_snap, back, back_n) != 0)) {
        ok = 0; snprintf(why, sizeof why, " input changed");
    }
    if (s == FE_OK) {
        /* Correct inference, or (on an unexpected OK) which order it used. */
        int logical_ok = in->dtype == DTYPE_FLOAT32;
        for (int i = 0; i < R && logical_ok; i++)
            for (int j = 0; j < C; j++) {
                const float x = logical(in, i, j);
                if (((float *)out->data)[i * C + j] != (x > 0 ? x : 0.0f))
                    { logical_ok = 0; break; }
            }
        if (!logical_ok) {
            ok = 0;
            snprintf(why + strlen(why), sizeof why - strlen(why),
                     " FE_OK with output not RELU(input) in logical order");
        }
    } else {
        if (memcmp(g_abuf_snap, g_abuf, sizeof g_abuf) != 0) {
            ok = 0; strncat(why, " activation buffer changed", sizeof why - strlen(why) - 1);
        }
        if (memcmp(&aa_snap, &g_aa, sizeof aa_snap) != 0) {
            ok = 0; strncat(why, " arena struct changed", sizeof why - strlen(why) - 1);
        }
        if (memcmp(&g_m_snap, &g_m, sizeof g_m) != 0) {
            ok = 0; strncat(why, " model changed", sizeof why - strlen(why) - 1);
        }
        if (memcmp(out_snap, out->data, BYTES) != 0) {
            ok = 0; strncat(why, " output changed", sizeof why - strlen(why) - 1);
        }
    }
    g_cases++;
    if (ok) {
        printf("  ok   v%d %-34s %d\n", g_version, name, (int)want);
    } else {
        g_fail++;
        printf("  FAIL v%d %-34s got %d want %d%s\n", g_version, name,
               (int)s, (int)want, why);
    }
    free(back_snap);
    fe_tensor_free(out);
}

/* A row-major float block holding k - 7.5 at element k (signed, distinct). */
static FeTensor *filled(int ndim, const int *shape) {
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, ndim, shape);
    if (!t) { printf("FATAL: alloc\n"); exit(2); }
    for (size_t k = 0; k < t->nbytes / 4; k++) ((float *)t->data)[k] = (float)k - 7.5f;
    return t;
}

/* ---- groups -------------------------------------------------------------- */

/* Dense inputs, including dense views: all run, in logical order. */
static void group_supported(void) {
    const int s44[] = {R, C}, s64[] = {6, 4}, s84[] = {8, 4}, s16[] = {16};
    const int st44[] = {C, 1};

    FeTensor *a = filled(2, s44);
    run_case("contiguous", a, a->data, a->nbytes, FE_OK);
    run_case("contiguous_again", a, a->data, a->nbytes, FE_OK);

    /* A caller buffer larger than the shape: only the logical bytes count. */
    /* Day 2: 100 floats, so a copy of nbytes (not the logical 64 bytes)
     * would run through the plan's metadata and the next slot. */
    float *big = malloc(100 * sizeof(float));
    for (int k = 0; k < 100; k++) big[k] = (float)k - 7.5f;
    FeTensor bigt = mk(big, DTYPE_FLOAT32, 2, s44, st44, 100 * sizeof(float));
    run_case("contiguous_extra_capacity", &bigt, big, 100 * sizeof(float), FE_OK);

    /* Rows 1..4 of a [6,4]: contiguous, nbytes 64 (R-1B). */
    FeTensor *p6 = filled(2, s64);
    FeTensor *rows = fe_tensor_slice(p6, 0, 1, R);
    run_case("row_slice", rows, p6->data, p6->nbytes, FE_OK);

    /* Rows 2..7 of an [8,4], then rows 1..4 of that: nested, contiguous. */
    FeTensor *p8 = filled(2, s84);
    FeTensor *r6 = fe_tensor_slice(p8, 0, 2, 6);
    FeTensor *r4 = r6 ? fe_tensor_slice(r6, 0, 1, R) : NULL;
    if (!r4) { printf("FATAL: slice\n"); exit(2); }
    run_case("nested_row_slice", r4, p8->data, p8->nbytes, FE_OK);

    /* A reshape view of a [16]. */
    FeTensor *f = filled(1, s16);
    FeTensor *rv = fe_tensor_reshape(f, 2, s44);
    if (!rv) { printf("FATAL: reshape\n"); exit(2); }
    run_case("reshape_view", rv, f->data, f->nbytes, FE_OK);

    /* A transpose packed by the caller, as the contract asks. */
    FeTensor *at = fe_tensor_transpose(a, 0, 1);
    FeTensor *packed = at ? fe_tensor_contiguous(at) : NULL;
    if (!packed) { printf("FATAL: pack\n"); exit(2); }
    run_case("transpose_packed_by_caller", packed, packed->data, packed->nbytes, FE_OK);

    fe_tensor_free(packed); fe_tensor_free(at);
    fe_tensor_free(rv); fe_tensor_free(f);
    fe_tensor_free(r4); fe_tensor_free(r6); fe_tensor_free(p8);
    fe_tensor_free(rows); fe_tensor_free(p6);
    free(big); fe_tensor_free(a);
}

/* Well-formed but non-dense views: refused, whatever their nbytes. */
static void group_rejected_views(void) {
    const int s44[] = {R, C}, s46[] = {4, 6}, s14[] = {1, 4};

    /* The full transpose of a square tensor: reach == logical size (64),
     * so nbytes matched the slot and it was copied in memory order. */
    FeTensor *a = filled(2, s44);
    FeTensor *at = fe_tensor_transpose(a, 0, 1);
    run_case("full_transpose_square", at, a->data, a->nbytes, FE_ERR_SHAPE);

    /* Columns 0..3 of a [4,6]: strides [6,1], nbytes 88 (its reach). */
    FeTensor *w = filled(2, s46);
    FeTensor *cols = fe_tensor_slice(w, 1, 0, C);
    run_case("column_block_slice", cols, w->data, w->nbytes, FE_ERR_SHAPE);

    /* The same view with nbytes cut to the logical 64 by a caller: strided
     * metadata that understates its reach. Was memcpy'd as dense. */
    FeTensor cut = *cols;
    cut.owns_data = false;
    cut.nbytes = BYTES;
    run_case("column_block_nbytes_logical", &cut, w->data, w->nbytes, FE_ERR_SHAPE);

    /* Rows 0..3 of the transpose of a [4,6] (a [6,4] view, strides [1,6]):
     * a nested strided view. */
    FeTensor *wt = fe_tensor_transpose(w, 0, 1);
    FeTensor *wtr = wt ? fe_tensor_slice(wt, 0, 0, R) : NULL;
    if (!wtr) { printf("FATAL: slice\n"); exit(2); }
    run_case("nested_transpose_slice", wtr, w->data, w->nbytes, FE_ERR_SHAPE);

    /* A [1,4] broadcast to [4,4] (strides [0,1], nbytes 16). */
    FeTensor *row = filled(2, s14);
    FeTensor *bc = fe_tensor_broadcast_to(row, 2, s44);
    if (!bc) { printf("FATAL: broadcast\n"); exit(2); }
    run_case("broadcast_view", bc, row->data, row->nbytes, FE_ERR_SHAPE);

    /* The same broadcast over a 64-byte block, nbytes 64: was memcpy'd. */
    float *blk = malloc(BYTES);
    for (int k = 0; k < NE; k++) blk[k] = (float)k - 7.5f;
    const int st01[] = {0, 1};
    FeTensor bc64 = mk(blk, DTYPE_FLOAT32, 2, s44, st01, BYTES);
    run_case("broadcast_nbytes_logical", &bc64, blk, BYTES, FE_ERR_SHAPE);

    /* Column-major strides over a 64-byte block (a hand-built transpose). */
    const int st_cm[] = {1, 4};
    FeTensor cm = mk(blk, DTYPE_FLOAT32, 2, s44, st_cm, BYTES);
    run_case("column_major_hand_built", &cm, blk, BYTES, FE_ERR_SHAPE);

    free(blk);
    fe_tensor_free(bc); fe_tensor_free(row);
    fe_tensor_free(wtr); fe_tensor_free(wt);
    fe_tensor_free(cols); fe_tensor_free(w);
    fe_tensor_free(at); fe_tensor_free(a);
}

/* Malformed metadata, wrong dtype or shape: refused before anything runs. */
static void group_malformed(void) {
    const int s44[] = {R, C}, s45[] = {4, 5}, s144[] = {1, 4, 4}, s16[] = {16};
    const int st44[] = {C, 1}, st45[] = {5, 1}, st144[] = {16, 4, 1}, st1[] = {1};
    float *blk = malloc(32 * sizeof(float));
    for (int k = 0; k < 32; k++) blk[k] = (float)k - 7.5f;
    const size_t bn = 32 * sizeof(float);

    FeTensor t;
    t = mk(blk, DTYPE_FLOAT32, 2, s44, st44, BYTES - 4);
    run_case("nbytes_short", &t, blk, bn, FE_ERR_SHAPE);
    t = mk(blk, DTYPE_FLOAT32, 2, s44, st44, 0);
    run_case("nbytes_zero", &t, blk, bn, FE_ERR_SHAPE);
    t = mk(NULL, DTYPE_FLOAT32, 2, s44, st44, BYTES);
    run_case("data_null", &t, NULL, 0, FE_ERR_NULL);
    /* Row 3 first, walking backwards: a negative row stride. */
    const int st_neg[] = {-C, 1};
    t = mk(blk + 12, DTYPE_FLOAT32, 2, s44, st_neg, BYTES);
    run_case("negative_stride", &t, blk, bn, FE_ERR_SHAPE);
    /* Row stride 5 with nbytes 80: in bounds, not dense. */
    t = mk(blk, DTYPE_FLOAT32, 2, s44, st45, 20 * sizeof(float));
    run_case("row_padding_stride", &t, blk, bn, FE_ERR_SHAPE);
    /* Same width, wrong dtype: an INT32 input was memcpy'd as float32. */
    t = mk(blk, DTYPE_INT32, 2, s44, st44, BYTES);
    run_case("dtype_int32_same_width", &t, blk, bn, FE_ERR_DTYPE);
    t = mk(blk, DTYPE_FLOAT64, 2, s44, (const int[]){C, 1}, 2 * BYTES);
    run_case("dtype_float64", &t, blk, bn, FE_ERR_DTYPE);
    t = mk(blk, DTYPE_INT8, 2, s44, st44, NE);
    run_case("dtype_int8", &t, blk, bn, FE_ERR_DTYPE);
    t = mk(blk, DTYPE_FLOAT32, 2, s45, st45, 20 * sizeof(float));
    run_case("shape_4x5", &t, blk, bn, FE_ERR_SHAPE);
    t = mk(blk, DTYPE_FLOAT32, 3, s144, st144, BYTES);
    run_case("rank_3", &t, blk, bn, FE_ERR_SHAPE);
    t = mk(blk, DTYPE_FLOAT32, 1, s16, st1, BYTES);
    run_case("rank_1_same_count", &t, blk, bn, FE_ERR_SHAPE);
    t = mk(blk, DTYPE_FLOAT32, 0, s16, st1, BYTES);
    run_case("rank_0", &t, blk, bn, FE_ERR_SHAPE);
    t = mk(blk, DTYPE_FLOAT32, 2, s44, st44, BYTES);
    t.ndim = FERRITE_MAX_DIMS + 1;
    run_case("rank_over_max", &t, blk, bn, FE_ERR_SHAPE);
    t = mk(blk, DTYPE_FLOAT32, 2, s44, st44, BYTES);
    t.dtype = (FeDtype)77;
    run_case("dtype_unknown", &t, blk, bn, FE_ERR_DTYPE);
    /* Day 2 (review): data 2 bytes off float alignment. v1 bound it in
     * place and the kernel dereferenced it as float. */
    t = mk((char *)blk + 2, DTYPE_FLOAT32, 2, s44, st44, BYTES);
    run_case("data_misaligned", &t, blk, bn, FE_ERR_SHAPE);
    /* Day 2 (review): an activation arena with no buffer was refused by
     * fe_plan_apply only after the reset. */
    {
        /* Second review: a run must have bound the model first, and the
         * arena must carry a nonzero offset and peak, or a post-reset
         * refusal (nulled bindings, offset reset) would look the same. */
        t = mk(blk, DTYPE_FLOAT32, 2, s44, st44, BYTES);
        run_case("valid_run_before_null_arena", &t, blk, bn, FE_OK);
        FeArena z;
        memset(&z, 0, sizeof z);
        z.size = ACT_SIZE;
        z.offset = 32;
        z.peak = 64;
        memcpy(&g_m_snap, &g_m, sizeof g_m);
        const int s44o[] = {R, C};
        FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, s44o);
        const FeStatus s = fe_model_run(&g_m, &g_wa, &z, &t, out);
        const int ok = s == FE_ERR_NULL && memcmp(&g_m_snap, &g_m, sizeof g_m) == 0 &&
                       z.base == NULL && z.offset == 32 && z.peak == 64 && z.size == ACT_SIZE;
        g_cases++;
        if (ok) printf("  ok   v%d %-34s %d\n", g_version, "arena_base_null", (int)FE_ERR_NULL);
        else { g_fail++; printf("  FAIL v%d %-34s got %d want %d (or state changed)\n",
                                g_version, "arena_base_null", (int)s, (int)FE_ERR_NULL); }
        fe_tensor_free(out);
    }
    free(blk);
}

/* An input whose elements lie in the activation buffer: the plan owns those
 * bytes (and fe_plan_apply writes tensor metadata there) before the input
 * is read. Right after the buffer is outside it and fine. */
static void group_arena_overlap(void) {
    const int s44[] = {R, C}, st44[] = {C, 1};
    float vals[NE];
    for (int k = 0; k < NE; k++) vals[k] = (float)k - 7.5f;
    float *inside = (float *)(ARENA + 512);
    float *straddle = (float *)(ARENA + ACT_SIZE - 16);
    float *after = (float *)(ARENA + ACT_SIZE);
    float *straddle0 = (float *)(ARENA - 16);
    float *before = (float *)(ARENA - BYTES);
    FeTensor t;

    /* Right after the plan's data region, where fe_plan_apply places the
     * planned tensors' FeTensor headers: before the fix this input was
     * overwritten by metadata before it was read. */
    float *meta = (float *)(ARENA + (g_version == 2 ? 2 * BYTES : BYTES));
    memcpy(meta, vals, BYTES);
    t = mk(meta, DTYPE_FLOAT32, 2, s44, st44, BYTES);
    run_case("at_plan_metadata", &t, meta, BYTES, FE_ERR_SHAPE);
    memset(g_abuf, 0xA5, sizeof g_abuf);

    memcpy(inside, vals, BYTES);
    t = mk(inside, DTYPE_FLOAT32, 2, s44, st44, BYTES);
    run_case("inside_activation_buffer", &t, inside, BYTES, FE_ERR_SHAPE);
    memcpy(straddle, vals, BYTES);
    t = mk(straddle, DTYPE_FLOAT32, 2, s44, st44, BYTES);
    run_case("straddles_buffer_end", &t, straddle, BYTES, FE_ERR_SHAPE);
    memcpy(after, vals, BYTES);
    t = mk(after, DTYPE_FLOAT32, 2, s44, st44, BYTES);
    run_case("just_after_buffer", &t, after, BYTES, FE_OK);
    memset(g_abuf, 0xA5, sizeof g_abuf);
    /* Day 2: starting before the buffer and running into it; and ending
     * exactly at its first byte (outside). */
    memcpy(straddle0, vals, BYTES);
    t = mk(straddle0, DTYPE_FLOAT32, 2, s44, st44, BYTES);
    run_case("straddles_buffer_start", &t, straddle0, BYTES, FE_ERR_SHAPE);
    memset(g_abuf, 0xA5, sizeof g_abuf);
    memcpy(before, vals, BYTES);
    t = mk(before, DTYPE_FLOAT32, 2, s44, st44, BYTES);
    run_case("just_before_buffer", &t, before, BYTES, FE_OK);
    memset(g_abuf, 0xA5, sizeof g_abuf);
    /* Day 2 (review): the FeTensor header inside the activation buffer
     * (where fe_plan_apply writes metadata), its data outside. The reset
     * and plan overwrote the header the copy (v2) or kernels (v1) read. */
    {
        float *ext = malloc(BYTES);
        memcpy(ext, vals, BYTES);
        FeTensor *hdr = (FeTensor *)(void *)meta;
        *hdr = mk(ext, DTYPE_FLOAT32, 2, s44, st44, BYTES);
        run_case("header_inside_activation_buffer", hdr, ext, BYTES, FE_ERR_SHAPE);
        memset(g_abuf, 0xA5, sizeof g_abuf);
        free(ext);
    }
    /* Resume pass (mutant I12): a dense input ending exactly at the buffer,
     * its nbytes 64 bytes longer (spare capacity running into the buffer).
     * Only the logical bytes are read, so the contract accepts it; an
     * overlap test sized by nbytes would refuse it. */
    memcpy(before, vals, BYTES);
    t = mk(before, DTYPE_FLOAT32, 2, s44, st44, BYTES + 64);
    run_case("extra_capacity_tail_into_buffer", &t, before, BYTES, FE_OK);
    memset(g_abuf, 0xA5, sizeof g_abuf);
    /* Resume pass (mutant I13): an arena whose buffer ends exactly at the top
     * of the address space, base + size == 2^N, with an input inside it.
     * Nothing here is dereferenced when the input is refused, so the
     * addresses need not be mapped. The Day 1 test formed base + size,
     * which wraps to 0: it missed the overlap and went on to reset the
     * arena and apply the plan at those addresses. */
    {
        FeArena top;
        memset(&top, 0, sizeof top);
        top.base = (unsigned char *)(uintptr_t)(UINTPTR_MAX - 127);
        top.size = 128;
        float *fake = (float *)(void *)(uintptr_t)(UINTPTR_MAX - 127 + 32);
        t = mk(fake, DTYPE_FLOAT32, 2, s44, st44, BYTES);
        const FeArena top0 = top;
        memcpy(&g_m_snap, &g_m, sizeof g_m);
        FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, s44);
        const FeStatus s = fe_model_run(&g_m, &g_wa, &top, &t, out);
        const int ok = s == FE_ERR_SHAPE && memcmp(&top0, &top, sizeof top) == 0 &&
                       memcmp(&g_m_snap, &g_m, sizeof g_m) == 0;
        g_cases++;
        if (ok) printf("  ok   v%d %-34s %d\n", g_version, "arena_ends_at_address_top", (int)FE_ERR_SHAPE);
        else { g_fail++; printf("  FAIL v%d %-34s got %d want %d (or state changed)\n",
                                g_version, "arena_ends_at_address_top", (int)s, (int)FE_ERR_SHAPE); }
        fe_tensor_free(out);
    }
}

typedef struct { const char *name; void (*fn)(void); } Group;
static const Group groups[] = {
    {"supported", group_supported},
    {"rejected_views", group_rejected_views},
    {"malformed", group_malformed},
    {"arena_overlap", group_arena_overlap},
};

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);   /* a sanitizer abort keeps every earlier line */
    const int ng = (int)(sizeof groups / sizeof groups[0]);
    int ran = 0;
    for (int gi = 0; gi < ng; gi++) {
        if (argc > 1 && strcmp(argv[1], groups[gi].name) != 0) continue;
        ran++;
        for (int v = 2; v >= 1; v--) {
            load(v);
            printf("[%s v%d]\n", groups[gi].name, v);
            groups[gi].fn();
        }
    }
    if (!ran) { printf("unknown group '%s'\n", argv[1]); return 2; }
    if (g_fail) {
        printf("FAIL test_model_input: %d of %d cases\n", g_fail, g_cases);
        return 1;
    }
    printf("PASS test_model_input (%d cases)\n", g_cases);
    return 0;
}
