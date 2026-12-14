/*
 * tests/test_relu_views.c — sprint day 2, D4: fe_relu and tensor layout.
 *
 * fe_relu (and its AVX2 kernel) walks element i at data + i. It checked
 * dtype, element count, nbytes and NULL data, but not strides, so a
 * transpose, a column slice or a broadcast view was read in memory order
 * and FE_OK returned. The host engine (fe_runtime_run -> fe_exec_run) binds
 * the caller's input tensor in place, so a strided input reached RELU as is
 * and produced wrong inference. Contract now: both sides row-major
 * contiguous (FE_ERR_SHAPE otherwise); in place (identical buffers) is
 * allowed, a partial overlap is refused.
 *
 * Groups: direct (fe_relu itself), host_engine (INPUT -> RELU -> OUTPUT
 * through fe_runtime_run), host_engine_inplace (INPUT -> NEG -> RELU ->
 * OUTPUT, both in-place-eligible, through the planner). For every refusal:
 * the status, and the input's and output's headers and bytes unchanged; for
 * every success: RELU of the input in logical order. Failures are counted;
 * exit 1 if any. `test_relu_views <group>` runs one group.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../graph/graph.h"
#include "../ops/ops.h"
#include "../runtime/engine.h"

static int g_cases, g_fail;

static void verdict(const char *name, int ok, const char *why) {
    g_cases++;
    if (ok) printf("  ok   %-38s\n", name);
    else { g_fail++; printf("  FAIL %-38s %s\n", name, why); }
}

static FeTensor mk(void *data, FeDtype dt, int ndim, const int *shape,
                   const int *strides, size_t nbytes) {
    FeTensor t;
    memset(&t, 0, sizeof t);
    t.data = data; t.dtype = dt; t.ndim = ndim; t.nbytes = nbytes;
    for (int d = 0; d < ndim; d++) { t.shape[d] = shape[d]; t.strides[d] = strides[d]; }
    return t;
}

static FeTensor *filled(int ndim, const int *shape) {
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, ndim, shape);
    if (!t) { printf("FATAL: alloc\n"); exit(2); }
    for (size_t k = 0; k < t->nbytes / 4; k++) ((float *)t->data)[k] = (float)k - 7.5f;
    return t;
}

/* Logical element i (row-major over in's shape) of a rank-1/2 view. */
static float logical(const FeTensor *t, int i) {
    if (t->ndim == 0) return ((const float *)t->data)[0];
    int idx[2];
    if (t->ndim == 1) { idx[0] = i; }
    else { idx[0] = i / t->shape[1]; idx[1] = i % t->shape[1]; }
    return fe_tensor_get_f32(t, idx);
}

/* Output must be fn(logical input) for n elements, fn = relu or relu(-x). */
static int check_out(const FeTensor *in, const float *out, int n, int neg,
                     char *why, size_t wn) {
    for (int i = 0; i < n; i++) {
        float x = logical(in, i);
        if (neg) x = -x;
        const float want = x > 0 ? x : 0.0f;
        if (out[i] != want) {
            snprintf(why, wn, "FE_OK, element %d = %g, want %g (not logical order)", i, out[i], want);
            return 0;
        }
    }
    return 1;
}

/* ---- direct ---------------------------------------------------------------- */

typedef struct { const void *p; size_t n; unsigned char *snap; } Blk;
static Blk snap(const void *p, size_t n) {
    Blk b = {p, n, malloc(n ? n : 1)};
    if (n) memcpy(b.snap, p, n);
    return b;
}
static int same(Blk b) { int r = b.n == 0 || memcmp(b.snap, b.p, b.n) == 0; free(b.snap); return r; }

/* fe_relu(in, out); `ib`/`ob` are the backing blocks (checked on refusal). */
static void direct(const char *name, const FeTensor *in, FeTensor *out,
                   const void *ib, size_t ibn, const void *ob, size_t obn, FeStatus want) {
    const FeTensor ih = *in, oh = *out;
    Blk si = snap(ib, ibn), so = snap(ob, obn);
    const FeStatus s = fe_relu(in, out);
    char why[200] = "";
    int ok = s == want;
    if (!ok) snprintf(why, sizeof why, "got %d want %d", (int)s, (int)want);
    if (memcmp(&ih, in, sizeof ih) || memcmp(&oh, out, sizeof oh)) { ok = 0; strncat(why, " header changed", 30); }
    const int in_same = same(si), out_same = same(so);
    if (s != FE_OK && (!in_same || !out_same)) { ok = 0; strncat(why, " bytes changed on refusal", 30); }
    if (s == FE_OK && want == FE_OK && in->data != out->data && !in_same) { ok = 0; strncat(why, " input changed", 30); }
    if (s == FE_OK && in->data != out->data) {
        /* Correct values, or (on an unexpected FE_OK) what went wrong. */
        char w2[160] = "";
        if (!fe_tensor_is_contiguous(out)) {
            ok = 0; strncat(why, " FE_OK into a strided output", 40);
        } else if (!check_out(in, out->data, fe_tensor_numel(in), 0, w2, sizeof w2)) {
            ok = 0; { const size_t l_ = strlen(why); snprintf(why + l_, sizeof why - l_, " %s", w2); }
        }
    }
    verdict(name, ok, why);
}

static void group_direct(void) {
    const int s44[] = {4, 4}, s46[] = {4, 6}, s14[] = {1, 4}, s16[] = {16}, st44[] = {4, 1};
    FeTensor *a = filled(2, s44);
    FeTensor *o = fe_tensor_alloc(DTYPE_FLOAT32, 2, s44);
    direct("contiguous", a, o, a->data, 64, o->data, 64, FE_OK);
    /* Same count, other shape (reshape semantics, as before). */
    FeTensor *o16 = fe_tensor_alloc(DTYPE_FLOAT32, 1, s16);
    direct("contiguous_out_reshaped", a, o16, a->data, 64, o16->data, 64, FE_OK);
    /* Rank 0: one element (unchanged behaviour). */
    float x0 = -3.0f, y0 = 9.0f;
    FeTensor t0 = mk(&x0, DTYPE_FLOAT32, 0, s16, st44, 4), u0 = mk(&y0, DTYPE_FLOAT32, 0, s16, st44, 4);
    direct("rank_0", &t0, &u0, &x0, 4, &y0, 4, FE_OK);

    /* Views as input. */
    FeTensor *at = fe_tensor_transpose(a, 0, 1);
    direct("in_full_transpose", at, o, a->data, 64, o->data, 64, FE_ERR_SHAPE);
    FeTensor *w = filled(2, s46);
    FeTensor *cols = fe_tensor_slice(w, 1, 0, 4);
    direct("in_column_block_slice", cols, o, w->data, 96, o->data, 64, FE_ERR_SHAPE);
    FeTensor cut = *cols; cut.owns_data = false; cut.nbytes = 64;
    direct("in_column_block_nbytes_64", &cut, o, w->data, 96, o->data, 64, FE_ERR_SHAPE);
    FeTensor *row = filled(2, s14);
    FeTensor *bc = fe_tensor_broadcast_to(row, 2, s44);
    direct("in_broadcast", bc, o, row->data, 16, o->data, 64, FE_ERR_SHAPE);
    float blk[16];
    for (int k = 0; k < 16; k++) blk[k] = (float)k - 7.5f;
    const int st01[] = {0, 1}, stcm[] = {1, 4};
    FeTensor b64 = mk(blk, DTYPE_FLOAT32, 2, s44, st01, 64);
    direct("in_broadcast_nbytes_64", &b64, o, blk, 64, o->data, 64, FE_ERR_SHAPE);
    FeTensor cm = mk(blk, DTYPE_FLOAT32, 2, s44, stcm, 64);
    direct("in_column_major_hand_built", &cm, o, blk, 64, o->data, 64, FE_ERR_SHAPE);
    /* A row slice is contiguous: accepted. */
    const int s64[] = {6, 4};
    FeTensor *p6 = filled(2, s64);
    FeTensor *rows = fe_tensor_slice(p6, 0, 1, 4);
    direct("in_row_slice", rows, o, p6->data, 96, o->data, 64, FE_OK);

    /* Views as output: a transposed output would be written in memory order. */
    FeTensor *ot = fe_tensor_transpose(o, 0, 1);
    direct("out_full_transpose", a, ot, a->data, 64, o->data, 64, FE_ERR_SHAPE);

    /* In place: identical buffers, allowed. */
    FeTensor *ip = filled(2, s44);
    float keep[16];
    memcpy(keep, ip->data, 64);
    {
        const FeStatus s = fe_relu(ip, ip);
        int ok = s == FE_OK;
        char why[120] = "";
        for (int i = 0; ok && i < 16; i++) {
            const float want = keep[i] > 0 ? keep[i] : 0.0f;
            if (((float *)ip->data)[i] != want) { ok = 0; snprintf(why, sizeof why, "element %d", i); }
        }
        if (!ok && !why[0]) snprintf(why, sizeof why, "status %d", (int)s);
        verdict("in_place_same_buffer", ok, why);
    }
    /* Partial overlap: out is in shifted by one element. */
    float ov[17];
    for (int k = 0; k < 17; k++) ov[k] = (float)k - 7.5f;
    FeTensor pi = mk(ov, DTYPE_FLOAT32, 2, s44, st44, 64), po = mk(ov + 1, DTYPE_FLOAT32, 2, s44, st44, 64);
    direct("partial_overlap_out_plus_1", &pi, &po, ov, sizeof ov, ov, sizeof ov, FE_ERR_SHAPE);
    FeTensor pi2 = mk(ov + 1, DTYPE_FLOAT32, 2, s44, st44, 64), po2 = mk(ov, DTYPE_FLOAT32, 2, s44, st44, 64);
    direct("partial_overlap_out_minus_1", &pi2, &po2, ov, sizeof ov, ov, sizeof ov, FE_ERR_SHAPE);
    /* Adjacent, not overlapping: fine. */
    float adj[32];
    for (int k = 0; k < 32; k++) adj[k] = (float)k - 7.5f;
    FeTensor ai = mk(adj, DTYPE_FLOAT32, 2, s44, st44, 64), ao = mk(adj + 16, DTYPE_FLOAT32, 2, s44, st44, 64);
    direct("adjacent_buffers", &ai, &ao, adj, 64, adj + 16, 64, FE_OK);

    /* Malformed (unchanged contract, kept as regression). */
    FeTensor sh = mk(blk, DTYPE_FLOAT32, 2, s44, st44, 60);
    direct("in_nbytes_short", &sh, o, blk, 64, o->data, 64, FE_ERR_SHAPE);
    FeTensor nd = mk(NULL, DTYPE_FLOAT32, 2, s44, st44, 64);
    direct("in_data_null", &nd, o, NULL, 0, o->data, 64, FE_ERR_NULL);
    FeTensor i8 = mk(o->data, DTYPE_INT8, 2, s44, st44, 64);
    direct("out_int8", a, &i8, a->data, 64, o->data, 64, FE_ERR_DTYPE);
    const int stneg[] = {-4, 1};
    FeTensor ng = mk(blk + 12, DTYPE_FLOAT32, 2, s44, stneg, 64);
    direct("in_negative_stride", &ng, o, blk, 64, o->data, 64, FE_ERR_SHAPE);

    fe_tensor_free(ip); fe_tensor_free(ot); fe_tensor_free(rows); fe_tensor_free(p6);
    fe_tensor_free(bc); fe_tensor_free(row); fe_tensor_free(cols); fe_tensor_free(w);
    fe_tensor_free(at); fe_tensor_free(o16); fe_tensor_free(o); fe_tensor_free(a);
}

/* ---- host engine ------------------------------------------------------------ */

static unsigned char g_wbuf[1024] __attribute__((aligned(64)));
static unsigned char g_abuf[65536] __attribute__((aligned(64)));
static FeGraph g_g;
static FeRuntime g_rt;
static int g_neg;

/* INPUT -> [NEG ->] RELU -> OUTPUT on [4,4] float32. */
static void build(int with_neg) {
    const int s44[] = {4, 4};
    fe_graph_init(&g_g);
    int t_in = fe_graph_add_tensor(&g_g, "in", DTYPE_FLOAT32, 2, s44, 0);
    int t_m = with_neg ? fe_graph_add_tensor(&g_g, "neg", DTYPE_FLOAT32, 2, s44, 0) : t_in;
    int t_out = fe_graph_add_tensor(&g_g, "out", DTYPE_FLOAT32, 2, s44, 0);
    fe_graph_add_node(&g_g, "input", FE_OP_INPUT, NULL, 0, &t_in, 1);
    if (with_neg) fe_graph_add_node(&g_g, "neg", FE_OP_NEG, &t_in, 1, &t_m, 1);
    fe_graph_add_node(&g_g, "relu", FE_OP_RELU, &t_m, 1, &t_out, 1);
    fe_graph_add_node(&g_g, "output", FE_OP_OUTPUT, &t_out, 1, NULL, 0);
    if (fe_runtime_init(&g_rt, &g_g, g_wbuf, sizeof g_wbuf, g_abuf, sizeof g_abuf) != FE_OK ||
        fe_runtime_alloc_weights(&g_rt) != FE_OK) {
        printf("FATAL: runtime init\n");
        exit(2);
    }
    g_neg = with_neg;
}

static void engine(const char *name, const FeTensor *in, const void *ib, size_t ibn, FeStatus want) {
    const int s44[] = {4, 4};
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, s44);
    memset(out->data, 0x5A, 64);
    const FeTensor ih = *in, oh = *out;
    Blk si = snap(ib, ibn), so = snap(out->data, 64);
    const FeStatus s = fe_runtime_run(&g_rt, in, out);
    char why[200] = "";
    int ok = s == want;
    if (!ok) snprintf(why, sizeof why, "got %d want %d", (int)s, (int)want);
    if (memcmp(&ih, in, sizeof ih) || memcmp(&oh, out, sizeof oh)) { ok = 0; strncat(why, " header changed", 30); }
    if (!same(si)) { ok = 0; strncat(why, " input bytes changed", 30); }
    const int out_same = same(so);
    if (s != FE_OK && !out_same) { ok = 0; strncat(why, " output written on refusal", 30); }
    if (s == FE_OK) {
        char w2[160] = "";
        if (!check_out(in, out->data, 16, g_neg, w2, sizeof w2)) { ok = 0; { const size_t l_ = strlen(why); snprintf(why + l_, sizeof why - l_, " %s", w2); } }
    }
    verdict(name, ok, why);
    fe_tensor_free(out);
}

static void engine_cases(void) {
    const int s44[] = {4, 4}, s46[] = {4, 6}, s64[] = {6, 4}, s14[] = {1, 4}, st01[] = {0, 1};
    FeTensor *a = filled(2, s44);
    engine("contiguous", a, a->data, 64, FE_OK);
    FeTensor *at = fe_tensor_transpose(a, 0, 1);
    engine("full_transpose_square", at, a->data, 64, FE_ERR_SHAPE);
    FeTensor *w = filled(2, s46);
    FeTensor *cols = fe_tensor_slice(w, 1, 0, 4);
    engine("column_block_slice", cols, w->data, 96, FE_ERR_SHAPE);
    FeTensor cut = *cols; cut.owns_data = false; cut.nbytes = 64;
    engine("column_block_nbytes_64", &cut, w->data, 96, FE_ERR_SHAPE);
    FeTensor *row = filled(2, s14);
    float blk[16];
    memcpy(blk, row->data, 16);
    for (int k = 4; k < 16; k++) blk[k] = 99.0f;
    FeTensor b64 = mk(blk, DTYPE_FLOAT32, 2, s44, st01, 64);
    engine("broadcast_nbytes_64", &b64, blk, 64, FE_ERR_SHAPE);
    FeTensor *p6 = filled(2, s64);
    FeTensor *rows = fe_tensor_slice(p6, 0, 1, 4);
    engine("row_slice", rows, p6->data, 96, FE_OK);
    engine("contiguous_after_refusals", a, a->data, 64, FE_OK);
    fe_tensor_free(rows); fe_tensor_free(p6); fe_tensor_free(row);
    fe_tensor_free(cols); fe_tensor_free(w); fe_tensor_free(at); fe_tensor_free(a);
}

static void group_host_engine(void) { build(0); engine_cases(); }
/* NEG reads the strided input (its own contract decides); RELU then sees a
 * dense planned tensor, in place with NEG's output where the planner pairs
 * them. Checks the in-place chain still computes relu(-x). */
static void group_host_engine_inplace(void) {
    build(1);
    const int s44[] = {4, 4};
    FeTensor *a = filled(2, s44);
    engine("neg_relu_contiguous", a, a->data, 64, FE_OK);
    engine("neg_relu_contiguous_again", a, a->data, 64, FE_OK);
    fe_tensor_free(a);
}

typedef struct { const char *name; void (*fn)(void); } Group;
static const Group groups[] = {
    {"direct", group_direct},
    {"host_engine", group_host_engine},
    {"host_engine_inplace", group_host_engine_inplace},
};

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);   /* a sanitizer abort keeps every earlier line */
    int ran = 0;
    for (size_t gi = 0; gi < sizeof groups / sizeof groups[0]; gi++) {
        if (argc > 1 && strcmp(argv[1], groups[gi].name) != 0) continue;
        ran++;
        printf("[%s]\n", groups[gi].name);
        groups[gi].fn();
    }
    if (!ran) { printf("unknown group '%s'\n", argv[1]); return 2; }
    if (g_fail) { printf("FAIL test_relu_views: %d of %d cases\n", g_fail, g_cases); return 1; }
    printf("PASS test_relu_views (%d cases)\n", g_cases);
    return 0;
}
