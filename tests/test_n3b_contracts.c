// tests/test_n3b_contracts.c -- N3B: regressions for the mutation survivors
// of the N3 validation (M21, M27, M30, M32).
//
//   M21  CONV1D with an empty input or weight but a non-empty output must be
//        refused, on the plain, workspace and tiled paths.
//   M27  FLATTEN (the runtime kernel ex_flatten, reached through
//        fe_kernels_get): dtype, element count, nbytes, data pointers,
//        layout and overlap.
//   M30  BATCHNORM / GROUPNORM / LAYERNORM per-channel parameters: a
//        parameter is exactly C dense float32 values with shape[0] == C, so
//        [C,0], short, wrong-rank, mismatched-channel and NULL-data
//        parameters are refused before anything is read.
//   M32  fe_im2col: C_in * K beyond int is refused (K is a caller argument
//        there, not a validated weight extent).
//
// Every tensor is an exact-size heap block filled with 0x5A, so an overrun
// is an ASan report. Each tensor's whole allocation is snapshotted
// immediately before the call; after a refusal every byte of every tensor
// (inputs included) and the workspace must be unchanged.
//
// Usage: test_n3b_contracts [CASE]   (no argument: every case)

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../core/tensor.h"
#include "../graph/graph.h"
#include "../runtime/engine.h"
#include "../runtime/kernels.h"
#include "../ops/ops.h"

/* ---- guarded tensors ---------------------------------------------------- */

#define MAXT 16
typedef struct {
    FeTensor      *t;
    void          *block;   /* the real allocation, whatever t->data says */
    size_t         bytes;   /* its size */
    unsigned char *snap;
} Guard;
static Guard g_g[MAXT];
static int   g_n;

static FeTensor *track(FeTensor *t) {
    assert(t && g_n < MAXT);
    if (t->nbytes) memset(t->data, 0x5A, t->nbytes);
    g_g[g_n].t = t;
    g_g[g_n].block = t->data;
    g_g[g_n].bytes = t->nbytes;
    g_g[g_n].snap = NULL;
    g_n++;
    return t;
}

static FeTensor *mk(FeDtype dt, int ndim, const int *shape) {
    return track(fe_tensor_alloc(dt, ndim, shape));
}
#define DIMS(...) (int)(sizeof((int[]){__VA_ARGS__}) / sizeof(int)), (int[]){__VA_ARGS__}
#define TF(...) mk(DTYPE_FLOAT32, DIMS(__VA_ARGS__))

/* Re-describe a tracked tensor's metadata (shape, row-major strides) over
 * the same block: nbytes stays the block size. */
static void reshape_meta(FeTensor *t, int ndim, const int *shape) {
    t->ndim = ndim;
    int st = 1;
    for (int d = ndim - 1; d >= 0; d--) {
        t->shape[d] = shape[d];
        t->strides[d] = st;
        st *= shape[d] ? shape[d] : 1;
    }
}

static float  g_ws[256];
static unsigned char g_ws_snap[sizeof g_ws];

static void snap_all(void) {
    for (int i = 0; i < g_n; i++) {
        g_g[i].snap = malloc(g_g[i].bytes ? g_g[i].bytes : 1);
        assert(g_g[i].snap);
        if (g_g[i].bytes) memcpy(g_g[i].snap, g_g[i].block, g_g[i].bytes);
    }
    memcpy(g_ws_snap, g_ws, sizeof g_ws);
}

static int g_fail;

/* `got` must be `want`; after a refusal nothing may have changed. Frees
 * every tracked tensor (restoring its real block first). */
static void done(FeStatus got, FeStatus want, const char *what) {
    int ok = got == want;
    if (!ok) printf("  FAIL %s: got %d, want %d\n", what, (int)got, (int)want);
    if (got != FE_OK) {
        for (int i = 0; i < g_n; i++)
            if (g_g[i].bytes && memcmp(g_g[i].snap, g_g[i].block, g_g[i].bytes)) {
                printf("  FAIL %s: tensor %d modified by a refusal\n", what, i);
                ok = 0;
            }
        if (memcmp(g_ws_snap, g_ws, sizeof g_ws)) {
            printf("  FAIL %s: workspace modified by a refusal\n", what);
            ok = 0;
        }
    }
    for (int i = 0; i < g_n; i++) {
        free(g_g[i].snap);
        g_g[i].t->data = g_g[i].block;
        g_g[i].t->nbytes = g_g[i].bytes;
        fe_tensor_free(g_g[i].t);
    }
    g_n = 0;
    if (!ok) g_fail = 1;
    assert(ok);
}
#define CALL(expr) (snap_all(), (expr))

/* ---- M27: FLATTEN ------------------------------------------------------- */

static FeGraph   g_graph;
static FeRuntime g_rt;

/* One FLATTEN node over caller tensors, run through the runtime's own
 * kernel table: the exact code an artifact's FLATTEN node executes. */
static FeStatus flatten(FeTensor *src, FeTensor *dst) {
    fe_graph_init(&g_graph);
    int one[] = {1};
    int ti = fe_graph_add_tensor(&g_graph, "x", DTYPE_FLOAT32, 1, one, 0);
    int to = fe_graph_add_tensor(&g_graph, "y", DTYPE_FLOAT32, 1, one, 0);
    assert(ti >= 0 && to >= 0);
    g_graph.tensors[ti].tensor = src;
    g_graph.tensors[to].tensor = dst;
    int ni = fe_graph_add_node(&g_graph, "flat", FE_OP_FLATTEN, &ti, 1, &to, 1);
    assert(ni >= 0);
    memset(&g_rt, 0, sizeof g_rt);
    g_rt.graph = &g_graph;
    FeExecFn fn = fe_kernels_get(FE_OP_FLATTEN);
    assert(fn);
    return fn(&g_rt, &g_graph.nodes[ni]);
}

static void fl_valid(void) {
    FeTensor *s = TF(2, 3), *d = TF(6);
    for (int i = 0; i < 6; i++) ((float *)s->data)[i] = (float)i + 0.5f;
    FeStatus st = CALL(flatten(s, d));
    assert(st == FE_OK);
    assert(memcmp(s->data, d->data, 6 * sizeof(float)) == 0);
    done(st, FE_OK, "flatten valid [2,3] -> [6]");
}
/* The M27 mutant's case on the pre-N3B check: a source with more bytes
 * than the destination was copied whole into it. */
static void fl_larger_src(void) {
    FeTensor *s = TF(2, 4), *d = TF(2, 2);
    done(CALL(flatten(s, d)), FE_ERR_SHAPE, "flatten larger source");
}
/* M27 on the N3B code: equal element counts, but the source block (and
 * nbytes) carries slack. The nbytes equality is kept, so it is refused. */
static void fl_src_slack(void) {
    FeTensor *s = TF(8), *d = TF(4);
    reshape_meta(s, 2, (int[]){2, 2});          /* nbytes 32, shape 16 bytes */
    done(CALL(flatten(s, d)), FE_ERR_SHAPE, "flatten source nbytes slack");
}
static void fl_dtype(void) {
    FeTensor *s = TF(4), *d = mk(DTYPE_INT8, DIMS(16));   /* both 16 bytes */
    done(CALL(flatten(s, d)), FE_ERR_DTYPE, "flatten dtype change");
}
static void fl_numel(void) {
    FeTensor *s = TF(4), *d = TF(4);
    reshape_meta(d, 1, (int[]){2});             /* 2 elements, nbytes 16 */
    done(CALL(flatten(s, d)), FE_ERR_SHAPE, "flatten element count");
}
static void fl_shape_past_nbytes(void) {
    FeTensor *s = TF(4), *d = TF(4);
    reshape_meta(s, 1, (int[]){8});             /* 32 shape bytes, nbytes 16 */
    reshape_meta(d, 1, (int[]){8});
    done(CALL(flatten(s, d)), FE_ERR_SHAPE, "flatten shape larger than nbytes");
}
static void fl_null_src(void) {
    FeTensor *s = TF(4), *d = TF(4);
    s->data = NULL;
    done(CALL(flatten(s, d)), FE_ERR_NULL, "flatten NULL source data");
}
static void fl_null_dst(void) {
    FeTensor *s = TF(4), *d = TF(4);
    d->data = NULL;
    done(CALL(flatten(s, d)), FE_ERR_NULL, "flatten NULL destination data");
}
static void fl_null_tensor(void) {
    FeTensor *d = TF(4);
    done(CALL(flatten(NULL, d)), FE_ERR_NULL, "flatten NULL input tensor");
}
static void fl_noncontig(void) {
    FeTensor *s = TF(2, 3), *d = TF(6);
    s->shape[0] = 3; s->shape[1] = 2;           /* transposed view of [2,3] */
    s->strides[0] = 1; s->strides[1] = 3;
    done(CALL(flatten(s, d)), FE_ERR_SHAPE, "flatten non-contiguous source");
}
static void fl_bad_dtype(void) {
    FeTensor *s = TF(4), *d = TF(4);
    s->dtype = (FeDtype)77; d->dtype = (FeDtype)77;
    FeStatus st = CALL(flatten(s, d));
    s->dtype = DTYPE_FLOAT32; d->dtype = DTYPE_FLOAT32;   /* for the free */
    done(st, FE_ERR_SHAPE, "flatten unknown dtype");
}
/* Zero elements, source data NULL (valid for an empty tensor): nothing is
 * copied. memcpy(dst, NULL, 0) was undefined. */
static void fl_empty_null(void) {
    FeTensor *s = TF(0, 4), *d = TF(0);
    s->data = NULL;
    FeStatus st = CALL(flatten(s, d));
    done(st, FE_OK, "flatten empty, NULL source data");
}
/* Zero elements but nbytes 16, source data NULL (fe_op_dense allows NULL
 * data for an empty shape), destination a real 16-byte block: exactly the
 * shape's bytes (0) may be moved, never nbytes. */
static void fl_empty_slack_null(void) {
    FeTensor *s = TF(4), *d = TF(4);
    reshape_meta(s, 1, (int[]){0});
    reshape_meta(d, 1, (int[]){0});
    s->data = NULL;
    done(CALL(flatten(s, d)), FE_OK, "flatten empty with nbytes slack, NULL data");
}
/* Partially overlapping views of one block (a hostile plan's offsets):
 * memcpy was undefined; the result is the source's values. */
static void fl_overlap(void) {
    FeTensor *buf = TF(8);
    float *b = (float *)buf->data;
    for (int i = 0; i < 8; i++) b[i] = (float)i;
    FeTensor *s = fe_tensor_from_data(b, DTYPE_FLOAT32, DIMS(4));
    FeTensor *d = fe_tensor_from_data(b + 2, DTYPE_FLOAT32, DIMS(4));
    assert(s && d);
    FeStatus st = CALL(flatten(s, d));
    assert(st == FE_OK);
    const float want[8] = {0, 1, 0, 1, 2, 3, 6, 7};
    assert(memcmp(b, want, sizeof want) == 0);
    fe_tensor_free(s); fe_tensor_free(d);
    done(st, FE_OK, "flatten partial overlap");
}
/* In place (the planner's aliasing): nothing moves. */
static void fl_inplace(void) {
    FeTensor *buf = TF(2, 3);
    FeTensor *d = fe_tensor_from_data(buf->data, DTYPE_FLOAT32, DIMS(6));
    assert(d);
    FeStatus st = CALL(flatten(buf, d));
    assert(st == FE_OK);
    assert(memcmp(g_g[0].snap, buf->data, buf->nbytes) == 0);
    fe_tensor_free(d);
    done(st, FE_OK, "flatten in place");
}

/* ---- M21: CONV1D with an empty input or weight -------------------------- */

typedef FeStatus (*Conv)(const FeTensor *, const FeTensor *, const FeTensor *,
                         FeTensor *, int, int);
static FeStatus c_plain(const FeTensor *i, const FeTensor *w, const FeTensor *b,
                        FeTensor *o, int st, int pad) {
    return fe_conv1d(i, w, b, o, st, pad);
}
static FeStatus c_ws(const FeTensor *i, const FeTensor *w, const FeTensor *b,
                     FeTensor *o, int st, int pad) {
    return fe_conv1d_ws(i, w, b, o, st, pad, g_ws, sizeof g_ws, 0);
}
static FeStatus c_tiled(const FeTensor *i, const FeTensor *w, const FeTensor *b,
                        FeTensor *o, int st, int pad) {
    return fe_conv1d_ws(i, w, b, o, st, pad, g_ws, sizeof g_ws, 1);
}
static const struct { const char *name; Conv fn; } k_paths[] = {
    {"plain", c_plain}, {"ws", c_ws}, {"tiled", c_tiled}};

static void ws_fill(void) { for (int i = 0; i < 256; i++) g_ws[i] = -7.0f; }

static void cv_empty_len(void) {          /* L == 0, padding makes L_out 2 */
    for (int p = 0; p < 3; p++) {
        ws_fill();
        FeTensor *in = TF(1, 2, 0), *w = TF(3, 2, 1), *o = TF(1, 3, 2);
        done(CALL(k_paths[p].fn(in, w, NULL, o, 1, 1)), FE_ERR_SHAPE, k_paths[p].name);
    }
}
static void cv_empty_len_null(void) {     /* the same, input data NULL */
    for (int p = 0; p < 3; p++) {
        ws_fill();
        FeTensor *in = TF(1, 2, 0), *w = TF(3, 2, 1), *o = TF(1, 3, 2);
        in->data = NULL;
        done(CALL(k_paths[p].fn(in, w, NULL, o, 1, 1)), FE_ERR_SHAPE, k_paths[p].name);
    }
}
static void cv_empty_cin(void) {          /* C_in == 0: input and weight empty */
    for (int p = 0; p < 3; p++) {
        ws_fill();
        FeTensor *in = TF(1, 0, 4), *w = TF(3, 0, 2), *o = TF(1, 3, 3);
        FeTensor *b = TF(3);
        done(CALL(k_paths[p].fn(in, w, b, o, 1, 0)), FE_ERR_SHAPE, k_paths[p].name);
    }
}
static void cv_empty_k(void) {            /* K == 0: weight empty, L_out 5 */
    for (int p = 0; p < 3; p++) {
        ws_fill();
        FeTensor *in = TF(1, 2, 4), *w = TF(3, 2, 0), *o = TF(1, 3, 5);
        w->data = NULL;
        done(CALL(k_paths[p].fn(in, w, NULL, o, 1, 0)), FE_ERR_SHAPE, k_paths[p].name);
    }
}
static void cv_valid_boundaries(void) {
    for (int p = 0; p < 3; p++) {
        ws_fill();                        /* an empty batch: nothing to write */
        FeTensor *in = TF(0, 2, 4), *w = TF(3, 2, 2), *o = TF(0, 3, 3);
        done(CALL(k_paths[p].fn(in, w, NULL, o, 1, 0)), FE_OK, k_paths[p].name);
        ws_fill();                        /* the smallest non-empty conv */
        in = TF(1, 1, 1); w = TF(1, 1, 1); o = TF(1, 1, 1);
        ((float *)in->data)[0] = 3.0f; ((float *)w->data)[0] = -2.0f;
        FeStatus st = CALL(k_paths[p].fn(in, w, NULL, o, 1, 0));
        assert(st == FE_OK && ((float *)o->data)[0] == -6.0f);
        done(st, FE_OK, k_paths[p].name);
    }
}

/* ---- M30: per-channel normalization parameters -------------------------- */

#define C 16
static void fill_ones(FeTensor *t) {
    for (int i = 0; i < fe_tensor_numel(t); i++) ((float *)t->data)[i] = 1.0f;
}

static void nm_bn_c0(void) {              /* [C,0] in each position */
    for (int p = 0; p < 4; p++) {
        FeTensor *in = TF(1, C, 2), *o = TF(1, C, 2), *c = TF(C);
        FeTensor *z = TF(C, 0);
        FeTensor *ps[4] = {c, c, c, c};
        ps[p] = z;
        done(CALL(fe_batchnorm(in, ps[0], ps[1], ps[2], ps[3], o, 1e-5f)),
             FE_ERR_SHAPE, "batchnorm [C,0] param");
    }
}
static void nm_bn_c0_null(void) {         /* [C,0] with NULL data */
    for (int p = 0; p < 4; p++) {
        FeTensor *in = TF(1, C, 2), *o = TF(1, C, 2), *c = TF(C);
        FeTensor *z = TF(C, 0);
        z->data = NULL;
        FeTensor *ps[4] = {c, c, c, c};
        ps[p] = z;
        done(CALL(fe_batchnorm(in, ps[0], ps[1], ps[2], ps[3], o, 1e-5f)),
             FE_ERR_SHAPE, "batchnorm [C,0] NULL param");
    }
}
static void nm_gn_c0(void) {
    for (int p = 0; p < 2; p++) {
        FeTensor *in = TF(1, C, 2), *o = TF(1, C, 2), *c = TF(C), *z = TF(C, 0);
        if (p) z->data = NULL;
        done(CALL(fe_groupnorm(in, z, c, o, 2, 1e-5f)), FE_ERR_SHAPE, "groupnorm [C,0] gamma");
        in = TF(1, C, 2); o = TF(1, C, 2); c = TF(C); z = TF(C, 0);
        if (p) z->data = NULL;
        done(CALL(fe_groupnorm(in, c, z, o, 2, 1e-5f)), FE_ERR_SHAPE, "groupnorm [C,0] beta");
    }
}
static void nm_short(void) {              /* nbytes one float short of [C] */
    FeTensor *in = TF(1, C, 2), *o = TF(1, C, 2), *c = TF(C), *s = TF(C);
    s->nbytes -= 4;
    void *nb = realloc(s->data, s->nbytes);
    assert(nb);
    s->data = nb; g_g[3].block = nb; g_g[3].bytes = s->nbytes;
    done(CALL(fe_groupnorm(in, c, s, o, 2, 1e-5f)), FE_ERR_SHAPE, "groupnorm short beta");
    in = TF(1, C, 2); o = TF(1, C, 2); c = TF(C); s = TF(C);
    s->nbytes -= 4;
    nb = realloc(s->data, s->nbytes);
    assert(nb);
    s->data = nb; g_g[3].block = nb; g_g[3].bytes = s->nbytes;
    done(CALL(fe_batchnorm(in, s, c, c, c, o, 1e-5f)), FE_ERR_SHAPE, "batchnorm short gamma");
}
static void nm_rank(void) {
    { FeTensor *in = TF(1, C, 2), *o = TF(1, C, 2), *c = TF(C), *r = TF(1, C);
      done(CALL(fe_batchnorm(in, c, c, c, r, o, 1e-5f)), FE_ERR_SHAPE, "batchnorm [1,C] var"); }
    { FeTensor *in = TF(1, C, 2), *o = TF(1, C, 2), *c = TF(C), *r = TF(C, 2);
      done(CALL(fe_batchnorm(in, c, r, c, c, o, 1e-5f)), FE_ERR_SHAPE, "batchnorm [C,2] beta"); }
    { FeTensor *in = TF(1, C, 2), *o = TF(1, C, 2), *c = TF(C), *r = TF(C, 2);
      done(CALL(fe_groupnorm(in, r, c, o, 2, 1e-5f)), FE_ERR_SHAPE, "groupnorm [C,2] gamma"); }
}
static void nm_channels(void) {
    for (int dc = -1; dc <= 1; dc += 2) {
        FeTensor *in = TF(1, C, 2), *o = TF(1, C, 2), *c = TF(C), *m = TF(C + dc);
        done(CALL(fe_batchnorm(in, c, c, m, c, o, 1e-5f)), FE_ERR_SHAPE, "batchnorm mean channels");
        in = TF(1, C, 2); o = TF(1, C, 2); c = TF(C); m = TF(C + dc);
        done(CALL(fe_groupnorm(in, c, m, o, 2, 1e-5f)), FE_ERR_SHAPE, "groupnorm beta channels");
    }
}
static void nm_null_data(void) {
    { FeTensor *in = TF(1, C, 2), *o = TF(1, C, 2), *c = TF(C), *n = TF(C);
      n->data = NULL;
      done(CALL(fe_batchnorm(in, c, c, c, n, o, 1e-5f)), FE_ERR_NULL, "batchnorm NULL var data"); }
    { FeTensor *in = TF(1, C, 2), *o = TF(1, C, 2), *c = TF(C), *n = TF(C);
      n->data = NULL;
      done(CALL(fe_groupnorm(in, n, c, o, 2, 1e-5f)), FE_ERR_NULL, "groupnorm NULL gamma data"); }
}
static void nm_layernorm_zero(void) {
    { FeTensor *in = TF(2, 8), *g = TF(8, 0), *b = TF(8, 0), *o = TF(2, 8);
      done(CALL(fe_layernorm(in, g, b, o, 1e-5f)), FE_ERR_SHAPE, "layernorm [8,0] gamma"); }
    { FeTensor *in = TF(2, 8), *g = TF(0), *b = TF(0), *o = TF(2, 8);
      done(CALL(fe_layernorm(in, g, b, o, 1e-5f)), FE_ERR_SHAPE, "layernorm [0] gamma"); }
}
static void nm_valid(void) {
    /* [C]: the canonical shape. y = gamma * x_hat + beta with mean 0,
     * var 1, gamma 1, beta 0 is x / sqrt(1 + eps). */
    { FeTensor *in = TF(1, C, 2), *o = TF(1, C, 2);
      FeTensor *g = TF(C), *b = TF(C), *m = TF(C), *v = TF(C);
      fill_ones(g); fill_ones(v); memset(b->data, 0, b->nbytes); memset(m->data, 0, m->nbytes);
      for (int i = 0; i < 2 * C; i++) ((float *)in->data)[i] = (float)i;
      FeStatus st = CALL(fe_batchnorm(in, g, b, m, v, o, 0.0f));
      assert(st == FE_OK);
      for (int i = 0; i < 2 * C; i++) assert(((float *)o->data)[i] == (float)i);
      done(st, FE_OK, "batchnorm [C] params"); }
    /* [C,1]: still exactly C contiguous values with shape[0] == C. */
    { FeTensor *in = TF(1, C, 2), *o = TF(1, C, 2);
      FeTensor *g = TF(C, 1), *b = TF(C, 1);
      fill_ones(g); memset(b->data, 0, b->nbytes);
      done(CALL(fe_groupnorm(in, g, b, o, 4, 1e-5f)), FE_OK, "groupnorm [C,1] params"); }
    /* C == 1. */
    { FeTensor *in = TF(1, 1, 3), *o = TF(1, 1, 3), *c = TF(1);
      fill_ones(c);
      done(CALL(fe_batchnorm(in, c, c, c, c, o, 1e-5f)), FE_OK, "batchnorm C == 1"); }
    /* An empty batch: parameters still checked, nothing written. */
    { FeTensor *in = TF(0, C, 2), *o = TF(0, C, 2), *c = TF(C);
      done(CALL(fe_batchnorm(in, c, c, c, c, o, 1e-5f)), FE_OK, "batchnorm empty batch"); }
    { FeTensor *in = TF(0, C, 2), *o = TF(0, C, 2), *c = TF(C), *z = TF(C, 0);
      done(CALL(fe_batchnorm(in, c, z, c, c, o, 1e-5f)), FE_ERR_SHAPE,
           "batchnorm empty batch, [C,0] beta"); }
}

/* ---- M32: fe_im2col C_in * K overflow ----------------------------------- */

/* C_in 4, K 2^30 + 1: C_in * K = 2^32 + 4, which truncates to 4 in int --
 * exactly this column matrix's row count. pad 2^29 + 1 makes the kernel fit
 * (L_out 3). Unchecked, the memset and loops ran C_in * K * L_out floats. */
static void ic_overflow(void) {
    FeTensor *in = TF(1, 4, 1), *col = TF(4, 3);
    done(CALL(fe_im2col(in, col, (1 << 30) + 1, 1, (1 << 29) + 1, 0)),
         FE_ERR_SHAPE, "im2col C_in*K beyond int");
}
static void ic_valid(void) {
    FeTensor *in = TF(1, 2, 4), *col = TF(4, 3);
    for (int i = 0; i < 8; i++) ((float *)in->data)[i] = (float)i;
    FeStatus st = CALL(fe_im2col(in, col, 2, 1, 0, 0));
    assert(st == FE_OK);
    const float want[12] = {0, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 7};
    assert(memcmp(col->data, want, sizeof want) == 0);
    done(st, FE_OK, "im2col valid");
}

/* ------------------------------------------------------------------------- */

static const struct { const char *name; void (*fn)(void); } k_cases[] = {
    {"flatten_valid", fl_valid},
    {"flatten_larger_src", fl_larger_src},
    {"flatten_src_slack", fl_src_slack},
    {"flatten_dtype", fl_dtype},
    {"flatten_numel", fl_numel},
    {"flatten_shape_past_nbytes", fl_shape_past_nbytes},
    {"flatten_null_src", fl_null_src},
    {"flatten_null_dst", fl_null_dst},
    {"flatten_null_tensor", fl_null_tensor},
    {"flatten_noncontig", fl_noncontig},
    {"flatten_bad_dtype", fl_bad_dtype},
    {"flatten_empty_null", fl_empty_null},
    {"flatten_empty_slack_null", fl_empty_slack_null},
    {"flatten_overlap", fl_overlap},
    {"flatten_inplace", fl_inplace},
    {"conv1d_empty_len", cv_empty_len},
    {"conv1d_empty_len_null", cv_empty_len_null},
    {"conv1d_empty_cin", cv_empty_cin},
    {"conv1d_empty_k", cv_empty_k},
    {"conv1d_valid_boundaries", cv_valid_boundaries},
    {"norm_bn_c0", nm_bn_c0},
    {"norm_bn_c0_null", nm_bn_c0_null},
    {"norm_gn_c0", nm_gn_c0},
    {"norm_short", nm_short},
    {"norm_rank", nm_rank},
    {"norm_channels", nm_channels},
    {"norm_null_data", nm_null_data},
    {"norm_layernorm_zero", nm_layernorm_zero},
    {"norm_valid", nm_valid},
    {"im2col_overflow", ic_overflow},
    {"im2col_valid", ic_valid},
};

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);   /* FAIL lines survive an abort */
    const size_t n = sizeof k_cases / sizeof k_cases[0];
    int ran = 0;
    for (size_t i = 0; i < n; i++) {
        if (argc > 1 && strcmp(argv[1], k_cases[i].name) != 0) continue;
        k_cases[i].fn();
        printf("PASS %s\n", k_cases[i].name);
        ran++;
    }
    if (argc > 1 && ran == 0) { printf("unknown case %s\n", argv[1]); return 2; }
    printf("PASS test_n3b_contracts (%d cases)\n", ran);
    return g_fail;
}
