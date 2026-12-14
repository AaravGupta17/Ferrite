/*
 * tests/test_broadcast_add.c -- Broadcast Add: shape inference and execution
 * agree.
 *
 * The defect: fe_infer_shapes gives FE_OP_ADD the multidirectional (NumPy /
 * ONNX) broadcast shape (optim/shape_infer.c, broadcast_shape), so a graph
 * with [2,1] + [1,4] infers y = [2,4]; but ex_add sent every unequal pair to
 * fe_bias_add, which only takes a [C] bias matching a's last axis. The
 * graph passed inference and failed at run time (FE_ERR_SHAPE).
 *
 * The contract executed now (ops/ops.h, fe_add_broadcast): right-aligned,
 * missing leading axes are 1, extents compatible when equal or either is 1,
 * output extent the other one; out exactly that shape. Equal shapes keep
 * fe_add, a [C] last-axis bias keeps fe_bias_add.
 *
 * Execution is checked through the host engine (fe_runtime_run: shape
 * inference, plan, ex_add) and through a FEMD artifact (fe_model_run, the
 * device runtime's ex_add), plus the kernel's own contract directly. Every
 * output element is compared bit for bit with a reference computed here by
 * unravelling the output index (no strides), independently of the kernel.
 *
 *   test_broadcast_add [group]   groups: equal bias headline rank singleton
 *       sweep incompatible zero errors alias femd   (default: all)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../ops/ops.h"
#include "../optim/shape_infer.h"
#include "../planner/memory_planner.h"
#include "../runtime/engine.h"
#include "../runtime/model_ser.h"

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

static unsigned char g_wbuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_lbuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_rbuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_abuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_femd[1 << 15] __attribute__((aligned(64)));
static FeGraph g_g;
static FeModel g_m;
static FeArena g_wa;
static FePlan g_plan;
static FePlanWorkspace g_ws;

/* ---- reference (independent of the kernel) -------------------------------- */

static int numel(int nd, const int *s) {
    int n = 1;
    for (int i = 0; i < nd; i++) n *= s[i];
    return n;
}

/* Broadcast shape, right-aligned; 0 when incompatible. */
static int ref_shape(int na, const int *sa, int nb, const int *sb, int *so) {
    const int nd = na > nb ? na : nb;
    for (int i = 0; i < nd; i++) {
        const int da = i < na ? sa[na - 1 - i] : 1;
        const int db = i < nb ? sb[nb - 1 - i] : 1;
        if (da != db && da != 1 && db != 1) return 0;
        so[nd - 1 - i] = da == 1 ? db : da;
    }
    return nd;
}

/* out[i] = a[map_a(i)] + b[map_b(i)]: the output index is unravelled into
 * coordinates, and each input index rebuilt by Horner over its own shape,
 * with coordinate 0 on a size-1 axis. */
static void ref_add(int na, const int *sa, const float *a, int nb, const int *sb, const float *b, int no,
                    const int *so, float *out) {
    const int n = numel(no, so);
    for (int i = 0; i < n; i++) {
        int m[FERRITE_MAX_DIMS], rem = i;
        for (int d = no - 1; d >= 0; d--) { m[d] = rem % so[d]; rem /= so[d]; }
        int ia = 0, ib = 0;
        for (int k = 0; k < na; k++) ia = ia * sa[k] + (sa[k] == 1 ? 0 : m[k + no - na]);
        for (int k = 0; k < nb; k++) ib = ib * sb[k] + (sb[k] == 1 ? 0 : m[k + no - nb]);
        out[i] = a[ia] + b[ib];
    }
}

/* Distinct, exactly representable values; a and b in different ranges so a
 * swapped or misplaced operand shows. */
static void fill_a(float *p, int n) { for (int i = 0; i < n; i++) p[i] = (float)((i * 37) % 23) * 0.5f - 5.0f; }
static void fill_b(float *p, int n) { for (int i = 0; i < n; i++) p[i] = (float)((i * 11) % 19) * 0.25f + 100.0f; }

static void shape_str(char *buf, size_t cap, int nd, const int *s) {
    size_t k = (size_t)snprintf(buf, cap, "[");
    for (int i = 0; i < nd && k < cap; i++) k += (size_t)snprintf(buf + k, cap - k, i ? ",%d" : "%d", s[i]);
    if (k < cap) snprintf(buf + k, cap - k, "]");
}

/* ---- graph building -------------------------------------------------------- */

static int tensor(FeGraph *g, const char *name, int ndim, const int *shape, const float *wdata) {
    const int t = fe_graph_add_tensor(g, name, DTYPE_FLOAT32, ndim, shape, wdata != NULL);
    if (wdata) {
        g->tensors[t].tensor = fe_arena_alloc_tensor(&g_wa, DTYPE_FLOAT32, ndim, shape);
        if (!g->tensors[t].tensor) { printf("weight arena exhausted\n"); exit(2); }
        memcpy(g->tensors[t].tensor->data, wdata, g->tensors[t].tensor->nbytes);
    }
    return t;
}

/* x (graph input) and w (weight) into one Add; x_first picks Add(x, w) or
 * Add(w, x). y is left unknown (ndim 0): its shape comes from inference. */
static void build(int x_first, int nx, const int *sx, int nw, const int *sw, const float *wv,
                  int *tx, int *ty) {
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    fe_graph_init(&g_g);
    *tx = tensor(&g_g, "x", nx, sx, NULL);
    const int tw = tensor(&g_g, "w", nw, sw, wv);
    *ty = tensor(&g_g, "y", 0, NULL, NULL);
    fe_graph_add_node(&g_g, "input", FE_OP_INPUT, NULL, 0, tx, 1);
    const int in[2] = {x_first ? *tx : tw, x_first ? tw : *tx};
    fe_graph_add_node(&g_g, "add", FE_OP_ADD, in, 2, ty, 1);
}

static FeTensor *mk(int nd, const int *s, const float *v) {
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, nd, s);
    if (!t) { printf("FATAL: alloc\n"); exit(2); }
    if (v && t->nbytes) memcpy(t->data, v, t->nbytes);
    else if (t->nbytes) memset(t->data, 0xA5, t->nbytes);
    return t;
}

static FeStatus engine_run(const FeTensor *x, FeTensor *y) {
    static FeRuntime rt;
    memset(&rt, 0, sizeof rt);
    FeStatus s = fe_runtime_init(&rt, &g_g, g_rbuf, sizeof g_rbuf, g_abuf, sizeof g_abuf);
    return s == FE_OK ? fe_runtime_run(&rt, x, y) : s;
}

/* FEMD: infer, plan (v2), save, load from memory, run on the device runtime. */
static FeStatus femd_run(int tx, int ty, const FeTensor *x, FeTensor *y) {
    FePlanOptions o;
    fe_plan_options_default(&o);
    FeStatus s = fe_infer_shapes(&g_g);
    if (s == FE_OK) s = fe_graph_topo_sort(&g_g);
    if (s == FE_OK) s = fe_plan_memory_ws(&g_g, &g_plan, &o, &g_ws);
    if (s == FE_OK) s = fe_plan_verify(&g_g, &g_plan);
    if (s != FE_OK) return s;
    FILE *f = tmpfile();
    if (!f) { printf("FATAL: tmpfile\n"); exit(2); }
    s = fe_model_save(f, &g_g, &g_plan, tx, ty);
    const long len = ftell(f);
    rewind(f);
    size_t n = 0;
    if (len > 0 && (size_t)len <= sizeof g_femd && fread(g_femd, 1, (size_t)len, f) == (size_t)len) n = (size_t)len;
    fclose(f);
    if (s != FE_OK) return s;
    if (n == 0) return FE_ERR_IO;
    FeArena wa, aa;
    fe_arena_init(&wa, g_lbuf, sizeof g_lbuf);
    s = fe_model_load_mem(g_femd, n, &wa, &g_m);
    if (s != FE_OK) return s;
    fe_arena_init(&aa, g_abuf, sizeof g_abuf);
    return fe_model_run(&g_m, &wa, &aa, x, y);
}

/*
 * One executed case: x (graph input, shape sx) + w (weight, shape sw), in
 * the order x_first. Runs the host engine (and FEMD when `femd`), checks
 * status FE_OK, the inferred y shape equals the reference broadcast shape,
 * and every element equals the reference bit for bit. Returns 1 on pass.
 */
static int run_case(const char *what, int x_first, int nx, const int *sx, int nw, const int *sw, int femd) {
    int so[FERRITE_MAX_DIMS];
    const int no = ref_shape(nx, sx, nw, sw, so);
    if (!no) { CHECK(0, "%s: test bug, incompatible", what); return 0; }
    const int nxe = numel(nx, sx), nwe = numel(nw, sw), noe = numel(no, so);
    float *xv = malloc(sizeof(float) * (size_t)(nxe ? nxe : 1));
    float *wv = malloc(sizeof(float) * (size_t)(nwe ? nwe : 1));
    float *want = malloc(sizeof(float) * (size_t)(noe ? noe : 1));
    if (!xv || !wv || !want) exit(2);
    /* a is always the first Add operand */
    if (x_first) { fill_a(xv, nxe); fill_b(wv, nwe); ref_add(nx, sx, xv, nw, sw, wv, no, so, want); }
    else         { fill_a(wv, nwe); fill_b(xv, nxe); ref_add(nw, sw, wv, nx, sx, xv, no, so, want); }

    int ok = 1, tx, ty;
    for (int path = 0; path < (femd ? 2 : 1); path++) {
        build(x_first, nx, sx, nw, sw, wv, &tx, &ty);
        FeTensor *x = mk(nx, sx, xv), *y = mk(no, so, NULL);
        const FeStatus s = path ? femd_run(tx, ty, x, y) : engine_run(x, y);
        const FeTensorEntry *ye = &g_g.tensors[ty];
        const int shape_ok = ye->ndim == no && !memcmp(ye->shape, so, sizeof(int) * (size_t)no);
        const int data_ok = s == FE_OK && !memcmp(y->data, want, sizeof(float) * (size_t)noe);
        char bs[64];
        shape_str(bs, sizeof bs, no, so);
        CHECK(s == FE_OK, "%s [%s]: status %d (want FE_OK)", what, path ? "femd" : "engine", (int)s);
        CHECK(shape_ok, "%s [%s]: inferred y shape differs from %s", what, path ? "femd" : "engine", bs);
        CHECK(data_ok, "%s [%s]: output differs from the reference", what, path ? "femd" : "engine");
        ok &= s == FE_OK && shape_ok && data_ok;
        fe_tensor_free(x);
        fe_tensor_free(y);
    }
    free(xv); free(wv); free(want);
    return ok;
}

#define S(...) (const int[]){__VA_ARGS__}
#define N(...) (int)(sizeof((const int[]){__VA_ARGS__}) / sizeof(int))
#define CASE(what, xf, femd, SX, SW) run_case(what, xf, N SX, S SX, N SW, S SW, femd)

/* ---- 1. equal shapes (fe_add, unchanged) ---------------------------------- */
static void grp_equal(void) {
    CASE("equal [2,3]+[2,3]", 1, 1, (2, 3), (2, 3));
    CASE("equal [8]+[8]", 1, 1, (8), (8));
    CASE("equal [2,1,3,2]+[2,1,3,2]", 0, 0, (2, 1, 3, 2), (2, 1, 3, 2));
    CASE("equal [1,1]+[1,1]", 1, 0, (1, 1), (1, 1));
}

/* ---- 2. last-axis bias (fe_bias_add, unchanged) ----------------------------- */
static void grp_bias(void) {
    CASE("bias [2,3]+[3]", 1, 1, (2, 3), (3));
    CASE("bias [4,2,3]+[3]", 1, 0, (4, 2, 3), (3));
    CASE("bias [1,5]+[5]", 1, 0, (1, 5), (5));
    CASE("bias [6]+[6] (equal)", 1, 0, (6), (6));
    /* the commuted form [3] + [2,3] was refused by fe_bias_add */
    CASE("bias commuted [3]+[2,3]", 0, 1, (2, 3), (3));
    /* a [1,C] bias was refused too (shape[0] != C) */
    CASE("bias [2,3]+[1,3]", 1, 1, (2, 3), (1, 3));
}

/* ---- 3. the reported case ----------------------------------------------------- */
static void grp_headline(void) {
    CASE("[2,1]+[1,4]", 1, 1, (2, 1), (1, 4));
    CASE("[1,4]+[2,1]", 1, 1, (1, 4), (2, 1));
    CASE("[2,1]+[1,4] (w first)", 0, 1, (2, 1), (1, 4));
}

/* ---- 4. rank-mismatched -------------------------------------------------------- */
static void grp_rank(void) {
    CASE("[2,3,4]+[3,1]", 1, 1, (2, 3, 4), (3, 1));
    CASE("[3,1]+[2,3,4]", 1, 0, (3, 1), (2, 3, 4));
    CASE("[2,3]+[1] (scalar-shaped)", 1, 1, (2, 3), (1));
    CASE("[1]+[2,3] (scalar-shaped)", 1, 0, (1), (2, 3));
    CASE("[4]+[3,1]", 1, 1, (4), (3, 1));
    CASE("[2,1,4]+[3,1]", 1, 0, (2, 1, 4), (3, 1));
    CASE("[5,1,1,2]+[3,1]", 0, 0, (5, 1, 1, 2), (3, 1));
}

/* ---- 5. singletons on several axes ------------------------------------------- */
static void grp_singleton(void) {
    CASE("[2,1,3,1]+[1,4,1,5]", 1, 1, (2, 1, 3, 1), (1, 4, 1, 5));
    CASE("[1,3,1]+[2,1,4]", 1, 1, (1, 3, 1), (2, 1, 4));
    CASE("[1,1,1]+[2,3,4]", 1, 0, (1, 1, 1), (2, 3, 4));
    CASE("[2,3,4]+[1,1,1]", 1, 0, (2, 3, 4), (1, 1, 1));
    CASE("[3,1,2,1,2]+[1,2,1,2,1]", 0, 0, (3, 1, 2, 1, 2), (1, 2, 1, 2, 1));
}

/* ---- 6. every shape pair of rank 1..3, extents 1..3, both orders ------------- */
static void grp_sweep(void) {
    int shapes[40][3], ranks[40], ns = 0;
    for (int r = 1; r <= 3; r++) {
        int tot = 1;
        for (int i = 0; i < r; i++) tot *= 3;
        for (int c = 0; c < tot; c++) {
            int v = c;
            for (int i = r - 1; i >= 0; i--) { shapes[ns][i] = v % 3 + 1; v /= 3; }
            ranks[ns++] = r;
        }
    }
    int ran = 0, passed = 0, refused = 0, refused_ok = 0;
    for (int i = 0; i < ns; i++)
        for (int j = 0; j < ns; j++) {
            int so[FERRITE_MAX_DIMS];
            if (!ref_shape(ranks[i], shapes[i], ranks[j], shapes[j], so)) {
                /* incompatible: the kernel refuses, output untouched. out
                 * has the broadcast rank and the larger extent per axis,
                 * so only the incompatible extents can refuse it. */
                FeTensor *a = mk(ranks[i], shapes[i], NULL), *b = mk(ranks[j], shapes[j], NULL);
                const int ni = ranks[i], nj = ranks[j], nd = ni > nj ? ni : nj;
                int os[3];
                for (int k = 0; k < nd; k++) {
                    const int da = k < ni ? shapes[i][ni - 1 - k] : 1, db = k < nj ? shapes[j][nj - 1 - k] : 1;
                    os[nd - 1 - k] = da > db ? da : db;
                }
                FeTensor *o = mk(nd, os, NULL);
                unsigned char before[108];
                memcpy(before, o->data, o->nbytes);
                refused++;
                refused_ok += fe_add_broadcast(a, b, o) == FE_ERR_SHAPE && !memcmp(before, o->data, o->nbytes);
                fe_tensor_free(a); fe_tensor_free(b); fe_tensor_free(o);
                continue;
            }
            for (int xf = 0; xf < 2; xf++) {
                char what[96], s1[32], s2[32];
                shape_str(s1, sizeof s1, ranks[i], shapes[i]);
                shape_str(s2, sizeof s2, ranks[j], shapes[j]);
                snprintf(what, sizeof what, "sweep %s+%s %s", s1, s2, xf ? "x first" : "w first");
                ran++;
                passed += run_case(what, xf, ranks[i], shapes[i], ranks[j], shapes[j], 0);
            }
        }
    CHECK(refused == refused_ok, "sweep: %d of %d incompatible pairs refused cleanly", refused_ok, refused);
    printf("  sweep: %d shapes, %d executed cases passed of %d, %d incompatible pairs refused of %d\n", ns, passed,
           ran, refused_ok, refused);
}

/* ---- 7. incompatible ------------------------------------------------------------ */
static void kref(const char *what, int na, const int *sa, int nb, const int *sb, int no, const int *so,
                 FeStatus want) {
    FeTensor *a = mk(na, sa, NULL), *b = mk(nb, sb, NULL), *o = mk(no, so, NULL);
    unsigned char before[256];
    const size_t ob = o->nbytes < sizeof before ? o->nbytes : sizeof before;
    if (ob) memcpy(before, o->data, ob);
    const FeStatus s = fe_add_broadcast(a, b, o);
    CHECK(s == want, "%s: status %d (want %d)", what, (int)s, (int)want);
    CHECK(!ob || !memcmp(before, o->data, ob), "%s: output written", what);
    fe_tensor_free(a); fe_tensor_free(b); fe_tensor_free(o);
}
#define KREF(what, SA, SB, SO, want) kref(what, N SA, S SA, N SB, S SB, N SO, S SO, want)

static void grp_incompatible(void) {
    KREF("[2,3]+[2,4]", (2, 3), (2, 4), (2, 4), FE_ERR_SHAPE);
    KREF("[3]+[4]", (3), (4), (4), FE_ERR_SHAPE);
    KREF("[2,3]+[4]", (2, 3), (4), (2, 4), FE_ERR_SHAPE);
    KREF("[2,3,4]+[3,2]", (2, 3, 4), (3, 2), (2, 3, 4), FE_ERR_SHAPE);
    /* compatible inputs, out not exactly the broadcast shape */
    KREF("out [4,2] for [2,1]+[1,4]", (2, 1), (1, 4), (4, 2), FE_ERR_SHAPE);
    KREF("out [1,2,4] (rank) for [2,1]+[1,4]", (2, 1), (1, 4), (1, 2, 4), FE_ERR_SHAPE);
    KREF("out [8] for [2,1]+[1,4]", (2, 1), (1, 4), (8), FE_ERR_SHAPE);
    KREF("out [2,3] for [2,1]+[1,4]", (2, 1), (1, 4), (2, 3), FE_ERR_SHAPE);

    /* fe_add keeps its equal-shape contract */
    FeTensor *a = mk(2, S(2, 1), NULL), *b = mk(2, S(1, 4), NULL), *o = mk(2, S(2, 4), NULL);
    CHECK(fe_add(a, b, o) == FE_ERR_SHAPE, "fe_add still refuses [2,1]+[1,4]");
    fe_tensor_free(a); fe_tensor_free(b); fe_tensor_free(o);

    /* through the engine: inference finds no shape for y, and the run
     * fails rather than producing output */
    for (int xf = 0; xf < 2; xf++) {
        const float wv[4] = {1, 2, 3, 4};
        int tx, ty;
        build(xf, 2, S(2, 3), 1, S(4), wv, &tx, &ty);
        FeTensor *x = mk(2, S(2, 3), NULL), *y = mk(2, S(2, 4), NULL);
        unsigned char before[32];
        memcpy(before, y->data, 32);
        const FeStatus s = engine_run(x, y);
        CHECK(s != FE_OK, "engine [2,3]+[4] (%s): status FE_OK", xf ? "x first" : "w first");
        CHECK(!memcmp(before, y->data, 32), "engine [2,3]+[4]: output written");
        printf("  engine [2,3]+[4] (%s): status %d\n", xf ? "x first" : "w first", (int)s);
        fe_tensor_free(x); fe_tensor_free(y);
    }
}

/* ---- 8. zero extents (valid tensors, fe_shape_bytes) --------------------------- */
static void grp_zero(void) {
    KREF("[0,1]+[1,4] -> [0,4]", (0, 1), (1, 4), (0, 4), FE_OK);
    KREF("[2,0]+[2,1] -> [2,0]", (2, 0), (2, 1), (2, 0), FE_OK);
    KREF("[1]+[0] -> [0]", (1), (0), (0), FE_OK);
    KREF("[0,3]+[3] -> [0,3]", (0, 3), (3), (0, 3), FE_OK);
    KREF("[3,0,2]+[1,1] -> [3,0,2]", (3, 0, 2), (1, 1), (3, 0, 2), FE_OK);
    KREF("[0]+[2] incompatible", (0), (2), (2), FE_ERR_SHAPE);
    KREF("[0]+[2] incompatible, out [0]", (0), (2), (0), FE_ERR_SHAPE);
    KREF("[0,3]+[1,3] out [1,3]", (0, 3), (1, 3), (1, 3), FE_ERR_SHAPE);
}

/* ---- 9. NULL / dtype / layout / overflow ---------------------------------------- */
static void grp_errors(void) {
    FeTensor *a = mk(2, S(2, 1), NULL), *b = mk(2, S(1, 4), NULL), *o = mk(2, S(2, 4), NULL);
    CHECK(fe_add_broadcast(NULL, b, o) == FE_ERR_NULL, "NULL a");
    CHECK(fe_add_broadcast(a, NULL, o) == FE_ERR_NULL, "NULL b");
    CHECK(fe_add_broadcast(a, b, NULL) == FE_ERR_NULL, "NULL out");

    FeTensor *ai = fe_tensor_alloc(DTYPE_INT32, 2, S(2, 1));
    FeTensor *oi = fe_tensor_alloc(DTYPE_INT32, 2, S(2, 4));
    CHECK(ai && fe_add_broadcast(ai, b, o) == FE_ERR_DTYPE, "int32 a");
    CHECK(oi && fe_add_broadcast(a, b, oi) == FE_ERR_DTYPE, "int32 out");
    fe_tensor_free(ai); fe_tensor_free(oi);

    /* a strided (transposed) input is refused, not reinterpreted */
    FeTensor *t = mk(2, S(4, 2), NULL);
    FeTensor *tv = fe_tensor_transpose(t, 0, 1);            /* [2,4] view */
    CHECK(tv && fe_add_broadcast(tv, b, o) == FE_ERR_SHAPE, "transposed a");
    fe_tensor_free(tv); fe_tensor_free(t);

    /* nbytes smaller than the shape */
    FeTensor bad = *a;
    bad.nbytes = 4;
    CHECK(fe_add_broadcast(&bad, b, o) == FE_ERR_SHAPE, "a nbytes short of its shape");

    /* [65536,1] + [1,65536] -> 2^32 elements: an out of that shape cannot
     * be valid (count > INT_MAX), refused before any index is formed */
    FeTensor *big_a = mk(2, S(65536, 1), NULL), *big_b = mk(2, S(1, 65536), NULL);  /* 256 KiB each, valid */
    FeTensor big_o = *o;
    big_o.shape[0] = 65536; big_o.shape[1] = 65536; big_o.strides[0] = 65536; big_o.strides[1] = 1;
    unsigned char before[32];
    memcpy(before, o->data, 32);
    CHECK(fe_add_broadcast(big_a, big_b, &big_o) == FE_ERR_SHAPE && !memcmp(before, o->data, 32),
          "2^32-element broadcast");
    fe_tensor_free(big_a); fe_tensor_free(big_b);
    /* an out whose count fits int but whose nbytes does not cover it */
    big_o.shape[0] = 2; big_o.shape[1] = 4; big_o.strides[0] = 4; big_o.nbytes = 16;
    CHECK(fe_add_broadcast(a, b, &big_o) == FE_ERR_SHAPE, "out nbytes short of its shape");
    fe_tensor_free(a); fe_tensor_free(b); fe_tensor_free(o);
}

/* ---- 10. aliasing ----------------------------------------------------------------- */
static void grp_alias(void) {
    static float buf[16], save[16];
    float bv[3], want[6];
    fill_b(bv, 3);

    /* in place: out is exactly a ([2,3]), b [1,3] separate */
    fill_a(buf, 6);
    ref_add(2, S(2, 3), buf, 2, S(1, 3), bv, 2, S(2, 3), want);
    FeTensor *a = fe_tensor_from_data(buf, DTYPE_FLOAT32, 2, S(2, 3));
    FeTensor *b = mk(2, S(1, 3), bv);
    CHECK(fe_add_broadcast(a, b, a) == FE_OK && !memcmp(buf, want, sizeof want), "in place out == a");
    fe_tensor_free(a);

    /* in place on the second operand: a [3], out exactly b [2,3] */
    float av[3];
    fill_a(av, 3);
    fill_b(buf, 6);
    ref_add(1, S(3), av, 2, S(2, 3), buf, 2, S(2, 3), want);
    FeTensor *a3 = mk(1, S(3), av);
    FeTensor *bb = fe_tensor_from_data(buf, DTYPE_FLOAT32, 2, S(2, 3));
    CHECK(fe_add_broadcast(a3, bb, bb) == FE_OK && !memcmp(buf, want, sizeof want), "in place out == b");
    fe_tensor_free(bb);

    /* out starts at a but a is smaller (broadcast): refused, untouched */
    fill_a(buf, 16);
    memcpy(save, buf, sizeof buf);
    FeTensor *small = fe_tensor_from_data(buf, DTYPE_FLOAT32, 2, S(1, 3));
    FeTensor *o = fe_tensor_from_data(buf, DTYPE_FLOAT32, 2, S(2, 3));
    FeTensor *c = mk(2, S(2, 1), NULL);
    CHECK(fe_add_broadcast(small, c, o) == FE_ERR_SHAPE && !memcmp(buf, save, sizeof buf), "out == smaller a");
    fe_tensor_free(small); fe_tensor_free(o);

    /* partial overlap with a full-shape a */
    FeTensor *af = fe_tensor_from_data(buf, DTYPE_FLOAT32, 2, S(2, 3));
    FeTensor *o1 = fe_tensor_from_data(buf + 1, DTYPE_FLOAT32, 2, S(2, 3));
    CHECK(fe_add_broadcast(af, b, o1) == FE_ERR_SHAPE && !memcmp(buf, save, sizeof buf), "out = a + 1 float");
    fe_tensor_free(o1);

    /* b inside out */
    FeTensor *bin = fe_tensor_from_data(buf + 3, DTYPE_FLOAT32, 1, S(3));
    FeTensor *o2 = fe_tensor_from_data(buf, DTYPE_FLOAT32, 2, S(2, 3));
    CHECK(fe_add_broadcast(c, bin, o2) == FE_ERR_SHAPE && !memcmp(buf, save, sizeof buf), "b inside out");
    fe_tensor_free(bin); fe_tensor_free(o2);

    /* the inputs may overlap each other (both only read) */
    FeTensor *b2 = fe_tensor_from_data(buf, DTYPE_FLOAT32, 2, S(1, 3));
    FeTensor *o3 = mk(2, S(2, 3), NULL);
    ref_add(2, S(2, 3), buf, 2, S(1, 3), buf, 2, S(2, 3), want);
    CHECK(fe_add_broadcast(af, b2, o3) == FE_OK && !memcmp(o3->data, want, sizeof want), "inputs overlap");
    fe_tensor_free(b2); fe_tensor_free(o3); fe_tensor_free(af);
    fe_tensor_free(a3); fe_tensor_free(b); fe_tensor_free(c);
}

/* ---- 11. FEMD (device runtime) for the broadcast forms ----------------------------- */
static void grp_femd(void) {
    /* run_case with femd = 1 already covers equal, bias and the headline
     * cases; these add rank-mismatched and multi-singleton artifacts */
    CASE("femd [1,3,1]+[2,1,4]", 0, 1, (1, 3, 1), (2, 1, 4));
    CASE("femd [4]+[3,1]", 0, 1, (4), (3, 1));
}

int main(int argc, char **argv) {
    const char *grp = argc > 1 ? argv[1] : "all";
    const struct { const char *name; void (*fn)(void); } G[] = {
        {"equal", grp_equal}, {"bias", grp_bias}, {"headline", grp_headline}, {"rank", grp_rank},
        {"singleton", grp_singleton}, {"sweep", grp_sweep}, {"incompatible", grp_incompatible},
        {"zero", grp_zero}, {"errors", grp_errors}, {"alias", grp_alias}, {"femd", grp_femd},
    };
    int matched = 0;
    for (size_t i = 0; i < sizeof G / sizeof G[0]; i++) {
        if (strcmp(grp, "all") && strcmp(grp, G[i].name)) continue;
        matched++;
        const int c0 = g_cases, f0 = g_fail;
        G[i].fn();
        printf("%s %s (%d checks)\n", g_fail == f0 ? "PASS" : "FAIL", G[i].name, g_cases - c0);
    }
    if (!matched) { printf("unknown group '%s'\n", grp); return 2; }
    printf("%s test_broadcast_add %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
