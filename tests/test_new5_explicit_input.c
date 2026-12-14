/*
 * tests/test_new5_explicit_input.c — NEW-5: a graph with a genuine explicit
 * FE_OP_INPUT node must round-trip through FEMD.
 *
 * The defect: fe_model_save wrote the hand-built graph's input feed as it
 * is -- op FE_OP_INPUT, no inputs, one output = the header's in_tidx -- and
 * femd_parse refused every such artifact (FE_ERR_SHAPE: ni < 1, then N4's
 * "no node writes the graph input"), although fe_kernels_get maps
 * FE_OP_INPUT to a no-op and fe_model_run binds the input itself.
 *
 * The contract (runtime/model_ser.h): at most one FE_OP_INPUT node with no
 * inputs, exactly one output, and that output in_tidx, is written and
 * loaded and runs as a no-op. Refused by both writer and loader: a second
 * such node, one with several outputs or naming another tensor, and (NEW-2)
 * a weight as in_tidx or a zero-input feed of weights. The format has one
 * in_tidx and fe_model_run one input tensor: a second graph input cannot be
 * described, so it is refused rather than silently left unbound.
 *
 * Everything goes through the real fe_model_save, fe_model_load and
 * fe_model_load_mem, plans from fe_plan_memory_ws (v2: input in the arena)
 * and fe_plan_options_v1 (v1: input bound in place). Outputs are compared
 * bit for bit with a reference computed here and with the host engine on
 * the same graph. Two artifacts written by the pre-NEW-5 code are embedded
 * byte for byte (one without a feed, one with). Invalid input metadata is
 * encoded by hand, since the writer refuses to produce it.
 *
 *   test_new5_explicit_input [group]   groups: single multi dtypes
 *       passthrough mixed fanout identity invalid new2 legacy atomic
 *       (default: all)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../optim/optim.h"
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
static unsigned char g_femd[1 << 14] __attribute__((aligned(64)));
static FeGraph g_g;
static FeModel g_m;
static const FeModel g_zero_model;
static FeArena g_wa;
static FePlan g_plan;
static FePlanWorkspace g_ws;

/* ---- graph building ------------------------------------------------------ */

static int tensor(FeGraph *g, const char *name, FeDtype dt, int ndim, const int *shape, const float *wdata) {
    const int t = fe_graph_add_tensor(g, name, dt, ndim, shape, wdata != NULL);
    if (wdata) {
        g->tensors[t].tensor = fe_arena_alloc_tensor(&g_wa, dt, ndim, shape);
        if (!g->tensors[t].tensor) { printf("weight arena exhausted\n"); exit(2); }
        memcpy(g->tensors[t].tensor->data, wdata, g->tensors[t].tensor->nbytes);
    }
    return t;
}
static int feed(FeGraph *g, const char *name, int t) {
    return fe_graph_add_node(g, name, FE_OP_INPUT, NULL, 0, &t, 1);
}
static int node1(FeGraph *g, const char *name, FeOpType op, int a, int y) {
    const int in[] = {a}, out[] = {y};
    return fe_graph_add_node(g, name, op, in, 1, out, 1);
}
static int node2(FeGraph *g, const char *name, FeOpType op, int a, int b, int y) {
    const int in[] = {a, b}, out[] = {y};
    return fe_graph_add_node(g, name, op, in, 2, out, 1);
}

/* ---- save / load / run --------------------------------------------------- */

/* Plan (v2 default, or v1) and save to g_femd; *n = bytes written. */
static FeStatus save(FeGraph *g, int v1, int in, int out, size_t *n) {
    FePlanOptions o;
    if (v1) fe_plan_options_v1(&o); else fe_plan_options_default(&o);
    *n = 0;
    FeStatus s = fe_graph_topo_sort(g);
    if (s == FE_OK) s = fe_plan_memory_ws(g, &g_plan, &o, &g_ws);
    if (s == FE_OK) s = fe_plan_verify(g, &g_plan);
    if (s != FE_OK) return s;
    FILE *f = tmpfile();
    if (!f) { printf("tmpfile failed\n"); exit(2); }
    s = fe_model_save(f, g, &g_plan, in, out);
    const long len = ftell(f);
    rewind(f);
    if (len > 0 && (size_t)len <= sizeof g_femd && fread(g_femd, 1, (size_t)len, f) == (size_t)len) *n = (size_t)len;
    fclose(f);
    return s;
}

/* Load g_femd[0..n) through fe_model_load (FILE) or fe_model_load_mem. */
static FeStatus load(size_t n, int via_file, FeArena *wa) {
    fe_arena_init(wa, g_lbuf, sizeof g_lbuf);
    if (!via_file) return fe_model_load_mem(g_femd, n, wa, &g_m);
    FILE *f = tmpfile();
    if (!f) exit(2);
    if (fwrite(g_femd, 1, n, f) != n) exit(2);
    rewind(f);
    const FeStatus s = fe_model_load(f, wa, &g_m);
    fclose(f);
    return s;
}

static FeTensor *mk_in(FeDtype dt, int ndim, const int *shape, const void *data) {
    FeTensor *t = fe_tensor_alloc(dt, ndim, shape);
    if (!t) exit(2);
    memcpy(t->data, data, t->nbytes);
    return t;
}
static FeTensor *mk_out(FeDtype dt, int ndim, const int *shape) {
    FeTensor *t = fe_tensor_alloc(dt, ndim, shape);
    if (!t) exit(2);
    memset(t->data, 0xA5, t->nbytes);
    return t;
}

static FeStatus model_run(FeArena *wa, const FeTensor *x, FeTensor *y) {
    FeArena aa;
    fe_arena_init(&aa, g_abuf, sizeof g_abuf);
    return fe_model_run(&g_m, wa, &aa, x, y);
}
static FeStatus engine_run(FeGraph *g, const FeTensor *x, FeTensor *y) {
    static FeRuntime rt;
    memset(&rt, 0, sizeof rt);
    FeStatus s = fe_runtime_init(&rt, g, g_rbuf, sizeof g_rbuf, g_abuf, sizeof g_abuf);
    return s == FE_OK ? fe_runtime_run(&rt, x, y) : s;
}

/* Full round trip for `g` with input tensor `in`, output `out`: save (v1 and
 * v2), load (FILE and memory), run; output bit-identical to `want` and to
 * the host engine; the loaded model keeps the explicit feed. Returns the
 * number of round trips that passed (4 expected).
 *
 * g_no_engine skips the host-engine comparison (integer graphs only): the
 * host engine runs shape inference, whose FLATTEN rule retypes the output
 * to FLOAT32, so an integer FLATTEN fails there with FE_ERR_DTYPE with or
 * without FEMD (pre-existing; reported as NEW-6). The FEMD path runs no
 * shape inference and is checked against the reference alone. */
static int g_no_engine;
static int roundtrip(FeGraph *g, int in, int out, const FeTensor *x, const void *want, size_t want_n,
                     const char *what) {
    int ok = 0;
    const FeTensorEntry *oe = &g->tensors[out];
    FeTensor *yh = mk_out(oe->dtype, oe->ndim, oe->shape);
    FeStatus s = FE_OK;
    if (g_no_engine) {
        memcpy(yh->data, want, want_n);
    } else {
        s = engine_run(g, x, yh);
        CHECK(s == FE_OK && !memcmp(yh->data, want, want_n), "%s: host engine %d / differs from reference", what,
              (int)s);
    }
    int feeds = 0, feed_at = -1;
    for (int i = 0; i < g->n_nodes; i++)
        if (g->nodes[i].op == FE_OP_INPUT && g->nodes[i].n_inputs == 0) { feeds++; feed_at = i; }
    for (int v1 = 0; v1 < 2; v1++)
        for (int via_file = 0; via_file < 2; via_file++) {
            size_t n;
            s = save(g, v1, in, out, &n);
            CHECK(s == FE_OK && n > 0, "%s v%d: save %d", what, v1 ? 1 : 2, (int)s);
            if (s != FE_OK) continue;
            FeArena wa;
            s = load(n, via_file, &wa);
            CHECK(s == FE_OK, "%s v%d %s: load %d", what, v1 ? 1 : 2, via_file ? "file" : "mem", (int)s);
            if (s != FE_OK) continue;
            /* identity: input index and shape, node count and order, the
             * feed kept at its topo position naming in_tidx */
            int same_ops = g_m.graph.n_nodes == g->n_nodes;
            for (int i = 0; same_ops && i < g->n_nodes; i++) {
                const FeNode *a = &g_m.graph.nodes[i], *b = &g->nodes[g->topo_order[i]];
                same_ops = a->op == b->op && a->n_inputs == b->n_inputs && a->n_outputs == b->n_outputs &&
                           !memcmp(a->inputs, b->inputs, sizeof(int) * (size_t)a->n_inputs) &&
                           !memcmp(a->outputs, b->outputs, sizeof(int) * (size_t)a->n_outputs);
            }
            int lfeeds = 0, lfeed_ok = 1;
            for (int i = 0; i < g_m.graph.n_nodes; i++)
                if (g_m.graph.nodes[i].op == FE_OP_INPUT && g_m.graph.nodes[i].n_inputs == 0) {
                    lfeeds++;
                    lfeed_ok &= g_m.graph.nodes[i].n_outputs == 1 && g_m.graph.nodes[i].outputs[0] == in;
                }
            const FeTensorEntry *ie = &g->tensors[in], *le = &g_m.graph.tensors[in];
            const int meta = g_m.in_tidx == in && g_m.out_tidx == out && g_m.in_ndim == ie->ndim &&
                             !memcmp(g_m.in_shape, ie->shape, sizeof(int) * (size_t)ie->ndim) &&
                             le->dtype == ie->dtype && le->ndim == ie->ndim && !le->is_weight &&
                             g_m.graph.n_tensors == g->n_tensors;
            CHECK(same_ops && lfeeds == feeds && lfeed_ok && meta,
                  "%s v%d %s: identity (ops %d feeds %d/%d at %d, meta %d)", what, v1 ? 1 : 2,
                  via_file ? "file" : "mem", same_ops, lfeeds, feeds, feed_at, meta);
            FeTensor *y = mk_out(oe->dtype, oe->ndim, oe->shape);
            s = model_run(&wa, x, y);
            const int good = s == FE_OK && !memcmp(y->data, want, want_n) && !memcmp(y->data, yh->data, want_n);
            CHECK(good, "%s v%d %s: run %d, output %s", what, v1 ? 1 : 2, via_file ? "file" : "mem", (int)s,
                  s == FE_OK ? "differs" : "-");
            /* again: repeated runs are identical */
            if (good) {
                memset(y->data, 0xA5, y->nbytes);
                s = model_run(&wa, x, y);
                CHECK(s == FE_OK && !memcmp(y->data, want, want_n), "%s: second run", what);
            }
            ok += good;
            fe_tensor_free(y);
        }
    fe_tensor_free(yh);
    return ok;
}

static float relu(float v) { return v > 0 ? v : 0; }

/* ---- 1. one explicit input ----------------------------------------------- */
static void case_single(void) {
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    fe_graph_init(&g_g);
    const int s14[] = {1, 4};
    const int tx = tensor(&g_g, "x", DTYPE_FLOAT32, 2, s14, NULL), ty = tensor(&g_g, "y", DTYPE_FLOAT32, 2, s14, NULL);
    feed(&g_g, "input", tx);
    node1(&g_g, "relu", FE_OP_RELU, tx, ty);
    const float xv[4] = {-1.5f, 2.25f, -0.0f, 7.0f};
    float want[4];
    for (int i = 0; i < 4; i++) want[i] = relu(xv[i]);
    FeTensor *x = mk_in(DTYPE_FLOAT32, 2, s14, xv);
    CHECK(roundtrip(&g_g, tx, ty, x, want, 16, "single") == 4, "single: not all round trips passed");
    fe_tensor_free(x);
}

/* ---- 2. several explicit inputs: not representable, refused --------------- */
static void case_multi(void) {
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    for (int order = 0; order < 2; order++) {
        fe_graph_init(&g_g);
        const int s4[] = {4};
        const int t1 = tensor(&g_g, "x1", DTYPE_FLOAT32, 1, s4, NULL), t2 = tensor(&g_g, "x2", DTYPE_FLOAT32, 1, s4, NULL);
        const int ty = tensor(&g_g, "y", DTYPE_FLOAT32, 1, s4, NULL);
        if (order) { feed(&g_g, "in2", t2); feed(&g_g, "in1", t1); }
        else       { feed(&g_g, "in1", t1); feed(&g_g, "in2", t2); }
        node2(&g_g, "add", FE_OP_ADD, t1, t2, ty);
        for (int v1 = 0; v1 < 2; v1++)
            for (int which = 0; which < 2; which++) {
                size_t n;
                const FeStatus s = save(&g_g, v1, which ? t2 : t1, ty, &n);
                CHECK(s == FE_ERR_SHAPE && n == 0, "two inputs (order %d, in=x%d, v%d): save %d, %zu bytes", order,
                      which + 1, v1 ? 1 : 2, (int)s, n);
            }
    }
}

/* ---- 3. dtypes and shapes ------------------------------------------------- */
static void case_dtypes(void) {
    /* float32 through RELU, at ranks 1..4 */
    const int shp[4][4] = {{8}, {2, 4}, {1, 2, 4}, {1, 1, 2, 4}};
    for (int r = 1; r <= 4; r++) {
        fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
        fe_graph_init(&g_g);
        const int tx = tensor(&g_g, "x", DTYPE_FLOAT32, r, shp[r - 1], NULL);
        const int ty = tensor(&g_g, "y", DTYPE_FLOAT32, r, shp[r - 1], NULL);
        feed(&g_g, "input", tx);
        node1(&g_g, "relu", FE_OP_RELU, tx, ty);
        float xv[8], want[8];
        for (int i = 0; i < 8; i++) { xv[i] = (float)(i * 5 % 7) - 3.5f; want[i] = relu(xv[i]); }
        FeTensor *x = mk_in(DTYPE_FLOAT32, r, shp[r - 1], xv);
        char what[32];
        snprintf(what, sizeof what, "f32 rank %d", r);
        CHECK(roundtrip(&g_g, tx, ty, x, want, 32, what) == 4, "%s", what);
        fe_tensor_free(x);
    }
    /* integer inputs through FLATTEN (a byte copy of the same dtype) */
    const FeDtype dts[] = {DTYPE_INT8, DTYPE_INT32};
    for (int d = 0; d < 2; d++) {
        fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
        fe_graph_init(&g_g);
        const int s123[] = {1, 2, 3}, s16[] = {1, 6};
        const int tx = tensor(&g_g, "x", dts[d], 3, s123, NULL), ty = tensor(&g_g, "y", dts[d], 2, s16, NULL);
        feed(&g_g, "input", tx);
        node1(&g_g, "flatten", FE_OP_FLATTEN, tx, ty);
        unsigned char xv[24];
        for (int i = 0; i < 24; i++) xv[i] = (unsigned char)(i * 37 + 11);
        FeTensor *x = mk_in(dts[d], 3, s123, xv);
        g_no_engine = 1;
        CHECK(roundtrip(&g_g, tx, ty, x, xv, x->nbytes, dts[d] == DTYPE_INT8 ? "int8 flatten" : "int32 flatten") == 4,
              "dtype %d", (int)dts[d]);
        g_no_engine = 0;
        CHECK(g_g.tensors[ty].dtype == dts[d], "integer output retyped (test setup: no shape inference ran)");
        fe_tensor_free(x);
    }
}

/* ---- 4. the explicit input is also the graph output ----------------------- */
static void case_passthrough(void) {
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    fe_graph_init(&g_g);
    const int s14[] = {1, 4};
    const int tx = tensor(&g_g, "x", DTYPE_FLOAT32, 2, s14, NULL);
    feed(&g_g, "input", tx);
    const float xv[4] = {3.0f, -2.0f, 0.5f, 9.75f};
    FeTensor *x = mk_in(DTYPE_FLOAT32, 2, s14, xv);
    CHECK(roundtrip(&g_g, tx, tx, x, xv, 16, "input is output") == 4, "input is output");
    fe_tensor_free(x);
}

/* ---- 5. explicit input plus computed nodes and weights -------------------- */
static void case_mixed(void) {
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    fe_graph_init(&g_g);
    /* y = relu(x @ W + b) - x0... : x[1,4] @ W[4,3] -> h; h + b -> z; relu -> y */
    const int s14[] = {1, 4}, s43[] = {4, 3}, s13[] = {1, 3};
    float wv[12], bv[3];
    for (int i = 0; i < 12; i++) wv[i] = 0.25f * (float)(i % 5) - 0.5f;
    for (int i = 0; i < 3; i++) bv[i] = 0.125f * (float)(i + 1) - 0.25f;
    const int tw = tensor(&g_g, "W", DTYPE_FLOAT32, 2, s43, wv);
    const int tb = tensor(&g_g, "b", DTYPE_FLOAT32, 2, s13, bv);
    const int tx = tensor(&g_g, "x", DTYPE_FLOAT32, 2, s14, NULL);   /* in_tidx 2, not 0 */
    const int th = tensor(&g_g, "h", DTYPE_FLOAT32, 2, s13, NULL), tz = tensor(&g_g, "z", DTYPE_FLOAT32, 2, s13, NULL);
    const int ty = tensor(&g_g, "y", DTYPE_FLOAT32, 2, s13, NULL);
    node2(&g_g, "mm", FE_OP_MATMUL, tx, tw, th);
    node2(&g_g, "add", FE_OP_ADD, th, tb, tz);
    node1(&g_g, "relu", FE_OP_RELU, tz, ty);
    feed(&g_g, "input", tx);                  /* added last: topo order puts it first */
    const float xv[4] = {1.0f, -2.0f, 0.5f, 3.0f};
    float want[3];
    for (int j = 0; j < 3; j++) {
        float acc = 0;
        for (int k = 0; k < 4; k++) acc += xv[k] * wv[k * 3 + j];
        want[j] = relu(acc + bv[j]);
    }
    FeTensor *x = mk_in(DTYPE_FLOAT32, 2, s14, xv);
    CHECK(roundtrip(&g_g, tx, ty, x, want, 12, "mixed (input tensor 2, feed added last)") == 4, "mixed");
    fe_tensor_free(x);
}

/* ---- 6. the explicit input feeds several nodes ---------------------------- */
static void case_fanout(void) {
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    fe_graph_init(&g_g);
    const int s8[] = {8};
    const int tx = tensor(&g_g, "x", DTYPE_FLOAT32, 1, s8, NULL);
    const int tr = tensor(&g_g, "r", DTYPE_FLOAT32, 1, s8, NULL), tp = tensor(&g_g, "p", DTYPE_FLOAT32, 1, s8, NULL);
    const int ty = tensor(&g_g, "y", DTYPE_FLOAT32, 1, s8, NULL);
    feed(&g_g, "input", tx);
    node1(&g_g, "relu", FE_OP_RELU, tx, tr);          /* r = relu(x)  */
    node2(&g_g, "mul", FE_OP_MUL, tr, tx, tp);        /* p = r * x    */
    node2(&g_g, "add", FE_OP_ADD, tp, tx, ty);        /* y = p + x    */
    float xv[8], want[8];
    for (int i = 0; i < 8; i++) { xv[i] = 0.75f * (float)i - 2.5f; want[i] = relu(xv[i]) * xv[i] + xv[i]; }
    FeTensor *x = mk_in(DTYPE_FLOAT32, 1, s8, xv);
    CHECK(roundtrip(&g_g, tx, ty, x, want, 32, "fan-out") == 4, "fan-out");
    fe_tensor_free(x);
}

/* ---- 7. identity is checked inside roundtrip(); here, the bytes ------------ */
static void case_identity(void) {
    /* Saved twice from the same graph: byte-identical; the feed record is
     * op 0, ni 0, no 1, out in_tidx. */
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    fe_graph_init(&g_g);
    const int s4[] = {4};
    const int tw = tensor(&g_g, "W", DTYPE_FLOAT32, 1, s4, (const float[]){1, 2, 3, 4});
    const int tx = tensor(&g_g, "x", DTYPE_FLOAT32, 1, s4, NULL), ty = tensor(&g_g, "y", DTYPE_FLOAT32, 1, s4, NULL);
    feed(&g_g, "input", tx);
    node2(&g_g, "mul", FE_OP_MUL, tx, tw, ty);
    size_t n1, n2;
    static unsigned char first[1 << 14];
    CHECK(save(&g_g, 1, tx, ty, &n1) == FE_OK, "save 1");
    memcpy(first, g_femd, n1);
    CHECK(save(&g_g, 1, tx, ty, &n2) == FE_OK && n1 == n2 && !memcmp(first, g_femd, n1), "save not deterministic");
    /* find the feed record: op 0, ni 0, no 1, u32 in_tidx (= 1 here) */
    const unsigned char rec[7] = {0, 0, 1, (unsigned char)tx, 0, 0, 0};
    int found = 0;
    for (size_t i = 24; i + 7 <= n1; i++) found += !memcmp(g_femd + i, rec, 7);
    CHECK(found >= 1, "feed record (00 00 01 %02x 00 00 00) not in the artifact", tx);
    FeArena wa;
    CHECK(load(n1, 0, &wa) == FE_OK && g_m.in_tidx == tx && g_m.graph.nodes[0].op == FE_OP_INPUT &&
          g_m.graph.nodes[0].outputs[0] == tx && g_m.graph.tensors[tw].is_weight &&
          !memcmp(g_m.graph.tensors[tw].tensor->data, (const float[]){1, 2, 3, 4}, 16),
          "loaded identity");
}

/* ---- 8, 12. invalid input metadata, encoded by hand; atomic refusal ------- */

static size_t put(unsigned char *b, size_t at, const void *p, size_t n) { memcpy(b + at, p, n); return at + n; }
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

typedef struct { uint8_t op, ni, no; uint32_t in[2], out[2]; } Rec;

/* v1 FEMD: t0 x[4] input, t1 y[4], t2 z[4] (activation, or a weight
 * [1 2 3 4] when w2), in_tidx = in, out_tidx 1; nodes as given; plan: t1
 * at 0 (16 bytes, used at the last step). */
static size_t femd(int in, int w2, const Rec *nodes, int nn) {
    unsigned char *b = g_femd;
    size_t at = put(b, 0, "FEMD", 4);
    at = u32(b, at, 1); at = u32(b, at, 3); at = u32(b, at, (uint32_t)nn); at = u32(b, at, (uint32_t)in);
    at = u32(b, at, 1); at = u8(b, at, 1); at = u32(b, at, 4);
    for (int t = 0; t < 3; t++) {
        const int w = t == 2 && w2;
        at = u8(b, at, (uint8_t)w); at = u8(b, at, DTYPE_FLOAT32); at = u8(b, at, 1); at = u32(b, at, 4);
        at = u32(b, at, 0); at = u32(b, at, 0);
        if (w) { const float d[4] = {1, 2, 3, 4}; at = u64(b, at, 16); at = put(b, at, d, 16); }
    }
    for (int i = 0; i < nn; i++) {
        at = u8(b, at, nodes[i].op); at = u8(b, at, nodes[i].ni); at = u8(b, at, nodes[i].no);
        for (int k = 0; k < nodes[i].ni; k++) at = u32(b, at, nodes[i].in[k]);
        for (int k = 0; k < nodes[i].no; k++) at = u32(b, at, nodes[i].out[k]);
    }
    at = u64(b, at, 16); at = u32(b, at, 1);
    at = u32(b, at, 1); at = u32(b, at, 0); at = u32(b, at, (uint32_t)(nn - 1)); at = u32(b, at, 16);
    at = u64(b, at, UINT64_MAX); at = u64(b, at, 0); at = u64(b, at, UINT64_MAX);
    return at;
}

/* Loaded (both paths) with the given status; a refusal leaves the weight
 * arena's offset and peak where they were and the model all zero. */
static void expect_load(size_t n, FeStatus want, const char *what) {
    for (int via_file = 0; via_file < 2; via_file++) {
        FeArena wa;
        memset(&g_m, 0x5A, sizeof g_m);
        const FeStatus s = load(n, via_file, &wa);
        if (want == FE_OK) {
            CHECK(s == FE_OK, "%s (%s): load %d, want FE_OK", what, via_file ? "file" : "mem", (int)s);
        } else {
            CHECK(s == want && wa.offset == 0 && wa.peak == 0 && !memcmp(&g_m, &g_zero_model, sizeof g_m),
                  "%s (%s): load %d (want %d), arena %zu/%zu, model %s", what, via_file ? "file" : "mem", (int)s,
                  (int)want, wa.offset, wa.peak, memcmp(&g_m, &g_zero_model, sizeof g_m) ? "not zeroed" : "zeroed");
        }
    }
}

static void case_invalid(void) {
    const Rec FEED = {FE_OP_INPUT, 0, 1, {0, 0}, {0, 0}};
    const Rec RELU = {FE_OP_RELU, 1, 1, {0, 0}, {1, 0}};
    Rec v[3];
    size_t n;

    v[0] = FEED; v[1] = RELU;
    n = femd(0, 0, v, 2);
    expect_load(n, FE_OK, "control: feed -> x, relu");
    FeArena wa;
    if (load(n, 0, &wa) == FE_OK) {
        const int s4[] = {4};
        const float xv[4] = {-1, 2, -3, 4}, want[4] = {0, 2, 0, 4};
        FeTensor *x = mk_in(DTYPE_FLOAT32, 1, s4, xv), *y = mk_out(DTYPE_FLOAT32, 1, s4);
        CHECK(model_run(&wa, x, y) == FE_OK && !memcmp(y->data, want, 16), "control run");
        fe_tensor_free(x); fe_tensor_free(y);
    }

    v[0] = FEED; v[0].out[0] = 2; v[1] = RELU;                 /* feed names another tensor */
    expect_load(femd(0, 0, v, 2), FE_ERR_SHAPE, "feed output is not in_tidx");
    v[0] = FEED; v[0].out[0] = 1; v[1] = RELU;                 /* feed names the graph output */
    expect_load(femd(0, 0, v, 2), FE_ERR_SHAPE, "feed output is the graph output");
    v[0] = FEED; v[0].no = 2; v[0].out[1] = 2; v[1] = RELU;    /* two outputs */
    expect_load(femd(0, 0, v, 2), FE_ERR_SHAPE, "feed with two outputs");
    v[0] = FEED; v[0].no = 0; v[1] = RELU;                     /* no output */
    expect_load(femd(0, 0, v, 2), FE_ERR_SHAPE, "feed with no output");
    v[0] = FEED; v[1] = FEED; v[2] = RELU;                     /* duplicate feed */
    expect_load(femd(0, 0, v, 3), FE_ERR_SHAPE, "two feeds of in_tidx");
    v[0] = FEED; v[1] = FEED; v[1].out[0] = 2; v[2] = RELU;    /* second input */
    expect_load(femd(0, 0, v, 3), FE_ERR_SHAPE, "a second graph input");
    v[0] = FEED; v[0].out[0] = 2; v[1] = RELU;                 /* NEW-2 shape: feed of a weight */
    expect_load(femd(0, 1, v, 2), FE_ERR_SHAPE, "feed of a weight (folded constant)");
    v[0] = RELU; v[0].ni = 0; v[1] = RELU;                     /* zero-input non-INPUT node */
    v[1].out[0] = 1; v[0].out[0] = 2;
    expect_load(femd(0, 0, v, 2), FE_ERR_SHAPE, "zero-input RELU");
    v[0] = FEED; v[0].out[0] = 2; v[1] = RELU;                 /* in_tidx = 2 ... */
    v[1].in[0] = 2;                                            /* ... feed names it: valid */
    expect_load(femd(2, 0, v, 2), FE_OK, "feed of in_tidx 2");
    v[0] = FEED; v[1] = RELU; v[1].in[0] = 2;                  /* in_tidx 2, feed names 0 */
    expect_load(femd(2, 0, v, 2), FE_ERR_SHAPE, "feed names a tensor other than in_tidx 2");
    v[0] = RELU; v[1] = RELU; v[1].in[0] = 1; v[1].out[0] = 0; /* a non-feed writing in_tidx: N4, unchanged */
    expect_load(femd(0, 0, v, 2), FE_ERR_SHAPE, "node writes the graph input (N4)");
}

/* ---- 9, 10. NEW-2 safeguards unchanged ------------------------------------ */
static void case_new2(void) {
    const int s4[] = {4};
    const float wv[4] = {0.5f, -1.0f, 2.0f, -3.0f};
    /* (9) a folded feed reaches the writer (fold without dead-elim) */
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    fe_graph_init(&g_g);
    const int tw = tensor(&g_g, "W", DTYPE_FLOAT32, 1, s4, wv), tc = tensor(&g_g, "c", DTYPE_FLOAT32, 1, s4, NULL);
    const int tx = tensor(&g_g, "x", DTYPE_FLOAT32, 1, s4, NULL), ty = tensor(&g_g, "y", DTYPE_FLOAT32, 1, s4, NULL);
    feed(&g_g, "input", tx);
    node1(&g_g, "relu", FE_OP_RELU, tw, tc);
    node2(&g_g, "add", FE_OP_ADD, tx, tc, ty);
    CHECK(fe_graph_topo_sort(&g_g) == FE_OK && fe_pass_fold_constants(&g_g, &g_wa) == FE_OK, "fold");
    size_t n;
    FeStatus s = save(&g_g, 1, tx, ty, &n);
    CHECK(s == FE_ERR_SHAPE && n == 0, "folded feed with an explicit input: save %d, %zu bytes", (int)s, n);
    /* after dead elimination the same graph (explicit feed kept) round-trips */
    CHECK(fe_pass_dead_elim(&g_g) == FE_OK, "dead_elim");
    int feeds = 0;
    for (int i = 0; i < g_g.n_nodes; i++) feeds += g_g.nodes[i].op == FE_OP_INPUT;
    CHECK(feeds == 1, "dead_elim: %d feeds left, want the explicit one", feeds);
    int in = -1, out = -1;
    for (int t = 0; t < g_g.n_tensors; t++) {
        if (!strcmp(g_g.tensors[t].name, "x")) in = t;
        if (!strcmp(g_g.tensors[t].name, "y")) out = t;
    }
    const float xv[4] = {1, 2, 3, 4}, want[4] = {1.5f, 2, 5, 4};
    FeTensor *x = mk_in(DTYPE_FLOAT32, 1, s4, xv);
    CHECK(in >= 0 && out >= 0 && roundtrip(&g_g, in, out, x, want, 16, "explicit input after NEW-2") == 4,
          "explicit input after NEW-2");
    fe_tensor_free(x);
    /* (10) a weight named as the graph input */
    int tcw = -1;
    for (int t = 0; t < g_g.n_tensors; t++) if (!strcmp(g_g.tensors[t].name, "c")) tcw = t;
    s = save(&g_g, 1, tcw, out, &n);
    CHECK(tcw >= 0 && s == FE_ERR_SHAPE && n == 0, "weight as graph input: save %d, %zu bytes", (int)s, n);
}

/* ---- 11. artifacts written before NEW-5 still load (and now both do) ------ */

/* repro/new2fix/postfix/fold_relu_add.femd (sha256 b3ca79f8...): written by
 * ferrite_compile from the NEW-2 ONNX reproducer, no feed node, v2. */
static const unsigned char LEGACY_ONNX[206] = {
    0x46, 0x45, 0x4d, 0x44, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x02,
    0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x02, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x02,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00};

/* repro/new5fix/prefix/fold_artifact_B.femd (sha256 1e8085dd...): the Day 2
 * NEW-5 reproducer as written before this fix -- explicit feed x_in, v1.
 * fe_model_load refused it (FE_ERR_SHAPE). */
static const unsigned char LEGACY_FEED[188] = {
    0x46, 0x45, 0x4d, 0x44, 0x01, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3f, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x08, 0x02, 0x01,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

static void legacy(const unsigned char *bytes, size_t len, int ndim, const char *what) {
    memcpy(g_femd, bytes, len);
    const int s4[] = {4}, s14[] = {1, 4};
    const float xv[4] = {1, 2, 3, 4}, want[4] = {1.5f, 2, 5, 4};   /* x + Relu([0.5 -1 2 -3]) */
    for (int via_file = 0; via_file < 2; via_file++) {
        FeArena wa;
        FeStatus s = load(len, via_file, &wa);
        CHECK(s == FE_OK, "%s (%s): load %d", what, via_file ? "file" : "mem", (int)s);
        if (s != FE_OK) continue;
        FeTensor *x = mk_in(DTYPE_FLOAT32, ndim, ndim == 1 ? s4 : s14, xv);
        FeTensor *y = mk_out(DTYPE_FLOAT32, ndim, ndim == 1 ? s4 : s14);
        s = model_run(&wa, x, y);
        CHECK(s == FE_OK && !memcmp(y->data, want, 16), "%s (%s): run %d", what, via_file ? "file" : "mem", (int)s);
        fe_tensor_free(x); fe_tensor_free(y);
    }
}

static void case_legacy(void) {
    legacy(LEGACY_ONNX, sizeof LEGACY_ONNX, 2, "pre-NEW-5 artifact without a feed");
    legacy(LEGACY_FEED, sizeof LEGACY_FEED, 1, "pre-NEW-5 artifact with a feed (Day 2 reproducer)");
}

/* ---- 12. atomic save refusals --------------------------------------------- */
static void case_atomic(void) {
    /* A refused save writes nothing; a refused load (case_invalid) restores
     * the arena and zeroes the model. Here, each refused before byte 0:
     *   k = 0: a second feed (z) besides x's;
     *   k = 1: one feed, of x, but the graph input passed is z;
     *   k = 2: one feed with two outputs (x and z). */
    const int s4[] = {4};
    for (int k = 0; k < 3; k++) {
        fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
        fe_graph_init(&g_g);
        const int tx = tensor(&g_g, "x", DTYPE_FLOAT32, 1, s4, NULL), ty = tensor(&g_g, "y", DTYPE_FLOAT32, 1, s4, NULL);
        const int tz = tensor(&g_g, "z", DTYPE_FLOAT32, 1, s4, NULL);
        if (k < 2) feed(&g_g, "input", tx);
        if (k == 0) feed(&g_g, "input2", tz);
        if (k == 2) { const int o2[] = {tx, tz}; fe_graph_add_node(&g_g, "feed2", FE_OP_INPUT, NULL, 0, o2, 2); }
        node2(&g_g, "add", FE_OP_ADD, tx, tz, ty);
        size_t n;
        const FeStatus s = save(&g_g, 1, k == 1 ? tz : tx, ty, &n);
        CHECK(s == FE_ERR_SHAPE && n == 0, "case %d: save %d, %zu bytes written", k, (int)s, n);
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *g = argc > 1 ? argv[1] : "all";
    const int all = !strcmp(g, "all");
    if (all || !strcmp(g, "single"))      case_single();
    if (all || !strcmp(g, "multi"))       case_multi();
    if (all || !strcmp(g, "dtypes"))      case_dtypes();
    if (all || !strcmp(g, "passthrough")) case_passthrough();
    if (all || !strcmp(g, "mixed"))       case_mixed();
    if (all || !strcmp(g, "fanout"))      case_fanout();
    if (all || !strcmp(g, "identity"))    case_identity();
    if (all || !strcmp(g, "invalid"))     case_invalid();
    if (all || !strcmp(g, "new2"))        case_new2();
    if (all || !strcmp(g, "legacy"))      case_legacy();
    if (all || !strcmp(g, "atomic"))      case_atomic();
    if (g_cases == 0) { printf("FAIL: unknown group '%s'\n", g); return 1; }
    printf("%s test_new5_explicit_input %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
