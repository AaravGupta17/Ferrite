/*
 * tests/test_new2_fold.c — NEW-2: constant folding followed by dead
 * elimination must not leave a zero-input FE_OP_INPUT node whose outputs are
 * weights.
 *
 * The defect: fe_pass_fold_constants rewrites a node whose inputs are all
 * constant into an FE_OP_INPUT feed with no inputs, its outputs now weights
 * holding the folded data, and leaves consumers reading those tensors.
 * fe_pass_dead_elim kept the feed because its output is read. The real
 * pipeline (fe_onnx_load -> fe_optimize -> ferrite_compile) then picked the
 * folded weight as the graph input (fe_graph_find_input returns the first
 * FE_OP_INPUT's output), wrote the zero-input node, and reported success;
 * fe_model_load refused the artifact with FE_ERR_SHAPE.
 *
 * The invariant under test: after fe_pass_dead_elim no node is a "folded
 * constant feed" (FE_OP_INPUT, no inputs, every output a weight with data)
 * unless it produces the graph output; consumers still read the folded
 * weight; feeds whose output is a genuine graph input are untouched; and
 * fe_model_save refuses (before writing a byte) a folded feed or a weight
 * as the graph input, while still writing an explicit graph-input feed
 * (NEW-5 is out of scope and unchanged).
 *
 * Values are compared, not only statuses: the unoptimized graph, the
 * optimized graph and the saved-and-reloaded artifact must produce the same
 * output as a reference computed here.
 *
 *   test_new2_fold [group]   groups: onnx fold multi legit mixed repeat
 *                            save writer  (default: all)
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
#include "../optim/shape_infer.h"
#include "../importer/onnx.h"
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

/* The Day 2 NEW-2 reproducer, byte for byte (harness/day2c/mk_fold_onnx.py,
 * sha256 f0ebb604...): x[1,4] input, W[1,4] = [0.5 -1 2 -3] initializer,
 * c = Relu(W), y = Add(x, c). */
static const unsigned char ONNX_FOLD[133] = {
    0x08, 0x07, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x0d, 0x3a, 0x7b, 0x0a, 0x12,
    0x0a, 0x01, 0x57, 0x12, 0x01, 0x63, 0x1a, 0x04, 0x72, 0x65, 0x6c, 0x75,
    0x22, 0x04, 0x52, 0x65, 0x6c, 0x75, 0x0a, 0x13, 0x0a, 0x01, 0x78, 0x0a,
    0x01, 0x63, 0x12, 0x01, 0x79, 0x1a, 0x03, 0x61, 0x64, 0x64, 0x22, 0x03,
    0x41, 0x64, 0x64, 0x12, 0x09, 0x6e, 0x65, 0x77, 0x32, 0x5f, 0x66, 0x6f,
    0x6c, 0x64, 0x2a, 0x1b, 0x08, 0x01, 0x08, 0x04, 0x10, 0x01, 0x42, 0x01,
    0x57, 0x4a, 0x10, 0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x80, 0xbf, 0x00,
    0x00, 0x00, 0x40, 0x00, 0x00, 0x40, 0xc0, 0x5a, 0x13, 0x0a, 0x01, 0x78,
    0x12, 0x0e, 0x0a, 0x0c, 0x08, 0x01, 0x12, 0x08, 0x0a, 0x02, 0x08, 0x01,
    0x0a, 0x02, 0x08, 0x04, 0x62, 0x13, 0x0a, 0x01, 0x79, 0x12, 0x0e, 0x0a,
    0x0c, 0x08, 0x01, 0x12, 0x08, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08,
    0x04};
#define ONNX_PATH "tests/test_new2_fold.tmp.onnx"

static const float X[4] = {1, 2, 3, 4};
static const float W[4] = {0.5f, -1.0f, 2.0f, -3.0f};
static const float V[4] = {-2.0f, 0.25f, 1.0f, -0.5f};

static unsigned char g_wbuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_rbuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_abuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_femd[1 << 14] __attribute__((aligned(64)));
static FeGraph g_g, g_ref;
static FeModel g_m;

/* ---- graph inspection ---------------------------------------------------- */

static int is_folded_feed(const FeGraph *g, int i) {
    const FeNode *n = &g->nodes[i];
    if (n->op != FE_OP_INPUT || n->n_inputs != 0 || n->n_outputs < 1) return 0;
    for (int o = 0; o < n->n_outputs; o++) {
        const FeTensorEntry *e = &g->tensors[n->outputs[o]];
        if (!e->is_weight || !e->tensor || !e->tensor->data) return 0;
    }
    return 1;
}
static int count_folded_feeds(const FeGraph *g) {
    int c = 0;
    for (int i = 0; i < g->n_nodes; i++) c += is_folded_feed(g, i);
    return c;
}
static int find_tensor(const FeGraph *g, const char *name) {
    for (int t = 0; t < g->n_tensors; t++)
        if (!strcmp(g->tensors[t].name, name)) return t;
    return -1;
}
static int find_node(const FeGraph *g, const char *name) {
    for (int i = 0; i < g->n_nodes; i++)
        if (!strcmp(g->nodes[i].name, name)) return i;
    return -1;
}
/* Node `node` reads tensor `name`, which is a weight holding `want`. */
static int reads_weight(const FeGraph *g, const char *node, const char *name, const float *want, int n) {
    const int i = find_node(g, node), t = find_tensor(g, name);
    if (i < 0 || t < 0) return 0;
    int found = 0;
    for (int k = 0; k < g->nodes[i].n_inputs; k++) found |= g->nodes[i].inputs[k] == t;
    const FeTensorEntry *e = &g->tensors[t];
    if (!found || !e->is_weight || !e->tensor || !e->tensor->data) return 0;
    return memcmp(e->tensor->data, want, (size_t)n * 4) == 0;
}
/* No node is produced twice, every index in range, validate passes. */
static int consistent(FeGraph *g) {
    int produced[FE_MAX_TENSORS] = {0};
    for (int i = 0; i < g->n_nodes; i++) {
        const FeNode *n = &g->nodes[i];
        for (int k = 0; k < n->n_inputs; k++)
            if (n->inputs[k] < 0 || n->inputs[k] >= g->n_tensors) return 0;
        for (int o = 0; o < n->n_outputs; o++) {
            if (n->outputs[o] < 0 || n->outputs[o] >= g->n_tensors) return 0;
            if (produced[n->outputs[o]]++) return 0;
            if (g->tensors[n->outputs[o]].is_weight && n->op != FE_OP_INPUT) return 0;
        }
    }
    if (fe_graph_topo_sort(g) != FE_OK) return 0;
    return fe_graph_validate(g) == FE_OK;
}

/* ---- building and running ------------------------------------------------ */

static FeArena g_wa;

static int add_t(FeGraph *g, const char *name, int weight, const float *data) {
    const int s14[] = {1, 4};
    const int t = fe_graph_add_tensor(g, name, DTYPE_FLOAT32, 2, s14, weight);
    if (weight) {
        g->tensors[t].tensor = fe_arena_alloc_tensor(&g_wa, DTYPE_FLOAT32, 2, s14);
        if (!g->tensors[t].tensor) { printf("weight arena exhausted\n"); exit(2); }
        memcpy(g->tensors[t].tensor->data, data, 16);
    }
    return t;
}
static void node1(FeGraph *g, const char *name, FeOpType op, int a, int y) {
    const int in[] = {a}, out[] = {y};
    fe_graph_add_node(g, name, op, in, 1, out, 1);
}
static void node2(FeGraph *g, const char *name, FeOpType op, int a, int b, int y) {
    const int in[] = {a, b}, out[] = {y};
    fe_graph_add_node(g, name, op, in, 2, out, 1);
}

/* Host engine on `g`, input X; returns the status and fills y. */
static FeStatus engine_run(FeGraph *g, float y[4]) {
    static FeRuntime rt;
    memset(&rt, 0, sizeof rt);
    const int s14[] = {1, 4};
    FeTensor *x = fe_tensor_alloc(DTYPE_FLOAT32, 2, s14), *o = fe_tensor_alloc(DTYPE_FLOAT32, 2, s14);
    if (!x || !o) exit(2);
    memcpy(x->data, X, 16);
    for (int i = 0; i < 4; i++) ((float *)o->data)[i] = NAN;
    FeStatus s = fe_runtime_init(&rt, g, g_rbuf, sizeof g_rbuf, g_abuf, sizeof g_abuf);
    if (s == FE_OK) s = fe_runtime_run(&rt, x, o);
    memcpy(y, o->data, 16);
    fe_tensor_free(x);
    fe_tensor_free(o);
    return s;
}

/* ferrite_compile's steps after fe_onnx_load: find input/output, plan with
 * the default options, verify, save. Returns the save status; *n = bytes. */
static FeStatus compile_to_mem(FeGraph *g, size_t *n) {
    static FePlan plan;
    static FePlanWorkspace ws;
    FePlanOptions popt;
    fe_plan_options_default(&popt);
    *n = 0;
    const int in = fe_graph_find_input(g), out = fe_graph_find_output(g);
    if (in < 0 || out < 0) return FE_ERR_SHAPE;
    FeStatus s = fe_plan_memory_ws(g, &plan, &popt, &ws);
    if (s == FE_OK) s = fe_plan_verify(g, &plan);
    if (s != FE_OK) return s;
    FILE *f = tmpfile();
    if (!f) { printf("tmpfile failed\n"); exit(2); }
    s = fe_model_save(f, g, &plan, in, out);
    const long len = ftell(f);
    rewind(f);
    if (len > 0 && (size_t)len <= sizeof g_femd && fread(g_femd, 1, (size_t)len, f) == (size_t)len)
        *n = (size_t)len;
    fclose(f);
    return s;
}

/* Load the artifact and run it; returns the load or run status. */
static FeStatus load_run(size_t n, float y[4]) {
    FeArena wa, aa;
    fe_arena_init(&wa, g_rbuf, sizeof g_rbuf);
    fe_arena_init(&aa, g_abuf, sizeof g_abuf);
    FeStatus s = fe_model_load_mem(g_femd, n, &wa, &g_m);
    if (s != FE_OK) return s;
    const int s14[] = {1, 4};
    FeTensor *x = fe_tensor_alloc(DTYPE_FLOAT32, 2, s14), *o = fe_tensor_alloc(DTYPE_FLOAT32, 2, s14);
    if (!x || !o) exit(2);
    memcpy(x->data, X, 16);
    for (int i = 0; i < 4; i++) ((float *)o->data)[i] = NAN;
    s = fe_model_run(&g_m, &wa, &aa, x, o);
    memcpy(y, o->data, 16);
    fe_tensor_free(x);
    fe_tensor_free(o);
    return s;
}

static int eq4(const float *a, const float *b) { return memcmp(a, b, 16) == 0; }
static float relu(float v) { return v > 0 ? v : 0; }

/* ---- 1. the original ONNX reproducer through the real importer ---------- */

static void case_onnx(void) {
    FILE *f = fopen(ONNX_PATH, "wb");
    CHECK(f && fwrite(ONNX_FOLD, 1, sizeof ONNX_FOLD, f) == sizeof ONNX_FOLD, "write %s", ONNX_PATH);
    if (f) fclose(f);
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    const FeStatus sl = fe_onnx_load(&g_g, &g_wa, ONNX_PATH);   /* runs fe_optimize */
    remove(ONNX_PATH);
    CHECK(sl == FE_OK, "fe_onnx_load %d", (int)sl);
    if (sl != FE_OK) return;
    const float c[4] = {relu(W[0]), relu(W[1]), relu(W[2]), relu(W[3])};
    float want[4];
    for (int i = 0; i < 4; i++) want[i] = X[i] + c[i];

    CHECK(count_folded_feeds(&g_g) == 0, "folded feed survived optimization (%d)", count_folded_feeds(&g_g));
    CHECK(g_g.n_nodes == 1 && g_g.nodes[0].op == FE_OP_ADD, "optimized graph: %d nodes, node0 op %d", g_g.n_nodes,
          (int)g_g.nodes[0].op);
    CHECK(g_g.n_tensors == 3, "optimized graph keeps x, c, y (got %d tensors)", g_g.n_tensors);
    CHECK(reads_weight(&g_g, "add", "c", c, 4), "add no longer reads the folded weight c = Relu(W)");
    CHECK(find_tensor(&g_g, "W") < 0, "the unfolded W was not reclaimed");
    const int in = fe_graph_find_input(&g_g);
    CHECK(in >= 0 && !strcmp(g_g.tensors[in].name, "x") && !g_g.tensors[in].is_weight,
          "fe_graph_find_input -> %s, want the activation x", in >= 0 ? g_g.tensors[in].name : "-");
    CHECK(consistent(&g_g), "optimized graph inconsistent");

    float yh[4], ya[4];
    FeStatus s = engine_run(&g_g, yh);
    CHECK(s == FE_OK && eq4(yh, want), "host engine %d y=[%g %g %g %g] want [%g %g %g %g]", (int)s, yh[0], yh[1],
          yh[2], yh[3], want[0], want[1], want[2], want[3]);
    size_t n;
    s = compile_to_mem(&g_g, &n);
    CHECK(s == FE_OK && n > 0, "compile/save %d", (int)s);
    s = load_run(n, ya);
    CHECK(s == FE_OK && eq4(ya, want), "artifact load/run %d y=[%g %g %g %g]", (int)s, ya[0], ya[1], ya[2], ya[3]);
    CHECK(g_m.n_steps == 1 && g_m.graph.n_nodes == 1, "artifact has %d nodes", g_m.graph.n_nodes);
}

/* ---- 2. constant folding, then dead elimination (hand-built, ONNX style) --- */

/* ONNX-style graph (no FE_OP_INPUT node): c = Relu(W); y = Add(x, c). */
static void build_fold(FeGraph *g) {
    fe_graph_init(g);
    const int tw = add_t(g, "W", 1, W), tc = add_t(g, "c", 0, NULL);
    const int tx = add_t(g, "x", 0, NULL), ty = add_t(g, "y", 0, NULL);
    node1(g, "relu", FE_OP_RELU, tw, tc);
    node2(g, "add", FE_OP_ADD, tx, tc, ty);
}

static void case_fold(void) {
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    build_fold(&g_g);
    const float c[4] = {relu(W[0]), relu(W[1]), relu(W[2]), relu(W[3])};
    CHECK(fe_graph_topo_sort(&g_g) == FE_OK && fe_pass_fold_constants(&g_g, &g_wa) == FE_OK, "fold");
    const int r = find_node(&g_g, "relu");
    CHECK(r >= 0 && is_folded_feed(&g_g, r), "fold did not produce the folded feed (test setup)");
    CHECK(reads_weight(&g_g, "add", "c", c, 4), "after fold: add does not read c as a weight");
    CHECK(fe_pass_dead_elim(&g_g) == FE_OK, "dead_elim");
    CHECK(count_folded_feeds(&g_g) == 0 && find_node(&g_g, "relu") < 0, "folded feed kept by dead_elim");
    CHECK(g_g.n_nodes == 1 && g_g.n_tensors == 3, "after dead_elim %d nodes %d tensors (want 1, 3)", g_g.n_nodes,
          g_g.n_tensors);
    CHECK(reads_weight(&g_g, "add", "c", c, 4), "after dead_elim: add does not read c");
    CHECK(consistent(&g_g), "inconsistent after dead_elim");
}

/* ---- 3. one folded weight, several consumers ----------------------------- */

static void case_multi(void) {
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    /* c = Relu(W); h = x + c; p = h * c; y = p - c  (three readers of c) */
    FeGraph *g = &g_g;
    fe_graph_init(g);
    const int tw = add_t(g, "W", 1, W), tc = add_t(g, "c", 0, NULL), tx = add_t(g, "x", 0, NULL);
    const int th = add_t(g, "h", 0, NULL), tp = add_t(g, "p", 0, NULL), ty = add_t(g, "y", 0, NULL);
    node1(g, "relu", FE_OP_RELU, tw, tc);
    node2(g, "add", FE_OP_ADD, tx, tc, th);
    node2(g, "mul", FE_OP_MUL, th, tc, tp);
    node2(g, "sub", FE_OP_SUB, tp, tc, ty);
    memcpy(&g_ref, g, sizeof *g);   /* unoptimized copy (shares weight data) */
    const float c[4] = {relu(W[0]), relu(W[1]), relu(W[2]), relu(W[3])};
    float want[4], y0[4], y1[4], ya[4];
    for (int i = 0; i < 4; i++) want[i] = (X[i] + c[i]) * c[i] - c[i];

    FeStatus s = engine_run(&g_ref, y0);
    CHECK(s == FE_OK && eq4(y0, want), "unoptimized %d y=[%g %g %g %g]", (int)s, y0[0], y0[1], y0[2], y0[3]);
    CHECK(fe_optimize(g, &g_wa) == FE_OK, "fe_optimize");
    CHECK(count_folded_feeds(g) == 0 && g->n_nodes == 3, "after optimize: %d folded feeds, %d nodes",
          count_folded_feeds(g), g->n_nodes);
    CHECK(reads_weight(g, "add", "c", c, 4) && reads_weight(g, "mul", "c", c, 4) && reads_weight(g, "sub", "c", c, 4),
          "a consumer lost its reference to the folded weight c");
    CHECK(consistent(g), "inconsistent");
    s = engine_run(g, y1);
    CHECK(s == FE_OK && eq4(y1, want), "optimized %d y=[%g %g %g %g]", (int)s, y1[0], y1[1], y1[2], y1[3]);
    size_t n;
    s = compile_to_mem(g, &n);
    CHECK(s == FE_OK, "save %d", (int)s);
    s = load_run(n, ya);
    CHECK(s == FE_OK && eq4(ya, want), "artifact %d y=[%g %g %g %g]", (int)s, ya[0], ya[1], ya[2], ya[3]);
}

/* ---- 4. negative control: genuine graph-input feeds are preserved -------- */

static void case_legit(void) {
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    /* Explicit input feed for x; y = Relu(x) * V. No constants to fold. */
    FeGraph *g = &g_g;
    fe_graph_init(g);
    const int tx = add_t(g, "x", 0, NULL), tr = add_t(g, "r", 0, NULL);
    const int tv = add_t(g, "V", 1, V), ty = add_t(g, "y", 0, NULL);
    fe_graph_add_node(g, "input", FE_OP_INPUT, NULL, 0, &tx, 1);
    node1(g, "relu", FE_OP_RELU, tx, tr);
    node2(g, "mul", FE_OP_MUL, tr, tv, ty);
    float want[4], y0[4], y1[4];
    for (int i = 0; i < 4; i++) want[i] = relu(X[i]) * V[i];
    FeStatus s = engine_run(g, y0);
    CHECK(s == FE_OK && eq4(y0, want), "before %d", (int)s);

    CHECK(fe_pass_dead_elim(g) == FE_OK, "dead_elim");
    int k = find_node(g, "input");
    CHECK(k >= 0 && g->nodes[k].op == FE_OP_INPUT && g->n_nodes == 3, "dead_elim removed the input feed");
    CHECK(fe_optimize(g, &g_wa) == FE_OK, "fe_optimize");
    k = find_node(g, "input");
    CHECK(k >= 0 && g->n_nodes == 3, "fe_optimize removed the input feed (%d nodes)", g->n_nodes);
    const int in = fe_graph_find_input(g);
    CHECK(in >= 0 && !strcmp(g->tensors[in].name, "x"), "find_input -> %s", in >= 0 ? g->tensors[in].name : "-");
    CHECK(k >= 0 && g->nodes[k].outputs[0] == in, "input feed no longer produces x");
    s = engine_run(g, y1);
    CHECK(s == FE_OK && eq4(y1, want), "after %d y=[%g %g %g %g]", (int)s, y1[0], y1[1], y1[2], y1[3]);

    /* A zero-input feed whose output is a weight WITHOUT data is not a
     * folded constant either: kept while read. */
    fe_graph_init(g);
    const int s14[] = {1, 4};
    const int tq = fe_graph_add_tensor(g, "q", DTYPE_FLOAT32, 2, s14, 1);   /* weight, no tensor */
    const int tz = add_t(g, "z", 0, NULL);
    fe_graph_add_node(g, "feed", FE_OP_INPUT, NULL, 0, &tq, 1);
    node1(g, "relu", FE_OP_RELU, tq, tz);
    CHECK(fe_pass_dead_elim(g) == FE_OK && find_node(g, "feed") >= 0, "feed of an unbound weight removed");
}

/* ---- 5. mixed: explicit input feed plus a folded constant ---------------- */

static void build_mixed(FeGraph *g) {
    fe_graph_init(g);
    /* Constant subgraph FIRST in node order, so before the fix the folded
     * feed was the first FE_OP_INPUT and fe_graph_find_input returned it. */
    const int tw = add_t(g, "W", 1, W), tv = add_t(g, "V", 1, V);
    const int tc = add_t(g, "c", 0, NULL), td = add_t(g, "d", 0, NULL), tx = add_t(g, "x", 0, NULL);
    const int th = add_t(g, "h", 0, NULL), ty = add_t(g, "y", 0, NULL);
    node1(g, "relu_w", FE_OP_RELU, tw, tc);            /* c = Relu(W)   */
    node2(g, "mul_cv", FE_OP_MUL, tc, tv, td);         /* d = c * V     */
    fe_graph_add_node(g, "input", FE_OP_INPUT, NULL, 0, &tx, 1);
    node2(g, "add", FE_OP_ADD, tx, td, th);            /* h = x + d     */
    node2(g, "mul", FE_OP_MUL, th, tc, ty);            /* y = h * c     */
}

static void case_mixed(void) {
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    build_mixed(&g_g);
    float c[4], d[4], want[4], y0[4], y1[4];
    for (int i = 0; i < 4; i++) {
        c[i] = relu(W[i]);
        d[i] = c[i] * V[i];
        want[i] = (X[i] + d[i]) * c[i];
    }
    FeStatus s = engine_run(&g_g, y0);
    CHECK(s == FE_OK && eq4(y0, want), "unoptimized %d y=[%g %g %g %g]", (int)s, y0[0], y0[1], y0[2], y0[3]);
    CHECK(fe_optimize(&g_g, &g_wa) == FE_OK, "fe_optimize");
    CHECK(count_folded_feeds(&g_g) == 0, "folded feeds remain: %d", count_folded_feeds(&g_g));
    CHECK(g_g.n_nodes == 3 && find_node(&g_g, "input") >= 0, "want input, add, mul (got %d nodes)", g_g.n_nodes);
    CHECK(reads_weight(&g_g, "add", "d", d, 4) && reads_weight(&g_g, "mul", "c", c, 4),
          "consumers lost the folded weights");
    const int in = fe_graph_find_input(&g_g);
    CHECK(in >= 0 && !strcmp(g_g.tensors[in].name, "x"), "find_input -> %s, want x",
          in >= 0 ? g_g.tensors[in].name : "-");
    CHECK(consistent(&g_g), "inconsistent");
    s = engine_run(&g_g, y1);
    CHECK(s == FE_OK && eq4(y1, want), "optimized %d y=[%g %g %g %g]", (int)s, y1[0], y1[1], y1[2], y1[3]);
}

/* ---- 6. repeated optimization is idempotent ------------------------------ */

static void case_repeat(void) {
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    build_mixed(&g_g);
    CHECK(fe_optimize(&g_g, &g_wa) == FE_OK, "optimize 1");
    static FeGraph once;
    memcpy(&once, &g_g, sizeof once);
    const size_t used = g_wa.offset;
    float y1[4], y2[4];
    CHECK(engine_run(&g_g, y1) == FE_OK, "run 1");
    for (int r = 0; r < 3; r++) {
        CHECK(fe_optimize(&g_g, &g_wa) == FE_OK, "optimize %d", r + 2);
        CHECK(g_g.n_nodes == once.n_nodes && g_g.n_tensors == once.n_tensors, "optimize %d changed counts", r + 2);
        CHECK(memcmp(g_g.nodes, once.nodes, sizeof(FeNode) * (size_t)once.n_nodes) == 0, "optimize %d changed nodes",
              r + 2);
        /* Weight bindings must be untouched; activation bindings are the
         * engine's (engine_run rebinds them every run), not the optimizer's. */
        int same = 1;
        for (int t = 0; t < once.n_tensors; t++)
            same &= !strcmp(g_g.tensors[t].name, once.tensors[t].name) &&
                    g_g.tensors[t].is_weight == once.tensors[t].is_weight &&
                    (!once.tensors[t].is_weight || g_g.tensors[t].tensor == once.tensors[t].tensor);
        CHECK(same, "optimize %d changed tensors", r + 2);
        CHECK(g_wa.offset == used, "optimize %d allocated weight memory", r + 2);
        CHECK(engine_run(&g_g, y2) == FE_OK && eq4(y1, y2), "optimize %d changed the output", r + 2);
    }
}

/* ---- 7. save and reload of optimized models ------------------------------ */

static void case_save(void) {
    /* ONNX-style graph (no explicit feed; NEW-5 leaves explicit-feed
     * artifacts unloadable, so those are not reloaded here). */
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    build_fold(&g_g);
    memcpy(&g_ref, &g_g, sizeof g_g);
    float want[4], y0[4], y1[4], ya[4], yb[4];
    for (int i = 0; i < 4; i++) want[i] = X[i] + relu(W[i]);
    CHECK(engine_run(&g_ref, y0) == FE_OK && eq4(y0, want), "unoptimized");
    CHECK(fe_optimize(&g_g, &g_wa) == FE_OK, "optimize");
    CHECK(engine_run(&g_g, y1) == FE_OK && eq4(y1, want), "optimized");
    size_t n;
    FeStatus s = compile_to_mem(&g_g, &n);
    CHECK(s == FE_OK && n > 0, "save %d", (int)s);
    s = load_run(n, ya);
    CHECK(s == FE_OK && eq4(ya, want), "load/run %d y=[%g %g %g %g]", (int)s, ya[0], ya[1], ya[2], ya[3]);
    int folded = 0;
    for (int i = 0; i < g_m.graph.n_nodes; i++) folded += is_folded_feed(&g_m.graph, i);
    CHECK(s == FE_OK && folded == 0 && g_m.graph.n_nodes == 1, "loaded model has %d nodes", g_m.graph.n_nodes);
    /* Twice more from the same artifact: identical. */
    s = load_run(n, yb);
    CHECK(s == FE_OK && eq4(ya, yb), "second load/run differs");
}

/* ---- writer safeguard ----------------------------------------------------- */

static FeStatus save_raw(FeGraph *g, int in, int out, long *len) {
    static FePlan plan;
    static FePlanWorkspace ws;
    FePlanOptions popt;
    fe_plan_options_default(&popt);
    FeStatus s = fe_plan_memory_ws(g, &plan, &popt, &ws);
    if (s != FE_OK) { *len = -1; return s; }
    FILE *f = tmpfile();
    if (!f) exit(2);
    s = fe_model_save(f, g, &plan, in, out);
    *len = ftell(f);
    fclose(f);
    return s;
}

static void case_writer(void) {
    long len;
    /* (a) Folded feed reaching the writer (fold run, dead_elim not run):
     * refused before any byte is written. */
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    build_fold(&g_g);
    CHECK(fe_graph_topo_sort(&g_g) == FE_OK && fe_pass_fold_constants(&g_g, &g_wa) == FE_OK, "fold");
    CHECK(fe_graph_topo_sort(&g_g) == FE_OK, "topo");
    FeStatus s = save_raw(&g_g, find_tensor(&g_g, "x"), find_tensor(&g_g, "y"), &len);
    CHECK(s == FE_ERR_SHAPE && len == 0, "folded feed: save %d, %ld bytes written", (int)s, len);

    /* (b) A weight as the graph input: refused, nothing written. */
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    build_fold(&g_g);
    CHECK(fe_optimize(&g_g, &g_wa) == FE_OK, "optimize");
    s = save_raw(&g_g, find_tensor(&g_g, "c"), find_tensor(&g_g, "y"), &len);
    CHECK(s == FE_ERR_SHAPE && len == 0, "weight input: save %d, %ld bytes written", (int)s, len);
    s = save_raw(&g_g, find_tensor(&g_g, "x"), find_tensor(&g_g, "y"), &len);
    CHECK(s == FE_OK && len > 0, "the same graph with input x: save %d", (int)s);

    /* (c) Negative control: an explicit graph-input feed is still written,
     * exactly as before NEW-2 (its load-time refusal is NEW-5, unchanged). */
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    build_mixed(&g_g);
    CHECK(fe_optimize(&g_g, &g_wa) == FE_OK, "optimize mixed");
    s = save_raw(&g_g, fe_graph_find_input(&g_g), fe_graph_find_output(&g_g), &len);
    CHECK(s == FE_OK && len > 0, "explicit input feed: save %d (%ld bytes), want FE_OK as before", (int)s, len);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *grp = argc > 1 ? argv[1] : "all";
    const int all = !strcmp(grp, "all");
    if (all || !strcmp(grp, "onnx"))   case_onnx();
    if (all || !strcmp(grp, "fold"))   case_fold();
    if (all || !strcmp(grp, "multi"))  case_multi();
    if (all || !strcmp(grp, "legit"))  case_legit();
    if (all || !strcmp(grp, "mixed"))  case_mixed();
    if (all || !strcmp(grp, "repeat")) case_repeat();
    if (all || !strcmp(grp, "save"))   case_save();
    if (all || !strcmp(grp, "writer")) case_writer();
    if (g_cases == 0) { printf("FAIL: unknown group '%s'\n", grp); return 1; }
    printf("%s test_new2_fold %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
