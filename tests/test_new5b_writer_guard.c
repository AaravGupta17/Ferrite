/*
 * tests/test_new5b_writer_guard.c — NEW-5B: fe_model_save refuses an
 * FE_OP_INPUT node with no inputs and no outputs, before writing anything.
 *
 * The defect: NEW-5's writer check skipped zero-input FE_OP_INPUT nodes with
 * fewer than one output, so such a node was serialized (op 0, ni 0, no 0)
 * and fe_model_save returned FE_OK; femd_parse refuses it (no != 1 for a
 * feed), so "save succeeded" no longer implied "load succeeds". The fix:
 * the writer refuses it with FE_ERR_SHAPE, the loader's code, before byte 0.
 *
 * Everything goes through the public graph API, fe_plan_memory_ws (v2) and
 * fe_plan_options_v1 (v1), fe_model_save, fe_model_load and
 * fe_model_load_mem. Each save goes into a file pre-filled with sentinel
 * bytes and positioned mid-file, so a refusal can be checked to leave the
 * destination's bytes, size and position unchanged.
 *
 *   test_new5b_writer_guard [group]   groups: zero_output valid legacy
 *       new2 nofeed load_atomic (default: all)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../optim/optim.h"
#include "../planner/memory_planner.h"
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

static unsigned char g_wbuf[1 << 15] __attribute__((aligned(64)));
static unsigned char g_lbuf[1 << 15] __attribute__((aligned(64)));
static unsigned char g_abuf[1 << 15] __attribute__((aligned(64)));
static unsigned char g_femd[1 << 13] __attribute__((aligned(64)));
static FeGraph g_g;
static FeModel g_m;
static const FeModel g_zero_model;
static FeArena g_wa;
static FePlan g_plan;
static FePlanWorkspace g_ws;

#define SENT_LEN 512
#define SENT_AT 37   /* the save starts mid-file */
static unsigned char g_sent[SENT_LEN];

/* ---- graph building -------------------------------------------------------- */

static int tensor(const char *name, const float *wdata) {
    const int s4[] = {4};
    const int t = fe_graph_add_tensor(&g_g, name, DTYPE_FLOAT32, 1, s4, wdata != NULL);
    if (wdata) {
        g_g.tensors[t].tensor = fe_arena_alloc_tensor(&g_wa, DTYPE_FLOAT32, 1, s4);
        if (!g_g.tensors[t].tensor) { printf("weight arena exhausted\n"); exit(2); }
        memcpy(g_g.tensors[t].tensor->data, wdata, 16);
    }
    return t;
}
static void feed(int t) { fe_graph_add_node(&g_g, "input", FE_OP_INPUT, NULL, 0, &t, 1); }
static void feed_no_output(void) { fe_graph_add_node(&g_g, "input0", FE_OP_INPUT, NULL, 0, NULL, 0); }
static void node1(FeOpType op, int a, int y) { fe_graph_add_node(&g_g, "n1", op, &a, 1, &y, 1); }
static void node2(FeOpType op, int a, int b, int y) {
    const int in[] = {a, b};
    fe_graph_add_node(&g_g, "n2", op, in, 2, &y, 1);
}
static void fresh(void) {
    fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
    fe_graph_init(&g_g);
}

/* ---- save into a sentinel-filled destination -------------------------------- */

typedef struct {
    FeStatus status;   /* fe_model_save's result, or the plan's if that failed */
    int planned;       /* the plan succeeded and fe_model_save was called */
    size_t n;          /* bytes written (ftell after - before) */
    int dest_same;     /* file bytes, size and position all as before */
} Save;

static Save save(int v1, int in, int out) {
    Save r = {FE_OK, 0, 0, 0};
    FePlanOptions o;
    if (v1) fe_plan_options_v1(&o); else fe_plan_options_default(&o);
    FeStatus s = fe_graph_topo_sort(&g_g);
    if (s == FE_OK) s = fe_plan_memory_ws(&g_g, &g_plan, &o, &g_ws);
    if (s == FE_OK) s = fe_plan_verify(&g_g, &g_plan);
    if (s != FE_OK) { r.status = s; return r; }
    r.planned = 1;
    FILE *f = tmpfile();
    if (!f || fwrite(g_sent, 1, SENT_LEN, f) != SENT_LEN || fseek(f, SENT_AT, SEEK_SET) != 0) exit(2);
    r.status = fe_model_save(f, &g_g, &g_plan, in, out);
    const long at = ftell(f);
    r.n = at > SENT_AT ? (size_t)(at - SENT_AT) : 0;
    if (fflush(f) != 0 || fseek(f, 0, SEEK_END) != 0) exit(2);
    const long size = ftell(f);
    rewind(f);
    static unsigned char back[SENT_LEN + sizeof g_femd];
    const size_t got = fread(back, 1, sizeof back, f);
    r.dest_same = at == SENT_AT && size == SENT_LEN && got == SENT_LEN && !memcmp(back, g_sent, SENT_LEN);
    if (r.n > 0 && r.n <= sizeof g_femd && got >= SENT_AT + r.n) memcpy(g_femd, back + SENT_AT, r.n);
    fclose(f);
    return r;
}

static FeStatus load(size_t n, int via_file, FeArena *wa) {
    fe_arena_init(wa, g_lbuf, sizeof g_lbuf);
    if (!via_file) return fe_model_load_mem(g_femd, n, wa, &g_m);
    FILE *f = tmpfile();
    if (!f || fwrite(g_femd, 1, n, f) != n) exit(2);
    rewind(f);
    const FeStatus s = fe_model_load(f, wa, &g_m);
    fclose(f);
    return s;
}

static FeStatus model_run(FeArena *wa, const float *xv, float *yv, int ndim) {
    const int s4[] = {4}, s14[] = {1, 4};
    FeTensor *x = fe_tensor_alloc(DTYPE_FLOAT32, ndim, ndim == 1 ? s4 : s14);
    FeTensor *y = fe_tensor_alloc(DTYPE_FLOAT32, ndim, ndim == 1 ? s4 : s14);
    if (!x || !y) exit(2);
    memcpy(x->data, xv, 16);
    memset(y->data, 0xA5, 16);
    FeArena aa;
    fe_arena_init(&aa, g_abuf, sizeof g_abuf);
    const FeStatus s = fe_model_run(&g_m, wa, &aa, x, y);
    memcpy(yv, y->data, 16);
    fe_tensor_free(x);
    fe_tensor_free(y);
    return s;
}

/* A refused save: status `want`, nothing written, destination unchanged. */
static void expect_refused(int in, int out, FeStatus want, const char *what) {
    for (int v1 = 0; v1 < 2; v1++) {
        const Save r = save(v1, in, out);
        CHECK(r.planned, "%s v%d: plan failed (%d), save not reached", what, v1 ? 1 : 2, (int)r.status);
        CHECK(r.planned && r.status == want, "%s v%d: save %d, want %d", what, v1 ? 1 : 2, (int)r.status, (int)want);
        CHECK(r.planned && r.n == 0 && r.dest_same, "%s v%d: %zu bytes written, destination %s", what, v1 ? 1 : 2,
              r.n, r.dest_same ? "unchanged" : "CHANGED");
    }
}

/* A saved graph loads through both paths and runs: y = want(x). */
static void expect_roundtrip(int in, int out, const float *xv, const float *want, const char *what) {
    for (int v1 = 0; v1 < 2; v1++) {
        const Save r = save(v1, in, out);
        CHECK(r.planned && r.status == FE_OK && r.n > 0, "%s v%d: save %d, %zu bytes", what, v1 ? 1 : 2,
              (int)r.status, r.n);
        if (!r.planned || r.status != FE_OK) continue;
        /* the sentinel before the artifact is untouched */
        for (int via_file = 0; via_file < 2; via_file++) {
            FeArena wa;
            FeStatus s = load(r.n, via_file, &wa);
            CHECK(s == FE_OK, "%s v%d %s: load %d", what, v1 ? 1 : 2, via_file ? "file" : "mem", (int)s);
            if (s != FE_OK) continue;
            float y[4];
            s = model_run(&wa, xv, y, 1);
            CHECK(s == FE_OK && !memcmp(y, want, 16), "%s v%d %s: run %d", what, v1 ? 1 : 2,
                  via_file ? "file" : "mem", (int)s);
        }
    }
}

static const float XV[4] = {-1.5f, 2.0f, -0.25f, 7.0f};
static const float RELU_X[4] = {0.0f, 2.0f, 0.0f, 7.0f};

/* ---- 1, 2. zero-output FE_OP_INPUT refused, destination unchanged ----------- */
static void case_zero_output(void) {
    int x, y;
    /* (a) the graph's only FE_OP_INPUT node has no output */
    fresh(); x = tensor("x", NULL); y = tensor("y", NULL); feed_no_output(); node1(FE_OP_RELU, x, y);
    expect_refused(x, y, FE_ERR_SHAPE, "only feed, no output");
    /* (b) a valid feed of x plus a zero-output one, added after */
    fresh(); x = tensor("x", NULL); y = tensor("y", NULL); feed(x); node1(FE_OP_RELU, x, y); feed_no_output();
    expect_refused(x, y, FE_ERR_SHAPE, "valid feed + zero-output feed after");
    /* (c) ... added before */
    fresh(); x = tensor("x", NULL); y = tensor("y", NULL); feed_no_output(); feed(x); node1(FE_OP_RELU, x, y);
    expect_refused(x, y, FE_ERR_SHAPE, "zero-output feed before a valid feed");
    /* (d) two zero-output feeds */
    fresh(); x = tensor("x", NULL); y = tensor("y", NULL); feed_no_output(); feed_no_output(); node1(FE_OP_RELU, x, y);
    expect_refused(x, y, FE_ERR_SHAPE, "two zero-output feeds");
    /* (e) in a larger graph with weights: x -> ADD(W) -> RELU -> y */
    {
        const float wv[4] = {0.5f, -1.0f, 2.0f, -3.0f};
        fresh();
        const int w = tensor("W", wv), h = tensor("h", NULL);
        x = tensor("x", NULL); y = tensor("y", NULL);
        feed(x); node2(FE_OP_ADD, x, w, h); feed_no_output(); node1(FE_OP_RELU, h, y);
        expect_refused(x, y, FE_ERR_SHAPE, "zero-output feed in a weighted graph");
        /* and without it the same graph round-trips (control) */
        fresh();
        const int w2 = tensor("W", wv), h2 = tensor("h", NULL);
        x = tensor("x", NULL); y = tensor("y", NULL);
        feed(x); node2(FE_OP_ADD, x, w2, h2); node1(FE_OP_RELU, h2, y);
        float want[4];
        for (int i = 0; i < 4; i++) { const float v = XV[i] + wv[i]; want[i] = v > 0 ? v : 0; }
        expect_roundtrip(x, y, XV, want, "weighted graph, valid feed (control)");
    }
}

/* ---- 3, 7. valid explicit input and valid models still save and load ----- */
static void case_valid(void) {
    int x, y;
    fresh(); x = tensor("x", NULL); y = tensor("y", NULL); feed(x); node1(FE_OP_RELU, x, y);
    expect_roundtrip(x, y, XV, RELU_X, "valid explicit feed");
    /* the feed added last: topological order still puts it first */
    fresh(); x = tensor("x", NULL); y = tensor("y", NULL); node1(FE_OP_RELU, x, y); feed(x);
    expect_roundtrip(x, y, XV, RELU_X, "valid explicit feed added last");
    /* the input is also the output */
    fresh(); x = tensor("x", NULL); feed(x);
    expect_roundtrip(x, x, XV, XV, "feed is the graph output");
    /* the written bytes are deterministic, and the feed record is
     * op 0, ni 0, no 1, out = in_tidx */
    fresh(); x = tensor("x", NULL); y = tensor("y", NULL); feed(x); node1(FE_OP_RELU, x, y);
    const Save a = save(1, x, y);
    static unsigned char first[1 << 13];
    memcpy(first, g_femd, a.n);
    const Save b = save(1, x, y);
    CHECK(a.status == FE_OK && b.status == FE_OK && a.n == b.n && !memcmp(first, g_femd, a.n),
          "valid save not deterministic");
    const unsigned char rec[] = {0x00, 0x00, 0x01, (unsigned char)x, 0x00, 0x00, 0x00};
    int found = 0;
    for (size_t i = 0; i + sizeof rec <= a.n; i++) found |= !memcmp(g_femd + i, rec, sizeof rec);
    CHECK(found, "feed record not found in the artifact");
}

/* ---- 4. artifacts written before NEW-5B still load ------------------------- */

/* Embedded byte for byte from tests/test_new5_explicit_input.c (LEGACY_*):
 * repro/new2fix/postfix/fold_relu_add.femd (ferrite_compile, no feed, v2,
 * sha256 b3ca79f8...) and repro/new5fix/prefix/fold_artifact_B.femd (explicit
 * feed, v1, sha256 1e8085dd...). Both compute y = x + Relu([0.5 -1 2 -3]). */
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
    const float xv[4] = {1, 2, 3, 4}, want[4] = {1.5f, 2, 5, 4};
    for (int via_file = 0; via_file < 2; via_file++) {
        memcpy(g_femd, bytes, len);
        FeArena wa;
        FeStatus s = load(len, via_file, &wa);
        CHECK(s == FE_OK, "%s (%s): load %d", what, via_file ? "file" : "mem", (int)s);
        if (s != FE_OK) continue;
        float y[4];
        s = model_run(&wa, xv, y, ndim);
        CHECK(s == FE_OK && !memcmp(y, want, 16), "%s (%s): run %d", what, via_file ? "file" : "mem", (int)s);
    }
}

static void case_legacy(void) {
    legacy(LEGACY_ONNX, sizeof LEGACY_ONNX, 2, "pre-NEW-5 artifact without a feed");
    legacy(LEGACY_FEED, sizeof LEGACY_FEED, 1, "explicit-feed artifact (NEW-5 Day 2 reproducer)");
}

/* ---- 5, 6. NEW-2 safeguards still refuse, with the destination unchanged -- */
static void case_new2(void) {
    const float wv[4] = {0.5f, -1.0f, 2.0f, -3.0f};
    /* (5) a constant-folded feed reaches the writer (fold, no dead-elim) */
    fresh();
    const int w = tensor("W", wv), c = tensor("c", NULL), x = tensor("x", NULL), y = tensor("y", NULL);
    feed(x); node1(FE_OP_RELU, w, c); node2(FE_OP_ADD, x, c, y);
    CHECK(fe_graph_topo_sort(&g_g) == FE_OK && fe_pass_fold_constants(&g_g, &g_wa) == FE_OK, "fold");
    expect_refused(x, y, FE_ERR_SHAPE, "NEW-2: folded constant feed");
    /* (6) a weight named as the graph input (the folded c) */
    expect_refused(c, y, FE_ERR_SHAPE, "NEW-2: weight as graph input");
    /* after dead elimination the graph round-trips: y = x + relu(W) */
    CHECK(fe_pass_dead_elim(&g_g) == FE_OK, "dead_elim");
    int in = -1, out = -1;
    for (int t = 0; t < g_g.n_tensors; t++) {
        if (!strcmp(g_g.tensors[t].name, "x")) in = t;
        if (!strcmp(g_g.tensors[t].name, "y")) out = t;
    }
    float want[4];
    for (int i = 0; i < 4; i++) want[i] = XV[i] + (wv[i] > 0 ? wv[i] : 0);
    CHECK(in >= 0 && out >= 0, "dead_elim lost x or y");
    if (in >= 0 && out >= 0) expect_roundtrip(in, out, XV, want, "NEW-2: after dead elimination");
    /* the NEW-5 refusals are unchanged and also leave the destination alone */
    fresh();
    int x2 = tensor("x", NULL), y2 = tensor("y", NULL), z2 = tensor("z", NULL);
    feed(x2); feed(z2); node2(FE_OP_ADD, x2, z2, y2);
    expect_refused(x2, y2, FE_ERR_SHAPE, "NEW-5: second feed");
    fresh();
    x2 = tensor("x", NULL); y2 = tensor("y", NULL); z2 = tensor("z", NULL);
    { const int o2[] = {x2, z2}; fe_graph_add_node(&g_g, "feed2", FE_OP_INPUT, NULL, 0, o2, 2); }
    node2(FE_OP_ADD, x2, z2, y2);
    expect_refused(x2, y2, FE_ERR_SHAPE, "NEW-5: two-output feed");
    fresh();
    x2 = tensor("x", NULL); y2 = tensor("y", NULL); z2 = tensor("z", NULL);
    feed(x2); node2(FE_OP_ADD, x2, z2, y2);
    expect_refused(z2, y2, FE_ERR_SHAPE, "NEW-5: feed names a tensor other than in_tidx");
}

/* ---- 7. a model with no FE_OP_INPUT node (importer/compiler form) ----------- */
static void case_nofeed(void) {
    const float wv[4] = {1.0f, -2.0f, 0.5f, 3.0f};
    fresh();
    const int w = tensor("W", wv), x = tensor("x", NULL), h = tensor("h", NULL), y = tensor("y", NULL);
    node2(FE_OP_MUL, x, w, h); node1(FE_OP_RELU, h, y);
    float want[4];
    for (int i = 0; i < 4; i++) { const float v = XV[i] * wv[i]; want[i] = v > 0 ? v : 0; }
    expect_roundtrip(x, y, XV, want, "no feed node");
}

/* ---- 8. load failure atomicity on the artifact the old writer produced ---- */

/* fe_model_save's output before NEW-5B for case (a), v1 (harness
 * zero_output_probe.c, logs/new5bfix/probe_prefix.txt): FE_OK, 117 bytes.
 * Header 24 bytes, input shape 5, two 15-byte tensor entries: the node
 * records start at offset 59: 00 00 00 (FE_OP_INPUT, ni 0, no 0), then
 * RELU 04 01 01 [0] [1] at 62. */
static const unsigned char OLD_ZERO_OUTPUT[117] = {
    0x46, 0x45, 0x4d, 0x44, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
    0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

static void case_load_atomic(void) {
    for (int via_file = 0; via_file < 2; via_file++) {
        memcpy(g_femd, OLD_ZERO_OUTPUT, sizeof OLD_ZERO_OUTPUT);
        memset(&g_m, 0x5A, sizeof g_m);
        FeArena wa;
        const FeStatus s = load(sizeof OLD_ZERO_OUTPUT, via_file, &wa);
        CHECK(s == FE_ERR_SHAPE && wa.offset == 0 && wa.peak == 0 && !memcmp(&g_m, &g_zero_model, sizeof g_m),
              "old zero-output artifact (%s): load %d, arena %zu/%zu, model %s", via_file ? "file" : "mem", (int)s,
              wa.offset, wa.peak, memcmp(&g_m, &g_zero_model, sizeof g_m) ? "not zeroed" : "zeroed");
    }
    /* the same bytes with the feed's no = 1 and output x spliced in load */
    static unsigned char fixed[sizeof OLD_ZERO_OUTPUT + 4];
    memcpy(fixed, OLD_ZERO_OUTPUT, 61);
    fixed[61] = 0x01;                 /* no = 1 */
    memset(fixed + 62, 0, 4);         /* output: tensor 0 (x, in_tidx) */
    memcpy(fixed + 66, OLD_ZERO_OUTPUT + 62, sizeof OLD_ZERO_OUTPUT - 62);
    memcpy(g_femd, fixed, sizeof fixed);
    FeArena wa;
    FeStatus s = load(sizeof fixed, 0, &wa);
    CHECK(s == FE_OK, "control: same artifact with a one-output feed: load %d", (int)s);
    if (s == FE_OK) {
        float y[4];
        s = model_run(&wa, XV, y, 1);
        CHECK(s == FE_OK && !memcmp(y, RELU_X, 16), "control run %d", (int)s);
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    for (int i = 0; i < SENT_LEN; i++) g_sent[i] = (unsigned char)(0xC3 ^ (i * 29));
    static const struct { const char *name; void (*fn)(void); } groups[] = {
        {"zero_output", case_zero_output}, {"valid", case_valid}, {"legacy", case_legacy},
        {"new2", case_new2},               {"nofeed", case_nofeed}, {"load_atomic", case_load_atomic},
    };
    const char *only = argc > 1 ? argv[1] : "all";
    int ran = 0;
    for (size_t i = 0; i < sizeof groups / sizeof groups[0]; i++)
        if (!strcmp(only, "all") || !strcmp(only, groups[i].name)) {
            const int f0 = g_fail, c0 = g_cases;
            groups[i].fn();
            printf("group %-12s %d checks, %d failed\n", groups[i].name, g_cases - c0, g_fail - f0);
            ran++;
        }
    if (!ran) { printf("unknown group '%s'\n", only); return 2; }
    printf("%s test_new5b_writer_guard %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
