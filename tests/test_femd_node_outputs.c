/*
 * tests/test_femd_node_outputs.c — sprint day 2, N4: which tensors a node
 * in a FEMD artifact may write.
 *
 * The loader checked only that a node's output index was in range. A node
 * whose output was a weight loaded, and every run wrote into that weight:
 * into the caller's artifact buffer when fe_model_load_mem aliased it
 * (which the API promises never to write; on a device, flash), or into the
 * arena copy, changing the model for every later run. A node whose output
 * was the graph input wrote into the caller's input tensor (a v1 plan binds
 * it in place). Both are now refused at load (FE_ERR_SHAPE), before the plan
 * is read; weights as node inputs, any number of times, still load.
 *
 * Every artifact goes through the real loader (fe_model_load_mem). For a
 * refusal: the status, the model zeroed, the weight arena's offset and peak
 * restored, and the artifact buffer unchanged. For an artifact that loads
 * when it must not (the pre-fix behaviour) the test also runs it and reports
 * what the run wrote. For a valid artifact: it loads and runs, the output is
 * exact, and neither the artifact nor the caller's input changes.
 * Failures are counted; exit 1 if any.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../runtime/model_ser.h"

static int g_cases, g_fail;

static void verdict(const char *name, int ok, const char *why) {
    g_cases++;
    if (ok) printf("  ok   %-40s\n", name);
    else { g_fail++; printf("  FAIL %-40s %s\n", name, why); }
}

/* ---- builder: tensors are all float32 [4] ------------------------------- */

typedef struct { unsigned char b[1024]; size_t n; } Art;

static void put(Art *a, const void *p, size_t n) { memcpy(a->b + a->n, p, n); a->n += n; }
static void u8(Art *a, uint8_t v) { put(a, &v, 1); }
static void u32(Art *a, uint32_t v) {
    unsigned char x[4];
    for (int i = 0; i < 4; i++) x[i] = (unsigned char)(v >> (8 * i));
    put(a, x, 4);
}
static void u64(Art *a, uint64_t v) {
    unsigned char x[8];
    for (int i = 0; i < 8; i++) x[i] = (unsigned char)(v >> (8 * i));
    put(a, x, 8);
}

static const float W_DATA[4] = {0.5f, -1.0f, 2.0f, -3.0f};

/* out2 > 0: a second output (tensor 0, the graph input, is never one here). */
typedef struct { int op, ni, in[2], out, out2; } Node;

/*
 * Version-1 artifact: n_t tensors (is_w[i] marks weights, holding W_DATA),
 * tensor 0 the graph input, `out` the graph output, the given nodes, and
 * every non-weight tensor except the input planned at its own 16-byte slot.
 */
static void build(Art *a, int n_t, const int *is_w, int out, const Node *nodes, int n_nodes,
                  int version) {
    a->n = 0;
    put(a, "FEMD", 4);
    u32(a, (uint32_t)version);
    u32(a, (uint32_t)n_t); u32(a, (uint32_t)n_nodes);
    u32(a, 0); u32(a, (uint32_t)out);
    u8(a, 1); u32(a, 4);
    for (int t = 0; t < n_t; t++) {
        u8(a, (uint8_t)is_w[t]); u8(a, DTYPE_FLOAT32); u8(a, 1); u32(a, 4);
        u32(a, 0); u32(a, 0);
        if (is_w[t]) {
            u64(a, 16);
            if (version >= 2) u8(a, 0);            /* pad 0 */
            put(a, W_DATA, 16);
        }
    }
    for (int i = 0; i < n_nodes; i++) {
        u8(a, (uint8_t)nodes[i].op); u8(a, (uint8_t)nodes[i].ni); u8(a, nodes[i].out2 > 0 ? 2 : 1);
        for (int k = 0; k < nodes[i].ni; k++) u32(a, (uint32_t)nodes[i].in[k]);
        u32(a, (uint32_t)nodes[i].out);
        if (nodes[i].out2 > 0) u32(a, (uint32_t)nodes[i].out2);
    }
    int n_plan = 0;
    for (int t = 1; t < n_t; t++) if (!is_w[t]) n_plan++;
    u64(a, (uint64_t)16 * (uint64_t)(n_plan ? n_plan : 1));
    u32(a, (uint32_t)n_plan);
    for (int t = 1; t < n_t; t++)
        if (!is_w[t]) { u32(a, (uint32_t)t); u32(a, 0); u32(a, (uint32_t)(n_nodes - 1)); u32(a, 16); }
    for (int t = 0, k = 0; t < n_t; t++) {
        if (t == 0 || is_w[t]) u64(a, UINT64_MAX);
        else u64(a, (uint64_t)16 * (uint64_t)k++);
    }
    if (version >= 2) { u8(a, 0); u32(a, 0); }    /* input not planned, no ws */
}

/* ---- run helpers ------------------------------------------------------------ */

static unsigned char g_art[1024] __attribute__((aligned(64)));
static unsigned char g_wbuf[4096] __attribute__((aligned(64)));
static unsigned char g_abuf[4096] __attribute__((aligned(64)));
static FeModel g_m;
static const FeModel g_zero;

static const float X[4] = {-2.0f, 1.0f, -0.5f, 3.0f};

/* Run once; returns status, fills y. Reports artifact/input changes. */
static FeStatus run(float y[4], int *art_changed, int *in_changed, const unsigned char *art0) {
    FeArena wa, aa;
    fe_arena_init(&wa, g_wbuf, sizeof g_wbuf);
    fe_arena_init(&aa, g_abuf, sizeof g_abuf);
    const int s4[] = {4};
    FeTensor *in = fe_tensor_alloc(DTYPE_FLOAT32, 1, s4), *out = fe_tensor_alloc(DTYPE_FLOAT32, 1, s4);
    memcpy(in->data, X, 16);
    const FeStatus s = fe_model_run(&g_m, &wa, &aa, in, out);
    memcpy(y, out->data, 16);
    *in_changed = memcmp(in->data, X, 16) != 0;
    *art_changed = memcmp(g_art, art0, sizeof g_art) != 0;
    fe_tensor_free(in); fe_tensor_free(out);
    return s;
}

static void refused(const char *name, const Art *a) {
    static unsigned char art0[sizeof g_art];
    memset(g_art, 0, sizeof g_art);
    memcpy(g_art, a->b, a->n);
    memcpy(art0, g_art, sizeof g_art);
    FeArena wa;
    fe_arena_init(&wa, g_wbuf, sizeof g_wbuf);
    wa.offset = 32; wa.peak = 48;                /* prior use: must come back */
    memset(&g_m, 0x77, sizeof g_m);
    const FeStatus s = fe_model_load_mem(g_art, a->n, &wa, &g_m);
    char why[240] = "";
    int ok = s == FE_ERR_SHAPE;
    if (!ok) snprintf(why, sizeof why, "load got %d want %d", (int)s, (int)FE_ERR_SHAPE);
    if (s != FE_OK) {
        if (memcmp(&g_m, &g_zero, sizeof g_m) != 0) { ok = 0; strncat(why, " model not zeroed", 30); }
        if (wa.offset != 32 || wa.peak != 48) { ok = 0; strncat(why, " weight arena not restored", 30); }
        if (memcmp(g_art, art0, sizeof g_art) != 0) { ok = 0; strncat(why, " artifact changed", 30); }
    } else {
        /* Pre-fix: it loaded. Run it twice and say what it wrote. */
        float y1[4], y2[4];
        int ac, ic, ac2, ic2;
        const FeStatus r1 = run(y1, &ac, &ic, art0);
        const FeStatus r2 = run(y2, &ac2, &ic2, art0);
        char w2[160];
        snprintf(w2, sizeof w2, "; ran: status %d/%d, artifact %s, caller input %s, runs %s",
                 (int)r1, (int)r2, (ac || ac2) ? "WRITTEN" : "unchanged",
                 (ic || ic2) ? "WRITTEN" : "unchanged",
                 memcmp(y1, y2, 16) ? "differ" : "agree");
        strncat(why, w2, sizeof why - strlen(why) - 1);
    }
    verdict(name, ok, why);
}

/* A valid artifact: loads, runs twice, output == expect, nothing written. */
static void accepted(const char *name, const Art *a, const float expect[4]) {
    static unsigned char art0[sizeof g_art];
    memset(g_art, 0, sizeof g_art);
    memcpy(g_art, a->b, a->n);
    memcpy(art0, g_art, sizeof g_art);
    FeArena wa;
    fe_arena_init(&wa, g_wbuf, sizeof g_wbuf);
    FeStatus s = fe_model_load_mem(g_art, a->n, &wa, &g_m);
    char why[200] = "";
    int ok = s == FE_OK;
    if (!ok) snprintf(why, sizeof why, "load got %d", (int)s);
    for (int r = 0; ok && r < 2; r++) {
        float y[4];
        int ac, ic;
        s = run(y, &ac, &ic, art0);
        if (s != FE_OK) { ok = 0; snprintf(why, sizeof why, "run %d status %d", r, (int)s); break; }
        if (ac || ic) { ok = 0; snprintf(why, sizeof why, "run %d wrote the %s", r, ac ? "artifact" : "input"); }
        for (int i = 0; ok && i < 4; i++)
            if (y[i] != expect[i]) { ok = 0; snprintf(why, sizeof why, "run %d y[%d] = %g want %g", r, i, y[i], expect[i]); }
    }
    verdict(name, ok, why);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);   /* a sanitizer abort keeps every earlier line */
    Art a;
    float e[4];

    /* Valid: weight as a node input, once and twice. */
    {
        const int w[] = {0, 1, 0};
        const Node n[] = {{FE_OP_ADD, 2, {0, 1}, 2, 0}};
        for (int i = 0; i < 4; i++) e[i] = X[i] + W_DATA[i];
        build(&a, 3, w, 2, n, 1, 1);
        accepted("v1_weight_as_input", &a, e);
        build(&a, 3, w, 2, n, 1, 2);
        accepted("v2_weight_as_input", &a, e);
    }
    {
        const int w[] = {0, 1, 0, 0};
        const Node n[] = {{FE_OP_ADD, 2, {0, 1}, 2, 0}, {FE_OP_ADD, 2, {2, 1}, 3, 0}};
        for (int i = 0; i < 4; i++) e[i] = X[i] + W_DATA[i] + W_DATA[i];
        build(&a, 4, w, 3, n, 2, 1);
        accepted("v1_weight_input_of_two_nodes", &a, e);
    }

    /* N4: RELU(x) -> W (a weight), then ADD(W, x) -> y. */
    {
        const int w[] = {0, 1, 0};
        const Node n[] = {{FE_OP_RELU, 1, {0, 0}, 1, 0}, {FE_OP_ADD, 2, {1, 0}, 2, 0}};
        build(&a, 3, w, 2, n, 2, 1);
        refused("v1_relu_output_is_weight", &a);
        build(&a, 3, w, 2, n, 2, 2);
        refused("v2_relu_output_is_weight", &a);
    }
    /* The weight written by the second of two nodes. */
    {
        const int w[] = {0, 1, 0};
        const Node n[] = {{FE_OP_ADD, 2, {0, 1}, 2, 0}, {FE_OP_NEG, 1, {2, 0}, 1, 0}};
        build(&a, 3, w, 2, n, 2, 1);
        refused("v1_second_node_writes_weight", &a);
    }
    /* A node writing the graph input: ADD(x, W) -> y, then RELU(y) -> x. */
    {
        const int w[] = {0, 1, 0};
        const Node n[] = {{FE_OP_ADD, 2, {0, 1}, 2, 0}, {FE_OP_RELU, 1, {2, 0}, 0, 0}};
        build(&a, 3, w, 2, n, 2, 1);
        refused("v1_node_output_is_graph_input", &a);
        build(&a, 3, w, 2, n, 2, 2);
        refused("v2_node_output_is_graph_input", &a);
    }
    /* Day 2 (review): the weight as a node's second output, not its first
     * (a check of outputs[0] only would pass). */
    {
        const int w[] = {0, 1, 0};
        const Node n[] = {{FE_OP_RELU, 1, {0, 0}, 2, 1}};
        build(&a, 3, w, 2, n, 1, 1);
        refused("v1_second_output_is_weight", &a);
    }
    /* Day 2 (review): header input shape [5] against a registry entry [4]
     * (fe_model_save writes one from the other); and the graph input
     * registered as a weight. Neither was checked at load. */
    {
        const int w[] = {0, 1, 0};
        const Node n[] = {{FE_OP_ADD, 2, {0, 1}, 2, 0}};
        build(&a, 3, w, 2, n, 1, 1);
        a.b[25] = 5;                           /* header in_shape[0]: u32 at 25 */
        refused("v1_header_shape_differs_from_entry", &a);
        build(&a, 3, w, 2, n, 1, 2);
        a.b[25] = 5;
        refused("v2_header_shape_differs_from_entry", &a);
        const int w0[] = {1, 1, 0};
        build(&a, 3, w0, 2, n, 1, 1);
        refused("v1_graph_input_is_weight", &a);
    }

    if (g_fail) { printf("FAIL test_femd_node_outputs: %d of %d cases\n", g_fail, g_cases); return 1; }
    printf("PASS test_femd_node_outputs (%d cases)\n", g_cases);
    return 0;
}
