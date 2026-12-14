/*
 * tests/test_femd_structure.c -- FEMD loader: per-operator input counts and
 * node order / producer structure.
 *
 * The defects (runtime/model_ser.c, femd_parse):
 *   - a node's input count was checked only against 1..FE_MAX_NODE_INPUTS.
 *     The kernel wrappers (runtime/kernels.c) index node->inputs[] up to
 *     their own arity without consulting n_inputs, so a short node read the
 *     zeroed slot -- tensor 0 -- as its missing operand (ADD with one input
 *     ran as x + x and returned FE_OK), and extra inputs were silently
 *     ignored (a third, bias input on GEMM);
 *   - any node could declare up to FE_MAX_NODE_OUTPUTS outputs, though every
 *     kernel writes outputs[0] only, and FE_OP_OUTPUT / non-feed FE_OP_INPUT
 *     nodes (no-ops) could "produce" tensors they never write;
 *   - nodes run in file order, but nothing checked it: a node could read a
 *     tensor produced later, by itself, or by no node (the plan's slot:
 *     uninitialised or another tensor's bytes), two nodes could write one
 *     tensor, and the graph output could be a slot no node writes.
 *
 * The contract now (runtime/model_ser.h, fe_model_load): every node but the
 * graph-input feed has its kernel's input count (2 or 3 for the
 * convolutions, the third being the optional bias) and exactly one output;
 * every node input is a weight, the graph input or an earlier node's output;
 * no tensor has two producers; the graph output is a weight, the graph input
 * or a node's output. All of these are FE_ERR_SHAPE.
 *
 * Every artifact is built here byte by byte and goes through the real
 * loader (fe_model_load_mem). For a refusal: the status; the model zeroed;
 * the weight arena's offset and peak restored; the artifact unchanged; and
 * fe_model_run on the refused model refuses too, leaving the caller's
 * output (pre-filled with a sentinel) untouched -- nothing executes. When a
 * malformed artifact loads (the pre-fix behaviour), the test runs it and
 * reports what it computed. Valid artifacts load, run twice, and match a
 * reference computed here.
 *
 *   test_femd_structure [group]   groups: valid arity outputs index order
 *       producers truncated bounds plan  (default: all)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../runtime/model_ser.h"

static int g_cases, g_fail, g_quiet;

static void verdict(const char *name, int ok, const char *why) {
    g_cases++;
    if (ok) { if (!g_quiet) printf("  ok   %-44s\n", name); }
    else { g_fail++; printf("  FAIL %-44s %s\n", name, why); }
}

/* ---- artifact builder ----------------------------------------------------- */

typedef struct { unsigned char b[4096]; size_t n; size_t node_at[16]; size_t ws_n_at;
                 size_t off_at, plan_at; uint64_t total; } Art;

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
static void set_u32(Art *a, size_t at, uint32_t v) {
    for (int i = 0; i < 4; i++) a->b[at + i] = (unsigned char)(v >> (8 * i));
}
static void set_u64(Art *a, size_t at, uint64_t v) {
    for (int i = 0; i < 8; i++) a->b[at + i] = (unsigned char)(v >> (8 * i));
}

/* A float32 tensor; a weight holds `data` (shape's element count). */
typedef struct { int is_w, ndim, shape[4]; const float *data; } T;

/* A node as written: op, the input/output COUNT bytes, and the indices that
 * follow them (min(count, the array size) of each, so a count byte can be
 * made out of range without overrunning the builder). CONV1D gets its
 * attrs (stride 1, pad 0). */
typedef struct { uint8_t op, ni, no; uint32_t in[8], out[4]; } N;

static int numel(const T *t) {
    int c = 1;
    for (int d = 0; d < t->ndim; d++) c *= t->shape[d];
    return c;
}

/*
 * Version 1 or 2. Every non-weight tensor a node produces is planned at its
 * own 16-byte aligned slot, live for the whole run; the graph input only
 * under v2 (input_planned = 1; v1 binds it in place), with no workspaces.
 */
static void build(Art *a, int version, int nt, const T *t, uint32_t in, uint32_t out,
                  const N *nodes, int nn) {
    memset(a, 0, sizeof *a);
    put(a, "FEMD", 4);
    u32(a, (uint32_t)version);
    u32(a, (uint32_t)nt); u32(a, (uint32_t)nn);
    u32(a, in); u32(a, out);
    const T *it = &t[in < (uint32_t)nt ? in : 0];
    u8(a, (uint8_t)it->ndim);
    for (int d = 0; d < it->ndim; d++) u32(a, (uint32_t)it->shape[d]);
    for (int i = 0; i < nt; i++) {
        u8(a, (uint8_t)t[i].is_w); u8(a, DTYPE_FLOAT32); u8(a, (uint8_t)t[i].ndim);
        for (int d = 0; d < t[i].ndim; d++) u32(a, (uint32_t)t[i].shape[d]);
        u32(a, 0); u32(a, 0);                      /* act_scale 0, no scales */
        if (t[i].is_w) {
            const size_t nb = (size_t)numel(&t[i]) * 4;
            u64(a, nb);
            if (version >= 2) {
                const uint8_t pad = (uint8_t)((16 - ((a->n + 1) & 15)) & 15);
                u8(a, pad);
                for (int k = 0; k < pad; k++) u8(a, 0);
            }
            put(a, t[i].data, nb);
        }
    }
    for (int i = 0; i < nn; i++) {
        a->node_at[i] = a->n;
        u8(a, nodes[i].op); u8(a, nodes[i].ni); u8(a, nodes[i].no);
        for (int k = 0; k < nodes[i].ni && k < 8; k++) u32(a, nodes[i].in[k]);
        for (int k = 0; k < nodes[i].no && k < 4; k++) u32(a, nodes[i].out[k]);
        /* Attribute bytes as fe_model_save writes them (write_attrs). */
        switch (nodes[i].op) {
            case FE_OP_CONV1D:   u32(a, 1); u32(a, 0); break;          /* stride, pad */
            case FE_OP_CONV2D: case FE_OP_DWCONV2D:
                u32(a, 1); u32(a, 1); u32(a, 0); u32(a, 0); break;      /* sh sw ph pw */
            case FE_OP_MAXPOOL: case FE_OP_AVGPOOL:
                u32(a, 1); u32(a, 1); u32(a, 1); u32(a, 1); break;      /* kh kw sh sw */
            case FE_OP_BATCHNORM: case FE_OP_LAYERNORM:
            case FE_OP_LEAKY_RELU: case FE_OP_ELU:
                u32(a, 0x3A83126Fu); break;                            /* f32 1e-3 */
            case FE_OP_GROUPNORM: u32(a, 1); u32(a, 0x3A83126Fu); break;
            case FE_OP_MULTIHEAD_ATTN: u32(a, 1); break;
            case FE_OP_GEMM:                                           /* tA tB alpha beta */
                u32(a, 0); u32(a, 0); u32(a, 0x3F800000u); u32(a, 0x3F800000u); break;
            default: break;
        }
    }
    uint64_t off[16], total = 0;
    int planned[16], produced[16] = {0}, np = 0;
    /* A planner gives a lifetime only to a node output (and the v2 input);
     * the loader refuses one on a tensor no node produces. */
    for (int i = 0; i < nn; i++)
        if (!(nodes[i].op == FE_OP_INPUT && nodes[i].ni == 0))
            for (int k = 0; k < nodes[i].no && k < 4; k++)
                if (nodes[i].out[k] < (uint32_t)nt && nodes[i].out[k] < 16) produced[nodes[i].out[k]] = 1;
    for (int i = 0; i < nt; i++) {
        planned[i] = !t[i].is_w && ((uint32_t)i == in ? version >= 2 : produced[i]);
        off[i] = UINT64_MAX;
        if (planned[i]) { off[i] = total; total += ((uint64_t)numel(&t[i]) * 4 + 15) & ~(uint64_t)15; np++; }
    }
    a->total = total;
    a->plan_at = a->n;
    u64(a, total);
    u32(a, (uint32_t)np);
    for (int i = 0; i < nt; i++) {
        if (!planned[i]) continue;
        u32(a, (uint32_t)i); u32(a, 0); u32(a, (uint32_t)(nn > 0 ? nn - 1 : 0));
        u32(a, (uint32_t)numel(&t[i]) * 4);
    }
    a->off_at = a->n;
    for (int i = 0; i < nt; i++) u64(a, off[i]);
    if (version >= 2) { u8(a, 1); a->ws_n_at = a->n; u32(a, 0); }
}

/* ---- load / run helpers --------------------------------------------------- */

static unsigned char g_art[4096] __attribute__((aligned(64)));
static unsigned char g_wbuf[16384] __attribute__((aligned(64)));
static unsigned char g_abuf[16384] __attribute__((aligned(64)));
static FeModel g_m;
static const FeModel g_zero;

#define SENTINEL 0x5Au

/* Run the loaded g_m on x (shape from the model). Fills y (up to 16 floats). */
static FeStatus run(const float *x, float *y, int *ny) {
    FeArena wa, aa;
    fe_arena_init(&wa, g_wbuf, sizeof g_wbuf);
    wa.offset = sizeof g_wbuf / 2;              /* past the loaded weights */
    fe_arena_init(&aa, g_abuf, sizeof g_abuf);
    const FeTensorEntry *oe = &g_m.graph.tensors[g_m.out_tidx];
    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, g_m.in_ndim, g_m.in_shape);
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, oe->ndim, oe->shape);
    if (!in || !out) { fe_tensor_free(in); fe_tensor_free(out); return FE_ERR_NOMEM; }
    memcpy(in->data, x, in->nbytes);
    const FeStatus s = fe_model_run(&g_m, &wa, &aa, in, out);
    *ny = (int)(out->nbytes / 4);
    memcpy(y, out->data, out->nbytes < 64 ? out->nbytes : 64);
    fe_tensor_free(in); fe_tensor_free(out);
    return s;
}

static const float X4[4] = {-2.0f, 1.0f, -0.5f, 3.0f};

/*
 * A malformed artifact (its first `len` bytes): must be refused with `want`
 * (or with any error when want == FE_OK, used for the truncation sweep),
 * leave model, arena and artifact as specified above, and fe_model_run on
 * the refused model must refuse without touching the caller's output.
 */
static void refused_len(const char *name, const Art *a, size_t len, FeStatus want) {
    static unsigned char art0[sizeof g_art];
    memset(g_art, 0, sizeof g_art);
    memcpy(g_art, a->b, a->n);
    memcpy(art0, g_art, sizeof g_art);
    FeArena wa;
    fe_arena_init(&wa, g_wbuf, sizeof g_wbuf);
    wa.offset = 64; wa.peak = 96;               /* prior use: must come back */
    memset(&g_m, 0x77, sizeof g_m);
    const FeStatus s = fe_model_load_mem(g_art, len, &wa, &g_m);
    char why[256] = "";
    int ok = want == FE_OK ? s != FE_OK : s == want;
    if (!ok) snprintf(why, sizeof why, "load got %d want %d", (int)s, (int)want);
    if (s != FE_OK) {
        if (memcmp(&g_m, &g_zero, sizeof g_m) != 0) { ok = 0; strncat(why, " model not zeroed", 40); }
        if (wa.offset != 64 || wa.peak != 96) { ok = 0; strncat(why, " weight arena not restored", 40); }
        if (memcmp(g_art, art0, sizeof g_art) != 0) { ok = 0; strncat(why, " artifact changed", 40); }
        /* Nothing runs from a refused artifact. */
        FeArena wr, ar;
        fe_arena_init(&wr, g_wbuf, sizeof g_wbuf);
        fe_arena_init(&ar, g_abuf, sizeof g_abuf);
        const int s4[] = {4};
        FeTensor *in = fe_tensor_alloc(DTYPE_FLOAT32, 1, s4), *out = fe_tensor_alloc(DTYPE_FLOAT32, 1, s4);
        memcpy(in->data, X4, 16);
        memset(out->data, SENTINEL, 16);
        const FeStatus r = fe_model_run(&g_m, &wr, &ar, in, out);
        int untouched = 1;
        for (int i = 0; i < 16; i++) if (((unsigned char *)out->data)[i] != SENTINEL) untouched = 0;
        if (r == FE_OK || !untouched) { ok = 0; strncat(why, " refused model ran", 40); }
        fe_tensor_free(in); fe_tensor_free(out);
    } else {
        /* Pre-fix: it loaded. Say what a run does with it. */
        float y[16]; int ny = 0;
        const float x[16] = {-2, 1, -0.5f, 3, 0.25f, -1, 2, -3, 1, 1, 1, 1, 1, 1, 1, 1};
        const FeStatus r = run(x, y, &ny);
        char w2[160];
        snprintf(w2, sizeof w2, "; loaded, ran: status %d, y[0..1] = %g %g", (int)r,
                 ny > 0 ? (double)y[0] : 0.0, ny > 1 ? (double)y[1] : 0.0);
        strncat(why, w2, sizeof why - strlen(why) - 1);
    }
    verdict(name, ok, why);
}

static void refused(const char *name, const Art *a, FeStatus want) {
    refused_len(name, a, a->n, want);
}

/* A valid artifact: loads, runs twice, output == expect (ne floats). */
static void accepted(const char *name, const Art *a, const float *x,
                     const float *expect, int ne) {
    memset(g_art, 0, sizeof g_art);
    memcpy(g_art, a->b, a->n);
    FeArena wa;
    fe_arena_init(&wa, g_wbuf, sizeof g_wbuf);
    FeStatus s = fe_model_load_mem(g_art, a->n, &wa, &g_m);
    char why[200] = "";
    int ok = s == FE_OK;
    if (!ok) snprintf(why, sizeof why, "load got %d", (int)s);
    for (int r = 0; ok && r < 2; r++) {
        float y[16]; int ny = 0;
        s = run(x, y, &ny);
        if (s != FE_OK) { ok = 0; snprintf(why, sizeof why, "run %d status %d", r, (int)s); break; }
        if (ny != ne) { ok = 0; snprintf(why, sizeof why, "run %d: %d outputs want %d", r, ny, ne); break; }
        for (int i = 0; ok && i < ne; i++)
            if (y[i] != expect[i]) {
                ok = 0;
                snprintf(why, sizeof why, "run %d y[%d] = %g want %g", r, i, (double)y[i], (double)expect[i]);
            }
    }
    verdict(name, ok, why);
}

/* ---- shared fixtures -------------------------------------------------------- */

static const float W4[4] = {0.5f, -1.0f, 2.0f, -3.0f};
/* Tensors: 0 x (input), 1 W (weight), 2 t1, 3 t2, 4 y -- all float32 [4]. */
static const T T5[5] = {
    {0, 1, {4}, NULL}, {1, 1, {4}, W4}, {0, 1, {4}, NULL}, {0, 1, {4}, NULL}, {0, 1, {4}, NULL},
};
#define NODE1(op, a, o)    {(op), 1, 1, {(a)}, {(o)}}
#define NODE2(op, a, b, o) {(op), 2, 1, {(a), (b)}, {(o)}}

static float relu(float v) { return v > 0.0f ? v : 0.0f; }

/* ---- groups ------------------------------------------------------------------ */

static void group_valid(void) {
    Art a;
    float e[4];
    /* x -> RELU -> t1 -> ADD(t1, W) -> t2 -> NEG -> y: multi-node, v1 and v2. */
    const N chain[] = {NODE1(FE_OP_RELU, 0, 2), NODE2(FE_OP_ADD, 2, 1, 3), NODE1(FE_OP_NEG, 3, 4)};
    for (int i = 0; i < 4; i++) e[i] = -(relu(X4[i]) + W4[i]);
    build(&a, 1, 5, T5, 0, 4, chain, 3);
    accepted("v1_three_node_chain", &a, X4, e, 4);
    build(&a, 2, 5, T5, 0, 4, chain, 3);
    accepted("v2_three_node_chain", &a, X4, e, 4);

    /* One tensor read twice by one node (x + x) and by two nodes. */
    const N twice[] = {NODE2(FE_OP_ADD, 0, 0, 2), NODE2(FE_OP_MUL, 2, 0, 4)};
    for (int i = 0; i < 4; i++) e[i] = (X4[i] + X4[i]) * X4[i];
    build(&a, 1, 5, T5, 0, 4, twice, 2);
    accepted("v1_input_read_twice", &a, X4, e, 4);

    /* The weight read by two nodes; the graph input read late. */
    const N late[] = {NODE2(FE_OP_ADD, 1, 1, 2), NODE2(FE_OP_SUB, 0, 2, 4)};
    for (int i = 0; i < 4; i++) e[i] = X4[i] - (W4[i] + W4[i]);
    build(&a, 2, 5, T5, 0, 4, late, 2);
    accepted("v2_weight_twice_input_late", &a, X4, e, 4);

    /* NEW-5 explicit graph-input feed, first, then a node. */
    const N feed[] = {{FE_OP_INPUT, 0, 1, {0}, {0}}, NODE1(FE_OP_RELU, 0, 4)};
    for (int i = 0; i < 4; i++) e[i] = relu(X4[i]);
    build(&a, 1, 5, T5, 0, 4, feed, 2);
    accepted("v1_explicit_input_feed", &a, X4, e, 4);
    build(&a, 2, 5, T5, 0, 4, feed, 2);
    accepted("v2_explicit_input_feed", &a, X4, e, 4);

    /* The graph output may be a weight (a constant model) or the graph
     * input: both hold a value without a producer, as before. */
    const N side[] = {NODE1(FE_OP_RELU, 0, 2)};
    build(&a, 1, 5, T5, 0, 1, side, 1);
    accepted("v1_output_is_weight", &a, X4, W4, 4);
    build(&a, 1, 5, T5, 0, 0, side, 1);
    accepted("v1_output_is_graph_input", &a, X4, X4, 4);

    /* Optional input: CONV1D with and without its bias. x [1,1,4],
     * w [1,1,1] = 2, b [1] = 0.5, stride 1, pad 0 -> y = 2x (+ 0.5). */
    static const float w1[1] = {2.0f}, b1[1] = {0.5f};
    const T tc[4] = {{0, 3, {1, 1, 4}, NULL}, {1, 3, {1, 1, 1}, w1}, {1, 1, {1}, b1},
                     {0, 3, {1, 1, 4}, NULL}};
    const N c2[] = {{FE_OP_CONV1D, 2, 1, {0, 1}, {3}}};
    const N c3[] = {{FE_OP_CONV1D, 3, 1, {0, 1, 2}, {3}}};
    for (int i = 0; i < 4; i++) e[i] = 2.0f * X4[i];
    build(&a, 1, 4, tc, 0, 3, c2, 1);
    accepted("v1_conv1d_without_bias", &a, X4, e, 4);
    for (int i = 0; i < 4; i++) e[i] = 2.0f * X4[i] + 0.5f;
    build(&a, 1, 4, tc, 0, 3, c3, 1);
    accepted("v1_conv1d_with_bias", &a, X4, e, 4);
}

static void group_arity(void) {
    Art a;
    /* Too few inputs: ADD with one (ran as x + tensor 0 = x + x). */
    const N add1[] = {{FE_OP_ADD, 1, 1, {0}, {4}}};
    build(&a, 1, 5, T5, 0, 4, add1, 1);
    refused("v1_add_one_input", &a, FE_ERR_SHAPE);
    build(&a, 2, 5, T5, 0, 4, add1, 1);
    refused("v2_add_one_input", &a, FE_ERR_SHAPE);
    /* MATMUL with one, LINEAR with two (bias missing), BATCHNORM with four. */
    const N mm1[] = {{FE_OP_MATMUL, 1, 1, {0}, {4}}};
    build(&a, 1, 5, T5, 0, 4, mm1, 1);
    refused("v1_matmul_one_input", &a, FE_ERR_SHAPE);
    const N lin2[] = {{FE_OP_LINEAR, 2, 1, {0, 1}, {4}}};
    build(&a, 1, 5, T5, 0, 4, lin2, 1);
    refused("v1_linear_two_inputs", &a, FE_ERR_SHAPE);
    const N bn4[] = {{FE_OP_BATCHNORM, 4, 1, {0, 1, 1, 1}, {4}}};
    build(&a, 1, 5, T5, 0, 4, bn4, 1);
    refused("v1_batchnorm_four_inputs", &a, FE_ERR_SHAPE);
    const N cv1[] = {{FE_OP_CONV1D, 1, 1, {0}, {4}}};
    build(&a, 1, 5, T5, 0, 4, cv1, 1);
    refused("v1_conv1d_one_input", &a, FE_ERR_SHAPE);

    /* Too many inputs: RELU with two, ADD with three, GEMM with a bias it
     * never reads, CONV1D with four, LAYERNORM with four. */
    const N relu2[] = {{FE_OP_RELU, 2, 1, {0, 1}, {4}}};
    build(&a, 1, 5, T5, 0, 4, relu2, 1);
    refused("v1_relu_two_inputs", &a, FE_ERR_SHAPE);
    const N add3[] = {{FE_OP_ADD, 3, 1, {0, 1, 1}, {4}}};
    build(&a, 2, 5, T5, 0, 4, add3, 1);
    refused("v2_add_three_inputs", &a, FE_ERR_SHAPE);
    const N gemm3[] = {{FE_OP_GEMM, 3, 1, {0, 1, 1}, {4}}};
    build(&a, 1, 5, T5, 0, 4, gemm3, 1);
    refused("v1_gemm_three_inputs", &a, FE_ERR_SHAPE);
    const N cv4[] = {{FE_OP_CONV1D, 4, 1, {0, 1, 1, 1}, {4}}};
    build(&a, 1, 5, T5, 0, 4, cv4, 1);
    refused("v1_conv1d_four_inputs", &a, FE_ERR_SHAPE);
    const N ln4[] = {{FE_OP_LAYERNORM, 4, 1, {0, 1, 1, 1}, {4}}};
    build(&a, 1, 5, T5, 0, 4, ln4, 1);
    refused("v1_layernorm_four_inputs", &a, FE_ERR_SHAPE);

    /* No-op nodes that would "produce" a tensor they never write. */
    const N outn[] = {NODE1(FE_OP_RELU, 0, 2), {FE_OP_OUTPUT, 1, 1, {2}, {4}}};
    build(&a, 1, 5, T5, 0, 4, outn, 2);
    refused("v1_output_node", &a, FE_ERR_SHAPE);
    const N inn[] = {{FE_OP_INPUT, 1, 1, {0}, {2}}, NODE1(FE_OP_RELU, 2, 4)};
    build(&a, 1, 5, T5, 0, 4, inn, 2);
    refused("v1_input_node_with_input", &a, FE_ERR_SHAPE);
}

static void group_outputs(void) {
    Art a;
    /* Every kernel writes outputs[0] only: a second output is never
     * written, and a later reader would read the plan's slot. */
    const N two[] = {{FE_OP_RELU, 1, 2, {0}, {2, 3}}, NODE1(FE_OP_NEG, 3, 4)};
    build(&a, 1, 5, T5, 0, 4, two, 2);
    refused("v1_relu_two_outputs", &a, FE_ERR_SHAPE);
    build(&a, 2, 5, T5, 0, 4, two, 2);
    refused("v2_relu_two_outputs", &a, FE_ERR_SHAPE);
    /* A feed with two outputs (refused before; still). */
    const N feed2[] = {{FE_OP_INPUT, 0, 2, {0}, {0, 2}}, NODE1(FE_OP_RELU, 0, 4)};
    build(&a, 1, 5, T5, 0, 4, feed2, 2);
    refused("v1_feed_two_outputs", &a, FE_ERR_SHAPE);
}

static void group_index(void) {
    Art a;
    /* Indices one past the registry and at the u32 maximum. */
    const N in5[] = {NODE1(FE_OP_RELU, 5, 4)};
    build(&a, 1, 5, T5, 0, 4, in5, 1);
    refused("v1_input_index_n_tensors", &a, FE_ERR_BOUNDS);
    const N inmax[] = {NODE2(FE_OP_ADD, 0, UINT32_MAX, 4)};
    build(&a, 1, 5, T5, 0, 4, inmax, 1);
    refused("v1_input_index_u32_max", &a, FE_ERR_BOUNDS);
    const N out5[] = {NODE1(FE_OP_RELU, 0, 5)};
    build(&a, 1, 5, T5, 0, 4, out5, 1);
    refused("v1_output_index_n_tensors", &a, FE_ERR_BOUNDS);
    const N outmax[] = {NODE1(FE_OP_RELU, 0, UINT32_MAX)};
    build(&a, 2, 5, T5, 0, 4, outmax, 1);
    refused("v2_output_index_u32_max", &a, FE_ERR_BOUNDS);
    /* A node reading a tensor no node produces (a dangling reference). */
    const N dang[] = {NODE1(FE_OP_RELU, 0, 2), NODE2(FE_OP_ADD, 2, 3, 4)};
    build(&a, 1, 5, T5, 0, 4, dang, 2);
    refused("v1_input_never_produced", &a, FE_ERR_SHAPE);
    build(&a, 2, 5, T5, 0, 4, dang, 2);
    refused("v2_input_never_produced", &a, FE_ERR_SHAPE);
    /* The graph output names a tensor no node writes. */
    const N noout[] = {NODE1(FE_OP_RELU, 0, 2)};
    build(&a, 1, 5, T5, 0, 4, noout, 1);
    refused("v1_graph_output_never_produced", &a, FE_ERR_SHAPE);
}

static void group_order(void) {
    Art a;
    /* The chain with its last two nodes swapped: NEG reads t2 before ADD
     * writes it. */
    const N swapped[] = {NODE1(FE_OP_RELU, 0, 2), NODE1(FE_OP_NEG, 3, 4), NODE2(FE_OP_ADD, 2, 1, 3)};
    build(&a, 1, 5, T5, 0, 4, swapped, 3);
    refused("v1_consumer_before_producer", &a, FE_ERR_SHAPE);
    build(&a, 2, 5, T5, 0, 4, swapped, 3);
    refused("v2_consumer_before_producer", &a, FE_ERR_SHAPE);
    /* Fully reversed chain. */
    const N rev[] = {NODE1(FE_OP_NEG, 3, 4), NODE2(FE_OP_ADD, 2, 1, 3), NODE1(FE_OP_RELU, 0, 2)};
    build(&a, 1, 5, T5, 0, 4, rev, 3);
    refused("v1_reversed_chain", &a, FE_ERR_SHAPE);
    /* Cycles: a node reading its own output, and two nodes feeding each
     * other (t1 = RELU(t2), t2 = NEG(t1)). */
    const N self[] = {NODE1(FE_OP_RELU, 2, 2), NODE2(FE_OP_ADD, 2, 0, 4)};
    build(&a, 1, 5, T5, 0, 4, self, 2);
    refused("v1_self_loop", &a, FE_ERR_SHAPE);
    const N cyc[] = {NODE1(FE_OP_RELU, 3, 2), NODE1(FE_OP_NEG, 2, 3), NODE2(FE_OP_ADD, 3, 0, 4)};
    build(&a, 1, 5, T5, 0, 4, cyc, 3);
    refused("v1_two_node_cycle", &a, FE_ERR_SHAPE);
    build(&a, 2, 5, T5, 0, 4, cyc, 3);
    refused("v2_two_node_cycle", &a, FE_ERR_SHAPE);
}

static void group_producers(void) {
    Art a;
    /* t1 written by two nodes. */
    const N dup[] = {NODE1(FE_OP_RELU, 0, 2), NODE1(FE_OP_NEG, 0, 2), NODE2(FE_OP_ADD, 2, 1, 4)};
    build(&a, 1, 5, T5, 0, 4, dup, 3);
    refused("v1_two_producers", &a, FE_ERR_SHAPE);
    build(&a, 2, 5, T5, 0, 4, dup, 3);
    refused("v2_two_producers", &a, FE_ERR_SHAPE);
    /* The graph output written twice, the second time after it was read. */
    const N dup2[] = {NODE1(FE_OP_RELU, 0, 4), NODE1(FE_OP_NEG, 4, 2), NODE2(FE_OP_ADD, 2, 1, 4)};
    build(&a, 1, 5, T5, 0, 4, dup2, 3);
    refused("v1_output_rewritten", &a, FE_ERR_SHAPE);
}

static void group_truncated(void) {
    Art a;
    const N chain[] = {NODE1(FE_OP_RELU, 0, 2), NODE2(FE_OP_ADD, 2, 1, 3), NODE1(FE_OP_NEG, 3, 4)};
    for (int v = 1; v <= 2; v++) {
        build(&a, v, 5, T5, 0, 4, chain, 3);
        /* Every prefix cut inside the node section: FE_ERR_IO, with every
         * refusal check of refused_len (reported once, failures listed). */
        const int fail0 = g_fail, cases0 = g_cases;
        g_quiet = 1;
        for (size_t len = a.node_at[0]; len < a.plan_at; len++) {
            char nm[64];
            snprintf(nm, sizeof nm, "v%d_truncated_at_%zu", v, len);
            refused_len(nm, &a, len, FE_ERR_IO);
        }
        g_quiet = 0;
        {
            char nm[64], why[96];
            const int n = g_cases - cases0, f = g_fail - fail0;
            g_cases = cases0; g_fail = fail0;
            snprintf(nm, sizeof nm, "v%d_node_section_cut_%d_ways", v, n);
            snprintf(why, sizeof why, "%d of %d cuts not refused as FE_ERR_IO", f, n);
            verdict(nm, f == 0 && n > 0, why);
        }
        /* And every proper prefix of the whole artifact is refused. */
        int any = 0;
        for (size_t len = 0; len < a.n; len++) {
            memcpy(g_art, a.b, a.n);
            FeArena wa;
            fe_arena_init(&wa, g_wbuf, sizeof g_wbuf);
            if (fe_model_load_mem(g_art, len, &wa, &g_m) == FE_OK || wa.offset != 0) any++;
        }
        char nm[64], why[64];
        snprintf(nm, sizeof nm, "v%d_every_proper_prefix_refused", v);
        snprintf(why, sizeof why, "%d prefixes loaded or kept arena", any);
        verdict(nm, any == 0, why);
    }
    /* One extra trailing byte. */
    build(&a, 1, 5, T5, 0, 4, chain, 3);
    a.b[a.n++] = 0;
    refused("v1_trailing_byte", &a, FE_ERR_IO);
}

static void group_bounds(void) {
    Art a;
    const N one[] = {NODE1(FE_OP_RELU, 0, 4)};
    /* Operator identifiers past the last one. */
    N op36[] = {{(uint8_t)(FE_OP_GELU_ERF + 1), 1, 1, {0}, {4}}};
    build(&a, 1, 5, T5, 0, 4, op36, 1);
    refused("v1_op_past_last", &a, FE_ERR_DTYPE);
    N op255[] = {{255, 1, 1, {0}, {4}}};
    build(&a, 1, 5, T5, 0, 4, op255, 1);
    refused("v1_op_255", &a, FE_ERR_DTYPE);
    /* Count bytes at and past their limits. */
    N ni9[] = {{FE_OP_RELU, FE_MAX_NODE_INPUTS + 1, 1, {0}, {4}}};
    build(&a, 1, 5, T5, 0, 4, ni9, 1);
    refused("v1_ni_past_max", &a, FE_ERR_SHAPE);
    N ni255[] = {{FE_OP_RELU, 255, 1, {0}, {4}}};
    build(&a, 1, 5, T5, 0, 4, ni255, 1);
    refused("v1_ni_255", &a, FE_ERR_SHAPE);
    N no0[] = {{FE_OP_RELU, 1, 0, {0}, {4}}};
    build(&a, 1, 5, T5, 0, 4, no0, 1);
    refused("v1_no_zero", &a, FE_ERR_SHAPE);
    N no255[] = {{FE_OP_RELU, 1, 255, {0}, {4}}};
    build(&a, 1, 5, T5, 0, 4, no255, 1);
    refused("v1_no_255", &a, FE_ERR_SHAPE);
    /* Header node counts: 0, past FE_MAX_NODES, u32 max. */
    build(&a, 1, 5, T5, 0, 4, one, 1);
    set_u32(&a, 12, 0);
    refused("v1_n_nodes_zero", &a, FE_ERR_SHAPE);
    set_u32(&a, 12, FE_MAX_NODES + 1);
    refused("v1_n_nodes_past_max", &a, FE_ERR_SHAPE);
    set_u32(&a, 12, UINT32_MAX);
    refused("v1_n_nodes_u32_max", &a, FE_ERR_SHAPE);
    build(&a, 1, 5, T5, 0, 4, one, 1);
    set_u32(&a, 8, FE_MAX_TENSORS + 1);
    refused("v1_n_tensors_past_max", &a, FE_ERR_SHAPE);
    /* in_tidx / out_tidx at n_tensors. */
    build(&a, 1, 5, T5, 0, 4, one, 1);
    set_u32(&a, 20, 5);
    refused("v1_out_tidx_n_tensors", &a, FE_ERR_SHAPE);
}

static void group_plan(void) {
    Art a;
    const N chain[] = {NODE1(FE_OP_RELU, 0, 2), NODE2(FE_OP_ADD, 2, 1, 3), NODE1(FE_OP_NEG, 3, 4)};
    /* The header claims one node more / fewer than the file holds: the
     * plan bytes are then parsed as a node, or a node as the plan. */
    build(&a, 1, 5, T5, 0, 4, chain, 3);
    set_u32(&a, 12, 4);
    refused("v1_n_nodes_one_more", &a, FE_OK /* any refusal */);
    set_u32(&a, 12, 2);
    refused("v1_n_nodes_one_fewer", &a, FE_OK /* any refusal */);
    /* A planned offset past the activation total. */
    build(&a, 1, 5, T5, 0, 4, chain, 3);
    set_u64(&a, a.off_at + 8 * 2, a.total + 16);
    refused("v1_offset_past_total", &a, FE_ERR_SHAPE);
    set_u64(&a, a.off_at + 8 * 2, UINT64_MAX - 1);
    refused("v1_offset_u64_max_minus_1", &a, FE_ERR_SHAPE);
    /* A v2 workspace naming a node past the last. */
    build(&a, 2, 5, T5, 0, 4, chain, 3);
    set_u32(&a, a.ws_n_at, 1);
    a.n = a.ws_n_at + 4;
    {
        unsigned char x[24];
        memset(x, 0, sizeof x);
        x[0] = 3;                                   /* node 3 of 3 */
        x[12] = 16;                                 /* 16 bytes */
        memcpy(a.b + a.n, x, sizeof x);
        a.n += sizeof x;
    }
    refused("v2_workspace_node_past_last", &a, FE_ERR_SHAPE);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);   /* a sanitizer abort keeps every earlier line */
    const char *only = argc > 1 ? argv[1] : NULL;
    struct { const char *name; void (*fn)(void); } groups[] = {
        {"valid", group_valid}, {"arity", group_arity}, {"outputs", group_outputs},
        {"index", group_index}, {"order", group_order}, {"producers", group_producers},
        {"truncated", group_truncated}, {"bounds", group_bounds}, {"plan", group_plan},
    };
    int ran = 0;
    for (size_t i = 0; i < sizeof groups / sizeof *groups; i++) {
        if (only && strcmp(only, groups[i].name) != 0) continue;
        printf("[%s]\n", groups[i].name);
        groups[i].fn();
        ran++;
    }
    if (!ran) { printf("unknown group '%s'\n", only); return 2; }
    if (g_fail) { printf("FAIL test_femd_structure: %d of %d cases\n", g_fail, g_cases); return 1; }
    printf("PASS test_femd_structure (%d cases)\n", g_cases);
    return 0;
}
