// tests/test_plan_v2.c -- planner v2: complete, sound, and exact.
//
// What is asserted, and why each matters to the claim:
//   - v1 mode reproduces fe_plan_memory byte for byte, so every result
//     measured before v2 existed stays reproducible
//   - on random DAGs every plan (every algorithm, every option) is sound --
//     checked by an overlap test written here, independently of
//     fe_plan_verify -- and never below the lower bound
//   - convolution workspace is planned, sized by the one shared formula,
//     and shrinks with the tile
//   - a budget either fits or is refused at plan time
//   - end to end through FEMD: a v2 artifact produces the same output as v1,
//     and the arena it touches equals fe_plan_required_arena exactly
//   - a v1 plan is still written as a version-1 FEMD, and a v2 artifact
//     whose workspace is too small for its kernel is rejected on load
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../planner/memory_planner.h"
#include "../runtime/model_ser.h"

static FeGraph g_graph;
static FePlan  g_p1, g_p2;
/* v2 plans go through an explicit workspace; test_plan_ws covers the
 * legacy fe_plan_memory_ex wrapper. */
static FePlanWorkspace g_ws;

/* ---- independent soundness check ---------------------------------- */

static int inplace_op(FeOpType op) {
    return op == FE_OP_RELU || op == FE_OP_SIGMOID || op == FE_OP_TANH ||
           op == FE_OP_GELU || op == FE_OP_GELU_ERF || op == FE_OP_LEAKY_RELU || op == FE_OP_ELU ||
           op == FE_OP_SWISH || op == FE_OP_NEG || op == FE_OP_EXP ||
           op == FE_OP_LOG || op == FE_OP_FLATTEN;
}

/* Every byte that two simultaneously-live buffers share must be an
 * in-place hand-off: the consumer's output written over its own input at
 * the one step where both exist. */
static void assert_sound(const FeGraph *g, const FePlan *p) {
    for (int i = 0; i < p->n_lifetimes; i++) {
        const FeTensorLifetime *a = &p->lifetimes[i];
        size_t ao = p->offsets[a->tensor_idx], ae = ao + a->size_bytes;
        assert(ae <= p->total_activation_bytes);
        for (int j = 0; j < p->n_lifetimes; j++) {
            if (i == j) continue;
            const FeTensorLifetime *b = &p->lifetimes[j];
            if (a->last_use < b->first_use || b->last_use < a->first_use)
                continue;
            size_t bo = p->offsets[b->tensor_idx], be = bo + b->size_bytes;
            if (ae <= bo || be <= ao) continue;
            /* overlap: only legal as a -> b in place */
            const FeNode *n = &g->nodes[g->topo_order[b->first_use]];
            int ok = a->last_use == b->first_use && ao == bo &&
                     inplace_op(n->op) && n->inputs[0] == a->tensor_idx &&
                     n->outputs[0] == b->tensor_idx;
            int ok_rev = b->last_use == a->first_use && ao == bo;
            assert(ok || ok_rev);
        }
    }
    for (int s = 0; s < g->n_nodes; s++) {
        int n = g->topo_order[s];
        if (!p->ws_bytes[n]) continue;
        size_t wo = p->ws_offset[n], we = wo + p->ws_bytes[n];
        assert(we <= p->total_activation_bytes);
        for (int i = 0; i < p->n_lifetimes; i++) {
            const FeTensorLifetime *a = &p->lifetimes[i];
            if (s < a->first_use || s > a->last_use) continue;
            size_t ao = p->offsets[a->tensor_idx], ae = ao + a->size_bytes;
            assert(ae <= wo || we <= ao);
        }
    }
    assert(fe_plan_verify(g, p) == FE_OK);
}

/* ---- random DAGs --------------------------------------------------- */

static unsigned rng = 1u;
static int rnd(int n) { rng = rng * 1103515245u + 12345u; return (int)((rng >> 16) % (unsigned)n); }

/* A chain with random skip connections (Add nodes reading an older
 * tensor) and elementwise ops, so lifetimes overlap in non-trivial ways. */
static void build_random(FeGraph *g, int n_nodes) {
    fe_graph_init(g);
    int live[256];
    int n_live = 0;
    int shp[2] = {1, 1 + rnd(64)};
    live[n_live++] = fe_graph_add_tensor(g, "in", DTYPE_FLOAT32, 2, shp, 0);
    for (int k = 0; k < n_nodes; k++) {
        char nm[32];
        snprintf(nm, sizeof nm, "t%d", k);
        int src = live[n_live - 1];
        int kind = rnd(4);
        if (kind == 0 && n_live > 1) {
            /* skip: out = add(last, older), same shape as last */
            int older = live[rnd(n_live - 1)];
            int ins[2] = {src, older};
            int out = fe_graph_add_tensor(g, nm, DTYPE_FLOAT32,
                                          g->tensors[src].ndim,
                                          g->tensors[src].shape, 0);
            fe_graph_add_node(g, nm, FE_OP_ADD, ins, 2, &out, 1);
            live[n_live++] = out;
        } else if (kind == 1) {
            int out = fe_graph_add_tensor(g, nm, DTYPE_FLOAT32,
                                          g->tensors[src].ndim,
                                          g->tensors[src].shape, 0);
            fe_graph_add_node(g, nm, FE_OP_RELU, &src, 1, &out, 1);
            live[n_live++] = out;
        } else {
            /* resize: a matmul-shaped node with a new width */
            int ws[2] = {g->tensors[src].shape[1], 1 + rnd(96)};
            char wn[32];
            snprintf(wn, sizeof wn, "w%d", k);
            int w = fe_graph_add_tensor(g, wn, DTYPE_FLOAT32, 2, ws, 1);
            int os[2] = {1, ws[1]};
            int ins[2] = {src, w};
            int out = fe_graph_add_tensor(g, nm, DTYPE_FLOAT32, 2, os, 0);
            fe_graph_add_node(g, nm, FE_OP_MATMUL, ins, 2, &out, 1);
            live[n_live++] = out;
        }
        if (n_live > 200) n_live = 200;
    }
    assert(fe_graph_topo_sort(g) == FE_OK);
}

static void test_v1_mode_is_v1(void) {
    FePlanOptions o;
    fe_plan_options_v1(&o);
    for (int trial = 0; trial < 200; trial++) {
        build_random(&g_graph, 2 + rnd(40));
        assert(fe_plan_memory(&g_graph, &g_p1) == FE_OK);
        assert(fe_plan_memory_ws(&g_graph, &g_p2, &o, &g_ws) == FE_OK);
        assert(g_p1.total_activation_bytes == g_p2.total_activation_bytes);
        assert(g_p1.n_lifetimes == g_p2.n_lifetimes);
        for (int i = 0; i < g_p1.n_lifetimes; i++) {
            int t = g_p1.lifetimes[i].tensor_idx;
            assert(g_p2.lifetimes[i].tensor_idx == t);
            assert(g_p1.offsets[t] == g_p2.offsets[t]);
        }
    }
    printf("PASS test_v1_mode_is_v1 (200 random graphs, identical plans)\n");
}

static void test_random_soundness(void) {
    int algos[3] = {FE_PLAN_GREEDY_V1, FE_PLAN_SIZE_FIRST_FIT,
                    FE_PLAN_PORTFOLIO};
    int beat = 0, ties = 0, worse = 0, at_lb = 0, plans = 0;
    for (int trial = 0; trial < 300; trial++) {
        build_random(&g_graph, 2 + rnd(60));
        size_t tot[3] = {0, 0, 0};
        for (int a = 0; a < 3; a++) {
            for (int flags = 0; flags < 4; flags++) {
                FePlanOptions o;
                fe_plan_options_v1(&o);
                o.algorithm  = (FePlanAlgo)algos[a];
                o.plan_input = flags & 1;
                o.in_place   = (flags >> 1) & 1;
                assert(fe_plan_memory_ws(&g_graph, &g_p2, &o, &g_ws) == FE_OK);
                assert_sound(&g_graph, &g_p2);
                assert(g_p2.total_activation_bytes >= g_p2.lower_bound_bytes);
                plans++;
                if (flags == 3) {
                    tot[a] = g_p2.total_activation_bytes;
                    if (a == 2 && tot[a] == g_p2.lower_bound_bytes) at_lb++;
                }
            }
        }
        /* the portfolio contains size-first-fit, so never loses to it */
        assert(tot[2] <= tot[1]);
        if (tot[2] < tot[0]) beat++;
        else if (tot[2] == tot[0]) ties++;
        else worse++;
    }
    printf("PASS test_random_soundness (%d plans sound; v2 vs v1: "
           "%d smaller, %d equal, %d larger; v2 at lower bound %d/300)\n",
           plans, beat, ties, worse, at_lb);
}

/* ---- a small conv net, built by hand ----------------------------- */

static unsigned char g_wbuf[1 << 16] __attribute__((aligned(64)));

/* input [1,2,64] -> conv1d(4,2,5,pad 2) -> relu -> flatten -> linear -> [1,3] */
static void build_convnet(FeGraph *g, FeArena *wa) {
    fe_graph_init(g);
    fe_arena_init(wa, g_wbuf, sizeof g_wbuf);
    int s_in[3] = {1, 2, 64}, s_w[3] = {4, 2, 5}, s_b[1] = {4};
    int s_c[3] = {1, 4, 64}, s_f[2] = {1, 256}, s_lw[2] = {256, 3};
    int s_lb[1] = {3}, s_o[2] = {1, 3};
    int in  = fe_graph_add_tensor(g, "in",  DTYPE_FLOAT32, 3, s_in, 0);
    int w   = fe_graph_add_tensor(g, "w",   DTYPE_FLOAT32, 3, s_w, 1);
    int b   = fe_graph_add_tensor(g, "b",   DTYPE_FLOAT32, 1, s_b, 1);
    int c   = fe_graph_add_tensor(g, "c",   DTYPE_FLOAT32, 3, s_c, 0);
    int r   = fe_graph_add_tensor(g, "r",   DTYPE_FLOAT32, 3, s_c, 0);
    int f   = fe_graph_add_tensor(g, "f",   DTYPE_FLOAT32, 2, s_f, 0);
    int lw  = fe_graph_add_tensor(g, "lw",  DTYPE_FLOAT32, 2, s_lw, 1);
    int lb  = fe_graph_add_tensor(g, "lb",  DTYPE_FLOAT32, 1, s_lb, 1);
    int out = fe_graph_add_tensor(g, "out", DTYPE_FLOAT32, 2, s_o, 0);
    int ci[3] = {in, w, b}, li[3] = {f, lw, lb};
    int n = fe_graph_add_node(g, "conv", FE_OP_CONV1D, ci, 3, &c, 1);
    g->nodes[n].attrs.conv1d.stride = 1;
    g->nodes[n].attrs.conv1d.pad = 2;
    fe_graph_add_node(g, "relu", FE_OP_RELU, &c, 1, &r, 1);
    fe_graph_add_node(g, "flat", FE_OP_FLATTEN, &r, 1, &f, 1);
    fe_graph_add_node(g, "fc", FE_OP_LINEAR, li, 3, &out, 1);
    assert(fe_graph_topo_sort(g) == FE_OK);

    unsigned s = 7u;
    for (int i = 0; i < g->n_tensors; i++) {
        FeTensorEntry *e = &g->tensors[i];
        if (!e->is_weight) continue;
        e->tensor = fe_arena_alloc_tensor(wa, e->dtype, e->ndim, e->shape);
        assert(e->tensor);
        float *d = (float *)e->tensor->data;
        for (int k = 0; k < fe_tensor_numel(e->tensor); k++) {
            s = s * 1664525u + 1013904223u;
            d[k] = ((float)(s >> 8) / 16777216.0f - 0.5f) * 0.5f;
        }
    }
}

static void test_workspace_planned(void) {
    FeArena wa;
    build_convnet(&g_graph, &wa);
    FePlanOptions o;
    fe_plan_options_default(&o);
    assert(fe_plan_memory_ws(&g_graph, &g_p2, &o, &g_ws) == FE_OK);
    assert_sound(&g_graph, &g_p2);
    int conv = g_graph.topo_order[0];
    /* untiled: rows C_in*K = 10, cols 64 -> 640 floats */
    assert(g_p2.ws_bytes[conv] == 640 * sizeof(float));
    assert(g_p2.ws_bytes[conv] ==
           fe_node_workspace_bytes(&g_graph, &g_graph.nodes[conv], 0, NULL));
    assert(g_p2.input_planned == 1);
    assert(g_p2.n_inplace == 2);          /* relu and flatten */
    size_t untiled = g_p2.total_activation_bytes;

    o.conv_tile = 8;                      /* (10 + 4) * 8 floats */
    assert(fe_plan_memory_ws(&g_graph, &g_p2, &o, &g_ws) == FE_OK);
    assert_sound(&g_graph, &g_p2);
    assert(g_p2.ws_bytes[conv] == 14 * 8 * sizeof(float));
    assert(g_p2.ws_tile[conv] == 8);
    assert(g_p2.total_activation_bytes < untiled);
    printf("PASS test_workspace_planned (untiled %zu B, tile 8 %zu B)\n",
           untiled, g_p2.total_activation_bytes);
}

static void test_budget(void) {
    FeArena wa;
    build_convnet(&g_graph, &wa);
    FePlanOptions o;
    fe_plan_options_default(&o);
    o.budget_bytes = 1;                   /* nothing fits */
    assert(fe_plan_memory_ws(&g_graph, &g_p2, &o, &g_ws) == FE_ERR_NOMEM);
    size_t smallest = fe_plan_required_arena(g_graph.n_tensors, &g_p2);
    o.budget_bytes = smallest;            /* exactly the smallest fits */
    assert(fe_plan_memory_ws(&g_graph, &g_p2, &o, &g_ws) == FE_OK);
    assert(fe_plan_required_arena(g_graph.n_tensors, &g_p2) <= smallest);
    assert_sound(&g_graph, &g_p2);
    printf("PASS test_budget (refuses below %zu B, fits at it)\n", smallest);
}

/* ---- end to end through FEMD ------------------------------------- */

static unsigned char g_femd[1 << 16] __attribute__((aligned(64)));
static unsigned char g_act[1 << 16]  __attribute__((aligned(64)));
static unsigned char g_lw[1 << 16]   __attribute__((aligned(64)));
static FeModel g_model;

static size_t save(const FeGraph *g, const FePlan *p) {
    FILE *f = tmpfile();
    assert(f);
    assert(fe_model_save(f, g, p, fe_graph_find_input(g),
                         fe_graph_find_output(g)) == FE_OK);
    long n = ftell(f);
    rewind(f);
    assert(n > 0 && (size_t)n <= sizeof g_femd);
    assert(fread(g_femd, 1, (size_t)n, f) == (size_t)n);
    fclose(f);
    return (size_t)n;
}

/* Run the saved artifact; return the arena peak and fill out[3]. */
static size_t run(size_t n, float out3[3]) {
    FeArena wa, aa;
    fe_arena_init(&wa, g_lw, sizeof g_lw);
    assert(fe_model_load_mem(g_femd, n, &wa, &g_model) == FE_OK);
    fe_arena_init(&aa, g_act, sizeof g_act);
    int s_in[3] = {1, 2, 64}, s_o[2] = {1, 3};
    FeTensor *in = fe_tensor_alloc(DTYPE_FLOAT32, 3, s_in);
    FeTensor *o  = fe_tensor_alloc(DTYPE_FLOAT32, 2, s_o);
    for (int i = 0; i < 128; i++) ((float *)in->data)[i] = sinf(0.1f * i);
    for (int r = 0; r < 3; r++)
        assert(fe_model_run(&g_model, &wa, &aa, in, o) == FE_OK);
    memcpy(out3, o->data, 3 * sizeof(float));
    fe_tensor_free(in);
    fe_tensor_free(o);
    return fe_arena_peak(&aa);
}

static void test_end_to_end_exact(void) {
    FeArena wa;
    float y1[3], y2[3], y3[3];

    build_convnet(&g_graph, &wa);
    assert(fe_plan_memory(&g_graph, &g_p1) == FE_OK);
    size_t n1 = save(&g_graph, &g_p1);
    assert(g_femd[4] == 1 && g_femd[5] == 0);   /* v1 plan -> version 1 */
    run(n1, y1);

    FePlanOptions o;
    fe_plan_options_default(&o);
    assert(fe_plan_memory_ws(&g_graph, &g_p2, &o, &g_ws) == FE_OK);
    size_t n2 = save(&g_graph, &g_p2);
    assert(g_femd[4] == 2);                      /* v2 plan -> version 2 */
    size_t peak = run(n2, y2);
    assert(peak == fe_plan_required_arena(g_graph.n_tensors, &g_p2));
    for (int k = 0; k < 3; k++) assert(y1[k] == y2[k]);

    o.conv_tile = 5;                             /* ragged last tile */
    assert(fe_plan_memory_ws(&g_graph, &g_p2, &o, &g_ws) == FE_OK);
    size_t n3 = save(&g_graph, &g_p2);
    size_t peak3 = run(n3, y3);
    assert(peak3 == fe_plan_required_arena(g_graph.n_tensors, &g_p2));
    assert(peak3 < peak);
    for (int k = 0; k < 3; k++) assert(fabsf(y1[k] - y3[k]) <= 1e-5f);

    /* A workspace shorter than the kernel needs must not load: the last
     * 12 bytes are the u64 byte count and u32 tile of the only one. */
    unsigned char *bytes = g_femd + n3 - 12;
    uint64_t wb;
    memcpy(&wb, bytes, 8);
    wb -= 4;
    memcpy(bytes, &wb, 8);
    FeArena wa2;
    fe_arena_init(&wa2, g_lw, sizeof g_lw);
    assert(fe_model_load_mem(g_femd, n3, &wa2, &g_model) == FE_ERR_SHAPE);

    printf("PASS test_end_to_end_exact (arena %zu B untiled, %zu B tiled, "
           "both == prediction; outputs match v1)\n", peak, peak3);
}

int main(void) {
    test_v1_mode_is_v1();
    test_random_soundness();
    test_workspace_planned();
    test_budget();
    test_end_to_end_exact();
    printf("All planner v2 tests passed.\n");
    return 0;
}
