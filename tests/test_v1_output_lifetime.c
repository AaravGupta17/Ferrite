/*
 * tests/test_v1_output_lifetime.c — the host engine's v1 plan must keep the
 * graph output live until fe_runtime_run copies it to the caller.
 *
 * The defect (R2): an OUTPUT node can be followed in topological order by
 * nodes nothing reads (a dead tail; fe_optimize would remove it, but
 * fe_runtime_run does not require optimisation). copy_output (exec_plan.c)
 * copies the OUTPUT node's input after the last step. The v1 planner
 * (fe_plan_memory, used by fe_runtime_run) ended that tensor's lifetime at
 * its last reader, so a dead-tail tensor could take its bytes, and the run
 * returned FE_OK with the dead tail's values instead of the output:
 *   x -> RELU -> c -> OUTPUT, c -> NEG -> d -> EXP -> e
 *   ran RELU, OUTPUT, NEG, EXP; e reused c's slot; y = 1 0.37 1 0.05
 *   instead of relu(x) = 0 1 0 3. fe_plan_verify accepted the plan: its
 *   lifetimes were self-consistent, only too short.
 *
 * The fix: v1 (fe_plan_memory and v1 options) keeps fe_graph_find_output's
 * tensor live to the last step, as v2 already did. That is the tensor
 * copy_output reads (same rule: OUTPUT node's input, else the last topo
 * node's first output). When the output is the last node's, or an OUTPUT
 * node is last, its lifetime already ends at the last step, so the plan is
 * unchanged.
 *
 * Per case: the run is correct (independent reference) twice; the host
 * plan's output lifetime ends at the last step and every other lifetime is
 * the natural one (producer step .. last reader); no tensor that starts
 * after the output's last reader shares a byte with it; fe_plan_verify
 * accepts; fe_plan_memory and v1 options give identical plans; the plan
 * fits the arena; v2 still keeps the output live to the end. Dead-tail
 * cases also replay the pre-fix plan (output lifetime cut at its last
 * reader, the dead tail's last tensor on the output's bytes): fe_plan_verify
 * accepts it and the run is wrong, so the graphs reproduce the defect.
 * Controls (output already last) must have a natural output lifetime, i.e.
 * the fix does not change their plan.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../planner/memory_planner.h"
#include "../runtime/engine.h"

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { g_fail++; printf("  FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

static FeGraph g;
static FeRuntime rt;
static FePlan p1, p1x, p2;
static FePlanWorkspace ws;
static unsigned char wbuf[1 << 16] __attribute__((aligned(64)));
static unsigned char abuf[1 << 16] __attribute__((aligned(64)));
#define REF_T 32     /* tensors per test graph */
#define REF_N 1024   /* elements per tensor */
static float ref[REF_T][REF_N];

static int T(const char *nm, int d0, int d1, int is_w) {
    const int sh[2] = {d0, d1};
    return fe_graph_add_tensor(&g, nm, DTYPE_FLOAT32, d1 ? 2 : 1, sh, is_w);
}
static void N(const char *nm, FeOpType op, int a, int b, int out) {
    const int in[2] = {a, b};
    const int o[1] = {out};
    fe_graph_add_node(&g, nm, op, in, b < 0 ? 1 : 2, o, out < 0 ? 0 : 1);
}

static size_t numel(int t) {
    size_t n = 1;
    for (int i = 0; i < g.tensors[t].ndim; i++) n *= (size_t)g.tensors[t].shape[i];
    return n;
}

/* Independent reference: every node evaluated in topo order on plain
 * arrays, never touching the arena. */
static void reference(int x, const float *xv) {
    if (g.n_tensors > REF_T) { printf("  reference: %d tensors\n", g.n_tensors); exit(2); }
    for (int t = 0; t < g.n_tensors; t++)
        if (numel(t) > REF_N) { printf("  reference: t%d too large\n", t); exit(2); }
    memcpy(ref[x], xv, numel(x) * sizeof(float));
    for (int t = 0; t < g.n_tensors; t++)
        if (g.tensors[t].is_weight)
            memcpy(ref[t], g.tensors[t].tensor->data, numel(t) * sizeof(float));
    for (int s = 0; s < g.n_nodes; s++) {
        const FeNode *n = &g.nodes[g.topo_order[s]];
        if (n->op == FE_OP_OUTPUT) continue;
        const int a = n->inputs[0], o = n->outputs[0];
        const size_t k = numel(o);
        for (size_t i = 0; i < k; i++) {
            const float v = ref[a][i];
            switch (n->op) {
            case FE_OP_RELU:    ref[o][i] = v > 0 ? v : 0; break;
            case FE_OP_NEG:     ref[o][i] = -v; break;
            case FE_OP_EXP:     ref[o][i] = expf(v); break;
            case FE_OP_SIGMOID: ref[o][i] = 1.0f / (1.0f + expf(-v)); break;
            case FE_OP_ADD:     ref[o][i] = v + ref[n->inputs[1]][i]; break;
            case FE_OP_MATMUL: {
                const int K = g.tensors[a].shape[1], M = g.tensors[o].shape[1];
                const int b = n->inputs[1];
                float acc = 0;
                for (int j = 0; j < K; j++) acc += ref[a][j] * ref[b][(size_t)j * M + i];
                ref[o][i] = acc;
                break;
            }
            default: printf("  reference: op %d not modelled\n", (int)n->op); exit(2);
            }
        }
    }
}

/* Step of a tensor's producer, and its last reader (or the producer). */
static int natural_last(int t, int *first) {
    int f = -1, l = -1;
    for (int s = 0; s < g.n_nodes; s++) {
        const FeNode *n = &g.nodes[g.topo_order[s]];
        for (int o = 0; o < n->n_outputs; o++) if (n->outputs[o] == t && f < 0) f = l = s;
        for (int i = 0; i < n->n_inputs; i++) if (n->inputs[i] == t && f >= 0) l = s;
    }
    if (first) *first = f;
    return l;
}

static const FeTensorLifetime *lt_of(const FePlan *p, int t) {
    for (int i = 0; i < p->n_lifetimes; i++)
        if (p->lifetimes[i].tensor_idx == t) return &p->lifetimes[i];
    return NULL;
}

static int plans_equal(const FePlan *a, const FePlan *b) {
    if (a->n_lifetimes != b->n_lifetimes ||
        a->total_activation_bytes != b->total_activation_bytes) return 0;
    for (int i = 0; i < a->n_lifetimes; i++) {
        const FeTensorLifetime *x = &a->lifetimes[i], *y = &b->lifetimes[i];
        if (x->tensor_idx != y->tensor_idx || x->first_use != y->first_use ||
            x->last_use != y->last_use || x->size_bytes != y->size_bytes ||
            a->offsets[x->tensor_idx] != b->offsets[y->tensor_idx]) return 0;
    }
    return 1;
}

static int run_once(int x, const float *xv, int out, float *y) {
    FeTensor *in = fe_tensor_alloc(DTYPE_FLOAT32, g.tensors[x].ndim, g.tensors[x].shape);
    FeTensor *o = fe_tensor_alloc(DTYPE_FLOAT32, g.tensors[out].ndim, g.tensors[out].shape);
    memcpy(in->data, xv, numel(x) * sizeof(float));
    memset(o->data, 0x5A, o->nbytes);
    const FeStatus s = fe_runtime_run(&rt, in, o);
    memcpy(y, o->data, numel(out) * sizeof(float));
    fe_tensor_free(in);
    fe_tensor_free(o);
    return (int)s;
}

static int close_to_ref(int out, const float *y) {
    for (size_t i = 0; i < numel(out); i++)
        if (fabsf(y[i] - ref[out][i]) > 1e-5f * (1.0f + fabsf(ref[out][i]))) return 0;
    return 1;
}

static void print_y(const char *tag, int out, const float *y) {
    printf("    %s:", tag);
    for (size_t i = 0; i < numel(out) && i < 8; i++) printf(" %g", y[i]);
    printf("\n");
}

/* dead_tail: the output's natural lifetime ends before the last step. */
static void check(const char *name, int x, int out, int dead_tail) {
    printf("%s\n", name);
    CHECK(fe_graph_topo_sort(&g) == FE_OK, "topo sort");
    CHECK(fe_graph_find_output(&g) == out, "find_output = t%d, want t%d",
          fe_graph_find_output(&g), out);
    memset(&rt, 0, sizeof rt);
    FeStatus s = fe_runtime_init(&rt, &g, wbuf, sizeof wbuf, abuf, sizeof abuf);
    if (s == FE_OK) s = fe_runtime_alloc_weights(&rt);
    CHECK(s == FE_OK, "runtime init: %d", (int)s);
    if (s != FE_OK) return;
    for (int t = 0, k = 0; t < g.n_tensors; t++) {
        if (!g.tensors[t].is_weight) continue;
        float *w = g.tensors[t].tensor->data;
        for (size_t i = 0; i < numel(t); i++, k++) w[i] = 0.05f * (float)((k % 7) - 3);
    }
    float xv[64], y[64];
    for (size_t i = 0; i < numel(x); i++) xv[i] = (i % 2 ? 0.5f : -0.75f) * (float)(1 + i % 5);
    reference(x, xv);

    for (int r = 0; r < 2; r++) {
        const int rs = run_once(x, xv, out, y);
        CHECK(rs == FE_OK, "run %d: status %d", r, rs);
        CHECK(close_to_ref(out, y), "run %d: output differs from the reference", r);
        if (rs != FE_OK || !close_to_ref(out, y)) print_y("got", out, y);
    }

    const FePlan *hp = &rt.exec.plan;
    const int last = g.n_nodes - 1;
    int of, onat = natural_last(out, &of);
    const FeTensorLifetime *ol = lt_of(hp, out);
    CHECK(ol && ol->first_use == of && ol->last_use == last,
          "output lifetime [%d,%d], want [%d,%d]", ol ? ol->first_use : -1,
          ol ? ol->last_use : -1, of, last);
    CHECK(dead_tail ? onat < last : onat == last,
          "natural output end %d vs last step %d: case is not a %s", onat, last,
          dead_tail ? "dead-tail case" : "control");
    for (int i = 0; i < hp->n_lifetimes; i++) {
        const FeTensorLifetime *l = &hp->lifetimes[i];
        if (l->tensor_idx == out) continue;
        int f, nl = natural_last(l->tensor_idx, &f);
        CHECK(l->first_use == f && l->last_use == nl, "t%d lifetime [%d,%d], natural [%d,%d]",
              l->tensor_idx, l->first_use, l->last_use, f, nl);
        if (ol && l->first_use > onat) {
            const size_t a = hp->offsets[out], b = hp->offsets[l->tensor_idx];
            CHECK(a + (size_t)ol->size_bytes <= b || b + (size_t)l->size_bytes <= a,
                  "t%d (from step %d) shares bytes with the output", l->tensor_idx, l->first_use);
        }
    }
    CHECK(fe_plan_verify(&g, hp) == FE_OK, "fe_plan_verify refuses the host plan");
    CHECK(fe_plan_required_arena(g.n_tensors, hp) <= sizeof abuf, "plan exceeds the arena");

    FePlanOptions o;
    CHECK(fe_plan_memory(&g, &p1) == FE_OK && plans_equal(&p1, hp),
          "fe_plan_memory differs from the host plan");
    fe_plan_options_v1(&o);
    CHECK(fe_plan_memory_ws(&g, &p1x, &o, &ws) == FE_OK && plans_equal(&p1, &p1x),
          "v1 options differ from fe_plan_memory");
    fe_plan_options_default(&o);
    CHECK(fe_plan_memory_ws(&g, &p2, &o, &ws) == FE_OK, "v2 plan");
    const FeTensorLifetime *o2 = lt_of(&p2, out);
    CHECK(o2 && o2->last_use == last, "v2 output lifetime ends at %d", o2 ? o2->last_use : -1);
    CHECK(fe_plan_verify(&g, &p2) == FE_OK, "fe_plan_verify refuses the v2 plan");

    if (dead_tail && ol) {
        /* Replay the pre-fix plan: the output's lifetime cut at its last
         * reader and the last dead-tail tensor placed on its bytes. */
        const int victim = g.nodes[g.topo_order[last]].outputs[0];
        FePlan *ep = &rt.exec.plan;
        FeTensorLifetime *eol = (FeTensorLifetime *)lt_of(ep, out);
        const FeTensorLifetime *vl = lt_of(ep, victim);
        CHECK(vl && vl->size_bytes <= eol->size_bytes, "victim t%d does not fit", victim);
        eol->last_use = onat;
        ep->offsets[victim] = ep->offsets[out];
        CHECK(fe_plan_verify(&g, ep) == FE_OK, "pre-fix plan: fe_plan_verify refuses it");
        const int rs = run_once(x, xv, out, y);
        CHECK(rs == FE_OK && !close_to_ref(out, y),
              "pre-fix plan: status %d, output %s (expected FE_OK with wrong output)", rs,
              close_to_ref(out, y) ? "correct" : "wrong");
        print_y("pre-fix plan replay (wrong)", out, y);
    }
}

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    setvbuf(stdout, NULL, _IONBF, 0);
    int x, c, d, e, f, h, i, k, w1, w2;

    /* R2: x -> RELU -> c -> OUTPUT; c -> NEG -> d -> EXP -> e. */
    fe_graph_init(&g);
    x = T("x", 4, 0, 0); c = T("c", 4, 0, 0); d = T("d", 4, 0, 0); e = T("e", 4, 0, 0);
    N("relu", FE_OP_RELU, x, -1, c);
    N("output", FE_OP_OUTPUT, c, -1, -1);
    N("neg", FE_OP_NEG, c, -1, d);
    N("exp", FE_OP_EXP, d, -1, e);
    check("R2: OUTPUT node followed by a two-node dead tail", x, c, 1);

    /* Five dead-tail nodes, one of them a second branch off the output. */
    fe_graph_init(&g);
    x = T("x", 4, 0, 0); c = T("c", 4, 0, 0); d = T("d", 4, 0, 0); e = T("e", 4, 0, 0);
    f = T("f", 4, 0, 0); h = T("h", 4, 0, 0); i = T("i", 4, 0, 0);
    N("relu", FE_OP_RELU, x, -1, c);
    N("output", FE_OP_OUTPUT, c, -1, -1);
    N("neg", FE_OP_NEG, c, -1, d);
    N("exp", FE_OP_EXP, c, -1, e);
    N("add", FE_OP_ADD, d, e, f);
    N("sig", FE_OP_SIGMOID, f, -1, h);
    N("neg2", FE_OP_NEG, h, -1, i);
    check("multiple dead-tail nodes", x, c, 1);

    /* Dead tail with sizes other than the output's: c is [1,16] (64 B),
     * d and e are [1,32] (128 B), f and h are [1,4] (16 B). */
    fe_graph_init(&g);
    x = T("x", 1, 16, 0); c = T("c", 1, 16, 0); w1 = T("w1", 16, 32, 1);
    d = T("d", 1, 32, 0); e = T("e", 1, 32, 0); w2 = T("w2", 32, 4, 1);
    f = T("f", 1, 4, 0); h = T("h", 1, 4, 0);
    N("relu", FE_OP_RELU, x, -1, c);
    N("output", FE_OP_OUTPUT, c, -1, -1);
    N("mm1", FE_OP_MATMUL, c, w1, d);
    N("relu2", FE_OP_RELU, d, -1, e);
    N("mm2", FE_OP_MATMUL, e, w2, f);
    N("neg", FE_OP_NEG, f, -1, h);
    check("dead tail with different output sizes", x, c, 1);

    /* Controls. Output produced by the final node, no OUTPUT node. */
    fe_graph_init(&g);
    x = T("x", 4, 0, 0); c = T("c", 4, 0, 0); d = T("d", 4, 0, 0); e = T("e", 4, 0, 0);
    N("relu", FE_OP_RELU, x, -1, c);
    N("neg", FE_OP_NEG, c, -1, d);
    N("exp", FE_OP_EXP, d, -1, e);
    check("control: output produced by the final node", x, e, 0);

    /* OUTPUT node and no dead tail. */
    fe_graph_init(&g);
    x = T("x", 4, 0, 0); c = T("c", 4, 0, 0); d = T("d", 4, 0, 0);
    N("relu", FE_OP_RELU, x, -1, c);
    N("neg", FE_OP_NEG, c, -1, d);
    N("output", FE_OP_OUTPUT, d, -1, -1);
    check("control: OUTPUT node, no dead tail", x, d, 0);

    /* No explicit OUTPUT node, branches joining before the last node. */
    fe_graph_init(&g);
    x = T("x", 1, 16, 0); c = T("c", 1, 16, 0); d = T("d", 1, 16, 0);
    e = T("e", 1, 16, 0); w1 = T("w1", 16, 4, 1); k = T("k", 1, 4, 0); f = T("f", 1, 4, 0);
    N("relu", FE_OP_RELU, x, -1, c);
    N("neg", FE_OP_NEG, x, -1, d);
    N("add", FE_OP_ADD, c, d, e);
    N("mm", FE_OP_MATMUL, e, w1, k);
    N("sig", FE_OP_SIGMOID, k, -1, f);
    check("control: no OUTPUT node, branching graph", x, f, 0);

    if (g_fail) { printf("test_v1_output_lifetime: %d FAILED\n", g_fail); return 1; }
    printf("test_v1_output_lifetime: all passed\n");
    return 0;
}
