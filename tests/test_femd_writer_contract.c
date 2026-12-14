/*
 * tests/test_femd_writer_contract.c — fe_model_save writes only artifacts
 * fe_model_load accepts, and a refused save writes nothing.
 *
 * Before: the writer refused a few structures up front (NEW-2/5/5B) and
 * otherwise serialized whatever it was given, field by field, straight to
 * the caller's stream. A plan the loader refuses (overlapping live tensors,
 * a workspace on a live tensor, duplicate or made-up lifetimes, a slot past
 * the data region) was written and reported FE_OK; a few refusals (a weight
 * with no data, a bad rank) were found mid-stream after the header was
 * already out. And the caller's out_tidx was written as given (R1): with a
 * v1 plan, x -> RELU -> c, x -> NEG -> b saved with out_tidx = c put b on
 * c's bytes; the hardened loader refused the artifact, an unhardened one
 * returned -x as the output.
 *
 * Now: out_tidx must be fe_graph_find_output(g) (FE_ERR_SHAPE otherwise),
 * and the artifact is serialized into memory and parsed by the loader's own
 * validation before one byte reaches the stream.
 *
 * Also: every node output must have a lifetime (cases 11, 11b, 11c); fields
 * written as one byte (op, dtype, is_weight) must hold a value that byte
 * carries, and a weight's bound tensor its entry's dtype (13a-13f); the
 * input's rank is checked before its shape is read (14).
 *
 * Every save here goes to a stream that already holds a 7-byte prefix (so a
 * version-2 artifact's weight padding is computed off a non-zero, unaligned
 * position). A refused save must return the exact status, leave the stream
 * at exactly the prefix (length and bytes), and leave the graph, the plan
 * and every weight byte unchanged. An accepted save must leave the prefix
 * intact and append an artifact that the hardened loader loads and whose
 * output matches the in-memory model run by fe_runtime_run, bit for bit,
 * twice.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../planner/memory_planner.h"
#include "../runtime/engine.h"
#include "../runtime/model_ser.h"

static int g_fail, g_cases;
#define CHECK(c, ...) do { if (!(c)) { g_fail++; printf("  FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

static FeGraph g, snap_g;
static FePlan plan, bad, snap_p;
static FePlanWorkspace ws;
static FeRuntime rt;
static FeModel m;
static unsigned char wbuf[1 << 18] __attribute__((aligned(64)));
static unsigned char abuf[1 << 18] __attribute__((aligned(64)));
static unsigned char wbuf2[1 << 18] __attribute__((aligned(64)));
static unsigned char abuf2[1 << 18] __attribute__((aligned(64)));
static unsigned char art[1 << 18] __attribute__((aligned(64)));
static float host_out[256], xv[256];
static int tx, tout;

static const unsigned char PREFIX[7] = {'p', 'r', 'e', 'f', 'i', 'x', 0x5A};

/* --- graph construction ------------------------------------------------ */

static int T(const char *nm, int nd, int d0, int d1, int d2, int is_w) {
    const int sh[3] = {d0, d1, d2};
    return fe_graph_add_tensor(&g, nm, DTYPE_FLOAT32, nd, sh, is_w);
}
static void N(const char *nm, FeOpType op, int a, int b, int c, int out) {
    const int in[3] = {a, b, c};
    const int ni = b < 0 ? 1 : c < 0 ? 2 : 3;
    fe_graph_add_node(&g, nm, op, in, ni, &out, 1);
}
static size_t numel(int t) {
    size_t n = 1;
    for (int i = 0; i < g.tensors[t].ndim; i++) n *= (size_t)g.tensors[t].shape[i];
    return n;
}

/* Allocates and fills the weights, runs the in-memory model once through
 * fe_runtime_run (the reference), and leaves the graph topo-sorted. */
static void finish(void) {
    FeStatus s = fe_graph_topo_sort(&g);
    memset(&rt, 0, sizeof rt);
    if (s == FE_OK) s = fe_runtime_init(&rt, &g, wbuf, sizeof wbuf, abuf, sizeof abuf);
    if (s == FE_OK) s = fe_runtime_alloc_weights(&rt);
    if (s != FE_OK) { printf("setup: %d\n", (int)s); exit(2); }
    for (int t = 0, k = 0; t < g.n_tensors; t++) {
        if (!g.tensors[t].is_weight) continue;
        float *w = g.tensors[t].tensor->data;
        for (size_t i = 0; i < numel(t); i++, k++) w[i] = 0.03f * (float)((k % 9) - 4);
    }
    for (size_t i = 0; i < numel(tx); i++) xv[i] = 0.4f * (float)((int)(i % 7) - 3);
    tout = fe_graph_find_output(&g);
    FeTensor *in = fe_tensor_alloc(DTYPE_FLOAT32, g.tensors[tx].ndim, g.tensors[tx].shape);
    FeTensor *o = fe_tensor_alloc(DTYPE_FLOAT32, g.tensors[tout].ndim, g.tensors[tout].shape);
    memcpy(in->data, xv, in->nbytes);
    s = fe_runtime_run(&rt, in, o);
    if (s != FE_OK) { printf("setup: host run %d\n", (int)s); exit(2); }
    memcpy(host_out, o->data, o->nbytes);
    fe_tensor_free(in);
    fe_tensor_free(o);
}

/* x[1,16] -> RELU -> c; x -> NEG -> b (last node, the graph output). */
static int c_branch;
static void gb_branch(void) {
    fe_graph_init(&g);
    tx = T("x", 2, 1, 16, 0, 0);
    c_branch = T("c", 2, 1, 16, 0, 0);
    int b = T("b", 2, 1, 16, 0, 0);
    N("relu", FE_OP_RELU, tx, -1, -1, c_branch);
    N("neg", FE_OP_NEG, tx, -1, -1, b);
    finish();
}

/* x[1,16] -> MATMUL w1 -> a -> RELU -> r -> MATMUL w2 -> c[1,8] -> EXP -> e.
 * RELU and EXP are in-place eligible under v2. `orphan` adds a [1,16]
 * tensor nothing produces or reads. */
static int c_a, c_r, c_c, c_w1, c_orphan;
static void gb_chain(int orphan) {
    fe_graph_init(&g);
    tx = T("x", 2, 1, 16, 0, 0);
    c_w1 = T("w1", 2, 16, 16, 0, 1);
    c_a = T("a", 2, 1, 16, 0, 0);
    c_r = T("r", 2, 1, 16, 0, 0);
    int w2 = T("w2", 2, 16, 8, 0, 1);
    c_c = T("c", 2, 1, 8, 0, 0);
    int e = T("e", 2, 1, 8, 0, 0);
    c_orphan = orphan ? T("z", 2, 1, 16, 0, 0) : -1;
    N("mm1", FE_OP_MATMUL, tx, c_w1, -1, c_a);
    N("relu", FE_OP_RELU, c_a, -1, -1, c_r);
    N("mm2", FE_OP_MATMUL, c_r, w2, -1, c_c);
    N("exp", FE_OP_EXP, c_c, -1, -1, e);
    finish();
    /* fe_runtime_run re-infers every produced shape and clears the rest;
     * give the orphan its declared shape back. */
    if (orphan) {
        g.tensors[c_orphan].ndim = 2;
        g.tensors[c_orphan].shape[0] = 1;
        g.tensors[c_orphan].shape[1] = 16;
    }
}

/* x[1,1,8] -> CONV1D w[2,1,3] -> a[1,2,6] -> RELU -> b. */
static int k_conv_step, k_a;
static void gb_conv(void) {
    fe_graph_init(&g);
    tx = T("x", 3, 1, 1, 8, 0);
    int w = T("w", 3, 2, 1, 3, 1);
    k_a = T("a", 3, 1, 2, 6, 0);
    int b = T("b", 3, 1, 2, 6, 0);
    N("conv", FE_OP_CONV1D, tx, w, -1, k_a);
    g.nodes[0].attrs.conv1d.stride = 1;
    N("relu", FE_OP_RELU, k_a, -1, -1, b);
    finish();
    k_conv_step = -1;
    for (int s = 0; s < g.n_nodes; s++)
        if (g.nodes[g.topo_order[s]].op == FE_OP_CONV1D) k_conv_step = s;
}

/* x[1,16] -> RELU -> a; a -> EXP -> c; ADD(a, c) -> b. */
static int d_a, d_c;
static void gb_add(void) {
    fe_graph_init(&g);
    tx = T("x", 2, 1, 16, 0, 0);
    d_a = T("a", 2, 1, 16, 0, 0);
    d_c = T("c", 2, 1, 16, 0, 0);
    int b = T("b", 2, 1, 16, 0, 0);
    N("relu", FE_OP_RELU, tx, -1, -1, d_a);
    N("exp", FE_OP_EXP, d_a, -1, -1, d_c);
    N("add", FE_OP_ADD, d_a, d_c, -1, b);
    finish();
}

/* x[1,16] -> RELU -> NEG -> EXP -> SIGMOID: v1 reuses dead slots. */
static void gb_unary(void) {
    fe_graph_init(&g);
    tx = T("x", 2, 1, 16, 0, 0);
    int a = T("a", 2, 1, 16, 0, 0), b = T("b", 2, 1, 16, 0, 0);
    int c = T("c", 2, 1, 16, 0, 0), d = T("d", 2, 1, 16, 0, 0);
    N("relu", FE_OP_RELU, tx, -1, -1, a);
    N("neg", FE_OP_NEG, a, -1, -1, b);
    N("exp", FE_OP_EXP, b, -1, -1, c);
    N("sig", FE_OP_SIGMOID, c, -1, -1, d);
    finish();
}

/* x[1,16] -> GELU_ERF -> a -> NEG -> b: the highest operator the format
 * carries (FE_OP_GELU_ERF), at the edge of the writer's op range check. */
static void gb_gelu(void) {
    fe_graph_init(&g);
    tx = T("x", 2, 1, 16, 0, 0);
    int a = T("a", 2, 1, 16, 0, 0), b = T("b", 2, 1, 16, 0, 0);
    N("gelu", FE_OP_GELU_ERF, tx, -1, -1, a);
    N("neg", FE_OP_NEG, a, -1, -1, b);
    finish();
}

/* --- planning ---------------------------------------------------------- */

enum { P_V1, P_V1OPT, P_V2, P_V2A4 };
static void plan_as(int kind) {
    FePlanOptions o;
    FeStatus s;
    if (kind == P_V1) s = fe_plan_memory(&g, &plan);
    else {
        if (kind == P_V1OPT) fe_plan_options_v1(&o);
        else fe_plan_options_default(&o);
        if (kind == P_V2A4) o.align = 4;
        s = fe_plan_memory_ws(&g, &plan, &o, &ws);
    }
    if (s != FE_OK || fe_plan_verify(&g, &plan) != FE_OK) { printf("setup: plan %d\n", (int)s); exit(2); }
}

static int lt_index(const FePlan *p, int t) {
    for (int i = 0; i < p->n_lifetimes; i++) if (p->lifetimes[i].tensor_idx == t) return i;
    return -1;
}

/* --- save, check, round trip -------------------------------------------- */

static uint64_t weight_digest(void) {
    uint64_t h = 1469598103934665603ull;
    for (int t = 0; t < g.n_tensors; t++) {
        const FeTensor *w = g.tensors[t].tensor;
        if (!g.tensors[t].is_weight || !w || !w->data) continue;
        for (size_t i = 0; i < w->nbytes; i++) { h ^= ((const unsigned char *)w->data)[i]; h *= 1099511628211ull; }
    }
    return h;
}

/* Saves `p` after PREFIX; returns the status and the appended artifact
 * (art, *n). Checks the prefix and that graph, plan and weights are
 * unchanged. */
static FeStatus save(const FePlan *p, int out, size_t *n) {
    FILE *f = tmpfile();
    if (!f) { printf("tmpfile failed\n"); exit(2); }
    fwrite(PREFIX, 1, sizeof PREFIX, f);
    memcpy(&snap_g, &g, sizeof g);
    memcpy(&snap_p, p, sizeof *p);
    const uint64_t wd = weight_digest();
    const FeStatus s = fe_model_save(f, &g, p, tx, out);
    fflush(f);
    const long end = ftell(f);
    CHECK(memcmp(&snap_g, &g, sizeof g) == 0, "graph changed by fe_model_save");
    CHECK(memcmp(&snap_p, p, sizeof *p) == 0, "plan changed by fe_model_save");
    CHECK(weight_digest() == wd, "weight bytes changed by fe_model_save");
    static unsigned char back[sizeof art + sizeof PREFIX];
    *n = 0;
    if (end < (long)sizeof PREFIX || (size_t)end > sizeof back) {
        CHECK(0, "stream length %ld", end);
    } else {
        rewind(f);
        const size_t got = fread(back, 1, (size_t)end, f);
        CHECK(got == (size_t)end, "read back %zu of %ld", got, end);
        CHECK(memcmp(back, PREFIX, sizeof PREFIX) == 0, "prefix bytes changed");
        *n = (size_t)end - sizeof PREFIX;
        memcpy(art, back + sizeof PREFIX, *n);
    }
    fclose(f);
    return s;
}

static void refused(const char *name, const FePlan *p, int out, FeStatus want) {
    g_cases++;
    size_t n;
    const FeStatus s = save(p, out, &n);
    CHECK(s == want, "%s: status %d, want %d", name, (int)s, (int)want);
    CHECK(n == 0, "%s: %zu bytes written to the stream", name, n);
    printf("  refused  %-58s status %d, stream unchanged\n", name, (int)s);
}

static void accepted(const char *name, const FePlan *p) {
    g_cases++;
    size_t n;
    const FeStatus s = save(p, tout, &n);
    CHECK(s == FE_OK, "%s: save status %d", name, (int)s);
    if (s != FE_OK) return;
    FeArena wa, aa;
    fe_arena_init(&wa, wbuf2, sizeof wbuf2);
    FeStatus l = fe_model_load_mem(art, n, &wa, &m);
    CHECK(l == FE_OK, "%s: load status %d", name, (int)l);
    if (l != FE_OK) return;
    CHECK(m.out_tidx == tout && m.in_tidx == tx, "%s: header indices", name);
    FeTensor *in = fe_tensor_alloc(DTYPE_FLOAT32, g.tensors[tx].ndim, g.tensors[tx].shape);
    FeTensor *o = fe_tensor_alloc(DTYPE_FLOAT32, g.tensors[tout].ndim, g.tensors[tout].shape);
    memcpy(in->data, xv, in->nbytes);
    for (int r = 0; r < 2; r++) {
        fe_arena_init(&aa, abuf2, sizeof abuf2);
        memset(o->data, 0x5A, o->nbytes);
        l = fe_model_run(&m, &wa, &aa, in, o);
        CHECK(l == FE_OK, "%s: run %d status %d", name, r, (int)l);
        CHECK(l == FE_OK && memcmp(o->data, host_out, o->nbytes) == 0,
              "%s: run %d output differs from the in-memory model", name, r);
    }
    printf("  accepted %-58s %zu B (v%u), loads, runs = in-memory model\n", name, n,
           (unsigned)(art[4] | art[5] << 8));
    fe_tensor_free(in);
    fe_tensor_free(o);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);

    printf("R1 / output selection\n");
    gb_branch();
    plan_as(P_V1);
    refused("1  R1: v1 plan, out_tidx = c (not the graph output)", &plan, c_branch, FE_ERR_SHAPE);
    accepted("2  control: v1 plan, out_tidx = fe_graph_find_output", &plan);
    plan_as(P_V2);
    refused("1b R1: v2 plan, out_tidx = c", &plan, c_branch, FE_ERR_SHAPE);
    accepted("2b control: v2 plan, out_tidx = fe_graph_find_output", &plan);
    refused("1c R1: out_tidx = the graph input", &plan, tx, FE_ERR_SHAPE);
    bad = plan;                         /* c is a dead tail: written, never read */
    {
        const int k = lt_index(&bad, c_branch);
        bad.lifetimes[k] = bad.lifetimes[--bad.n_lifetimes];
        bad.offsets[c_branch] = SIZE_MAX;
    }
    refused("11c dead-tail output with no plan lifetime", &bad, tout, FE_ERR_SHAPE);

    printf("overlap and lifetimes\n");
    gb_chain(0);
    plan_as(P_V1);
    bad = plan;                         /* r and c both live at mm2's step */
    bad.offsets[c_c] = bad.offsets[c_r];
    refused("3  two tensors live together on the same bytes", &bad, tout, FE_ERR_SHAPE);
    bad = plan;
    bad.lifetimes[bad.n_lifetimes++] = plan.lifetimes[0];
    refused("5a duplicate lifetime", &bad, tout, FE_ERR_SHAPE);
    bad = plan;
    bad.lifetimes[bad.n_lifetimes].tensor_idx = c_w1;
    bad.lifetimes[bad.n_lifetimes].first_use = 0;
    bad.lifetimes[bad.n_lifetimes].last_use = 0;
    bad.lifetimes[bad.n_lifetimes++].size_bytes = 16 * 16 * 4;
    bad.offsets[c_w1] = 0;
    bad.total_activation_bytes = bad.total_activation_bytes > 1024 ? bad.total_activation_bytes : 1024;
    refused("5b made-up lifetime on a weight", &bad, tout, FE_ERR_SHAPE);
    bad = plan;
    bad.lifetimes[bad.n_lifetimes].tensor_idx = tx;
    bad.lifetimes[bad.n_lifetimes].first_use = 0;
    bad.lifetimes[bad.n_lifetimes].last_use = 0;
    bad.lifetimes[bad.n_lifetimes++].size_bytes = 64;
    bad.offsets[tx] = 0;
    refused("5c made-up lifetime on an unplanned graph input (v1, no feed)", &bad, tout, FE_ERR_SHAPE);
    bad = plan;
    bad.lifetimes[lt_index(&bad, c_a)].size_bytes = 32;
    refused("12a lifetime size_bytes differs from the shape", &bad, tout, FE_ERR_SHAPE);
    bad = plan;
    bad.offsets[c_c] = bad.total_activation_bytes;
    refused("12b slot past the data region", &bad, tout, FE_ERR_SHAPE);
    bad = plan;
    bad.offsets[c_c] += 2;
    bad.total_activation_bytes += 64;
    refused("12c misaligned FLOAT32 slot", &bad, tout, FE_ERR_SHAPE);
    {   /* A weight with no data: found mid-serialization before, now
         * before anything is written. */
        void *keep = g.tensors[c_w1].tensor->data;
        g.tensors[c_w1].tensor->data = NULL;
        refused("12d weight with no data", &plan, tout, FE_ERR_NULL);
        g.tensors[c_w1].tensor->data = keep;
        const size_t kn = g.tensors[c_w1].tensor->nbytes;
        g.tensors[c_w1].tensor->nbytes = kn - 4;
        refused("12e weight nbytes disagrees with its shape", &plan, tout, FE_ERR_SHAPE);
        g.tensors[c_w1].tensor->nbytes = kn;
    }
    {   /* Every tensor a node produces needs a lifetime. Without one, the
         * graph output was allocated after the data region at run time (a
         * fallback no planner needed, outside fe_plan_required_arena), and
         * an intermediate had no storage at all: its producer failed with
         * FE_ERR_NULL on every run. Removing a lifetime only removes
         * overlap checks, so nothing else can refuse these. */
        bad = plan;
        int k = lt_index(&bad, tout);
        bad.lifetimes[k] = bad.lifetimes[--bad.n_lifetimes];
        bad.offsets[tout] = SIZE_MAX;
        refused("11 graph output with no plan lifetime", &bad, tout, FE_ERR_SHAPE);
        bad = plan;
        k = lt_index(&bad, c_a);
        bad.lifetimes[k] = bad.lifetimes[--bad.n_lifetimes];
        bad.offsets[c_a] = SIZE_MAX;
        refused("11b intermediate with no plan lifetime", &bad, tout, FE_ERR_SHAPE);
    }
    printf("one-byte fields\n");
    {   /* Values a uint8_t cast turned into other valid values. The relu
         * node is node 1 (mm1, relu, mm2, exp). */
        FeNode *nr = &g.nodes[1];
        CHECK(nr->op == FE_OP_RELU, "chain node 1 is not the RELU");
        nr->op = (FeOpType)260;
        refused("13a op 260 (low byte 4 = RELU)", &plan, tout, FE_ERR_SHAPE);
        nr->op = (FeOpType)-252;
        refused("13b op -252 (low byte 4 = RELU)", &plan, tout, FE_ERR_SHAPE);
        nr->op = FE_OP_RELU;
        g.tensors[c_a].dtype = (FeDtype)259;
        refused("13c activation dtype 259 (low byte 3 = FLOAT64)", &plan, tout, FE_ERR_DTYPE);
        g.tensors[c_a].dtype = DTYPE_FLOAT32;
        g.tensors[c_w1].dtype = (FeDtype)256;
        refused("13d weight dtype 256 over a FLOAT32 tensor", &plan, tout, FE_ERR_DTYPE);
        g.tensors[c_w1].dtype = DTYPE_INT8;
        refused("13e weight entry INT8, bound tensor FLOAT32", &plan, tout, FE_ERR_DTYPE);
        g.tensors[c_w1].dtype = DTYPE_FLOAT32;
        g.tensors[c_w1].is_weight = 256;
        refused("13f is_weight 256 (low byte 0)", &plan, tout, FE_ERR_SHAPE);
        g.tensors[c_w1].is_weight = 1;
        g.tensors[tx].ndim = 20;
        refused("14 input ndim 20 (shape[] has 8)", &plan, tout, FE_ERR_SHAPE);
        g.tensors[tx].ndim = 2;
        accepted("13 control: the same fields restored", &plan);
    }
    accepted("10a v1 (fe_plan_memory)", &plan);
    plan_as(P_V1OPT);
    accepted("10b v1 options", &plan);
    plan_as(P_V2A4);
    accepted("10c v2, align 4", &plan);
    plan_as(P_V2);
    CHECK(plan.n_inplace >= 1 && plan.offsets[c_a] == plan.offsets[c_r],
          "chain v2 plan: expected RELU in place (n_inplace %d)", plan.n_inplace);
    accepted("8  v2 with in-place RELU/EXP (10d v2 default)", &plan);

    gb_chain(1);
    plan_as(P_V1);
    bad = plan;
    bad.lifetimes[bad.n_lifetimes].tensor_idx = c_orphan;
    bad.lifetimes[bad.n_lifetimes].first_use = 0;
    bad.lifetimes[bad.n_lifetimes].last_use = 0;
    bad.lifetimes[bad.n_lifetimes++].size_bytes = 64;
    bad.offsets[c_orphan] = 0;
    refused("6  lifetime on a tensor no node produces", &bad, tout, FE_ERR_SHAPE);
    accepted("6  control: same graph, planner's plan", &plan);

    printf("workspace\n");
    gb_conv();
    plan_as(P_V2);
    {
        const int nidx = g.topo_order[k_conv_step];
        const size_t wb = plan.ws_bytes[nidx], total = plan.total_activation_bytes;
        CHECK(wb > 0, "conv has no planned workspace");
        accepted("10e v2 with a conv workspace", &plan);
        const size_t ao = plan.offsets[k_a], an = numel(k_a) * 4;
        size_t wo = ao < total - wb ? ao : (total - wb) & ~(size_t)3;
        CHECK(wo < ao + an && ao < wo + wb, "cannot place the workspace on a");
        bad = plan;
        bad.ws_offset[nidx] = wo;
        refused("4  workspace on a tensor live at its node", &bad, tout, FE_ERR_SHAPE);
    }

    printf("output overwritten before copy-out\n");
    gb_add();
    plan_as(P_V1);
    {   /* The output placed on a's bytes. a is read by the ADD that writes
         * b, so both are live there; the stored intervals are rewritten to
         * say otherwise (a [0,1], b [2,2]), which fe_plan_verify trusts and
         * accepts. The writer derives intervals from the graph. */
        bad = plan;
        bad.offsets[tout] = bad.offsets[d_a];
        bad.lifetimes[lt_index(&bad, d_a)].first_use = 0;
        bad.lifetimes[lt_index(&bad, d_a)].last_use = 1;
        bad.lifetimes[lt_index(&bad, tout)].first_use = 2;
        bad.lifetimes[lt_index(&bad, tout)].last_use = 2;
        CHECK(fe_plan_verify(&g, &bad) == FE_OK, "fe_plan_verify refuses the falsified plan");
        refused("7  output on a live input's bytes, intervals falsified", &bad, tout, FE_ERR_SHAPE);
    }
    accepted("7  control: planner's plan", &plan);

    printf("valid sharing\n");
    gb_unary();
    plan_as(P_V1);
    {
        int shared = 0;
        for (int i = 0; i < plan.n_lifetimes; i++)
            for (int j = i + 1; j < plan.n_lifetimes; j++) {
                const FeTensorLifetime *a = &plan.lifetimes[i], *b = &plan.lifetimes[j];
                if (plan.offsets[a->tensor_idx] == plan.offsets[b->tensor_idx] &&
                    (a->last_use < b->first_use || b->last_use < a->first_use)) shared = 1;
            }
        CHECK(shared, "v1 plan shares no slot between disjoint lifetimes");
        accepted("9  v1 slot reuse between disjoint lifetimes", &plan);
    }
    plan_as(P_V2);
    accepted("9b v2 in-place chain", &plan);

    printf("operator range edge\n");
    gb_gelu();
    plan_as(P_V1);
    accepted("13g FE_OP_GELU_ERF, the highest op (v1)", &plan);
    plan_as(P_V2);
    accepted("13h FE_OP_GELU_ERF, the highest op (v2)", &plan);

    if (g_fail) { printf("test_femd_writer_contract: %d FAILED (%d cases)\n", g_fail, g_cases); return 1; }
    printf("PASS test_femd_writer_contract (%d cases)\n", g_cases);
    return 0;
}
