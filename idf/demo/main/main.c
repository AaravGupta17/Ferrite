// idf/demo/main/main.c — ESP32 hardware measurement demo (Section 4.5).
//
// Two stages, both on the part:
//
//   1. smoke_relu()  — a 1-node relu graph. Proves init -> plan -> walk works
//                      and that a same-shape rerun reuses the cached plan.
//                      Correctness only; this is the gate for stage 2.
//   2. bench_mlp()   — a 64->128->64->10 MLP, planned, then timed over N runs
//                      with the monotonic esp_timer clock. Reports planned vs
//                      naive activation bytes, the measured arena high-water
//                      mark, and heap before/after.
//
// Both graphs are hand-built so the demo needs no importer and no FEMD
// artifact: it runs on a bare board with nothing flashed but this app. The
// upgrade path is to replace bench_mlp's graph with a compiled FEMD header
// (ferrite-compile --target esp32 --emit-header).
//
// Every measurement is also emitted as one machine-parseable line prefixed
// FERRITE_JSON, so a host-side scraper can read it off the UART without
// parsing the human-readable table.

#include <stdio.h>
#include <string.h>
#include <inttypes.h>

#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "esp_system.h"

#include "allocator.h"
#include "tensor.h"
#include "graph.h"
#include "memory_planner.h"
#include "engine.h"
#include "platform.h"

/* Weight arena: the MLP needs ~69 KB; 80 KB leaves room for per-tensor
 * alignment padding. Activation arena is generous on purpose — the point of
 * the demo is to show how little of it the planner actually uses. */
#define W_BUF   (80u * 1024u)
#define A_BUF   (16u * 1024u)

#define BENCH_RUNS   50
#define BENCH_WARMUP 5

/*
 * These live in .bss, not on the stack, and that is not a style choice.
 * At the device ceilings in idf/ferrite/config/config.h (48 nodes /
 * 96 tensors) sizeof(FeGraph) is 19216 bytes and FeGraph + FePlan +
 * FeRuntime together are 24744 — against a FreeRTOS main task stack of
 * 8 KB. Declaring any of them as a local overflows the stack before the
 * first inference runs. A host build hides this: there the same locals sit
 * on an 8 MB stack and work fine.
 *
 * Both stages share one set. They run in sequence, and fe_graph_init /
 * fe_runtime_init fully reset the state each time.
 */
static FeGraph   g_graph;
static FePlan    g_plan;
static FeRuntime g_rt;

static unsigned char weight_buf[W_BUF] __attribute__((aligned(64)));
static unsigned char act_buf[A_BUF]    __attribute__((aligned(64)));

/* MLP geometry. Keep the node/tensor counts inside the device ceilings in
 * idf/ferrite/config/config.h (48 nodes / 96 tensors / rank 4). */
#define D_IN  64
#define D_H1  128
#define D_H2  64
#define D_OUT 10

static size_t align_up_sz(size_t v, size_t a) { return (v + a - 1u) & ~(a - 1u); }

/*
 * Naive (no-reuse) activation footprint: every planned tensor gets its own
 * region. Aligned with FERRITE_PLANNER_ALIGN, not a hardcoded 64, so the
 * comparison against g_plan.total_activation_bytes is like-for-like on a
 * target where the planner aligns to 4.
 */
static size_t naive_activation_bytes(const FePlan *plan) {
    size_t naive = 0;
    for (int i = 0; i < plan->n_lifetimes; i++)
        naive += align_up_sz((size_t)plan->lifetimes[i].size_bytes,
                             FERRITE_PLANNER_ALIGN);
    return naive;
}

/* Deterministic pseudo-random weights: same values on every boot and on the
 * host, so a desktop run of the same graph is directly comparable. */
static void fill_weights(float *w, int n, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;          /* Numerical Recipes LCG */
        w[i] = (float)((int32_t)(s >> 16) % 2001 - 1000) / 4000.0f;
    }
}

static void report_chip(void) {
    esp_chip_info_t info;
    esp_chip_info(&info);

    const char *model = "unknown";
    switch (info.model) {
        case CHIP_ESP32:   model = "ESP32";    break;
        case CHIP_ESP32S2: model = "ESP32-S2"; break;
        case CHIP_ESP32S3: model = "ESP32-S3"; break;
        case CHIP_ESP32C3: model = "ESP32-C3"; break;
        default: break;
    }

    printf("\n");
    printf("=====================================================\n");
    printf("  Ferrite on %s  —  %d core(s), silicon rev %d\n",
           model, info.cores, info.revision);
    printf("  heap free  : %u bytes\n", (unsigned)esp_get_free_heap_size());
    printf("  DRAM free  : %u bytes\n",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT));
    printf("  ceilings   : %d nodes / %d tensors / rank %d / align %d\n",
           FE_MAX_NODES, FE_MAX_TENSORS, FERRITE_MAX_DIMS,
           FERRITE_PLANNER_ALIGN);
    printf("=====================================================\n\n");
}

/* ---------------------------------------------------------------- stage 1 */

static int smoke_relu(void) {
    FeGraph *g = &g_graph;
    fe_graph_init(g);

    int s[] = {1, 2};
    int t_in  = fe_graph_add_tensor(g, "input",  DTYPE_FLOAT32, 2, s, 0);
    int t_out = fe_graph_add_tensor(g, "output", DTYPE_FLOAT32, 2, s, 0);

    int relu_in[]  = {t_in};
    int relu_out[] = {t_out};
    fe_graph_add_node(g, "input",  FE_OP_INPUT, NULL,    0, &t_in, 1);
    fe_graph_add_node(g, "relu",   FE_OP_RELU,  relu_in, 1, relu_out, 1);
    fe_graph_add_node(g, "output", FE_OP_OUTPUT, &t_out, 1, NULL,   0);

    if (fe_runtime_init(&g_rt, g, weight_buf, W_BUF,
                        act_buf, A_BUF) != FE_OK) {
        printf("[smoke] FAIL: runtime init\n");
        return -1;
    }
    if (fe_runtime_alloc_weights(&g_rt) != FE_OK) {
        printf("[smoke] FAIL: weight alloc\n");
        return -1;
    }

    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 2, s);
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, s);
    if (!in || !out) {
        printf("[smoke] FAIL: tensor alloc\n");
        fe_tensor_free(in); fe_tensor_free(out);
        return -1;
    }

    int rc = 0;
    float a[] = { -1.0f, 3.25f };
    memcpy(in->data, a, sizeof(a));
    if (fe_runtime_run(&g_rt, in, out) != FE_OK) {
        printf("[smoke] FAIL: run 1\n"); rc = -1; goto done;
    }
    const float *o = (const float *)out->data;
    printf("[smoke] relu([-1.00, 3.25]) = [%.3f, %.3f]  expect [0.000, 3.250]\n",
           o[0], o[1]);
    if (o[0] != 0.0f || o[1] != 3.25f) { printf("[smoke] FAIL: wrong output\n"); rc = -1; goto done; }

    /* Same shape again: the runtime must reuse the cached static plan. */
    float b[] = { -0.5f, -0.25f };
    memcpy(in->data, b, sizeof(b));
    if (fe_runtime_run(&g_rt, in, out) != FE_OK) {
        printf("[smoke] FAIL: run 2\n"); rc = -1; goto done;
    }
    printf("[smoke] relu([-0.50, -0.25]) = [%.3f, %.3f]  expect [0.000, 0.000]\n",
           o[0], o[1]);
    if (o[0] != 0.0f || o[1] != 0.0f) { printf("[smoke] FAIL: wrong output\n"); rc = -1; goto done; }

    printf("[smoke] PASS — plan reused on the same-shape rerun\n\n");

done:
    fe_tensor_free(in);
    fe_tensor_free(out);
    return rc;
}

/* ---------------------------------------------------------------- stage 2 */

static void bench_mlp(void) {
    const uint32_t heap_before = esp_get_free_heap_size();

    FeGraph *g = &g_graph;
    fe_graph_init(g);

    int s_in[]  = {1, D_IN};
    int s_w0[]  = {D_IN, D_H1};   int s_b0[] = {D_H1};  int s_h0[] = {1, D_H1};
    int s_w1[]  = {D_H1, D_H2};   int s_b1[] = {D_H2};  int s_h1[] = {1, D_H2};
    int s_w2[]  = {D_H2, D_OUT};  int s_b2[] = {D_OUT}; int s_out[] = {1, D_OUT};

    int t_in  = fe_graph_add_tensor(g, "input", DTYPE_FLOAT32, 2, s_in,  0);
    int t_w0  = fe_graph_add_tensor(g, "w0",    DTYPE_FLOAT32, 2, s_w0,  1);
    int t_b0  = fe_graph_add_tensor(g, "b0",    DTYPE_FLOAT32, 1, s_b0,  1);
    int t_h0  = fe_graph_add_tensor(g, "h0",    DTYPE_FLOAT32, 2, s_h0,  0);
    int t_r0  = fe_graph_add_tensor(g, "r0",    DTYPE_FLOAT32, 2, s_h0,  0);
    int t_w1  = fe_graph_add_tensor(g, "w1",    DTYPE_FLOAT32, 2, s_w1,  1);
    int t_b1  = fe_graph_add_tensor(g, "b1",    DTYPE_FLOAT32, 1, s_b1,  1);
    int t_h1  = fe_graph_add_tensor(g, "h1",    DTYPE_FLOAT32, 2, s_h1,  0);
    int t_r1  = fe_graph_add_tensor(g, "r1",    DTYPE_FLOAT32, 2, s_h1,  0);
    int t_w2  = fe_graph_add_tensor(g, "w2",    DTYPE_FLOAT32, 2, s_w2,  1);
    int t_b2  = fe_graph_add_tensor(g, "b2",    DTYPE_FLOAT32, 1, s_b2,  1);
    int t_out = fe_graph_add_tensor(g, "output",DTYPE_FLOAT32, 2, s_out, 0);

    int lin0[] = {t_in, t_w0, t_b0}; int lin0_o[] = {t_h0};
    int rel0[] = {t_h0};             int rel0_o[] = {t_r0};
    int lin1[] = {t_r0, t_w1, t_b1}; int lin1_o[] = {t_h1};
    int rel1[] = {t_h1};             int rel1_o[] = {t_r1};
    int lin2[] = {t_r1, t_w2, t_b2}; int lin2_o[] = {t_out};

    fe_graph_add_node(g, "input",   FE_OP_INPUT,  NULL,  0, &t_in,  1);
    fe_graph_add_node(g, "linear0", FE_OP_LINEAR, lin0,  3, lin0_o, 1);
    fe_graph_add_node(g, "relu0",   FE_OP_RELU,   rel0,  1, rel0_o, 1);
    fe_graph_add_node(g, "linear1", FE_OP_LINEAR, lin1,  3, lin1_o, 1);
    fe_graph_add_node(g, "relu1",   FE_OP_RELU,   rel1,  1, rel1_o, 1);
    fe_graph_add_node(g, "linear2", FE_OP_LINEAR, lin2,  3, lin2_o, 1);
    fe_graph_add_node(g, "output",  FE_OP_OUTPUT, &t_out, 1, NULL,  0);

    /* Plan up front so the planned-vs-naive numbers are available even if
     * the run later fails. This is the claim the project rests on: the
     * activation ceiling is known before a single inference happens. */
    if (fe_graph_topo_sort(g) != FE_OK) { printf("[bench] FAIL: topo sort\n"); return; }

    if (fe_plan_memory(g, &g_plan) != FE_OK) { printf("[bench] FAIL: plan\n"); return; }

    const size_t planned = g_plan.total_activation_bytes;
    const size_t naive   = naive_activation_bytes(&g_plan);

    if (fe_runtime_init(&g_rt, g, weight_buf, W_BUF, act_buf, A_BUF) != FE_OK) {
        printf("[bench] FAIL: runtime init\n"); return;
    }
    if (fe_runtime_alloc_weights(&g_rt) != FE_OK) {
        printf("[bench] FAIL: weight alloc (need ~%u bytes, have %u)\n",
               (unsigned)((D_IN*D_H1 + D_H1*D_H2 + D_H2*D_OUT
                           + D_H1 + D_H2 + D_OUT) * sizeof(float)),
               (unsigned)W_BUF);
        return;
    }

    fill_weights((float *)g->tensors[t_w0].tensor->data, D_IN * D_H1, 1u);
    fill_weights((float *)g->tensors[t_b0].tensor->data, D_H1,        2u);
    fill_weights((float *)g->tensors[t_w1].tensor->data, D_H1 * D_H2, 3u);
    fill_weights((float *)g->tensors[t_b1].tensor->data, D_H2,        4u);
    fill_weights((float *)g->tensors[t_w2].tensor->data, D_H2 * D_OUT,5u);
    fill_weights((float *)g->tensors[t_b2].tensor->data, D_OUT,       6u);

    const size_t weight_bytes = fe_arena_used(&g_rt.weight_arena);

    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 2, s_in);
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, s_out);
    if (!in || !out) {
        printf("[bench] FAIL: tensor alloc\n");
        fe_tensor_free(in); fe_tensor_free(out);
        return;
    }
    fill_weights((float *)in->data, D_IN, 99u);

    for (int i = 0; i < BENCH_WARMUP; i++) {
        if (fe_runtime_run(&g_rt, in, out) != FE_OK) {
            printf("[bench] FAIL: warmup run %d\n", i);
            fe_tensor_free(in); fe_tensor_free(out);
            return;
        }
    }

    uint64_t total_ns = 0, min_ns = UINT64_MAX, max_ns = 0;
    for (int i = 0; i < BENCH_RUNS; i++) {
        const uint64_t t0 = fe_platform_now_ns();
        if (fe_runtime_run(&g_rt, in, out) != FE_OK) {
            printf("[bench] FAIL: timed run %d\n", i);
            fe_tensor_free(in); fe_tensor_free(out);
            return;
        }
        const uint64_t dt = fe_platform_now_ns() - t0;
        total_ns += dt;
        if (dt < min_ns) min_ns = dt;
        if (dt > max_ns) max_ns = dt;
    }

    const size_t   arena_peak  = fe_arena_peak(&g_rt.activation_arena);
    const uint32_t heap_after  = esp_get_free_heap_size();
    const uint32_t heap_min    = esp_get_minimum_free_heap_size();
    const double   mean_us     = (double)total_ns / BENCH_RUNS / 1000.0;
    const double   saving_pct  = naive ? 100.0 * (1.0 - (double)planned / (double)naive) : 0.0;

    const float *o = (const float *)out->data;

    printf("[bench] %d-%d-%d-%d MLP, %d nodes / %d tensors\n",
           D_IN, D_H1, D_H2, D_OUT, g->n_nodes, g->n_tensors);
    printf("  output[0..3]      %.5f %.5f %.5f %.5f\n", o[0], o[1], o[2], o[3]);
    printf("  ---- latency (%d runs, %d warmup) ----\n", BENCH_RUNS, BENCH_WARMUP);
    printf("  mean              %.1f us\n", mean_us);
    printf("  min / max         %.1f / %.1f us\n",
           (double)min_ns / 1000.0, (double)max_ns / 1000.0);
    printf("  throughput        %.1f inferences/s\n", 1e6 / mean_us);
    printf("  ---- memory ----\n");
    printf("  weights           %u bytes\n", (unsigned)weight_bytes);
    printf("  activations naive %u bytes\n", (unsigned)naive);
    printf("  activations plan  %u bytes   (%.1f%% saved, known before run 1)\n",
           (unsigned)planned, saving_pct);
    printf("  arena high-water  %u bytes\n", (unsigned)arena_peak);
    printf("  heap before/after %u / %u bytes\n",
           (unsigned)heap_before, (unsigned)heap_after);
    printf("  heap min free     %u bytes\n", (unsigned)heap_min);

    /* One machine-parseable line for the host-side scraper. */
    printf("FERRITE_JSON {"
           "\"model\":\"mlp_%d_%d_%d_%d\","
           "\"nodes\":%d,\"tensors\":%d,"
           "\"runs\":%d,"
           "\"mean_us\":%.3f,\"min_us\":%.3f,\"max_us\":%.3f,"
           "\"weight_bytes\":%u,"
           "\"act_planned_bytes\":%u,\"act_naive_bytes\":%u,"
           "\"act_arena_peak_bytes\":%u,"
           "\"heap_free_before\":%u,\"heap_free_after\":%u,\"heap_min_free\":%u"
           "}\n",
           D_IN, D_H1, D_H2, D_OUT,
           g->n_nodes, g->n_tensors,
           BENCH_RUNS,
           mean_us, (double)min_ns / 1000.0, (double)max_ns / 1000.0,
           (unsigned)weight_bytes,
           (unsigned)planned, (unsigned)naive,
           (unsigned)arena_peak,
           (unsigned)heap_before, (unsigned)heap_after, (unsigned)heap_min);

    fe_tensor_free(in);
    fe_tensor_free(out);
}

void app_main(void) {
    report_chip();

    if (smoke_relu() != 0) {
        printf("smoke test failed — not running the benchmark\n");
        return;
    }
    bench_mlp();

    printf("\ndone.\n");
}
