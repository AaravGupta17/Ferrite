/*
 * tools/mem_audit.c -- predicted vs measured RAM for one inference.
 *
 * The research question this answers: does the memory Ferrite *says* an
 * inference needs, computed before anything runs, equal the memory the
 * inference actually touches?
 *
 * It runs the exact device path -- importer -> optimizer -> (quantize) ->
 * planner -> fe_model_save -> fe_model_load_mem -> fe_model_run -- and
 * accounts for every byte of RAM an inference can use:
 *
 *   arena      the activation arena's high-water mark (planned tensor data
 *              + the FeTensor metadata fe_plan_apply carves from it)
 *   heap       peak bytes malloc'd *during* fe_model_run and not yet freed.
 *              Measured by wrapping malloc/calloc/realloc/free at link time
 *              (-Wl,--wrap=...), so a kernel that allocates behind the
 *              planner's back is caught rather than assumed away
 *   io         the caller's input and output buffers, which the runtime
 *              requires to exist for the duration of the call
 *
 * The prediction is made before the first inference, from the plan alone:
 *
 *   claimed    FePlan.total_activation_bytes -- the number every previous
 *              result was reported against
 *   complete   what the plan guarantees for the whole call: planned data +
 *              metadata + planned workspace + caller I/O
 *
 * `measured` is arena peak + heap peak + io. The audit passes when
 * complete == measured and heap == 0. It prints JSON.
 *
 *   usage: mem_audit <model.onnx> [--in-shape 1x784] [--quantize int8]
 *                    [--planner v1|v2] [--no-plan-input] [--no-inplace]
 *                    [--align N] [--tile N]
 *                    [--budget BYTES] [--int-input MAX] [--runs N]
 *                    [--name label] [--out output.f32]
 *
 * Stack use is not measured on the host; see the device firmware for that.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../planner/memory_planner.h"
#include "../importer/onnx.h"
#include "../optim/shape_infer.h"
#include "../quantization/quant.h"
#include "../runtime/model_ser.h"
#include "profiler.h"

/* ---- heap instrumentation (link with -Wl,--wrap=malloc,...) ---------- */

void *__real_malloc(size_t n);
void *__real_calloc(size_t n, size_t sz);
void *__real_realloc(void *p, size_t n);
void  __real_free(void *p);

#define HDR 16u
#define TAG 0xFE22A11Cu

static int    g_track;          /* count only while an inference runs */
static size_t g_live, g_peak;   /* outstanding / high-water bytes     */
static size_t g_calls;          /* allocation calls while tracking    */

static void *tag_block(unsigned char *raw, size_t n) {
    if (!raw) return NULL;
    ((uint32_t *)raw)[0] = TAG;
    ((uint32_t *)raw)[1] = (uint32_t)g_track;
    *(size_t *)(raw + 8) = n;
    if (g_track) {
        g_calls++;
        g_live += n;
        if (g_live > g_peak) g_peak = g_live;
    }
    return raw + HDR;
}

void *__wrap_malloc(size_t n) {
    return tag_block(__real_malloc(n + HDR), n);
}

void *__wrap_calloc(size_t n, size_t sz) {
    unsigned char *raw = __real_calloc(1, n * sz + HDR);
    return tag_block(raw, n * sz);
}

void __wrap_free(void *p) {
    if (!p) return;
    unsigned char *raw = (unsigned char *)p - HDR;
    if (((uint32_t *)raw)[0] != TAG) { __real_free(p); return; }
    if (((uint32_t *)raw)[1] && g_track) g_live -= *(size_t *)(raw + 8);
    ((uint32_t *)raw)[0] = 0;
    __real_free(raw);
}

void *__wrap_realloc(void *p, size_t n) {
    if (!p) return __wrap_malloc(n);
    void *q = __wrap_malloc(n);
    if (!q) return NULL;
    unsigned char *raw = (unsigned char *)p - HDR;
    size_t old = ((uint32_t *)raw)[0] == TAG ? *(size_t *)(raw + 8) : n;
    memcpy(q, p, old < n ? old : n);
    __wrap_free(p);
    return q;
}

/* ---- the audit --------------------------------------------------------- */

#define WEIGHT_BUF_SIZE (96u << 20)
#define ACT_BUF_SIZE    (16u << 20)
#define LOAD_BUF_SIZE   (96u << 20)

static unsigned char weight_buf[WEIGHT_BUF_SIZE] __attribute__((aligned(64)));
static unsigned char act_buf   [ACT_BUF_SIZE]    __attribute__((aligned(64)));
static unsigned char load_buf  [LOAD_BUF_SIZE]   __attribute__((aligned(64)));

static FeModel g_model;   /* large; keep it off the stack */

static int parse_shape(const char *s, int *ndim, int *shape) {
    int n = 0;
    const char *p = s;
    while (*p && n < FERRITE_MAX_DIMS) {
        char *end;
        long v = strtol(p, &end, 10);
        if (end == p || v < 1) return -1;
        shape[n++] = (int)v;
        p = end;
        if (*p == 'x' || *p == 'X') p++;
        else if (*p) return -1;
    }
    *ndim = n;
    return n > 0 ? 0 : -1;
}

static size_t tensor_bytes(const FeTensorEntry *e) {
    size_t n = fe_dtype_size(e->dtype);
    for (int d = 0; d < e->ndim; d++) n *= (size_t)e->shape[d];
    return n;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage: mem_audit <model.onnx> [--in-shape AxB] "
                "[--quantize int8] [--planner v1|v2] [--no-plan-input] "
                "[--no-inplace] [--align N] "
                "[--tile N] [--budget BYTES] [--int-input MAX] [--runs N] "
                "[--name label]\n");
        return 2;
    }
    const char *onnx_path = argv[1], *in_shape = NULL, *quantize = NULL;
    const char *name = NULL, *out_path = NULL;
    int runs = 20, int_input = 0;
    FePlanOptions opt;
    fe_plan_options_default(&opt);

    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--in-shape") && i + 1 < argc)
            in_shape = argv[++i];
        else if (!strcmp(argv[i], "--quantize") && i + 1 < argc)
            quantize = argv[++i];
        else if (!strcmp(argv[i], "--planner") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "v1"))      fe_plan_options_v1(&opt);
            else if (!strcmp(v, "v2")) fe_plan_options_default(&opt);
            else { fprintf(stderr, "bad --planner %s\n", v); return 2; }
        }
        else if (!strcmp(argv[i], "--no-plan-input"))
            opt.plan_input = 0;
        else if (!strcmp(argv[i], "--tile") && i + 1 < argc)
            opt.conv_tile = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--align") && i + 1 < argc)
            opt.align = (size_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--no-inplace"))
            opt.in_place = 0;
        else if (!strcmp(argv[i], "--budget") && i + 1 < argc)
            opt.budget_bytes = (size_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--int-input") && i + 1 < argc)
            int_input = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--runs") && i + 1 < argc)
            runs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--name") && i + 1 < argc)
            name = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc)
            out_path = argv[++i];
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (runs < 1) runs = 1;

    /* ---- compile, exactly as ferrite-compile does ---- */
    FeGraph *g = malloc(sizeof(FeGraph));
    if (!g) return 1;
    FeArena warena;
    fe_arena_init(&warena, weight_buf, WEIGHT_BUF_SIZE);
    if (fe_onnx_load(g, &warena, onnx_path) != FE_OK) {
        fprintf(stderr, "mem_audit: cannot load %s\n", onnx_path);
        return 1;
    }
    int in_tidx = fe_graph_find_input(g), out_tidx = fe_graph_find_output(g);
    if (in_tidx < 0 || out_tidx < 0) return 1;
    FeTensorEntry *ie = &g->tensors[in_tidx];
    if (in_shape) {
        int nd, sh[FERRITE_MAX_DIMS];
        if (parse_shape(in_shape, &nd, sh)) return 2;
        ie->ndim = nd;
        memcpy(ie->shape, sh, sizeof(int) * (size_t)nd);
        fe_infer_shapes(g);
    }
    if (ie->ndim < 1 || ie->shape[0] < 1) {
        fprintf(stderr, "mem_audit: dynamic input, pass --in-shape\n");
        return 2;
    }
    if (quantize) {
        FeStatus q = !strcmp(quantize, "int8")
                   ? fe_quantize_model(g, &warena)
                   : fe_quantize_model_int16(g, &warena);
        if (q != FE_OK) { fprintf(stderr, "quantize failed %d\n", q); return 1; }
    }

    FePlan *plan = malloc(sizeof(FePlan));
    if (!plan) return 1;
    static FePlanWorkspace plan_ws;   /* static: kept out of the heap audit */
    FeStatus ps = fe_plan_memory_ws(g, plan, &opt, &plan_ws);
    if (ps == FE_ERR_NOMEM) {
        /* Refused at build time: the budget cannot hold even the smallest
         * tiling. Report the shortfall, run nothing. */
        printf("{\n  \"model\": \"%s\",\n  \"fits\": false,\n"
               "  \"budget_bytes\": %zu,\n"
               "  \"smallest_arena_bytes\": %zu\n}\n",
               name ? name : onnx_path, opt.budget_bytes,
               fe_plan_required_arena(g->n_tensors, plan));
        return 3;
    }
    if (ps != FE_OK) {
        fprintf(stderr, "mem_audit: planning failed (%d)\n", ps);
        return 1;
    }
    FePlanReport rep;
    fe_plan_report(g, plan, &rep);

    FILE *tf = tmpfile();
    if (!tf || fe_model_save(tf, g, plan, in_tidx, out_tidx) != FE_OK) {
        fprintf(stderr, "mem_audit: save failed\n");
        return 1;
    }
    long femd = ftell(tf);
    if (femd <= 0 || (size_t)femd > LOAD_BUF_SIZE) return 1;
    rewind(tf);
    if (fread(load_buf, 1, (size_t)femd, tf) != (size_t)femd) return 1;
    fclose(tf);

    /* ---- load as the device does: weights aliased out of the image ---- */
    fe_arena_init(&warena, weight_buf, WEIGHT_BUF_SIZE);
    if (fe_model_load_mem(load_buf, (size_t)femd, &warena, &g_model) != FE_OK) {
        fprintf(stderr, "mem_audit: load failed\n");
        return 1;
    }
    FeTensorEntry *mie = &g_model.graph.tensors[g_model.in_tidx];
    FeTensorEntry *moe = &g_model.graph.tensors[g_model.out_tidx];
    size_t in_bytes  = tensor_bytes(mie);
    size_t out_bytes = tensor_bytes(moe);

    /* ---- prediction, fixed before the first inference ---- */
    size_t claimed  = plan->total_activation_bytes;
    size_t complete = fe_plan_required_arena(g_model.graph.n_tensors,
                                             &g_model.plan)
                    + (g_model.plan.input_planned ? 0 : in_bytes)
                    + out_bytes;

    /* Inputs are seeded so every run sees the same data. */
    FeTensor *input  = fe_tensor_alloc(mie->dtype, mie->ndim, mie->shape);
    FeTensor *output = fe_tensor_alloc(moe->dtype, moe->ndim, moe->shape);
    if (!input || !output) return 1;
    uint32_t seed = 12345u;
    int nin = fe_tensor_numel(input);
    for (int i = 0; i < nin; i++) {
        seed = seed * 1664525u + 1013904223u;
        float u = (float)(seed >> 8) / 16777216.0f;
        ((float *)input->data)[i] =
            int_input > 0 ? (float)(int)(u * (float)int_input) : 2.0f * u - 1.0f;
    }

    FeArena aarena;
    fe_arena_init(&aarena, act_buf, ACT_BUF_SIZE);

    uint64_t total_ns = 0, min_ns = UINT64_MAX;
    uint64_t *lat = malloc(sizeof(uint64_t) * (size_t)runs);
    if (!lat) return 1;
    FeStatus rs = FE_OK;
    for (int r = 0; r < runs && rs == FE_OK; r++) {
        aarena.peak = 0;
        g_live = g_peak = 0;
        g_calls = 0;
        uint64_t t0 = fe_profiler_now_ns();
        g_track = 1;
        rs = fe_model_run(&g_model, &warena, &aarena, input, output);
        g_track = 0;
        uint64_t dt = fe_profiler_now_ns() - t0;
        total_ns += dt;
        lat[r] = dt;
        if (dt < min_ns) min_ns = dt;
    }
    /* median: insertion sort, runs is small */
    for (int i = 1; i < runs; i++) {
        uint64_t v = lat[i];
        int j = i - 1;
        while (j >= 0 && lat[j] > v) { lat[j + 1] = lat[j]; j--; }
        lat[j + 1] = v;
    }
    double median_us = (runs % 2 ? (double)lat[runs / 2]
                        : 0.5 * ((double)lat[runs / 2 - 1] +
                                 (double)lat[runs / 2])) / 1000.0;
    if (rs != FE_OK) {
        fprintf(stderr, "mem_audit: inference failed (%d)\n", rs);
        return 1;
    }

    size_t arena_peak = fe_arena_peak(&aarena);
    size_t io = (g_model.plan.input_planned ? 0 : in_bytes) + out_bytes;
    size_t measured = arena_peak + g_peak + io;

    /* Raw float32 output, for checking against ONNX Runtime on the same
     * seeded input (tools/planbench/check_ort.py regenerates it). */
    if (out_path) {
        FILE *of = fopen(out_path, "wb");
        if (!of) return 1;
        fwrite(output->data, 1, output->nbytes, of);
        fclose(of);
    }

    /* A cheap fingerprint of the output, to diff planners for equality. */
    double checksum = 0.0;
    int nout = fe_tensor_numel(output);
    for (int i = 0; i < nout; i++)
        checksum += (double)((float *)output->data)[i] * (double)(i + 1);

    printf("{\n");
    printf("  \"model\": \"%s\",\n", name ? name : onnx_path);
    printf("  \"planner\": \"%s\",\n", opt.algorithm == FE_PLAN_GREEDY_V1
                                        ? "v1" : "v2");
    {
        int max_tile = 0;
        for (int i = 0; i < g->n_nodes; i++)
            if (plan->ws_tile[i] > max_tile) max_tile = plan->ws_tile[i];
        printf("  \"widest_ws_tile\": %d,\n", max_tile);
    }
    printf("  \"plan_input\": %d,\n", g_model.plan.input_planned);
    printf("  \"conv_tile\": %d,\n", opt.conv_tile);
    printf("  \"nodes\": %d,\n", g_model.graph.n_nodes);
    printf("  \"planned_tensors\": %d,\n", rep.n_tensor_lifetimes);
    printf("  \"workspace_buffers\": %d,\n", rep.n_workspace);
    printf("  \"inplace_ops\": %d,\n", rep.n_inplace);
    printf("  \"plan_align\": %zu,\n",
           opt.align ? opt.align : (size_t)FERRITE_PLANNER_ALIGN);
    printf("  \"plan_sound\": %s,\n",
           fe_plan_verify(g, plan) == FE_OK ? "true" : "false");
    printf("  \"femd_bytes\": %ld,\n", femd);
    printf("  \"weight_arena_bytes\": %zu,\n", fe_arena_used(&warena));
    printf("  \"input_bytes\": %zu,\n", in_bytes);
    printf("  \"output_bytes\": %zu,\n", out_bytes);
    printf("  \"predicted\": {\n");
    printf("    \"claimed_activation_bytes\": %zu,\n", claimed);
    printf("    \"data_bytes\": %zu,\n", rep.data_bytes);
    printf("    \"workspace_peak_bytes\": %zu,\n", rep.workspace_bytes);
    printf("    \"metadata_bytes\": %zu,\n", rep.metadata_bytes);
    printf("    \"lower_bound_bytes\": %zu,\n", rep.lower_bound_bytes);
    printf("    \"naive_bytes\": %zu,\n", rep.naive_bytes);
    printf("    \"complete_bytes\": %zu\n", complete);
    printf("  },\n");
    printf("  \"measured\": {\n");
    printf("    \"arena_peak_bytes\": %zu,\n", arena_peak);
    printf("    \"heap_peak_during_run_bytes\": %zu,\n", g_peak);
    printf("    \"heap_calls_per_run\": %zu,\n", g_calls);
    printf("    \"caller_io_bytes\": %zu,\n", io);
    printf("    \"total_bytes\": %zu\n", measured);
    printf("  },\n");
    printf("  \"claimed_error_bytes\": %lld,\n",
           (long long)measured - (long long)claimed);
    printf("  \"complete_error_bytes\": %lld,\n",
           (long long)measured - (long long)complete);
    printf("  \"exact\": %s,\n",
           (measured == complete && g_peak == 0) ? "true" : "false");
    printf("  \"runs\": %d,\n", runs);
    printf("  \"mean_us\": %.1f,\n", (double)total_ns / runs / 1000.0);
    printf("  \"median_us\": %.1f,\n", median_us);
    printf("  \"min_us\": %.1f,\n", (double)min_ns / 1000.0);
    printf("  \"output_checksum\": %.9g\n", checksum);
    printf("}\n");

    free(lat);
    fe_tensor_free(input);
    fe_tensor_free(output);
    return 0;
}
