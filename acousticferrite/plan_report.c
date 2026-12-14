/*
 * plan_report.c -- report Ferrite's static activation bound for a model.
 *
 * ferrite-compile writes an FEMD but never prints
 * FePlan.total_activation_bytes, which is the number the whole
 * ahead-of-time-bounding argument rests on. This tool loads an ONNX file,
 * runs the same importer -> optimizer -> planner pipeline the compiler does,
 * and prints the bound as JSON so it can be diffed and committed.
 *
 * The "naive" figure is what the same graph would need if every tensor got
 * its own 64-byte-aligned buffer with no lifetime reuse -- the same
 * definition tools/bench_model.c uses, so the numbers are comparable.
 *
 * No inference is run. That is the point: the bound is produced from the
 * graph and the schedule alone, before any execution.
 *
 *   usage: plan_report <model.onnx> [--json out.json]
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
#include "../runtime/model_ser.h"

/* Static so untouched pages cost nothing; sized for a generous host run. */
#define WEIGHT_BUF_SIZE (64u << 20)

static unsigned char weight_buf[WEIGHT_BUF_SIZE] __attribute__((aligned(64)));

static size_t align64(size_t n) { return (n + 63u) & ~(size_t)63u; }

/* A 64-byte-aligned heap block, so the FEMD buffer matches the alignment a
 * flash-mapped const array would have on device. */
static unsigned char *aligned_alloc_64(size_t n) {
    unsigned char *raw = malloc(n + 64);
    if (!raw) return NULL;
    uintptr_t a = ((uintptr_t)raw + 63u) & ~(uintptr_t)63u;
    return (unsigned char *)a;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.onnx> [--json out.json]\n", argv[0]);
        return 2;
    }
    const char *onnx_path = argv[1];
    const char *json_path = NULL;
    const char *femd_path = NULL;
    size_t copied = 0, femd_bytes = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0 && i + 1 < argc)
            json_path = argv[++i];
        else if (strcmp(argv[i], "--femd") == 0 && i + 1 < argc)
            femd_path = argv[++i];
    }

    FeGraph g;
    FeArena weight_arena;
    fe_arena_init(&weight_arena, weight_buf, WEIGHT_BUF_SIZE);

    if (fe_onnx_load(&g, &weight_arena, onnx_path) != FE_OK) {
        fprintf(stderr, "plan_report: failed to load %s\n", onnx_path);
        return 1;
    }

    FePlan plan;
    if (fe_plan_memory(&g, &plan) != FE_OK) {
        fprintf(stderr, "plan_report: memory planning failed\n");
        return 1;
    }

    size_t naive = 0, largest = 0;
    int largest_idx = -1;
    for (int i = 0; i < plan.n_lifetimes; i++) {
        size_t sz = align64((size_t)plan.lifetimes[i].size_bytes);
        naive += sz;
        if (sz > largest) { largest = sz; largest_idx = i; }
    }

    size_t weights = fe_arena_used(&weight_arena);
    double savings = naive ? 100.0 * (1.0 - (double)plan.total_activation_bytes
                                            / (double)naive)
                           : 0.0;

    printf("model            %s\n", onnx_path);
    printf("nodes            %d\n", g.n_nodes);
    printf("tensors          %d\n", g.n_tensors);
    printf("planned tensors  %d\n", plan.n_lifetimes);
    printf("weights          %zu bytes (%.1f KB)\n", weights, weights / 1024.0);
    printf("activations\n");
    printf("  planned        %zu bytes (%.2f KB)\n",
           plan.total_activation_bytes, plan.total_activation_bytes / 1024.0);
    printf("  naive          %zu bytes (%.2f KB)\n", naive, naive / 1024.0);
    printf("  savings        %.1f%%\n", savings);
    if (largest_idx >= 0) {
        int t = plan.lifetimes[largest_idx].tensor_idx;
        printf("  largest tensor %zu bytes (%s)\n", largest,
               t >= 0 && t < g.n_tensors ? g.tensors[t].name : "?");
    }
    printf("  device runs needed to learn this bound: 0\n");

    /* If an FEMD sits beside the ONNX, report how much of it aliases from
     * the buffer rather than being copied into the weight arena. On device
     * the buffer is flash-mapped, so the copied figure is the RAM cost. */
    if (femd_path) {
        FILE *fh = fopen(femd_path, "rb");
        if (fh) {
            fseek(fh, 0, SEEK_END);
            long fsz = ftell(fh);
            fseek(fh, 0, SEEK_SET);
            /* Align the buffer to 64 B, as a flash-mapped const array is. */
            unsigned char *fbuf = aligned_alloc_64((size_t)fsz);
            if (fbuf && fread(fbuf, 1, (size_t)fsz, fh) == (size_t)fsz) {
                static unsigned char wbuf2[WEIGHT_BUF_SIZE]
                    __attribute__((aligned(64)));
                FeArena wa2;
                fe_arena_init(&wa2, wbuf2, WEIGHT_BUF_SIZE);
                FeModel m;
                if (fe_model_load_mem(fbuf, (size_t)fsz, &wa2, &m) == FE_OK) {
                    copied = fe_arena_used(&wa2);
                    femd_bytes = (size_t)fsz;
                    printf("femd             %s\n", femd_path);
                    printf("  file size      %zu bytes (%.1f KB)\n",
                           femd_bytes, femd_bytes / 1024.0);
                    printf("  copied to RAM  %zu bytes (%.1f KB)\n",
                           copied, copied / 1024.0);
                    printf("  aliased        %.1f%% of weights stay in flash\n",
                           weights ? 100.0 * (1.0 - (double)copied
                                                    / (double)weights)
                                   : 0.0);
                } else {
                    printf("femd             %s (load failed)\n", femd_path);
                }
            }
            fclose(fh);
        }
    }

    if (json_path) {
        FILE *f = fopen(json_path, "wb");
        if (!f) {
            fprintf(stderr, "plan_report: cannot write %s\n", json_path);
            return 1;
        }
        fprintf(f, "{\n");
        fprintf(f, "  \"model\": \"%s\",\n", onnx_path);
        fprintf(f, "  \"nodes\": %d,\n", g.n_nodes);
        fprintf(f, "  \"tensors\": %d,\n", g.n_tensors);
        fprintf(f, "  \"weight_bytes\": %zu,\n", weights);
        fprintf(f, "  \"activation_bytes_planned\": %zu,\n",
                plan.total_activation_bytes);
        fprintf(f, "  \"activation_bytes_naive\": %zu,\n", naive);
        fprintf(f, "  \"savings_percent\": %.2f,\n", savings);
        fprintf(f, "  \"largest_tensor_bytes\": %zu,\n", largest);
        fprintf(f, "  \"device_runs_to_determine_bound\": 0,\n");
        fprintf(f, "  \"lifetimes\": [\n");
        for (int i = 0; i < plan.n_lifetimes; i++) {
            FeTensorLifetime *L = &plan.lifetimes[i];
            const char *name = (L->tensor_idx >= 0 &&
                                L->tensor_idx < g.n_tensors)
                               ? g.tensors[L->tensor_idx].name : "?";
            fprintf(f, "    {\"tensor\": \"%s\", \"bytes\": %d, "
                       "\"first_use\": %d, \"last_use\": %d}%s\n",
                    name, L->size_bytes, L->first_use, L->last_use,
                    i + 1 < plan.n_lifetimes ? "," : "");
        }
        fprintf(f, "  ]\n}\n");
        fclose(f);
        printf("\nwrote %s\n", json_path);
    }

    return 0;
}
