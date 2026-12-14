// acousticferrite/firmware/main/main.c — AcousticLeakNet-Micro on an ESP32.
//
// Loads the FEMD produced by acousticferrite/export_onnx.py +
// ferrite-compile and sweeps it over a bank of synthetic two-sensor acoustic
// windows -- one per pipe material, leak and no-leak -- reporting:
//
//   * the activation bound the planner computed, with zero device runs
//   * the same figure without lifetime reuse, for comparison
//   * how much of the weight blob stayed in flash rather than being copied
//   * per-window latency, so a data-dependent timing difference would show
//   * whether any output went non-finite on any input
//   * the three head outputs per window, for an elementwise diff against the
//     host run of the same bank
//
// WHAT THIS IS NOT. The bank is synthetic and the model was trained on the
// same generator, so its answers here are in-domain and prove nothing about
// real pipes. The parent of this architecture scored AUROC 1.000 in-domain
// and 0.501 -- chance -- on real Mendeley accelerometer recordings. Do not
// report anything printed below as a leak detection. This app measures a
// runtime; the labels only make the runtime's behaviour legible.
//
// Arenas come from the heap, not .bss. That is deliberate: the ESP32's
// static DRAM segment is far smaller than the heap, and earlier Ferrite
// demos overflowed .dram0.bss at as little as 44-57 KB. This model needs
// ~130 KB of weight arena because Ferrite cannot quantize convolutions, so
// static allocation is not an option.

#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include <math.h>
#include <stdlib.h>

#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "allocator.h"
#include "tensor.h"
#include "graph.h"
#include "memory_planner.h"
#include "model_ser.h"
#include "platform.h"

#include "acoustic_model.femd.h"   /* acoustic_model_femd[] */
#include "test_bank.h"             /* test_bank[], _labels, _truth */
#include "weight_arena.h"          /* femd_load_exact */

#define BENCH_RUNS   30
#define BENCH_WARMUP 5

/* ---- Stage 2 measurement instrumentation (measurement only) ------------
 *
 * Nothing here touches the model, the arenas, the input or the outputs. All
 * samples are taken OUTSIDE the timed interval, which is unchanged: the same
 * two fe_platform_now_ns() calls around the same fe_model_run() call.
 *
 * Every fe_model_run() is bracketed as a "run window":
 *   heap_caps_monitor_local_minimum_free_size_start()  -- allocates ESP-IDF's
 *       own small bookkeeping array, THEN resets the per-heap minimum to the
 *       current free size, so that allocation is not seen by the window
 *   free_before -> [timed fe_model_run] -> free_after
 *   local_min = heap_caps_get_minimum_free_size()   -- lowest free size seen
 *       by the allocator since start(), i.e. any allocation inside the call
 *       (by any task), even one freed again before it returned
 *   heap_caps_monitor_local_minimum_free_size_stop() -- restores the
 *       since-boot minimum and frees the bookkeeping array
 * Caps are INTERNAL|8BIT: internal RAM only, never PSRAM (PSRAM is disabled
 * in this build; the env record proves it with the SPIRAM total size).
 *
 * Storage is static (.bss): 366 x 16 B records, 12 block samples. The
 * instrumentation itself never calls malloc. */
#define INSTR_CAPS   (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
#define INSTR_PRE    (1 + BENCH_WARMUP)                 /* cold + warm-up */
#define INSTR_TIMED  (TEST_BANK_WINDOWS * BENCH_RUNS)   /* 360 */
#define INSTR_TOTAL  (INSTR_PRE + INSTR_TIMED)          /* 366 */

typedef struct {
    uint32_t us;            /* the timed interval, microseconds          */
    uint32_t free_before;   /* internal free bytes just before the call   */
    uint32_t free_after;    /* internal free bytes just after the call    */
    uint32_t local_min;     /* lowest internal free bytes inside the call */
} InstrRun;

static InstrRun instr_run[INSTR_TOTAL];
static uint32_t instr_largest_after_window[TEST_BANK_WINDOWS];
static int      instr_n;          /* records filled */
static int      instr_mon_fail;   /* monitor start/stop failures */

static void instr_begin(InstrRun *r) {
    if (heap_caps_monitor_local_minimum_free_size_start() != ESP_OK)
        instr_mon_fail++;
    r->free_before = (uint32_t)heap_caps_get_free_size(INSTR_CAPS);
}

static void instr_end(InstrRun *r, uint64_t dt_ns) {
    r->free_after = (uint32_t)heap_caps_get_free_size(INSTR_CAPS);
    r->local_min  = (uint32_t)heap_caps_get_minimum_free_size(INSTR_CAPS);
    if (heap_caps_monitor_local_minimum_free_size_stop() != ESP_OK)
        instr_mon_fail++;
    r->us = (uint32_t)(dt_ns / 1000u);  /* esp_timer is 1 us: exact */
}

/* One line per phase. uxTaskGetStackHighWaterMark() returns the minimum free
 * stack ever seen for this task, in units of StackType_t; the env record
 * prints sizeof(StackType_t) so the unit is established on the device rather
 * than assumed. */
static void instr_phase(const char *phase) {
    printf("FERRITE_JSON {\"instr\":\"phase\",\"phase\":\"%s\","
           "\"free_internal\":%u,\"largest_internal\":%u,"
           "\"min_internal_since_boot\":%u,\"stack_hwm\":%u}\n",
           phase,
           (unsigned)heap_caps_get_free_size(INSTR_CAPS),
           (unsigned)heap_caps_get_largest_free_block(INSTR_CAPS),
           (unsigned)heap_caps_get_minimum_free_size(INSTR_CAPS),
           (unsigned)uxTaskGetStackHighWaterMark(NULL));
}

static void instr_print_u32(const char *key, const InstrRun *r, int n,
                            int field) {
    printf("\"%s\":[", key);
    for (int i = 0; i < n; i++) {
        const uint32_t v = field == 0 ? r[i].us : field == 1 ? r[i].free_before
                         : field == 2 ? r[i].free_after : r[i].local_min;
        printf(i ? ",%u" : "%u", (unsigned)v);
    }
    printf("]");
}

/* Emitted after the workload, so no printing happens between runs beyond
 * what the firmware already did. */
static void instr_report(void) {
    const InstrRun *pre = instr_run, *timed = instr_run + INSTR_PRE;

    printf("FERRITE_JSON {\"instr\":\"pre\",\"cold_us\":%u,",
           (unsigned)pre[0].us);
    instr_print_u32("warmup_us", pre + 1, BENCH_WARMUP, 0);   printf(",");
    instr_print_u32("free_before", pre, INSTR_PRE, 1);        printf(",");
    instr_print_u32("free_after", pre, INSTR_PRE, 2);         printf(",");
    instr_print_u32("local_min", pre, INSTR_PRE, 3);          printf("}\n");

    for (int w = 0; w < TEST_BANK_WINDOWS; w++) {
        const InstrRun *r = timed + w * BENCH_RUNS;
        printf("FERRITE_JSON {\"instr\":\"window\",\"window\":%d,"
               "\"largest_after\":%u,", w,
               (unsigned)instr_largest_after_window[w]);
        instr_print_u32("lat_us", r, BENCH_RUNS, 0);          printf(",");
        instr_print_u32("free_before", r, BENCH_RUNS, 1);     printf(",");
        instr_print_u32("free_after", r, BENCH_RUNS, 2);      printf(",");
        instr_print_u32("local_min", r, BENCH_RUNS, 3);       printf("}\n");
    }

    /* Aggregates over all 366 run windows, and the 360 timed ones. */
    int net_changed = 0, dipped = 0;
    uint32_t fb_min = UINT32_MAX, fb_max = 0, lm_min = UINT32_MAX;
    uint32_t max_dip = 0, max_net = 0;
    for (int i = 0; i < instr_n; i++) {
        const InstrRun *r = &instr_run[i];
        if (r->free_after != r->free_before) net_changed++;
        const uint32_t net = r->free_after > r->free_before
            ? r->free_after - r->free_before : r->free_before - r->free_after;
        if (net > max_net) max_net = net;
        if (r->local_min < r->free_before) {
            dipped++;
            if (r->free_before - r->local_min > max_dip)
                max_dip = r->free_before - r->local_min;
        }
        if (r->free_before < fb_min) fb_min = r->free_before;
        if (r->free_before > fb_max) fb_max = r->free_before;
        if (r->local_min < lm_min) lm_min = r->local_min;
    }
    uint64_t sum_us = 0; uint32_t t_min = UINT32_MAX, t_max = 0;
    for (int i = 0; i < INSTR_TIMED; i++) {
        sum_us += timed[i].us;
        if (timed[i].us < t_min) t_min = timed[i].us;
        if (timed[i].us > t_max) t_max = timed[i].us;
    }
    uint32_t lb_min = UINT32_MAX;
    for (int w = 0; w < TEST_BANK_WINDOWS; w++)
        if (instr_largest_after_window[w] < lb_min)
            lb_min = instr_largest_after_window[w];

    printf("FERRITE_JSON {\"instr\":\"summary\",\"run_windows\":%d,"
           "\"timed_runs\":%d,\"monitor_failures\":%d,"
           "\"runs_net_heap_changed\":%d,\"max_net_heap_change\":%u,"
           "\"runs_with_transient_dip\":%d,\"max_transient_dip\":%u,"
           "\"free_before_min\":%u,\"free_before_max\":%u,"
           "\"min_free_during_inference\":%u,"
           "\"largest_after_window_min\":%u,"
           "\"min_internal_since_boot\":%u,"
           "\"cold_us\":%u,\"timed_sum_us\":%llu,"
           "\"timed_min_us\":%u,\"timed_max_us\":%u}\n",
           instr_n, INSTR_TIMED, instr_mon_fail,
           net_changed, (unsigned)max_net, dipped, (unsigned)max_dip,
           (unsigned)fb_min, (unsigned)fb_max, (unsigned)lm_min,
           (unsigned)lb_min,
           (unsigned)heap_caps_get_minimum_free_size(INSTR_CAPS),
           (unsigned)pre[0].us, (unsigned long long)sum_us,
           (unsigned)t_min, (unsigned)t_max);
}

/*
 * Arena sizing is constrained by CONTIGUITY, not by total free heap. On an
 * ESP32-WROOM-32 the ~280 KB of free DRAM arrives as separate regions --
 * typically 160 KiB, 111 KiB, 14 KiB and 6 KiB -- so the largest single
 * allocation possible is ~160 KiB even though far more is free in total.
 * Two arenas therefore have to fit two different regions, and the input
 * tensor cannot share either of them.
 *
 * Weights: this used to be a fixed 112 KB, sized from a v1 FEMD where 99.2%
 * of the payloads were copied (80,588 bytes) because they sat at unaligned
 * offsets. A v2 FEMD pads every payload to 16 bytes, so from the 16-aligned
 * embedded array every weight aliases flash and the arena holds only the
 * FeTensor headers. The arena is now sized by the loader itself -- a
 * validating load into a proven upper bound, then an exact allocation and a
 * reload -- see weight_arena.h. The probe is freed before the activation
 * arena is allocated, so the two never compete for contiguous heap.
 *
 * Two separate limits set the configuration that fits here, and neither is
 * the planner's bound:
 *
 *   1. Ferrite cannot quantize convolutions -- quantization/quant.c only
 *      handles MATMUL and LINEAR -- so every conv weight stays FP32. (With a
 *      v1 FEMD only ~14% of them aliased out of flash; a v2 FEMD pads every
 *      payload, so from the aligned header all of them do.)
 *   2. ops/conv1d.c:83 mallocs a C_in x K x L_out float im2col matrix per
 *      convolution, from the general heap, outside every arena and outside
 *      FePlan.total_activation_bytes. It scales with window length: at 2000
 *      samples it peaks at 264,000 bytes against a 49,024-byte planned
 *      bound, which exceeds the whole 255 KB heap. At 512 samples it peaks
 *      at 67,584 bytes and fits. See acousticferrite/im2col.py.
 *
 * The second is why the window is 512 samples and not the 2000 the model was
 * designed around.
 */
/* Activations are allocated AFTER the load, sized from the plan the artifact
 * carries, plus this much slack for the FeTensor metadata fe_plan_apply
 * carves out of the same arena. */
#define ACT_SLACK    (16u * 1024u)
/* Input is 2 x 512 float32 = 4,096 bytes. Kept out of both heap arenas so
 * neither competes with the im2col scratch for a contiguous block, and small
 * enough in .bss that it barely dents the largest free DRAM region. */
#define IO_ARENA     (8u * 1024u)

/* ~25 KB. In .bss, never on the stack -- the FreeRTOS main task stack is
 * 8 KB and this alone would overflow it six times over. */
static FeModel  model;
static FeArena  weight_arena, act_arena, io_arena;
static unsigned char io_buf[IO_ARENA] __attribute__((aligned(64)));

static size_t align_up_sz(size_t v, size_t a) { return (v + a - 1u) & ~(a - 1u); }

/* Heap hooks for femd_load_exact. heap_caps_aligned_alloc memory must be
 * released with heap_caps_free. */
static void *wa_alloc(size_t align, size_t size) {
    return heap_caps_aligned_alloc(align, size, MALLOC_CAP_8BIT);
}
static void wa_free(void *p) { heap_caps_free(p); }

/* What the same graph would cost if every planned tensor got its own region.
 * Uses FERRITE_PLANNER_ALIGN rather than a literal, so the ratio against
 * model.plan.total_activation_bytes is like-for-like on a target that aligns
 * to 4 instead of 64. */
static size_t naive_activation_bytes(const FePlan *plan) {
    size_t naive = 0;
    for (int i = 0; i < plan->n_lifetimes; i++)
        naive += align_up_sz((size_t)plan->lifetimes[i].size_bytes,
                             FERRITE_PLANNER_ALIGN);
    return naive;
}

static void report_chip(void) {
    esp_chip_info_t info;
    esp_chip_info(&info);
    const char *m = "unknown";
    switch (info.model) {
        case CHIP_ESP32:   m = "ESP32";    break;
        case CHIP_ESP32S2: m = "ESP32-S2"; break;
        case CHIP_ESP32S3: m = "ESP32-S3"; break;
        case CHIP_ESP32C3: m = "ESP32-C3"; break;
        default: break;
    }
    printf("\n=====================================================\n");
    printf("  AcousticLeakNet-Micro on Ferrite / %s\n", m);
    printf("  %d core(s), silicon rev %d\n", info.cores, info.revision);
    printf("  heap free : %u bytes\n", (unsigned)esp_get_free_heap_size());
    printf("  DRAM free : %u bytes\n",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT));
    printf("  ceilings  : %d nodes / %d tensors / rank %d / align %d\n",
           FE_MAX_NODES, FE_MAX_TENSORS, FERRITE_MAX_DIMS,
           FERRITE_PLANNER_ALIGN);
    printf("=====================================================\n\n");
}

void app_main(void) {
    report_chip();

    /* Stage 2: establish units and memory configuration on the device. */
    printf("FERRITE_JSON {\"instr\":\"env\",\"schema\":\"ferrite-s3-instr/1\","
           "\"stack_type_bytes\":%u,\"main_task_stack_bytes\":%u,"
           "\"internal_total\":%u,\"spiram_total\":%u,"
           "\"warmup_runs\":%d,\"bench_runs\":%d,\"windows\":%d}\n",
           (unsigned)sizeof(StackType_t),
           (unsigned)CONFIG_ESP_MAIN_TASK_STACK_SIZE,
           (unsigned)heap_caps_get_total_size(INSTR_CAPS),
           (unsigned)heap_caps_get_total_size(MALLOC_CAP_SPIRAM),
           BENCH_WARMUP, BENCH_RUNS, TEST_BANK_WINDOWS);

    const size_t heap_before = esp_get_free_heap_size();
    const size_t femd_bytes  = sizeof(acoustic_model_femd);

    printf("heap: %u bytes free, largest contiguous block %u bytes\n",
           (unsigned)heap_before,
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));

    /* ---- load into an artifact-sized weight arena, then size the
     *      activation arena ---- */
    fe_arena_init(&io_arena, io_buf, IO_ARENA);

    instr_phase("pre_load");

    /* Includes both passes of femd_load_exact (validate, then reload). */
    const uint64_t t_load0 = fe_platform_now_ns();
    FemdWeightSizing ws;
    FeStatus s = femd_load_exact(acoustic_model_femd, femd_bytes,
                                 wa_alloc, wa_free, &weight_arena, &model, &ws);
    const uint64_t load_ns = fe_platform_now_ns() - t_load0;
    if (s != FE_OK) {
        printf("FATAL: model load failed with %d (probe arena %u bytes, "
               "measured need %u bytes); largest contiguous block is %u "
               "bytes\n", (int)s, (unsigned)ws.probe_bytes,
               (unsigned)ws.arena_bytes,
               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
        return;
    }

    instr_phase("post_load");

    const size_t copied  = fe_arena_used(&weight_arena);
    const size_t planned = model.plan.total_activation_bytes;
    const size_t naive   = naive_activation_bytes(&model.plan);

    printf("model\n");
    printf("  nodes            %d\n", model.graph.n_nodes);
    printf("  tensors          %d\n", model.graph.n_tensors);
    printf("  femd in flash    %u bytes\n", (unsigned)femd_bytes);
    printf("  copied to RAM    %u bytes (%.1f%% of the blob)\n",
           (unsigned)copied, 100.0 * (double)copied / (double)femd_bytes);
    printf("  weight arena     %u bytes (probe bound %u, load %u + run %u)\n",
           (unsigned)ws.arena_bytes, (unsigned)ws.probe_bytes,
           (unsigned)ws.load_bytes, (unsigned)ws.run_extra);
    printf("  load time        %.2f ms (two passes)\n", (double)load_ns / 1e6);
    printf("\nactivations\n");
    printf("  planned          %u bytes\n", (unsigned)planned);
    printf("  naive            %u bytes\n", (unsigned)naive);
    printf("  saved            %.1f%%\n",
           naive ? 100.0 * (1.0 - (double)planned / (double)naive) : 0.0);
    printf("  device runs to determine this bound: 0\n");

    /* Now that the bound is known, ask for exactly that much. This is the
     * claim made operational: the allocation is sized from the artifact, on
     * the first boot, without a single trial run. */
    const size_t act_want = planned + ACT_SLACK;
    unsigned char *abuf = heap_caps_aligned_alloc(64, act_want,
                                                  MALLOC_CAP_8BIT);
    if (!abuf) {
        printf("FATAL: could not allocate the %u-byte activation arena; "
               "largest contiguous block is %u bytes\n", (unsigned)act_want,
               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
        return;
    }
    fe_arena_init(&act_arena, abuf, act_want);
    printf("  arena requested  %u bytes (bound + %u slack)\n",
           (unsigned)act_want, (unsigned)ACT_SLACK);

    /* ---- the test bank ----
     *
     * Twelve synthetic two-sensor windows, one per (material, condition),
     * generated by acousticferrite/pipe_noise.py and embedded as flash-
     * resident const floats. They are copied into the input tensor one at a
     * time; nothing is streamed, so the device run is exactly reproducible
     * and can be diffed against the host run of the same bank.
     *
     * These are synthetic. The model was trained on the same generator, so
     * anything it gets right here is in-domain performance and nothing more.
     */
    const int ch = model.in_shape[1], len = model.in_shape[2];
    if (ch != TEST_BANK_CHANNELS || len != TEST_BANK_LENGTH) {
        printf("FATAL: model wants %dx%d but the bank is %dx%d\n",
               ch, len, TEST_BANK_CHANNELS, TEST_BANK_LENGTH);
        return;
    }

    FeTensor *t_in  = fe_arena_alloc_tensor(&io_arena, DTYPE_FLOAT32,
                                            model.in_ndim, model.in_shape);
    int out_shape[2] = { 1, 3 };
    FeTensor *t_out = fe_arena_alloc_tensor(&io_arena, DTYPE_FLOAT32,
                                            2, out_shape);
    if (!t_in || !t_out) {
        printf("FATAL: could not allocate input/output tensors from the "
               "%u-byte io arena\n", (unsigned)IO_ARENA);
        return;
    }
    printf("\ninput              %dx%d float32 (%u bytes, in .bss)\n",
           ch, len, (unsigned)t_in->nbytes);
    printf("bank               %d windows, %u bytes in flash\n",
           TEST_BANK_WINDOWS, (unsigned)sizeof(test_bank));

    instr_phase("pre_workload");

    /* Warm up on the first window so the timed runs are not paying for a
     * cold instruction cache. */
    memcpy(t_in->data, test_bank[0], (size_t)ch * len * sizeof(float));

    /* Stage 2: one cold inference first -- the first fe_model_run after the
     * load -- timed exactly like the bank runs. It is an additional call on
     * the same window 0 input, before the unchanged 5-run warm-up. */
    {
        InstrRun *ir = &instr_run[instr_n++];
        instr_begin(ir);
        const uint64_t a = fe_platform_now_ns();
        FeStatus rs = fe_model_run(&model, &weight_arena, &act_arena,
                                   t_in, t_out);
        const uint64_t dt = fe_platform_now_ns() - a;
        instr_end(ir, dt);
        if (rs != FE_OK) {
            printf("FATAL: fe_model_run failed on the cold run\n");
            return;
        }
    }

    for (int i = 0; i < BENCH_WARMUP; i++) {
        InstrRun *ir = &instr_run[instr_n++];
        instr_begin(ir);
        const uint64_t a = fe_platform_now_ns();
        FeStatus rs = fe_model_run(&model, &weight_arena, &act_arena,
                                   t_in, t_out);
        const uint64_t dt = fe_platform_now_ns() - a;
        instr_end(ir, dt);
        if (rs != FE_OK) {
            printf("FATAL: fe_model_run failed during warmup\n");
            return;
        }
    }

    printf("\n%-22s %8s %8s   %8s %8s %8s   %9s\n",
           "window", "truth", "det", "pos", "sev", "raw[0]", "us/run");

    uint64_t bank_total_ns = 0;
    uint64_t bank_min_ns = UINT64_MAX, bank_max_ns = 0;
    size_t   act_peak = 0;
    int      n_runs = 0, n_nonfinite = 0;

    for (int w = 0; w < TEST_BANK_WINDOWS; w++) {
        memcpy(t_in->data, test_bank[w], (size_t)ch * len * sizeof(float));

        /* Repeat each window so per-window latency is a mean, and so a
         * data-dependent timing difference would show up as a difference
         * between windows rather than as run-to-run noise. */
        uint64_t win_ns = 0;
        for (int r = 0; r < BENCH_RUNS; r++) {
            InstrRun *ir = &instr_run[instr_n++];
            instr_begin(ir);
            const uint64_t a = fe_platform_now_ns();
            FeStatus rs = fe_model_run(&model, &weight_arena, &act_arena,
                                       t_in, t_out);
            const uint64_t dt = fe_platform_now_ns() - a;
            instr_end(ir, dt);
            if (rs != FE_OK) {
                printf("FATAL: window %d run %d failed with %d\n",
                       w, r, (int)rs);
                return;
            }
            win_ns += dt;
            if (dt < bank_min_ns) bank_min_ns = dt;
            if (dt > bank_max_ns) bank_max_ns = dt;
            n_runs++;

            /* Yield AFTER the interval is closed. Each inference takes ~53 ms
             * and this loop never blocks otherwise, so IDLE0 starves and the
             * task watchdog fires every 5 s -- and its backtrace printing
             * lands inside a timed run, which is where an 87.8 ms outlier
             * came from on the first sweep. The delay sits outside the
             * measured region, so it costs wall-clock time and nothing
             * else. */
            vTaskDelay(1);
        }
        bank_total_ns += win_ns;
        instr_largest_after_window[w] =
            (uint32_t)heap_caps_get_largest_free_block(INSTR_CAPS);
        if (fe_arena_peak(&act_arena) > act_peak)
            act_peak = fe_arena_peak(&act_arena);

        const float *raw = (const float *)t_out->data;
        /* The head nonlinearities, lifted out of the graph because FEMD
         * carries one output and Ferrite has no Softplus kernel. */
        const float det = 1.0f / (1.0f + expf(-raw[0]));
        const float pos = 1.0f / (1.0f + expf(-raw[1]));
        const float sev = log1pf(expf(raw[2]));

        for (int k = 0; k < 3; k++)
            if (!isfinite(raw[k])) n_nonfinite++;

        const double us = (double)win_ns / BENCH_RUNS / 1e3;
        printf("%-22s %8.1f %8.4f   %8.4f %8.4f %+8.4f   %9.1f\n",
               test_bank_labels[w], (double)test_bank_truth[w][0],
               det, pos, sev, raw[0], us);

        /* One line per window, so the host can diff device against host
         * elementwise rather than eyeballing the table. */
        printf("FERRITE_JSON {\"window\":%d,\"label\":\"%s\","
               "\"truth_det\":%.1f,\"truth_pos\":%.6f,\"truth_sev\":%.6f,"
               "\"raw\":[%.7e,%.7e,%.7e],"
               "\"det\":%.7f,\"pos\":%.7f,\"sev\":%.7f,"
               "\"latency_us\":%.1f}\n",
               w, test_bank_labels[w],
               (double)test_bank_truth[w][0], (double)test_bank_truth[w][1],
               (double)test_bank_truth[w][2],
               raw[0], raw[1], raw[2], det, pos, sev, us);
    }

    const double mean_us = (double)bank_total_ns / n_runs / 1e3;
    const size_t heap_after = esp_get_free_heap_size();

    /* Stage 2: sampled after the existing heap_after, so it cannot move it. */
    instr_phase("post_workload");

    printf("\nlatency across the whole bank (%d windows x %d runs)\n",
           TEST_BANK_WINDOWS, BENCH_RUNS);
    printf("  mean             %.1f us\n", mean_us);
    printf("  min / max        %.1f / %.1f us\n",
           (double)bank_min_ns / 1e3, (double)bank_max_ns / 1e3);
    printf("  spread           %.1f us (%.3f%% of mean)\n",
           (double)(bank_max_ns - bank_min_ns) / 1e3,
           100.0 * (double)(bank_max_ns - bank_min_ns) / (double)bank_total_ns
               * n_runs);
    printf("  throughput       %.1f inferences/s\n", 1e6 / mean_us);
    printf("\nmemory\n");
    printf("  act arena peak   %u bytes (of %u allocated)\n",
           (unsigned)act_peak, (unsigned)act_want);
    printf("  weight arena     %u bytes (of %u allocated)\n",
           (unsigned)fe_arena_used(&weight_arena), (unsigned)ws.arena_bytes);
    printf("  heap before/after %u / %u bytes\n",
           (unsigned)heap_before, (unsigned)heap_after);
    printf("  non-finite outputs: %d\n", n_nonfinite);

    printf("\nFERRITE_JSON {\"summary\":1,\"model\":\"acousticleaknet_micro\","
           "\"windows\":%d,\"runs_per_window\":%d,"
           "\"nodes\":%d,\"tensors\":%d,"
           "\"femd_bytes\":%u,\"weight_bytes_copied\":%u,"
           "\"activation_bytes_planned\":%u,\"activation_bytes_naive\":%u,"
           "\"activation_arena_peak\":%u,"
           "\"device_runs_to_determine_bound\":0,"
           "\"load_ms\":%.3f,\"latency_us_mean\":%.1f,"
           "\"latency_us_min\":%.1f,\"latency_us_max\":%.1f,"
           "\"non_finite_outputs\":%d,"
           "\"heap_free_before\":%u,\"heap_free_after\":%u}\n",
           TEST_BANK_WINDOWS, BENCH_RUNS,
           model.graph.n_nodes, model.graph.n_tensors,
           (unsigned)femd_bytes, (unsigned)copied,
           (unsigned)planned, (unsigned)naive, (unsigned)act_peak,
           (double)load_ns / 1e6, mean_us,
           (double)bank_min_ns / 1e3, (double)bank_max_ns / 1e3,
           n_nonfinite, (unsigned)heap_before, (unsigned)heap_after);

    /* Stage 2: the per-run records, emitted only now that every run is done. */
    instr_report();
    instr_phase("end");

    printf("\ndone.\n");
}
