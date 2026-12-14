/*
 * tests/test_weight_arena.c -- the AcousticLeakNet-Micro firmware's
 * artifact-sized weight arena (acousticferrite/firmware/main/weight_arena.h).
 *
 * The firmware used to allocate a fixed 112 KB weight arena. femd_load_exact
 * replaces it with a validating load into a proven upper bound, then an
 * exact allocation and a reload. What is checked here, on real artifacts
 * written by fe_model_save and on a hand-built FP16 artifact:
 *
 *   exact      the final arena is exactly what the loader uses: one byte
 *              less and fe_model_load_mem refuses (FE_ERR_NOMEM);
 *   aliasing   a v2 artifact from an aligned buffer copies no payload, so
 *              the arena holds only FeTensor headers;
 *   bound      femd_weight_arena_bound covers the load at every buffer
 *              alignment 0..15 (aliased, partly copied, fully copied), with
 *              and without INT8 per-channel scales;
 *   output     every sized model runs bit-identically to a reference run
 *              from an oversized arena, and an FP32 run adds nothing;
 *   shadows    femd_weight_run_extra covers the FP32 shadows fe_model_run
 *              adds for FLOAT16/BFLOAT16 weights, and without it the first
 *              run fails -- the term is necessary, not decorative;
 *   failures   a probe or exact allocation failure, or an invalid artifact,
 *              returns an error and leaves nothing allocated.
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../core/fp16.h"
#include "../graph/graph.h"
#include "../planner/memory_planner.h"
#include "../runtime/model_ser.h"
#include "../importer/onnx.h"
#include "../quantization/quant.h"
#include "../acousticferrite/firmware/main/weight_arena.h"

/* ---- a counting bump allocator standing in for heap_caps ------------- */

#define POOL (4u << 20)
static unsigned char g_pool[POOL] __attribute__((aligned(64)));
static size_t g_pool_off;
static int g_live, g_allocs, g_fail_at;    /* g_fail_at: 1-based, 0 = never */

static void *t_alloc(size_t align, size_t size) {
    g_allocs++;
    if (g_fail_at && g_allocs == g_fail_at) return NULL;
    size_t off = (g_pool_off + align - 1) & ~(align - 1);
    assert(off + size <= POOL);
    g_pool_off = off + size;
    g_live++;
    return g_pool + off;
}
static void t_free(void *p) { if (p) g_live--; }
static void pool_reset(int fail_at) {
    g_pool_off = 0; g_live = 0; g_allocs = 0; g_fail_at = fail_at;
}

/* ---- artifacts ---------------------------------------------------------- */

static unsigned char g_src_w[1u << 20] __attribute__((aligned(64)));
static unsigned char g_art[2][1u << 20] __attribute__((aligned(64)));
static size_t g_art_n[2];
static float g_in[1u << 14];
static int g_in_n, g_out_n;

/* Import, (optionally) quantize, plan with the default (v2) planner, save. */
static void build_artifact(int slot, const char *onnx, int quantize) {
    FeGraph g;
    FeArena wa;
    fe_arena_init(&wa, g_src_w, sizeof g_src_w);
    assert(fe_onnx_load(&g, &wa, onnx) == FE_OK);
    if (quantize) assert(fe_quantize_model(&g, &wa) == FE_OK);
    const int in_t = fe_graph_find_input(&g), out_t = fe_graph_find_output(&g);
    assert(in_t >= 0 && out_t >= 0);

    FePlanOptions popt;
    fe_plan_options_default(&popt);
    FePlan plan;
    assert(fe_plan_memory_ex(&g, &plan, &popt) == FE_OK);

    const char *path = "tests/test_weight_arena.femd";
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fe_model_save(f, &g, &plan, in_t, out_t) == FE_OK);
    fclose(f);
    f = fopen(path, "rb");
    assert(f);
    g_art_n[slot] = fread(g_art[slot], 1, sizeof g_art[slot], f);
    fclose(f);
    remove(path);
    assert(g_art_n[slot] > 0 && g_art_n[slot] < sizeof g_art[slot]);
}

/* ---- running a loaded model --------------------------------------------- */

static unsigned char g_act[1u << 20] __attribute__((aligned(64)));
static unsigned char g_big_w[1u << 20] __attribute__((aligned(64)));
static FeModel g_m, g_ref_m;

static void make_input(const FeModel *m) {
    g_in_n = 1;
    for (int d = 0; d < m->in_ndim; d++) g_in_n *= m->in_shape[d];
    assert(g_in_n <= (int)(sizeof g_in / sizeof g_in[0]));
    for (int i = 0; i < g_in_n; i++) g_in[i] = 0.5f + 0.5f * sinf(0.037f * (float)i);
}

static FeStatus run(FeModel *m, FeArena *wa, float *out, int *out_n) {
    const FeTensorEntry *oe = &m->graph.tensors[m->out_tidx];
    FeTensor *in = fe_tensor_alloc(DTYPE_FLOAT32, m->in_ndim, m->in_shape);
    FeTensor *o  = fe_tensor_alloc(oe->dtype, oe->ndim, oe->shape);
    assert(in && o);
    memcpy(in->data, g_in, (size_t)g_in_n * sizeof(float));
    FeArena aa;
    fe_arena_init(&aa, g_act, sizeof g_act);
    FeStatus s = fe_model_run(m, wa, &aa, in, o);
    *out_n = (int)(o->nbytes / sizeof(float));
    if (s == FE_OK) memcpy(out, o->data, o->nbytes);
    fe_tensor_free(in);
    fe_tensor_free(o);
    return s;
}

static float g_ref[4096], g_got[4096];

/* Reference output: the same bytes loaded into a 1 MB arena. */
static void reference(const unsigned char *art, size_t n) {
    FeArena wa;
    fe_arena_init(&wa, g_big_w, sizeof g_big_w);
    assert(fe_model_load_mem(art, n, &wa, &g_ref_m) == FE_OK);
    make_input(&g_ref_m);
    assert(run(&g_ref_m, &wa, g_ref, &g_out_n) == FE_OK);
}

static int n_weights(const FeModel *m) {
    int k = 0;
    for (int i = 0; i < m->graph.n_tensors; i++) k += m->graph.tensors[i].is_weight;
    return k;
}
static int n_aliased(const FeModel *m, const unsigned char *art, size_t n) {
    int k = 0;
    for (int i = 0; i < m->graph.n_tensors; i++) {
        const FeTensorEntry *e = &m->graph.tensors[i];
        if (!e->is_weight) continue;
        const unsigned char *d = (const unsigned char *)e->tensor->data;
        k += d >= art && d < art + n;
    }
    return k;
}

/* femd_load_exact on `art`, then every property that must hold. Returns the
 * number of weights aliased in place. */
static int check_exact(const char *label, const unsigned char *art, size_t n) {
    pool_reset(0);
    FeArena wa;
    FemdWeightSizing ws;
    FeStatus s = femd_load_exact(art, n, t_alloc, t_free, &wa, &g_m, &ws);
    if (s != FE_OK) fprintf(stderr, "FAIL %s: status %d\n", label, s);
    assert(s == FE_OK);
    assert(g_live == 1 && g_allocs == 2);              /* probe freed */
    assert(ws.probe_bytes == femd_weight_arena_bound(n));
    assert(ws.load_bytes <= ws.probe_bytes);           /* the bound holds */
    assert(ws.arena_bytes == ws.load_bytes + ws.run_extra ||
           ws.arena_bytes == FEMD_WA_DATA_ALIGN);
    assert(wa.size == ws.arena_bytes);
    assert(fe_arena_used(&wa) == ws.load_bytes);       /* reload == measured */

    /* Exact: one byte less and the loader itself refuses. */
    if (ws.run_extra == 0 && ws.load_bytes > 0) {
        static unsigned char tight[1u << 20] __attribute__((aligned(64)));
        FeArena ta;
        FeModel tm;
        fe_arena_init(&ta, tight, ws.load_bytes - 1);
        assert(fe_model_load_mem(art, n, &ta, &tm) == FE_ERR_NOMEM);
        assert(ta.offset == 0 && ta.peak == 0);        /* transactional */
    }

    /* Output: bit-identical to the oversized reference; no FP32 growth. */
    int on = 0;
    assert(run(&g_m, &wa, g_got, &on) == FE_OK);
    assert(on == g_out_n && memcmp(g_got, g_ref, (size_t)on * sizeof(float)) == 0);
    assert(fe_arena_used(&wa) <= wa.size);
    if (ws.run_extra == 0) assert(fe_arena_used(&wa) == ws.load_bytes);

    const int al = n_aliased(&g_m, art, n);
    printf("  %-28s femd %6zu  bound %7zu  load %6zu  extra %4zu  arena %6zu  "
           "aliased %d/%d\n", label, n, ws.probe_bytes, ws.load_bytes,
           ws.run_extra, ws.arena_bytes, al, n_weights(&g_m));
    return al;
}

/* ---- tests -------------------------------------------------------------- */

static unsigned char g_shift[(1u << 20) + 64] __attribute__((aligned(64)));

/* Every buffer alignment: offset 0 aliases every weight (headers only);
 * odd offsets copy every FP32 payload; the bound holds throughout. */
static void test_alignment_sweep(int slot, const char *name) {
    reference(g_art[slot], g_art_n[slot]);
    for (int off = 0; off < 16; off++) {
        memcpy(g_shift + off, g_art[slot], g_art_n[slot]);
        char label[64];
        snprintf(label, sizeof label, "%s @+%d", name, off);
        const int al = check_exact(label, g_shift + off, g_art_n[slot]);
        if (off == 0) {
            /* v2 from an aligned buffer: nothing copied, headers only. */
            assert(al == n_weights(&g_m));
            FemdWeightSizing ws;
            FeArena wa;
            pool_reset(0);
            assert(femd_load_exact(g_shift, g_art_n[slot], t_alloc, t_free,
                                   &wa, &g_m, &ws) == FE_OK);
            int scales = 0;
            for (int i = 0; i < g_m.graph.n_tensors; i++)
                scales += g_m.graph.tensors[i].n_scales;
            if (scales == 0)
                assert(ws.load_bytes ==
                       (size_t)n_weights(&g_m) * sizeof(FeTensor));
        }
    }
    printf("PASS test_alignment_sweep (%s)\n", name);
}

static void test_alloc_failures(void) {
    FeArena wa;
    FemdWeightSizing ws;
    pool_reset(1);                                    /* probe fails */
    assert(femd_load_exact(g_art[0], g_art_n[0], t_alloc, t_free, &wa, &g_m,
                           &ws) == FE_ERR_NOMEM);
    assert(g_live == 0 && g_allocs == 1);
    pool_reset(2);                                    /* exact fails */
    assert(femd_load_exact(g_art[0], g_art_n[0], t_alloc, t_free, &wa, &g_m,
                           &ws) == FE_ERR_NOMEM);
    assert(g_live == 0 && g_allocs == 2);
    printf("PASS test_alloc_failures\n");
}

static void test_invalid_artifact(void) {
    static unsigned char bad[1u << 20] __attribute__((aligned(64)));
    FeArena wa;
    FemdWeightSizing ws;
    memcpy(bad, g_art[0], g_art_n[0]);
    bad[0] = 'X';                                     /* bad magic */
    pool_reset(0);
    FeStatus s = femd_load_exact(bad, g_art_n[0], t_alloc, t_free, &wa, &g_m, &ws);
    assert(s != FE_OK && s != FE_ERR_NOMEM);
    assert(g_live == 0 && g_allocs == 1);             /* no exact alloc */
    memcpy(bad, g_art[0], g_art_n[0]);
    pool_reset(0);                                    /* truncated */
    s = femd_load_exact(bad, g_art_n[0] - 7, t_alloc, t_free, &wa, &g_m, &ws);
    assert(s != FE_OK);
    assert(g_live == 0 && g_allocs == 1);
    assert(femd_load_exact(NULL, 1, t_alloc, t_free, &wa, &g_m, &ws) == FE_ERR_NULL);
    printf("PASS test_invalid_artifact\n");
}

/* ---- FP16 weight: the run-time shadow term ------------------------------ */
/* One node y[1,4] = x[1,4] MATMUL W[4,4], W FLOAT16 (v1 artifact, built
 * byte by byte as in tests/test_fp16_shadow.c). */
static size_t put(unsigned char *b, size_t at, const void *p, size_t n) {
    memcpy(b + at, p, n); return at + n;
}
static size_t u8(unsigned char *b, size_t at, uint8_t v) { return put(b, at, &v, 1); }
static size_t u32(unsigned char *b, size_t at, uint32_t v) {
    unsigned char x[4];
    for (int i = 0; i < 4; i++) x[i] = (unsigned char)(v >> (8 * i));
    return put(b, at, x, 4);
}
static size_t u64(unsigned char *b, size_t at, uint64_t v) {
    unsigned char x[8];
    for (int i = 0; i < 8; i++) x[i] = (unsigned char)(v >> (8 * i));
    return put(b, at, x, 8);
}
static size_t act14(unsigned char *b, size_t at) {
    at = u8(b, at, 0); at = u8(b, at, DTYPE_FLOAT32); at = u8(b, at, 2);
    at = u32(b, at, 1); at = u32(b, at, 4);
    at = u32(b, at, 0); return u32(b, at, 0);
}
static size_t fp16_artifact(unsigned char *b) {
    size_t at = put(b, 0, "FEMD", 4);
    at = u32(b, at, 1); at = u32(b, at, 3); at = u32(b, at, 1);
    at = u32(b, at, 0); at = u32(b, at, 2);
    at = u8(b, at, 2); at = u32(b, at, 1); at = u32(b, at, 4);
    at = act14(b, at);
    at = u8(b, at, 1); at = u8(b, at, DTYPE_FLOAT16); at = u8(b, at, 2);
    at = u32(b, at, 4); at = u32(b, at, 4);
    at = u32(b, at, 0); at = u32(b, at, 0);
    at = u64(b, at, 32);
    for (int i = 0; i < 16; i++) {
        const uint16_t h = fe_f32_to_fp16((float)(i % 5) - 2.0f);
        at = u8(b, at, (uint8_t)(h & 0xFF)); at = u8(b, at, (uint8_t)(h >> 8));
    }
    at = act14(b, at);
    at = u8(b, at, FE_OP_MATMUL); at = u8(b, at, 2); at = u8(b, at, 1);
    at = u32(b, at, 0); at = u32(b, at, 1); at = u32(b, at, 2);
    at = u64(b, at, 16); at = u32(b, at, 1);
    at = u32(b, at, 2); at = u32(b, at, 0); at = u32(b, at, 0); at = u32(b, at, 16);
    at = u64(b, at, UINT64_MAX); at = u64(b, at, UINT64_MAX); return u64(b, at, 0);
}

static void test_fp16_shadow_extra(void) {
    static unsigned char art[512] __attribute__((aligned(64)));
    const size_t n = fp16_artifact(art);
    reference(art, n);

    /* With the run term: sized arena runs, and the shadow fits inside. */
    check_exact("fp16 matmul (shadow)", art, n);
    FemdWeightSizing ws;
    FeArena wa;
    pool_reset(0);
    assert(femd_load_exact(art, n, t_alloc, t_free, &wa, &g_m, &ws) == FE_OK);
    assert(ws.run_extra > 0);
    int on = 0;
    assert(run(&g_m, &wa, g_got, &on) == FE_OK);
    assert(fe_arena_used(&wa) > ws.load_bytes);       /* a shadow was made */
    assert(fe_arena_used(&wa) <= ws.arena_bytes);

    /* Without it: the load fits, the first run cannot. */
    static unsigned char only[4096] __attribute__((aligned(64)));
    FeArena oa;
    FeModel om;
    fe_arena_init(&oa, only, ws.load_bytes);
    assert(fe_model_load_mem(art, n, &oa, &om) == FE_OK);
    assert(run(&om, &oa, g_got, &on) == FE_ERR_NOMEM);
    printf("PASS test_fp16_shadow_extra\n");
}

static void test_bound_arithmetic(void) {
    const size_t per = femd_wa_per_tensor_overhead();
    assert(per == (_Alignof(float) - 1) + (_Alignof(FeTensor) - 1) +
                  sizeof(FeTensor) + 63);
    assert(femd_weight_arena_bound(1000) == 1000 + (size_t)FE_MAX_TENSORS * per);
    assert(femd_weight_arena_bound(SIZE_MAX) == 0);   /* overflow refused */
    printf("PASS test_bound_arithmetic (per-tensor %zu, FE_MAX_TENSORS %d, "
           "sizeof(FeTensor) %zu)\n", per, FE_MAX_TENSORS, sizeof(FeTensor));
}

int main(void) {
    build_artifact(0, "tests/tiny_mlp.onnx", 0);      /* FP32, v2 */
    build_artifact(1, "tests/mnist.onnx", 1);         /* INT8 + scales */
    test_bound_arithmetic();
    test_alignment_sweep(0, "tiny_mlp fp32");
    test_alignment_sweep(1, "mnist int8");
    test_alloc_failures();
    test_invalid_artifact();
    test_fp16_shadow_extra();
    printf("PASS test_weight_arena\n");
    return 0;
}
