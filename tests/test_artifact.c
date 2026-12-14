/*
 * tests/test_artifact.c — FEMD artifact round-trip (Section 2.2).
 *
 * Loads tests/tiny_mlp.onnx, computes the memory plan, saves a FEMD artifact,
 * reloads it into a fresh arena pair, and runs it with fe_model_run — the
 * device-only path. Verifies:
 *   - artifact plan matches the direct fe_plan_memory result on the live graph
 *   - fe_model_run output matches fe_runtime_run (same kernels, same plan)
 *   - the loader rejects: bad magic, bad version, truncated payload, and
 *     trailing garbage (strict EOF check)
 *   - fe_model_run rejects an input whose shape differs from the artifact's
 *     planned input shape
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../planner/memory_planner.h"
#include "../runtime/engine.h"
#include "../runtime/model_ser.h"
#include "../importer/onnx.h"
#include "../quantization/quant.h"

#define BUF_SIZE (1024 * 1024)

static unsigned char wbuf[BUF_SIZE] __attribute__((aligned(64)));
static unsigned char abuf[BUF_SIZE] __attribute__((aligned(64)));
static unsigned char wbuf2[BUF_SIZE] __attribute__((aligned(64)));
static unsigned char abuf2[BUF_SIZE] __attribute__((aligned(64)));

static int tensors_close(const FeTensor *a, const FeTensor *b) {
    if (!a || !b) return 0;
    if (a->dtype != b->dtype || a->ndim != b->ndim) return 0;
    int n = 1;
    for (int d = 0; d < a->ndim; d++) {
        if (a->shape[d] != b->shape[d]) return 0;
        n *= a->shape[d];
    }
    const float *fa = (const float *)a->data;
    const float *fb = (const float *)b->data;
    for (int i = 0; i < n; i++)
        if (fabsf(fa[i] - fb[i]) > 1e-4f * (fabsf(fa[i]) + 1.0f))
            return 0;
    return 1;
}

static size_t read_all(const char *path, unsigned char **out) {
    FILE *f = fopen(path, "rb");
    assert(f);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    unsigned char *buf = (unsigned char *)malloc((size_t)n);
    assert(buf);
    assert(fread(buf, 1, (size_t)n, f) == (size_t)n);
    fclose(f);
    *out = buf;
    return (size_t)n;
}

static void write_bytes(const char *path, const unsigned char *buf, size_t n) {
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(buf, 1, n, f) == n);
    fclose(f);
}

static void test_round_trip(void) {
    /* Load + plan the source model. */
    FeGraph g;
    FeArena src_wa;
    fe_arena_init(&src_wa, wbuf, BUF_SIZE);
    FeStatus s = fe_onnx_load(&g, &src_wa, "tests/tiny_mlp.onnx");
    assert(s == FE_OK);

    int in_tidx  = fe_graph_find_input(&g);
    int out_tidx = fe_graph_find_output(&g);
    assert(in_tidx >= 0 && out_tidx >= 0);

    FePlan plan;
    assert(fe_plan_memory(&g, &plan) == FE_OK);
    assert(plan.total_activation_bytes > 0);

    /* Reference output through the full engine. */
    FeRuntime rt;
    assert(fe_runtime_init(&rt, &g, wbuf, BUF_SIZE, abuf, BUF_SIZE) == FE_OK);

    const FeTensorEntry *ie = &g.tensors[in_tidx];
    const FeTensorEntry *oe = &g.tensors[out_tidx];
    assert(ie->ndim > 0 && ie->shape[0] > 0);   /* tiny_mlp is static */
    assert(oe->ndim > 0 && oe->shape[0] > 0);

    FeTensor *input = fe_tensor_alloc(ie->dtype, ie->ndim, ie->shape);
    FeTensor *ref   = fe_tensor_alloc(oe->dtype, oe->ndim, oe->shape);
    FeTensor *out   = fe_tensor_alloc(oe->dtype, oe->ndim, oe->shape);
    assert(input && ref && out);

    float *id = (float *)input->data;
    int in_n = 1;
    for (int d = 0; d < ie->ndim; d++) in_n *= ie->shape[d];
    for (int i = 0; i < in_n; i++)
        id[i] = sinf(0.123f * (float)i) * 2.0f + 0.5f;

    assert(fe_runtime_run(&rt, input, ref) == FE_OK);

    /* Save the artifact. */
    FILE *f = fopen("tests/test_artifact.femd", "wb");
    assert(f);
    assert(fe_model_save(f, &g, &plan, in_tidx, out_tidx) == FE_OK);
    fclose(f);

    /* Reload into a fresh arena pair and run through the device path. */
    FeArena wa2, aa2;
    fe_arena_init(&wa2, wbuf2, BUF_SIZE);
    fe_arena_init(&aa2, abuf2, BUF_SIZE);
    FeModel m;
    memset(&m, 0, sizeof(m));
    f = fopen("tests/test_artifact.femd", "rb");
    assert(f);
    assert(fe_model_load(f, &wa2, &m) == FE_OK);
    fclose(f);

    assert(m.n_steps == g.n_nodes);
    assert(m.in_tidx == in_tidx && m.out_tidx == out_tidx);
    assert(m.plan.total_activation_bytes == plan.total_activation_bytes);
    for (int i = 0; i < g.n_tensors; i++)
        assert(m.plan.offsets[i] == plan.offsets[i]);

    assert(fe_model_run(&m, &wa2, &aa2, input, out) == FE_OK);
    assert(tensors_close(ref, out));

    /* Wrong-shape input on the fixed-shape artifact must fail loudly. */
    int bad_shape[2] = { 1, ie->shape[ie->ndim - 1] + 1 };
    FeTensor *bad = fe_tensor_alloc(ie->dtype, 2, bad_shape);
    FeArena aa3;
    fe_arena_init(&aa3, abuf2, BUF_SIZE);
    assert(fe_model_run(&m, &wa2, &aa3, bad, out) == FE_ERR_SHAPE);

    fe_tensor_free(input);
    fe_tensor_free(ref);
    fe_tensor_free(out);
    fe_tensor_free(bad);
    printf("PASS test_round_trip (%d nodes, %d tensors, %zu B activations)\n",
           g.n_nodes, g.n_tensors, plan.total_activation_bytes);
}

static void test_corruption(void) {
    unsigned char *bytes;
    size_t n = read_all("tests/test_artifact.femd", &bytes);

    /* (1) Bad magic: first four bytes wrong. */
    unsigned char *bad_magic = (unsigned char *)malloc(n);
    memcpy(bad_magic, bytes, n);
    bad_magic[0] = 'X';
    write_bytes("tests/test_artifact_bad_magic.femd", bad_magic, n);

    /* (2) Bad version. */
    unsigned char *bad_ver = (unsigned char *)malloc(n);
    memcpy(bad_ver, bytes, n);
    bad_ver[4] = 0x09;   /* version 9 != 1 */
    write_bytes("tests/test_artifact_bad_ver.femd", bad_ver, n);

    /* (3) Truncated: drop the final plan bytes -> the loader hits EOF. */
    unsigned char *trunc = (unsigned char *)malloc(n - 1);
    memcpy(trunc, bytes, n - 1);
    write_bytes("tests/test_artifact_trunc.femd", trunc, n - 1);

    /* (4) Trailing garbage: strict EOF check must reject it. */
    unsigned char *trail = (unsigned char *)malloc(n + 4);
    memcpy(trail, bytes, n);
    trail[n] = trail[n + 1] = trail[n + 2] = trail[n + 3] = 0xAA;
    write_bytes("tests/test_artifact_trail.femd", trail, n + 4);

    FeArena wa;
    fe_arena_init(&wa, wbuf2, BUF_SIZE);
    FeModel m;
    FILE *f;

    f = fopen("tests/test_artifact_bad_magic.femd", "rb");
    assert(fe_model_load(f, &wa, &m) != FE_OK); fclose(f);
    f = fopen("tests/test_artifact_bad_ver.femd", "rb");
    assert(fe_model_load(f, &wa, &m) != FE_OK); fclose(f);
    f = fopen("tests/test_artifact_trunc.femd", "rb");
    assert(fe_model_load(f, &wa, &m) != FE_OK); fclose(f);
    f = fopen("tests/test_artifact_trail.femd", "rb");
    assert(fe_model_load(f, &wa, &m) != FE_OK); fclose(f);

    free(bytes);
    free(bad_magic);
    free(bad_ver);
    free(trunc);
    free(trail);
    printf("PASS test_corruption (magic, version, truncation, trailing)\n");
}

/*
 * A quantized model must survive save -> load -> run.
 *
 * This is a regression guard with a specific history: FEMD_MAX_SCALES was
 * 64, and per-channel quantization emits one scale per output channel, so
 * fe_model_save rejected anything wider than 64 with FE_ERR_SHAPE. The
 * MNIST classifier's first layer is 784->128 and needs 128, which is why
 * the fixture here is mnist.onnx rather than tiny_mlp.onnx -- tiny_mlp is
 * narrow enough to pass even with the bug present.
 */
static void test_quantized_round_trip(void) {
    FeGraph g;
    FeArena src_wa;
    fe_arena_init(&src_wa, wbuf, BUF_SIZE);
    assert(fe_onnx_load(&g, &src_wa, "tests/mnist.onnx") == FE_OK);

    int in_tidx  = fe_graph_find_input(&g);
    int out_tidx = fe_graph_find_output(&g);
    assert(in_tidx >= 0 && out_tidx >= 0);

    const FeTensorEntry *ie = &g.tensors[in_tidx];
    const FeTensorEntry *oe = &g.tensors[out_tidx];
    FeTensor *input = fe_tensor_alloc(ie->dtype, ie->ndim, ie->shape);
    FeTensor *ref   = fe_tensor_alloc(oe->dtype, oe->ndim, oe->shape);
    FeTensor *out   = fe_tensor_alloc(oe->dtype, oe->ndim, oe->shape);
    assert(input && ref && out);

    int in_n = 1;
    for (int d = 0; d < ie->ndim; d++) in_n *= ie->shape[d];
    float *id = (float *)input->data;
    for (int i = 0; i < in_n; i++)          /* pixel-like, in [0,1] */
        id[i] = 0.5f + 0.5f * sinf(0.037f * (float)i);

    /* FP32 reference, through the artifact path so both sides are alike. */
    FePlan plan;
    assert(fe_plan_memory(&g, &plan) == FE_OK);
    FILE *f = fopen("tests/test_artifact_q32.femd", "wb");
    assert(f);
    assert(fe_model_save(f, &g, &plan, in_tidx, out_tidx) == FE_OK);
    fclose(f);

    FeArena wa2, aa2;
    FeModel m32;
    fe_arena_init(&wa2, wbuf2, BUF_SIZE);
    fe_arena_init(&aa2, abuf2, BUF_SIZE);
    memset(&m32, 0, sizeof(m32));
    f = fopen("tests/test_artifact_q32.femd", "rb");
    assert(f);
    assert(fe_model_load(f, &wa2, &m32) == FE_OK);
    fclose(f);
    assert(fe_model_run(&m32, &wa2, &aa2, input, ref) == FE_OK);

    /* Quantize in place, then re-plan and save. */
    assert(fe_quantize_model(&g, &src_wa) == FE_OK);

    int widest = 0;
    for (int i = 0; i < g.n_tensors; i++)
        if (g.tensors[i].n_scales > widest) widest = g.tensors[i].n_scales;
    assert(widest > 64);        /* the case the old cap rejected */

    FePlan qplan;
    assert(fe_plan_memory(&g, &qplan) == FE_OK);
    f = fopen("tests/test_artifact_q8.femd", "wb");
    assert(f);
    assert(fe_model_save(f, &g, &qplan, in_tidx, out_tidx) == FE_OK);
    fclose(f);

    FeArena wa3, aa3;
    FeModel m8;
    fe_arena_init(&wa3, wbuf2, BUF_SIZE);   /* m32 is finished with */
    fe_arena_init(&aa3, abuf2, BUF_SIZE);
    memset(&m8, 0, sizeof(m8));
    f = fopen("tests/test_artifact_q8.femd", "rb");
    assert(f);
    assert(fe_model_load(f, &wa3, &m8) == FE_OK);
    fclose(f);

    /* The scales must survive the round trip, not merely be accepted. */
    int widest_back = 0, int8_weights = 0;
    for (int i = 0; i < m8.graph.n_tensors; i++) {
        const FeTensorEntry *e = &m8.graph.tensors[i];
        if (e->n_scales > widest_back) widest_back = e->n_scales;
        if (e->is_weight && e->dtype == DTYPE_INT8) int8_weights++;
    }
    assert(widest_back == widest);
    assert(int8_weights > 0);

    assert(fe_model_run(&m8, &wa3, &aa3, input, out) == FE_OK);

    /* INT8 will not match FP32 bit for bit; it must pick the same class. */
    const float *r = (const float *)ref->data;
    const float *o = (const float *)out->data;
    int n_out = 1;
    for (int d = 0; d < oe->ndim; d++) n_out *= oe->shape[d];
    int am_r = 0, am_o = 0;
    float span = 0.0f, worst = 0.0f;
    for (int i = 0; i < n_out; i++) {
        if (r[i] > r[am_r]) am_r = i;
        if (o[i] > o[am_o]) am_o = i;
        if (fabsf(r[i]) > span) span = fabsf(r[i]);
        float d = fabsf(r[i] - o[i]);
        if (d > worst) worst = d;
    }
    assert(am_r == am_o);
    assert(worst < 0.05f * span);   /* within 5% of the logit range */

    fe_tensor_free(input);
    fe_tensor_free(ref);
    fe_tensor_free(out);
    printf("PASS test_quantized_round_trip (%d scales, %d INT8 weights, "
           "argmax %d, max|diff| %.4f over span %.2f)\n",
           widest_back, int8_weights, am_r, (double)worst, (double)span);
}

/*
 * fe_model_load_mem must alias weights instead of copying them, and must
 * produce bit-identical output doing so.
 *
 * This is what lets a model larger than RAM run on a device: on an ESP32 a
 * `const` artifact array is XIP/flash-cached, so weight tensors can point
 * straight into flash and only activations occupy SRAM. Reuses the INT8
 * artifact the quantized test just wrote.
 */
static void test_zero_copy_load(void) {
    unsigned char *blob;
    size_t n = read_all("tests/test_artifact_q8.femd", &blob);

    /* Copying path. */
    FeArena wa, aa;
    FeModel copied;
    fe_arena_init(&wa, wbuf, BUF_SIZE);
    fe_arena_init(&aa, abuf, BUF_SIZE);
    memset(&copied, 0, sizeof(copied));
    FILE *f = fopen("tests/test_artifact_q8.femd", "rb");
    assert(f);
    assert(fe_model_load(f, &wa, &copied) == FE_OK);
    fclose(f);
    const size_t used_copy = fe_arena_used(&wa);

    /* Aliasing path. */
    FeArena wb, ab;
    FeModel aliased;
    fe_arena_init(&wb, wbuf2, BUF_SIZE);
    fe_arena_init(&ab, abuf2, BUF_SIZE);
    memset(&aliased, 0, sizeof(aliased));
    assert(fe_model_load_mem(blob, n, &wb, &aliased) == FE_OK);
    const size_t used_alias = fe_arena_used(&wb);

    /* INT8 weights are byte-aligned, so every one of them must alias. */
    int n_weights = 0, n_aliased = 0;
    size_t weight_bytes = 0;
    for (int i = 0; i < aliased.graph.n_tensors; i++) {
        const FeTensorEntry *e = &aliased.graph.tensors[i];
        if (!e->is_weight || !e->tensor) continue;
        n_weights++;
        weight_bytes += e->tensor->nbytes;
        const unsigned char *d = (const unsigned char *)e->tensor->data;
        if (d >= blob && d < blob + n) {
            n_aliased++;
            assert(!e->tensor->owns_data);   /* a view never frees */
        }
    }
    assert(n_weights > 0);
    assert(n_aliased > 0);
    /* The arena must not have paid for the bytes that were aliased. */
    assert(used_alias + weight_bytes / 2 < used_copy);

    /* Same weights, so the same answer -- exactly, not approximately. */
    const FeTensorEntry *ie = &copied.graph.tensors[copied.in_tidx];
    const FeTensorEntry *oe = &copied.graph.tensors[copied.out_tidx];
    FeTensor *in  = fe_tensor_alloc(ie->dtype, ie->ndim, ie->shape);
    FeTensor *o_a = fe_tensor_alloc(oe->dtype, oe->ndim, oe->shape);
    FeTensor *o_b = fe_tensor_alloc(oe->dtype, oe->ndim, oe->shape);
    assert(in && o_a && o_b);

    int in_n = 1;
    for (int d = 0; d < ie->ndim; d++) in_n *= ie->shape[d];
    float *id = (float *)in->data;
    for (int i = 0; i < in_n; i++)
        id[i] = 0.5f + 0.5f * sinf(0.041f * (float)i);

    assert(fe_model_run(&copied,  &wa, &aa, in, o_a) == FE_OK);
    assert(fe_model_run(&aliased, &wb, &ab, in, o_b) == FE_OK);

    int n_out = 1;
    for (int d = 0; d < oe->ndim; d++) n_out *= oe->shape[d];
    const float *a = (const float *)o_a->data;
    const float *b = (const float *)o_b->data;
    for (int i = 0; i < n_out; i++)
        assert(a[i] == b[i]);        /* bit-exact: same bytes, same kernels */

    fe_tensor_free(in);
    fe_tensor_free(o_a);
    fe_tensor_free(o_b);
    free(blob);
    printf("PASS test_zero_copy_load (%d/%d weights aliased, arena %zu -> %zu B, "
           "output bit-exact)\n", n_aliased, n_weights, used_copy, used_alias);
}

/* ------------------------------------------------------------------------
 * F-07: serialized sizes and offsets.
 *
 * A byte-level builder for the smallest real artifact -- t0[n] --RELU-->
 * t1[n], version 1, one lifetime for t1 -- with every plan field under the
 * test's control. Every case goes through the public loader
 * (fe_model_load_mem, and fe_model_load for one), and the accepted ones
 * through fe_model_run.
 * ------------------------------------------------------------------------ */

#include <stdint.h>

typedef struct {
    uint32_t n;             /* extent of t0 and t1 (float32, rank 1)      */
    uint8_t  nd1;           /* rank of t1: 1, or 0 for a scalar           */
    uint8_t  dt1;           /* dtype of t1 (float32 unless a test says)   */
    uint8_t  w2;            /* append weight t2[n] (float32) to the registry */
    uint64_t total;         /* total_activation_bytes                      */
    uint32_t n_lt;          /* 0 or 1 lifetimes                            */
    uint32_t lt_tidx, lt_first, lt_last, lt_bytes;
    uint64_t off[3];        /* offsets[] of t0, t1, t2                     */
    uint8_t  op;            /* the node's op: 0 is RELU (N3 uses SOFTMAX)  */
} FemdSpec;

static size_t fb_put(unsigned char *b, size_t at, const void *p, size_t n) {
    memcpy(b + at, p, n);
    return at + n;
}
static size_t fb_u8(unsigned char *b, size_t at, uint8_t v) {
    return fb_put(b, at, &v, 1);
}
static size_t fb_u32(unsigned char *b, size_t at, uint32_t v) {
    unsigned char x[4];
    for (int i = 0; i < 4; i++) x[i] = (unsigned char)(v >> (8 * i));
    return fb_put(b, at, x, 4);
}
static size_t fb_u64(unsigned char *b, size_t at, uint64_t v) {
    unsigned char x[8];
    for (int i = 0; i < 8; i++) x[i] = (unsigned char)(v >> (8 * i));
    return fb_put(b, at, x, 8);
}

static size_t femd_build(unsigned char *b, const FemdSpec *k) {
    const uint32_t nt = k->w2 ? 3 : 2;
    size_t at = fb_put(b, 0, "FEMD", 4);
    at = fb_u32(b, at, 1);                  /* version */
    at = fb_u32(b, at, nt);
    at = fb_u32(b, at, 1);                  /* n_nodes */
    at = fb_u32(b, at, 0);                  /* in_tidx */
    at = fb_u32(b, at, 1);                  /* out_tidx */
    at = fb_u8(b, at, 1);
    at = fb_u32(b, at, k->n);               /* planned input shape */
    for (uint32_t t = 0; t < nt; t++) {
        const int w = t == 2, nd = t == 1 ? k->nd1 : 1;
        at = fb_u8(b, at, (uint8_t)w);
        at = fb_u8(b, at, t == 1 ? k->dt1 : (uint8_t)DTYPE_FLOAT32);
        at = fb_u8(b, at, (uint8_t)nd);
        if (nd) at = fb_u32(b, at, k->n);
        at = fb_u32(b, at, 0);              /* act_scale 0.0f */
        at = fb_u32(b, at, 0);              /* n_scales */
        if (w) {
            at = fb_u64(b, at, (uint64_t)k->n * 4);
            for (uint32_t i = 0; i < k->n; i++) at = fb_u32(b, at, 0x3F800000u);
        }
    }
    at = fb_u8(b, at, k->op ? k->op : (uint8_t)FE_OP_RELU);
    at = fb_u8(b, at, 1);
    at = fb_u8(b, at, 1);
    at = fb_u32(b, at, 0);
    at = fb_u32(b, at, 1);
    at = fb_u64(b, at, k->total);
    at = fb_u32(b, at, k->n_lt);
    if (k->n_lt) {
        at = fb_u32(b, at, k->lt_tidx);
        at = fb_u32(b, at, k->lt_first);
        at = fb_u32(b, at, k->lt_last);
        at = fb_u32(b, at, k->lt_bytes);
    }
    for (uint32_t t = 0; t < nt; t++) at = fb_u64(b, at, k->off[t]);
    return at;
}

/* A valid model: t1 planned at offset 0 of a 16-byte data region; t0 and
 * the weight unplanned (all-ones offset, as a 64-bit host writes it). */
static FemdSpec femd_ok(void) {
    FemdSpec k;
    memset(&k, 0, sizeof k);
    k.n = 4; k.nd1 = 1; k.dt1 = DTYPE_FLOAT32;
    k.total = 16;
    k.n_lt = 1; k.lt_tidx = 1; k.lt_bytes = 16;
    k.off[0] = UINT64_MAX; k.off[1] = 0; k.off[2] = UINT64_MAX;
    return k;
}

static unsigned char g_femd[1024];
static unsigned char g_femd_w[8192] __attribute__((aligned(64)));
static FeModel g_fm;

/* Load n bytes of b into g_fm; on rejection, prove nothing of it survived:
 * the arena's offset and peak are back, the model is all zero, and an
 * earlier live allocation below the arena offset is intact. */
static FeStatus femd_load_checked(const unsigned char *b, size_t n,
                                  unsigned char *wbuf_, size_t wsize,
                                  FeArena *wa) {
    fe_arena_init(wa, wbuf_, wsize);
    unsigned char *live = fe_arena_alloc(wa, 24, 8);  /* earlier weights */
    assert(live);
    memset(live, 0xC3, 24);
    const size_t off = wa->offset, peak = wa->peak;
    memset(&g_fm, 0x5A, sizeof g_fm);       /* stale caller contents */
    FeStatus s = fe_model_load_mem(b, n, wa, &g_fm);
    for (int i = 0; i < 24; i++) assert(live[i] == 0xC3);
    if (s != FE_OK) {
        static const FeModel zero;
        assert(wa->offset == off && wa->peak == peak);
        assert(memcmp(&g_fm, &zero, sizeof g_fm) == 0);
    }
    return s;
}

/* Load the spec; on rejection, prove nothing of it survived. */
static FeStatus femd_try(const FemdSpec *k, FeArena *wa) {
    size_t n = femd_build(g_femd, k);
    assert(n <= sizeof g_femd);
    return femd_load_checked(g_femd, n, g_femd_w, sizeof g_femd_w, wa);
}

static void femd_reject(const FemdSpec *k, const char *what) {
    FeArena wa;
    FeStatus s = femd_try(k, &wa);
    if (s == FE_OK) printf("  accepted: %s\n", what);
    assert(s != FE_OK);
}

/* Run a loaded model on a guarded activation buffer of `cap` bytes. */
static unsigned char g_femd_a[256 + 8192 + 256] __attribute__((aligned(64)));
static FeStatus femd_run(FeArena *wa, size_t cap) {
    memset(g_femd_a, 0xA5, sizeof g_femd_a);
    FeArena aa;
    assert(cap <= 8192);
    fe_arena_init(&aa, g_femd_a + 256, cap);
    const int n = g_fm.in_shape[0] > 0 ? g_fm.in_shape[0] : 4;  /* 0: zeroed model */
    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 1, (int[]){n});
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 1, (int[]){n});
    assert(in && out);
    for (int i = 0; i < n; i++) ((float *)in->data)[i] = (float)(i - 2);
    FeStatus s = fe_model_run(&g_fm, wa, &aa, in, out);
    if (s == FE_OK)
        for (int i = 0; i < n; i++)
            assert(((float *)out->data)[i] == (i < 2 ? 0.0f : (float)(i - 2)));
    for (size_t i = 0; i < 256; i++) assert(g_femd_a[i] == 0xA5);
    for (size_t i = 256 + cap; i < sizeof g_femd_a; i++) assert(g_femd_a[i] == 0xA5);
    fe_tensor_free(in);
    fe_tensor_free(out);
    return s;
}

static void test_femd_valid_and_empty(void) {
    FeArena wa;
    FemdSpec k = femd_ok();
    assert(femd_try(&k, &wa) == FE_OK);
    assert(g_fm.plan.total_activation_bytes == 16);
    assert(g_fm.plan.offsets[0] == SIZE_MAX && g_fm.plan.offsets[1] == 0);
    assert(femd_run(&wa, 16 + sizeof(FeTensor)) == FE_OK);       /* exact fit */
    assert(femd_run(&wa, 16 + sizeof(FeTensor) - 1) == FE_ERR_NOMEM);

    /* An empty plan: nothing planned, so the RELU's output (the graph
     * output) has no lifetime. Every node output must have one; this was
     * accepted, and the run allocated the output outside the plan. */
    k.total = 0; k.n_lt = 0;
    assert(femd_try(&k, &wa) == FE_ERR_SHAPE);
    assert(femd_run(&wa, 1024) != FE_OK);              /* the zeroed model */

    /* The same artifact, and a rejected one, through the FILE reader. */
    k = femd_ok();
    write_bytes("tests/test_artifact_ranges.femd", g_femd, femd_build(g_femd, &k));
    FILE *f = fopen("tests/test_artifact_ranges.femd", "rb");
    assert(f);
    fe_arena_init(&wa, g_femd_w, sizeof g_femd_w);
    assert(fe_model_load(f, &wa, &g_fm) == FE_OK);
    fclose(f);
    assert(femd_run(&wa, 16 + sizeof(FeTensor)) == FE_OK);
    k.lt_bytes = 4;
    write_bytes("tests/test_artifact_ranges.femd", g_femd, femd_build(g_femd, &k));
    f = fopen("tests/test_artifact_ranges.femd", "rb");
    assert(f);
    fe_arena_init(&wa, g_femd_w, sizeof g_femd_w);
    assert(fe_model_load(f, &wa, &g_fm) == FE_ERR_SHAPE);
    assert(fe_arena_used(&wa) == 0 && g_fm.n_steps == 0 && g_fm.in_ndim == 0);
    fclose(f);
    printf("PASS test_femd_valid_and_empty\n");
}

/*
 * total_activation_bytes around SIZE_MAX and the 32-bit boundary. The
 * expectations follow this build's size_t: a total size_t cannot hold is
 * refused at load; one it can hold loads, and fe_model_run refuses it for
 * lack of memory without writing anything. Built as a 32-bit binary this
 * test exercises the refusals that a 64-bit host cannot reach.
 */
static void test_femd_total_width(void) {
    const uint64_t b32 = (uint64_t)1 << 32;
    const uint64_t totals[] = {
        (uint64_t)SIZE_MAX, (uint64_t)SIZE_MAX - 1, UINT64_MAX,
        b32 - 1, b32, b32 + 1, b32 + 100, b32 + 16,
        ((uint64_t)SIZE_MAX < UINT64_MAX) ? (uint64_t)SIZE_MAX + 1 : UINT64_MAX,
    };
    for (size_t i = 0; i < sizeof totals / sizeof totals[0]; i++) {
        FeArena wa;
        FemdSpec k = femd_ok();
        k.total = totals[i];
        /* t1 placed far into the claimed region: on a 32-bit build with the
         * old truncation, total 2^32 + 100 became 100 and this offset was
         * still accepted against the full value. */
        k.off[1] = totals[i] >= ((uint64_t)1 << 31) + 16 ? (uint64_t)1 << 31 : 0;
        FeStatus s = femd_try(&k, &wa);
        if (totals[i] > (uint64_t)SIZE_MAX) {
            assert(s == FE_ERR_SHAPE);
        } else {
            assert(s == FE_OK);
            assert(g_fm.plan.total_activation_bytes == (size_t)totals[i]);
            assert(g_fm.plan.offsets[1] == (size_t)k.off[1]);
            assert(femd_run(&wa, 4096) == FE_ERR_NOMEM);
        }
    }
    printf("PASS test_femd_total_width (size_t is %u bits)\n",
           (unsigned)(sizeof(size_t) * 8));
}

static void test_femd_ranges(void) {
    FeArena wa;
    FemdSpec k;

    /* Offset + length against the total: equal to the remaining space is
     * fine, one byte more is not, and nothing near SIZE_MAX wraps. */
    k = femd_ok(); k.total = 64; k.off[1] = 48;
    assert(femd_try(&k, &wa) == FE_OK);
    assert(femd_run(&wa, 64 + sizeof(FeTensor)) == FE_OK);
    const uint64_t bad_off[] = {
        49, 63, 64, 65, (uint64_t)1 << 31, ((uint64_t)1 << 32) + 48,
        (uint64_t)SIZE_MAX - 7, (uint64_t)SIZE_MAX, UINT64_MAX - 1, UINT64_MAX,
    };
    for (size_t i = 0; i < sizeof bad_off / sizeof bad_off[0]; i++) {
        k = femd_ok(); k.total = 64; k.off[1] = bad_off[i];
        femd_reject(&k, "planned offset outside the data region");
    }
    /* Offset + length would overflow: total SIZE_MAX, offset 8 below it. */
    k = femd_ok(); k.total = (uint64_t)SIZE_MAX; k.off[1] = (uint64_t)SIZE_MAX - 8;
    femd_reject(&k, "offset + length overflowing");
    /* Offset equal to the capacity, for a zero-byte and a full region. */
    k = femd_ok(); k.total = 16; k.off[1] = 16;
    femd_reject(&k, "offset == capacity");
    k = femd_ok(); k.total = 0; k.off[1] = 0;
    femd_reject(&k, "planned tensor in a zero-byte region");

    /* size_bytes must equal the shape's 16 bytes. Smaller let RELU write
     * past its slot (and past the buffer: ASan heap-buffer-overflow). */
    const uint32_t bad_bytes[] = {0, 4, 15, 17, 64, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu};
    for (size_t i = 0; i < sizeof bad_bytes / sizeof bad_bytes[0]; i++) {
        k = femd_ok(); k.total = 1024; k.lt_bytes = bad_bytes[i];
        femd_reject(&k, "size_bytes != shape bytes");
    }
    /* The ASan case itself: 64 floats in a 4-byte slot. */
    k = femd_ok(); k.n = 64; k.total = 4; k.lt_bytes = 4;
    femd_reject(&k, "64 floats in a 4-byte slot");

    /* A planned scalar (ndim 0): fe_plan_apply indexed strides[-1]. */
    k = femd_ok(); k.nd1 = 0; k.lt_bytes = 4;
    femd_reject(&k, "planned ndim-0 tensor");
    /* A planned weight, with its payload already in the arena when the
     * plan is rejected -- the arena still comes back. */
    k = femd_ok(); k.w2 = 1; k.lt_tidx = 2; k.off[2] = 0;   /* in range */
    femd_reject(&k, "planned weight");
    /* Lifetime fields an int cannot hold. */
    k = femd_ok(); k.lt_last = 0x80000000u;
    femd_reject(&k, "last_use > INT32_MAX");
    k = femd_ok(); k.lt_first = 0x80000000u; k.lt_last = 0x80000000u;
    femd_reject(&k, "first_use > INT32_MAX");
    k = femd_ok(); k.lt_tidx = 2;
    femd_reject(&k, "lifetime tensor index out of range");

    /* Unplanned offsets: the all-ones marker loads on every width; another
     * value only if this size_t holds it (it is never used). */
    k = femd_ok(); k.w2 = 1;
    assert(femd_try(&k, &wa) == FE_OK);
    assert(g_fm.plan.offsets[2] == SIZE_MAX);
    k.off[0] = (uint64_t)1 << 32;
    FeStatus s = femd_try(&k, &wa);
    if ((uint64_t)SIZE_MAX < ((uint64_t)1 << 32)) assert(s == FE_ERR_SHAPE);
    else assert(s == FE_OK && g_fm.plan.offsets[0] == (size_t)((uint64_t)1 << 32));
    printf("PASS test_femd_ranges\n");
}

/* A model whose load failed cannot be run: it used to keep the rejected
 * plan, and fe_model_run on it read through an offset of 2^40. */
static void test_femd_rejected_model_unusable(void) {
    FeArena wa;
    FemdSpec k = femd_ok();
    k.off[1] = (uint64_t)1 << 40;
    assert(femd_try(&k, &wa) == FE_ERR_SHAPE);
    assert(femd_run(&wa, 4096) == FE_ERR_SHAPE);
    printf("PASS test_femd_rejected_model_unusable\n");
}

/* ------------------------------------------------------------------------
 * F-07 follow-up: artifacts that pass every plan check but break a kernel's
 * contract, and the v2 workspace section.
 * ------------------------------------------------------------------------ */

/*
 * RELU float32[64] -> INT8[64]. The INT8 slot is exactly its shape's 64
 * bytes, so the plan checks pass and the artifact loads (the loader checks
 * no operator signatures). fe_relu used to store 64 floats into it: 256
 * bytes from the slot, past the activation buffer (ASan heap-buffer-overflow
 * WRITE in fe_relu_avx2). With the buffer sized exactly, that write lands
 * in the guard bytes femd_run checks. Now the run fails with nothing
 * written.
 */
static void test_femd_relu_dtype_mismatch(void) {
    FeArena wa;
    FemdSpec k = femd_ok();
    k.n = 64; k.dt1 = DTYPE_INT8; k.total = 64; k.lt_bytes = 64;
    assert(femd_try(&k, &wa) == FE_OK);
    const size_t cap = 64 + sizeof(FeTensor);
    assert(femd_run(&wa, cap) == FE_ERR_DTYPE);    /* guards checked inside */
    for (size_t i = 256; i < 256 + 64; i++) assert(g_femd_a[i] == 0xA5);
    /* The float32 artifact of the same shape still runs. */
    k.dt1 = DTYPE_FLOAT32; k.total = 256; k.lt_bytes = 256;
    assert(femd_try(&k, &wa) == FE_OK);
    assert(femd_run(&wa, 256 + sizeof(FeTensor)) == FE_OK);
    printf("PASS test_femd_relu_dtype_mismatch\n");
}

/*
 * t0[1,K] float32 x t1 -> t2[1,N] float32 through MATMUL, where t1 is a
 * [K,N] weight (all ones) carrying n_scales per-channel scales of 0.5.
 * Every field the scale tests vary is in the spec.
 */
typedef struct {
    uint32_t K, N;
    uint8_t  wdt;           /* t1 dtype                                    */
    uint8_t  wnd;           /* t1 rank: 2 ([K,N]), 1 ([K*N]), 3 ([K,N,1])  */
    uint8_t  w_is_weight;   /* 0: t1 is an activation carrying the scales  */
    uint32_t n_scales;      /* declared count                              */
    uint32_t n_vals;        /* scale floats actually written               */
} FemdQSpec;

static size_t femdq_build(unsigned char *b, const FemdQSpec *k,
                          size_t *scales_at) {
    size_t at = fb_put(b, 0, "FEMD", 4);
    at = fb_u32(b, at, 1);                  /* version */
    at = fb_u32(b, at, 3);                  /* n_tensors */
    at = fb_u32(b, at, 1);                  /* n_nodes */
    at = fb_u32(b, at, 0);                  /* in_tidx */
    at = fb_u32(b, at, 2);                  /* out_tidx */
    at = fb_u8(b, at, 2);
    at = fb_u32(b, at, 1);
    at = fb_u32(b, at, k->K);
    /* t0: the input, [1, K] float32 */
    at = fb_u8(b, at, 0); at = fb_u8(b, at, DTYPE_FLOAT32); at = fb_u8(b, at, 2);
    at = fb_u32(b, at, 1); at = fb_u32(b, at, k->K);
    at = fb_u32(b, at, 0); at = fb_u32(b, at, 0);
    /* t1 */
    at = fb_u8(b, at, k->w_is_weight); at = fb_u8(b, at, k->wdt);
    at = fb_u8(b, at, k->wnd);
    if (k->wnd == 1) {
        at = fb_u32(b, at, k->K * k->N);
    } else {
        at = fb_u32(b, at, k->K);
        at = fb_u32(b, at, k->N);
        if (k->wnd == 3) at = fb_u32(b, at, 1);  /* shape[1] is still N */
    }
    at = fb_u32(b, at, 0);                  /* act_scale */
    at = fb_u32(b, at, k->n_scales);
    if (scales_at) *scales_at = at;
    for (uint32_t i = 0; i < k->n_vals; i++) at = fb_u32(b, at, 0x3F000000u);
    if (k->w_is_weight) {
        const uint32_t esz = k->wdt == DTYPE_FLOAT32 ? 4 : k->wdt == DTYPE_INT16 ? 2 : 1;
        at = fb_u64(b, at, (uint64_t)k->K * k->N * esz);
        for (uint32_t i = 0; i < k->K * k->N; i++) {
            if (esz == 4)      at = fb_u32(b, at, 0x3F800000u);   /* 1.0f */
            else if (esz == 2) { at = fb_u8(b, at, 1); at = fb_u8(b, at, 0); }
            else               at = fb_u8(b, at, 1);
        }
    }
    /* t2: the output, [1, N] float32 */
    at = fb_u8(b, at, 0); at = fb_u8(b, at, DTYPE_FLOAT32); at = fb_u8(b, at, 2);
    at = fb_u32(b, at, 1); at = fb_u32(b, at, k->N);
    at = fb_u32(b, at, 0); at = fb_u32(b, at, 0);
    /* MATMUL(t0, t1) -> t2, no attrs */
    at = fb_u8(b, at, FE_OP_MATMUL);
    at = fb_u8(b, at, 2); at = fb_u8(b, at, 1);
    at = fb_u32(b, at, 0); at = fb_u32(b, at, 1); at = fb_u32(b, at, 2);
    /* Plan: t2 at offset 0 of an N-float region. */
    at = fb_u64(b, at, (uint64_t)k->N * 4);
    at = fb_u32(b, at, 1);
    at = fb_u32(b, at, 2); at = fb_u32(b, at, 0); at = fb_u32(b, at, 0);
    at = fb_u32(b, at, k->N * 4);
    at = fb_u64(b, at, UINT64_MAX);
    at = fb_u64(b, at, UINT64_MAX);
    at = fb_u64(b, at, 0);
    return at;
}

static FemdQSpec femdq_ok(uint8_t wdt, uint32_t K, uint32_t N) {
    FemdQSpec k;
    memset(&k, 0, sizeof k);
    k.K = K; k.N = N; k.wdt = wdt; k.wnd = 2; k.w_is_weight = 1;
    k.n_scales = N; k.n_vals = N;
    return k;
}

static unsigned char g_femdq[16384];
static unsigned char g_femdq_w[32768] __attribute__((aligned(64)));
static unsigned char g_femdq_a[256 + 16384 + 256] __attribute__((aligned(64)));

static FeStatus femdq_try(const FemdQSpec *k, FeArena *wa) {
    size_t n = femdq_build(g_femdq, k, NULL);
    assert(n <= sizeof g_femdq);
    return femd_load_checked(g_femdq, n, g_femdq_w, sizeof g_femdq_w, wa);
}

/* Run with an all-ones input on an exactly sized, guarded activation
 * buffer. On success every output is `want`; on failure the output slot
 * and the caller's output are untouched. */
static FeStatus femdq_run(FeArena *wa, const FemdQSpec *k, float want) {
    const size_t al = _Alignof(FeTensor);   /* the header follows the data */
    const size_t cap = ((size_t)k->N * 4 + al - 1) / al * al + sizeof(FeTensor);
    assert(cap <= 16384);
    memset(g_femdq_a, 0xA5, sizeof g_femdq_a);
    FeArena aa;
    fe_arena_init(&aa, g_femdq_a + 256, cap);
    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 2, (int[]){1, (int)k->K});
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, (int[]){1, (int)k->N});
    assert(in && out);
    for (uint32_t i = 0; i < k->K; i++) ((float *)in->data)[i] = 1.0f;
    memset(out->data, 0x5A, out->nbytes);
    FeStatus s = fe_model_run(&g_fm, wa, &aa, in, out);
    if (s == FE_OK) {
        for (uint32_t j = 0; j < k->N; j++)
            assert(fabsf(((float *)out->data)[j] - want) <= 1e-3f * want);
    } else {
        for (size_t i = 256; i < 256 + (size_t)k->N * 4; i++)
            assert(g_femdq_a[i] == 0xA5);
        for (size_t i = 0; i < out->nbytes; i++)
            assert(((unsigned char *)out->data)[i] == 0x5A);
    }
    for (size_t i = 0; i < 256; i++) assert(g_femdq_a[i] == 0xA5);
    for (size_t i = 256 + cap; i < sizeof g_femdq_a; i++) assert(g_femdq_a[i] == 0xA5);
    fe_tensor_free(in);
    fe_tensor_free(out);
    return s;
}

/*
 * Per-channel scales on an INT8/INT16 tensor must number exactly shape[1]
 * of a 2-D tensor: the MATMUL/LINEAR kernels read w_scales[0..N). The
 * one-scale [8,64] weight used to load and make the kernel read 63 floats
 * past the scale array (ASan heap-buffer-overflow READ in
 * matmul_int8_core).
 */
static void test_femd_scale_count(void) {
    FeArena wa;
    FemdQSpec k;

    /* The right count loads and runs, both dtypes, narrow and the widest
     * width a FEMD file can carry (FEMD_MAX_SCALES = 2048). */
    const struct { uint8_t dt; uint32_t K, N; } ok[] = {
        {DTYPE_INT8, 8, 64}, {DTYPE_INT16, 8, 64}, {DTYPE_INT8, 64, 8},
        {DTYPE_INT8, 3, 1}, {DTYPE_INT16, 3, 1},
        {DTYPE_INT8, 1, 2048}, {DTYPE_INT16, 1, 2048},
    };
    for (size_t i = 0; i < sizeof ok / sizeof ok[0]; i++) {
        k = femdq_ok(ok[i].dt, ok[i].K, ok[i].N);
        assert(femdq_try(&k, &wa) == FE_OK);
        assert(g_fm.graph.tensors[1].n_scales == (int)ok[i].N);
        assert(femdq_run(&wa, &k, 0.5f * (float)ok[i].K) == FE_OK);
    }

    /* Any other declared count on a 2-D INT8/INT16 [8,64] weight is refused,
     * with the stream otherwise self-consistent so only the count is wrong:
     * too few (1 is the audit's case), too many, the other dimension, and
     * counts past FEMD_MAX_SCALES up to the u32 limit. */
    const uint32_t bad[] = {1, 2, 63, 65, 8, 512, 2048, 2049,
                            0x40000000u, 0x80000000u, 0xFFFFFFFFu};
    const uint8_t qdt[] = {DTYPE_INT8, DTYPE_INT16};
    for (size_t d = 0; d < 2; d++)
        for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
            k = femdq_ok(qdt[d], 8, 64);
            k.n_scales = bad[i];
            k.n_vals = bad[i] <= 2048 ? bad[i] : 64;
            if (femdq_try(&k, &wa) != FE_ERR_SHAPE)
                printf("  scale count %u accepted\n", (unsigned)bad[i]);
            assert(femdq_try(&k, &wa) == FE_ERR_SHAPE);
        }
    /* One past the widest: 2049 columns cannot carry 2049 scales, and 2048
     * is the wrong count. */
    k = femdq_ok(DTYPE_INT8, 1, 2049);
    assert(femdq_try(&k, &wa) == FE_ERR_SHAPE);
    k.n_scales = k.n_vals = 2048;
    assert(femdq_try(&k, &wa) == FE_ERR_SHAPE);

    /* Declared and written counts disagree: the stream desynchronises and
     * the artifact is refused somewhere, never accepted. */
    k = femdq_ok(DTYPE_INT8, 8, 64); k.n_vals = 63;
    assert(femdq_try(&k, &wa) != FE_OK);
    k = femdq_ok(DTYPE_INT8, 8, 64); k.n_vals = 65;
    assert(femdq_try(&k, &wa) != FE_OK);

    /* Scales on an INT8 tensor that is not 2-D, or not a weight. */
    k = femdq_ok(DTYPE_INT8, 8, 64); k.wnd = 1;
    assert(femdq_try(&k, &wa) == FE_ERR_SHAPE);        /* [512], 64 scales */
    k.n_scales = k.n_vals = 1;
    assert(femdq_try(&k, &wa) == FE_ERR_SHAPE);        /* [512], 1 scale   */
    k = femdq_ok(DTYPE_INT8, 8, 64); k.wnd = 3;
    assert(femdq_try(&k, &wa) == FE_ERR_SHAPE);        /* [8,64,1]: count
                                                          matches shape[1] */
    k = femdq_ok(DTYPE_INT8, 8, 64); k.w_is_weight = 0;
    k.n_scales = k.n_vals = 1;
    assert(femdq_try(&k, &wa) == FE_ERR_SHAPE);        /* activation       */

    /* Zero scales stay loadable (per-tensor INT8 has none); the kernels
     * refuse such a weight at run time with nothing written. */
    for (size_t d = 0; d < 2; d++) {
        k = femdq_ok(qdt[d], 8, 64); k.n_scales = k.n_vals = 0;
        assert(femdq_try(&k, &wa) == FE_OK);
        assert(g_fm.graph.tensors[1].scales == NULL);
        assert(femdq_run(&wa, &k, 0.0f) == FE_ERR_SHAPE);
    }

    /* A float32 weight's scales are never read: any count still loads and
     * the float kernel ignores them (all-ones x all-ones = K). */
    k = femdq_ok(DTYPE_FLOAT32, 8, 64); k.n_scales = k.n_vals = 3;
    assert(femdq_try(&k, &wa) == FE_OK);
    assert(femdq_run(&wa, &k, 8.0f) == FE_OK);

    /* Truncated anywhere from the count field through the scale payload
     * and the weight's size field: refused, with the arena given back. */
    k = femdq_ok(DTYPE_INT8, 8, 64);
    size_t scales_at;
    const size_t full = femdq_build(g_femdq, &k, &scales_at);
    for (size_t cut = scales_at - 4; cut <= scales_at + 64 * 4 + 8; cut++)
        assert(femd_load_checked(g_femdq, cut, g_femdq_w, sizeof g_femdq_w, &wa) != FE_OK);
    assert(femd_load_checked(g_femdq, full, g_femdq_w, sizeof g_femdq_w, &wa) == FE_OK);
    printf("PASS test_femd_scale_count\n");
}

/*
 * Version 2: t0[1,1,4] --CONV1D(t1 = [1,1,1] of 1.0, stride 1, pad 0)-->
 * t2[1,1,4], t2 planned at offset t2_off (0 unless a case moves it), and one
 * im2col workspace for the node, which needs 1 row x 4 columns = 16 bytes.
 * The v1 builder above cannot reach the workspace section at all. t2 is
 * live while the node runs, so the workspace must not share its bytes
 * (fe_model_load refuses that with FE_ERR_SHAPE).
 */
typedef struct {
    uint64_t total;
    uint8_t  input_planned;
    uint8_t  relu;          /* the node is RELU(t0) -> t2: needs no workspace */
    uint32_t n_ws, ws_node, ws_tile;
    uint64_t ws_off, ws_bytes;
    uint8_t  dt2;           /* dtype of the output t2: 0 is float32 (N3)   */
    uint64_t t2_off;        /* offsets[t2]                                  */
} FemdWsSpec;

static size_t femdw_build(unsigned char *b, const FemdWsSpec *k) {
    size_t at = fb_put(b, 0, "FEMD", 4);
    at = fb_u32(b, at, 2);                  /* version */
    at = fb_u32(b, at, 3);
    at = fb_u32(b, at, 1);
    at = fb_u32(b, at, 0);
    at = fb_u32(b, at, 2);
    at = fb_u8(b, at, 3);
    at = fb_u32(b, at, 1); at = fb_u32(b, at, 1); at = fb_u32(b, at, 4);
    for (int t = 0; t < 3; t++) {
        const int w = t == 1;
        at = fb_u8(b, at, (uint8_t)w);
        at = fb_u8(b, at, t == 2 ? k->dt2 : (uint8_t)DTYPE_FLOAT32);
        at = fb_u8(b, at, 3);
        at = fb_u32(b, at, 1); at = fb_u32(b, at, 1); at = fb_u32(b, at, w ? 1 : 4);
        at = fb_u32(b, at, 0);              /* act_scale */
        at = fb_u32(b, at, 0);              /* n_scales */
        if (w) {
            at = fb_u64(b, at, 4);
            at = fb_u8(b, at, 0);           /* v2 pad */
            at = fb_u32(b, at, 0x3F800000u);
        }
    }
    if (k->relu) {
        at = fb_u8(b, at, FE_OP_RELU);
        at = fb_u8(b, at, 1); at = fb_u8(b, at, 1);
        at = fb_u32(b, at, 0); at = fb_u32(b, at, 2);
    } else {
        at = fb_u8(b, at, FE_OP_CONV1D);
        at = fb_u8(b, at, 2); at = fb_u8(b, at, 1);
        at = fb_u32(b, at, 0); at = fb_u32(b, at, 1); at = fb_u32(b, at, 2);
        at = fb_u32(b, at, 1);              /* stride */
        at = fb_u32(b, at, 0);              /* pad */
    }
    at = fb_u64(b, at, k->total);
    at = fb_u32(b, at, 1);
    at = fb_u32(b, at, 2); at = fb_u32(b, at, 0); at = fb_u32(b, at, 0);
    at = fb_u32(b, at, 4 * (uint32_t)fe_dtype_size((FeDtype)k->dt2)); /* t2 */
    at = fb_u64(b, at, UINT64_MAX);
    at = fb_u64(b, at, UINT64_MAX);
    at = fb_u64(b, at, k->t2_off);
    at = fb_u8(b, at, k->input_planned);
    at = fb_u32(b, at, k->n_ws);
    if (k->n_ws) {
        at = fb_u32(b, at, k->ws_node);
        at = fb_u64(b, at, k->ws_off);
        at = fb_u64(b, at, k->ws_bytes);
        at = fb_u32(b, at, k->ws_tile);
    }
    return at;
}

static FemdWsSpec femdw_ok(void) {
    FemdWsSpec k;
    memset(&k, 0, sizeof k);
    k.total = 32; k.n_ws = 1; k.ws_off = 16; k.ws_bytes = 16;
    return k;
}

static FeStatus femdw_try(const FemdWsSpec *k, FeArena *wa) {
    size_t n = femdw_build(g_femd, k);
    assert(n <= sizeof g_femd);
    return femd_load_checked(g_femd, n, g_femd_w, sizeof g_femd_w, wa);
}

static void test_femd_v2_workspace(void) {
    FeArena wa;
    FemdWsSpec k;

    /* Valid, and it runs with the workspace bound inside the buffer. */
    k = femdw_ok();
    assert(femdw_try(&k, &wa) == FE_OK);
    assert(g_fm.plan.ws_offset[0] == 16 && g_fm.plan.ws_bytes[0] == 16);
    {
        const size_t cap = 32 + sizeof(FeTensor);
        memset(g_femd_a, 0xA5, sizeof g_femd_a);
        FeArena aa;
        fe_arena_init(&aa, g_femd_a + 256, cap);
        FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 3, (int[]){1, 1, 4});
        FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 3, (int[]){1, 1, 4});
        assert(in && out);
        for (int i = 0; i < 4; i++) ((float *)in->data)[i] = (float)(i - 2);
        assert(fe_model_run(&g_fm, &wa, &aa, in, out) == FE_OK);
        for (int i = 0; i < 4; i++) assert(((float *)out->data)[i] == (float)(i - 2));
        assert((unsigned char *)g_fm.graph.nodes[0].ws == g_femd_a + 256 + 16);
        for (size_t i = 0; i < 256; i++) assert(g_femd_a[i] == 0xA5);
        for (size_t i = 256 + cap; i < sizeof g_femd_a; i++) assert(g_femd_a[i] == 0xA5);
        fe_tensor_free(in);
        fe_tensor_free(out);
    }
    /* Exact fit from the start of the region: the workspace fills
     * [0, 32), t2 the rest. With t2 at 0 the two shared bytes while the
     * conv ran (both live at its step): refused. */
    k = femdw_ok(); k.ws_off = 0; k.ws_bytes = 32; k.total = 48; k.t2_off = 32;
    assert(femdw_try(&k, &wa) == FE_OK);
    k.t2_off = 0;
    assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k = femdw_ok(); k.ws_off = 0; k.ws_bytes = 32;     /* the old layout */
    assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);

    /* Ranges: one byte past the end, an offset at or past the end, offsets
     * near UINT64_MAX, and offset + size that wraps to a small value (to 0
     * for 16 + (2^64 - 16)) -- each refused, nothing left behind. */
    const struct { uint64_t off, bytes; } bad[] = {
        {17, 16}, {16, 17}, {32, 16}, {33, 16}, {0, 33},
        {UINT64_MAX, 16}, {UINT64_MAX - 15, 16}, {UINT64_MAX - 7, 16},
        {16, UINT64_MAX - 15}, {17, UINT64_MAX - 16}, {16, UINT64_MAX},
        {1, UINT64_MAX}, {(uint64_t)1 << 32, 16}, {((uint64_t)1 << 32) + 16, 16},
        {16, 0},                            /* zero-size: not in the format */
        {16, 15},                           /* less than the node needs    */
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        k = femdw_ok(); k.ws_off = bad[i].off; k.ws_bytes = bad[i].bytes;
        FeStatus s = femdw_try(&k, &wa);
        if (s != FE_ERR_SHAPE)
            printf("  workspace [%llu, +%llu) gave %d\n",
                   (unsigned long long)bad[i].off,
                   (unsigned long long)bad[i].bytes, s);
        assert(s == FE_ERR_SHAPE);
    }
    /* The rest of the section. */
    k = femdw_ok(); k.ws_node = 1;          assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k = femdw_ok(); k.ws_tile = 0x80000000u; assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k = femdw_ok(); k.n_ws = 2;             assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k = femdw_ok(); k.input_planned = 1;    assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k = femdw_ok(); k.input_planned = 2;    assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k = femdw_ok(); k.n_ws = 0;             assert(femdw_try(&k, &wa) == FE_OK);
    /* A workspace for a node that needs none (fe_node_workspace_bytes 0). */
    k = femdw_ok(); k.relu = 1;             assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k = femdw_ok(); k.relu = 1; k.n_ws = 0; assert(femdw_try(&k, &wa) == FE_OK);
    /* Workspace offsets in range: multiples of 4 only (2 and 6 are even). */
    k = femdw_ok(); k.ws_off = 4; k.total = 48; k.t2_off = 32;
    assert(femdw_try(&k, &wa) == FE_OK);
    k = femdw_ok(); k.ws_off = 4;           /* [4, 20) over t2's [0, 16) */
    assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k = femdw_ok(); k.ws_off = 2;           assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k = femdw_ok(); k.ws_off = 6;           assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k = femdw_ok(); k.ws_off = 1;           assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);

    /* Width boundaries. At the top of a SIZE_MAX region an exact fit loads
     * on every width and one byte more does not. SIZE_MAX is 3 mod 4, so
     * the aligned exact fit is 19 bytes at SIZE_MAX - 19; SIZE_MAX - 16 is
     * in range but misaligned. A region past 2^32 loads only where size_t
     * holds it. */
    k = femdw_ok(); k.total = (uint64_t)SIZE_MAX;
    k.ws_off = (uint64_t)SIZE_MAX - 19; k.ws_bytes = 19;
    assert(femdw_try(&k, &wa) == FE_OK);
    assert(g_fm.plan.ws_offset[0] == SIZE_MAX - 19);
    k.ws_bytes = 20;
    assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k.ws_off = (uint64_t)SIZE_MAX - 16; k.ws_bytes = 16;
    assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k.ws_off = (uint64_t)SIZE_MAX - 15;
    assert(femdw_try(&k, &wa) == FE_ERR_SHAPE);
    k = femdw_ok(); k.total = ((uint64_t)1 << 32) + 32; k.ws_off = (uint64_t)1 << 32;
    FeStatus s = femdw_try(&k, &wa);
    if ((uint64_t)SIZE_MAX < k.total) assert(s == FE_ERR_SHAPE);
    else assert(s == FE_OK && g_fm.plan.ws_offset[0] == (size_t)((uint64_t)1 << 32));
    printf("PASS test_femd_v2_workspace\n");
}

/* ------------------------------------------------------------------------
 * F-07C: planned-offset alignment and the 32-bit workspace-size wrap,
 * through the serialized loader.
 * ------------------------------------------------------------------------ */

/* t1 of the RELU builder at an offset that is in range but not a multiple
 * of its element size: refused at load, with rollback (femd_try). */
static void test_femd_offset_alignment(void) {
    FeArena wa;
    const struct { uint8_t dt; uint32_t n, bytes; uint64_t off; int ok; } c[] = {
        {DTYPE_FLOAT32, 4, 16, 0, 1},  {DTYPE_FLOAT32, 4, 16, 4, 1},
        {DTYPE_FLOAT32, 4, 16, 48, 1}, {DTYPE_FLOAT32, 4, 16, 1, 0},
        {DTYPE_FLOAT32, 4, 16, 2, 0},  {DTYPE_FLOAT32, 4, 16, 3, 0},
        {DTYPE_FLOAT32, 4, 16, 47, 0},
        {DTYPE_INT8,   16, 16, 1, 1},  {DTYPE_INT8,   16, 16, 47, 1},
        {DTYPE_INT16,   8, 16, 2, 1},  {DTYPE_INT16,   8, 16, 1, 0},
        {DTYPE_FLOAT16, 8, 16, 3, 0},  {DTYPE_INT32,   4, 16, 6, 0},
        {DTYPE_FLOAT64, 2, 16, 8, 1},  {DTYPE_FLOAT64, 2, 16, 4, 0},
    };
    for (size_t i = 0; i < sizeof c / sizeof c[0]; i++) {
        FemdSpec k = femd_ok();
        k.n = c[i].n; k.dt1 = c[i].dt; k.lt_bytes = c[i].bytes;
        k.total = 64; k.off[1] = c[i].off;
        FeStatus s = femd_try(&k, &wa);
#ifdef FERRITE_NO_FLOAT64
        if (c[i].dt == DTYPE_FLOAT64) { assert(s == FE_ERR_DTYPE); continue; }
#endif
        if (s != (c[i].ok ? FE_OK : FE_ERR_SHAPE))
            printf("  dtype %u offset %llu: load %d\n", (unsigned)c[i].dt,
                   (unsigned long long)c[i].off, s);
        assert(s == (c[i].ok ? FE_OK : FE_ERR_SHAPE));
    }
    /* A misaligned float32 output never reaches a kernel; the aligned one
     * runs and its guards hold (femd_run). */
    FemdSpec k = femd_ok(); k.total = 64; k.off[1] = 4;
    assert(femd_try(&k, &wa) == FE_OK);
    assert(femd_run(&wa, 64 + sizeof(FeTensor)) == FE_OK);
    k.off[1] = 1;
    assert(femd_try(&k, &wa) == FE_ERR_SHAPE);
    assert(femd_run(&wa, 64 + sizeof(FeTensor)) == FE_ERR_SHAPE);
    printf("PASS test_femd_offset_alignment\n");
}

/*
 * A conv whose im2col workspace is the audit's reproducer: 32768 rows x
 * 32772 columns of floats, 2^32 + 524288 bytes, which on a 32-bit size_t
 * used to wrap to 524288. CONV1D: t0[1,1,1] * t1[1,1,32768] (pad 32769)
 * -> t2[1,1,32772]. CONV2D: t0[1,1,1,1] * t1[1,1,32768,1] (pads 16385,
 * 4096) -> t2[1,1,4,8193]. t2 is planned at offset 0; a v2 artifact also
 * declares the workspace given here, after t2.
 */
typedef struct {
    int conv2d, version;
    uint64_t total, ws_off, ws_bytes;
} FemdConvSpec;

static unsigned char g_femdc[160 * 1024];
static unsigned char g_femdc_w[160 * 1024] __attribute__((aligned(64)));

static size_t femdc_build(unsigned char *b, const FemdConvSpec *k) {
    const int r = k->conv2d ? 4 : 3;
    const uint32_t in_s[4] = {1, 1, 1, 1};
    const uint32_t w_s[4]  = {1, 1, 32768, 1};
    const uint32_t o_s[4]  = {1, 1, k->conv2d ? 4u : 32772u, 8193};
    size_t at = fb_put(b, 0, "FEMD", 4);
    at = fb_u32(b, at, (uint32_t)k->version);
    at = fb_u32(b, at, 3); at = fb_u32(b, at, 1);
    at = fb_u32(b, at, 0); at = fb_u32(b, at, 2);
    at = fb_u8(b, at, (uint8_t)r);
    for (int d = 0; d < r; d++) at = fb_u32(b, at, in_s[d]);
    for (int t = 0; t < 3; t++) {
        const uint32_t *s = t == 0 ? in_s : t == 1 ? w_s : o_s;
        at = fb_u8(b, at, (uint8_t)(t == 1));
        at = fb_u8(b, at, DTYPE_FLOAT32);
        at = fb_u8(b, at, (uint8_t)r);
        for (int d = 0; d < r; d++) at = fb_u32(b, at, s[d]);
        at = fb_u32(b, at, 0); at = fb_u32(b, at, 0);
        if (t == 1) {
            at = fb_u64(b, at, 32768u * 4u);
            if (k->version >= 2) at = fb_u8(b, at, 0);
            for (uint32_t i = 0; i < 32768; i++) at = fb_u32(b, at, 0x3F800000u);
        }
    }
    at = fb_u8(b, at, k->conv2d ? FE_OP_CONV2D : FE_OP_CONV1D);
    at = fb_u8(b, at, 2); at = fb_u8(b, at, 1);
    at = fb_u32(b, at, 0); at = fb_u32(b, at, 1); at = fb_u32(b, at, 2);
    if (k->conv2d) {
        at = fb_u32(b, at, 1); at = fb_u32(b, at, 1);       /* sh, sw */
        at = fb_u32(b, at, 16385); at = fb_u32(b, at, 4096); /* ph, pw */
    } else {
        at = fb_u32(b, at, 1); at = fb_u32(b, at, 32769);   /* stride, pad */
    }
    at = fb_u64(b, at, k->total);
    at = fb_u32(b, at, 1);
    at = fb_u32(b, at, 2); at = fb_u32(b, at, 0); at = fb_u32(b, at, 0);
    at = fb_u32(b, at, 32772u * 4u);
    at = fb_u64(b, at, UINT64_MAX); at = fb_u64(b, at, UINT64_MAX);
    at = fb_u64(b, at, 0);
    if (k->version >= 2) {
        at = fb_u8(b, at, 0);
        at = fb_u32(b, at, 1);
        at = fb_u32(b, at, 0);
        at = fb_u64(b, at, k->ws_off);
        at = fb_u64(b, at, k->ws_bytes);
        at = fb_u32(b, at, 0);
    }
    return at;
}

static void test_femd_conv_ws_wrap(void) {
    const uint64_t out_b = 32772u * 4u;                /* 131088 */
    const uint64_t need  = 4295491584ull;              /* 2^32 + 524288 */
    for (int c2 = 0; c2 <= 1; c2++) {
        FeArena wa;
        FemdConvSpec k;
        /* v2, workspace = the wrapped 32-bit size (524288), and one byte
         * short of the true size: refused on every width. */
        const uint64_t short_ws[] = {524288, need - 4, need - 1};
        for (size_t i = 0; i < 3; i++) {
            k.conv2d = c2; k.version = 2;
            k.ws_off = out_b; k.ws_bytes = short_ws[i];
            k.total = out_b + short_ws[i];
            size_t n = femdc_build(g_femdc, &k);
            assert(n <= sizeof g_femdc);
            FeStatus s = femd_load_checked(g_femdc, n, g_femdc_w, sizeof g_femdc_w, &wa);
            if (s != FE_ERR_SHAPE)
                printf("  conv%dd v2 ws %llu: load %d\n", c2 + 1,
                       (unsigned long long)short_ws[i], s);
            assert(s == FE_ERR_SHAPE);
        }
        /* The true size loads where size_t holds it (64-bit), and is
         * refused where it does not -- never accepted as a wrapped value. */
        k.conv2d = c2; k.version = 2;
        k.ws_off = out_b; k.ws_bytes = need; k.total = out_b + need;
        size_t n = femdc_build(g_femdc, &k);
        FeStatus s = femd_load_checked(g_femdc, n, g_femdc_w, sizeof g_femdc_w, &wa);
        if ((uint64_t)SIZE_MAX < k.total) assert(s == FE_ERR_SHAPE);
        else assert(s == FE_OK && g_fm.plan.ws_bytes[0] == (size_t)need);
        /* v1: no workspace in the file, so the load succeeds; the kernel
         * itself must refuse a size it cannot represent. Run only on a
         * 32-bit size_t -- on 64-bit the size is real and the kernel would
         * allocate and fill 4 GiB. */
        k.conv2d = c2; k.version = 1; k.total = out_b;
        n = femdc_build(g_femdc, &k);
        assert(femd_load_checked(g_femdc, n, g_femdc_w, sizeof g_femdc_w, &wa) == FE_OK);
        if (sizeof(size_t) < 8) {
            const size_t cap = (size_t)out_b + 64 + 2 * sizeof(FeTensor);
            unsigned char *ab = malloc(cap);
            assert(ab);
            memset(ab, 0xA5, cap);
            FeArena aa;
            fe_arena_init(&aa, ab, cap);
            int ish[4] = {1, 1, 1, 1};
            FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, c2 ? 4 : 3, ish);
            FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, c2 ? 4 : 3,
                                            c2 ? (int[]){1, 1, 4, 8193}
                                               : (int[]){1, 1, 32772});
            assert(in && out);
            ((float *)in->data)[0] = 1.0f;
            assert(fe_model_run(&g_fm, &wa, &aa, in, out) == FE_ERR_SHAPE);
            for (size_t i = 0; i < (size_t)out_b; i++) assert(ab[i] == 0xA5);
            fe_tensor_free(in);
            fe_tensor_free(out);
            free(ab);
        }
    }
    printf("PASS test_femd_conv_ws_wrap (size_t is %u bits)\n",
           (unsigned)(sizeof(size_t) * 8));
}

/*
 * F-07D: a valid artifact on an activation arena whose base is misaligned.
 * t1 (float32) is planned at offset 0 or 4: on a base 1, 2 or 3 bytes past
 * a 64-byte boundary its absolute address is misaligned, and fe_model_run
 * fails with FE_ERR_BOUNDS before any kernel runs -- the whole guarded
 * buffer and the caller's output untouched. Bases 0, 4 and 8 run and give
 * the right output.
 */
static void test_femd_misaligned_activation_base(void) {
    FeArena wa;
    const uint64_t offs[] = {0, 4};
    const size_t skews[] = {0, 1, 2, 3, 4, 5, 8};
    for (size_t oi = 0; oi < 2; oi++) {
        FemdSpec k = femd_ok(); k.total = 32; k.off[1] = offs[oi];
        assert(femd_try(&k, &wa) == FE_OK);
        for (size_t si = 0; si < sizeof skews / sizeof skews[0]; si++) {
            const size_t cap = 32 + 64 + sizeof(FeTensor);
            memset(g_femd_a, 0xA5, sizeof g_femd_a);
            FeArena aa;
            fe_arena_init(&aa, g_femd_a + 256 + skews[si], cap);
            FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 1, (int[]){4});
            FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 1, (int[]){4});
            assert(in && out);
            for (int i = 0; i < 4; i++) ((float *)in->data)[i] = (float)(i - 2);
            memset(out->data, 0x5A, out->nbytes);
            FeStatus s = fe_model_run(&g_fm, &wa, &aa, in, out);
            if ((skews[si] + offs[oi]) % 4 == 0) {
                assert(s == FE_OK);
                for (int i = 0; i < 4; i++)
                    assert(((float *)out->data)[i] == (i < 2 ? 0.0f : (float)(i - 2)));
            } else {
                assert(s == FE_ERR_BOUNDS);
                for (size_t i = 0; i < sizeof g_femd_a; i++) assert(g_femd_a[i] == 0xA5);
                for (size_t i = 0; i < out->nbytes; i++)
                    assert(((unsigned char *)out->data)[i] == 0x5A);
            }
            fe_tensor_free(in);
            fe_tensor_free(out);
        }
    }
    printf("PASS test_femd_misaligned_activation_base\n");
}

/*
 * N3: artifacts that parse and plan cleanly but break an operator's tensor
 * contract -- a SOFTMAX or CONV1D output of the wrong dtype. The loader does
 * not judge operator dtypes; the kernel refuses at run time, before it
 * writes anything: the activation buffer (data region, workspace, guards)
 * and the caller's output are byte-for-byte as they were. Before N3 the
 * kernels stored float32 into the smaller output and ran past its slot.
 */
static void femd_op_refused(FeArena *wa, size_t data_bytes, int in_rank) {
    const size_t al = _Alignof(FeTensor);
    const size_t cap = (data_bytes + al - 1) / al * al + sizeof(FeTensor);
    assert(256 + cap + 256 <= sizeof g_femd_a);
    memset(g_femd_a, 0xA5, sizeof g_femd_a);
    FeArena aa;
    fe_arena_init(&aa, g_femd_a + 256, cap);
    assert(g_fm.in_ndim == in_rank);
    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, in_rank, g_fm.in_shape);
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, in_rank, g_fm.in_shape);
    assert(in && out);
    for (size_t i = 0; i < in->nbytes / 4; i++)
        ((float *)in->data)[i] = (float)(i % 7) - 3.0f;
    memset(out->data, 0x5A, out->nbytes);
    assert(fe_model_run(&g_fm, wa, &aa, in, out) == FE_ERR_DTYPE);
    for (size_t i = 0; i < 256 + data_bytes; i++) assert(g_femd_a[i] == 0xA5);
    for (size_t i = 256 + cap; i < sizeof g_femd_a; i++) assert(g_femd_a[i] == 0xA5);
    for (size_t i = 0; i < out->nbytes; i++)
        assert(((unsigned char *)out->data)[i] == 0x5A);
    fe_tensor_free(in);
    fe_tensor_free(out);
}

static void test_femd_op_dtype_mismatch(void) {
    FeArena wa;
    const uint8_t bad[] = {DTYPE_INT8, DTYPE_INT16, DTYPE_INT32,
                           DTYPE_FLOAT16, DTYPE_BFLOAT16, DTYPE_FLOAT64};

    /* SOFTMAX t0[64] -> t1[64] of each other dtype (N3-A). */
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        FemdSpec k = femd_ok();
        const uint32_t bytes = 64u * (uint32_t)fe_dtype_size((FeDtype)bad[i]);
        k.op = FE_OP_SOFTMAX; k.n = 64; k.dt1 = bad[i];
        k.total = bytes; k.lt_bytes = bytes;
        FeStatus s = femd_try(&k, &wa);
#ifdef FERRITE_NO_FLOAT64
        if (bad[i] == DTYPE_FLOAT64) { assert(s == FE_ERR_DTYPE); continue; }
#endif
        assert(s == FE_OK);
        femd_op_refused(&wa, bytes, 1);
    }
    /* The float32 SOFTMAX of the same shape runs: a distribution. */
    {
        FemdSpec k = femd_ok();
        k.op = FE_OP_SOFTMAX; k.n = 64; k.total = 256; k.lt_bytes = 256;
        assert(femd_try(&k, &wa) == FE_OK);
        FeArena aa;
        fe_arena_init(&aa, g_femd_a + 256, 256 + sizeof(FeTensor));
        FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 1, (int[]){64});
        FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 1, (int[]){64});
        assert(in && out);
        for (int i = 0; i < 64; i++) ((float *)in->data)[i] = (float)(i % 7) - 3.0f;
        assert(fe_model_run(&g_fm, &wa, &aa, in, out) == FE_OK);
        float sum = 0.0f;
        for (int i = 0; i < 64; i++) sum += ((float *)out->data)[i];
        assert(fabsf(sum - 1.0f) < 1e-4f);
        fe_tensor_free(in);
        fe_tensor_free(out);
    }

    /* CONV1D t0[1,1,4] * t1[1,1,1] -> t2[1,1,4] of each other dtype (N3-B),
     * on all three kernel paths: the planner's workspace untiled (tile 0)
     * and tiled (tile 2: (1*2 + 1*2) floats = 16 bytes), and no workspace
     * (the kernel's own malloc). The data region is t2 at 0 plus the
     * workspace at 32 (past the 32 bytes of a FLOAT64 t2, which a
     * workspace at 16 would overlap); none of it may be written. */
    const uint32_t tiles[] = {0, 2};
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        for (int path = 0; path < 3; path++) {
            FemdWsSpec k = femdw_ok();
            k.total = 48; k.ws_off = 32;
            k.dt2 = bad[i];
            if (path < 2) k.ws_tile = tiles[path];
            else k.n_ws = 0;
            FeStatus s = femdw_try(&k, &wa);
#ifdef FERRITE_NO_FLOAT64
            if (bad[i] == DTYPE_FLOAT64) { assert(s == FE_ERR_DTYPE); continue; }
#endif
            assert(s == FE_OK);
            femd_op_refused(&wa, (size_t)k.total, 3);
        }
    }
    printf("PASS test_femd_op_dtype_mismatch\n");
}

/*
 * N3B: FLATTEN through a real artifact and the real activation buffer.
 *
 * The loader checks every planned tensor against its own shape but never a
 * node's tensors against its operator, so an artifact whose FLATTEN node
 * joins two incompatible tensors parses, plans and binds cleanly; the only
 * thing between it and the buffer is ex_flatten's own contract check. Each
 * case below goes through fe_model_load_mem and fe_model_run, with the
 * input planned into the arena (v2) so that both of FLATTEN's tensors live
 * in the activation buffer. That buffer sits inside an exact-size block
 * (64-byte guard, arena, guard of at least 64 bytes; ASan's redzone follows
 * the block), filled with 0xA5.
 *
 * Every run is made twice. The first is plain: afterwards the guards, every
 * data byte outside the input's slot, the caller's output (bytes and
 * header), the caller's input and the weight arena must be as they were.
 * The second interposes on the model's step, after checking that the
 * loader resolved it to the real FLATTEN kernel: it snapshots the whole
 * block (data, the FeTensor headers fe_plan_apply placed in the arena, and
 * the guards), the FeModel and the runtime at the call, runs the real
 * kernel, and on a refusal requires all of them byte-identical, both when
 * the kernel returns and when fe_model_run does.
 */
#include "../runtime/kernels.h"
#ifdef _WIN32
#include <malloc.h>
#endif

typedef struct {
    uint8_t  r0;  uint32_t s0[3];   /* input t0, float32, planned         */
    uint8_t  dt1, r1; uint32_t s1[3]; /* FLATTEN's output t1             */
    uint8_t  two;   /* t1 unplanned (so unbound) and RELU(t1) -> t2 is the
                     * output, t2 float32 of t1's shape                   */
    uint64_t total, off0, off1, off2;
    uint8_t  ws;    /* attach a 16-byte workspace at ws_off to FLATTEN    */
    uint64_t ws_off;
} FemdFlatSpec;

static uint32_t ff_bytes(uint8_t dt, uint8_t r, const uint32_t *s) {
    uint32_t n = (uint32_t)fe_dtype_size((FeDtype)dt);
    for (int d = 0; d < r; d++) n *= s[d];
    return n;
}

static size_t ff_tensor(unsigned char *b, size_t at, uint8_t dt, uint8_t r,
                        const uint32_t *s) {
    at = fb_u8(b, at, 0);                   /* not a weight */
    at = fb_u8(b, at, dt);
    at = fb_u8(b, at, r);
    for (int d = 0; d < r; d++) at = fb_u32(b, at, s[d]);
    at = fb_u32(b, at, 0);                  /* act_scale */
    return fb_u32(b, at, 0);                /* n_scales */
}

static size_t femdf_build(unsigned char *b, const FemdFlatSpec *k) {
    const uint32_t nt = k->two ? 3 : 2;
    size_t at = fb_put(b, 0, "FEMD", 4);
    at = fb_u32(b, at, 2);                  /* version */
    at = fb_u32(b, at, nt);
    at = fb_u32(b, at, k->two ? 2 : 1);     /* n_nodes */
    at = fb_u32(b, at, 0);                  /* in_tidx */
    at = fb_u32(b, at, nt - 1);             /* out_tidx */
    at = fb_u8(b, at, k->r0);
    for (int d = 0; d < k->r0; d++) at = fb_u32(b, at, k->s0[d]);
    at = ff_tensor(b, at, DTYPE_FLOAT32, k->r0, k->s0);
    at = ff_tensor(b, at, k->dt1, k->r1, k->s1);
    if (k->two) at = ff_tensor(b, at, DTYPE_FLOAT32, k->r1, k->s1);
    at = fb_u8(b, at, FE_OP_FLATTEN);
    at = fb_u8(b, at, 1); at = fb_u8(b, at, 1);
    at = fb_u32(b, at, 0); at = fb_u32(b, at, 1);
    if (k->two) {
        at = fb_u8(b, at, FE_OP_RELU);
        at = fb_u8(b, at, 1); at = fb_u8(b, at, 1);
        at = fb_u32(b, at, 1); at = fb_u32(b, at, 2);
    }
    at = fb_u64(b, at, k->total);
    at = fb_u32(b, at, 2);                  /* lifetimes: t0, and t1 or t2 */
    at = fb_u32(b, at, 0); at = fb_u32(b, at, 0); at = fb_u32(b, at, 0);
    at = fb_u32(b, at, ff_bytes(DTYPE_FLOAT32, k->r0, k->s0));
    if (k->two) {
        at = fb_u32(b, at, 2); at = fb_u32(b, at, 1); at = fb_u32(b, at, 1);
        at = fb_u32(b, at, ff_bytes(DTYPE_FLOAT32, k->r1, k->s1));
    } else {
        at = fb_u32(b, at, 1); at = fb_u32(b, at, 0); at = fb_u32(b, at, 0);
        at = fb_u32(b, at, ff_bytes(k->dt1, k->r1, k->s1));
    }
    at = fb_u64(b, at, k->off0);
    at = fb_u64(b, at, k->two ? UINT64_MAX : k->off1);
    if (k->two) at = fb_u64(b, at, k->off2);
    at = fb_u8(b, at, 1);                   /* input planned */
    at = fb_u32(b, at, k->ws ? 1 : 0);
    if (k->ws) {
        at = fb_u32(b, at, 0);              /* node */
        at = fb_u64(b, at, k->ws_off);
        at = fb_u64(b, at, 16);
        at = fb_u32(b, at, 0);              /* tile */
    }
    return at;
}

/* Exact-size, 64-byte-aligned block (n a multiple of 64). */
static unsigned char *ff_alloc(size_t n) {
#ifdef _WIN32
    return _aligned_malloc(n, 64);
#else
    return aligned_alloc(64, n);
#endif
}
static void ff_free(unsigned char *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

#define FF_GUARD 64
static FeExecFn       ff_real;
static unsigned char *ff_blk, *ff_snap;
static size_t         ff_blk_n;
static int            ff_calls;
static FeStatus       ff_status;
static FeModel        ff_model_snap;

static FeStatus ff_spy(FeRuntime *rt, FeNode *node) {
    FeGraph *g = rt->graph;
    FeTensor *src = g->tensors[node->inputs[0]].tensor;
    FeTensor *dst = g->tensors[node->outputs[0]].tensor;
    FeTensor src0, dst0;
    FeRuntime rt0;
    memset(&src0, 0, sizeof src0);
    memset(&dst0, 0, sizeof dst0);
    if (src) memcpy(&src0, src, sizeof src0);
    if (dst) memcpy(&dst0, dst, sizeof dst0);
    memcpy(&rt0, rt, sizeof rt0);
    memcpy(ff_snap, ff_blk, ff_blk_n);
    memcpy(&ff_model_snap, &g_fm, sizeof g_fm);
    const FeStatus s = ff_real(rt, node);
    ff_calls++;
    ff_status = s;
    if (s != FE_OK) {
        assert(memcmp(ff_snap, ff_blk, ff_blk_n) == 0);
        assert(memcmp(&ff_model_snap, &g_fm, sizeof g_fm) == 0);
        assert(memcmp(&rt0, rt, sizeof rt0) == 0);
        if (src) assert(memcmp(&src0, src, sizeof src0) == 0);
        if (dst) assert(memcmp(&dst0, dst, sizeof dst0) == 0);
    }
    return s;
}

static void ff_case(const FemdFlatSpec *k, FeStatus want, const char *name) {
    FeArena wa;
    const size_t n = femdf_build(g_femd, k);
    assert(n <= sizeof g_femd);
    FeStatus ls = femd_load_checked(g_femd, n, g_femd_w, sizeof g_femd_w, &wa);
    if (ls != FE_OK) printf("  %s: load %d\n", name, ls);
    assert(ls == FE_OK);
    ff_real = fe_kernels_get(FE_OP_FLATTEN);
    assert(ff_real && g_fm.steps[0].fn == ff_real);
    assert(g_fm.graph.nodes[0].op == FE_OP_FLATTEN);
    FeArena wa0;
    memcpy(&wa0, &wa, sizeof wa);

    const size_t al = _Alignof(FeTensor);
    const size_t total = (size_t)k->total;
    const size_t cap = (total + al - 1) / al * al + 2 * sizeof(FeTensor);
    ff_blk_n = (FF_GUARD + cap + FF_GUARD + 63) / 64 * 64;
    ff_blk  = ff_alloc(ff_blk_n);
    ff_snap = malloc(ff_blk_n);
    assert(ff_blk && ff_snap);

    int in_shape[3], out_shape[3];
    for (int d = 0; d < k->r0; d++) in_shape[d] = (int)k->s0[d];
    for (int d = 0; d < k->r1; d++) out_shape[d] = (int)k->s1[d];
    const FeDtype out_dt = k->two ? DTYPE_FLOAT32 : (FeDtype)k->dt1;
    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, k->r0, in_shape);
    FeTensor *out = fe_tensor_alloc(out_dt, k->r1, out_shape);
    assert(in && out);
    const size_t n_in = in->nbytes / 4;
    for (size_t i = 0; i < n_in; i++)
        ((float *)in->data)[i] = (float)i * 0.5f - 1.25f;
    memset(out->data, 0x5A, out->nbytes);
    FeTensor in0, out0;
    memcpy(&in0, in, sizeof in0);
    memcpy(&out0, out, sizeof out0);
    unsigned char *in_bytes = malloc(in->nbytes);
    assert(in_bytes);
    memcpy(in_bytes, in->data, in->nbytes);
    const size_t b0 = in->nbytes, o0 = (size_t)k->off0;

    for (int pass = 0; pass < 2; pass++) {
        memset(ff_blk, 0xA5, ff_blk_n);
        FeArena aa;
        fe_arena_init(&aa, ff_blk + FF_GUARD, cap);
        g_fm.steps[0].fn = pass ? ff_spy : ff_real;
        ff_calls = 0;
        const FeStatus s = fe_model_run(&g_fm, &wa, &aa, in, out);
        if (s != want) printf("  %s (pass %d): got %d, want %d\n", name, pass, s, want);
        assert(s == want);
        if (pass) {
            assert(ff_calls == 1 && ff_status == want);
            if (want != FE_OK) {    /* nothing ran after the refusal */
                assert(memcmp(ff_snap, ff_blk, ff_blk_n) == 0);
                assert(memcmp(&ff_model_snap, &g_fm, sizeof g_fm) == 0);
            }
        }
        for (size_t i = 0; i < FF_GUARD; i++) assert(ff_blk[i] == 0xA5);
        for (size_t i = FF_GUARD + cap; i < ff_blk_n; i++) assert(ff_blk[i] == 0xA5);
        assert(memcmp(&wa, &wa0, sizeof wa) == 0);
        assert(memcmp(in, &in0, sizeof in0) == 0);
        assert(memcmp(in->data, in_bytes, b0) == 0);
        if (want != FE_OK) {
            /* Only the input copy wrote the data region. */
            const unsigned char *data = ff_blk + FF_GUARD;
            for (size_t i = 0; i < total; i++) {
                if (i >= o0 && i - o0 < b0) assert(data[i] == in_bytes[i - o0]);
                else assert(data[i] == 0xA5);
            }
            assert(memcmp(out, &out0, sizeof out0) == 0);
            for (size_t i = 0; i < out->nbytes; i++)
                assert(((unsigned char *)out->data)[i] == 0x5A);
        } else {
            /* A byte copy (plus RELU when two): the input's values, in the
             * output's shape. */
            assert(out->nbytes == b0);
            for (size_t i = 0; i < n_in; i++) {
                const float x = ((const float *)in->data)[i];
                const float y = k->two && x < 0.0f ? 0.0f : x;
                assert(((float *)out->data)[i] == y);
            }
            memset(out->data, 0x5A, out->nbytes);
        }
    }
    printf("  ok %-28s status %d\n", name, (int)want);
    free(in_bytes);
    fe_tensor_free(in);
    fe_tensor_free(out);
    free(ff_snap);
    ff_free(ff_blk);
    ff_blk = ff_snap = NULL;
}

static FemdFlatSpec ff_spec(uint8_t r0, const uint32_t *s0, uint8_t dt1,
                            uint8_t r1, const uint32_t *s1) {
    FemdFlatSpec k;
    memset(&k, 0, sizeof k);
    k.r0 = r0; memcpy(k.s0, s0, r0 * sizeof *s0);
    k.dt1 = dt1; k.r1 = r1; memcpy(k.s1, s1, r1 * sizeof *s1);
    /* t1 at 0, then t0 at the next 64-byte boundary: an overrun of t1 lands
     * on the live input slot. */
    const uint64_t b1 = ff_bytes(dt1, r1, s1), b0 = ff_bytes(DTYPE_FLOAT32, r0, s0);
    k.off1 = 0;
    k.off0 = (b1 + 63) / 64 * 64;
    k.total = k.off0 + b0;
    return k;
}

static void test_femd_flatten_contract(void) {
    const uint32_t s23[] = {2, 3}, s6[] = {6}, s24[] = {2, 4}, s4[] = {4},
                   s8[] = {8}, s16[] = {16};

    /* Positive controls: FLATTEN [2,3] -> [6], separate slots and in
     * place (the planner's in-place case: both at offset 0). */
    FemdFlatSpec k = ff_spec(2, s23, DTYPE_FLOAT32, 1, s6);
    ff_case(&k, FE_OK, "valid");
    k.off0 = 0; k.total = 24;
    ff_case(&k, FE_OK, "valid_inplace");

    /* Same dtype, different element count (so different nbytes). */
    k = ff_spec(2, s24, DTYPE_FLOAT32, 1, s4);
    ff_case(&k, FE_ERR_SHAPE, "dst_smaller");
    /* The same pair in place (both at offset 0): input and output differ
     * in size, so it is not the planner's in-place pair, and the loader
     * refuses the overlap before any kernel can see it. */
    {
        FeArena wa;
        k.off0 = 0; k.total = 32;
        const size_t n = femdf_build(g_femd, &k);
        assert(femd_load_checked(g_femd, n, g_femd_w, sizeof g_femd_w, &wa)
               == FE_ERR_SHAPE);
        printf("  ok %-28s loader %d\n", "dst_smaller_inplace", (int)FE_ERR_SHAPE);
    }
    k = ff_spec(1, s4, DTYPE_FLOAT32, 2, s24);
    ff_case(&k, FE_ERR_SHAPE, "dst_larger");

    /* Equal nbytes, another dtype: the pre-N3B kernel compared only nbytes
     * and copied, reinterpreting the bytes. */
    k = ff_spec(1, s4, DTYPE_INT32, 1, s4);
    ff_case(&k, FE_ERR_DTYPE, "dtype_int32_same_count");
    k = ff_spec(1, s4, DTYPE_INT8, 1, s16);
    ff_case(&k, FE_ERR_DTYPE, "dtype_int8_16");
    k = ff_spec(1, s4, DTYPE_FLOAT16, 1, s8);
    ff_case(&k, FE_ERR_DTYPE, "dtype_f16_8");

    /* FLATTEN's output unplanned, so fe_plan_apply would bind no tensor to
     * it: the kernel received NULL (the pre-N3B kernel dereferenced it; it
     * returned FE_ERR_NULL since). Every node output must now have a
     * lifetime, so the loader refuses this before any kernel can run. */
    {
        FeArena wa;
        k = ff_spec(1, s4, DTYPE_FLOAT32, 1, s4);
        k.two = 1; k.off2 = 0; k.off1 = 0;
        const size_t n = femdf_build(g_femd, &k);
        assert(femd_load_checked(g_femd, n, g_femd_w, sizeof g_femd_w, &wa)
               == FE_ERR_SHAPE);
        printf("  ok %-28s loader %d\n", "dst_unbound_refused", (int)FE_ERR_SHAPE);
    }

    /* The earliest safe rejection: FLATTEN needs no workspace, so a v2
     * workspace on its node is refused by the loader, leaving nothing. */
    {
        FeArena wa;
        k = ff_spec(2, s23, DTYPE_FLOAT32, 1, s6);
        k.ws = 1; k.ws_off = k.total; k.total += 16;
        const size_t n = femdf_build(g_femd, &k);
        assert(femd_load_checked(g_femd, n, g_femd_w, sizeof g_femd_w, &wa)
               == FE_ERR_SHAPE);
        printf("  ok %-28s loader %d\n", "workspace_on_flatten", (int)FE_ERR_SHAPE);
    }
    printf("PASS test_femd_flatten_contract\n");
}

int main(void) {
    test_round_trip();
    test_corruption();
    test_quantized_round_trip();
    test_zero_copy_load();
    test_femd_valid_and_empty();
    test_femd_total_width();
    test_femd_ranges();
    test_femd_rejected_model_unusable();
    test_femd_relu_dtype_mismatch();
    test_femd_scale_count();
    test_femd_v2_workspace();
    test_femd_offset_alignment();
    test_femd_conv_ws_wrap();
    test_femd_misaligned_activation_base();
    test_femd_op_dtype_mismatch();
    test_femd_flatten_contract();
    printf("ALL ARTIFACT TESTS PASSED\n");
    return 0;
}