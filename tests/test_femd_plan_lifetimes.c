/*
 * tests/test_femd_plan_lifetimes.c -- FEMD loader: the memory plan's
 * lifetimes against the graph.
 *
 * The defect (runtime/model_ser.c, femd_parse): every plan field was bounded
 * -- each planned tensor inside the data region, aligned, sized by its
 * shape; each workspace inside it too -- but nothing checked that tensors
 * live at the same time occupy different bytes. A plan that put two live
 * tensors (or a workspace and a tensor live at its node) on the same bytes
 * stayed in bounds, loaded, and fe_model_run returned FE_OK with corrupted
 * results. fe_plan_verify makes that check on the host, but it trusts the
 * plan's own first_use/last_use, which a file sets to anything.
 *
 * The contract now (runtime/model_ser.h, fe_model_load): intervals are
 * derived from the node order (the stored first_use/last_use are ignored):
 * a tensor is live from its producer's step to its last reader's, a planned
 * graph input from step 0, the graph output to the last step. Live tensors
 * occupy disjoint bytes, except the planner's in-place pair; no workspace
 * overlaps a tensor live at its node; no tensor has two lifetimes; each
 * lifetime names a produced tensor or the graph input (an unplanned graph
 * input only when an FE_OP_INPUT feed names it; its slot is never used);
 * and every tensor a node produces (intermediate, dead tail, graph output)
 * has a lifetime. All FE_ERR_SHAPE.
 *
 * Every artifact is built here byte by byte, with explicit offsets and
 * lifetimes, and goes through the real loader (fe_model_load_mem). For a
 * refusal: the status; the model zeroed; the weight arena's offset and peak
 * restored; the artifact unchanged; and fe_model_run on the refused model
 * refuses, leaving the caller's output (a sentinel) untouched. When a
 * refused-by-contract artifact loads (the pre-fix behaviour), the test runs
 * it and reports what it computed. Valid artifacts load, run twice, and
 * match a reference computed here.
 *
 *   test_femd_plan_lifetimes [group]   groups: overlap inplace bounds meta
 *       io workspace   (default: all)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../runtime/model_ser.h"

static int g_cases, g_fail;

static void verdict(const char *name, int ok, const char *why) {
    g_cases++;
    if (ok) printf("  ok   %-48s\n", name);
    else { g_fail++; printf("  FAIL %-48s %s\n", name, why); }
}

/* ---- artifact builder ----------------------------------------------------- */

typedef struct { unsigned char b[4096]; size_t n; } Art;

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

/* A tensor: float32 unless dt is set; a weight holds `data`. */
typedef struct { int is_w, ndim, shape[4]; const float *data; uint8_t dt; } T;
/* A node: op, its inputs, one output. CONV1D gets stride 1, pad 0. */
typedef struct { uint8_t op, ni; uint32_t in[5], out; } N;
typedef struct { uint32_t t, first, last; } LT;
typedef struct { uint32_t node; uint64_t off, bytes; } WS;

#define UNPLANNED UINT64_MAX
#define MAXT 8

typedef struct {
    int version, nt, nn, nlt, nws, input_planned;
    const T *t;
    const N *nodes;
    uint32_t in, out;
    uint64_t total;
    LT lt[MAXT + 2];         /* stored lifetimes (the loader ignores first/last) */
    uint64_t off[MAXT];      /* offsets[] per tensor                         */
    WS ws[4];
} Spec;

static uint8_t dt_of(const T *t) { return t->dt ? t->dt : (uint8_t)DTYPE_FLOAT32; }
static int numel(const T *t) {
    int c = 1;
    for (int d = 0; d < t->ndim; d++) c *= t->shape[d];
    return c;
}
static uint32_t tbytes(const T *t) {
    return (uint32_t)((size_t)numel(t) * fe_dtype_size((FeDtype)dt_of(t)));
}

static void build(Art *a, const Spec *k) {
    memset(a, 0, sizeof *a);
    put(a, "FEMD", 4);
    u32(a, (uint32_t)k->version);
    u32(a, (uint32_t)k->nt); u32(a, (uint32_t)k->nn);
    u32(a, k->in); u32(a, k->out);
    const T *it = &k->t[k->in];
    u8(a, (uint8_t)it->ndim);
    for (int d = 0; d < it->ndim; d++) u32(a, (uint32_t)it->shape[d]);
    for (int i = 0; i < k->nt; i++) {
        const T *t = &k->t[i];
        u8(a, (uint8_t)t->is_w); u8(a, dt_of(t)); u8(a, (uint8_t)t->ndim);
        for (int d = 0; d < t->ndim; d++) u32(a, (uint32_t)t->shape[d]);
        u32(a, 0); u32(a, 0);                      /* act_scale 0, no scales */
        if (t->is_w) {
            const size_t nb = tbytes(t);
            u64(a, nb);
            if (k->version >= 2) {
                const uint8_t pad = (uint8_t)((16 - ((a->n + 1) & 15)) & 15);
                u8(a, pad);
                for (int q = 0; q < pad; q++) u8(a, 0);
            }
            put(a, t->data, nb);
        }
    }
    for (int i = 0; i < k->nn; i++) {
        const N *n = &k->nodes[i];
        const int feed = n->op == FE_OP_INPUT;
        u8(a, n->op); u8(a, feed ? 0 : n->ni); u8(a, 1);
        for (int q = 0; !feed && q < n->ni; q++) u32(a, n->in[q]);
        u32(a, n->out);
        if (n->op == FE_OP_CONV1D) { u32(a, 1); u32(a, 0); }
    }
    u64(a, k->total);
    u32(a, (uint32_t)k->nlt);
    for (int i = 0; i < k->nlt; i++) {
        u32(a, k->lt[i].t); u32(a, k->lt[i].first); u32(a, k->lt[i].last);
        u32(a, tbytes(&k->t[k->lt[i].t]));
    }
    for (int i = 0; i < k->nt; i++) u64(a, k->off[i]);
    if (k->version >= 2) {
        u8(a, (uint8_t)k->input_planned);
        u32(a, (uint32_t)k->nws);
        for (int i = 0; i < k->nws; i++) {
            u32(a, k->ws[i].node); u64(a, k->ws[i].off); u64(a, k->ws[i].bytes);
            u32(a, 0);                                 /* untiled */
        }
    }
}

/*
 * Lifetimes as a planner would store them: the planned input (v2), then
 * every node output, with the true intervals (output extended to the end).
 * Offsets are left to the caller.
 */
static void honest(Spec *k) {
    k->nlt = 0;
    if (k->input_planned) {
        uint32_t last = 0;
        for (int s = 0; s < k->nn; s++)
            for (int q = 0; q < k->nodes[s].ni; q++)
                if (k->nodes[s].op != FE_OP_INPUT && k->nodes[s].in[q] == k->in) last = (uint32_t)s;
        k->lt[k->nlt++] = (LT){k->in, 0, last};
    }
    for (int s = 0; s < k->nn; s++) {
        if (k->nodes[s].op == FE_OP_INPUT) continue;
        const uint32_t o = k->nodes[s].out;
        uint32_t last = (uint32_t)s;
        for (int r = s + 1; r < k->nn; r++)
            for (int q = 0; q < k->nodes[r].ni; q++)
                if (k->nodes[r].op != FE_OP_INPUT && k->nodes[r].in[q] == o) last = (uint32_t)r;
        if (o == k->out) last = (uint32_t)(k->nn - 1);
        k->lt[k->nlt++] = (LT){o, (uint32_t)s, last};
    }
}

/* ---- load / run helpers --------------------------------------------------- */

static unsigned char g_art[4096] __attribute__((aligned(64)));
static unsigned char g_wbuf[16384] __attribute__((aligned(64)));
static unsigned char g_abuf[16384] __attribute__((aligned(64)));
static FeModel g_m;
static const FeModel g_zero;

#define SENTINEL 0x5Au

/* Run the loaded g_m on x (the model's input shape). Fills y (<= 16). */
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
    memset(out->data, SENTINEL, out->nbytes);
    const FeStatus s = fe_model_run(&g_m, &wa, &aa, in, out);
    *ny = (int)(out->nbytes / 4);
    memcpy(y, out->data, out->nbytes < 64 ? out->nbytes : 64);
    fe_tensor_free(in); fe_tensor_free(out);
    return s;
}

static const float X4[4] = {-2.0f, 1.0f, -0.5f, 3.0f};

/* A malformed artifact: refused with `want`, nothing of it survives, and a
 * run of the refused model executes nothing. */
static void refused(const char *name, const Spec *k, FeStatus want) {
    static Art a;
    static unsigned char art0[sizeof g_art];
    build(&a, k);
    memset(g_art, 0, sizeof g_art);
    memcpy(g_art, a.b, a.n);
    memcpy(art0, g_art, sizeof g_art);
    FeArena wa;
    fe_arena_init(&wa, g_wbuf, sizeof g_wbuf);
    wa.offset = 64; wa.peak = 96;               /* prior use: must come back */
    memset(&g_m, 0x77, sizeof g_m);
    const FeStatus s = fe_model_load_mem(g_art, a.n, &wa, &g_m);
    char why[256] = "";
    int ok = s == want;
    if (!ok) snprintf(why, sizeof why, "load got %d want %d", (int)s, (int)want);
    if (s != FE_OK) {
        if (memcmp(&g_m, &g_zero, sizeof g_m) != 0) { ok = 0; strncat(why, " model not zeroed", 40); }
        if (wa.offset != 64 || wa.peak != 96) { ok = 0; strncat(why, " weight arena not restored", 40); }
        if (memcmp(g_art, art0, sizeof g_art) != 0) { ok = 0; strncat(why, " artifact changed", 40); }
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
        float y[16]; int ny = 0;
        float x[16];
        for (int i = 0; i < 16; i++) x[i] = X4[i % 4];
        const FeStatus r = run(x, y, &ny);
        char w2[160];
        snprintf(w2, sizeof w2, "; loaded, ran: status %d, y[0..3] = %g %g %g %g", (int)r,
                 ny > 0 ? (double)y[0] : 0.0, ny > 1 ? (double)y[1] : 0.0,
                 ny > 2 ? (double)y[2] : 0.0, ny > 3 ? (double)y[3] : 0.0);
        strncat(why, w2, sizeof why - strlen(why) - 1);
    }
    verdict(name, ok, why);
}

/* A valid artifact: loads, its stored plan is kept as written, runs twice,
 * output == expect (ne floats). */
static void accepted(const char *name, const Spec *k, const float *x,
                     const float *expect, int ne) {
    static Art a;
    build(&a, k);
    memset(g_art, 0, sizeof g_art);
    memcpy(g_art, a.b, a.n);
    FeArena wa;
    fe_arena_init(&wa, g_wbuf, sizeof g_wbuf);
    FeStatus s = fe_model_load_mem(g_art, a.n, &wa, &g_m);
    char why[200] = "";
    int ok = s == FE_OK;
    if (!ok) snprintf(why, sizeof why, "load got %d", (int)s);
    /* The loader derives intervals but writes nothing back. */
    for (int i = 0; ok && i < k->nlt; i++)
        if (g_m.plan.lifetimes[i].first_use != (int)k->lt[i].first ||
            g_m.plan.lifetimes[i].last_use != (int)k->lt[i].last) {
            ok = 0; snprintf(why, sizeof why, "stored lifetime %d rewritten", i);
        }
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

/* ---- fixtures --------------------------------------------------------------- */

static const float W4[4] = {0.5f, -1.0f, 2.0f, -3.0f};
/* 0 x (input), 1 W (weight), 2 a, 3 b, 4 c, 5 d -- all float32 [4]. */
static const T T6[6] = {
    {0, 1, {4}, NULL, 0}, {1, 1, {4}, W4, 0}, {0, 1, {4}, NULL, 0},
    {0, 1, {4}, NULL, 0}, {0, 1, {4}, NULL, 0}, {0, 1, {4}, NULL, 0},
};
#define N1(op, x, o)    {(op), 1, {(x)}, (o)}
#define N2(op, x, y, o) {(op), 2, {(x), (y)}, (o)}
enum { X = 0, W = 1, A = 2, B = 3, C = 4, D = 5 };

/* v1 spec over T6: every tensor unplanned until the case sets offsets. */
static Spec spec(int version, const N *nodes, int nn, uint32_t out) {
    Spec k;
    memset(&k, 0, sizeof k);
    k.version = version; k.nt = 6; k.t = T6;
    k.nodes = nodes; k.nn = nn; k.in = X; k.out = out;
    for (int i = 0; i < MAXT; i++) k.off[i] = UNPLANNED;
    return k;
}

static float relu(float v) { return v > 0.0f ? v : 0.0f; }

/* a = RELU(x); b = NEG(x); c = ADD(a, b): a and b are both live at step 2. */
static const N g_two_live[] = {N1(FE_OP_RELU, X, A), N1(FE_OP_NEG, X, B), N2(FE_OP_ADD, A, B, C)};

/* ---- groups ------------------------------------------------------------------ */

static void group_overlap(void) {
    float e[4];
    for (int i = 0; i < 4; i++) e[i] = relu(X4[i]) - X4[i];

    /* 1. a and b, live together, on the same bytes (b overwrites a). */
    Spec k = spec(1, g_two_live, 3, C);
    honest(&k);
    k.total = 32; k.off[A] = 0; k.off[B] = 0; k.off[C] = 16;
    refused("live_tensors_same_offset", &k, FE_ERR_SHAPE);

    /* 2. The same plan with stored lifetimes made up to look disjoint. */
    k.lt[0] = (LT){A, 0, 0};
    k.lt[1] = (LT){B, 1, 1};
    k.lt[2] = (LT){C, 2, 2};
    refused("made_up_disjoint_lifetimes", &k, FE_ERR_SHAPE);

    /* 4. Adjacent 16-byte slots: no shared byte. */
    k = spec(1, g_two_live, 3, C);
    honest(&k);
    k.total = 48; k.off[A] = 0; k.off[B] = 16; k.off[C] = 32;
    accepted("adjacent_slots", &k, X4, e, 4);

    /* 4b. Adjacent at an unpadded 12-byte boundary ([3] tensors): the
     * planner's alignment padding is not part of a tensor. */
    static const float W3[3] = {1, 2, 3};
    const T t3[6] = {{0, 1, {3}, NULL, 0}, {1, 1, {3}, W3, 0}, {0, 1, {3}, NULL, 0},
                     {0, 1, {3}, NULL, 0}, {0, 1, {3}, NULL, 0}, {0, 1, {3}, NULL, 0}};
    k = spec(1, g_two_live, 3, C);
    k.t = t3;
    honest(&k);
    k.total = 36; k.off[A] = 0; k.off[B] = 12; k.off[C] = 24;
    accepted("adjacent_unpadded_12_bytes", &k, X4, e, 3);

    /* 5. Partial overlap: b starts 8 bytes into a. */
    k = spec(1, g_two_live, 3, C);
    honest(&k);
    k.total = 48; k.off[A] = 0; k.off[B] = 8; k.off[C] = 32;
    refused("partial_overlap", &k, FE_ERR_SHAPE);
    /* ... and by one float, from the other side. */
    k.off[A] = 12; k.off[B] = 0;
    refused("partial_overlap_one_float", &k, FE_ERR_SHAPE);

    /* 3. Sharing across disjoint lifetimes: a = x + W (steps 0..1),
     * b = a * W, c = b - W at a's bytes (step 2). */
    const N seq[] = {N2(FE_OP_ADD, X, W, A), N2(FE_OP_MUL, A, W, B), N2(FE_OP_SUB, B, W, C)};
    k = spec(1, seq, 3, C);
    honest(&k);
    k.total = 32; k.off[A] = 0; k.off[B] = 16; k.off[C] = 0;
    for (int i = 0; i < 4; i++) e[i] = (X4[i] + W4[i]) * W4[i] - W4[i];
    accepted("share_disjoint_lifetimes", &k, X4, e, 4);
    /* v2, planned input: x (step 0 only) shares with b. */
    k = spec(2, seq, 3, C);
    k.input_planned = 1;
    honest(&k);
    k.total = 32; k.off[X] = 0; k.off[A] = 16; k.off[B] = 0; k.off[C] = 16;
    accepted("v2_share_disjoint_lifetimes", &k, X4, e, 4);

    /* 6. ADD writing its output over a live input (not an in-place op). */
    const N addo[] = {N1(FE_OP_RELU, X, A), N2(FE_OP_ADD, A, W, C)};
    k = spec(1, addo, 2, C);
    honest(&k);
    k.total = 16; k.off[A] = 0; k.off[C] = 0;
    refused("add_output_over_input", &k, FE_ERR_SHAPE);
}

static void group_inplace(void) {
    float e[4];
    /* 7. a = x + W; b = RELU(a) over a (its last reader); c = b * W. */
    const N ip[] = {N2(FE_OP_ADD, X, W, A), N1(FE_OP_RELU, A, B), N2(FE_OP_MUL, B, W, C)};
    Spec k = spec(1, ip, 3, C);
    honest(&k);
    k.total = 32; k.off[A] = 0; k.off[B] = 0; k.off[C] = 16;
    for (int i = 0; i < 4; i++) e[i] = relu(X4[i] + W4[i]) * W4[i];
    accepted("inplace_relu", &k, X4, e, 4);
    /* The same through FLATTEN (a memmove onto itself). */
    const N fl[] = {N2(FE_OP_ADD, X, W, A), N1(FE_OP_FLATTEN, A, B), N2(FE_OP_MUL, B, W, C)};
    k = spec(1, fl, 3, C);
    honest(&k);
    k.total = 32; k.off[A] = 0; k.off[B] = 0; k.off[C] = 16;
    for (int i = 0; i < 4; i++) e[i] = (X4[i] + W4[i]) * W4[i];
    accepted("inplace_flatten", &k, X4, e, 4);
    /* A chain: a -> RELU -> b -> NEG -> c, all on one slot. */
    const N ch[] = {N2(FE_OP_ADD, X, W, A), N1(FE_OP_RELU, A, B), N1(FE_OP_NEG, B, C)};
    k = spec(1, ch, 3, C);
    honest(&k);
    k.total = 16; k.off[A] = 0; k.off[B] = 0; k.off[C] = 0;
    for (int i = 0; i < 4; i++) e[i] = -relu(X4[i] + W4[i]);
    accepted("inplace_chain", &k, X4, e, 4);

    /* 8. RELU over a when a is read again later (c = b * a). */
    const N ipl[] = {N2(FE_OP_ADD, X, W, A), N1(FE_OP_RELU, A, B), N2(FE_OP_MUL, B, A, C)};
    k = spec(1, ipl, 3, C);
    honest(&k);
    k.total = 32; k.off[A] = 0; k.off[B] = 0; k.off[C] = 16;
    refused("inplace_relu_input_read_later", &k, FE_ERR_SHAPE);

    /* An in-place op, but the output only partly over its input. */
    k = spec(1, ip, 3, C);
    honest(&k);
    k.total = 48; k.off[A] = 0; k.off[B] = 8; k.off[C] = 32;
    refused("inplace_relu_shifted", &k, FE_ERR_SHAPE);

    /* A non-in-place unary op (SOFTMAX) at the same offset. */
    const N sm[] = {N2(FE_OP_ADD, X, W, A), N1(FE_OP_SOFTMAX, A, B), N2(FE_OP_MUL, B, W, C)};
    k = spec(1, sm, 3, C);
    honest(&k);
    k.total = 32; k.off[A] = 0; k.off[B] = 0; k.off[C] = 16;
    refused("softmax_same_offset", &k, FE_ERR_SHAPE);

    /* The planner's size and dtype conditions: a FLATTEN whose output is
     * larger than its input, and an INT8 FLATTEN, at the same offset. */
    const T big[6] = {{0, 1, {4}, NULL, 0}, {1, 1, {4}, W4, 0}, {0, 1, {4}, NULL, 0},
                      {0, 1, {8}, NULL, 0}, {0, 1, {4}, NULL, 0}, {0, 1, {4}, NULL, 0}};
    const N flb[] = {N2(FE_OP_ADD, X, W, A), N1(FE_OP_FLATTEN, A, B)};
    k = spec(1, flb, 2, B);
    k.t = big;
    honest(&k);
    k.total = 32; k.off[A] = 0; k.off[B] = 0;
    refused("inplace_size_mismatch", &k, FE_ERR_SHAPE);
    const T i8[4] = {{0, 1, {4}, NULL, DTYPE_INT8}, {0, 1, {4}, NULL, DTYPE_INT8},
                     {0, 1, {4}, NULL, DTYPE_INT8}, {0, 1, {4}, NULL, DTYPE_INT8}};
    const N fli[] = {N1(FE_OP_FLATTEN, 0, 1), N1(FE_OP_FLATTEN, 1, 2)};
    k = spec(1, fli, 2, 2);
    k.t = i8; k.nt = 3;
    honest(&k);
    k.total = 4; k.off[0] = UNPLANNED; k.off[1] = 0; k.off[2] = 0;
    refused("inplace_int8", &k, FE_ERR_SHAPE);
    /* Control: the same INT8 graph on separate bytes loads. */
    k.total = 8; k.off[2] = 4;
    {
        static Art a;
        build(&a, &k);
        memcpy(g_art, a.b, a.n);
        FeArena wa;
        fe_arena_init(&wa, g_wbuf, sizeof g_wbuf);
        const FeStatus s = fe_model_load_mem(g_art, a.n, &wa, &g_m);
        char why[64];
        snprintf(why, sizeof why, "load got %d", (int)s);
        verdict("int8_separate_slots_load", s == FE_OK, why);
    }
}

static void group_bounds(void) {
    /* 9 and 10: the existing range checks, ahead of the lifetime check. */
    Spec k = spec(1, g_two_live, 3, C);
    honest(&k);
    k.total = 48; k.off[A] = 0; k.off[B] = 16; k.off[C] = 32;
    k.off[B] = UINT64_MAX - 15;
    refused("offset_near_u64_max", &k, FE_ERR_SHAPE);
    k.off[B] = (uint64_t)SIZE_MAX - 15;
    refused("offset_near_size_max", &k, FE_ERR_SHAPE);
    k.off[B] = 48;
    refused("offset_at_total", &k, FE_ERR_SHAPE);
    k.off[B] = 40;
    refused("range_past_total", &k, FE_ERR_SHAPE);
    k.off[B] = 18;
    refused("offset_misaligned", &k, FE_ERR_SHAPE);
}

static void group_meta(void) {
    float e[4];
    for (int i = 0; i < 4; i++) e[i] = relu(X4[i]) - X4[i];
    Spec k = spec(1, g_two_live, 3, C);
    honest(&k);
    k.total = 48; k.off[A] = 0; k.off[B] = 16; k.off[C] = 32;

    /* 11. Tensor a listed twice (same offset, any interval). */
    Spec d = k;
    d.lt[d.nlt++] = (LT){A, 0, 2};
    refused("duplicate_lifetime", &d, FE_ERR_SHAPE);

    /* 12. A lifetime for d, which no node produces, in its own slot. */
    d = k;
    d.lt[d.nlt++] = (LT){D, 0, 2};
    d.total = 64; d.off[D] = 48;
    refused("lifetime_on_unproduced_tensor", &d, FE_ERR_SHAPE);

    /* A v1 lifetime on the graph input without a feed node to explain it. */
    d = k;
    d.lt[d.nlt++] = (LT){X, 0, 1};
    d.total = 64; d.off[X] = 48;
    refused("v1_input_lifetime_without_feed", &d, FE_ERR_SHAPE);

    /* 13. Stored intervals far past the node count are ignored (never used
     * as an index), the true ones checked: this plan is sound. */
    d = k;
    d.lt[0] = (LT){A, 1000, 1000};
    d.lt[1] = (LT){B, 0x7FFFFFFE, 0x7FFFFFFF};
    accepted("stored_first_use_past_node_count", &d, X4, e, 4);
    /* ... and an unsound one is refused whatever they say. */
    d.off[B] = 0;
    refused("stored_first_use_past_node_count_overlap", &d, FE_ERR_SHAPE);
}

static void group_io(void) {
    float e[4];
    /* 14. v2 planned input: a = x + W written over x, both live at 0. */
    const N n14[] = {N2(FE_OP_ADD, X, W, A), N1(FE_OP_NEG, A, C)};
    Spec k = spec(2, n14, 2, C);
    k.input_planned = 1;
    honest(&k);
    k.total = 32; k.off[X] = 0; k.off[A] = 0; k.off[C] = 16;
    refused("v2_input_overwritten_by_first_node", &k, FE_ERR_SHAPE);

    /* 15. v2: RELU in place over the planned input (its last reader). */
    const N n15[] = {N1(FE_OP_RELU, X, A), N2(FE_OP_ADD, A, W, C)};
    k = spec(2, n15, 2, C);
    k.input_planned = 1;
    honest(&k);
    k.total = 32; k.off[X] = 0; k.off[A] = 0; k.off[C] = 16;
    for (int i = 0; i < 4; i++) e[i] = relu(X4[i]) + W4[i];
    accepted("v2_inplace_relu_over_input", &k, X4, e, 4);
    /* ... but not when the input is read again (c = a + x). */
    const N n15b[] = {N1(FE_OP_RELU, X, A), N2(FE_OP_ADD, A, X, C)};
    k = spec(2, n15b, 2, C);
    k.input_planned = 1;
    honest(&k);
    k.total = 32; k.off[X] = 0; k.off[A] = 0; k.off[C] = 16;
    refused("v2_inplace_relu_over_input_read_later", &k, FE_ERR_SHAPE);

    /* 16. The graph output c, produced at step 0, overwritten by b at
     * step 1 before it is copied out. */
    const N n16[] = {N1(FE_OP_RELU, X, C), N1(FE_OP_NEG, X, B)};
    k = spec(1, n16, 2, C);
    honest(&k);
    k.total = 16; k.off[C] = 0; k.off[B] = 0;
    refused("output_overwritten_by_later_node", &k, FE_ERR_SHAPE);
    k.total = 32; k.off[B] = 16;
    for (int i = 0; i < 4; i++) e[i] = relu(X4[i]);
    accepted("output_early_separate_slot", &k, X4, e, 4);

    /* 17. D5: the last node runs RELU in place over the graph output. Its
     * interval reaches that node, so it looks like the last reader. */
    const N n17[] = {N2(FE_OP_ADD, X, W, C), N1(FE_OP_RELU, C, B)};
    k = spec(1, n17, 2, C);
    honest(&k);
    k.total = 16; k.off[C] = 0; k.off[B] = 0;
    refused("final_relu_inplace_over_output", &k, FE_ERR_SHAPE);
    k.total = 32; k.off[B] = 16;
    for (int i = 0; i < 4; i++) e[i] = X4[i] + W4[i];
    accepted("final_relu_separate_from_output", &k, X4, e, 4);

    /* 18. Every tensor a node produces has a lifetime. The graph output
     * without one was allocated after the data region at run time (outside
     * fe_plan_required_arena); an intermediate without one had no storage,
     * so its producer failed with FE_ERR_NULL on every run. */
    const N n18[] = {N1(FE_OP_RELU, X, C)};
    k = spec(1, n18, 1, C);
    k.total = 0; k.nlt = 0;
    refused("output_unplanned_empty_plan", &k, FE_ERR_SHAPE);
    honest(&k);
    k.total = 16; k.off[C] = 0;
    for (int i = 0; i < 4; i++) e[i] = relu(X4[i]);
    accepted("output_planned_control", &k, X4, e, 4);
    const N n18b[] = {N2(FE_OP_ADD, X, W, A), N1(FE_OP_RELU, A, C)};
    k = spec(1, n18b, 2, C);
    k.nlt = 1; k.lt[0] = (LT){A, 0, 1};
    k.total = 16; k.off[A] = 0;
    refused("output_unplanned_after_planned", &k, FE_ERR_SHAPE);
    k.nlt = 1; k.lt[0] = (LT){C, 1, 1};
    k.total = 16; k.off[A] = UNPLANNED; k.off[C] = 0;
    refused("intermediate_unplanned", &k, FE_ERR_SHAPE);
    honest(&k);
    k.total = 32; k.off[A] = 0; k.off[C] = 16;
    for (int i = 0; i < 4; i++) e[i] = relu(X4[i] + W4[i]);
    accepted("intermediate_planned_control", &k, X4, e, 4);
    /* A dead tail (a: written, never read; c is the graph output). */
    const N n18c[] = {N1(FE_OP_RELU, X, A), N1(FE_OP_NEG, X, C)};
    k = spec(1, n18c, 2, C);
    k.nlt = 1; k.lt[0] = (LT){C, 1, 1};
    k.total = 16; k.off[C] = 0;
    refused("dead_tail_unplanned", &k, FE_ERR_SHAPE);
    honest(&k);
    k.total = 32; k.off[A] = 0; k.off[C] = 16;
    for (int i = 0; i < 4; i++) e[i] = -X4[i];
    accepted("dead_tail_planned_control", &k, X4, e, 4);

    /* 19. v1 with an explicit feed: the planner gives the input a lifetime,
     * but the run binds the caller's tensor, so its slot is never used and
     * may coincide with a (here: exactly; and partly) without harm. */
    const N n19[] = {{FE_OP_INPUT, 0, {0}, X}, N1(FE_OP_RELU, X, A), N2(FE_OP_ADD, A, W, C)};
    k = spec(1, n19, 3, C);
    honest(&k);
    k.lt[k.nlt++] = (LT){X, 0, 1};
    k.total = 32; k.off[X] = 0; k.off[A] = 0; k.off[C] = 16;
    for (int i = 0; i < 4; i++) e[i] = relu(X4[i]) + W4[i];
    accepted("v1_feed_input_slot_unused", &k, X4, e, 4);
    k.off[X] = 8;
    accepted("v1_feed_input_slot_unused_partial", &k, X4, e, 4);
    /* v2 with the same feed and the input planned: the slot is live. */
    k = spec(2, n19, 3, C);
    k.input_planned = 1;
    honest(&k);
    k.total = 32; k.off[X] = 0; k.off[A] = 0; k.off[C] = 16;
    accepted("v2_feed_inplace_relu_over_input", &k, X4, e, 4);
    k.total = 48; k.off[A] = 8; k.off[C] = 32;   /* a overlaps x only */
    refused("v2_feed_input_partial_overlap", &k, FE_ERR_SHAPE);
}

static void group_workspace(void) {
    /* CONV1D x [1,1,4] * w [1,1,1] = 2 (stride 1, pad 0): an untiled
     * im2col workspace of rows (1) x cols (4) floats = 16 bytes. */
    static const float w1[1] = {2.0f};
    const T tc[6] = {{0, 3, {1, 1, 4}, NULL, 0}, {1, 3, {1, 1, 1}, w1, 0}, {0, 3, {1, 1, 4}, NULL, 0},
                     {0, 3, {1, 1, 4}, NULL, 0}, {0, 3, {1, 1, 4}, NULL, 0}, {0, 3, {1, 1, 4}, NULL, 0}};
    float e[4];

    /* 20. The workspace over the conv's own (live) input, and over its
     * output. */
    const N c1[] = {N1(FE_OP_NEG, X, A), N2(FE_OP_CONV1D, A, W, B), N1(FE_OP_RELU, B, C)};
    Spec k = spec(2, c1, 3, C);
    k.t = tc; k.input_planned = 1;
    honest(&k);
    k.total = 64; k.off[X] = 0; k.off[A] = 16; k.off[B] = 32; k.off[C] = 48;
    k.nws = 1; k.ws[0] = (WS){1, 16, 16};
    refused("workspace_over_live_input", &k, FE_ERR_SHAPE);
    k.ws[0].off = 32;
    refused("workspace_over_own_output", &k, FE_ERR_SHAPE);
    k.ws[0].off = 24;
    refused("workspace_partly_over_output", &k, FE_ERR_SHAPE);

    /* 21. The workspace on x's bytes: x's last reader is step 0. */
    k.ws[0].off = 0;
    for (int i = 0; i < 4; i++) e[i] = relu(-2.0f * X4[i]);
    accepted("workspace_over_dead_tensor", &k, X4, e, 4);
    /* ... and on c's, which is produced only after the conv (step 2). */
    k.ws[0].off = 48;
    accepted("workspace_over_later_tensor", &k, X4, e, 4);

    /* 22. Two convs whose workspaces share bytes (never live together). */
    const N c2[] = {N2(FE_OP_CONV1D, X, W, A), N2(FE_OP_CONV1D, A, W, C)};
    k = spec(2, c2, 2, C);
    k.t = tc; k.input_planned = 1;
    honest(&k);
    k.total = 64; k.off[X] = 0; k.off[A] = 16; k.off[C] = 32;
    k.nws = 2; k.ws[0] = (WS){0, 48, 16}; k.ws[1] = (WS){1, 48, 16};
    for (int i = 0; i < 4; i++) e[i] = 4.0f * X4[i];
    accepted("workspaces_of_two_nodes_share", &k, X4, e, 4);
    /* The second workspace on the first conv's input, dead by then. */
    k.ws[1].off = 0;
    accepted("workspace_over_input_dead_at_its_node", &k, X4, e, 4);
    /* The first workspace on the planned input it reads. */
    k.ws[0].off = 0; k.ws[1].off = 48;
    refused("workspace_over_planned_input_it_reads", &k, FE_ERR_SHAPE);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);   /* a sanitizer abort keeps every earlier line */
    const char *only = argc > 1 ? argv[1] : NULL;
    struct { const char *name; void (*fn)(void); } groups[] = {
        {"overlap", group_overlap}, {"inplace", group_inplace}, {"bounds", group_bounds},
        {"meta", group_meta}, {"io", group_io}, {"workspace", group_workspace},
    };
    int ran = 0;
    for (size_t i = 0; i < sizeof groups / sizeof *groups; i++) {
        if (only && strcmp(only, groups[i].name) != 0) continue;
        printf("[%s]\n", groups[i].name);
        groups[i].fn();
        ran++;
    }
    if (!ran) { printf("unknown group '%s'\n", only); return 2; }
    if (g_fail) { printf("FAIL test_femd_plan_lifetimes: %d of %d cases\n", g_fail, g_cases); return 1; }
    printf("PASS test_femd_plan_lifetimes (%d cases)\n", g_cases);
    return 0;
}
