// tests/test_planner.c
#include <stdio.h>
#include <assert.h>
#include <stdlib.h>
#include "../core/tensor.h"
#include "../graph/graph.h"
#include "../planner/memory_planner.h"
#include "../core/allocator.h"


/*
 * Test graph: linear chain
 *
 *   input[1,4] -> MatMul -> Add -> Relu -> Softmax -> output[1,3]
 *
 * Tensors h0, h1, h2 are intermediate activations.
 * h0 and h2 lifetimes don't overlap — planner should reuse h0's buffer.
 */
static void test_linear_chain_reuse(void) {
    FeGraph g;
    fe_graph_init(&g);

    int s4[]  = {1, 4};
    int s48[] = {4, 8};
    int s8[]  = {8};
    int s18[] = {1, 8};
    int s83[] = {8, 3};
    int s3[]  = {3};
    int s13[] = {1, 3};

    int t_in  = fe_graph_add_tensor(&g, "input",  DTYPE_FLOAT32, 2, s4,  0);
    int t_w0  = fe_graph_add_tensor(&g, "w0",     DTYPE_FLOAT32, 2, s48, 1);
    int t_b0  = fe_graph_add_tensor(&g, "b0",     DTYPE_FLOAT32, 1, s8,  1);
    int t_h0  = fe_graph_add_tensor(&g, "h0",     DTYPE_FLOAT32, 2, s18, 0);
    int t_h1  = fe_graph_add_tensor(&g, "h1",     DTYPE_FLOAT32, 2, s18, 0);
    int t_w1  = fe_graph_add_tensor(&g, "w1",     DTYPE_FLOAT32, 2, s83, 1);
    int t_b1  = fe_graph_add_tensor(&g, "b1",     DTYPE_FLOAT32, 1, s3,  1);
    int t_h2  = fe_graph_add_tensor(&g, "h2",     DTYPE_FLOAT32, 2, s13, 0);
    int t_out = fe_graph_add_tensor(&g, "output", DTYPE_FLOAT32, 2, s13, 0);

    int lin0_in[]  = {t_in, t_w0, t_b0}; int lin0_out[] = {t_h0};
    int relu_in[]  = {t_h0};              int relu_out[] = {t_h1};
    int lin1_in[]  = {t_h1, t_w1, t_b1}; int lin1_out[] = {t_h2};
    int soft_in[]  = {t_h2};              int soft_out[] = {t_out};

    fe_graph_add_node(&g, "input",   FE_OP_INPUT,   NULL,     0, &t_in, 1);
    fe_graph_add_node(&g, "linear0", FE_OP_LINEAR,  lin0_in,  3, lin0_out, 1);
    fe_graph_add_node(&g, "relu0",   FE_OP_RELU,    relu_in,  1, relu_out, 1);
    fe_graph_add_node(&g, "linear1", FE_OP_LINEAR,  lin1_in,  3, lin1_out, 1);
    fe_graph_add_node(&g, "softmax", FE_OP_SOFTMAX, soft_in,  1, soft_out, 1);
    fe_graph_add_node(&g, "output",  FE_OP_OUTPUT,  &t_out,   1, NULL,     0);

    assert(fe_graph_topo_sort(&g) == FE_OK);

    FePlan plan;
    assert(fe_plan_memory(&g, &plan) == FE_OK);

    fe_plan_print(&g, &plan);

    /*
     * h0 is [1,8] = 32 bytes. last_use = step 1 (relu consumes it).
     * h2 is [1,3] = 12 bytes. first_use = step 3.
     * h2 fits in h0's slot — planner must reuse it.
     *
     * Verify: planned total < naive total (reuse happened).
     */
    size_t naive = 0;
    for (int i = 0; i < plan.n_lifetimes; i++) {
        size_t s = (size_t)plan.lifetimes[i].size_bytes;
        naive += (s + 63) & ~(size_t)63;
    }
    assert(plan.total_activation_bytes < naive);
    printf("PASS test_linear_chain_reuse (saved %zu bytes)\n",
           naive - plan.total_activation_bytes);
}
static void test_plan_apply(void) {
    FeGraph g;
    fe_graph_init(&g);

    int s4[]  = {1, 4};
    int s18[] = {1, 8};
    int s48[] = {4, 8};
    int s8[]  = {8};

    int t_in = fe_graph_add_tensor(&g, "input",  DTYPE_FLOAT32, 2, s4,  0);
    int t_w  = fe_graph_add_tensor(&g, "weight", DTYPE_FLOAT32, 2, s48, 1);
    int t_b  = fe_graph_add_tensor(&g, "bias",   DTYPE_FLOAT32, 1, s8,  1);
    int t_h  = fe_graph_add_tensor(&g, "h",      DTYPE_FLOAT32, 2, s18, 0);

    int lin_in[]  = {t_in, t_w, t_b};
    int lin_out[] = {t_h};
    fe_graph_add_node(&g, "input",  FE_OP_INPUT,  NULL,    0, &t_in, 1);
    fe_graph_add_node(&g, "linear", FE_OP_LINEAR, lin_in,  3, lin_out, 1);
    fe_graph_add_node(&g, "output", FE_OP_OUTPUT, &t_h,    1, NULL,    0);

    fe_graph_topo_sort(&g);

    FePlan plan;
    fe_plan_memory(&g, &plan);

    /* Arena for tensor metadata — no heap allocation */
    static unsigned char meta_buf[4096] __attribute__((aligned(64)));
    FeArena meta_arena;
    fe_arena_init(&meta_arena, meta_buf, sizeof(meta_buf));

    /* Activation buffer — static, no malloc */
    static unsigned char act_buf[4096] __attribute__((aligned(64)));

    assert(fe_plan_apply(&g, &plan, act_buf, sizeof(act_buf), &meta_arena)
           == FE_OK);

    char *buf_start = (char *)act_buf;
    char *buf_end   = buf_start + plan.total_activation_bytes + 64;
    char *tptr      = (char *)g.tensors[t_h].tensor->data;
    assert(g.tensors[t_h].tensor != NULL);
    assert(tptr >= buf_start);
    assert(tptr <  buf_end);

    printf("PASS test_plan_apply\n");
}

/*
 * Planner data offsets and arena allocations must be 64-byte aligned —
 * SIMD kernels (fe_matmul_avx2, fe_relu_avx2) load/store 32-byte (8x4B)
 * vectors and misaligned stores are a correctness/perf hazard.
 */
static void test_alignment(void) {
    FeGraph g;
    fe_graph_init(&g);

    /* Chain of several tensors so offsets vary. */
    int s4[]  = {1, 7};                /* odd sizes -> alignment still held */
    int s78[] = {7, 9};
    int s9[]  = {9};
    int t_in = fe_graph_add_tensor(&g, "input",  DTYPE_FLOAT32, 2, s4,  0);
    int t_w  = fe_graph_add_tensor(&g, "w",      DTYPE_FLOAT32, 2, s78, 1);
    int t_b  = fe_graph_add_tensor(&g, "b",      DTYPE_FLOAT32, 1, s9,  1);
    int t_h  = fe_graph_add_tensor(&g, "h",      DTYPE_FLOAT32, 2, s4,  0);
    int t_h2 = fe_graph_add_tensor(&g, "h2",     DTYPE_FLOAT32, 2, s4,  0);

    int lin_in[] = {t_in, t_w, t_b}; int lin_out[] = {t_h};
    int relu_in[] = {t_h};            int relu_out[] = {t_h2};
    fe_graph_add_node(&g, "input",  FE_OP_INPUT,  NULL,    0, &t_in, 1);
    fe_graph_add_node(&g, "linear", FE_OP_LINEAR, lin_in,  3, lin_out, 1);
    fe_graph_add_node(&g, "relu",   FE_OP_RELU,   relu_in, 1, relu_out, 1);

    assert(fe_graph_topo_sort(&g) == FE_OK);

    FePlan plan;
    assert(fe_plan_memory(&g, &plan) == FE_OK);
    assert(plan.total_activation_bytes % 64 == 0);

    static unsigned char meta_buf[4096] __attribute__((aligned(64)));
    FeArena meta_arena;
    fe_arena_init(&meta_arena, meta_buf, sizeof(meta_buf));
    static unsigned char act_buf[4096] __attribute__((aligned(64)));

    assert(fe_plan_apply(&g, &plan, act_buf, sizeof(act_buf), &meta_arena)
           == FE_OK);

    /* Every assigned data pointer must be 64-byte aligned. */
    for (int i = 0; i < plan.n_lifetimes; i++) {
        int tidx = plan.lifetimes[i].tensor_idx;
        uintptr_t ptr = (uintptr_t)g.tensors[tidx].tensor->data;
        assert(ptr % 64 == 0);
    }

    /* Arena allocations honour their requested alignment. */
    void *p16  = fe_arena_alloc(&meta_arena, 16, 64);
    void *p1   = fe_arena_alloc(&meta_arena, 1,  4);
    assert((uintptr_t)p16 % 64 == 0);
    assert((uintptr_t)p1  % 4  == 0);

    printf("PASS test_alignment\n");
}
/* The planner indexes its tables (offsets, lifetimes) by tensor index, so
 * the allocation ceiling must be at least the registry ceiling. Enforced at
 * compile time by a _Static_assert in memory_planner.h (and at configure
 * time by CMake); this test pins the invariant at runtime too, so a regressed
 * override fails loudly in CI rather than silently writing tables OOB. */
static void test_alloc_ceiling_invariants(void) {
    assert(FE_MAX_ALLOCS >= FE_MAX_TENSORS);

    FeGraph g;
    fe_graph_init(&g);
    int s[] = {1, 4};
    int t_in  = fe_graph_add_tensor(&g, "in",  DTYPE_FLOAT32, 2, s, 0);
    int t_w   = fe_graph_add_tensor(&g, "w",   DTYPE_FLOAT32, 2, s, 1);
    int t_out = fe_graph_add_tensor(&g, "out", DTYPE_FLOAT32, 2, s, 0);
    int mm_in[] = {t_in, t_w};
    fe_graph_add_node(&g, "input",  FE_OP_INPUT,  NULL,    0, &t_in, 1);
    fe_graph_add_node(&g, "mm",     FE_OP_MATMUL, mm_in,   2, &t_out, 1);
    fe_graph_add_node(&g, "output", FE_OP_OUTPUT, &t_out,  1, NULL,   0);
    assert(fe_graph_topo_sort(&g) == FE_OK);

    FePlan plan;
    assert(fe_plan_memory(&g, &plan) == FE_OK);
    assert(plan.n_lifetimes <= FE_MAX_ALLOCS);
    assert(plan.n_lifetimes <= FE_MAX_TENSORS);
    printf("PASS test_alloc_ceiling_invariants (allocs=%d >= tensors=%d)\n",
           (int)FE_MAX_ALLOCS, (int)FE_MAX_TENSORS);
}
/* ------------------------------------------------------------------------
 * F-07: fe_plan_apply bounds and failure atomicity.
 *
 * A hand-built plan is what fe_model_load hands fe_plan_apply from a FEMD
 * file, so nothing in it is trusted. The activation buffer sits between two
 * guard regions; every failure is checked to leave the graph, the arena
 * and every byte of the buffer as they were.
 * ------------------------------------------------------------------------ */

#include <string.h>
#include <stdint.h>

#define AG     256                      /* guard bytes each side */
#define ACAP   4096
static unsigned char g_act[AG + 64 + ACAP + AG] __attribute__((aligned(64)));
static unsigned char g_act_snap[sizeof g_act];
static FeGraph g_ag, g_ag_snap;
static FePlan  g_ap;

#define HDR (sizeof(FeTensor))          /* a multiple of _Alignof(FeTensor) */

/* Two float32 [4] activations (16 bytes each), one RELU between them, and
 * a plan putting them at offsets 0 and 16 of a 32-byte data region. */
static void apply_setup(void) {
    fe_graph_init(&g_ag);
    g_ag.n_tensors = 2;
    for (int i = 0; i < 2; i++) {
        g_ag.tensors[i].dtype = DTYPE_FLOAT32;
        g_ag.tensors[i].ndim = 1;
        g_ag.tensors[i].shape[0] = 4;
    }
    g_ag.n_nodes = 1;
    g_ag.nodes[0].op = FE_OP_RELU;
    memset(&g_ap, 0, sizeof g_ap);
    g_ap.total_activation_bytes = 32;
    g_ap.n_lifetimes = 2;
    for (int i = 0; i < 2; i++) {
        g_ap.lifetimes[i].tensor_idx = i;
        g_ap.lifetimes[i].size_bytes = 16;
        g_ap.offsets[i] = (size_t)i * 16;
    }
}

/* Guarded activation arena of `cap` bytes, `skew` bytes past 64. */
static unsigned char *apply_arena(FeArena *a, size_t skew, size_t cap) {
    assert(skew < 64 && cap <= ACAP);
    memset(g_act, 0xA5, sizeof g_act);
    unsigned char *base = g_act + AG + skew;
    assert(fe_arena_init(a, base, cap) == FE_OK);
    return base;
}

static void apply_snapshot(void) {
    memcpy(g_act_snap, g_act, sizeof g_act);
    memcpy(&g_ag_snap, &g_ag, sizeof g_ag);
}

/* Apply failed with `want` and changed nothing at all. */
static void apply_fails(FeArena *a, size_t cap, FeStatus want) {
    const size_t off = a->offset, peak = a->peak;
    apply_snapshot();
    FeStatus s = fe_plan_apply(&g_ag, &g_ap, a->base, cap, a);
    if (s != want) printf("  apply returned %d, wanted %d\n", s, want);
    assert(s == want);
    assert(a->offset == off && a->peak == peak);
    assert(memcmp(&g_ag, &g_ag_snap, sizeof g_ag) == 0);
    assert(memcmp(g_act, g_act_snap, sizeof g_act) == 0);
}

static void check_act_guards(const FeArena *a) {
    for (unsigned char *p = g_act; p < a->base; p++) assert(*p == 0xA5);
    for (unsigned char *p = a->base + a->size; p < g_act + sizeof g_act; p++)
        assert(*p == 0xA5);
}

static void test_plan_apply_capacity(void) {
    FeArena a;
    const size_t exact = 32 + 2 * HDR;

    /* Exact fit: data region, then both headers. */
    apply_setup();
    unsigned char *base = apply_arena(&a, 0, exact);
    assert(fe_plan_apply(&g_ag, &g_ap, base, exact, &a) == FE_OK);
    assert(a.offset == exact);
    assert(g_ag.tensors[0].tensor->data == base);
    assert(g_ag.tensors[1].tensor->data == base + 16);
    assert(g_ag.tensors[1].tensor->nbytes == 16);
    assert((unsigned char *)g_ag.tensors[0].tensor >= base + 32);
    memset(g_ag.tensors[0].tensor->data, 0x11, 32);   /* both slots */
    check_act_guards(&a);

    /* One byte short. */
    apply_setup();
    apply_arena(&a, 0, exact - 1);
    apply_fails(&a, exact - 1, FE_ERR_NOMEM);

    /* data_bytes + meta_bytes wraps to a small value: still refused. */
    apply_setup();
    g_ap.total_activation_bytes = SIZE_MAX - HDR + 1;
    g_ap.offsets[1] = 0;
    apply_arena(&a, 0, ACAP);
    apply_fails(&a, ACAP, FE_ERR_NOMEM);
    /* total SIZE_MAX on a misaligned base: the old sum wrapped and the
     * pre-F-06 allocator's reservation wrapped with the padding, so apply
     * succeeded with the headers placed inside the data region. */
    g_ap.total_activation_bytes = SIZE_MAX;
    apply_arena(&a, 8, ACAP);
    apply_fails(&a, ACAP, FE_ERR_NOMEM);
    /* Each term alone over capacity. */
    g_ap.total_activation_bytes = ACAP + 1;
    apply_fails(&a, ACAP, FE_ERR_NOMEM);
    g_ap.total_activation_bytes = 32;
    g_ap.n_lifetimes = 2;
    apply_arena(&a, 0, 32 + HDR);         /* data fits, two headers do not */
    apply_fails(&a, 32 + HDR, FE_ERR_NOMEM);

    /*
     * The budget fits but alignment padding does not: a base 8 bytes past
     * 64 pads the reservation by 56, so the second header no longer fits.
     * This used to fail half-way, with the arena advanced and tensor 0
     * already bound; now nothing is touched.
     */
    apply_setup();
    apply_arena(&a, 8, exact + 8);
    apply_fails(&a, exact + 8, FE_ERR_NOMEM);
    /* With room for the padding it succeeds, data still at the buffer base. */
    apply_setup();
    base = apply_arena(&a, 8, exact + 56);
    assert(fe_plan_apply(&g_ag, &g_ap, base, exact + 56, &a) == FE_OK);
    assert(g_ag.tensors[0].tensor->data == base);
    check_act_guards(&a);

    /* A tensor listed twice gets one header, so one header's room is enough. */
    apply_setup();
    g_ap.lifetimes[1].tensor_idx = 0;
    g_ap.offsets[0] = 16;
    base = apply_arena(&a, 0, 32 + HDR);
    g_ap.n_lifetimes = 2;
    assert(fe_plan_apply(&g_ag, &g_ap, base, 2 * HDR + 32, &a) == FE_OK);
    assert(a.offset == 32 + HDR && g_ag.tensors[0].tensor->data == base + 16);
    printf("PASS test_plan_apply_capacity\n");
}

static void test_plan_apply_ranges(void) {
    FeArena a;
    const size_t cap = 32 + 2 * HDR;

    /* Length equal to the remaining capacity is fine ... */
    apply_setup();
    unsigned char *base = apply_arena(&a, 0, cap);
    g_ap.offsets[1] = 16;
    assert(fe_plan_apply(&g_ag, &g_ap, base, cap, &a) == FE_OK);

    /* ... and every range below is refused with nothing changed. */
    const size_t bad_off[] = {17, 32, 33, SIZE_MAX - 7, SIZE_MAX, SIZE_MAX / 2};
    for (size_t i = 0; i < sizeof bad_off / sizeof bad_off[0]; i++) {
        apply_setup();
        apply_arena(&a, 0, cap);
        g_ap.offsets[1] = bad_off[i];
        apply_fails(&a, cap, FE_ERR_BOUNDS);
    }

    /* size_bytes must be exactly the shape's bytes. */
    const int bad_size[] = {0, 4, 15, 17, 20, -1, -16, INT32_MAX};
    for (size_t i = 0; i < sizeof bad_size / sizeof bad_size[0]; i++) {
        apply_setup();
        apply_arena(&a, 0, cap);
        g_ap.lifetimes[1].size_bytes = bad_size[i];
        apply_fails(&a, cap, FE_ERR_SHAPE);
    }

    /* Invalid tensors: ndim 0 (strides[-1]), rank too high, a negative
     * extent, a weight. */
    apply_setup(); apply_arena(&a, 0, cap);
    g_ag.tensors[1].ndim = 0;
    apply_fails(&a, cap, FE_ERR_SHAPE);
    apply_setup(); apply_arena(&a, 0, cap);
    g_ag.tensors[1].ndim = FERRITE_MAX_DIMS + 1;
    apply_fails(&a, cap, FE_ERR_SHAPE);
    apply_setup(); apply_arena(&a, 0, cap);
    g_ag.tensors[1].shape[0] = -4;
    apply_fails(&a, cap, FE_ERR_SHAPE);
    apply_setup(); apply_arena(&a, 0, cap);
    g_ag.tensors[1].is_weight = 1;
    apply_fails(&a, cap, FE_ERR_SHAPE);

    /* Tensor index and lifetime count out of range. */
    const int bad_tidx[] = {-1, 2, FE_MAX_TENSORS, INT32_MAX};
    for (size_t i = 0; i < sizeof bad_tidx / sizeof bad_tidx[0]; i++) {
        apply_setup(); apply_arena(&a, 0, cap);
        g_ap.lifetimes[1].tensor_idx = bad_tidx[i];
        apply_fails(&a, cap, FE_ERR_BOUNDS);
    }
    apply_setup(); apply_arena(&a, 0, cap);
    g_ap.n_lifetimes = -1;
    apply_fails(&a, cap, FE_ERR_BOUNDS);
    g_ap.n_lifetimes = FE_MAX_ALLOCS + 1;
    apply_fails(&a, cap, FE_ERR_BOUNDS);

    /* A failure late in the list leaves an earlier, already bound tensor
     * exactly as it was (apply used to overwrite it first). */
    static FeTensor bound;
    memset(&bound, 0x3C, sizeof bound);
    apply_setup(); apply_arena(&a, 0, cap);
    g_ag.tensors[0].tensor = &bound;
    g_ap.offsets[1] = 32;
    apply_fails(&a, cap, FE_ERR_BOUNDS);
    for (size_t i = 0; i < sizeof bound; i++) assert(((unsigned char *)&bound)[i] == 0x3C);

    /* After all the failures, a valid apply on the same arena works. */
    apply_setup();
    assert(fe_plan_apply(&g_ag, &g_ap, a.base, cap, &a) == FE_OK);
    assert(g_ag.tensors[1].tensor->data == a.base + 16);
    check_act_guards(&a);
    printf("PASS test_plan_apply_ranges\n");
}

/*
 * activation_buf and metadata_arena may be separate buffers. The data
 * region must then fit buf_size itself -- the arena having room proves
 * nothing about activation_buf -- and, as before, buf_size must also cover
 * the metadata.
 */
static void test_plan_apply_separate_arena(void) {
    static unsigned char meta[4096] __attribute__((aligned(64)));
    static unsigned char meta_snap[sizeof meta];
    FeArena a, ma;
    const size_t need = 32 + 2 * HDR;
    const size_t caps[] = {16, 31, 32, 32 + HDR, need - 1};
    for (size_t i = 0; i < sizeof caps / sizeof caps[0]; i++) {
        apply_setup();
        unsigned char *base = apply_arena(&a, 0, ACAP);
        fe_arena_init(&ma, meta, sizeof meta);
        memset(meta, 0x77, sizeof meta);
        memcpy(meta_snap, meta, sizeof meta);
        apply_snapshot();
        assert(fe_plan_apply(&g_ag, &g_ap, base, caps[i], &ma) == FE_ERR_NOMEM);
        assert(ma.offset == 0 && ma.peak == 0);
        assert(memcmp(&g_ag, &g_ag_snap, sizeof g_ag) == 0);
        assert(memcmp(meta, meta_snap, sizeof meta) == 0);
        assert(memcmp(g_act, g_act_snap, sizeof g_act) == 0);
    }
    apply_setup();
    unsigned char *base = apply_arena(&a, 0, ACAP);
    fe_arena_init(&ma, meta, sizeof meta);
    assert(fe_plan_apply(&g_ag, &g_ap, base, need, &ma) == FE_OK);
    assert(g_ag.tensors[0].tensor->data == base);
    assert(g_ag.tensors[1].tensor->data == base + 16);
    assert((unsigned char *)g_ag.tensors[0].tensor >= meta + 32);
    assert(ma.offset == need);
    printf("PASS test_plan_apply_separate_arena\n");
}

/*
 * Rehearsal/commit equivalence (F-07 follow-up). The committed arena state
 * and header addresses must be exactly what the allocation sequence implies
 * -- the data region at FERRITE_PLANNER_ALIGN, then one header per tensor at
 * its first listing, in lifetime order -- recomputed here independently
 * with fe_arena_alloc on a copy of the arena. Three tensors are listed out
 * of index order with one listed twice, from metadata arenas at several
 * starting offsets and bases, so a commit that pads, orders or deduplicates
 * differently from the rehearsal lands somewhere else.
 */
static void layout_setup(void) {
    apply_setup();
    g_ag.n_tensors = 3;
    g_ag.tensors[2].dtype = DTYPE_FLOAT32;
    g_ag.tensors[2].ndim = 1;
    g_ag.tensors[2].shape[0] = 4;
    g_ap.total_activation_bytes = 48;
    g_ap.n_lifetimes = 4;
    const int order[4] = {2, 0, 2, 1};
    for (int i = 0; i < 4; i++) {
        g_ap.lifetimes[i].tensor_idx = order[i];
        g_ap.lifetimes[i].size_bytes = 16;
    }
    for (int t = 0; t < 3; t++) g_ap.offsets[t] = (size_t)t * 16;
}

static void layout_check(FeArena *ma, unsigned char *base, size_t cap) {
    FeArena want = *ma;
    assert(fe_arena_alloc(&want, 48, FERRITE_PLANNER_ALIGN));
    FeTensor *h2 = fe_arena_alloc(&want, HDR, _Alignof(FeTensor));
    FeTensor *h0 = fe_arena_alloc(&want, HDR, _Alignof(FeTensor));
    FeTensor *h1 = fe_arena_alloc(&want, HDR, _Alignof(FeTensor));
    assert(h0 && h1 && h2);
    assert(fe_plan_apply(&g_ag, &g_ap, base, cap, ma) == FE_OK);
    assert(ma->offset == want.offset && ma->peak == want.peak);
    assert(g_ag.tensors[0].tensor == h0);
    assert(g_ag.tensors[1].tensor == h1);
    assert(g_ag.tensors[2].tensor == h2);
    for (int t = 0; t < 3; t++) {
        assert(g_ag.tensors[t].tensor->data == base + 16 * t);
        assert(g_ag.tensors[t].tensor->nbytes == 16);
    }
}

static void test_plan_apply_layout(void) {
    static unsigned char meta[4096] __attribute__((aligned(64)));
    FeArena a, ma;
    /* A separate metadata arena, already holding `used` bytes. */
    const size_t used[] = {0, 1, 8, 16, 40, 63, 64, 65};
    for (size_t i = 0; i < sizeof used / sizeof used[0]; i++) {
        layout_setup();
        unsigned char *base = apply_arena(&a, 0, ACAP);
        fe_arena_init(&ma, meta, sizeof meta);
        if (used[i]) assert(fe_arena_alloc(&ma, used[i], 1));
        layout_check(&ma, base, ACAP);
    }
    /* A tensor that already has a header (the caller's) gets no new one and
     * keeps its own: only tensors 2 and 1 take arena headers, in that
     * order. */
    for (size_t i = 0; i < sizeof used / sizeof used[0]; i++) {
        static FeTensor own;
        memset(&own, 0, sizeof own);
        layout_setup();
        g_ag.tensors[0].tensor = &own;
        unsigned char *base = apply_arena(&a, 0, ACAP);
        fe_arena_init(&ma, meta, sizeof meta);
        if (used[i]) assert(fe_arena_alloc(&ma, used[i], 1));
        FeArena want = ma;
        assert(fe_arena_alloc(&want, 48, FERRITE_PLANNER_ALIGN));
        FeTensor *h2 = fe_arena_alloc(&want, HDR, _Alignof(FeTensor));
        FeTensor *h1 = fe_arena_alloc(&want, HDR, _Alignof(FeTensor));
        assert(fe_plan_apply(&g_ag, &g_ap, base, ACAP, &ma) == FE_OK);
        assert(ma.offset == want.offset && ma.peak == want.peak);
        assert(g_ag.tensors[0].tensor == &own && own.data == base && own.nbytes == 16);
        assert(g_ag.tensors[1].tensor == h1 && g_ag.tensors[2].tensor == h2);
    }
    /* The activation buffer as its own metadata arena, on bases 0..56
     * bytes past a 64-byte boundary (the reservation pads by the rest). */
    for (size_t skew = 0; skew < 64; skew += 8) {
        layout_setup();
        unsigned char *base = apply_arena(&a, skew, ACAP - 64);
        layout_check(&a, base, ACAP - 64);
        check_act_guards(&a);
    }
    printf("PASS test_plan_apply_layout\n");
}

/* A workspace outside the data region is left NULL, including one whose
 * offset + size wraps (it used to point before the buffer). */
static void test_plan_apply_workspace(void) {
    FeArena a;
    const size_t cap = 32 + 2 * HDR;
    struct { size_t off, bytes; int ok; } ws[] = {
        {0, 32, 1}, {16, 16, 1}, {28, 4, 1}, {28, 1, 1},
        {17, 16, 0}, {32, 1, 0}, {0, 33, 0},
        /* in range but not a multiple of 4: unusable as a float array */
        {31, 1, 0}, {1, 16, 0}, {2, 16, 0}, {30, 2, 0},
        {SIZE_MAX - 7, 16, 0}, {SIZE_MAX, 1, 0}, {8, SIZE_MAX, 0},
    };
    for (size_t i = 0; i < sizeof ws / sizeof ws[0]; i++) {
        apply_setup();
        unsigned char *base = apply_arena(&a, 0, cap);
        g_ap.ws_offset[0] = ws[i].off;
        g_ap.ws_bytes[0]  = ws[i].bytes;
        g_ap.ws_tile[0]   = 3;
        assert(fe_plan_apply(&g_ag, &g_ap, base, cap, &a) == FE_OK);
        if (ws[i].ok) {
            assert((unsigned char *)g_ag.nodes[0].ws == base + ws[i].off);
            assert(g_ag.nodes[0].ws_bytes == ws[i].bytes && g_ag.nodes[0].ws_tile == 3);
        } else {
            assert(g_ag.nodes[0].ws == NULL && g_ag.nodes[0].ws_bytes == 0);
        }
    }
    printf("PASS test_plan_apply_workspace\n");
}

/* ------------------------------------------------------------------------
 * F-07C: workspace arithmetic, planned-offset alignment, header alignment.
 * ------------------------------------------------------------------------ */

/* A one-node conv graph in g_ag: t0 input, t1 weight, t2 output. Only the
 * shapes fe_node_workspace_bytes reads are filled in. rank 3 is CONV1D
 * (weight [c_out, c_in, kh], out [1, c_out, oh]); rank 4 is CONV2D
 * (weight [c_out, c_in, kh, kw], out [1, c_out, oh, ow]). */
static size_t ws_query(int rank, int c_out, int c_in, int kh, int kw,
                       int oh, int ow, int tile, int *eff) {
    fe_graph_init(&g_ag);
    g_ag.n_tensors = 3;
    g_ag.n_nodes = 1;
    FeTensorEntry *w = &g_ag.tensors[1], *o = &g_ag.tensors[2];
    w->dtype = o->dtype = DTYPE_FLOAT32;
    w->ndim = o->ndim = rank;
    w->shape[0] = c_out; w->shape[1] = c_in; w->shape[2] = kh;
    o->shape[0] = 1;     o->shape[1] = c_out; o->shape[2] = oh;
    if (rank == 4) { w->shape[3] = kw; o->shape[3] = ow; }
    FeNode *n = &g_ag.nodes[0];
    n->op = rank == 3 ? FE_OP_CONV1D : FE_OP_CONV2D;
    n->n_inputs = 2; n->n_outputs = 1;
    n->inputs[0] = 0; n->inputs[1] = 1; n->outputs[0] = 2;
    *eff = -1;
    return fe_node_workspace_bytes(&g_ag, n, tile, eff);
}

/*
 * fe_node_workspace_bytes against sizes worked out by hand. `bytes` is the
 * true requirement (0 when it does not fit even 64 bits); this build must
 * return it when size_t holds it and 0 otherwise -- never a wrapped value.
 */
static void test_workspace_bytes_overflow(void) {
    const int IM = INT32_MAX;
    const struct {
        const char *what;
        int rank, c_out, c_in, kh, kw, oh, ow, tile;
        uint64_t bytes;
    } c[] = {
        /* Small, untiled and tiled: 12 rows x 10 cols; tile 3 adds 2 x 3. */
        {"small",            3, 2, 3, 4, 0, 10, 0, 0, 12u * 10u * 4u},
        {"small tiled",      3, 2, 3, 4, 0, 10, 0, 3, (12u * 3u + 2u * 3u) * 4u},
        {"tile >= cols",     3, 2, 3, 4, 0, 10, 0, 10, 12u * 10u * 4u},
        /* The audit's reproducer: 32768 x 32772 floats = 2^32 + 524288 B,
         * which wrapped to 524288 on a 32-bit size_t. */
        {"reproducer 1d",    3, 1, 1, 32768, 0, 32772, 0, 0, 4295491584ull},
        {"reproducer 2d",    4, 1, 1, 32768, 1, 4, 8193, 0, 4295491584ull},
        /* The 32-bit limit, from each stage: the rows x t product ... */
        {"rows*t = 2^30-1",  3, 1, 1, 1, 0, 0x3FFFFFFF, 0, 0, 0xFFFFFFFCull},
        {"rows*t = 2^30",    3, 1, 1, 1, 0, 0x40000000, 0, 0, 0x100000000ull},
        /* ... the tiled sum rows*t + c_out*t ... */
        {"sum = 2^30-1",     3, (1 << 29) - 1, 1, 1 << 29, 0, 2, 0, 1, 0xFFFFFFFCull},
        {"sum = 2^30",       3, 1 << 29, 1, 1 << 29, 0, 2, 0, 1, 0x100000000ull},
        /* ... and conv2d's rows from three factors, cols from two. */
        {"2d rows = 2^30",   4, 1, 1, 1 << 15, 1 << 15, 1, 1, 0, 0x100000000ull},
        {"2d cols = 2^30-1", 4, 1, 1, 1, 1, 0x3FFFFFFF, 1, 0, 0xFFFFFFFCull},
        /* The 64-bit limits: the largest untiled size fits uint64 ... */
        {"max untiled",      3, 1, 1, IM, 0, IM, 0, 0, 0xFFFFFFFC00000004ull},
        /* ... the tiled maximum's byte count does not (~2^65). */
        {"x4 overflows u64", 3, IM, 1, IM, 0, IM, 0, IM - 1, 0},
        /* Shape products past int: refused, never a wrapped row count. */
        {"1d rows > INT_MAX",3, 1, 65536, 65536, 0, 4, 0, 0, 0},
        {"2d rows > INT_MAX",4, 1, 2, 1 << 15, 1 << 15, 2, 2, 0, 0},
        {"2d cols > INT_MAX",4, 1, 1, 1, 1, 65536, 65536, 0, 0},
        /* Products that wrap to a positive int (2^32 + 131073 -> 131073). */
        {"1d rows wrap to +",3, 1, 65537, 65537, 0, 4, 0, 0, 0},
        {"2d rows wrap to +",4, 1, 65537, 1, 65537, 1, 1, 0, 0},
        {"2d cols wrap to +",4, 1, 1, 1, 1, 65537, 65537, 0, 0},
        {"negative c_out",   3, -1, 1, 4, 0, 10, 0, 3, 0},
        {"negative rows",    3, 1, -1, 4, 0, 10, 0, 0, 0},
        {"two negatives",    3, 1, -2, -3, 0, 10, 0, 0, 0},  /* product +6 */
    };
    for (size_t i = 0; i < sizeof c / sizeof c[0]; i++) {
        int eff;
        size_t got = ws_query(c[i].rank, c[i].c_out, c[i].c_in, c[i].kh,
                              c[i].kw, c[i].oh, c[i].ow, c[i].tile, &eff);
        const uint64_t want = c[i].bytes;
        size_t expect = want <= (uint64_t)SIZE_MAX ? (size_t)want : 0;
        if (got != expect)
            printf("  %s: got %zu, want %zu\n", c[i].what, got, expect);
        assert(got == expect);
        assert(got ? eff > 0 : eff == 0);
    }
    printf("PASS test_workspace_bytes_overflow (size_t is %u bits)\n",
           (unsigned)(sizeof(size_t) * 8));
}

/*
 * Planned offsets must be multiples of the tensor's element size; checked
 * with everything else before anything is written. Tensor 1 is 16 bytes of
 * the given dtype in a 32-byte region.
 */
static void test_plan_apply_offset_alignment(void) {
    FeArena a;
    const size_t cap = 32 + 2 * HDR;
    const struct { FeDtype dt; int n; size_t off; int ok; } c[] = {
        {DTYPE_FLOAT32, 4, 16, 1}, {DTYPE_FLOAT32, 4, 4, 1},
        {DTYPE_FLOAT32, 4, 1, 0},  {DTYPE_FLOAT32, 4, 2, 0},
        {DTYPE_FLOAT32, 4, 3, 0},  {DTYPE_FLOAT32, 4, 15, 0},
        {DTYPE_INT8,   16, 1, 1},  {DTYPE_INT8,   16, 15, 1},
        {DTYPE_INT16,   8, 2, 1},  {DTYPE_INT16,   8, 1, 0},
        {DTYPE_FLOAT16, 8, 6, 1},  {DTYPE_FLOAT16, 8, 7, 0},
        {DTYPE_BFLOAT16,8, 3, 0},  {DTYPE_INT32,   4, 12, 1},
        {DTYPE_INT32,   4, 10, 0}, {DTYPE_FLOAT64, 2, 8, 1},
        {DTYPE_FLOAT64, 2, 4, 0},  {DTYPE_FLOAT64, 2, 12, 0},
    };
    for (size_t i = 0; i < sizeof c / sizeof c[0]; i++) {
        apply_setup();
        g_ag.tensors[1].dtype = c[i].dt;
        g_ag.tensors[1].shape[0] = c[i].n;
        g_ap.offsets[1] = c[i].off;
        unsigned char *base = apply_arena(&a, 0, cap);
        if (c[i].ok) {
            assert(fe_plan_apply(&g_ag, &g_ap, base, cap, &a) == FE_OK);
            assert(g_ag.tensors[1].tensor->data == base + c[i].off);
        } else {
            apply_fails(&a, cap, FE_ERR_BOUNDS);
        }
    }
    /* A misaligned (but in-range) tensor listed after a valid one, with a
     * caller header on the valid one: nothing bound, the header untouched. */
    static FeTensor own;
    memset(&own, 0x3C, sizeof own);
    apply_setup();
    apply_arena(&a, 0, cap);
    g_ag.tensors[0].tensor = &own;
    g_ap.offsets[1] = 13;
    apply_fails(&a, cap, FE_ERR_BOUNDS);
    for (size_t i = 0; i < sizeof own; i++) assert(((unsigned char *)&own)[i] == 0x3C);
    printf("PASS test_plan_apply_offset_alignment\n");
}

/*
 * Header alignment, asserted directly (F-07B gap): a data region that is
 * not a multiple of the header alignment -- 1 to 7 INT8 bytes -- must still
 * put the FeTensor header on an _Alignof(FeTensor) boundary, at exactly the
 * first such address past the region. Removing the alignment fails the
 * address assertions on every width, without relying on a sanitizer.
 */
static void test_plan_apply_header_alignment(void) {
    FeArena a;
    const size_t al = _Alignof(FeTensor);
    for (int n = 1; n <= 7; n++) {
        for (size_t skew = 0; skew < 64; skew += 16) {
            fe_graph_init(&g_ag);
            g_ag.n_tensors = 1;
            g_ag.tensors[0].dtype = DTYPE_INT8;
            g_ag.tensors[0].ndim = 1;
            g_ag.tensors[0].shape[0] = n;
            memset(&g_ap, 0, sizeof g_ap);
            g_ap.total_activation_bytes = (size_t)n;
            g_ap.n_lifetimes = 1;
            g_ap.lifetimes[0].size_bytes = n;
            unsigned char *base = apply_arena(&a, skew, 256);
            assert(fe_plan_apply(&g_ag, &g_ap, base, 256, &a) == FE_OK);
            const uintptr_t data_end = (uintptr_t)base +
                ((FERRITE_PLANNER_ALIGN - (uintptr_t)base % FERRITE_PLANNER_ALIGN) %
                 FERRITE_PLANNER_ALIGN) + (uintptr_t)n;
            const uintptr_t h = (uintptr_t)g_ag.tensors[0].tensor;
            assert(h % al == 0);
            assert(h == (data_end + al - 1) / al * al);
            assert(a.offset == (size_t)(h - (uintptr_t)base) + HDR);
            check_act_guards(&a);
        }
    }
    printf("PASS test_plan_apply_header_alignment (_Alignof(FeTensor) = %zu)\n", al);
}

/*
 * F-07D: alignment is checked on absolute addresses. Tensor 1 (16 bytes of
 * the given dtype) sits at offset `off` of a 32-byte region whose base is
 * `skew` bytes past a 64-byte boundary; it is accepted exactly when
 * skew + off is a multiple of its element size -- so an aligned offset on a
 * misaligned base is refused, and two misalignments that cancel are fine.
 * Tensor 0 is INT8 (any address) so it never decides the outcome, and
 * carries a caller-supplied header that must survive every refusal.
 */
static void test_plan_apply_absolute_alignment(void) {
    FeArena a;
    const size_t cap = 32 + 2 * HDR + 64;
    const struct { FeDtype dt; int n; } d[] = {
        {DTYPE_FLOAT32, 4}, {DTYPE_INT16, 8}, {DTYPE_FLOAT64, 2},
        {DTYPE_INT8, 16},   {DTYPE_FLOAT16, 8},
    };
    const size_t skews[] = {0, 1, 2, 3, 4, 6, 8, 12};
    const size_t offs[]  = {0, 1, 2, 4, 6, 8, 12, 16};
    int accepted = 0, refused = 0;
    for (size_t di = 0; di < sizeof d / sizeof d[0]; di++) {
        const size_t esz = fe_dtype_size(d[di].dt);
        for (size_t si = 0; si < sizeof skews / sizeof skews[0]; si++) {
            for (size_t oi = 0; oi < sizeof offs / sizeof offs[0]; oi++) {
                static FeTensor own;
                apply_setup();
                g_ag.tensors[0].dtype = DTYPE_INT8;
                g_ag.tensors[0].shape[0] = 16;
                g_ag.tensors[1].dtype = d[di].dt;
                g_ag.tensors[1].shape[0] = d[di].n;
                g_ap.offsets[1] = offs[oi];
                memset(&own, 0x3C, sizeof own);
                g_ag.tensors[0].tensor = &own;
                unsigned char *base = apply_arena(&a, skews[si], cap);
                if ((skews[si] + offs[oi]) % esz == 0) {
                    assert(fe_plan_apply(&g_ag, &g_ap, base, cap, &a) == FE_OK);
                    assert(g_ag.tensors[1].tensor->data == base + offs[oi]);
                    assert((uintptr_t)g_ag.tensors[1].tensor->data % esz == 0);
                    check_act_guards(&a);
                    accepted++;
                } else {
                    apply_fails(&a, cap, FE_ERR_BOUNDS);   /* arena, graph, buffer */
                    for (size_t i = 0; i < sizeof own; i++)
                        assert(((unsigned char *)&own)[i] == 0x3C);
                    refused++;
                }
            }
        }
    }
    /* Workspace: bound only where base + offset is a multiple of 4 (an
     * INT8-only plan, so the tensors accept every base). */
    int ws_bound = 0, ws_null = 0;
    for (size_t si = 0; si < sizeof skews / sizeof skews[0]; si++) {
        for (size_t off = 0; off <= 16; off++) {
            apply_setup();
            for (int t = 0; t < 2; t++) {
                g_ag.tensors[t].dtype = DTYPE_INT8;
                g_ag.tensors[t].shape[0] = 16;
            }
            g_ap.ws_offset[0] = off;
            g_ap.ws_bytes[0]  = 16;
            g_ap.ws_tile[0]   = 2;
            unsigned char *base = apply_arena(&a, skews[si], cap);
            assert(fe_plan_apply(&g_ag, &g_ap, base, cap, &a) == FE_OK);
            if ((skews[si] + off) % 4 == 0) {
                assert((unsigned char *)g_ag.nodes[0].ws == base + off);
                assert((uintptr_t)g_ag.nodes[0].ws % 4 == 0);
                ws_bound++;
            } else {
                assert(g_ag.nodes[0].ws == NULL && g_ag.nodes[0].ws_bytes == 0);
                ws_null++;
            }
        }
    }
    printf("PASS test_plan_apply_absolute_alignment (%d accepted, %d refused; "
           "workspace %d bound, %d left NULL)\n", accepted, refused, ws_bound, ws_null);
}

int main(void) {
    test_linear_chain_reuse();
    test_plan_apply();
    test_alignment();
    test_alloc_ceiling_invariants();
    test_plan_apply_capacity();
    test_plan_apply_ranges();
    test_plan_apply_separate_arena();
    test_plan_apply_workspace();
    test_plan_apply_layout();
    test_workspace_bytes_overflow();
    test_plan_apply_offset_alignment();
    test_plan_apply_header_alignment();
    test_plan_apply_absolute_alignment();
    printf("\nAll tests passed.\n");
    return 0;
}