// tests/test_plan_ws.c — F-04: reentrant planning through caller-owned
// FePlanWorkspaces.
//
// This file #includes the planner source so it can test the private sort
// directly; it is linked without the ferrite_planner library.
//
//   - golden digests: plans are byte-identical to the planner before F-04
//     (legacy entry points and the _ws entry points alike)
//   - the heapsort orders exactly as the qsort it replaced did
//   - workspaces need no initialisation: fresh, zero-filled, poisoned and
//     previously used workspaces all give identical plans
//   - buffer-set publication, isolation and failure semantics
//   - concurrent planning: different graphs, the same graph, the budget
//     path, placement, a legacy-API thread alongside, and v1

#include "../planner/memory_planner.c"

#include <stdint.h>
#include <pthread.h>

static unsigned rng;
static int rnd(int n) { rng = rng * 1103515245u + 12345u; return (int)((rng >> 16) % (unsigned)n); }

/* A byte count as size_t: 1 and *out, or 0 (and *out untouched) when this
 * target's size_t cannot represent it. F2: the test wrote (size_t)1 << 40,
 * a shift past the width of a 32-bit size_t -- undefined on i386. */
static int size_from_u64(uint64_t v, size_t *out) {
#if SIZE_MAX < UINT64_MAX
    if (v > (uint64_t)SIZE_MAX) return 0;
#endif
    *out = (size_t)v;
    return 1;
}

/* ---- graph builders (the same generators the golden digests used) ---- */

/* Random DAG of ADD (two inputs) and RELU (in-place candidate). tie: few
 * distinct sizes, so the comparator's tie-breaks decide the order. */
static void build_dag(FeGraph *g, int n_nodes, int tie) {
    fe_graph_init(g);
    int live[256], n_live = 0;
    int s0[2] = {1, tie ? 16 : 8 + rnd(512)};
    live[n_live++] = fe_graph_add_tensor(g, "x", DTYPE_FLOAT32, 2, s0, 0);
    for (int i = 0; i < n_nodes && g->n_tensors < FE_MAX_TENSORS - 1 &&
                    g->n_nodes < FE_MAX_NODES; i++) {
        char nm[32];
        snprintf(nm, sizeof nm, "t%d", i);
        int a = live[rnd(n_live)];
        int sh[2] = {1, tie ? 16 * (1 + rnd(3)) : 8 + rnd(4096)};
        if (rnd(3) == 0) {
            sh[1] = g->tensors[a].shape[1];
            int out = fe_graph_add_tensor(g, nm, DTYPE_FLOAT32, 2, sh, 0);
            fe_graph_add_node(g, nm, FE_OP_RELU, &a, 1, &out, 1);
            live[n_live++] = out;
        } else {
            int ins[2] = {a, live[rnd(n_live)]};
            int out = fe_graph_add_tensor(g, nm, DTYPE_FLOAT32, 2, sh, 0);
            fe_graph_add_node(g, nm, FE_OP_ADD, ins, 2, &out, 1);
            live[n_live++] = out;
        }
        if (n_live > 200) n_live = 200;
    }
    assert(fe_graph_topo_sort(g) == FE_OK);
}

/* A chain of CONV2D (+ optional RELU) with weight tensors: exercises
 * kernel workspace, tiling and the budget search. */
static void build_conv(FeGraph *g, int depth) {
    fe_graph_init(g);
    int C = 1 + rnd(4), Hh = 12 + rnd(28), W = 12 + rnd(28);
    int xs[4] = {1, C, Hh, W};
    int cur = fe_graph_add_tensor(g, "x", DTYPE_FLOAT32, 4, xs, 0);
    for (int i = 0; i < depth; i++) {
        int k = 1 + 2 * rnd(2), Co = 1 + rnd(8);
        if (Hh - k + 1 < 2 || W - k + 1 < 2) break;
        char wn[32], yn[32], rn[32];
        snprintf(wn, sizeof wn, "w%d", i);
        snprintf(yn, sizeof yn, "y%d", i);
        snprintf(rn, sizeof rn, "r%d", i);
        int ws[4] = {Co, C, k, k};
        int w = fe_graph_add_tensor(g, wn, DTYPE_FLOAT32, 4, ws, 1);
        int ys[4] = {1, Co, Hh - k + 1, W - k + 1};
        int y = fe_graph_add_tensor(g, yn, DTYPE_FLOAT32, 4, ys, 0);
        int ins[2] = {cur, w};
        fe_graph_add_node(g, yn, FE_OP_CONV2D, ins, 2, &y, 1);
        cur = y;
        if (rnd(2)) {
            int r = fe_graph_add_tensor(g, rn, DTYPE_FLOAT32, 4, ys, 0);
            fe_graph_add_node(g, rn, FE_OP_RELU, &cur, 1, &r, 1);
            cur = r;
        }
        C = Co; Hh -= k - 1; W -= k - 1;
    }
    assert(fe_graph_topo_sort(g) == FE_OK);
}

/* ---- golden digests --------------------------------------------------- */

/* The digests depend on FePlan's layout and the default alignment, so they
 * are only built and checked in the configuration they were recorded in
 * (see test_golden_digests). Under other ceilings the helpers below are
 * left out entirely, so -Werror builds see no unused statics. */
#if FE_MAX_ALLOCS == 1024 && FE_MAX_NODES == 512 && FE_MAX_TENSORS == 1024 && \
    FERRITE_PLANNER_ALIGN == 64 && SIZE_MAX == UINT64_MAX && \
    defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define PLAN_WS_GOLDEN 1
#else
#define PLAN_WS_GOLDEN 0
#endif

static FePlanWorkspace gws;   /* also used by the heapsort test */

#if PLAN_WS_GOLDEN
static uint64_t H;
static void mix(const void *p, size_t n) {
    const unsigned char *b = p;
    for (size_t i = 0; i < n; i++) { H ^= b[i]; H *= 1099511628211ull; }
}

static FeGraph       gg;
static FePlan        gplan;
static FePlanBuffer  gset[FE_PLAN_MAX_BUFFERS], gbuf[FE_PLAN_MAX_BUFFERS];

/* use_ws: plan through fe_plan_memory_ws / fe_plan_place_ws on gws;
 * otherwise through the legacy entry points. Both must agree with the
 * digests the planner produced before F-04. */
static FeStatus g_plan(const FePlanOptions *o, int use_ws) {
    return use_ws ? fe_plan_memory_ws(&gg, &gplan, o, &gws)
                  : fe_plan_memory_ex(&gg, &gplan, o);
}
static int g_bufs(int use_ws) {
    return use_ws ? fe_plan_workspace_buffers(&gws, gbuf, FE_PLAN_MAX_BUFFERS)
                  : fe_plan_last_buffers(gbuf, FE_PLAN_MAX_BUFFERS);
}
static void g_record(FeStatus s, int use_ws) {
    mix(&s, sizeof s);
    if (s == FE_OK || s == FE_ERR_NOMEM) {
        mix(&gplan, sizeof gplan);
        int n = g_bufs(use_ws);
        mix(&n, sizeof n);
        mix(gbuf, sizeof(FePlanBuffer) * (size_t)(n > 0 ? n : 0));
    }
}

static void golden_digests(int use_ws, uint64_t out[4]) {
    /* 1. v2 on random DAGs: 3 algorithms x plan_input x in_place x 2 aligns */
    H = 1469598103934665603ull; rng = 20261111u;
    for (int trial = 0; trial < 240; trial++) {
        build_dag(&gg, 2 + rnd(trial % 8 == 0 ? 400 : 70), trial & 1);
        for (int a = 0; a < 3; a++)
            for (int flags = 0; flags < 4; flags++)
                for (int al = 0; al < 2; al++) {
                    FePlanOptions o;
                    fe_plan_options_v1(&o);
                    o.algorithm  = (FePlanAlgo)a;
                    o.plan_input = flags & 1;
                    o.in_place   = (flags >> 1) & 1;
                    o.align      = al ? 4 : 0;
                    g_record(g_plan(&o, use_ws), use_ws);
                }
    }
    out[0] = H;

    /* 2. v2 on conv nets: workspace, explicit tiles, budget search */
    H = 1469598103934665603ull; rng = 777u;
    for (int trial = 0; trial < 120; trial++) {
        build_conv(&gg, 2 + rnd(10));
        for (int a = 0; a < 3; a++)
            for (int al = 0; al < 2; al++) {
                FePlanOptions o;
                fe_plan_options_default(&o);
                o.algorithm = (FePlanAlgo)a;
                o.align     = al ? 4 : 0;
                o.in_place  = trial & 1;
                const int tiles[4] = {0, 1, 7, 64};
                for (int t = 0; t < 4; t++) {
                    o.conv_tile = tiles[t];
                    o.budget_bytes = 0;
                    g_record(g_plan(&o, use_ws), use_ws);
                }
                o.conv_tile = 0;
                assert(g_plan(&o, use_ws) == FE_OK);
                size_t req = fe_plan_required_arena(gg.n_tensors, &gplan);
                const size_t budgets[5] = {req, req * 3 / 4, req / 2, req / 5, 1};
                for (int b = 0; b < 5; b++) {
                    o.budget_bytes = budgets[b] ? budgets[b] : 1;
                    g_record(g_plan(&o, use_ws), use_ws);
                }
            }
    }
    out[1] = H;

    /* 3. v1 entry point (no workspace) on the same kinds of graph */
    H = 1469598103934665603ull; rng = 4242u;
    for (int trial = 0; trial < 200; trial++) {
        if (trial & 1) build_conv(&gg, 2 + rnd(8));
        else build_dag(&gg, 2 + rnd(80), trial & 2);
        FeStatus s = fe_plan_memory(&gg, &gplan);
        mix(&s, sizeof s);
        mix(&gplan, sizeof gplan);
    }
    out[2] = H;

    /* 4. raw placements, including n = 0, 1, the maximum, and heavy ties */
    H = 1469598103934665603ull; rng = 99u;
    for (int trial = 0; trial < 240; trial++) {
        int n = trial < 3 ? trial
              : trial == 3 ? FE_PLAN_MAX_BUFFERS
              : 1 + rnd(trial % 10 == 0 ? FE_PLAN_MAX_BUFFERS : 220);
        for (int i = 0; i < n; i++) {
            gset[i].size   = (size_t)64 * (size_t)(1 + rnd(trial & 1 ? 3 : 64));
            gset[i].first  = rnd(n + 1);
            gset[i].last   = gset[i].first + rnd(trial & 2 ? 2 : 40);
            gset[i].offset = 0;
        }
        for (int a = 0; a < 3; a++) {
            size_t peak = use_ws ? fe_plan_place_ws(gset, n, (FePlanAlgo)a, &gws)
                                 : fe_plan_place(gset, n, (FePlanAlgo)a);
            mix(&peak, sizeof peak);
            for (int i = 0; i < n; i++) mix(&gset[i].offset, sizeof(size_t));
            int k = g_bufs(use_ws);
            mix(&k, sizeof k);
        }
    }
    out[3] = H;
}
#endif /* PLAN_WS_GOLDEN */

/* The digests depend on FePlan's layout and the default alignment, so they
 * are only checked for the configuration they were recorded in: the
 * desktop ceilings on a 64-bit little-endian host. Recorded from the
 * planner as it was before F-04 (fe_plan_memory_ex / fe_plan_place). */
static void test_golden_digests(void) {
#if PLAN_WS_GOLDEN
    static const uint64_t want[4] = {
        0x67a539eea6b80bf2ull,   /* v2, random DAGs     (5760 plans)      */
        0xaa7ff9af1075cebaull,   /* v2, conv nets       (6480 plans)      */
        0x9a58f9f00e2cfad0ull,   /* v1                  (200 plans)       */
        0x214b0d37befba376ull,   /* placement           (720 placements)  */
    };
    static const char *const what[4] = {"v2 DAG", "v2 conv", "v1", "place"};
    for (int use_ws = 0; use_ws < 2; use_ws++) {
        uint64_t got[4];
        golden_digests(use_ws, got);
        for (int i = 0; i < 4; i++) {
            if (got[i] != want[i])
                fprintf(stderr, "FAIL golden %s (%s): %016llx, want %016llx\n",
                        what[i], use_ws ? "_ws" : "legacy",
                        (unsigned long long)got[i], (unsigned long long)want[i]);
            assert(got[i] == want[i]);
        }
    }
    printf("PASS test_golden_digests (legacy and _ws match pre-F-04 plans)\n");
#else
    printf("SKIP test_golden_digests (digests recorded for the desktop "
           "configuration only)\n");
#endif
}

/* ---- the sort --------------------------------------------------------- */

/* The comparator the planner used with qsort before F-04, verbatim, on a
 * file-scope context. Single-threaded reference only. */
static const PBuf *ref_base;
static int ref_ord;
static int ref_cmp(const void *a, const void *b) {
    const PBuf *x = &ref_base[*(const int *)a];
    const PBuf *y = &ref_base[*(const int *)b];
    size_t lx = (size_t)(x->last - x->first + 1);
    size_t ly = (size_t)(y->last - y->first + 1);
    switch (ref_ord) {
    case ORD_AREA:
        if (x->size * lx != y->size * ly)
            return x->size * lx > y->size * ly ? -1 : 1;
        break;
    case ORD_LIFETIME:
        if (lx != ly) return lx > ly ? -1 : 1;
        break;
    case ORD_FIRST_USE:
        if (x->first != y->first) return x->first < y->first ? -1 : 1;
        break;
    default:
        break;
    }
    if (x->size != y->size) return x->size > y->size ? -1 : 1;
    if (x->first != y->first) return x->first < y->first ? -1 : 1;
    return *(const int *)a - *(const int *)b;
}

static void test_heapsort_matches_qsort(void) {
    static PBuf bufs[FE_PLAN_MAX_BUFFERS];
    static int  mine[FE_PLAN_MAX_BUFFERS], ref[FE_PLAN_MAX_BUFFERS];
    static unsigned char seen[FE_PLAN_MAX_BUFFERS];
    int sorts = 0;
    rng = 31337u;
    for (int trial = 0; trial < 400; trial++) {
        int n = trial < 6 ? trial                     /* 0..5: edge sizes */
              : trial == 6 ? FE_PLAN_MAX_BUFFERS
              : 1 + rnd(trial % 7 == 0 ? FE_PLAN_MAX_BUFFERS : 64);
        int tie = trial % 3;   /* 0: varied, 1: few values, 2: all equal */
        for (int i = 0; i < n; i++) {
            memset(&bufs[i], 0, sizeof bufs[i]);
            bufs[i].size  = tie == 2 ? 64 : (size_t)64 * (size_t)(1 + rnd(tie ? 2 : 1000));
            bufs[i].first = tie == 2 ? 0 : rnd(tie ? 3 : 500);
            bufs[i].last  = bufs[i].first + (tie == 2 ? 0 : rnd(tie ? 2 : 300));
        }
        for (int ord = 0; ord < N_ORD; ord++) {
            for (int i = 0; i < n; i++) mine[i] = ref[i] = i;
            gws.sort_base = bufs;
            gws.sort_ord  = ord;
            sort_order(&gws, mine, n);
            ref_base = bufs;
            ref_ord  = ord;
            qsort(ref, (size_t)n, sizeof(int), ref_cmp);
            /* a permutation of 0..n-1 ... */
            memset(seen, 0, (size_t)n);
            for (int i = 0; i < n; i++) {
                assert(mine[i] >= 0 && mine[i] < n && !seen[mine[i]]);
                seen[mine[i]] = 1;
            }
            /* ... strictly ordered (the order is total) ... */
            for (int i = 0; i + 1 < n; i++)
                assert(cmp_order(&gws, mine[i], mine[i + 1]) < 0);
            /* ... and exactly the order qsort gave. */
            assert(n == 0 || memcmp(mine, ref, sizeof(int) * (size_t)n) == 0);
            sorts++;
        }
    }
    printf("PASS test_heapsort_matches_qsort (%d sorts, n up to %d, ties)\n",
           sorts, FE_PLAN_MAX_BUFFERS);
}

/* ---- workspace contract ----------------------------------------------- */

static FeGraph ga, gb, gc;
static FePlan  pa_ref, pb_ref, pc_ref, ptmp;
static FePlanBuffer ba_ref[FE_PLAN_MAX_BUFFERS], bb_ref[FE_PLAN_MAX_BUFFERS],
                    bc_ref[FE_PLAN_MAX_BUFFERS], btmp[FE_PLAN_MAX_BUFFERS];
static int na_ref, nb_ref, nc_ref;
static FePlanOptions opt_ab;        /* portfolio, everything on */
static FePlanOptions opt_c;         /* conv net under a budget that fails */

static int same_buffers(const FePlanBuffer *x, int nx,
                        const FePlanBuffer *y, int ny) {
    return nx == ny && (nx == 0 ||
           memcmp(x, y, sizeof(FePlanBuffer) * (size_t)nx) == 0);
}

/* Reference plans and buffer sets, single-threaded, fresh workspace. */
static void make_references(void) {
    rng = 2468u;
    build_dag(&ga, FE_MAX_NODES < 120 ? FE_MAX_NODES - 2 : 120, 0);
    build_dag(&gb, FE_MAX_NODES < 60 ? FE_MAX_NODES - 2 : 60, 1);
    build_conv(&gc, 8);
    fe_plan_options_default(&opt_ab);
    fe_plan_options_default(&opt_c);
    opt_c.budget_bytes = 1;                 /* forces FE_ERR_NOMEM */

    FePlanWorkspace *ws = calloc(1, sizeof *ws);
    assert(ws);
    assert(fe_plan_memory_ws(&ga, &pa_ref, &opt_ab, ws) == FE_OK);
    na_ref = fe_plan_workspace_buffers(ws, ba_ref, FE_PLAN_MAX_BUFFERS);
    assert(fe_plan_memory_ws(&gb, &pb_ref, &opt_ab, ws) == FE_OK);
    nb_ref = fe_plan_workspace_buffers(ws, bb_ref, FE_PLAN_MAX_BUFFERS);
    assert(fe_plan_memory_ws(&gc, &pc_ref, &opt_c, ws) == FE_ERR_NOMEM);
    nc_ref = fe_plan_workspace_buffers(ws, bc_ref, FE_PLAN_MAX_BUFFERS);
    assert(na_ref > 0 && nb_ref > 0 && nc_ref > 0);
    assert(fe_plan_verify(&ga, &pa_ref) == FE_OK);
    assert(fe_plan_verify(&gb, &pb_ref) == FE_OK);
    free(ws);
}

static void test_workspace_initial_states(void) {
    static FePlanWorkspace zeroed;          /* static storage: zero-filled */
    FePlanWorkspace *poisoned = malloc(sizeof *poisoned);
    FePlanWorkspace *poisoned_hi = malloc(sizeof *poisoned_hi);
    FePlanWorkspace *used = malloc(sizeof *used);
    FePlanWorkspace *inited = malloc(sizeof *inited);
    assert(poisoned && poisoned_hi && used && inited);
    memset(poisoned, 0xA5, sizeof *poisoned);
    memset(poisoned_hi, 0x7F, sizeof *poisoned_hi);
    memset(inited, 0x5A, sizeof *inited);
    fe_plan_workspace_init(inited);

    /* Reading an unused poisoned workspace is bounded: 0xA5A5A5A5 is a
     * negative count (clamped to 0), 0x7F7F7F7F a huge one (clamped to the
     * array, then to max). */
    assert(fe_plan_workspace_buffers(poisoned, btmp, FE_PLAN_MAX_BUFFERS) == 0);
    assert(fe_plan_workspace_buffers(poisoned_hi, btmp, 5) == 5);
    assert(fe_plan_workspace_buffers(poisoned_hi, btmp, FE_PLAN_MAX_BUFFERS)
           == FE_PLAN_MAX_BUFFERS);
    assert(fe_plan_workspace_buffers(&zeroed, btmp, FE_PLAN_MAX_BUFFERS) == 0);
    assert(fe_plan_workspace_buffers(inited, btmp, FE_PLAN_MAX_BUFFERS) == 0);

    /* "used" last planned a different, larger graph. */
    assert(fe_plan_memory_ws(&ga, &ptmp, &opt_ab, used) == FE_OK);

    FePlanWorkspace *all[5] = {&zeroed, poisoned, poisoned_hi, used, inited};
    for (int k = 0; k < 5; k++) {
        assert(fe_plan_memory_ws(&gb, &ptmp, &opt_ab, all[k]) == FE_OK);
        assert(memcmp(&ptmp, &pb_ref, sizeof ptmp) == 0);
        int n = fe_plan_workspace_buffers(all[k], btmp, FE_PLAN_MAX_BUFFERS);
        assert(same_buffers(btmp, n, bb_ref, nb_ref));
        /* the budget path too */
        assert(fe_plan_memory_ws(&gc, &ptmp, &opt_c, all[k]) == FE_ERR_NOMEM);
        assert(memcmp(&ptmp, &pc_ref, sizeof ptmp) == 0);
        n = fe_plan_workspace_buffers(all[k], btmp, FE_PLAN_MAX_BUFFERS);
        assert(same_buffers(btmp, n, bc_ref, nc_ref));
    }
    free(poisoned); free(poisoned_hi); free(used); free(inited);
    printf("PASS test_workspace_initial_states (zeroed, 0xA5, 0x7F, reused, "
           "init: identical plans; unused reads bounded)\n");
}

static void test_sequential_aba(void) {
    FePlanWorkspace *ws = malloc(sizeof *ws);
    assert(ws);
    FePlan *p1 = malloc(sizeof *p1), *p2 = malloc(sizeof *p2);
    assert(p1 && p2);
    assert(fe_plan_memory_ws(&ga, p1, &opt_ab, ws) == FE_OK);
    assert(fe_plan_memory_ws(&gb, p2, &opt_ab, ws) == FE_OK);
    assert(fe_plan_memory_ws(&ga, p2, &opt_ab, ws) == FE_OK);
    assert(memcmp(p1, p2, sizeof *p1) == 0);
    assert(memcmp(p1, &pa_ref, sizeof *p1) == 0);
    /* legacy, same sequence */
    assert(fe_plan_memory_ex(&ga, p1, &opt_ab) == FE_OK);
    assert(fe_plan_memory_ex(&gb, p2, &opt_ab) == FE_OK);
    assert(fe_plan_memory_ex(&ga, p2, &opt_ab) == FE_OK);
    assert(memcmp(p1, p2, sizeof *p1) == 0);
    assert(memcmp(p1, &pa_ref, sizeof *p1) == 0);
    free(ws); free(p1); free(p2);
    printf("PASS test_sequential_aba (whole-struct equal, _ws and legacy)\n");
}

static void test_buffer_publication(void) {
    FePlanWorkspace *w1 = calloc(1, sizeof *w1), *w2 = calloc(1, sizeof *w2);
    assert(w1 && w2);
    int n;

    /* Success publishes this pass's set. */
    assert(fe_plan_memory_ws(&ga, &ptmp, &opt_ab, w1) == FE_OK);
    n = fe_plan_workspace_buffers(w1, btmp, FE_PLAN_MAX_BUFFERS);
    assert(same_buffers(btmp, n, ba_ref, na_ref));
    /* max caps the copy, not the set */
    assert(fe_plan_workspace_buffers(w1, btmp, 3) == (na_ref < 3 ? na_ref : 3));
    assert(fe_plan_workspace_buffers(w1, btmp, 0) == 0);
    assert(fe_plan_workspace_buffers(w1, btmp, -1) == 0);
    assert(fe_plan_workspace_buffers(w1, NULL, 5) == 0);
    assert(fe_plan_workspace_buffers(NULL, btmp, 5) == 0);

    /* Isolation: planning B in w2, or through the legacy API, leaves w1. */
    assert(fe_plan_memory_ws(&gb, &ptmp, &opt_ab, w2) == FE_OK);
    assert(fe_plan_memory_ex(&gb, &ptmp, &opt_ab) == FE_OK);
    assert(fe_plan_place(btmp, 0, FE_PLAN_PORTFOLIO) == 0);
    n = fe_plan_workspace_buffers(w1, btmp, FE_PLAN_MAX_BUFFERS);
    assert(same_buffers(btmp, n, ba_ref, na_ref));
    n = fe_plan_workspace_buffers(w2, btmp, FE_PLAN_MAX_BUFFERS);
    assert(same_buffers(btmp, n, bb_ref, nb_ref));
    /* ... and w2 activity leaves the legacy workspace alone. */
    assert(fe_plan_memory_ex(&ga, &ptmp, &opt_ab) == FE_OK);
    assert(fe_plan_memory_ws(&gb, &ptmp, &opt_ab, w2) == FE_OK);
    n = fe_plan_last_buffers(btmp, FE_PLAN_MAX_BUFFERS);
    assert(same_buffers(btmp, n, ba_ref, na_ref));

    /* Budget FE_ERR_NOMEM keeps the set of the plan it returns: the same
     * set as planning the returned plan's tile directly. */
    assert(fe_plan_memory_ws(&gc, &ptmp, &opt_c, w1) == FE_ERR_NOMEM);
    n = fe_plan_workspace_buffers(w1, btmp, FE_PLAN_MAX_BUFFERS);
    assert(n > 0 && same_buffers(btmp, n, bc_ref, nc_ref));
    int tile = 0;
    for (int i = 0; i < gc.n_nodes; i++)
        if (ptmp.ws_tile[i] > 0) { tile = ptmp.ws_tile[i]; break; }
    assert(tile > 0);
    FePlanOptions direct = opt_c;
    direct.budget_bytes = 0;
    direct.conv_tile = tile;
    FePlan *p2 = malloc(sizeof *p2);
    assert(p2);
    assert(fe_plan_memory_ws(&gc, p2, &direct, w2) == FE_OK);
    assert(memcmp(p2, &ptmp, sizeof *p2) == 0);
    n = fe_plan_workspace_buffers(w2, btmp, FE_PLAN_MAX_BUFFERS);
    assert(same_buffers(btmp, n, bc_ref, nc_ref));
    free(p2);

    /* A budget that fits publishes its (successful) pass. 2^40 bytes where
     * size_t can represent it; a 32-bit size_t cannot, and the conversion
     * must refuse it there rather than wrap (F2). SIZE_MAX, the largest
     * budget the type can express, is run on every target, so the 64-bit
     * boundary and the 32-bit one are both covered wherever they exist. */
    size_t big = 0;
    const int big_ok = size_from_u64(UINT64_C(1) << 40, &big);
    assert(big_ok == (sizeof(size_t) >= 8));
    {
        size_t untouched = 7;
        assert(size_from_u64(UINT64_MAX, &untouched) == (sizeof(size_t) >= 8));
        if (sizeof(size_t) < 8) assert(untouched == 7);
        assert(size_from_u64((uint64_t)SIZE_MAX, &untouched) == 1 &&
               untouched == SIZE_MAX);
    }
    FePlanOptions fits = opt_c;
    if (big_ok) {
        /* In size_t, not uint64_t: widening a 32-bit size_t made this a
         * comparison GCC proves always false there (-Wtype-limits). The
         * shift is in uint64_t (40 < 64) and the cast is exact wherever
         * this line runs (big_ok implies a 64-bit size_t). */
        assert(big == (size_t)(UINT64_C(1) << 40));
        fits.budget_bytes = big;
        assert(fe_plan_memory_ws(&gc, &ptmp, &fits, w1) == FE_OK);
        assert(fe_plan_workspace_buffers(w1, btmp, FE_PLAN_MAX_BUFFERS) > 0);
    }
    fits.budget_bytes = SIZE_MAX;
    assert(fe_plan_memory_ws(&gc, &ptmp, &fits, w1) == FE_OK);
    assert(fe_plan_workspace_buffers(w1, btmp, FE_PLAN_MAX_BUFFERS) > 0);

    /* Every early failure leaves the set empty, never stale. */
    FePlanOptions bad_align = opt_ab;
    bad_align.align = 3;
    assert(fe_plan_memory_ws(&ga, &ptmp, &opt_ab, w1) == FE_OK);
    assert(fe_plan_memory_ws(&ga, &ptmp, &bad_align, w1) == FE_ERR_SHAPE);
    assert(fe_plan_workspace_buffers(w1, btmp, FE_PLAN_MAX_BUFFERS) == 0);
    assert(fe_plan_memory_ws(&ga, &ptmp, &opt_ab, w1) == FE_OK);
    assert(fe_plan_memory_ws(NULL, &ptmp, &opt_ab, w1) == FE_ERR_NULL);
    assert(fe_plan_workspace_buffers(w1, btmp, FE_PLAN_MAX_BUFFERS) == 0);
    assert(fe_plan_memory_ws(&ga, &ptmp, &opt_ab, w1) == FE_OK);
    FeGraph *unsorted = malloc(sizeof *unsorted);
    assert(unsorted);
    memcpy(unsorted, &ga, sizeof *unsorted);
    unsorted->topo_valid = 0;
    assert(fe_plan_memory_ws(unsorted, &ptmp, &opt_ab, w1) == FE_ERR_SHAPE);
    assert(fe_plan_workspace_buffers(w1, btmp, FE_PLAN_MAX_BUFFERS) == 0);
    free(unsorted);
    assert(fe_plan_memory_ws(&ga, &ptmp, &opt_ab, NULL) == FE_ERR_NULL);

    /* The legacy accessor after an early failure: 0, not the previous set. */
    assert(fe_plan_memory_ex(&gb, &ptmp, &opt_ab) == FE_OK);
    assert(fe_plan_memory_ex(&ga, &ptmp, &bad_align) == FE_ERR_SHAPE);
    assert(fe_plan_last_buffers(btmp, FE_PLAN_MAX_BUFFERS) == 0);

    /* A placement empties the set, valid or not. */
    assert(fe_plan_memory_ws(&ga, &ptmp, &opt_ab, w1) == FE_OK);
    FePlanBuffer two[2] = {{64, 0, 1, 0}, {64, 1, 2, 0}};
    assert(fe_plan_place_ws(two, 2, FE_PLAN_PORTFOLIO, w1) == 128);
    assert(fe_plan_workspace_buffers(w1, btmp, FE_PLAN_MAX_BUFFERS) == 0);
    assert(fe_plan_memory_ws(&ga, &ptmp, &opt_ab, w1) == FE_OK);
    assert(fe_plan_place_ws(two, -1, FE_PLAN_PORTFOLIO, w1) == 0);
    assert(fe_plan_workspace_buffers(w1, btmp, FE_PLAN_MAX_BUFFERS) == 0);
    assert(fe_plan_place_ws(two, 2, FE_PLAN_PORTFOLIO, NULL) == 0);
    assert(fe_plan_place_ws(NULL, 2, FE_PLAN_PORTFOLIO, w1) == 0);
    assert(fe_plan_place_ws(two, FE_PLAN_MAX_BUFFERS + 1, FE_PLAN_PORTFOLIO, w1) == 0);

    free(w1); free(w2);
    printf("PASS test_buffer_publication (success, isolation, budget NOMEM "
           "keeps the returned plan's set, early failures empty it)\n");
}

/* ---- concurrency ------------------------------------------------------ */

enum { JOB_WS_A, JOB_WS_B, JOB_WS_BUDGET, JOB_WS_PLACE, JOB_LEGACY, JOB_V1 };

typedef struct {
    int kind;
    int algo;            /* JOB_WS_A / JOB_WS_B: the placement algorithm */
    int iters;
    int wrong;           /* plan or buffer set differs from the reference */
    int unsound;         /* fe_plan_verify failed */
} Job;

static FePlan       p_algo_a[3], p_algo_b[3];
static FePlanBuffer b_algo_a[3][FE_PLAN_MAX_BUFFERS], b_algo_b[3][FE_PLAN_MAX_BUFFERS];
static int          n_algo_a[3], n_algo_b[3];
static FePlan       p_v1;
static FePlanBuffer place_in[FE_PLAN_MAX_BUFFERS], place_ref[FE_PLAN_MAX_BUFFERS];
static int          place_n;
static size_t       place_peak;

static void *job_run(void *arg) {
    Job *j = arg;
    FePlanWorkspace *ws = malloc(sizeof *ws);   /* deliberately unzeroed */
    FePlan *p = malloc(sizeof *p);
    FePlanBuffer *bufs = malloc(sizeof(FePlanBuffer) * FE_PLAN_MAX_BUFFERS);
    assert(ws && p && bufs);
    memset(ws, 0xA5, sizeof *ws);
    for (int it = 0; it < j->iters; it++) {
        FePlanOptions o = opt_ab;
        o.algorithm = (FePlanAlgo)j->algo;
        int ok = 1, n;
        switch (j->kind) {
        case JOB_WS_A:
        case JOB_WS_B: {
            const FeGraph *g = j->kind == JOB_WS_A ? &ga : &gb;
            const FePlan *ref = j->kind == JOB_WS_A ? &p_algo_a[j->algo] : &p_algo_b[j->algo];
            const FePlanBuffer *rb = j->kind == JOB_WS_A ? b_algo_a[j->algo] : b_algo_b[j->algo];
            int rn = j->kind == JOB_WS_A ? n_algo_a[j->algo] : n_algo_b[j->algo];
            ok = fe_plan_memory_ws(g, p, &o, ws) == FE_OK &&
                 memcmp(p, ref, sizeof *p) == 0;
            n = fe_plan_workspace_buffers(ws, bufs, FE_PLAN_MAX_BUFFERS);
            ok = ok && same_buffers(bufs, n, rb, rn);
            if (fe_plan_verify(g, p) != FE_OK) j->unsound++;
            break;
        }
        case JOB_WS_BUDGET:
            ok = fe_plan_memory_ws(&gc, p, &opt_c, ws) == FE_ERR_NOMEM &&
                 memcmp(p, &pc_ref, sizeof *p) == 0;
            n = fe_plan_workspace_buffers(ws, bufs, FE_PLAN_MAX_BUFFERS);
            ok = ok && same_buffers(bufs, n, bc_ref, nc_ref);
            break;
        case JOB_WS_PLACE: {
            memcpy(bufs, place_in, sizeof(FePlanBuffer) * (size_t)place_n);
            size_t peak = fe_plan_place_ws(bufs, place_n, FE_PLAN_PORTFOLIO, ws);
            ok = peak == place_peak &&
                 same_buffers(bufs, place_n, place_ref, place_n);
            break;
        }
        case JOB_LEGACY:   /* the only thread using the legacy workspace */
            ok = fe_plan_memory_ex(&ga, p, &opt_ab) == FE_OK &&
                 memcmp(p, &pa_ref, sizeof *p) == 0;
            n = fe_plan_last_buffers(bufs, FE_PLAN_MAX_BUFFERS);
            ok = ok && same_buffers(bufs, n, ba_ref, na_ref);
            break;
        case JOB_V1:
            ok = fe_plan_memory(&gb, p) == FE_OK &&
                 memcmp(p, &p_v1, sizeof *p) == 0;
            break;
        }
        if (!ok) j->wrong++;
    }
    free(ws); free(p); free(bufs);
    return NULL;
}

static void test_concurrent_planning(void) {
    /* Single-threaded references per algorithm. */
    FePlanWorkspace *ws = calloc(1, sizeof *ws);
    assert(ws);
    for (int a = 0; a < 3; a++) {
        FePlanOptions o = opt_ab;
        o.algorithm = (FePlanAlgo)a;
        assert(fe_plan_memory_ws(&ga, &p_algo_a[a], &o, ws) == FE_OK);
        n_algo_a[a] = fe_plan_workspace_buffers(ws, b_algo_a[a], FE_PLAN_MAX_BUFFERS);
        assert(fe_plan_memory_ws(&gb, &p_algo_b[a], &o, ws) == FE_OK);
        n_algo_b[a] = fe_plan_workspace_buffers(ws, b_algo_b[a], FE_PLAN_MAX_BUFFERS);
    }
    assert(fe_plan_memory(&gb, &p_v1) == FE_OK);
    rng = 1357u;
    place_n = FE_PLAN_MAX_BUFFERS < 300 ? FE_PLAN_MAX_BUFFERS : 300;
    for (int i = 0; i < place_n; i++) {
        place_in[i].size  = (size_t)64 * (size_t)(1 + rnd(4));
        place_in[i].first = rnd(place_n);
        place_in[i].last  = place_in[i].first + rnd(20);
        place_in[i].offset = 0;
    }
    memcpy(place_ref, place_in, sizeof(FePlanBuffer) * (size_t)place_n);
    place_peak = fe_plan_place_ws(place_ref, place_n, FE_PLAN_PORTFOLIO, ws);
    free(ws);

    /* Every algorithm on A and on B, two threads on the same graph for
     * each, the budget path, raw placement, one legacy-API thread and v1,
     * all at once. */
    enum { N = 3 * 2 * 2 + 4 };
    Job jobs[N];
    pthread_t th[N];
    int k = 0;
    for (int a = 0; a < 3; a++)
        for (int rep = 0; rep < 2; rep++) {
            jobs[k++] = (Job){JOB_WS_A, a, 60, 0, 0};
            jobs[k++] = (Job){JOB_WS_B, a, 60, 0, 0};
        }
    jobs[k++] = (Job){JOB_WS_BUDGET, 0, 60, 0, 0};
    jobs[k++] = (Job){JOB_WS_PLACE, 0, 60, 0, 0};
    jobs[k++] = (Job){JOB_LEGACY, 0, 60, 0, 0};
    jobs[k++] = (Job){JOB_V1, 0, 200, 0, 0};
    assert(k == N);
    for (int i = 0; i < N; i++)
        assert(pthread_create(&th[i], NULL, job_run, &jobs[i]) == 0);
    int wrong = 0, unsound = 0, plans = 0;
    for (int i = 0; i < N; i++) {
        pthread_join(th[i], NULL);
        wrong += jobs[i].wrong;
        unsound += jobs[i].unsound;
        plans += jobs[i].iters;
        if (jobs[i].wrong || jobs[i].unsound)
            fprintf(stderr, "FAIL concurrent job %d (kind %d, algo %d): "
                    "%d wrong, %d unsound\n", i, jobs[i].kind, jobs[i].algo,
                    jobs[i].wrong, jobs[i].unsound);
    }
    assert(wrong == 0 && unsound == 0);
    printf("PASS test_concurrent_planning (%d threads, %d calls, 0 wrong, "
           "0 unsound)\n", N, plans);
}

int main(void) {
    printf("sizeof(FePlanWorkspace) = %zu bytes (FE_MAX_ALLOCS=%d, "
           "FE_MAX_NODES=%d)\n", sizeof(FePlanWorkspace), FE_MAX_ALLOCS,
           FE_MAX_NODES);
    test_golden_digests();
    test_heapsort_matches_qsort();
    make_references();
    test_workspace_initial_states();
    test_sequential_aba();
    test_buffer_publication();
    test_concurrent_planning();
    printf("\nAll tests passed.\n");
    return 0;
}
