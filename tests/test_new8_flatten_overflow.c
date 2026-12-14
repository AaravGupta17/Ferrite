/*
 * tests/test_new8_flatten_overflow.c — NEW-8: FLATTEN element-count overflow
 * in host shape inference (optim/shape_infer.c rule_flatten).
 *
 * The defect: rule_flatten formed the element count as an unchecked int
 * product of the input's declared dims. Nothing bounds that product: not
 * fe_graph_add_tensor, not ONNX value_info dims, not a broadcast
 * intermediate. [4, 1073741825] overflowed (undefined behaviour: UBSan
 * "signed integer overflow" at shape_infer.c:170) and, as compiled, wrapped
 * to 4, so fe_infer_shapes returned FE_OK with y = [4, 1]; other dims gave
 * [65536, 0] or negative extents. The planner and fe_model_save accepted
 * those, and the real ferrite_compile exited 0 with an artifact only the
 * loader refused (harness/new8fix/, repro/new8fix/prefix/).
 *
 * The invariant: FLATTEN keeps the input dtype (NEW-6) and the element count,
 * and gives [shape[0], count / shape[0]] (this engine's only FLATTEN form,
 * ONNX axis = 1). An input or output shape fe_shape_bytes refuses (count or
 * stride beyond int, bytes beyond size_t, so on 32-bit also a count whose
 * bytes exceed 4 GiB) is FE_ERR_SHAPE with nothing written.
 *
 * Every expectation comes from an independent reference (64-bit unsigned
 * arithmetic with an overflow flag, SIZE_MAX of this build), so each build
 * (64-bit and 32-bit) checks its own limits. Extreme shapes are metadata
 * only: nothing that large is allocated; real execution uses small tensors.
 *
 *   test_new8_flatten_overflow [group]   groups: valid axes zero large intmax
 *       sizet wrap negative unchanged optimize fold engine femd onnx dtypes
 *       (default: all)
 */
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../importer/onnx.h"
#include "../optim/optim.h"
#include "../optim/shape_infer.h"
#include "../planner/memory_planner.h"
#include "../runtime/engine.h"
#include "../runtime/model_ser.h"

static int g_cases, g_fail;

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        g_cases++;                                                          \
        if (!(cond)) {                                                      \
            g_fail++;                                                       \
            printf("FAIL %s:%d: ", __func__, __LINE__);                     \
            printf(__VA_ARGS__);                                            \
            printf("\n");                                                   \
        }                                                                   \
    } while (0)

static const struct { FeDtype dt; const char *name; } DT[] = {
    {DTYPE_FLOAT32, "float32"}, {DTYPE_FLOAT64, "float64"}, {DTYPE_FLOAT16, "float16"},
    {DTYPE_BFLOAT16, "bfloat16"}, {DTYPE_INT8, "int8"}, {DTYPE_INT16, "int16"}, {DTYPE_INT32, "int32"},
};
#define N_DT 7

static FeGraph g_g, g_snap;

/* ---- independent reference ------------------------------------------------ */
typedef struct { int known, ok; uint64_t count, bytes; int o0; uint64_t o1; } Ref;

/* known: every dim > 0 and rank 1..MAX (else FLATTEN is not inferred). ok:
 * the count fits int and the bytes fit this build's size_t. */
static Ref ref_flatten(FeDtype dt, int nd, const int *s) {
    Ref r = {0, 0, 1, 0, 0, 0};
    if (nd < 1 || nd > FERRITE_MAX_DIMS) return r;
    for (int d = 0; d < nd; d++) if (s[d] <= 0) return r;
    r.known = 1;
    int ovf = 0;
    for (int d = 0; d < nd; d++) {
        if (r.count > UINT64_MAX / (uint64_t)s[d]) ovf = 1;
        else r.count *= (uint64_t)s[d];
    }
    const uint64_t elem = fe_dtype_size(dt) ? fe_dtype_size(dt) : 1;
    r.ok = !ovf && r.count <= (uint64_t)INT_MAX && r.count <= (uint64_t)SIZE_MAX / elem;
    r.bytes = ovf ? 0 : r.count * elem;
    r.o0 = s[0];
    r.o1 = ovf ? 0 : r.count / (uint64_t)s[0];
    return r;
}

/* INPUT x (declared nd/s, dtype dt) -> FLATTEN -> y (unknown, ndim 0). */
static void build(FeDtype dt, int nd, const int *s, int *tx, int *ty) {
    const int z[1] = {0};
    fe_graph_init(&g_g);
    *tx = fe_graph_add_tensor(&g_g, "x", dt, nd, s, 0);
    *ty = fe_graph_add_tensor(&g_g, "y", dt, 0, z, 0);
    fe_graph_add_node(&g_g, "input", FE_OP_INPUT, NULL, 0, tx, 1);
    fe_graph_add_node(&g_g, "flatten", FE_OP_FLATTEN, tx, 1, ty, 1);
    fe_graph_topo_sort(&g_g);
}

static void shape_str(char *b, size_t n, int nd, const int *s) {
    size_t k = (size_t)snprintf(b, n, "[");
    for (int d = 0; d < nd && k < n; d++) k += (size_t)snprintf(b + k, n - k, d ? ",%d" : "%d", s[d]);
    if (k < n) snprintf(b + k, n - k, "]");
}

/* fe_infer_shapes on INPUT -> FLATTEN against the reference. On acceptance:
 * FE_OK, y = [o0, o1], dtype carried, the byte count equal to the input's.
 * On refusal: FE_ERR_SHAPE and the whole graph byte-identical. Unknown
 * input: FE_OK and the graph byte-identical (nothing to infer). */
static int infer_case(FeDtype dt, int nd, const int *s, const char *what) {
    int tx, ty;
    build(dt, nd, s, &tx, &ty);
    const Ref r = ref_flatten(dt, nd, s);
    memcpy(&g_snap, &g_g, sizeof g_g);
    const FeStatus st = fe_infer_shapes(&g_g);
    const FeTensorEntry *y = &g_g.tensors[ty];
    char b[160];
    shape_str(b, sizeof b, nd, s);
    int ok;
    if (!r.known) {
        ok = st == FE_OK && !memcmp(&g_g, &g_snap, sizeof g_g);
        CHECK(ok, "%s %s dtype %d (not inferable): status %d, graph %s", what, b, (int)dt, (int)st,
              memcmp(&g_g, &g_snap, sizeof g_g) ? "CHANGED" : "unchanged");
    } else if (r.ok) {
        size_t yb = 0;
        const FeDtype cdt = fe_dtype_size(dt) ? dt : DTYPE_INT8;
        const int sb = y->ndim == 2 && fe_shape_bytes(cdt, 2, y->shape, &yb) == FE_OK;
        ok = st == FE_OK && y->ndim == 2 && y->shape[0] == r.o0 && (uint64_t)y->shape[1] == r.o1 &&
             y->dtype == dt && sb && (uint64_t)yb == (fe_dtype_size(dt) ? r.bytes : r.count) &&
             !memcmp(&g_g.tensors[tx], &g_snap.tensors[tx], sizeof g_g.tensors[tx]);
        CHECK(ok, "%s %s dtype %d: status %d, y ndim %d [%d,%d] dtype %d (want [%d,%llu] dtype %d, %llu bytes)", what,
              b, (int)dt, (int)st, y->ndim, y->shape[0], y->shape[1], (int)y->dtype, r.o0,
              (unsigned long long)r.o1, (int)dt, (unsigned long long)r.bytes);
    } else {
        ok = st == FE_ERR_SHAPE && !memcmp(&g_g, &g_snap, sizeof g_g);
        CHECK(ok, "%s %s dtype %d (count %llu, not representable): status %d (want FE_ERR_SHAPE), graph %s", what, b,
              (int)dt, (unsigned long long)r.count, (int)st, memcmp(&g_g, &g_snap, sizeof g_g) ? "CHANGED" : "unchanged");
    }
    return ok;
}

/* ---- 1. ordinary shapes, all ranks 1..8 ------------------------------------ */
static void case_valid(void) {
    static const int sh[][8] = {{6}, {2, 3}, {2, 3, 4}, {1, 1, 1, 5}, {3, 1, 4, 1, 5}, {2, 2, 2, 2, 2, 2},
                                {1, 2, 1, 2, 1, 2, 7}, {2, 1, 3, 1, 2, 1, 2, 3}};
    for (int k = 0; k < 8; k++)
        for (int d = 0; d < N_DT; d++) infer_case(DT[d].dt, k + 1, sh[k], "valid");
}

/* ---- 2. FLATTEN form: [s0, rest] for every rank ---------------------------- */
static void case_axes(void) {
    /* The only form this engine has (no axis attribute; ONNX's default
     * axis = 1): the leading dim stays, the rest collapse. */
    const int s4[] = {5, 2, 3, 7};
    int tx, ty;
    build(DTYPE_FLOAT32, 4, s4, &tx, &ty);
    FeStatus st = fe_infer_shapes(&g_g);
    CHECK(st == FE_OK && g_g.tensors[ty].shape[0] == 5 && g_g.tensors[ty].shape[1] == 42, "[5,2,3,7] -> [%d,%d]",
          g_g.tensors[ty].shape[0], g_g.tensors[ty].shape[1]);
    const int s1[] = {9};
    build(DTYPE_INT8, 1, s1, &tx, &ty);
    st = fe_infer_shapes(&g_g);
    CHECK(st == FE_OK && g_g.tensors[ty].ndim == 2 && g_g.tensors[ty].shape[0] == 9 && g_g.tensors[ty].shape[1] == 1,
          "rank 1 [9] -> [%d,%d]", g_g.tensors[ty].shape[0], g_g.tensors[ty].shape[1]);
    const int s2[] = {3, 8};                 /* already 2-D: identity shape */
    build(DTYPE_INT32, 2, s2, &tx, &ty);
    st = fe_infer_shapes(&g_g);
    CHECK(st == FE_OK && g_g.tensors[ty].shape[0] == 3 && g_g.tensors[ty].shape[1] == 8, "[3,8] -> [%d,%d]",
          g_g.tensors[ty].shape[0], g_g.tensors[ty].shape[1]);
    /* an output already declared is left alone (is_known), even if wrong */
    const int z[] = {2, 99};
    fe_graph_init(&g_g);
    tx = fe_graph_add_tensor(&g_g, "x", DTYPE_FLOAT32, 2, s2, 0);
    ty = fe_graph_add_tensor(&g_g, "y", DTYPE_FLOAT32, 2, z, 0);
    fe_graph_add_node(&g_g, "input", FE_OP_INPUT, NULL, 0, &tx, 1);
    fe_graph_add_node(&g_g, "flatten", FE_OP_FLATTEN, &tx, 1, &ty, 1);
    st = fe_infer_shapes(&g_g);
    CHECK(st == FE_OK && g_g.tensors[ty].shape[1] == 99, "declared output untouched: %d", g_g.tensors[ty].shape[1]);
}

/* ---- 3. zero extents: not inferable, nothing written ----------------------- */
static void case_zero(void) {
    static const int sh[][3] = {{0, 4, 4}, {4, 0, 4}, {4, 4, 0}, {0, 0, 0}};
    for (int k = 0; k < 4; k++)
        for (int d = 0; d < N_DT; d++) infer_case(DT[d].dt, 3, sh[k], "zero extent");
    /* a zero extent next to an overflowing pair: still not inferable (no
     * product is formed) */
    const int zz[] = {65536, 0, 65536};
    infer_case(DTYPE_FLOAT32, 3, zz, "zero beside large");
}

/* ---- 5. large but representable --------------------------------------------- */
static void case_large(void) {
    static const int sh[][3] = {{46340, 46340, 1}, {1, 1 << 20, 1 << 10}, {1 << 15, 1 << 15, 1}, {2, 1073741823, 1},
                                {1024, 1024, 1024}, {3, 715827882, 1}};
    for (int k = 0; k < 6; k++)
        for (int d = 0; d < N_DT; d++) infer_case(DT[d].dt, 3, sh[k], "large");
    /* rank 8 at the limit: 2^7 * 16777215 = 2147483520 */
    const int r8[] = {2, 2, 2, 2, 2, 2, 2, 16777215};
    for (int d = 0; d < N_DT; d++) infer_case(DT[d].dt, 8, r8, "rank 8 large");
}

/* ---- 6/7. the signed int limit ---------------------------------------------- */
static void case_intmax(void) {
    static const int below[][2] = {{1, INT_MAX}, {INT_MAX, 1}, {2, 1073741823}, {65535, 32768}};
    static const int above[][2] = {{2, 1073741824}, {65536, 32768}, {46341, 46341}, {2, INT_MAX},
                                   {INT_MAX, 2}, {INT_MAX, INT_MAX}, {3, 715827883}, {65535, 32769}};
    for (int d = 0; d < N_DT; d++) {
        for (int k = 0; k < 4; k++) infer_case(DT[d].dt, 2, below[k], "at or below INT_MAX");
        for (int k = 0; k < 8; k++) infer_case(DT[d].dt, 2, above[k], "above INT_MAX");
        const int one[] = {INT_MAX};
        infer_case(DT[d].dt, 1, one, "rank 1 INT_MAX");
    }
    /* each Ref here must also say what it says (a guard on the reference) */
    const int a[] = {1, INT_MAX}, b[] = {2, 1073741824};
    CHECK(ref_flatten(DTYPE_INT8, 2, a).ok && !ref_flatten(DTYPE_INT8, 2, b).ok, "reference at the int limit");
}

/* ---- 8/9. size_t limits (32-bit: bytes beyond 4 GiB) ------------------------- */
static void case_sizet(void) {
    /* counts within int whose byte counts cross 2^32: accepted on 64-bit,
     * refused on 32-bit (the reference decides from this build's SIZE_MAX) */
    static const int sh[][2] = {{4, 268435455}, {4, 268435456}, {2, 536870912}, {1, 1073741824}, {1, 536870911},
                                {1, 536870912}, {1, INT_MAX}};
    for (int k = 0; k < 7; k++)
        for (int d = 0; d < N_DT; d++) infer_case(DT[d].dt, 2, sh[k], "size_t boundary");
    const int f32_4g[] = {4, 268435456}, f64_4g[] = {1, 536870912}, i8_max[] = {1, INT_MAX};
    const int is32 = sizeof(size_t) == 4;
    CHECK(ref_flatten(DTYPE_FLOAT32, 2, f32_4g).ok == !is32 && ref_flatten(DTYPE_FLOAT64, 2, f64_4g).ok == !is32 &&
              ref_flatten(DTYPE_INT8, 2, i8_max).ok,
          "reference: 2^32-byte float32/float64 refused only with a 32-bit size_t (size_t %u bits)",
          (unsigned)(sizeof(size_t) * 8));
    printf("  size_t is %u bits: 2^30 float32 / 2^29 float64 elements are %s\n", (unsigned)(sizeof(size_t) * 8),
           is32 ? "refused" : "accepted");
}

/* ---- the wrap cases the reproducer showed ------------------------------------ */
static void case_wrap(void) {
    static const int w2[][2] = {{4, 1073741825}, {65536, 65536}, {2, 1431655766}};
    for (int d = 0; d < N_DT; d++) {
        for (int k = 0; k < 3; k++) infer_case(DT[d].dt, 2, w2[k], "wrap");
        const int r3[] = {3, 3, 477218589};
        infer_case(DT[d].dt, 3, r3, "wrap rank 3");
        const int r8[] = {2, 2, 2, 2, 2, 2, 2, 16777217};
        infer_case(DT[d].dt, 8, r8, "wrap rank 8");
        const int u64[] = {INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX};
        infer_case(DT[d].dt, 8, u64, "beyond uint64");
    }
}

/* ---- 10. negative dims: not inferable, nothing written ----------------------- */
static void case_negative(void) {
    static const int sh[][2] = {{-1, 4}, {4, -1}, {INT_MIN, 2}, {2, INT_MIN}};
    for (int k = 0; k < 4; k++)
        for (int d = 0; d < N_DT; d++) infer_case(DT[d].dt, 2, sh[k], "negative dim");
}

/* ---- 11. a refusal writes nothing: the out entry, its neighbours, the graph -- */
static void case_unchanged(void) {
    const int s[] = {4, 1073741825};
    int tx, ty;
    build(DTYPE_FLOAT32, 2, s, &tx, &ty);
    /* pre-fill y's bytes past ndim with a pattern: a partial write shows */
    memset(g_g.tensors[ty].shape, 0x7B, sizeof g_g.tensors[ty].shape);
    g_g.tensors[ty].dtype = DTYPE_INT16;
    memcpy(&g_snap, &g_g, sizeof g_g);
    const FeStatus st = fe_infer_shapes(&g_g);
    CHECK(st == FE_ERR_SHAPE, "status %d", (int)st);
    CHECK(!memcmp(&g_g.tensors[ty], &g_snap.tensors[ty], sizeof g_g.tensors[ty]), "y entry changed");
    CHECK(!memcmp(&g_g.tensors[tx], &g_snap.tensors[tx], sizeof g_g.tensors[tx]), "x entry changed");
    CHECK(!memcmp(&g_g, &g_snap, sizeof g_g), "graph changed");
    /* a second FLATTEN downstream of the refused one is not reached either */
    const int z[1] = {0};
    int t2 = fe_graph_add_tensor(&g_g, "y2", DTYPE_FLOAT32, 0, z, 0);
    fe_graph_add_node(&g_g, "flatten2", FE_OP_FLATTEN, &ty, 1, &t2, 1);
    fe_graph_topo_sort(&g_g);
    memcpy(&g_snap, &g_g, sizeof g_g);
    CHECK(fe_infer_shapes(&g_g) == FE_ERR_SHAPE && !memcmp(&g_g, &g_snap, sizeof g_g), "chain: graph changed");
}

/* ---- 12. fe_optimize: refused before any pass rewrites the graph ------------- */
static unsigned char g_wabuf[1 << 16] __attribute__((aligned(64)));
static void case_optimize(void) {
    static const int sh[][2] = {{4, 1073741825}, {65536, 65536}, {2, 1431655766}};
    for (int k = 0; k < 3; k++)
        for (int d = 0; d < N_DT; d++) {
            int tx, ty;
            build(DT[d].dt, 2, sh[k], &tx, &ty);
            fe_graph_add_node(&g_g, "output", FE_OP_OUTPUT, &ty, 1, NULL, 0);
            fe_graph_topo_sort(&g_g);
            memcpy(&g_snap, &g_g, sizeof g_g);
            FeArena wa;
            fe_arena_init(&wa, g_wabuf, sizeof g_wabuf);
            const FeStatus st = fe_optimize(&g_g, &wa);
            CHECK(st == FE_ERR_SHAPE && !memcmp(&g_g, &g_snap, sizeof g_g) && wa.offset == 0,
                  "fe_optimize [%d,%d] %s: status %d, graph %s, arena used %zu", sh[k][0], sh[k][1], DT[d].name,
                  (int)st, memcmp(&g_g, &g_snap, sizeof g_g) ? "CHANGED" : "unchanged", wa.offset);
        }
}

static int find_tensor(const char *name) {
    for (int i = 0; i < g_g.n_tensors; i++) if (!strcmp(g_g.tensors[i].name, name)) return i;
    return -1;
}

/* ---- 13. constant-folded weight FLATTEN -------------------------------------- */
static void case_fold(void) {
    /* valid: a [2,3,4] weight of each dtype folds to a [2,12] weight with the
     * same bytes */
    const int s[] = {2, 3, 4}, z[1] = {0};
    for (int d = 0; d < N_DT; d++) {
        fe_graph_init(&g_g);
        int tw = fe_graph_add_tensor(&g_g, "w", DT[d].dt, 3, s, 1);
        int ty = fe_graph_add_tensor(&g_g, "y", DT[d].dt, 0, z, 0);
        FeTensor *w = fe_tensor_alloc(DT[d].dt, 3, s);
        CHECK(w != NULL, "alloc");
        if (!w) return;
        for (size_t i = 0; i < w->nbytes; i++) ((unsigned char *)w->data)[i] = (unsigned char)(i * 37 + d);
        g_g.tensors[tw].tensor = w;
        fe_graph_add_node(&g_g, "flatten", FE_OP_FLATTEN, &tw, 1, &ty, 1);
        fe_graph_add_node(&g_g, "output", FE_OP_OUTPUT, &ty, 1, NULL, 0);
        FeArena wa;
        fe_arena_init(&wa, g_wabuf, sizeof g_wabuf);
        const FeStatus st = fe_optimize(&g_g, &wa);
        const int yi = find_tensor("y");
        const FeTensor *yt = yi >= 0 ? g_g.tensors[yi].tensor : NULL;
        CHECK(st == FE_OK && yi >= 0 && g_g.tensors[yi].is_weight && yt && yt->ndim == 2 && yt->shape[0] == 2 &&
                  yt->shape[1] == 12 && yt->dtype == DT[d].dt && g_g.tensors[yi].dtype == DT[d].dt &&
                  yt->nbytes == w->nbytes && !memcmp(yt->data, w->data, w->nbytes),
              "%s weight fold: status %d", DT[d].name, (int)st);
        fe_tensor_free(w);
    }
    /* refused: a weight entry declaring [4, 1073741825] (the tensor itself a
     * real [4,1]): inference refuses before folding, graph unchanged */
    const int decl[] = {4, 1073741825}, real[] = {4, 1};
    fe_graph_init(&g_g);
    int tw = fe_graph_add_tensor(&g_g, "w", DTYPE_FLOAT32, 2, decl, 1);
    int ty = fe_graph_add_tensor(&g_g, "y", DTYPE_FLOAT32, 0, z, 0);
    FeTensor *w = fe_tensor_alloc(DTYPE_FLOAT32, 2, real);
    if (!w) return;
    memset(w->data, 0x3C, w->nbytes);
    g_g.tensors[tw].tensor = w;
    fe_graph_add_node(&g_g, "flatten", FE_OP_FLATTEN, &tw, 1, &ty, 1);
    fe_graph_add_node(&g_g, "output", FE_OP_OUTPUT, &ty, 1, NULL, 0);
    fe_graph_topo_sort(&g_g);
    memcpy(&g_snap, &g_g, sizeof g_g);
    FeArena wa;
    fe_arena_init(&wa, g_wabuf, sizeof g_wabuf);
    const FeStatus st = fe_optimize(&g_g, &wa);
    CHECK(st == FE_ERR_SHAPE && !memcmp(&g_g, &g_snap, sizeof g_g) && wa.offset == 0,
          "declared-overflow weight fold: status %d, graph %s", (int)st,
          memcmp(&g_g, &g_snap, sizeof g_g) ? "CHANGED" : "unchanged");
    fe_tensor_free(w);
}

/* ---- 14. runtime activation FLATTEN through the host engine ------------------ */
static unsigned char g_rbuf[1 << 12] __attribute__((aligned(64)));
static unsigned char g_abuf[1 << 20] __attribute__((aligned(64)));
static FeRuntime g_rt;

static void case_engine(void) {
    const int s[] = {3, 4, 5}, os[] = {3, 20};
    for (int d = 0; d < N_DT; d++) {
        int tx, ty;
        build(DT[d].dt, 3, s, &tx, &ty);
        FeTensor *x = fe_tensor_alloc(DT[d].dt, 3, s), *y = fe_tensor_alloc(DT[d].dt, 2, os);
        CHECK(x && y, "alloc");
        if (!x || !y) { fe_tensor_free(x); fe_tensor_free(y); return; }
        for (size_t i = 0; i < x->nbytes; i++) ((unsigned char *)x->data)[i] = (unsigned char)(i * 13 + 7 + d);
        memset(y->data, 0xA5, y->nbytes);
        memset(&g_rt, 0, sizeof g_rt);
        FeStatus st = fe_runtime_init(&g_rt, &g_g, g_rbuf, sizeof g_rbuf, g_abuf, sizeof g_abuf);
        if (st == FE_OK) st = fe_runtime_run(&g_rt, x, y);
        CHECK(st == FE_OK && y->nbytes == x->nbytes && !memcmp(y->data, x->data, x->nbytes) &&
                  g_g.tensors[ty].shape[0] == 3 && g_g.tensors[ty].shape[1] == 20 && g_g.tensors[ty].dtype == DT[d].dt,
              "%s host engine FLATTEN: status %d", DT[d].name, (int)st);
        fe_tensor_free(x); fe_tensor_free(y);
    }
    /* a real 256 KiB input broadcast to a 2^32-element intermediate:
     * x [65536,1] + w [1,65536] -> t -> FLATTEN. Before: signed overflow,
     * y = [65536, 0], run FE_ERR_NOMEM. Now: refused at inference
     * (FE_ERR_SHAPE), caller output untouched. */
    const int sx[] = {65536, 1}, sw[] = {1, 65536}, so[] = {4, 4}, z[1] = {0};
    fe_graph_init(&g_g);
    int tx = fe_graph_add_tensor(&g_g, "x", DTYPE_FLOAT32, 2, sx, 0);
    int tw = fe_graph_add_tensor(&g_g, "w", DTYPE_FLOAT32, 2, sw, 1);
    int tt = fe_graph_add_tensor(&g_g, "t", DTYPE_FLOAT32, 0, z, 0);
    int ty = fe_graph_add_tensor(&g_g, "y", DTYPE_FLOAT32, 0, z, 0);
    FeTensor *w = fe_tensor_alloc(DTYPE_FLOAT32, 2, sw), *x = fe_tensor_alloc(DTYPE_FLOAT32, 2, sx);
    FeTensor *y = fe_tensor_alloc(DTYPE_FLOAT32, 2, so);
    CHECK(w && x && y, "alloc");
    if (w && x && y) {
        memset(w->data, 0, w->nbytes); memset(x->data, 0, x->nbytes); memset(y->data, 0x5A, y->nbytes);
        g_g.tensors[tw].tensor = w;
        int in2[2] = {tx, tw};
        fe_graph_add_node(&g_g, "input", FE_OP_INPUT, NULL, 0, &tx, 1);
        fe_graph_add_node(&g_g, "add", FE_OP_ADD, in2, 2, &tt, 1);
        fe_graph_add_node(&g_g, "flatten", FE_OP_FLATTEN, &tt, 1, &ty, 1);
        fe_graph_add_node(&g_g, "output", FE_OP_OUTPUT, &ty, 1, NULL, 0);
        memset(&g_rt, 0, sizeof g_rt);
        FeStatus st = fe_runtime_init(&g_rt, &g_g, g_rbuf, sizeof g_rbuf, g_abuf, sizeof g_abuf);
        if (st == FE_OK) st = fe_runtime_run(&g_rt, x, y);
        int untouched = 1;
        for (size_t i = 0; i < y->nbytes; i++) if (((unsigned char *)y->data)[i] != 0x5A) untouched = 0;
        CHECK(st == FE_ERR_SHAPE && untouched && g_g.tensors[ty].ndim == 0,
              "broadcast to 2^32 elements: status %d (want FE_ERR_SHAPE), output %s, y ndim %d", (int)st,
              untouched ? "untouched" : "WRITTEN", g_g.tensors[ty].ndim);
    }
    fe_tensor_free(w); fe_tensor_free(x); fe_tensor_free(y);
}

/* ---- FEMD compile path: plan v2, save, load, run ----------------------------- */
static FePlan g_plan;
static FePlanWorkspace g_ws;
static FeModel g_m;
static unsigned char g_femd[1 << 13], g_lbuf[1 << 16];

static void case_femd(void) {
    const int s[] = {2, 3, 4}, os[] = {2, 12};
    for (int d = 0; d < N_DT; d++) {
        int tx, ty;
        build(DT[d].dt, 3, s, &tx, &ty);
        FePlanOptions o;
        fe_plan_options_default(&o);
        FeStatus st = fe_infer_shapes(&g_g);
        if (st == FE_OK) st = fe_plan_memory_ws(&g_g, &g_plan, &o, &g_ws);
        if (st == FE_OK) st = fe_plan_verify(&g_g, &g_plan);
        size_t n = 0;
        if (st == FE_OK) {
            FILE *f = tmpfile();
            if (!f) { CHECK(0, "tmpfile"); return; }
            st = fe_model_save(f, &g_g, &g_plan, tx, ty);
            const long len = ftell(f);
            rewind(f);
            if (st == FE_OK && len > 0 && (size_t)len <= sizeof g_femd && fread(g_femd, 1, (size_t)len, f) == (size_t)len)
                n = (size_t)len;
            fclose(f);
        }
        FeArena wa, aa;
        fe_arena_init(&wa, g_lbuf, sizeof g_lbuf);
        if (st == FE_OK) st = n ? fe_model_load_mem(g_femd, n, &wa, &g_m) : FE_ERR_IO;
        FeTensor *x = fe_tensor_alloc(DT[d].dt, 3, s), *y = fe_tensor_alloc(DT[d].dt, 2, os);
        if (!x || !y) { fe_tensor_free(x); fe_tensor_free(y); CHECK(0, "alloc"); return; }
        for (size_t i = 0; i < x->nbytes; i++) ((unsigned char *)x->data)[i] = (unsigned char)(i * 29 + d);
        memset(y->data, 0xA5, y->nbytes);
        fe_arena_init(&aa, g_abuf, sizeof g_abuf);
        if (st == FE_OK) st = fe_model_run(&g_m, &wa, &aa, x, y);
        CHECK(st == FE_OK && !memcmp(x->data, y->data, x->nbytes), "%s FEMD compile/load/run: status %d", DT[d].name,
              (int)st);
        fe_tensor_free(x); fe_tensor_free(y);
    }
    /* the compile path with an overflowing declared input: refused at
     * inference, before planning or writing (before: plan FE_OK with 64 or 0
     * bytes, fe_model_save FE_OK, the artifact unloadable) */
    const int bad[] = {4, 1073741825};
    int tx, ty;
    build(DTYPE_FLOAT32, 2, bad, &tx, &ty);
    const FeStatus st = fe_infer_shapes(&g_g);
    CHECK(st == FE_ERR_SHAPE && g_g.tensors[ty].ndim == 0, "compile path [4,1073741825]: inference %d", (int)st);
}

/* ---- ONNX: declared value_info dims through the real importer ---------------- */
static size_t vput(unsigned char *b, uint64_t v) {
    size_t n = 0;
    do { unsigned char c = v & 0x7F; v >>= 7; b[n++] = (unsigned char)(c | (v ? 0x80 : 0)); } while (v);
    return n;
}
static size_t fbytes(unsigned char *b, int field, const unsigned char *p, size_t len) {
    size_t n = vput(b, (uint64_t)(field << 3 | 2));
    n += vput(b + n, len);
    memcpy(b + n, p, len);
    return n + len;
}
static size_t fstr(unsigned char *b, int field, const char *s) {
    return fbytes(b, field, (const unsigned char *)s, strlen(s));
}
static size_t fint(unsigned char *b, int field, uint64_t v) {
    size_t n = vput(b, (uint64_t)(field << 3));
    return n + vput(b + n, v);
}
/* the same bytes as harness/new8fix/mk_flatten_onnx.py: x [dims] -> Flatten -> y */
static size_t mk_onnx(unsigned char *out, int nd, const int *dims) {
    unsigned char shape[128], tt[160], tp[180], vx[200], vy[64], nd_[64], gr[512], op[16];
    size_t ns = 0;
    for (int d = 0; d < nd; d++) {
        unsigned char dim[16];
        size_t k = fint(dim, 1, (uint64_t)dims[d]);
        ns += fbytes(shape + ns, 1, dim, k);
    }
    size_t nt = fint(tt, 1, 1);
    nt += fbytes(tt + nt, 2, shape, ns);
    size_t np = fbytes(tp, 1, tt, nt);
    size_t nx = fstr(vx, 1, "x");
    nx += fbytes(vx + nx, 2, tp, np);
    unsigned char ytt[8];
    size_t nyt = fint(ytt, 1, 1);
    unsigned char ytp[16];
    size_t nytp = fbytes(ytp, 1, ytt, nyt);
    size_t ny = fstr(vy, 1, "y");
    ny += fbytes(vy + ny, 2, ytp, nytp);
    size_t nn = fstr(nd_, 1, "x");
    nn += fstr(nd_ + nn, 2, "y");
    nn += fstr(nd_ + nn, 3, "flatten");
    nn += fstr(nd_ + nn, 4, "Flatten");
    size_t ng = fbytes(gr, 1, nd_, nn);
    ng += fstr(gr + ng, 2, "new8_flatten");
    ng += fbytes(gr + ng, 11, vx, nx);
    ng += fbytes(gr + ng, 12, vy, ny);
    size_t no = fstr(op, 1, "");
    no += fint(op + no, 2, 13);
    size_t n = fint(out, 1, 7);
    n += fbytes(out + n, 8, op, no);
    n += fbytes(out + n, 7, gr, ng);
    return n;
}
static FeStatus onnx_load(const char *path, int nd, const int *dims) {
    unsigned char buf[1024];
    const size_t n = mk_onnx(buf, nd, dims);
    FILE *f = fopen(path, "wb");
    if (!f) return FE_ERR_IO;
    const int wr = fwrite(buf, 1, n, f) == n;
    fclose(f);
    if (!wr) { remove(path); return FE_ERR_IO; }
    FeArena wa;
    fe_arena_init(&wa, g_wabuf, sizeof g_wabuf);
    fe_graph_init(&g_g);
    const FeStatus s = fe_onnx_load(&g_g, &wa, path);
    remove(path);
    return s;
}
static void case_onnx(void) {
    /* the encoder reproduces the reproducer's file byte for byte */
    static const unsigned char ok_bytes[] = {
        0x08, 0x07, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x0d, 0x3a, 0x4c, 0x0a, 0x18, 0x0a, 0x01, 0x78, 0x12, 0x01, 0x79,
        0x1a, 0x07, 0x66, 0x6c, 0x61, 0x74, 0x74, 0x65, 0x6e, 0x22, 0x07, 0x46, 0x6c, 0x61, 0x74, 0x74, 0x65, 0x6e,
        0x12, 0x0c, 0x6e, 0x65, 0x77, 0x38, 0x5f, 0x66, 0x6c, 0x61, 0x74, 0x74, 0x65, 0x6e, 0x5a, 0x17, 0x0a, 0x01,
        0x78, 0x12, 0x12, 0x0a, 0x10, 0x08, 0x01, 0x12, 0x0c, 0x0a, 0x02, 0x08, 0x02, 0x0a, 0x02, 0x08, 0x03, 0x0a,
        0x02, 0x08, 0x04, 0x62, 0x09, 0x0a, 0x01, 0x79, 0x12, 0x04, 0x0a, 0x02, 0x08, 0x01};
    unsigned char buf[1024];
    const int s_ok[] = {2, 3, 4};
    const size_t n = mk_onnx(buf, 3, s_ok);
    CHECK(n == sizeof ok_bytes && !memcmp(buf, ok_bytes, n), "encoder bytes differ from repro ok.onnx (%zu)", n);
    FeStatus st = onnx_load("tests/test_new8_ok.tmp.onnx", 3, s_ok);
    const int yi = st == FE_OK ? find_tensor("y") : -1;
    CHECK(st == FE_OK && yi >= 0 && g_g.tensors[yi].ndim == 2 && g_g.tensors[yi].shape[0] == 2 &&
              g_g.tensors[yi].shape[1] == 12,
          "ONNX [2,3,4] Flatten: load %d", (int)st);
    static const int bad[][2] = {{4, 1073741825}, {65536, 65536}, {2, 1431655766}};
    for (int k = 0; k < 3; k++) {
        st = onnx_load("tests/test_new8_bad.tmp.onnx", 2, bad[k]);
        CHECK(st == FE_ERR_SHAPE, "ONNX [%d,%d] Flatten: load %d (want FE_ERR_SHAPE)", bad[k][0], bad[k][1], (int)st);
    }
    const int big_ok[] = {1, INT_MAX};       /* count INT_MAX: 64-bit accepts, 32-bit size_t refuses */
    st = onnx_load("tests/test_new8_big.tmp.onnx", 2, big_ok);
    const int want_ok = ref_flatten(DTYPE_FLOAT32, 2, big_ok).ok;
    CHECK(want_ok ? st == FE_OK : st == FE_ERR_SHAPE, "ONNX [1,INT_MAX] float32: load %d (size_t %u bits)", (int)st,
          (unsigned)(sizeof(size_t) * 8));
}

/* ---- 15/16. NEW-6: dtype carried, invalid dtypes carried and still counted --- */
static void case_dtypes(void) {
    const int s[] = {2, 3, 4};
    for (int d = 0; d < N_DT; d++) infer_case(DT[d].dt, 3, s, "NEW-6 dtype");
    const int bad[] = {7, 99};
    for (int b = 0; b < 2; b++) {
        int tx, ty;
        build((FeDtype)bad[b], 3, s, &tx, &ty);
        const FeStatus st = fe_infer_shapes(&g_g);
        CHECK(st == FE_OK && g_g.tensors[ty].dtype == (FeDtype)bad[b] && g_g.tensors[ty].shape[1] == 12,
              "invalid dtype %d carried: status %d dtype %d", bad[b], (int)st, (int)g_g.tensors[ty].dtype);
        const int ovf[] = {4, 1073741825};
        infer_case((FeDtype)bad[b], 2, ovf, "invalid dtype, overflowing count");
        const int at[] = {1, INT_MAX};
        infer_case((FeDtype)bad[b], 2, at, "invalid dtype, count INT_MAX");
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("test_new8_flatten_overflow: size_t %u bits, int %u bits\n", (unsigned)(sizeof(size_t) * 8),
           (unsigned)(sizeof(int) * 8));
    const char *g = argc > 1 ? argv[1] : "all";
    const int all = !strcmp(g, "all");
    if (all || !strcmp(g, "valid"))     case_valid();
    if (all || !strcmp(g, "axes"))      case_axes();
    if (all || !strcmp(g, "zero"))      case_zero();
    if (all || !strcmp(g, "large"))     case_large();
    if (all || !strcmp(g, "intmax"))    case_intmax();
    if (all || !strcmp(g, "sizet"))     case_sizet();
    if (all || !strcmp(g, "wrap"))      case_wrap();
    if (all || !strcmp(g, "negative"))  case_negative();
    if (all || !strcmp(g, "unchanged")) case_unchanged();
    if (all || !strcmp(g, "optimize"))  case_optimize();
    if (all || !strcmp(g, "fold"))      case_fold();
    if (all || !strcmp(g, "engine"))    case_engine();
    if (all || !strcmp(g, "femd"))      case_femd();
    if (all || !strcmp(g, "onnx"))      case_onnx();
    if (all || !strcmp(g, "dtypes"))    case_dtypes();
    if (g_cases == 0) { printf("FAIL: unknown group '%s'\n", g); return 1; }
    printf("%s test_new8_flatten_overflow %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
