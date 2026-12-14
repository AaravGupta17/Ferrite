/*
 * tests/test_a2_plan_size.c — A2: a planned tensor's byte size must be
 * representable by the plan (FeTensorLifetime.size_bytes, an int) and by the
 * FEMD format (a 32-bit field the loader caps at INT32_MAX), i.e. at most
 * FE_PLAN_MAX_TENSOR_BYTES, before a plan is accepted.
 *
 * The defect: the planner formed each size as an unchecked size_t product and
 * cast it to int. A 2^31-byte float32 tensor planned as -2^31 (arena total
 * 18446744071562067968 B), 4x268435456 float32 (2^32 B) as 0, 46340x46340 as
 * -468992; fe_plan_verify passed, fe_model_save wrote it, ferrite_compile
 * exited 0, and only fe_model_load refused the artifact (logs/a2/
 * repro_prefix.txt). 2^31 - 4 bytes was, and must stay, accepted.
 *
 * Expectations come from an independent reference (64-bit products with an
 * overflow flag, this build's SIZE_MAX): a planned tensor is accepted when
 * its count and strides fit int, its bytes fit size_t and INT32_MAX, and the
 * plan's aligned buffer sizes plus the arena's tensor headers fit size_t --
 * so a 32-bit build checks its own limits. Everything above a few KiB is
 * metadata only: no large buffer is ever allocated.
 *
 *   test_a2_plan_size [group [ferrite_compile outdir]]
 *       groups: boundary invalid larger paths align control cli
 *       (default all; cli needs the ferrite_compile path and an outdir)
 */
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/wait.h>
#endif

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../planner/memory_planner.h"
#include "../runtime/model_ser.h"

#ifndef FERRITE_PLANNER_ALIGN
#define FERRITE_PLANNER_ALIGN 64
#endif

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

static FeGraph g_g;
static FePlan g_plan;
static const FePlan g_zero_plan;
static FePlanWorkspace g_ws;
static FeModel g_m;
static unsigned char g_femd[1 << 14];
static unsigned char g_lbuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_abuf[1 << 16] __attribute__((aligned(64)));

#define F32_MAX_OK 536870911   /* 536870911 * 4 = 2147483644 = 2^31 - 4 */
#define F32_FIRST_BAD 536870912 /* 2^31 bytes */

/* ---- independent reference ------------------------------------------------ */

static uint64_t elem_size(FeDtype dt) {
    switch (dt) {
    case DTYPE_FLOAT32: case DTYPE_INT32: return 4;
    case DTYPE_FLOAT64: return 8;
    case DTYPE_FLOAT16: case DTYPE_BFLOAT16: case DTYPE_INT16: return 2;
    case DTYPE_INT8: return 1;
    default: return 0;
    }
}

/* Bytes of a planned tensor if the plan can hold it, else -1. */
static int64_t ref_tensor_bytes(FeDtype dt, int nd, const int *s) {
    const uint64_t es = elem_size(dt);
    if (!es || nd < 1 || nd > FERRITE_MAX_DIMS) return -1;
    uint64_t c = 1;
    for (int d = 0; d < nd; d++) {
        if (s[d] < 0) return -1;
        if (s[d] == 0) { c = 0; break; }
        if (c > (uint64_t)INT_MAX / (uint64_t)s[d]) return -1;
        c *= (uint64_t)s[d];
    }
    const uint64_t b = c * es;                  /* c <= 2^31, es <= 8 */
    if (b > (uint64_t)SIZE_MAX || b > (uint64_t)INT32_MAX) return -1;
    return (int64_t)b;
}

static uint64_t ref_align(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

/* Expected status of a plan with n_buf buffers of `bytes` each (aligned to
 * a) and n_lt lifetimes, given every tensor was representable. */
static FeStatus ref_plan_status(int64_t bytes, uint64_t a, int n_buf, int n_lt) {
    if (bytes < 0) return FE_ERR_SHAPE;
    const uint64_t hdr = (uint64_t)(_Alignof(FeTensor) - 1) + (uint64_t)n_lt * sizeof(FeTensor);
    const uint64_t one = ref_align((uint64_t)bytes, a);
    const uint64_t sum = one * (uint64_t)n_buf;  /* <= 2 * 2^31: no wrap in 64 bits */
    return sum + hdr <= (uint64_t)SIZE_MAX ? FE_OK : FE_ERR_BOUNDS;
}

static void fmt(char *b, size_t n, int nd, const int *s) {
    size_t k = (size_t)snprintf(b, n, "[");
    for (int d = 0; d < nd && k < n; d++)
        k += (size_t)snprintf(b + k, n - k, d ? ",%d" : "%d", s[d]);
    if (k < n) snprintf(b + k, n - k, "]");
}

/* ---- graphs (metadata only) ---------------------------------------------- */

/* INPUT x [xs] -> op -> y [ys]; shapes set directly, nothing allocated. */
static void build(FeDtype dt, FeOpType op, int xnd, const int *xs, int ynd, const int *ys,
                  int *tx, int *ty) {
    fe_graph_init(&g_g);
    *tx = fe_graph_add_tensor(&g_g, "x", dt, xnd, xs, 0);
    *ty = fe_graph_add_tensor(&g_g, "y", dt, ynd, ys, 0);
    fe_graph_add_node(&g_g, "input", FE_OP_INPUT, NULL, 0, tx, 1);
    fe_graph_add_node(&g_g, "op", op, tx, 1, ty, 1);
    fe_graph_topo_sort(&g_g);
}

/* The planner entry points and option sets. x is a planned lifetime on
 * every path (the INPUT node's output: v1 plans every node output, v2 also
 * through plan_input); in_place: a float32 RELU/FLATTEN shares x's buffer. */
enum { P_V1_LEGACY, P_V1_OPTS, P_V2_WS, P_V2_EX, P_V2_SFF, P_V2_NOINPLACE, P_V2_NOPLANINPUT, P_V2_BUDGET,
       P_V2_ALIGN4, N_PATHS };
static const struct { const char *name; int in_place; uint64_t align; } PATH[N_PATHS] = {
    {"fe_plan_memory (v1)", 0, FERRITE_PLANNER_ALIGN},
    {"ws v1 options", 0, FERRITE_PLANNER_ALIGN},
    {"ws default (v2)", 1, FERRITE_PLANNER_ALIGN},
    {"fe_plan_memory_ex", 1, FERRITE_PLANNER_ALIGN},
    {"ws size-first-fit", 1, FERRITE_PLANNER_ALIGN},
    {"ws no in-place", 0, FERRITE_PLANNER_ALIGN},
    {"ws no plan_input", 1, FERRITE_PLANNER_ALIGN},
    {"ws budget search", 1, FERRITE_PLANNER_ALIGN},
    {"ws align 4", 1, 4},
};

static FeStatus run_path(int p) {
    FePlanOptions o;
    fe_plan_options_default(&o);
    switch (p) {
    case P_V1_LEGACY: return fe_plan_memory(&g_g, &g_plan);
    case P_V1_OPTS: fe_plan_options_v1(&o); break;
    case P_V2_EX: return fe_plan_memory_ex(&g_g, &g_plan, &o);
    case P_V2_SFF: o.algorithm = FE_PLAN_SIZE_FIRST_FIT; break;
    case P_V2_NOINPLACE: o.in_place = 0; break;
    case P_V2_NOPLANINPUT: o.plan_input = 0; break;
    case P_V2_BUDGET: o.budget_bytes = SIZE_MAX; break;
    case P_V2_ALIGN4: o.align = 4; break;
    default: break;
    }
    return fe_plan_memory_ws(&g_g, &g_plan, &o, &g_ws);
}

/* Save the plan as FEMD and load it back into g_m (weight arena over
 * g_lbuf, re-initialised here); returns the save or load status. */
static FeArena g_wa;
static FeStatus save_load(int tx, int ty) {
    FILE *f = tmpfile();
    if (!f) return FE_ERR_IO;
    FeStatus st = fe_model_save(f, &g_g, &g_plan, tx, ty);
    const long len = ftell(f);
    rewind(f);
    size_t n = 0;
    if (st == FE_OK && len > 0 && (size_t)len <= sizeof g_femd &&
        fread(g_femd, 1, (size_t)len, f) == (size_t)len)
        n = (size_t)len;
    fclose(f);
    if (st != FE_OK) return st;
    if (!n) return FE_ERR_IO;
    fe_arena_init(&g_wa, g_lbuf, sizeof g_lbuf);
    return fe_model_load_mem(g_femd, n, &g_wa, &g_m);
}

static int lifetime_of(const FePlan *p, int tidx) {
    for (int i = 0; i < p->n_lifetimes; i++)
        if (p->lifetimes[i].tensor_idx == tidx) return i;
    return -1;
}

/* One graph through one planner path, against the reference. x and y are
 * both planned; RELU/FLATTEN share x's buffer only for float32 with
 * in_place and equal sizes. */
static void plan_case(const char *what, FeDtype dt, FeOpType op, int xnd, const int *xs, int ynd,
                      const int *ys, int p, int also_load) {
    char sx[96], sy[96];
    fmt(sx, sizeof sx, xnd, xs);
    fmt(sy, sizeof sy, ynd, ys);
    int tx, ty;
    build(dt, op, xnd, xs, ynd, ys, &tx, &ty);
    const int64_t bx = ref_tensor_bytes(dt, xnd, xs);
    const int64_t by = ref_tensor_bytes(dt, ynd, ys);
    FeStatus want;
    if (bx < 0 || by < 0) {
        want = FE_ERR_SHAPE;
    } else {
        const int share = PATH[p].in_place && dt == DTYPE_FLOAT32 && bx == by;
        const int64_t big = bx > by ? bx : by;
        want = ref_plan_status(big, PATH[p].align, share ? 1 : 2, 2);
    }
    memset(&g_plan, 0x5A, sizeof g_plan);           /* poison: a refusal must clear it */
    const FeStatus st = run_path(p);
    CHECK(st == want, "%s %s->%s via %s: status %d (want %d)", what, sx, sy, PATH[p].name, (int)st, (int)want);
    if (st != FE_OK) {
        CHECK(!memcmp(&g_plan, &g_zero_plan, sizeof g_plan), "%s via %s: refused plan not cleared", what,
              PATH[p].name);
        FePlanBuffer pb[4];
        if (p != P_V1_LEGACY && p != P_V2_EX)
            CHECK(fe_plan_workspace_buffers(&g_ws, pb, 4) == 0, "%s via %s: buffers published on refusal", what,
                  PATH[p].name);
        return;
    }
    const int ly = lifetime_of(&g_plan, ty);
    CHECK(ly >= 0 && g_plan.lifetimes[ly].size_bytes == (int)by, "%s via %s: y size_bytes %d (want %lld)", what,
          PATH[p].name, ly >= 0 ? g_plan.lifetimes[ly].size_bytes : -1, (long long)by);
    CHECK(fe_plan_verify(&g_g, &g_plan) == FE_OK, "%s via %s: plan does not verify", what, PATH[p].name);
    CHECK(g_plan.total_activation_bytes >= (size_t)by, "%s via %s: total %zu < %lld", what, PATH[p].name,
          g_plan.total_activation_bytes, (long long)by);
    if (!also_load) return;
    const FeStatus ls = save_load(tx, ty);
    CHECK(ls == FE_OK, "%s via %s: save/load %d", what, PATH[p].name, (int)ls);
    if (ls == FE_OK) {
        const int ml = lifetime_of(&g_m.plan, g_m.out_tidx);
        CHECK(ml >= 0 && g_m.plan.lifetimes[ml].size_bytes == (int)by,
              "%s via %s: loaded y size_bytes %d (want %lld)", what, PATH[p].name,
              ml >= 0 ? g_m.plan.lifetimes[ml].size_bytes : -1, (long long)by);
    }
}

static void all_paths(const char *what, FeDtype dt, FeOpType op, int nd, const int *s, int also_load) {
    for (int p = 0; p < N_PATHS; p++) plan_case(what, dt, op, nd, s, nd, s, p, also_load);
}

/* ---- groups --------------------------------------------------------------- */

/* A: the largest size every stage represents is accepted, planned, saved
 * and loaded, on every planner path. */
static void case_boundary(void) {
    const int f32[2] = {1, F32_MAX_OK};
    all_paths("f32 2^31-4 B relu", DTYPE_FLOAT32, FE_OP_RELU, 2, f32, 1);
    all_paths("f32 2^31-4 B flatten", DTYPE_FLOAT32, FE_OP_FLATTEN, 2, f32, 1);
    const int f32b[3] = {4, 7, 19173961};          /* 536870908 el: 2^31 - 16 B, rank 3 */
    all_paths("f32 2^31-16 B rank 3", DTYPE_FLOAT32, FE_OP_RELU, 3, f32b, 0);
    /* INT32_MAX itself: 2^31 - 1 int8 elements (count INT_MAX). Not in place
     * (int8), so x and y are two 2^31-byte buffers: accepted on 64-bit,
     * FE_ERR_BOUNDS where size_t is 32-bit (reference). The float32 maximum
     * needs two buffers too on the v1 and no-in-place paths. */
    const int i8[2] = {1, INT_MAX};
    all_paths("int8 INT32_MAX B flatten", DTYPE_INT8, FE_OP_FLATTEN, 2, i8, 1);
    const int f64[2] = {1, 268435455};             /* 2^31 - 8 B */
    all_paths("f64 2^31-8 B flatten", DTYPE_FLOAT64, FE_OP_FLATTEN, 2, f64, 1);
}

/* B: the first size above it is refused, with no plan, on every path. */
static void case_invalid(void) {
    const int f32[2] = {1, F32_FIRST_BAD};
    all_paths("f32 2^31 B relu", DTYPE_FLOAT32, FE_OP_RELU, 2, f32, 0);
    all_paths("f32 2^31 B flatten", DTYPE_FLOAT32, FE_OP_FLATTEN, 2, f32, 0);
    const int f32b[2] = {2, 268435456};            /* 2^31 B, another factorisation */
    all_paths("f32 2^31 B [2,2^28]", DTYPE_FLOAT32, FE_OP_RELU, 2, f32b, 0);
    const int f32c[1] = {F32_FIRST_BAD};           /* rank 1 */
    all_paths("f32 2^31 B rank 1", DTYPE_FLOAT32, FE_OP_RELU, 1, f32c, 0);
    const int i16[2] = {1, 1073741824};            /* 2^31 B int16 */
    all_paths("int16 2^31 B", DTYPE_INT16, FE_OP_FLATTEN, 2, i16, 0);
    const int f64[2] = {1, 268435456};             /* 2^31 B float64 */
    all_paths("f64 2^31 B", DTYPE_FLOAT64, FE_OP_FLATTEN, 2, f64, 0);
}

/* C: larger sizes, including counts that fit int whose bytes do not. */
static void case_larger(void) {
    static const struct { int nd; int s[3]; const char *what; } C[] = {
        {2, {46340, 46340}, "46340x46340 (8.59 GB)"},
        {2, {4, 268435456}, "4x268435456 (2^32 B, int cast gave 0)"},
        {2, {1, INT_MAX}, "count INT_MAX (8.6 GB)"},
        {2, {65536, 16384}, "2^30 el (2^32 B)"},
        {3, {2, 2, 268435456}, "rank 3, 2^33 B"},
        {2, {4, 1073741825}, "count above INT_MAX (planned unchecked before)"},
        {2, {-4, 4}, "negative extent"},
    };
    for (size_t i = 0; i < sizeof C / sizeof C[0]; i++) {
        all_paths(C[i].what, DTYPE_FLOAT32, FE_OP_RELU, C[i].nd, C[i].s, 0);
    }
    /* rank 0: fe_shape_bytes refuses it (the loader already did) */
    const int z[1] = {0};
    for (int p = 0; p < N_PATHS; p++) plan_case("rank 0 output", DTYPE_FLOAT32, FE_OP_RELU, 2, (const int[]){1, 4},
                                                0, z, p, 0);
}

/* The check is on every lifetime: only the input too large (y small, shapes
 * set directly), and only the output too large. */
static void case_paths(void) {
    const int big[2] = {1, F32_FIRST_BAD}, small[2] = {1, 4};
    for (int p = 0; p < N_PATHS; p++) {
        plan_case("input only too large", DTYPE_FLOAT32, FE_OP_RELU, 2, big, 2, small, p, 0);
        plan_case("output only too large", DTYPE_FLOAT32, FE_OP_RELU, 2, small, 2, big, p, 0);
    }
}

/* The sum of aligned buffer sizes must fit size_t: an alignment of half the
 * address space gives each buffer 2^(w-1) bytes, so two buffers wrap (and
 * did, unchecked), one does not. Architecture-independent. */
static void case_align(void) {
    const int s[2] = {1, 4};
    int tx, ty;
    for (int inplace = 0; inplace <= 1; inplace++) {
        build(DTYPE_FLOAT32, FE_OP_RELU, 2, s, 2, s, &tx, &ty);
        FePlanOptions o;
        fe_plan_options_default(&o);
        o.align = (SIZE_MAX >> 1) + 1;
        o.in_place = inplace;
        memset(&g_plan, 0x5A, sizeof g_plan);
        const FeStatus st = fe_plan_memory_ws(&g_g, &g_plan, &o, &g_ws);
        if (inplace) {
            CHECK(st == FE_OK && fe_plan_verify(&g_g, &g_plan) == FE_OK &&
                      g_plan.total_activation_bytes == (SIZE_MAX >> 1) + 1,
                  "align 2^(w-1), one buffer: status %d total %zu", (int)st, g_plan.total_activation_bytes);
        } else {
            CHECK(st == FE_ERR_BOUNDS, "align 2^(w-1), two buffers: status %d (want FE_ERR_BOUNDS)", (int)st);
            CHECK(!memcmp(&g_plan, &g_zero_plan, sizeof g_plan), "align 2^(w-1): refused plan not cleared");
        }
    }
}

/* E: a modest model plans, saves, loads and runs on every path. */
static void case_control(void) {
    const int s[2] = {3, 4};
    for (int p = 0; p < N_PATHS; p++) {
        int tx, ty;
        build(DTYPE_FLOAT32, FE_OP_RELU, 2, s, 2, s, &tx, &ty);
        FeStatus st = run_path(p);
        CHECK(st == FE_OK, "control via %s: plan %d", PATH[p].name, (int)st);
        if (st != FE_OK) continue;
        CHECK(fe_plan_verify(&g_g, &g_plan) == FE_OK, "control via %s: verify", PATH[p].name);
        st = save_load(tx, ty);
        CHECK(st == FE_OK, "control via %s: save/load %d", PATH[p].name, (int)st);
        if (st != FE_OK) continue;
        FeTensor *x = fe_tensor_alloc(DTYPE_FLOAT32, 2, s), *y = fe_tensor_alloc(DTYPE_FLOAT32, 2, s);
        if (!x || !y) { fe_tensor_free(x); fe_tensor_free(y); CHECK(0, "alloc"); return; }
        for (int i = 0; i < 12; i++) ((float *)x->data)[i] = (float)(i - 5);
        FeArena aa;
        fe_arena_init(&aa, g_abuf, sizeof g_abuf);
        st = fe_model_run(&g_m, &g_wa, &aa, x, y);
        int ok = st == FE_OK;
        for (int i = 0; ok && i < 12; i++) ok = ((float *)y->data)[i] == (i < 5 ? 0.0f : (float)(i - 5));
        CHECK(ok, "control via %s: run %d / relu output wrong", PATH[p].name, (int)st);
        fe_tensor_free(x);
        fe_tensor_free(y);
    }
}

/* ---- cli: the real ferrite_compile on hand-encoded ONNX -------------------- */

static size_t vput(unsigned char *b, uint64_t v) {
    size_t n = 0;
    do { unsigned char c = v & 0x7F; v >>= 7; b[n++] = (unsigned char)(c | (v ? 0x80 : 0)); } while (v);
    return n;
}
static size_t fbytes(unsigned char *b, int field, const unsigned char *p, size_t len) {
    size_t n = vput(b, (uint64_t)(field << 3 | 2));
    n += vput(b + n, len);
    memmove(b + n, p, len);
    return n + len;
}
static size_t fstr(unsigned char *b, int field, const char *s) {
    return fbytes(b, field, (const unsigned char *)s, strlen(s));
}
static size_t fint(unsigned char *b, int field, uint64_t v) {
    size_t n = vput(b, (uint64_t)(field << 3));
    return n + vput(b + n, v);
}
/* nd 0: no declared shape (left to inference). */
static size_t value_info(unsigned char *out, const char *name, int nd, const int *dims) {
    unsigned char shape[160], tt[200], tp[220];
    size_t ns = 0;
    for (int d = 0; d < nd; d++) {
        unsigned char dim[16];
        size_t k = fint(dim, 1, (uint64_t)dims[d]);
        ns += fbytes(shape + ns, 1, dim, k);
    }
    size_t nt = fint(tt, 1, 1);
    if (nd) nt += fbytes(tt + nt, 2, shape, ns);
    size_t np = fbytes(tp, 1, tt, nt);
    size_t n = fstr(out, 1, name);
    return n + fbytes(out + n, 2, tp, np);
}
/* x [xd] -> Relu|Flatten -> y [yd, or undeclared when ynd == 0]. */
static int write_model(const char *path, const char *op, int xnd, const int *xd, int ynd, const int *yd) {
    unsigned char gr[1024], nb[128], vx[256], vy[256], opset[16], buf[1400];
    size_t n = fstr(nb, 1, "x");
    n += fstr(nb + n, 2, "y");
    n += fstr(nb + n, 3, "n0");
    n += fstr(nb + n, 4, op);
    size_t ng = fbytes(gr, 1, nb, n);
    ng += fstr(gr + ng, 2, "a2");
    ng += fbytes(gr + ng, 11, vx, value_info(vx, "x", xnd, xd));
    ng += fbytes(gr + ng, 12, vy, value_info(vy, "y", ynd, yd));
    size_t no = fstr(opset, 1, "");
    no += fint(opset + no, 2, 13);
    size_t m = fint(buf, 1, 7);
    m += fbytes(buf + m, 8, opset, no);
    m += fbytes(buf + m, 7, gr, ng);
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    const int ok = fwrite(buf, 1, m, f) == m;
    fclose(f);
    return ok;
}

static const char *g_exe, *g_dir;

static int run_cli(const char *tag, const char *model, const char *extra) {
    char cmd[2048], out[600], log[600];
    snprintf(out, sizeof out, "%s/a2_%s.femd", g_dir, tag);
    snprintf(log, sizeof log, "%s/a2_%s.log", g_dir, tag);
    remove(out);
    remove(log);
    snprintf(cmd, sizeof cmd, "\"%s\" \"%s\" \"%s\" %s > \"%s\" 2>&1", g_exe, model, out, extra ? extra : "", log);
#if defined(_WIN32)
    char wcmd[2100];
    snprintf(wcmd, sizeof wcmd, "\"%s\"", cmd);   /* cmd.exe strips one pair of quotes */
    int r = system(wcmd);
#else
    int r = system(cmd);
    r = WIFEXITED(r) ? WEXITSTATUS(r) : 256 + r;
#endif
    fflush(stdout);
    return r;
}

static int file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static int log_has(const char *tag, const char *needle) {
    char log[600], line[1024];
    snprintf(log, sizeof log, "%s/a2_%s.log", g_dir, tag);
    FILE *f = fopen(log, "rb");
    if (!f) return 0;
    int hit = 0;
    while (!hit && fgets(line, sizeof line, f)) hit = strstr(line, needle) != NULL;
    fclose(f);
    return hit;
}

#define BY_PLANNER "memory planning failed"
static void cli_refused_by(const char *tag, const char *model, const char *extra, const char *msg) {
    const int r = run_cli(tag, model, extra);
    char out[600];
    snprintf(out, sizeof out, "%s/a2_%s.femd", g_dir, tag);
    CHECK(r == 1, "cli %s: exit %d (want 1)", tag, r);
    CHECK(!file_exists(out), "cli %s: artifact written", tag);
    CHECK(log_has(tag, msg), "cli %s: not refused with '%s'", tag, msg);
    CHECK(!log_has(tag, "plan: data"), "cli %s: a plan was reported", tag);
    CHECK(!log_has(tag, "runtime error") && !log_has(tag, "Sanitizer"), "cli %s: sanitizer report", tag);
}
static void cli_refused(const char *tag, const char *model, const char *extra) {
    cli_refused_by(tag, model, extra, BY_PLANNER);
}

/* Compiles and the artifact loads with the expected shapes and y lifetime
 * bytes; run (iota -> relu/flatten copy) only when small. */
static void cli_ok(const char *tag, const char *model, const char *extra, int nd, const int *ins, int ond,
                   const int *outs, int64_t ybytes, int do_run) {
    const int r = run_cli(tag, model, extra);
    char out[600];
    snprintf(out, sizeof out, "%s/a2_%s.femd", g_dir, tag);
    CHECK(r == 0, "cli %s: exit %d (want 0)", tag, r);
    FILE *f = fopen(out, "rb");
    CHECK(f != NULL, "cli %s: no artifact", tag);
    if (!f) return;
    FeArena wa;
    fe_arena_init(&wa, g_lbuf, sizeof g_lbuf);
    const FeStatus ls = fe_model_load(f, &wa, &g_m);
    fclose(f);
    CHECK(ls == FE_OK, "cli %s: fe_model_load %d", tag, (int)ls);
    if (ls != FE_OK) return;
    const FeTensorEntry *ie = &g_m.graph.tensors[g_m.in_tidx], *oe = &g_m.graph.tensors[g_m.out_tidx];
    int okin = ie->ndim == nd, okout = oe->ndim == ond;
    for (int d = 0; okin && d < nd; d++) okin = ie->shape[d] == ins[d];
    for (int d = 0; okout && d < ond; d++) okout = oe->shape[d] == outs[d];
    CHECK(okin && okout, "cli %s: artifact shapes wrong", tag);
    const int ml = lifetime_of(&g_m.plan, g_m.out_tidx);
    CHECK(ml >= 0 && g_m.plan.lifetimes[ml].size_bytes == (int)ybytes, "cli %s: y size_bytes %d (want %lld)", tag,
          ml >= 0 ? g_m.plan.lifetimes[ml].size_bytes : -1, (long long)ybytes);
    if (!do_run || !okin || !okout) return;
    FeTensor *x = fe_tensor_alloc(DTYPE_FLOAT32, nd, ins), *y = fe_tensor_alloc(DTYPE_FLOAT32, ond, outs);
    CHECK(x && y, "cli %s: alloc", tag);
    if (x && y) {
        const int n = fe_tensor_numel(x);
        for (int i = 0; i < n; i++) ((float *)x->data)[i] = (float)i;
        FeArena aa;
        fe_arena_init(&aa, g_abuf, sizeof g_abuf);
        const FeStatus rs = fe_model_run(&g_m, &wa, &aa, x, y);
        int same = rs == FE_OK && fe_tensor_numel(y) == n;
        for (int i = 0; same && i < n; i++) same = ((const float *)y->data)[i] == (float)i;
        CHECK(same, "cli %s: run %d / output differs from input", tag, (int)rs);
    }
    fe_tensor_free(x);
    fe_tensor_free(y);
}

static void case_cli(void) {
    if (!g_exe || !g_dir) {
        printf("SKIP cli: no ferrite_compile path / outdir given (NOT RUN)\n");
        return;
    }
    static const struct { const char *tag, *op; int xnd, xd[3], ynd, yd[3]; } M[] = {
        {"relu_ok", "Relu", 2, {1, F32_MAX_OK}, 0, {0}},                 /* y inferred */
        {"flat_ok", "Flatten", 2, {1, F32_MAX_OK}, 0, {0}},
        {"relu_ok_ydecl", "Relu", 2, {1, F32_MAX_OK}, 2, {1, F32_MAX_OK}}, /* y declared */
        {"relu_bad", "Relu", 2, {1, F32_FIRST_BAD}, 0, {0}},
        {"flat_bad", "Flatten", 2, {1, F32_FIRST_BAD}, 0, {0}},
        {"relu_bad_ydecl", "Relu", 2, {1, F32_FIRST_BAD}, 2, {1, F32_FIRST_BAD}},
        {"relu_ydecl_only_bad", "Relu", 2, {1, 4}, 2, {1, F32_FIRST_BAD}}, /* only the declared output */
        {"relu_46340sq", "Relu", 2, {46340, 46340}, 0, {0}},
        {"relu_4x2p28", "Relu", 2, {4, 268435456}, 0, {0}},
        {"relu_2x2p28", "Relu", 2, {2, 268435456}, 0, {0}},
        {"relu_dyn", "Relu", 2, {0, 4}, 0, {0}},                         /* --in-shape */
        {"flat_dyn", "Flatten", 2, {0, 4}, 0, {0}},
        {"relu_small", "Relu", 2, {3, 4}, 0, {0}},
    };
    char path[sizeof M / sizeof M[0]][600];
    int wrote = 1;
    for (size_t i = 0; i < sizeof M / sizeof M[0]; i++) {
        snprintf(path[i], sizeof path[i], "%s/a2_%s.onnx", g_dir, M[i].tag);
        wrote &= write_model(path[i], M[i].op, M[i].xnd, M[i].xd, M[i].ynd, M[i].yd);
    }
    CHECK(wrote, "write cli models");
    enum { RELU_OK, FLAT_OK, RELU_OK_YD, RELU_BAD, FLAT_BAD, RELU_BAD_YD, YD_ONLY_BAD, SQ, X2P28, X2X2P28, RELU_DYN,
           FLAT_DYN, SMALL };
    const int okshape[2] = {1, F32_MAX_OK};
    const int64_t okb = 2147483644;
    /* B and C: refused by the planner (no FLATTEN needed; independent of the
     * NEW-8 rule and of --in-shape) */
    cli_refused("relu_2p31", path[RELU_BAD], NULL);
    cli_refused("flat_2p31", path[FLAT_BAD], NULL);
    cli_refused("relu_2p31_ydecl", path[RELU_BAD_YD], NULL);
    cli_refused("relu_2p31_ydecl_only", path[YD_ONLY_BAD], NULL);
    cli_refused("relu_2p31_v1", path[RELU_BAD], "--planner v1");
    cli_refused("relu_2p31_noplaninput", path[RELU_BAD], "--no-plan-input");
    cli_refused("relu_2p31_noinplace", path[RELU_BAD], "--no-inplace");
    cli_refused("relu_2p31_inshape", path[RELU_DYN], "--in-shape 1x536870912");
    /* Above 4 GiB, a 32-bit build's NEW-8B --in-shape check (fe_shape_bytes:
     * bytes beyond size_t) refuses before planning; refused either way. */
    const char *big_inshape = sizeof(size_t) > 4 ? BY_PLANNER : "--in-shape '";
    cli_refused("relu_46340sq", path[SQ], NULL);
    cli_refused_by("relu_46340sq_inshape", path[RELU_DYN], "--in-shape 46340x46340", big_inshape);
    cli_refused("relu_4x2p28", path[X2P28], NULL);
    cli_refused_by("flat_4x2p28_inshape", path[FLAT_DYN], "--in-shape 4x268435456", big_inshape);
    cli_refused("relu_2x2p28", path[X2X2P28], NULL);
    /* A: accepted, written, loads with the exact size (not run: 2 GiB) */
    cli_ok("relu_2p31m4", path[RELU_OK], NULL, 2, okshape, 2, okshape, okb, 0);
    cli_ok("flat_2p31m4", path[FLAT_OK], NULL, 2, okshape, 2, okshape, okb, 0);
    cli_ok("relu_2p31m4_ydecl", path[RELU_OK_YD], NULL, 2, okshape, 2, okshape, okb, 0);
    /* An imported graph has no INPUT node, so v1 plans y alone: one buffer */
    cli_ok("relu_2p31m4_v1", path[RELU_OK], "--planner v1", 2, okshape, 2, okshape, okb, 0);
    cli_ok("relu_2p31m4_inshape", path[RELU_DYN], "--in-shape 1x536870911", 2, okshape, 2, okshape, okb, 0);
    /* --no-inplace: x (planned input) and y are two 2^31-byte buffers, a
     * 2^32-byte arena, representable only where size_t is 64-bit
     * (reference); a 32-bit build refuses it in the planner */
    if (sizeof(size_t) > 4)
        cli_ok("relu_2p31m4_noinplace", path[RELU_OK], "--no-inplace", 2, okshape, 2, okshape, okb, 0);
    else
        cli_refused("relu_2p31m4_noinplace", path[RELU_OK], "--no-inplace");
    /* E: modest models compile, load and run */
    cli_ok("small", path[SMALL], NULL, 2, (const int[]){3, 4}, 2, (const int[]){3, 4}, 48, 1);
    cli_ok("small_inshape", path[FLAT_DYN], "--in-shape 2x3x4", 3, (const int[]){2, 3, 4}, 2,
           (const int[]){2, 12}, 96, 1);

    static const char *tags[] = {"relu_2p31", "flat_2p31", "relu_2p31_ydecl", "relu_2p31_ydecl_only",
        "relu_2p31_v1", "relu_2p31_noplaninput", "relu_2p31_noinplace", "relu_2p31_inshape", "relu_46340sq",
        "relu_46340sq_inshape", "relu_4x2p28", "flat_4x2p28_inshape", "relu_2x2p28", "relu_2p31m4",
        "flat_2p31m4", "relu_2p31m4_ydecl", "relu_2p31m4_v1", "relu_2p31m4_inshape", "relu_2p31m4_noinplace",
        "small", "small_inshape"};
    for (size_t i = 0; i < sizeof tags / sizeof tags[0]; i++) {
        char p[600];
        snprintf(p, sizeof p, "%s/a2_%s.femd", g_dir, tags[i]); remove(p);
        snprintf(p, sizeof p, "%s/a2_%s.log", g_dir, tags[i]); remove(p);
    }
    for (size_t i = 0; i < sizeof M / sizeof M[0]; i++) remove(path[i]);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *group = argc > 1 ? argv[1] : "all";
    if (argc > 3) {
        g_exe = argv[2];
        g_dir = argv[3];
    }
    static const struct { const char *name; void (*fn)(void); } G[] = {
        {"boundary", case_boundary}, {"invalid", case_invalid}, {"larger", case_larger}, {"paths", case_paths},
        {"align", case_align}, {"control", case_control}, {"cli", case_cli},
    };
    int ran = 0;
    for (size_t i = 0; i < sizeof G / sizeof G[0]; i++)
        if (!strcmp(group, "all") || !strcmp(group, G[i].name)) { G[i].fn(); ran = 1; }
    if (!ran) { printf("unknown group %s\n", group); return 2; }
    printf("%s test_a2_plan_size %d checks, %d failed (size_t %u bits, max planned tensor %d B)\n",
           g_fail ? "FAIL" : "PASS", g_cases, g_fail, (unsigned)(sizeof(size_t) * CHAR_BIT),
           (int)FE_PLAN_MAX_TENSOR_BYTES);
    return g_fail ? 1 : 0;
}
