/*
 * tests/test_new8b_in_shape.c — NEW-8B: ferrite_compile --in-shape let an
 * overflowing shape reach planning and fe_model_save (tools/in_shape.h).
 *
 * Before the fix (repro/new8b/prefix*, sanitized x86-64 build): exit 0 and an
 * artifact fe_model_load refused for
 *   - x [1,4] -> Flatten, --in-shape 4x1073741825 (static input: downstream
 *     shapes already known, nothing re-checked);
 *   - x [0,4] -> Flatten / Relu, --in-shape 4x1073741825, 65536x32768,
 *     46341x46341 (dynamic input: FLATTEN refused and the status was dropped;
 *     Relu has no rule that refuses);
 *   - x [0,1] + w [1,65536] -> Flatten, --in-shape 65536x1 (valid input, the
 *     broadcast intermediate overflows FLATTEN; status dropped);
 * and a valid-sized override of a static input planned stale shapes
 * ([2,3,4] with 4x3x2 ran and returned [2,12]).
 *
 * Unit groups call fe_compile_apply_in_shape, the code ferrite_compile runs,
 * with expectations from an independent reference (64-bit products with an
 * overflow flag, this build's SIZE_MAX), so 32-bit builds check their own
 * limits. Extreme shapes are metadata only. The cli group runs the real
 * ferrite_compile: exit status, no artifact on refusal, refusal before the
 * plan is printed, and valid artifacts loaded (and small ones run).
 *
 *   test_new8b_in_shape [group [ferrite_compile outdir]]
 *       groups: static dynamic malformed relu bcast new8 cli (default all;
 *       cli needs the ferrite_compile path and a writable outdir)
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
#include "../importer/onnx.h"
#include "../runtime/model_ser.h"
#include "../tools/in_shape.h"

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

static unsigned char g_wabuf[4u << 20] __attribute__((aligned(64)));
static unsigned char g_abuf[4u << 20] __attribute__((aligned(64)));
static FeGraph g_g, g_before;
static FeModel g_m;

/* ---- independent reference --------------------------------------------- */

/* A fixed float32 shape is representable when rank is 1..FERRITE_MAX_DIMS,
 * every extent is in 1..INT_MAX, the count fits int (row-major strides are
 * suffix products, never above the count) and count * 4 fits size_t. */
static int ref_fits_f32(int nd, const int *s, uint64_t *count) {
    if (nd < 1 || nd > FERRITE_MAX_DIMS) return 0;
    uint64_t c = 1;
    for (int d = 0; d < nd; d++) {
        if (s[d] <= 0) return 0;
        if (c > (uint64_t)INT_MAX / (uint64_t)s[d]) return 0;
        c *= (uint64_t)s[d];
    }
    if (c > (uint64_t)(SIZE_MAX / 4u)) return 0;
    *count = c;
    return 1;
}

static void fmt(char *b, size_t n, int nd, const int *s) {
    size_t k = (size_t)snprintf(b, n, "[");
    for (int d = 0; d < nd && k < n; d++)
        k += (size_t)snprintf(b + k, n - k, d ? ",%d" : "%d", s[d]);
    if (k < n) snprintf(b + k, n - k, "]");
}

/* ---- hand-encoded ONNX (the bytes of harness/new8fix/mk_flatten_onnx.py and
 * harness/new8b/mk_n8b_onnx.py) -------------------------------------------- */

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
static size_t onnx_node(unsigned char *out, const char *i0, const char *i1,
                        const char *o, const char *name, const char *op) {
    size_t n = fstr(out, 1, i0);
    if (i1) n += fstr(out + n, 1, i1);
    n += fstr(out + n, 2, o);
    n += fstr(out + n, 3, name);
    return n + fstr(out + n, 4, op);
}

enum { M_FLATTEN, M_RELU, M_BCAST };
#define BCAST_W 65536

/* Returns the encoded length; buf must hold 300 KiB (the broadcast weight). */
static size_t mk_model(unsigned char *buf, int kind, int nd, const int *dims) {
    static unsigned char gr[BCAST_W * 4 + 4096], init[BCAST_W * 4 + 64];
    unsigned char nb[96], vx[256], vy[64], op[16];
    size_t ng = 0;
    const char *gname = "new8_flatten";
    if (kind == M_FLATTEN) {
        ng += fbytes(gr + ng, 1, nb, onnx_node(nb, "x", NULL, "y", "flatten", "Flatten"));
    } else if (kind == M_RELU) {
        ng += fbytes(gr + ng, 1, nb, onnx_node(nb, "x", NULL, "y", "relu", "Relu"));
        gname = "new8b_relu";
    } else {
        ng += fbytes(gr + ng, 1, nb, onnx_node(nb, "x", "w", "t", "add", "Add"));
        ng += fbytes(gr + ng, 1, nb, onnx_node(nb, "t", NULL, "y", "flatten", "Flatten"));
        gname = "new8b_bcast";
    }
    ng += fstr(gr + ng, 2, gname);
    if (kind == M_BCAST) {
        size_t ni = fint(init, 1, 1);
        ni += fint(init + ni, 1, BCAST_W);
        ni += fint(init + ni, 2, 1);
        ni += fstr(init + ni, 8, "w");
        static unsigned char zeros[BCAST_W * 4];
        ni += fbytes(init + ni, 9, zeros, sizeof zeros);
        ng += fbytes(gr + ng, 5, init, ni);
    }
    ng += fbytes(gr + ng, 11, vx, value_info(vx, "x", nd, dims));
    ng += fbytes(gr + ng, 12, vy, value_info(vy, "y", 0, NULL));
    size_t no = fstr(op, 1, "");
    no += fint(op + no, 2, 13);
    size_t n = fint(buf, 1, 7);
    n += fbytes(buf + n, 8, op, no);
    return n + fbytes(buf + n, 7, gr, ng);
}

static unsigned char g_model[BCAST_W * 4 + 8192];

static int write_model(const char *path, int kind, int nd, const int *dims) {
    const size_t n = mk_model(g_model, kind, nd, dims);
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    const int ok = fwrite(g_model, 1, n, f) == n;
    fclose(f);
    return ok;
}

static char g_tmp[512] = "new8b_unit.tmp.onnx";

static FeStatus load(int kind, int nd, const int *dims) {
    if (!write_model(g_tmp, kind, nd, dims)) return FE_ERR_IO;
    FeArena wa;
    fe_arena_init(&wa, g_wabuf, sizeof g_wabuf);
    fe_graph_init(&g_g);
    const FeStatus s = fe_onnx_load(&g_g, &wa, g_tmp);
    remove(g_tmp);
    return s;
}

static int tidx(const char *name) {
    for (int i = 0; i < g_g.n_tensors; i++)
        if (!strcmp(g_g.tensors[i].name, name)) return i;
    return -1;
}

static int has_shape(int t, int nd, const int *s) {
    if (t < 0 || g_g.tensors[t].ndim != nd) return 0;
    for (int d = 0; d < nd; d++) if (g_g.tensors[t].shape[d] != s[d]) return 0;
    return 1;
}

/* Apply a shape to a freshly loaded model; on refusal the whole graph must be
 * byte-identical (`atomic`), on success x has the shape and y is [s0, rest]
 * (Flatten) or the shape itself (Relu). */
static void apply_case(const char *what, int kind, int dnd, const int *decl,
                       int nd, const int *s, int expect_ok, int atomic) {
    char sb[160];
    fmt(sb, sizeof sb, nd, s);
    const FeStatus ls = load(kind, dnd, decl);
    CHECK(ls == FE_OK, "%s %s: model load %d", what, sb, (int)ls);
    if (ls != FE_OK) return;
    const int x = fe_graph_find_input(&g_g), y = tidx("y");
    memcpy(&g_before, &g_g, sizeof g_g);
    const char *why = NULL;
    const FeStatus st = fe_compile_apply_in_shape(&g_g, x, nd, s, &why);
    if (!expect_ok) {
        CHECK(st == FE_ERR_SHAPE, "%s %s: status %d (want FE_ERR_SHAPE)", what, sb, (int)st);
        CHECK(why && why[0], "%s %s: no reason given", what, sb);
        if (atomic)
            CHECK(!memcmp(&g_before, &g_g, sizeof g_g), "%s %s: graph changed on refusal", what, sb);
        return;
    }
    CHECK(st == FE_OK, "%s %s: status %d (want FE_OK; %s)", what, sb, (int)st, why ? why : "");
    CHECK(has_shape(x, nd, s), "%s %s: input shape not applied", what, sb);
    uint64_t c = 0;
    ref_fits_f32(nd, s, &c);
    if (kind == M_FLATTEN) {
        const int ys[2] = { s[0], (int)(c / (uint64_t)s[0]) };
        CHECK(has_shape(y, 2, ys), "%s %s: y ndim %d [%d,%d] (want [%d,%d])", what, sb,
              g_g.tensors[y].ndim, g_g.tensors[y].shape[0], g_g.tensors[y].shape[1], ys[0], ys[1]);
    } else if (kind == M_RELU) {
        CHECK(has_shape(y, nd, s), "%s %s: relu y not inferred to the input shape", what, sb);
    }
}

/* ---- groups ------------------------------------------------------------- */

static const int D_STATIC[2] = {1, 4}, D_STATIC3[3] = {2, 3, 4}, D_DYN[2] = {0, 4};

static void case_static(void) {
    /* the original reproducer: static [1,4], overflowing override */
    apply_case("static overflow", M_FLATTEN, 2, D_STATIC, 2, (const int[]){4, 1073741825}, 0, 1);
    apply_case("static prod 2^31", M_FLATTEN, 2, D_STATIC, 2, (const int[]){65536, 32768}, 0, 1);
    /* valid-sized overrides of a fixed input: stale downstream shapes before */
    apply_case("static conflict", M_FLATTEN, 2, D_STATIC, 2, (const int[]){2, 6}, 0, 1);
    apply_case("static conflict same count", M_FLATTEN, 3, D_STATIC3, 3, (const int[]){4, 3, 2}, 0, 1);
    apply_case("static conflict rank", M_FLATTEN, 2, D_STATIC, 1, (const int[]){4}, 0, 1);
    /* the same shape as declared is accepted and changes nothing */
    apply_case("static same", M_FLATTEN, 2, D_STATIC, 2, D_STATIC, 1, 0);
    apply_case("static same rank3", M_FLATTEN, 3, D_STATIC3, 3, D_STATIC3, 1, 0);
}

static void case_dynamic(void) {
    static const struct { int nd; int s[FERRITE_MAX_DIMS]; const char *what; } C[] = {
        {2, {3, 4}, "small"},
        {3, {2, 3, 4}, "rank change"},
        {1, {12}, "rank 1"},
        {2, {1024, 256}, "1 MiB"},
        {2, {1, 2147483647}, "count INT_MAX"},
        {2, {46340, 46340}, "count below INT_MAX"},
        {2, {65535, 32769}, "count just above INT_MAX"},
        {2, {46341, 46341}, "count above INT_MAX"},
        {2, {2, 1073741824}, "count 2^31"},
        {2, {65536, 32768}, "count 2^31 (dims fine)"},
        {2, {4, 1073741825}, "count wraps int to 4"},
        {2, {65536, 65536}, "count 2^32 wraps to 0"},
        {2, {2147483647, 2147483647}, "count 2^62"},
        {2, {4, 268435456}, "bytes 2^32"},
        {2, {2, 268435456}, "bytes 2^31"},
        {8, {2, 2, 2, 2, 2, 2, 2, 16777215}, "rank 8 below INT_MAX"},
        {8, {2, 2, 2, 2, 2, 2, 2, 16777216}, "rank 8 count 2^31"},
    };
    for (size_t i = 0; i < sizeof C / sizeof C[0]; i++) {
        if (C[i].nd > FERRITE_MAX_DIMS) continue;
        uint64_t c;
        const int fits = ref_fits_f32(C[i].nd, C[i].s, &c);
        apply_case(C[i].what, M_FLATTEN, 2, D_DYN, C[i].nd, C[i].s, fits, 1);
    }
    /* partially dynamic: only a later extent is unknown -- still dynamic (the
     * input is not fixed), so --in-shape fills it; and it is still validated */
    const int part[2] = {2, 0};
    apply_case("partially dynamic", M_FLATTEN, 2, part, 2, (const int[]){2, 5}, 1, 0);
    apply_case("partially dynamic overflow", M_FLATTEN, 2, part, 2, (const int[]){2, 1073741824}, 0, 1);
}

static void case_malformed(void) {
    const FeStatus ls = load(M_FLATTEN, 2, D_DYN);
    CHECK(ls == FE_OK, "load %d", (int)ls);
    if (ls != FE_OK) return;
    const int x = fe_graph_find_input(&g_g);
    memcpy(&g_before, &g_g, sizeof g_g);
    static const struct { int nd; int s[FERRITE_MAX_DIMS + 1]; const char *what; } B[] = {
        {0, {0}, "rank 0"},
        {FERRITE_MAX_DIMS + 1, {1, 1, 1, 1, 1, 1, 1, 1, 1}, "rank above FERRITE_MAX_DIMS"},
        {2, {0, 4}, "zero extent"},
        {2, {4, 0}, "zero extent last"},
        {2, {-4, 4}, "negative extent"},
        {2, {4, INT_MIN}, "INT_MIN extent"},
        {2, {-1, -1}, "two negatives (product positive)"},
    };
    for (size_t i = 0; i < sizeof B / sizeof B[0]; i++) {
        const char *why = NULL;
        const FeStatus st = fe_compile_apply_in_shape(&g_g, x, B[i].nd, B[i].s, &why);
        CHECK(st == FE_ERR_SHAPE, "%s: status %d (want FE_ERR_SHAPE)", B[i].what, (int)st);
        CHECK(!memcmp(&g_before, &g_g, sizeof g_g), "%s: graph changed", B[i].what);
    }
    const int ok[2] = {3, 4};
    CHECK(fe_compile_apply_in_shape(NULL, x, 2, ok, NULL) == FE_ERR_NULL, "NULL graph");
    CHECK(fe_compile_apply_in_shape(&g_g, x, 2, NULL, NULL) == FE_ERR_NULL, "NULL shape");
    CHECK(fe_compile_apply_in_shape(&g_g, -1, 2, ok, NULL) == FE_ERR_BOUNDS, "in_tidx -1");
    CHECK(fe_compile_apply_in_shape(&g_g, g_g.n_tensors, 2, ok, NULL) == FE_ERR_BOUNDS, "in_tidx n");
    CHECK(!memcmp(&g_before, &g_g, sizeof g_g), "graph changed by argument errors");
}

static void case_relu(void) {
    /* no FLATTEN: no shape rule refuses, so only the input check stands */
    apply_case("relu overflow", M_RELU, 2, D_DYN, 2, (const int[]){4, 1073741825}, 0, 1);
    apply_case("relu prod 2^31", M_RELU, 2, D_DYN, 2, (const int[]){65536, 32768}, 0, 1);
    apply_case("relu valid", M_RELU, 2, D_DYN, 2, (const int[]){3, 4}, 1, 0);
}

static void case_bcast(void) {
    /* valid input; the broadcast intermediate [65536,65536] overflows FLATTEN:
     * the inference status is the only guard (graph not atomic: documented) */
    const int dyn[2] = {0, 1};
    apply_case("bcast overflow via inference", M_BCAST, 2, dyn, 2, (const int[]){65536, 1}, 0, 0);
    const FeStatus ls = load(M_BCAST, 2, dyn);
    CHECK(ls == FE_OK, "bcast load %d", (int)ls);
    if (ls == FE_OK) {
        const int s[2] = {2, 1}, t2[2] = {2, BCAST_W};
        const FeStatus st = fe_compile_apply_in_shape(&g_g, fe_graph_find_input(&g_g), 2, s, NULL);
        CHECK(st == FE_OK, "bcast valid: status %d", (int)st);
        CHECK(has_shape(tidx("t"), 2, t2) && has_shape(tidx("y"), 2, t2), "bcast valid: t/y not [2,%d]", BCAST_W);
    }
}

static void case_new8(void) {
    /* NEW-8 itself, unchanged: declared overflow refused by fe_onnx_load */
    CHECK(load(M_FLATTEN, 2, (const int[]){4, 1073741825}) == FE_ERR_SHAPE, "declared [4,1073741825]");
    CHECK(load(M_FLATTEN, 2, (const int[]){65536, 65536}) == FE_ERR_SHAPE, "declared [65536,65536]");
    CHECK(load(M_BCAST, 2, (const int[]){65536, 1}) == FE_ERR_SHAPE, "static broadcast to 2^32");
    CHECK(load(M_FLATTEN, 2, D_STATIC) == FE_OK && has_shape(tidx("y"), 2, D_STATIC), "declared [1,4] -> y [1,4]");
}

/* ---- cli: the real ferrite_compile ---------------------------------------- */

static const char *g_exe, *g_dir;

static int run_cli(const char *tag, const char *model, const char *in_shape) {
    char cmd[2048], out[600], log[600];
    snprintf(out, sizeof out, "%s/new8b_%s.femd", g_dir, tag);
    snprintf(log, sizeof log, "%s/new8b_%s.log", g_dir, tag);
    remove(out);
    remove(log);
    int k = snprintf(cmd, sizeof cmd, "\"%s\" \"%s\" \"%s\"", g_exe, model, out);
    if (in_shape) k += snprintf(cmd + k, sizeof cmd - (size_t)k, " --in-shape %s", in_shape);
    snprintf(cmd + k, sizeof cmd - (size_t)k, " > \"%s\" 2>&1", log);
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
    snprintf(log, sizeof log, "%s/new8b_%s.log", g_dir, tag);
    FILE *f = fopen(log, "rb");
    if (!f) return 0;
    int hit = 0;
    while (!hit && fgets(line, sizeof line, f)) hit = strstr(line, needle) != NULL;
    fclose(f);
    return hit;
}

static void cli_refused(const char *tag, const char *model, const char *in_shape, const char *msg) {
    const int r = run_cli(tag, model, in_shape);
    char out[600];
    snprintf(out, sizeof out, "%s/new8b_%s.femd", g_dir, tag);
    CHECK(r == 1, "cli %s: exit %d (want 1)", tag, r);
    CHECK(!file_exists(out), "cli %s: artifact written on refusal", tag);
    CHECK(!log_has(tag, "plan: data"), "cli %s: planned before refusing", tag);
    CHECK(!log_has(tag, "runtime error") && !log_has(tag, "Sanitizer"), "cli %s: sanitizer report", tag);
    if (msg) CHECK(log_has(tag, msg), "cli %s: message '%s' missing", tag, msg);
}

/* Compiles, loads, has the expected input and output shapes, and (when run)
 * returns y equal to the iota input (Flatten and Relu of iota >= 0 copy it). */
static void cli_ok(const char *tag, const char *model, const char *in_shape,
                   int ind, const int *ins, int ond, const int *outs, int do_run) {
    const int r = run_cli(tag, model, in_shape);
    char out[600];
    snprintf(out, sizeof out, "%s/new8b_%s.femd", g_dir, tag);
    CHECK(r == 0, "cli %s: exit %d (want 0)", tag, r);
    FILE *f = fopen(out, "rb");
    CHECK(f != NULL, "cli %s: no artifact", tag);
    if (!f) return;
    FeArena wa;
    fe_arena_init(&wa, g_wabuf, sizeof g_wabuf);
    const FeStatus ls = fe_model_load(f, &wa, &g_m);
    fclose(f);
    CHECK(ls == FE_OK, "cli %s: fe_model_load %d", tag, (int)ls);
    if (ls != FE_OK) return;
    const FeTensorEntry *ie = &g_m.graph.tensors[g_m.in_tidx], *oe = &g_m.graph.tensors[g_m.out_tidx];
    int okin = ie->ndim == ind, okout = oe->ndim == ond;
    for (int d = 0; okin && d < ind; d++) okin = ie->shape[d] == ins[d];
    for (int d = 0; okout && d < ond; d++) okout = oe->shape[d] == outs[d];
    CHECK(okin, "cli %s: artifact input shape wrong (ndim %d)", tag, ie->ndim);
    CHECK(okout, "cli %s: artifact output shape wrong (ndim %d [%d,%d])", tag, oe->ndim, oe->shape[0], oe->shape[1]);
    if (!do_run || !okin || !okout) return;
    FeTensor *x = fe_tensor_alloc(DTYPE_FLOAT32, ind, ins), *y = fe_tensor_alloc(DTYPE_FLOAT32, ond, outs);
    CHECK(x && y, "cli %s: alloc", tag);
    if (x && y) {
        float *xp = (float *)x->data;
        const int n = fe_tensor_numel(x);
        for (int i = 0; i < n; i++) xp[i] = (float)i;
        FeArena aa;
        fe_arena_init(&aa, g_abuf, sizeof g_abuf);
        const FeStatus rs = fe_model_run(&g_m, &wa, &aa, x, y);
        CHECK(rs == FE_OK, "cli %s: fe_model_run %d", tag, (int)rs);
        int same = rs == FE_OK && fe_tensor_numel(y) == n;
        for (int i = 0; same && i < n; i++) same = ((const float *)y->data)[i] == (float)i;
        CHECK(same, "cli %s: output differs from input", tag);
    }
    fe_tensor_free(x);
    fe_tensor_free(y);
}

static void case_cli(void) {
    if (!g_exe || !g_dir) {
        printf("SKIP cli: no ferrite_compile path / outdir given (NOT RUN)\n");
        return;
    }
    char m_static[600], m_static3[600], m_dyn[600], m_relu[600], m_bcast[600], m_decl[600];
    snprintf(m_static, sizeof m_static, "%s/new8b_static.onnx", g_dir);
    snprintf(m_static3, sizeof m_static3, "%s/new8b_static3.onnx", g_dir);
    snprintf(m_dyn, sizeof m_dyn, "%s/new8b_dyn.onnx", g_dir);
    snprintf(m_relu, sizeof m_relu, "%s/new8b_relu.onnx", g_dir);
    snprintf(m_bcast, sizeof m_bcast, "%s/new8b_bcast.onnx", g_dir);
    snprintf(m_decl, sizeof m_decl, "%s/new8b_decl.onnx", g_dir);
    const int dyn1[2] = {0, 1};
    CHECK(write_model(m_static, M_FLATTEN, 2, D_STATIC) && write_model(m_static3, M_FLATTEN, 3, D_STATIC3) &&
          write_model(m_dyn, M_FLATTEN, 2, D_DYN) && write_model(m_relu, M_RELU, 2, D_DYN) &&
          write_model(m_bcast, M_BCAST, 2, dyn1) &&
          write_model(m_decl, M_FLATTEN, 2, (const int[]){4, 1073741825}), "write cli models");

    const char *refused = "--in-shape '";
    cli_refused("orig_static_overflow", m_static, "4x1073741825", refused);
    cli_refused("static_conflict", m_static, "2x6", refused);
    cli_refused("static_conflict_samecount", m_static3, "4x3x2", refused);
    cli_refused("dyn_overflow", m_dyn, "4x1073741825", refused);
    cli_refused("dyn_prod_2p31", m_dyn, "65536x32768", refused);
    cli_refused("dyn_above_intmax", m_dyn, "46341x46341", refused);
    cli_refused("relu_overflow", m_relu, "4x1073741825", refused);
    cli_refused("bcast_overflow", m_bcast, "65536x1", refused);
    cli_refused("parse_zero", m_dyn, "0x4", "bad --in-shape");
    cli_refused("parse_negative", m_dyn, "-4x4", "bad --in-shape");
    /* An extent above INT_MAX is refused everywhere. Where long is 64-bit,
     * parse_shape refuses it. Where long is 32-bit (i386, Win64), strtol
     * saturates to 2147483647 without the ERANGE being checked -- a separate,
     * pre-existing parse_shape defect (reports/NEW8B_IMPLEMENTATION_D1.md) --
     * and the NEW-8B count check refuses [4, 2147483647] instead. */
    cli_refused("parse_dim_gt_intmax", m_dyn, "4x2147483648",
                sizeof(long) > 4 ? "bad --in-shape" : refused);
    cli_refused("parse_garbage", m_dyn, "4xx4", "bad --in-shape");
    cli_refused("dyn_noflag", m_dyn, NULL, "dynamic");
    cli_refused("decl_overflow_new8", m_decl, NULL, "failed to load");

    cli_ok("dyn_valid", m_dyn, "3x4", 2, (const int[]){3, 4}, 2, (const int[]){3, 4}, 1);
    cli_ok("dyn_rank3", m_dyn, "2x3x4", 3, (const int[]){2, 3, 4}, 2, (const int[]){2, 12}, 1);
    cli_ok("dyn_1mib", m_dyn, "1024x256", 2, (const int[]){1024, 256}, 2, (const int[]){1024, 256}, 1);
    cli_ok("static_same", m_static, "1x4", 2, D_STATIC, 2, D_STATIC, 1);
    cli_ok("static_noflag", m_static, NULL, 2, D_STATIC, 2, D_STATIC, 1);
    cli_ok("static3_same", m_static3, "2x3x4", 3, D_STATIC3, 2, (const int[]){2, 12}, 1);
    cli_ok("relu_valid", m_relu, "3x4", 2, (const int[]){3, 4}, 2, (const int[]){3, 4}, 1);
    /* compile + load only: running a broadcast Add artifact fails (status 2) with
     * or without --in-shape -- a separate defect (reports/NEW8B_IMPLEMENTATION_D1.md) */
    cli_ok("bcast_valid", m_bcast, "2x1", 2, (const int[]){2, 1}, 2, (const int[]){2, BCAST_W}, 0);

    const char *tags[] = {"orig_static_overflow", "static_conflict", "static_conflict_samecount",
        "dyn_overflow", "dyn_prod_2p31", "dyn_above_intmax", "relu_overflow", "bcast_overflow",
        "parse_zero", "parse_negative", "parse_dim_gt_intmax", "parse_garbage", "dyn_noflag",
        "decl_overflow_new8", "dyn_valid", "dyn_rank3", "dyn_1mib", "static_same", "static_noflag",
        "static3_same", "relu_valid", "bcast_valid"};
    for (size_t i = 0; i < sizeof tags / sizeof tags[0]; i++) {
        char p[600];
        snprintf(p, sizeof p, "%s/new8b_%s.femd", g_dir, tags[i]); remove(p);
        snprintf(p, sizeof p, "%s/new8b_%s.log", g_dir, tags[i]); remove(p);
    }
    remove(m_static); remove(m_static3); remove(m_dyn); remove(m_relu); remove(m_bcast); remove(m_decl);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *group = argc > 1 ? argv[1] : "all";
    if (argc > 3) {
        g_exe = argv[2];
        g_dir = argv[3];
        snprintf(g_tmp, sizeof g_tmp, "%s/new8b_unit.tmp.onnx", g_dir);
    }
    static const struct { const char *name; void (*fn)(void); } G[] = {
        {"static", case_static}, {"dynamic", case_dynamic}, {"malformed", case_malformed},
        {"relu", case_relu}, {"bcast", case_bcast}, {"new8", case_new8}, {"cli", case_cli},
    };
    int ran = 0;
    for (size_t i = 0; i < sizeof G / sizeof G[0]; i++)
        if (!strcmp(group, "all") || !strcmp(group, G[i].name)) { G[i].fn(); ran = 1; }
    if (!ran) { printf("unknown group %s\n", group); return 2; }
    printf("%s test_new8b_in_shape %d checks, %d failed (size_t %u bits)\n", g_fail ? "FAIL" : "PASS",
           g_cases, g_fail, (unsigned)(sizeof(size_t) * CHAR_BIT));
    return g_fail ? 1 : 0;
}
