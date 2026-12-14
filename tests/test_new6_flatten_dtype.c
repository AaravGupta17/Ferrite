/*
 * tests/test_new6_flatten_dtype.c — NEW-6: FLATTEN keeps its input's dtype
 * through host shape inference.
 *
 * The defect: rule_flatten (optim/shape_infer.c) wrote the output entry with
 * set_shape, which also sets dtype = FLOAT32. FLATTEN is a byte copy
 * (ex_flatten refuses a dtype change), so every non-float32 FLATTEN failed:
 *   - host engine (fe_runtime_run re-infers every produced shape): FE_ERR_DTYPE;
 *   - fe_optimize / fe_pass_fold_constants on a weight FLATTEN: FE_ERR_DTYPE;
 *   - compile path (infer, plan, fe_model_save): the artifact recorded a
 *     FLOAT32 output, loaded, and fe_model_run then failed with FE_ERR_DTYPE.
 * The fix: the inferred output takes the input's dtype; shape [d0, numel/d0]
 * and element count are unchanged; nothing is cast.
 *
 * Outputs are compared byte for byte with a reference built here from the
 * input bytes by explicit row-major index arithmetic and a local element-size
 * table (not the library's fe_dtype_size or fe_tensor_copy). Input bytes are
 * an arbitrary pattern, so float dtypes carry NaN payloads, -0 and
 * subnormals: any conversion would change them.
 *
 *   test_new6_flatten_dtype [group]   groups: infer known engine float32
 *       fold compile femd reject (default: all)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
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

static unsigned char g_wbuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_lbuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_rbuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_abuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_femd[1 << 14] __attribute__((aligned(64)));
static FeGraph g_g;
static FeModel g_m;
static FeArena g_wa;
static FePlan g_plan;
static FePlanWorkspace g_ws;

/* ---- dtypes and shapes ----------------------------------------------------- */

/* Every FeDtype, with its element size written out here (independent of
 * fe_dtype_size). */
static const struct { FeDtype dt; size_t size; const char *name; } DT[] = {
    {DTYPE_FLOAT32, 4, "float32"}, {DTYPE_INT8, 1, "int8"},      {DTYPE_INT32, 4, "int32"},
    {DTYPE_FLOAT64, 8, "float64"}, {DTYPE_FLOAT16, 2, "float16"}, {DTYPE_INT16, 2, "int16"},
    {DTYPE_BFLOAT16, 2, "bfloat16"},
};
#define N_DT ((int)(sizeof DT / sizeof DT[0]))

/* Representative input shapes, ranks 1..5 (expected output [d0, numel/d0]). */
static const struct { int ndim; int shape[5]; } SH[] = {
    {1, {7}},          {2, {3, 5}},          {2, {1, 9}},       {3, {2, 3, 4}},
    {3, {4, 1, 3}},    {4, {1, 2, 3, 4}},    {4, {3, 1, 1, 2}}, {5, {2, 1, 3, 1, 2}},
};
#define N_SH ((int)(sizeof SH / sizeof SH[0]))

static int numel(int ndim, const int *s) {
    int n = 1;
    for (int d = 0; d < ndim; d++) n *= s[d];
    return n;
}

/* Input bytes: an arbitrary pattern varying with `seed`. */
static void pattern(unsigned char *p, size_t n, int seed) {
    for (size_t i = 0; i < n; i++) p[i] = (unsigned char)(i * 37u + 11u + (unsigned)seed * 101u);
}

/* Reference FLATTEN: walk the input's multi-index in row-major order with
 * strides computed here; element (i0, i1..ik) goes to output row i0, column
 * = row-major linear index of (i1..ik) over shape[1..k]. */
static void ref_flatten(const unsigned char *in, int ndim, const int *shape, size_t es, unsigned char *out) {
    int idx[8] = {0}, istr[8];
    istr[ndim - 1] = 1;
    for (int d = ndim - 2; d >= 0; d--) istr[d] = istr[d + 1] * shape[d + 1];
    const int n = numel(ndim, shape), cols = n / shape[0];
    for (int k = 0; k < n; k++) {
        int off = 0, col = 0;
        for (int d = 0; d < ndim; d++) off += idx[d] * istr[d];
        for (int d = 1; d < ndim; d++) col = col * shape[d] + idx[d];
        memcpy(out + ((size_t)idx[0] * (size_t)cols + (size_t)col) * es, in + (size_t)off * es, es);
        for (int d = ndim - 1; d >= 0; d--) {
            if (++idx[d] < shape[d]) break;
            idx[d] = 0;
        }
    }
}

/* ---- graph building ---------------------------------------------------- */

/* x[in_dt, shape] -> FLATTEN -> y. y is declared with out_dt and, if
 * out_known, the expected [d0, numel/d0]; else with no shape (ndim 0). */
static void build_flatten(FeGraph *g, FeDtype in_dt, FeDtype out_dt, int ndim, const int *shape, int out_known,
                          int *tx, int *ty) {
    fe_graph_init(g);
    *tx = fe_graph_add_tensor(g, "x", in_dt, ndim, shape, 0);
    const int os[2] = {shape[0], shape[0] > 0 ? numel(ndim, shape) / shape[0] : 0};
    *ty = fe_graph_add_tensor(g, "y", out_dt, out_known ? 2 : 0, os, 0);
    fe_graph_add_node(g, "input", FE_OP_INPUT, NULL, 0, tx, 1);
    fe_graph_add_node(g, "flatten", FE_OP_FLATTEN, tx, 1, ty, 1);
}

static FeTensor *mk(FeDtype dt, int ndim, const int *shape, int seed) {
    FeTensor *t = fe_tensor_alloc(dt, ndim, shape);
    if (!t) { printf("alloc failed\n"); exit(2); }
    if (seed >= 0) pattern(t->data, t->nbytes, seed); else memset(t->data, 0xA5, t->nbytes);
    return t;
}

static FeStatus engine_run(FeGraph *g, const FeTensor *x, FeTensor *y) {
    static FeRuntime rt;
    memset(&rt, 0, sizeof rt);
    FeStatus s = fe_runtime_init(&rt, g, g_rbuf, sizeof g_rbuf, g_abuf, sizeof g_abuf);
    return s == FE_OK ? fe_runtime_run(&rt, x, y) : s;
}

/* Plan (v1 or v2) and save to g_femd; *n = bytes written. */
static FeStatus save(FeGraph *g, int v1, int in, int out, size_t *n) {
    FePlanOptions o;
    if (v1) fe_plan_options_v1(&o); else fe_plan_options_default(&o);
    *n = 0;
    FeStatus s = fe_graph_topo_sort(g);
    if (s == FE_OK) s = fe_plan_memory_ws(g, &g_plan, &o, &g_ws);
    if (s == FE_OK) s = fe_plan_verify(g, &g_plan);
    if (s != FE_OK) return s;
    FILE *f = tmpfile();
    if (!f) { printf("tmpfile failed\n"); exit(2); }
    s = fe_model_save(f, g, &g_plan, in, out);
    const long len = ftell(f);
    rewind(f);
    if (len > 0 && (size_t)len <= sizeof g_femd && fread(g_femd, 1, (size_t)len, f) == (size_t)len) *n = (size_t)len;
    fclose(f);
    return s;
}

static FeStatus load(size_t n, int via_file, FeArena *wa) {
    fe_arena_init(wa, g_lbuf, sizeof g_lbuf);
    if (!via_file) return fe_model_load_mem(g_femd, n, wa, &g_m);
    FILE *f = tmpfile();
    if (!f) exit(2);
    if (fwrite(g_femd, 1, n, f) != n) exit(2);
    rewind(f);
    const FeStatus s = fe_model_load(f, wa, &g_m);
    fclose(f);
    return s;
}

static FeStatus model_run(FeArena *wa, const FeTensor *x, FeTensor *y) {
    FeArena aa;
    fe_arena_init(&aa, g_abuf, sizeof g_abuf);
    return fe_model_run(&g_m, wa, &aa, x, y);
}

/* Save (v1, v2), load (FILE, memory), run twice; the loaded output entry has
 * dtype `dt`, shape os, and the output equals `want`. Returns passes (4). */
static int femd_roundtrip(FeGraph *g, int tx, int ty, FeDtype dt, const int *os, const FeTensor *x,
                          const unsigned char *want, size_t want_n, const char *what) {
    int ok = 0;
    for (int v1 = 0; v1 < 2; v1++)
        for (int via_file = 0; via_file < 2; via_file++) {
            size_t n;
            FeStatus s = save(g, v1, tx, ty, &n);
            CHECK(s == FE_OK && n > 0, "%s v%d: save %d", what, v1 ? 1 : 2, (int)s);
            if (s != FE_OK) continue;
            FeArena wa;
            s = load(n, via_file, &wa);
            CHECK(s == FE_OK, "%s v%d %s: load %d", what, v1 ? 1 : 2, via_file ? "file" : "mem", (int)s);
            if (s != FE_OK) continue;
            const FeTensorEntry *le = &g_m.graph.tensors[ty];
            CHECK(le->dtype == dt && le->ndim == 2 && le->shape[0] == os[0] && le->shape[1] == os[1],
                  "%s v%d: saved output entry dtype %d ndim %d [%d,%d], want %d [%d,%d]", what, v1 ? 1 : 2,
                  (int)le->dtype, le->ndim, le->shape[0], le->shape[1], (int)dt, os[0], os[1]);
            FeTensor *y = mk(dt, 2, os, -1);
            s = model_run(&wa, x, y);
            int good = s == FE_OK && y->nbytes == want_n && !memcmp(y->data, want, want_n);
            CHECK(good, "%s v%d %s: run %d, output %s", what, v1 ? 1 : 2, via_file ? "file" : "mem", (int)s,
                  s == FE_OK ? "differs" : "-");
            if (good) {
                memset(y->data, 0xA5, y->nbytes);
                s = model_run(&wa, x, y);
                good = s == FE_OK && !memcmp(y->data, want, want_n);
                CHECK(good, "%s: second run %d", what, (int)s);
            }
            ok += good;
            fe_tensor_free(y);
        }
    return ok;
}

/* ---- 1. inference: dtype, shape and element count -------------------------- */
static void case_infer(void) {
    for (int d = 0; d < N_DT; d++)
        for (int k = 0; k < N_SH; k++) {
            int tx, ty;
            /* output declared unknown, as the FLOAT32 placeholder the ONNX
             * importer writes, and as the input's own dtype */
            for (int decl = 0; decl < 2; decl++) {
                const FeDtype od = decl ? DT[d].dt : DTYPE_FLOAT32;
                build_flatten(&g_g, DT[d].dt, od, SH[k].ndim, SH[k].shape, 0, &tx, &ty);
                const FeStatus s = fe_infer_shapes(&g_g);
                const FeTensorEntry *xe = &g_g.tensors[tx], *ye = &g_g.tensors[ty];
                const int n = numel(SH[k].ndim, SH[k].shape);
                CHECK(s == FE_OK, "%s shape %d: infer %d", DT[d].name, k, (int)s);
                CHECK(ye->dtype == DT[d].dt, "%s shape %d decl %d: inferred output dtype %d", DT[d].name, k, decl,
                      (int)ye->dtype);
                CHECK(ye->ndim == 2 && ye->shape[0] == SH[k].shape[0] && ye->shape[1] == n / SH[k].shape[0] &&
                          ye->shape[0] * ye->shape[1] == n,
                      "%s shape %d: inferred ndim %d [%d,%d], numel %d", DT[d].name, k, ye->ndim, ye->shape[0],
                      ye->shape[1], n);
                /* the input entry is untouched */
                CHECK(xe->dtype == DT[d].dt && xe->ndim == SH[k].ndim &&
                          !memcmp(xe->shape, SH[k].shape, sizeof(int) * (size_t)SH[k].ndim),
                      "%s shape %d: input entry changed", DT[d].name, k);
                /* idempotent: a second pass changes nothing */
                const FeTensorEntry before = *ye;
                CHECK(fe_infer_shapes(&g_g) == FE_OK && ye->dtype == before.dtype && ye->ndim == before.ndim &&
                          !memcmp(ye->shape, before.shape, sizeof before.shape),
                      "%s shape %d: second inference changed the output", DT[d].name, k);
            }
        }
    /* chained: FLATTEN -> FLATTEN keeps the dtype at every step */
    for (int d = 0; d < N_DT; d++) {
        fe_graph_init(&g_g);
        const int s[] = {2, 3, 2};
        int tx = fe_graph_add_tensor(&g_g, "x", DT[d].dt, 3, s, 0);
        int t1 = fe_graph_add_tensor(&g_g, "a", DTYPE_FLOAT32, 0, s, 0);
        int t2 = fe_graph_add_tensor(&g_g, "b", DTYPE_FLOAT32, 0, s, 0);
        fe_graph_add_node(&g_g, "input", FE_OP_INPUT, NULL, 0, &tx, 1);
        fe_graph_add_node(&g_g, "f1", FE_OP_FLATTEN, &tx, 1, &t1, 1);
        fe_graph_add_node(&g_g, "f2", FE_OP_FLATTEN, &t1, 1, &t2, 1);
        CHECK(fe_infer_shapes(&g_g) == FE_OK && g_g.tensors[t1].dtype == DT[d].dt &&
                  g_g.tensors[t2].dtype == DT[d].dt && g_g.tensors[t2].ndim == 2 && g_g.tensors[t2].shape[0] == 2 &&
                  g_g.tensors[t2].shape[1] == 6,
              "%s: chained flatten dtype %d/%d", DT[d].name, (int)g_g.tensors[t1].dtype, (int)g_g.tensors[t2].dtype);
    }
    /* an unknown input leaves the output unknown (rule does not fire) */
    {
        int tx, ty;
        const int s0[] = {0, 3};
        build_flatten(&g_g, DTYPE_INT8, DTYPE_INT8, 2, s0, 0, &tx, &ty);
        CHECK(fe_infer_shapes(&g_g) == FE_OK && g_g.tensors[ty].ndim == 0, "unknown input: output inferred");
    }
}

/* ---- 2. an already-known output is not re-inferred (existing behaviour) ---- */
static void case_known(void) {
    for (int d = 0; d < N_DT; d++) {
        int tx, ty;
        const int s[] = {2, 3, 4};
        /* declared [2,12] with a different dtype: fe_infer_shapes leaves a
         * known output alone, as before */
        const FeDtype other = DT[d].dt == DTYPE_INT8 ? DTYPE_INT32 : DTYPE_INT8;
        build_flatten(&g_g, DT[d].dt, other, 3, s, 1, &tx, &ty);
        CHECK(fe_infer_shapes(&g_g) == FE_OK && g_g.tensors[ty].dtype == other && g_g.tensors[ty].ndim == 2 &&
                  g_g.tensors[ty].shape[0] == 2 && g_g.tensors[ty].shape[1] == 12,
              "%s: known output re-inferred (dtype %d)", DT[d].name, (int)g_g.tensors[ty].dtype);
    }
}

/* ---- 3. host engine: every dtype, every shape ----------------------------- */
static void case_engine(void) {
    static unsigned char want[1 << 10];
    for (int d = 0; d < N_DT; d++)
        for (int k = 0; k < N_SH; k++)
            for (int decl = 0; decl < 2; decl++) {
                const int ndim = SH[k].ndim, *shape = SH[k].shape, n = numel(ndim, shape);
                const int os[2] = {shape[0], n / shape[0]};
                int tx, ty;
                /* decl 0: output declared FLOAT32 with no shape (importer
                 * placeholder); decl 1: declared exactly */
                build_flatten(&g_g, DT[d].dt, decl ? DT[d].dt : DTYPE_FLOAT32, ndim, shape, decl, &tx, &ty);
                FeTensor *x = mk(DT[d].dt, ndim, shape, k + d), *y = mk(DT[d].dt, 2, os, -1);
                ref_flatten(x->data, ndim, shape, DT[d].size, want);
                const size_t wn = (size_t)n * DT[d].size;
                FeStatus s = engine_run(&g_g, x, y);
                CHECK(s == FE_OK, "%s shape %d decl %d: host engine %d", DT[d].name, k, decl, (int)s);
                CHECK(s == FE_OK && y->nbytes == wn && !memcmp(y->data, want, wn),
                      "%s shape %d decl %d: output bytes differ from reference", DT[d].name, k, decl);
                CHECK(g_g.tensors[ty].dtype == DT[d].dt && g_g.tensors[ty].ndim == 2 &&
                          g_g.tensors[ty].shape[0] == os[0] && g_g.tensors[ty].shape[1] == os[1],
                      "%s shape %d: engine's output entry dtype %d", DT[d].name, k, (int)g_g.tensors[ty].dtype);
                /* the input is not modified */
                FeTensor *x0 = mk(DT[d].dt, ndim, shape, k + d);
                CHECK(!memcmp(x->data, x0->data, x->nbytes), "%s shape %d: input modified", DT[d].name, k);
                fe_tensor_free(x0);
                fe_tensor_free(x);
                fe_tensor_free(y);
            }
    /* one runtime, two runs with different data, then a dynamic batch */
    for (int d = 0; d < N_DT; d++) {
        static FeRuntime rt;
        fe_graph_init(&g_g);
        const int s0[] = {0, 3, 2}, s2[] = {2, 3, 2}, s5[] = {5, 3, 2}, o2[] = {2, 6}, o5[] = {5, 6};
        int tx = fe_graph_add_tensor(&g_g, "x", DT[d].dt, 3, s0, 0);
        int ty = fe_graph_add_tensor(&g_g, "y", DTYPE_FLOAT32, 0, s0, 0);
        fe_graph_add_node(&g_g, "input", FE_OP_INPUT, NULL, 0, &tx, 1);
        fe_graph_add_node(&g_g, "flatten", FE_OP_FLATTEN, &tx, 1, &ty, 1);
        memset(&rt, 0, sizeof rt);
        FeStatus s = fe_runtime_init(&rt, &g_g, g_rbuf, sizeof g_rbuf, g_abuf, sizeof g_abuf);
        CHECK(s == FE_OK, "%s: dynamic init %d", DT[d].name, (int)s);
        const int *xs[] = {s2, s2, s5}, *ys[] = {o2, o2, o5};
        for (int r = 0; r < 3 && s == FE_OK; r++) {
            FeTensor *x = mk(DT[d].dt, 3, xs[r], 50 + r), *y = mk(DT[d].dt, 2, ys[r], -1);
            ref_flatten(x->data, 3, xs[r], DT[d].size, want);
            s = fe_runtime_run(&rt, x, y);
            CHECK(s == FE_OK && !memcmp(y->data, want, x->nbytes), "%s: dynamic run %d: %d", DT[d].name, r, (int)s);
            fe_tensor_free(x);
            fe_tensor_free(y);
        }
    }
}

/* ---- 4. FLOAT32 regression: values, in-place plan, mixed graph ------------- */
static void case_float32(void) {
    /* x -> RELU -> FLATTEN -> RELU, FLOAT32: the in-place planner may share
     * the FLATTEN with its input; output equals relu(x) flattened */
    const int s[] = {2, 3, 4}, os[] = {2, 12};
    for (int decl = 0; decl < 2; decl++) {
        fe_graph_init(&g_g);
        int tx = fe_graph_add_tensor(&g_g, "x", DTYPE_FLOAT32, 3, s, 0);
        int ta = fe_graph_add_tensor(&g_g, "a", DTYPE_FLOAT32, decl ? 3 : 0, s, 0);
        int tb = fe_graph_add_tensor(&g_g, "b", DTYPE_FLOAT32, decl ? 2 : 0, os, 0);
        int ty = fe_graph_add_tensor(&g_g, "y", DTYPE_FLOAT32, decl ? 2 : 0, os, 0);
        fe_graph_add_node(&g_g, "input", FE_OP_INPUT, NULL, 0, &tx, 1);
        fe_graph_add_node(&g_g, "r1", FE_OP_RELU, &tx, 1, &ta, 1);
        fe_graph_add_node(&g_g, "flatten", FE_OP_FLATTEN, &ta, 1, &tb, 1);
        fe_graph_add_node(&g_g, "r2", FE_OP_RELU, &tb, 1, &ty, 1);
        float xv[24], want[24];
        for (int i = 0; i < 24; i++) {
            xv[i] = (float)((i * 7) % 11) - 5.25f;
            want[i] = xv[i] > 0 ? xv[i] : 0.0f;
        }
        FeTensor *x = fe_tensor_alloc(DTYPE_FLOAT32, 3, s), *y = mk(DTYPE_FLOAT32, 2, os, -1);
        memcpy(x->data, xv, sizeof xv);
        FeStatus st = engine_run(&g_g, x, y);
        CHECK(st == FE_OK && !memcmp(y->data, want, sizeof want), "f32 chain decl %d: engine %d", decl, (int)st);
        CHECK(g_g.tensors[tb].dtype == DTYPE_FLOAT32 && g_g.tensors[ty].dtype == DTYPE_FLOAT32,
              "f32 chain: dtype %d %d", (int)g_g.tensors[tb].dtype, (int)g_g.tensors[ty].dtype);
        CHECK(femd_roundtrip(&g_g, tx, ty, DTYPE_FLOAT32, os, x, (const unsigned char *)want, sizeof want,
                             "f32 chain") == 4,
              "f32 chain decl %d: FEMD", decl);
        /* the v2 plan still runs the FLATTEN in place for FLOAT32 */
        FePlanOptions o;
        fe_plan_options_default(&o);
        CHECK(fe_plan_memory_ws(&g_g, &g_plan, &o, &g_ws) == FE_OK && g_plan.n_inplace >= 1,
              "f32 chain: in-place count %d", g_plan.n_inplace);
        fe_tensor_free(x);
        fe_tensor_free(y);
    }
}

/* ---- 5. constant folding of a weight FLATTEN ------------------------------- */
static void case_fold(void) {
    for (int d = 0; d < N_DT; d++)
        for (int k = 0; k < N_SH; k++) {
            const int ndim = SH[k].ndim, *shape = SH[k].shape, n = numel(ndim, shape);
            fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
            fe_graph_init(&g_g);
            int tw = fe_graph_add_tensor(&g_g, "w", DT[d].dt, ndim, shape, 1);
            int tf = fe_graph_add_tensor(&g_g, "wf", DTYPE_FLOAT32, 0, shape, 0);
            g_g.tensors[tw].tensor = fe_arena_alloc_tensor(&g_wa, DT[d].dt, ndim, shape);
            if (!g_g.tensors[tw].tensor) exit(2);
            pattern(g_g.tensors[tw].tensor->data, g_g.tensors[tw].tensor->nbytes, 7 + k);
            fe_graph_add_node(&g_g, "flatten", FE_OP_FLATTEN, &tw, 1, &tf, 1);
            static unsigned char want[1 << 10];
            ref_flatten(g_g.tensors[tw].tensor->data, ndim, shape, DT[d].size, want);
            FeStatus s = fe_infer_shapes(&g_g);
            if (s == FE_OK) s = fe_pass_fold_constants(&g_g, &g_wa);
            const FeTensor *ft = g_g.tensors[tf].tensor;
            CHECK(s == FE_OK, "%s shape %d: fold %d", DT[d].name, k, (int)s);
            CHECK(ft && ft->dtype == DT[d].dt && ft->ndim == 2 && ft->shape[0] == shape[0] &&
                      ft->shape[1] == n / shape[0] && ft->nbytes == (size_t)n * DT[d].size &&
                      !memcmp(ft->data, want, ft->nbytes),
                  "%s shape %d: folded tensor dtype %d / bytes", DT[d].name, k, ft ? (int)ft->dtype : -1);
            CHECK(g_g.tensors[tf].is_weight && g_g.nodes[0].op == FE_OP_INPUT, "%s shape %d: node not folded",
                  DT[d].name, k);
        }
}

/* ---- 6. compile path: fe_optimize, plan, save, load, run ------------------- */
static void case_compile(void) {
    static unsigned char want[1 << 10];
    for (int d = 0; d < N_DT; d++)
        for (int k = 0; k < N_SH; k++) {
            const int ndim = SH[k].ndim, *shape = SH[k].shape, n = numel(ndim, shape);
            const int os[2] = {shape[0], n / shape[0]};
            int tx, ty;
            fe_arena_init(&g_wa, g_wbuf, sizeof g_wbuf);
            build_flatten(&g_g, DT[d].dt, DTYPE_FLOAT32, ndim, shape, 0, &tx, &ty);
            FeStatus s = fe_optimize(&g_g, &g_wa);
            CHECK(s == FE_OK, "%s shape %d: fe_optimize %d", DT[d].name, k, (int)s);
            if (s != FE_OK) continue;
            CHECK(g_g.tensors[ty].dtype == DT[d].dt, "%s shape %d: optimized output dtype %d", DT[d].name, k,
                  (int)g_g.tensors[ty].dtype);
            FeTensor *x = mk(DT[d].dt, ndim, shape, 3 * k + d);
            ref_flatten(x->data, ndim, shape, DT[d].size, want);
            char what[48];
            snprintf(what, sizeof what, "%s shape %d compiled", DT[d].name, k);
            CHECK(femd_roundtrip(&g_g, tx, ty, DT[d].dt, os, x, want, (size_t)n * DT[d].size, what) == 4, "%s",
                  what);
            /* and the host engine on the optimized graph agrees */
            FeTensor *y = mk(DT[d].dt, 2, os, -1);
            s = engine_run(&g_g, x, y);
            CHECK(s == FE_OK && !memcmp(y->data, want, (size_t)n * DT[d].size), "%s: engine after optimize %d", what,
                  (int)s);
            fe_tensor_free(x);
            fe_tensor_free(y);
        }
}

/* ---- 7. FEMD without inference (NEW-5 path) unchanged --------------------- */
static void case_femd(void) {
    static unsigned char want[1 << 10];
    for (int d = 0; d < N_DT; d++) {
        const int s[] = {2, 3, 4}, os[] = {2, 12};
        int tx, ty;
        build_flatten(&g_g, DT[d].dt, DT[d].dt, 3, s, 1, &tx, &ty);
        FeTensor *x = mk(DT[d].dt, 3, s, 90 + d);
        ref_flatten(x->data, 3, s, DT[d].size, want);
        CHECK(femd_roundtrip(&g_g, tx, ty, DT[d].dt, os, x, want, 24 * DT[d].size, DT[d].name) == 4, "%s: FEMD",
              DT[d].name);
        /* host engine (re-infers) and FEMD (does not) agree */
        FeTensor *y = mk(DT[d].dt, 2, os, -1);
        const FeStatus st = engine_run(&g_g, x, y);
        CHECK(st == FE_OK && !memcmp(y->data, want, 24 * DT[d].size), "%s: engine %d", DT[d].name, (int)st);
        fe_tensor_free(x);
        fe_tensor_free(y);
    }
}

/* ---- 8. invalid dtype and malformed tensors are refused ------------------- */
static void case_reject(void) {
    const int s[] = {2, 3, 4}, os[] = {2, 12};
    /* an invalid input dtype is carried through inference unchanged (never
     * laundered into FLOAT32) and refused wherever it is used */
    const int bad[] = {7, 99};
    for (int b = 0; b < 2; b++) {
        const FeDtype bd = (FeDtype)bad[b];
        int tx, ty;
        build_flatten(&g_g, bd, DTYPE_FLOAT32, 3, s, 0, &tx, &ty);
        CHECK(fe_infer_shapes(&g_g) == FE_OK && g_g.tensors[ty].dtype == bd,
              "dtype %d: inferred output dtype %d (want it carried, not retyped)", bad[b], (int)g_g.tensors[ty].dtype);
        /* host engine with a well-formed caller tensor: refused, output untouched */
        build_flatten(&g_g, bd, DTYPE_FLOAT32, 3, s, 0, &tx, &ty);
        FeTensor *x = mk(DTYPE_INT8, 3, s, 1), *y = mk(DTYPE_INT8, 2, os, -1), *y0 = mk(DTYPE_INT8, 2, os, -1);
        FeStatus st = engine_run(&g_g, x, y);
        CHECK(st != FE_OK && !memcmp(y->data, y0->data, y->nbytes), "dtype %d: host engine %d", bad[b], (int)st);
        /* compile path: whatever the writer does, the artifact is not loadable */
        build_flatten(&g_g, bd, DTYPE_FLOAT32, 3, s, 0, &tx, &ty);
        size_t n = 0;
        st = fe_infer_shapes(&g_g);
        if (st == FE_OK) st = save(&g_g, 0, tx, ty, &n);
        FeArena wa;
        const FeStatus ld = (st == FE_OK && n) ? load(n, 0, &wa) : st;
        CHECK(ld != FE_OK, "dtype %d: invalid artifact loaded (save %d)", bad[b], (int)st);
        fe_tensor_free(x);
        fe_tensor_free(y);
        fe_tensor_free(y0);
    }
    /* FEMD (no inference) with an output declared in another dtype: the
     * kernel refuses the dtype change instead of reinterpreting bytes */
    for (int d = 0; d < N_DT; d++) {
        const FeDtype other = DT[d].dt == DTYPE_INT8 ? DTYPE_INT32 : DTYPE_INT8;
        int tx, ty;
        build_flatten(&g_g, DT[d].dt, other, 3, s, 1, &tx, &ty);
        size_t n;
        FeStatus st = save(&g_g, 0, tx, ty, &n);
        FeArena wa;
        if (st == FE_OK) st = load(n, 0, &wa);
        if (st == FE_OK) {
            FeTensor *x = mk(DT[d].dt, 3, s, 2), *y = mk(other, 2, os, -1), *y0 = mk(other, 2, os, -1);
            st = model_run(&wa, x, y);
            CHECK(st == FE_ERR_DTYPE && !memcmp(y->data, y0->data, y->nbytes),
                  "%s -> declared dtype %d: fe_model_run %d", DT[d].name, (int)other, (int)st);
            fe_tensor_free(x);
            fe_tensor_free(y);
            fe_tensor_free(y0);
        } else {
            CHECK(st != FE_OK, "unreachable");
        }
    }
    /* host engine: a caller output tensor of the wrong dtype is refused */
    for (int d = 0; d < N_DT; d++) {
        const FeDtype other = DT[d].dt == DTYPE_FLOAT32 ? DTYPE_INT32 : DTYPE_FLOAT32;
        int tx, ty;
        build_flatten(&g_g, DT[d].dt, DT[d].dt, 3, s, 0, &tx, &ty);
        FeTensor *x = mk(DT[d].dt, 3, s, 3), *y = mk(other, 2, os, -1), *y0 = mk(other, 2, os, -1);
        const FeStatus st = engine_run(&g_g, x, y);
        CHECK(st == FE_ERR_DTYPE && !memcmp(y->data, y0->data, y->nbytes), "%s: wrong caller output dtype: %d",
              DT[d].name, (int)st);
        fe_tensor_free(x);
        fe_tensor_free(y);
        fe_tensor_free(y0);
    }
    /* FEMD (no inference): output declared with a different element count */
    for (int d = 0; d < N_DT; d++) {
        const int bad_os[] = {2, 11};
        fe_graph_init(&g_g);
        int tx = fe_graph_add_tensor(&g_g, "x", DT[d].dt, 3, s, 0);
        int ty = fe_graph_add_tensor(&g_g, "y", DT[d].dt, 2, bad_os, 0);
        fe_graph_add_node(&g_g, "input", FE_OP_INPUT, NULL, 0, &tx, 1);
        fe_graph_add_node(&g_g, "flatten", FE_OP_FLATTEN, &tx, 1, &ty, 1);
        size_t n;
        FeStatus st = save(&g_g, 0, tx, ty, &n);
        FeArena wa;
        if (st == FE_OK) st = load(n, 0, &wa);
        if (st == FE_OK) {
            FeTensor *x = mk(DT[d].dt, 3, s, 4), *y = mk(DT[d].dt, 2, bad_os, -1);
            st = model_run(&wa, x, y);
            fe_tensor_free(x);
            fe_tensor_free(y);
        }
        CHECK(st != FE_OK, "%s: element-count mismatch accepted", DT[d].name);
    }
}

int main(int argc, char **argv) {
    static const struct { const char *name; void (*fn)(void); } groups[] = {
        {"infer", case_infer},     {"known", case_known},     {"engine", case_engine},
        {"float32", case_float32}, {"fold", case_fold},       {"compile", case_compile},
        {"femd", case_femd},       {"reject", case_reject},
    };
    const char *only = argc > 1 ? argv[1] : "all";
    int ran = 0;
    for (size_t i = 0; i < sizeof groups / sizeof groups[0]; i++)
        if (!strcmp(only, "all") || !strcmp(only, groups[i].name)) {
            const int f0 = g_fail, c0 = g_cases;
            groups[i].fn();
            printf("group %-8s %d checks, %d failed\n", groups[i].name, g_cases - c0, g_fail - f0);
            ran++;
        }
    if (!ran) { printf("unknown group '%s'\n", only); return 2; }
    printf("%s %d/%d\n", g_fail ? "FAIL" : "PASS", g_cases - g_fail, g_cases);
    return g_fail ? 1 : 0;
}
