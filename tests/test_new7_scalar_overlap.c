/*
 * tests/test_new7_scalar_overlap.c — NEW-7: output/input overlap in the
 * scalar-operand arithmetic family: fe_add_scalar, fe_sub_scalar,
 * fe_mul_scalar, fe_div_scalar and fe_neg (all five share scalar_binary in
 * ops/elementwise.c; fe_neg is fe_mul_scalar's path with -1).
 *
 * The defect: scalar_binary walks i = 0..n-1 reading a[i] and then writing
 * out[i], with no overlap check (NEW-4 added one to the tensor-tensor ops
 * only). An output starting inside the input, after it, overwrote input
 * elements before they were read, and FE_OK was returned with 16 - k of 16
 * elements wrong for out = a + k (harness/new7fix/new7_sweep.c, the same on
 * the AVX2, scalar-only and -O3 builds: the loop has no SIMD dispatch, and
 * gcc's autovectorised version falls back to it on possible aliasing).
 *
 * The contract (ops/ops.h), NEW-4's: out disjoint from a, or exactly a (in
 * place), is accepted; any other overlap of out's elements with a's is
 * FE_ERR_SHAPE and nothing is written. The float operand is a value, not a
 * buffer. Only the bytes the loop touches count (n floats from each data
 * pointer), not a tensor's spare nbytes. Strided views are refused by the
 * dense check, before and after, so no strided case reaches the overlap
 * check.
 *
 * Every tensor here is a view into one static array (`pool`), so every
 * pointer the test forms stays inside that object. Every accepted call is
 * compared bit for bit with a reference computed from a snapshot taken
 * before the call; every refused call must leave the whole pool and both
 * tensor headers byte-identical. The test prints a digest of every status
 * and pool state: every build (AVX2, scalar-only, i386, Win64 Debug and
 * Release) must print the same digest.
 *
 *   test_new7_scalar_overlap [group]   groups: disjoint alias partial before
 *       touch empty views capacity malformed atomic huge parity engine
 *       binary  (default: all)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../ops/ops.h"
#include "../planner/memory_planner.h"
#include "../runtime/engine.h"
#include "../runtime/model_ser.h"
#include "../simd/backend.h"

static int g_cases, g_fail;
static uint64_t g_digest = 1469598103934665603ull;   /* FNV-1a */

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

static void mix(const void *p, size_t n) {
    const unsigned char *c = p;
    for (size_t i = 0; i < n; i++) { g_digest ^= c[i]; g_digest *= 1099511628211ull; }
}

#define N 16
#define POOL 96
static float pool[POOL] __attribute__((aligned(64)));
static float snap[POOL];

typedef enum { ADDS, SUBS, MULS, DIVS, NEG, NOPS } Op;
static const char *NAME[] = {"fe_add_scalar", "fe_sub_scalar", "fe_mul_scalar", "fe_div_scalar", "fe_neg"};
static const float S = 2.5f;

/* Distinct, non-integral, nonzero values; no value is a fixed point of any
 * op with the scalars used, so any read-after-write changes the result. */
static void fill(void) {
    for (int i = 0; i < POOL; i++) pool[i] = (float)((i * 7) % 23) - 11.25f + 0.0625f * (float)i;
}

/* A dense 1-D float32 view of n elements at pool[off], nbytes = cap floats. */
static void view(FeTensor *t, int off, int n, int cap) {
    memset(t, 0, sizeof *t);
    t->data = pool + off;
    t->dtype = DTYPE_FLOAT32;
    t->ndim = 1;
    t->shape[0] = n;
    t->strides[0] = 1;
    t->nbytes = (size_t)cap * sizeof(float);
    t->owns_data = false;
}

static FeStatus call(Op op, float s, const FeTensor *a, FeTensor *o) {
    switch (op) {
        case ADDS: return fe_add_scalar(a, s, o);
        case SUBS: return fe_sub_scalar(a, s, o);
        case MULS: return fe_mul_scalar(a, s, o);
        case DIVS: return fe_div_scalar(a, s, o);
        default:   return fe_neg(a, o);
    }
}
/* Independent reference: one IEEE single operation per element. */
static float ref1(Op op, float x, float s) {
    switch (op) {
        case ADDS: return x + s;
        case SUBS: return x - s;
        case MULS: return x * s;
        case DIVS: return x / s;
        default:   return x * -1.0f;
    }
}

/* Run op with a at ao, out at oo (n elements each; out nbytes = ocap
 * floats). want_ok: expect FE_OK and the reference, nothing outside out
 * changed; else FE_ERR_SHAPE and nothing changed. Returns 1 on pass. */
static int run_s(Op op, float sc, int ao, int oo, int n, int ocap, int want_ok, const char *what) {
    FeTensor a, o;
    fill();
    view(&a, ao, n, n);
    view(&o, oo, n, ocap);
    float want[POOL];
    for (int i = 0; i < n; i++) want[i] = ref1(op, pool[ao + i], sc);
    memcpy(snap, pool, sizeof pool);
    const FeTensor a0 = a, o0 = o;
    const FeStatus s = call(op, sc, &a, &o);
    mix(&s, sizeof s);
    mix(pool, sizeof pool);
    const int hdr = !memcmp(&a, &a0, sizeof a) && !memcmp(&o, &o0, sizeof o);
    int ok;
    if (want_ok) {
        int wrong = 0, outside = 0;
        for (int i = 0; i < n; i++) wrong += memcmp(&pool[oo + i], &want[i], 4) != 0;
        for (int i = 0; i < POOL; i++)
            if ((i < oo || i >= oo + n) && memcmp(&pool[i], &snap[i], 4)) outside++;
        ok = s == FE_OK && wrong == 0 && outside == 0 && hdr;
        CHECK(ok, "%s %s (a@%d out@%d n=%d s=%g): status %d, %d wrong, %d outside out changed%s", NAME[op], what,
              ao, oo, n, (double)sc, (int)s, wrong, outside, hdr ? "" : ", header changed");
    } else {
        const int same = !memcmp(pool, snap, sizeof pool);
        ok = s == FE_ERR_SHAPE && same && hdr;
        CHECK(ok, "%s %s (a@%d out@%d n=%d): status %d (want FE_ERR_SHAPE), pool %s%s", NAME[op], what, ao, oo, n,
              (int)s, same ? "unchanged" : "MODIFIED", hdr ? "" : ", header changed");
    }
    return ok;
}
static int run(Op op, int ao, int oo, int n, int ocap, int want_ok, const char *what) {
    return run_s(op, S, ao, oo, n, ocap, want_ok, what);
}

/* A refused call on prepared tensors: want status, pool and headers unchanged. */
static void refused(Op op, const FeTensor *a, FeTensor *o, FeStatus want, const char *what) {
    memcpy(snap, pool, sizeof pool);
    FeTensor a0, o0;
    if (a) a0 = *a;
    if (o) o0 = *o;
    const FeStatus s = call(op, S, a, o);
    mix(&s, sizeof s);
    mix(pool, sizeof pool);
    const int hdr = (!a || !memcmp(a, &a0, sizeof a0)) && (!o || !memcmp(o, &o0, sizeof o0));
    const int same = !memcmp(pool, snap, sizeof pool);
    CHECK(s == want && same && hdr, "%s %s: status %d (want %d), pool %s%s", NAME[op], what, (int)s, (int)want,
          same ? "unchanged" : "MODIFIED", hdr ? "" : ", header changed");
}

/* ---- 1. disjoint --------------------------------------------------------- */
static void case_disjoint(void) {
    static const float scal[] = {2.5f, -0.375f, 1e-3f, -7.0f, 3.0f};
    for (Op op = ADDS; op < NOPS; op++) {
        run(op, 0, 48, N, N, 1, "disjoint");
        run(op, 48, 0, N, N, 1, "disjoint (out first)");
        for (int n = 1; n <= 20; n++) run(op, 0, 40, n, n, 1, "disjoint n");
        for (size_t k = 0; k < sizeof scal / sizeof scal[0]; k++) run_s(op, scal[k], 8, 56, N, N, 1, "disjoint, scalar");
    }
}

/* ---- 2. exact in place --------------------------------------------------- */
static void case_alias(void) {
    for (Op op = ADDS; op < NOPS; op++) {
        run(op, 8, 8, N, N, 1, "out == a");
        for (int n = 1; n <= 20; n++) run(op, 8, 8, n, n, 1, "out == a, n");
        run(op, 8, 8, N, 40, 1, "out == a, out has spare capacity");
    }
}

/* ---- 3. out starts inside the input and extends beyond it ---------------- */
static void case_partial(void) {
    for (Op op = ADDS; op < NOPS; op++) {
        for (int k = 1; k < N; k++) run(op, 16, 16 + k, N, N, 0, "out = a + k");
        for (int n = 2; n <= 9; n++)
            for (int k = 1; k < n; k++) run(op, 40, 40 + k, n, n, 0, "out = a + k, short n");
    }
}

/* ---- 4. out starts before the input and runs into it --------------------- */
static void case_before(void) {
    for (Op op = ADDS; op < NOPS; op++) {
        for (int k = 1; k < N; k++) run(op, 32, 32 - k, N, N, 0, "out = a - k");
        for (int n = 2; n <= 9; n++)
            for (int k = 1; k < n; k++) run(op, 40, 40 - k, n, n, 0, "out = a - k, short n");
    }
}

/* ---- 5. ranges that touch but do not overlap ----------------------------- */
static void case_touch(void) {
    for (Op op = ADDS; op < NOPS; op++) {
        run(op, 32, 32 + N, N, N, 1, "out right after a");
        run(op, 32, 32 - N, N, N, 1, "out right before a");
        for (int n = 1; n <= 9; n++) {
            run(op, 40, 40 + n, n, n, 1, "touch after, n");
            run(op, 40, 40 - n, n, n, 1, "touch before, n");
            if (n > 1) {
                run(op, 40, 40 + n - 1, n, n, 0, "one-element overlap after, n");
                run(op, 40, 40 - (n - 1), n, n, 0, "one-element overlap before, n");
            }
        }
    }
}

/* ---- 6. zero elements: nothing is read or written ------------------------ */
static void case_empty(void) {
    for (Op op = ADDS; op < NOPS; op++) {
        FeTensor a, o;
        fill();
        view(&a, 8, 0, 0); view(&o, 9, 0, 0);                 /* out "inside" a: no bytes */
        memcpy(snap, pool, sizeof pool);
        FeStatus s = call(op, S, &a, &o);
        mix(&s, sizeof s);
        CHECK(s == FE_OK && !memcmp(pool, snap, sizeof pool), "%s n = 0, out at a + 1: %d", NAME[op], (int)s);
        view(&a, 8, 0, 0); view(&o, 8, 0, 0);
        s = call(op, S, &a, &o);
        mix(&s, sizeof s);
        CHECK(s == FE_OK && !memcmp(pool, snap, sizeof pool), "%s n = 0, out == a: %d", NAME[op], (int)s);
        view(&a, 8, 0, 0); view(&o, 8, 0, 0); o.data = NULL;  /* no byte to touch: data may be NULL */
        s = call(op, S, &a, &o);
        mix(&s, sizeof s);
        CHECK(s == FE_OK && !memcmp(pool, snap, sizeof pool), "%s n = 0, out data NULL: %d", NAME[op], (int)s);
        /* [3, 0]: rank 2, no elements, out overlapping a's start */
        view(&a, 8, 0, 0); view(&o, 10, 0, 0);
        a.ndim = o.ndim = 2; a.shape[0] = o.shape[0] = 3; a.shape[1] = o.shape[1] = 0;
        a.strides[0] = o.strides[0] = 0; a.strides[1] = o.strides[1] = 1;
        s = call(op, S, &a, &o);
        mix(&s, sizeof s);
        CHECK(s == FE_OK && !memcmp(pool, snap, sizeof pool), "%s [3,0]: %d", NAME[op], (int)s);
    }
}

/* ---- 7. views through the public tensor API ------------------------------ */
static void case_views(void) {
    /* parent [6,8] over pool[0..48); row slices are contiguous views. */
    FeTensor parent;
    memset(&parent, 0, sizeof parent);
    parent.data = pool; parent.dtype = DTYPE_FLOAT32; parent.ndim = 2;
    parent.shape[0] = 6; parent.shape[1] = 8; parent.strides[0] = 8; parent.strides[1] = 1;
    parent.nbytes = 48 * sizeof(float);
    for (Op op = ADDS; op < NOPS; op++) {
        fill();
        FeTensor *r01 = fe_tensor_slice(&parent, 0, 0, 2), *r12 = fe_tensor_slice(&parent, 0, 1, 2);
        FeTensor *r23 = fe_tensor_slice(&parent, 0, 2, 2), *r45 = fe_tensor_slice(&parent, 0, 4, 2);
        CHECK(r01 && r12 && r23 && r45, "slices");
        if (!r01 || !r12 || !r23 || !r45) return;
        refused(op, r01, r12, FE_ERR_SHAPE, "slice out rows 1-2 starts inside slice a rows 0-1");
        refused(op, r12, r01, FE_ERR_SHAPE, "slice out rows 0-1 runs into slice a rows 1-2");
        float want[16];
        fill();
        for (int i = 0; i < 16; i++) want[i] = ref1(op, pool[i], S);
        memcpy(snap, pool, sizeof pool);
        FeStatus s = call(op, S, r01, r23);                         /* touching */
        mix(&s, sizeof s); mix(pool, sizeof pool);
        CHECK(s == FE_OK && !memcmp(pool + 16, want, sizeof want) && !memcmp(pool, snap, 16 * sizeof(float)) &&
              !memcmp(pool + 32, snap + 32, (POOL - 32) * sizeof(float)), "%s touching slices: %d", NAME[op], (int)s);
        fill();
        for (int i = 0; i < 16; i++) want[i] = ref1(op, pool[32 + i], S);
        s = call(op, S, r45, r45);                                  /* exact in place on a view */
        mix(&s, sizeof s); mix(pool, sizeof pool);
        CHECK(s == FE_OK && !memcmp(pool + 32, want, sizeof want), "%s in place on a slice: %d", NAME[op], (int)s);
        /* Non-contiguous views are refused by the dense check, as before,
         * with nothing written: transposes, a column block, a broadcast. */
        fill();
        FeTensor *t01 = fe_tensor_transpose(r01, 0, 1), *t12 = fe_tensor_transpose(r12, 0, 1);
        FeTensor *t23 = fe_tensor_transpose(r23, 0, 1);
        FeTensor *cols = fe_tensor_slice(&parent, 1, 0, 4);         /* [6,4], strides {8,1} */
        FeTensor *c2 = fe_tensor_slice(&parent, 1, 1, 4);
        const int bshape[] = {6, 4};
        FeTensor *row = fe_tensor_slice(r01, 0, 0, 1);
        FeTensor *row4 = row ? fe_tensor_slice(row, 1, 0, 4) : NULL;
        FeTensor *bc = row4 ? fe_tensor_broadcast_to(row4, 2, bshape) : NULL;
        CHECK(t01 && t12 && t23 && cols && c2 && bc, "strided views");
        if (t01 && t12 && t23 && cols && c2 && bc) {
            refused(op, t01, t23, FE_ERR_SHAPE, "transposed in and out, disjoint");
            refused(op, t01, t12, FE_ERR_SHAPE, "transposed in and out, overlapping");
            refused(op, t01, t01, FE_ERR_SHAPE, "transposed, in place");
            refused(op, cols, c2, FE_ERR_SHAPE, "column blocks overlapping");
            refused(op, cols, cols, FE_ERR_SHAPE, "column block in place");
            refused(op, bc, cols, FE_ERR_SHAPE, "broadcast input");
            FeTensor dense;
            view(&dense, 64, 24, 24); dense.ndim = 2; dense.shape[0] = 6; dense.shape[1] = 4;
            dense.strides[0] = 4; dense.strides[1] = 1;
            refused(op, &dense, cols, FE_ERR_SHAPE, "dense in, column-block out");
            refused(op, cols, &dense, FE_ERR_SHAPE, "column-block in, dense out");
        }
        fe_tensor_free(bc); fe_tensor_free(row4); fe_tensor_free(row);
        fe_tensor_free(c2); fe_tensor_free(cols); fe_tensor_free(t23); fe_tensor_free(t12); fe_tensor_free(t01);
        fe_tensor_free(r45); fe_tensor_free(r23); fe_tensor_free(r12); fe_tensor_free(r01);
    }
}

/* ---- the accessed range is n floats, not nbytes -------------------------- */
static void case_capacity(void) {
    for (Op op = ADDS; op < NOPS; op++) {
        /* out's spare capacity (36 floats) covers a, its 16 elements do not:
         * nothing touches the spare bytes, so this is disjoint. */
        run(op, 20, 0, N, 36, 1, "spare capacity covers a");
        run(op, 12, 0, N, 36, 0, "elements reach a");
        /* insufficient capacity: refused (FE_ERR_SHAPE), nothing written,
         * whether or not the tensors also overlap */
        FeTensor a, o;
        fill();
        view(&a, 0, N, N); view(&o, 48, N, N - 1);
        refused(op, &a, &o, FE_ERR_SHAPE, "out nbytes one float short, disjoint");
        view(&a, 0, N, N); view(&o, 1, N, N - 1);
        refused(op, &a, &o, FE_ERR_SHAPE, "out nbytes one float short, overlapping");
        view(&a, 0, N, N - 1); view(&o, 48, N, N);
        refused(op, &a, &o, FE_ERR_SHAPE, "a nbytes one float short");
        view(&a, 0, N, 0); view(&o, 0, N, 0);
        refused(op, &a, &o, FE_ERR_SHAPE, "in place, nbytes 0");
    }
}

/* ---- malformed metadata: the existing codes, before any write ------------ */
static void case_malformed(void) {
    for (Op op = ADDS; op < NOPS; op++) {
        for (int ov = 0; ov <= 1; ov++) {      /* out disjoint (48) or partially over a (1) */
            const int oo = ov ? 1 : 48;
            char w[96];
            FeTensor a, o;
            fill();
            view(&a, 0, N, N); view(&o, oo, N, N);
            snprintf(w, sizeof w, "NULL a%s", ov ? ", overlap" : "");
            refused(op, NULL, &o, FE_ERR_NULL, w);
            snprintf(w, sizeof w, "NULL out%s", ov ? ", overlap" : "");
            refused(op, &a, NULL, FE_ERR_NULL, w);
            view(&a, 0, N, N); view(&o, oo, N, N); o.ndim = 2; o.shape[0] = 2; o.shape[1] = 8; o.strides[0] = 8;
            snprintf(w, sizeof w, "rank mismatch%s", ov ? ", overlap" : "");
            refused(op, &a, &o, FE_ERR_SHAPE, w);
            view(&a, 0, N, N); view(&o, oo, N, N); a.ndim = o.ndim = 0;
            snprintf(w, sizeof w, "rank 0%s", ov ? ", overlap" : "");
            refused(op, &a, &o, FE_ERR_SHAPE, w);
            view(&a, 0, N, N); view(&o, oo, N, N); a.ndim = o.ndim = FERRITE_MAX_DIMS + 1;
            snprintf(w, sizeof w, "rank above FERRITE_MAX_DIMS%s", ov ? ", overlap" : "");
            refused(op, &a, &o, FE_ERR_SHAPE, w);
            view(&a, 0, N, N); view(&o, oo, N - 1, N);
            snprintf(w, sizeof w, "shape mismatch%s", ov ? ", overlap" : "");
            refused(op, &a, &o, FE_ERR_SHAPE, w);
            view(&a, 0, N, N); view(&o, oo, N, N); a.shape[0] = o.shape[0] = -1;
            snprintf(w, sizeof w, "negative extent%s", ov ? ", overlap" : "");
            refused(op, &a, &o, FE_ERR_SHAPE, w);
            view(&a, 0, N, N); view(&o, oo, N, N); o.dtype = DTYPE_INT32;
            snprintf(w, sizeof w, "out dtype int32%s", ov ? ", overlap" : "");
            refused(op, &a, &o, FE_ERR_DTYPE, w);
            view(&a, 0, N, N); view(&o, oo, N, N); a.dtype = DTYPE_INT8;
            snprintf(w, sizeof w, "a dtype int8%s", ov ? ", overlap" : "");
            refused(op, &a, &o, FE_ERR_DTYPE, w);
            view(&a, 0, N, N); view(&o, oo, N, N); o.data = NULL;
            snprintf(w, sizeof w, "out data NULL, n > 0%s", ov ? " (a valid)" : "");
            refused(op, &a, &o, FE_ERR_NULL, w);
            view(&a, 0, N, N); view(&o, oo, N, N); a.data = NULL;
            snprintf(w, sizeof w, "a data NULL, n > 0%s", ov ? " (out valid)" : "");
            refused(op, &a, &o, FE_ERR_NULL, w);
            view(&a, 0, 8, 16); view(&o, oo, 8, 16); a.strides[0] = 2;
            snprintf(w, sizeof w, "a stride 2 (gaps)%s", ov ? ", overlap" : "");
            refused(op, &a, &o, FE_ERR_SHAPE, w);
            view(&a, 0, 8, 16); view(&o, oo, 8, 16); o.strides[0] = 2;
            snprintf(w, sizeof w, "out stride 2 (gaps)%s", ov ? ", overlap" : "");
            refused(op, &a, &o, FE_ERR_SHAPE, w);
        }
    }
}

/* ---- failure atomicity: the reproducer layouts and 2-D shapes ------------ */
static void case_atomic(void) {
    for (Op op = ADDS; op < NOPS; op++) {
        run(op, 0, 1, N, N, 0, "reproducer out = a + 1");
        run(op, 20, 21, N, N, 0, "overlap 15 elements (after)");
        run(op, 20, 35, N, N, 0, "overlap 1 element (after)");
        run(op, 40, 39, N, N, 0, "overlap 15 elements (before)");
        run(op, 40, 25, N, N, 0, "overlap 1 element (before)");
        /* [2,8] tensors, out = a + 3 */
        FeTensor a, o;
        fill();
        view(&a, 24, N, N); view(&o, 27, N, N);
        a.ndim = o.ndim = 2; a.shape[0] = o.shape[0] = 2; a.shape[1] = o.shape[1] = 8;
        a.strides[0] = o.strides[0] = 8; a.strides[1] = o.strides[1] = 1;
        refused(op, &a, &o, FE_ERR_SHAPE, "[2,8] out = a + 3");
        /* [2,2,4] tensors, out = a - 5 */
        view(&a, 24, N, N); view(&o, 19, N, N);
        a.ndim = o.ndim = 3; a.shape[0] = o.shape[0] = 2; a.shape[1] = o.shape[1] = 2; a.shape[2] = o.shape[2] = 4;
        a.strides[0] = o.strides[0] = 8; a.strides[1] = o.strides[1] = 4; a.strides[2] = o.strides[2] = 1;
        refused(op, &a, &o, FE_ERR_SHAPE, "[2,2,4] out = a - 5");
    }
}

/* ---- a large claimed extent: the range is computed without overflow ------ */
static void case_huge(void) {
    /* n = 2^29 floats: span = 2^31 bytes, which int cannot hold (the range
     * must be formed in size_t). The tensors claim that size in shape and
     * nbytes only; their data pointers are pool and pool + 1, both inside
     * the array, and out overlaps a, so a correct check refuses before any
     * element is read or written. Nothing here forms a pointer outside
     * pool. */
    const int n = 1 << 29;
    for (Op op = ADDS; op < NOPS; op++) {
        FeTensor a, o;
        fill();
        view(&a, 0, n, n); view(&o, 1, n, n);
        refused(op, &a, &o, FE_ERR_SHAPE, "n = 2^29, out = a + 1");
        view(&a, 1, n, n); view(&o, 0, n, n);
        refused(op, &a, &o, FE_ERR_SHAPE, "n = 2^29, out = a - 1");
    }
}

/* ---- results across vector widths, tails and alignments ------------------ */
static void case_parity(void) {
    /* The scalar loop is the only implementation on every backend; a
     * release build autovectorises it (16- and 32-byte vectors, a scalar
     * tail, an aliasing-versioned fallback). Every n up to 40 and every
     * start alignment 0..7, disjoint and in place, must equal the
     * reference bit for bit; the digest compares builds. */
    for (Op op = ADDS; op < NOPS; op++)
        for (int n = 1; n <= 40; n++) {
            run(op, 0, 48, n, n, 1, "parity disjoint");
            run(op, 3, 3, n, n, 1, "parity in place");
        }
    for (Op op = ADDS; op < NOPS; op++)
        for (int al = 0; al < 8; al++) {
            run(op, al, 48 + (7 - al), 33, 33, 1, "parity alignment, disjoint");
            run(op, al, al, 33, 33, 1, "parity alignment, in place");
        }
}

/* ---- the callers: NEG through the host engine and a v2-planned FEMD ------ */
/* fe_neg is the family's only graph caller (runtime/kernels.c ex_neg,
 * optim/constant_fold.c). The host engine plans with v1 (no in-place
 * pairing), so there NEG runs out of place. A model planned with v2
 * (fe_plan_options_default: in_place = 1, as ferrite_compile does) pairs
 * NEG with its input when that input dies at NEG, and fe_model_run then
 * calls fe_neg with out == a: the exact alias, which must stay accepted. */
static unsigned char g_wbuf[1 << 12] __attribute__((aligned(64)));
static unsigned char g_lbuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_abuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_femd[1 << 13] __attribute__((aligned(64)));
static FeGraph g_g;
static FeRuntime g_rt;
static FePlan g_plan;
static FePlanWorkspace g_ws;
static FeModel g_m;

/* INPUT -> RELU -> NEG [-> OUTPUT], [4,4]. The FEMD variant has no
 * OUTPUT node (the loader takes at least one output per node; the model
 * output is out_tidx), as in test_new6_flatten_dtype. */
static void build_neg(int *t_in, int *t_r, int *t_out, int with_output) {
    const int s44[] = {4, 4};
    fe_graph_init(&g_g);
    *t_in = fe_graph_add_tensor(&g_g, "in", DTYPE_FLOAT32, 2, s44, 0);
    *t_r = fe_graph_add_tensor(&g_g, "relu", DTYPE_FLOAT32, 2, s44, 0);
    *t_out = fe_graph_add_tensor(&g_g, "out", DTYPE_FLOAT32, 2, s44, 0);
    fe_graph_add_node(&g_g, "input", FE_OP_INPUT, NULL, 0, t_in, 1);
    fe_graph_add_node(&g_g, "relu", FE_OP_RELU, t_in, 1, t_r, 1);
    fe_graph_add_node(&g_g, "neg", FE_OP_NEG, t_r, 1, t_out, 1);
    if (with_output) fe_graph_add_node(&g_g, "output", FE_OP_OUTPUT, t_out, 1, NULL, 0);
}

static void case_engine(void) {
    const int s44[] = {4, 4};
    FeTensor *in = fe_tensor_alloc(DTYPE_FLOAT32, 2, s44), *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, s44);
    CHECK(in && out, "alloc");
    if (!in || !out) { fe_tensor_free(in); fe_tensor_free(out); return; }
    fill();
    memcpy(in->data, pool, 16 * sizeof(float));
    float want[16];
    for (int i = 0; i < 16; i++) want[i] = (pool[i] > 0.0f ? pool[i] : 0.0f) * -1.0f;
    int t_in, t_r, t_out;

    /* host engine (v1 plan) */
    build_neg(&t_in, &t_r, &t_out, 1);
    FeStatus s = fe_runtime_init(&g_rt, &g_g, g_wbuf, sizeof g_wbuf, g_abuf, sizeof g_abuf);
    if (s == FE_OK) s = fe_runtime_alloc_weights(&g_rt);
    CHECK(s == FE_OK, "runtime init: %d", (int)s);
    for (int r = 0; s == FE_OK && r < 2; r++) {
        memset(out->data, 0x5A, 16 * sizeof(float));
        const FeStatus rs = fe_runtime_run(&g_rt, in, out);
        mix(&rs, sizeof rs);
        mix(out->data, 16 * sizeof(float));
        CHECK(rs == FE_OK && !memcmp(out->data, want, sizeof want), "host engine run %d: status %d, output %s", r,
              (int)rs, rs == FE_OK && !memcmp(out->data, want, sizeof want) ? "ok" : "wrong");
    }

    /* v2 plan with in-place pairing, saved as FEMD, loaded, run */
    build_neg(&t_in, &t_r, &t_out, 0);
    FePlanOptions o;
    fe_plan_options_default(&o);
    s = fe_graph_topo_sort(&g_g);
    if (s == FE_OK) s = fe_plan_memory_ws(&g_g, &g_plan, &o, &g_ws);
    if (s == FE_OK) s = fe_plan_verify(&g_g, &g_plan);
    CHECK(s == FE_OK, "v2 plan: %d", (int)s);
    if (s != FE_OK) { fe_tensor_free(in); fe_tensor_free(out); return; }
    CHECK(o.in_place == 1 && g_plan.n_inplace >= 1 && g_plan.offsets[t_out] == g_plan.offsets[t_r],
          "v2 plan pairs NEG in place: in_place %d, n_inplace %d, offsets relu %zu neg %zu", o.in_place,
          g_plan.n_inplace, g_plan.offsets[t_r], g_plan.offsets[t_out]);
    FILE *f = tmpfile();
    CHECK(f != NULL, "tmpfile");
    if (!f) { fe_tensor_free(in); fe_tensor_free(out); return; }
    s = fe_model_save(f, &g_g, &g_plan, t_in, t_out);
    const long len = ftell(f);
    rewind(f);
    size_t n = 0;
    if (s == FE_OK && len > 0 && (size_t)len <= sizeof g_femd && fread(g_femd, 1, (size_t)len, f) == (size_t)len)
        n = (size_t)len;
    fclose(f);
    CHECK(s == FE_OK && n > 0, "fe_model_save: %d, %zu bytes", (int)s, n);
    FeArena wa;
    fe_arena_init(&wa, g_lbuf, sizeof g_lbuf);
    s = n ? fe_model_load_mem(g_femd, n, &wa, &g_m) : FE_ERR_IO;
    CHECK(s == FE_OK, "fe_model_load_mem: %d", (int)s);
    for (int r = 0; s == FE_OK && r < 2; r++) {
        FeArena aa;
        fe_arena_init(&aa, g_abuf, sizeof g_abuf);
        memset(out->data, 0x5A, 16 * sizeof(float));
        const FeStatus rs = fe_model_run(&g_m, &wa, &aa, in, out);
        mix(&rs, sizeof rs);
        mix(out->data, 16 * sizeof(float));
        CHECK(rs == FE_OK && !memcmp(out->data, want, sizeof want), "v2 in-place model run %d: status %d, output %s",
              r, (int)rs, rs == FE_OK && !memcmp(out->data, want, sizeof want) ? "ok" : "wrong");
    }
    fe_tensor_free(in); fe_tensor_free(out);
}

/* ---- NEW-4's binary contract is unchanged ---------------------------------- */
static FeStatus bcall(int op, const FeTensor *a, const FeTensor *b, FeTensor *o) {
    return op == 0 ? fe_add(a, b, o) : op == 1 ? fe_sub(a, b, o) : op == 2 ? fe_mul(a, b, o) : fe_div(a, b, o);
}
static float bref(int op, float x, float y) {
    return op == 0 ? x + y : op == 1 ? x - y : op == 2 ? x * y : x / y;
}
static void brun(int op, int ao, int bo, int oo, int want_ok, const char *what) {
    static const char *bn[] = {"fe_add", "fe_sub", "fe_mul", "fe_div"};
    FeTensor a, b, o;
    fill();
    view(&a, ao, N, N); view(&b, bo, N, N); view(&o, oo, N, N);
    float want[N];
    for (int i = 0; i < N; i++) want[i] = bref(op, pool[ao + i], pool[bo + i]);
    memcpy(snap, pool, sizeof pool);
    const FeStatus s = bcall(op, &a, &b, &o);
    mix(&s, sizeof s); mix(pool, sizeof pool);
    if (want_ok)
        CHECK(s == FE_OK && !memcmp(pool + oo, want, sizeof want), "%s %s: status %d", bn[op], what, (int)s);
    else
        CHECK(s == FE_ERR_SHAPE && !memcmp(pool, snap, sizeof pool), "%s %s: status %d, pool %s", bn[op], what,
              (int)s, memcmp(pool, snap, sizeof pool) ? "MODIFIED" : "unchanged");
}
static void case_binary(void) {
    for (int op = 0; op < 4; op++) {
        brun(op, 0, 32, 64, 1, "disjoint");
        brun(op, 0, 32, 0, 1, "out == a");
        brun(op, 0, 32, 32, 1, "out == b");
        brun(op, 8, 8, 8, 1, "out == a == b");
        brun(op, 0, 5, 64, 1, "a, b overlap, out disjoint");
        brun(op, 32, 64, 48, 1, "out right after a");
        brun(op, 32, 64, 16, 1, "out right before a");
        brun(op, 16, 56, 17, 0, "out = a + 1");
        brun(op, 56, 16, 17, 0, "out = b + 1");
        brun(op, 32, 72, 31, 0, "out = a - 1");
        brun(op, 8, 12, 8, 0, "out == a, partial vs b");
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const FeSimdBackend be = fe_simd_backend();
    printf("test_new7_scalar_overlap: backend %s\n", be == FE_SIMD_AVX2 ? "AVX2" : be == FE_SIMD_SCALAR ? "scalar" : "other");
    const char *g = argc > 1 ? argv[1] : "all";
    const int all = !strcmp(g, "all");
    if (all || !strcmp(g, "disjoint"))  case_disjoint();
    if (all || !strcmp(g, "alias"))     case_alias();
    if (all || !strcmp(g, "partial"))   case_partial();
    if (all || !strcmp(g, "before"))    case_before();
    if (all || !strcmp(g, "touch"))     case_touch();
    if (all || !strcmp(g, "empty"))     case_empty();
    if (all || !strcmp(g, "views"))     case_views();
    if (all || !strcmp(g, "capacity"))  case_capacity();
    if (all || !strcmp(g, "malformed")) case_malformed();
    if (all || !strcmp(g, "atomic"))    case_atomic();
    if (all || !strcmp(g, "huge"))      case_huge();
    if (all || !strcmp(g, "parity"))    case_parity();
    if (all || !strcmp(g, "engine"))    case_engine();
    if (all || !strcmp(g, "binary"))    case_binary();
    if (g_cases == 0) { printf("FAIL: unknown group '%s'\n", g); return 1; }
    printf("DIGEST %016llx (statuses and pool states of every public call; must match across builds)\n",
           (unsigned long long)g_digest);
    printf("%s test_new7_scalar_overlap %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
