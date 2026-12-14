/*
 * tests/test_new4_overlap.c — NEW-4: output/input overlap in fe_add, fe_mul
 * (and fe_sub, fe_div, which share elementwise_binary and its contract).
 *
 * The defect: every path walks i = 0..n-1 reading a[i], b[i], then writing
 * out[i] (AVX2: 8 loads, then 8 stores). An output starting inside an input
 * overwrote input elements before they were read, and FE_OK was returned
 * with wrong values that differed by backend (Day 2 probe, out = a + 1:
 * AVX2 1/16 wrong for add and mul; scalar 14/16 and 15/16).
 *
 * The contract (ops/ops.h): out disjoint from both inputs, or exactly an
 * input (in place), is accepted; any other overlap of out with either input
 * is FE_ERR_SHAPE and nothing is written; the inputs may overlap each other.
 * Only the bytes the kernels touch count (n floats from each data pointer),
 * not a tensor's spare nbytes.
 *
 * Every tensor here is a view into one static array (`pool`), so every
 * pointer the test forms stays inside that object. Every accepted call is
 * compared bit for bit with a reference computed from a snapshot taken
 * before the call; every refused call must leave the whole pool and all
 * three tensor headers byte-identical. The test prints a digest of every
 * status and output: the AVX2 and scalar-only builds must print the same
 * digest (backend parity), and each also matches the reference on its own.
 *
 *   test_new4_overlap [group]   groups: disjoint alias partial before
 *                               inputs touch atomic views capacity empty
 *                               huge kernels  (default: all)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../ops/ops.h"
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

typedef enum { ADD, SUB, MUL, DIV } Op;
static const char *NAME[] = {"fe_add", "fe_sub", "fe_mul", "fe_div"};

/* Distinct values, non-integral, no zeros (div), so any read-after-write
 * changes the result. */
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

static FeStatus call(Op op, const FeTensor *a, const FeTensor *b, FeTensor *o) {
    switch (op) {
        case ADD: return fe_add(a, b, o);
        case SUB: return fe_sub(a, b, o);
        case MUL: return fe_mul(a, b, o);
        default:  return fe_div(a, b, o);
    }
}
static float ref1(Op op, float x, float y) {
    return op == ADD ? x + y : op == SUB ? x - y : op == MUL ? x * y : x / y;
}

/* Run op with a at ao, b at bo, out at oo (n elements each; out nbytes =
 * ocap floats). want_ok: expect FE_OK and the reference; else FE_ERR_SHAPE
 * and nothing changed. Returns 1 on pass. */
static int run(Op op, int ao, int bo, int oo, int n, int ocap, int want_ok, const char *what) {
    FeTensor a, b, o;
    fill();
    view(&a, ao, n, n);
    view(&b, bo, n, n);
    view(&o, oo, n, ocap);
    float want[POOL];
    for (int i = 0; i < n; i++) want[i] = ref1(op, pool[ao + i], pool[bo + i]);
    memcpy(snap, pool, sizeof pool);
    FeTensor a0 = a, b0 = b, o0 = o;
    const FeStatus s = call(op, &a, &b, &o);
    mix(&s, sizeof s);
    mix(pool, sizeof pool);
    const int hdr = !memcmp(&a, &a0, sizeof a) && !memcmp(&b, &b0, sizeof b) && !memcmp(&o, &o0, sizeof o);
    int ok;
    if (want_ok) {
        int wrong = 0, outside = 0;
        for (int i = 0; i < n; i++) wrong += memcmp(&pool[oo + i], &want[i], 4) != 0;
        for (int i = 0; i < POOL; i++)
            if ((i < oo || i >= oo + n) && memcmp(&pool[i], &snap[i], 4)) outside++;
        ok = s == FE_OK && wrong == 0 && outside == 0 && hdr;
        CHECK(ok, "%s %s (a@%d b@%d out@%d n=%d): status %d, %d wrong, %d bytes outside out changed%s", NAME[op],
              what, ao, bo, oo, n, (int)s, wrong, outside, hdr ? "" : ", header changed");
    } else {
        const int same = !memcmp(pool, snap, sizeof pool);
        ok = s == FE_ERR_SHAPE && same && hdr;
        CHECK(ok, "%s %s (a@%d b@%d out@%d n=%d): status %d (want FE_ERR_SHAPE), pool %s%s", NAME[op], what, ao,
              bo, oo, n, (int)s, same ? "unchanged" : "MODIFIED", hdr ? "" : ", header changed");
    }
    return ok;
}

/* ---- 1/2. disjoint ------------------------------------------------------- */
static void case_disjoint(void) {
    for (Op op = ADD; op <= DIV; op++) {
        run(op, 0, 32, 64, N, N, 1, "disjoint");
        run(op, 64, 0, 32, N, N, 1, "disjoint (out first)");
        for (int n = 1; n <= 20; n++) run(op, 0, 24, 48, n, n, 1, "disjoint n");   /* tails, < 8, > 8 */
    }
}

/* ---- 3/4. exact in place --------------------------------------------------- */
static void case_alias(void) {
    for (Op op = ADD; op <= DIV; op++) {
        run(op, 8, 40, 8, N, N, 1, "out == a");
        run(op, 8, 40, 40, N, N, 1, "out == b");
        run(op, 8, 8, 8, N, N, 1, "out == a == b");
        for (int n = 1; n <= 20; n++) run(op, 8, 40, 8, n, n, 1, "out == a, n");
    }
}

/* ---- 5/6/8. out starts inside an input and extends beyond it ------------- */
static void case_partial(void) {
    for (Op op = ADD; op <= DIV; op++)
        for (int k = 1; k < N; k++) {
            run(op, 16, 56, 16 + k, N, N, 0, "out = a + k");
            run(op, 56, 16, 16 + k, N, N, 0, "out = b + k");
        }
}

/* ---- 7. out starts before an input and runs into it ---------------------- */
static void case_before(void) {
    for (Op op = ADD; op <= DIV; op++)
        for (int k = 1; k < N; k++) {
            run(op, 32, 72, 32 - k, N, N, 0, "out = a - k");
            run(op, 72, 32, 32 - k, N, N, 0, "out = b - k");
        }
}

/* ---- 9. inputs overlapping each other ------------------------------------ */
static void case_inputs(void) {
    for (Op op = ADD; op <= DIV; op++) {
        for (int k = 1; k < N; k++) run(op, 0, k, 48, N, N, 1, "a, b overlap");
        run(op, 0, 0, 48, N, N, 1, "a == b, out disjoint");
        /* a and b overlap, out is exactly a: out then partially overlaps b,
         * which the contract refuses (out vs each input is judged alone). */
        run(op, 8, 12, 8, N, N, 0, "a, b overlap, out == a (partial vs b)");
        /* a == b == out is exact against both: accepted (case_alias). */
        /* a and b overlap, out partially overlaps one: still refused */
        run(op, 8, 12, 10, N, N, 0, "a, b overlap, out partial");
    }
}

/* ---- 10. ranges that touch but do not overlap ---------------------------- */
static void case_touch(void) {
    for (Op op = ADD; op <= DIV; op++) {
        run(op, 32, 72, 32 + N, N, N, 1, "out right after a");
        run(op, 32, 72, 32 - N, N, N, 1, "out right before a");
        run(op, 72, 32, 32 + N, N, N, 1, "out right after b");
        run(op, 72, 32, 32 - N, N, N, 1, "out right before b");
        for (int n = 1; n <= 9; n++) {                     /* every short span */
            run(op, 40, 80, 40 + n, n, n, 1, "touch after, n");
            run(op, 40, 80, 40 - n, n, n, 1, "touch before, n");
            if (n > 1) run(op, 40, 80, 40 + n - 1, n, n, 0, "one-element overlap, n");
        }
    }
}

/* ---- 11. failure atomicity, with the Day 2 reproducer's exact layout ----- */
static void case_atomic(void) {
    /* new34_probe new4: a = buf, out = buf + 1, b separate, n = 16. */
    for (Op op = ADD; op <= DIV; op++) {
        run(op, 0, 40, 1, N, N, 0, "Day 2 reproducer out = a + 1");
        run(op, 40, 0, 1, N, N, 0, "out = b + 1");
        /* largest and smallest partial overlaps */
        run(op, 20, 60, 21, N, N, 0, "overlap 15 elements");
        run(op, 20, 60, 35, N, N, 0, "overlap 1 element");
    }
}

/* ---- views through the public tensor API --------------------------------- */
static void case_views(void) {
    /* parent [4,8] over pool[0..32); row slices are contiguous views. */
    FeTensor parent;
    memset(&parent, 0, sizeof parent);
    parent.data = pool; parent.dtype = DTYPE_FLOAT32; parent.ndim = 2;
    parent.shape[0] = 4; parent.shape[1] = 8; parent.strides[0] = 8; parent.strides[1] = 1;
    parent.nbytes = 32 * sizeof(float);
    FeTensor b;
    for (Op op = ADD; op <= DIV; op++) {
        fill();
        FeTensor *r01 = fe_tensor_slice(&parent, 0, 0, 2), *r12 = fe_tensor_slice(&parent, 0, 1, 2);
        FeTensor *r23 = fe_tensor_slice(&parent, 0, 2, 2);
        CHECK(r01 && r12 && r23, "slices");
        if (!r01 || !r12 || !r23) return;
        memset(&b, 0, sizeof b);
        b.data = pool + 48; b.dtype = DTYPE_FLOAT32; b.ndim = 2; b.shape[0] = 2; b.shape[1] = 8;
        b.strides[0] = 8; b.strides[1] = 1; b.nbytes = 16 * sizeof(float);
        memcpy(snap, pool, sizeof pool);
        FeStatus s = call(op, r01, &b, r12);                       /* rows 0-1 -> rows 1-2 */
        mix(&s, sizeof s);
        CHECK(s == FE_ERR_SHAPE && !memcmp(pool, snap, sizeof pool), "%s slice out overlaps slice a: %d", NAME[op],
              (int)s);
        float want[16];
        for (int i = 0; i < 16; i++) want[i] = ref1(op, pool[i], pool[48 + i]);
        s = call(op, r01, &b, r23);                                /* rows 0-1 -> rows 2-3 (touching) */
        mix(&s, sizeof s);
        mix(pool, sizeof pool);
        CHECK(s == FE_OK && !memcmp(pool + 16, want, sizeof want), "%s touching slices: %d", NAME[op], (int)s);
        fill();
        for (int i = 0; i < 16; i++) want[i] = ref1(op, pool[i], pool[48 + i]);
        s = call(op, r01, &b, r01);                                /* exact in place on a view */
        mix(&s, sizeof s);
        CHECK(s == FE_OK && !memcmp(pool, want, sizeof want), "%s in place on a slice: %d", NAME[op], (int)s);
        /* A transposed (strided) output is refused as before, by the dense
         * check, and nothing is written. */
        FeTensor *tr = fe_tensor_transpose(r23, 0, 1);
        FeTensor bt = b;
        bt.shape[0] = 8; bt.shape[1] = 2; bt.strides[0] = 2;
        fill();
        memcpy(snap, pool, sizeof pool);
        FeTensor *a_t = fe_tensor_transpose(r01, 0, 1);
        s = tr && a_t ? call(op, a_t, &bt, tr) : FE_ERR_NULL;
        mix(&s, sizeof s);
        CHECK(s == FE_ERR_SHAPE && !memcmp(pool, snap, sizeof pool), "%s transposed views: %d", NAME[op], (int)s);
        fe_tensor_free(a_t); fe_tensor_free(tr);
        fe_tensor_free(r01); fe_tensor_free(r12); fe_tensor_free(r23);
    }
}

/* ---- the accessed range is n floats, not nbytes -------------------------- */
static void case_capacity(void) {
    for (Op op = ADD; op <= DIV; op++) {
        /* out's spare capacity (32 floats) covers a, but its 16 elements do
         * not: the kernels never touch the spare bytes, so this is disjoint. */
        run(op, 20, 60, 0, N, 36, 1, "spare capacity covers a");
        /* the same with out's elements reaching a: refused */
        run(op, 12, 60, 0, N, 36, 0, "elements reach a");
    }
}

/* ---- zero elements: nothing is read or written --------------------------- */
static void case_empty(void) {
    for (Op op = ADD; op <= DIV; op++) {
        FeTensor a, b, o;
        fill();
        view(&a, 8, 0, 0); view(&b, 9, 0, 0); view(&o, 9, 0, 0);
        a.shape[0] = 0; b.shape[0] = 0; o.shape[0] = 0;
        memcpy(snap, pool, sizeof pool);
        const FeStatus s = call(op, &a, &b, &o);
        mix(&s, sizeof s);
        CHECK(s == FE_OK && !memcmp(pool, snap, sizeof pool), "%s n = 0: %d", NAME[op], (int)s);
    }
}

/* ---- a large claimed extent: the range is computed without overflow ------ */
static void case_huge(void) {
    /* n = 2^29 floats: span = 2^31 bytes, which int cannot hold (the range
     * must be formed in size_t). The tensors claim that size in nbytes and
     * shape only; their data pointers are pool and pool + 1, both inside
     * the array, and the output overlaps the input, so a correct check
     * refuses before any element is read or written. Nothing here forms a
     * pointer outside pool. */
    const int n = 1 << 29;
    for (Op op = ADD; op <= DIV; op++) {
        FeTensor a, b, o;
        fill();
        view(&a, 0, n, n); view(&b, 0, n, n); view(&o, 1, n, n);
        memcpy(snap, pool, sizeof pool);
        const FeStatus s = call(op, &a, &b, &o);
        mix(&s, sizeof s);
        CHECK(s == FE_ERR_SHAPE && !memcmp(pool, snap, sizeof pool), "%s n = 2^29, out = a + 1: %d", NAME[op],
              (int)s);
    }
}

/* ---- the add/mul kernels themselves agree with the reference ------------- */
static void case_kernels(void) {
    /* For every accepted layout class (disjoint, out == a, out == b, a == b),
     * the active table's kernel and the scalar table's kernel give the same
     * bits as the reference. On a scalar-only build both are the scalar. */
    const FeSimdOps *act = fe_simd_ops(), *sc = fe_simd_scalar_ops();
    for (int op = 0; op < 2; op++)
        for (int lay = 0; lay < 4; lay++)
            for (int n = 1; n <= 20; n++) {
                float x[POOL], y[POOL];
                fill(); memcpy(x, pool, sizeof pool);
                fill(); memcpy(y, pool, sizeof pool);
                float want[32];
                const int ao = 0, bo = lay == 3 ? 0 : 32, oo = lay == 0 ? 64 : lay == 1 ? 0 : lay == 2 ? 32 : 64;
                for (int i = 0; i < n; i++) want[i] = op ? x[ao + i] * x[bo + i] : x[ao + i] + x[bo + i];
                void (*fa)(const float *, const float *, float *, int) = op ? act->mul : act->add;
                void (*fs)(const float *, const float *, float *, int) = op ? sc->mul : sc->add;
                if (fa) fa(x + ao, x + bo, x + oo, n);
                if (fs) fs(y + ao, y + bo, y + oo, n);
                CHECK(fa && fs && !memcmp(x + oo, want, (size_t)n * 4) && !memcmp(y + oo, want, (size_t)n * 4),
                      "%s kernel layout %d n %d: active/scalar/reference disagree", op ? "mul" : "add", lay, n);
            }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const FeSimdBackend be = fe_simd_backend();
    printf("test_new4_overlap: backend %s\n", be == FE_SIMD_AVX2 ? "AVX2" : be == FE_SIMD_SCALAR ? "scalar" : "other");
    const char *g = argc > 1 ? argv[1] : "all";
    const int all = !strcmp(g, "all");
    if (all || !strcmp(g, "disjoint")) case_disjoint();
    if (all || !strcmp(g, "alias"))    case_alias();
    if (all || !strcmp(g, "partial"))  case_partial();
    if (all || !strcmp(g, "before"))   case_before();
    if (all || !strcmp(g, "inputs"))   case_inputs();
    if (all || !strcmp(g, "touch"))    case_touch();
    if (all || !strcmp(g, "atomic"))   case_atomic();
    if (all || !strcmp(g, "views"))    case_views();
    if (all || !strcmp(g, "capacity")) case_capacity();
    if (all || !strcmp(g, "empty"))    case_empty();
    if (all || !strcmp(g, "huge"))     case_huge();
    if (all || !strcmp(g, "kernels"))  case_kernels();
    if (g_cases == 0) { printf("FAIL: unknown group '%s'\n", g); return 1; }
    printf("DIGEST %016llx (statuses and outputs of every public call; must match across backends)\n",
           (unsigned long long)g_digest);
    printf("%s test_new4_overlap %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
