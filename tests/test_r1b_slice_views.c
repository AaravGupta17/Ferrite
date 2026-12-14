/*
 * tests/test_r1b_slice_views.c — R-1B supplement: slices as copy
 * destinations, slice-to-slice copies, and save/load of multi-dimensional
 * slices with their metadata.
 *
 * R-1B (core/tensor.c fe_tensor_slice, tests/test_r1_tensor_copy.c) made a
 * slice's nbytes its reach, (1 + sum((shape[d]-1) * strides[d])) * elem,
 * capped at the parent's bytes left past the slice start. That test covers
 * slice metadata exhaustively, slices as copy sources, and 2-D slice
 * serialization. This file adds what it does not exercise:
 *   - fe_tensor_copy INTO row, column, nested and 3-D slices: exactly the
 *     view's elements change, every other parent byte is untouched;
 *   - refused copies into a slice (count, dtype, a capped/dishonest view)
 *     leave the whole parent unchanged (failure atomicity);
 *   - slice -> slice within one parent: disjoint rows copy; strided slices
 *     whose byte spans interleave are refused (R-1's conservative overlap
 *     rule), a slice onto itself is a no-op;
 *   - fe_tensor_save / fe_tensor_load of 3-D slices, contiguous and strided:
 *     file size, shape, dtype, nbytes and values;
 *   - the brief's [3,4] numbers: rows 16 bytes, column 36, nested 20.
 * Expected values are computed here by index arithmetic.
 *
 *   test_r1b_slice_views [group]   groups: numbers copy_into refused
 *       slice_to_slice save3d (default: all)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/tensor_ser.h"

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

static FeTensor *iota(int ndim, const int *shape, float base) {
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, ndim, shape);
    if (!t) { printf("alloc failed\n"); exit(2); }
    const int n = fe_tensor_numel(t);
    for (int i = 0; i < n; i++) ((float *)t->data)[i] = base + (float)i;
    return t;
}
static float at(const FeTensor *t, int i) { return ((const float *)t->data)[i]; }

/* ---- the brief's [3,4] example ------------------------------------------ */
static void case_numbers(void) {
    const int s34[] = {3, 4};
    FeTensor *t = iota(2, s34, 0);
    for (int r = 0; r < 3; r++) {
        FeTensor *v = fe_tensor_slice(t, 0, r, 1);
        CHECK(v && v->nbytes == 16 && fe_tensor_is_contiguous(v) && v->data == (char *)t->data + 16 * r,
              "row %d: nbytes %zu", r, v ? v->nbytes : 0);
        fe_tensor_free(v);
    }
    for (int c = 0; c < 4; c++) {
        FeTensor *v = fe_tensor_slice(t, 1, c, 1);
        /* elements c, c+4, c+8: reach (1 + 2*4) * 4 = 36 from element c */
        CHECK(v && v->nbytes == 36 && !fe_tensor_is_contiguous(v) && v->data == (char *)t->data + 4 * c,
              "column %d: nbytes %zu", c, v ? v->nbytes : 0);
        if (v) {
            FeTensor *w = fe_tensor_slice(v, 0, 1, 2);   /* c+4, c+8: reach (1 + 4) * 4 = 20 */
            CHECK(w && w->nbytes == 20 && w->data == (char *)t->data + 4 * (c + 4), "nested column %d: %zu", c,
                  w ? w->nbytes : 0);
            fe_tensor_free(w);
        }
        fe_tensor_free(v);
    }
    /* a [3,2] column block: reach (1 + 2*4 + 1*1) * 4 = 40, capped by 48 - 4c */
    for (int c = 0; c < 3; c++) {
        FeTensor *v = fe_tensor_slice(t, 1, c, 2);
        CHECK(v && v->nbytes == 40, "column block at %d: nbytes %zu", c, v ? v->nbytes : 0);
        fe_tensor_free(v);
    }
    fe_tensor_free(t);
}

/* ---- copy into slices: exactly the view's elements change ---------------- */

/* t[i] must equal `inside(i) ? want(i) : orig(i)`; orig is base + i. */
static int parent_ok(const FeTensor *t, float base, const int *mask, const float *want) {
    const int n = fe_tensor_numel(t);
    for (int i = 0; i < n; i++)
        if (at(t, i) != (mask[i] ? want[i] : base + (float)i)) return 0;
    return 1;
}

static void case_copy_into(void) {
    const int s34[] = {3, 4}, s14[] = {1, 4}, s31[] = {3, 1}, s21[] = {2, 1};
    int mask[24];
    float want[24];
    /* row 1 <- [100 101 102 103] */
    {
        FeTensor *t = iota(2, s34, 0), *src = iota(2, s14, 100), *v = fe_tensor_slice(t, 0, 1, 1);
        memset(mask, 0, sizeof mask);
        for (int j = 0; j < 4; j++) { mask[4 + j] = 1; want[4 + j] = 100 + (float)j; }
        CHECK(fe_tensor_copy(v, src) == FE_OK && parent_ok(t, 0, mask, want), "copy into row 1");
        fe_tensor_free(v); fe_tensor_free(src); fe_tensor_free(t);
    }
    /* every column c <- [100 101 102] (strided destination) */
    for (int c = 0; c < 4; c++) {
        FeTensor *t = iota(2, s34, 0), *src = iota(2, s31, 100), *v = fe_tensor_slice(t, 1, c, 1);
        memset(mask, 0, sizeof mask);
        for (int r = 0; r < 3; r++) { mask[4 * r + c] = 1; want[4 * r + c] = 100 + (float)r; }
        CHECK(fe_tensor_copy(v, src) == FE_OK && parent_ok(t, 0, mask, want), "copy into column %d", c);
        fe_tensor_free(v); fe_tensor_free(src); fe_tensor_free(t);
    }
    /* nested: rows 1..2 of column 3 <- [100 101] */
    {
        FeTensor *t = iota(2, s34, 0), *src = iota(2, s21, 100);
        FeTensor *col = fe_tensor_slice(t, 1, 3, 1), *v = fe_tensor_slice(col, 0, 1, 2);
        memset(mask, 0, sizeof mask);
        mask[7] = mask[11] = 1; want[7] = 100; want[11] = 101;
        CHECK(fe_tensor_copy(v, src) == FE_OK && parent_ok(t, 0, mask, want), "copy into nested column slice");
        fe_tensor_free(v); fe_tensor_free(col); fe_tensor_free(src); fe_tensor_free(t);
    }
    /* 3-D [2,3,4]: every axis, start and length as destination */
    const int s234[] = {2, 3, 4};
    for (int ax = 0; ax < 3; ax++)
        for (int st = 0; st < s234[ax]; st++)
            for (int ln = 1; st + ln <= s234[ax]; ln++) {
                FeTensor *t = iota(3, s234, 0), *v = fe_tensor_slice(t, ax, st, ln);
                int vs[3] = {2, 3, 4};
                vs[ax] = ln;
                FeTensor *src = iota(3, vs, 1000);
                memset(mask, 0, sizeof mask);
                int k = 0;
                for (int a = 0; a < 2; a++)
                    for (int b = 0; b < 3; b++)
                        for (int c = 0; c < 4; c++) {
                            const int idx[3] = {a, b, c};
                            if (idx[ax] < st || idx[ax] >= st + ln) continue;
                            const int flat = a * 12 + b * 4 + c;
                            mask[flat] = 1;
                            want[flat] = 1000 + (float)k++;   /* row-major order of the view */
                        }
                CHECK(v && fe_tensor_copy(v, src) == FE_OK && parent_ok(t, 0, mask, want),
                      "3-D copy into slice axis %d start %d len %d", ax, st, ln);
                fe_tensor_free(v); fe_tensor_free(src); fe_tensor_free(t);
            }
}

/* ---- refused copies into a slice leave the parent untouched -------------- */
static void case_refused(void) {
    const int s34[] = {3, 4}, s15[] = {1, 5}, s31[] = {3, 1}, s14[] = {1, 4};
    int none[12] = {0};
    float dummy[12] = {0};
    FeTensor *t = iota(2, s34, 0);
    FeTensor *row = fe_tensor_slice(t, 0, 1, 1), *col = fe_tensor_slice(t, 1, 2, 1);
    /* element-count mismatch */
    FeTensor *src5 = iota(2, s15, 100);
    CHECK(fe_tensor_copy(row, src5) == FE_ERR_SHAPE && parent_ok(t, 0, none, dummy), "count mismatch into row");
    CHECK(fe_tensor_copy(col, src5) == FE_ERR_SHAPE && parent_ok(t, 0, none, dummy), "count mismatch into column");
    /* dtype mismatch */
    FeTensor *si = fe_tensor_alloc(DTYPE_INT32, 2, s31);
    memset(si->data, 0x7F, si->nbytes);
    CHECK(fe_tensor_copy(col, si) == FE_ERR_DTYPE && parent_ok(t, 0, none, dummy), "dtype mismatch into column");
    /* a view whose nbytes was cut below its reach (dishonest metadata):
     * refused before any write */
    FeTensor cut = *col;
    cut.nbytes = 32;   /* reach is 36 */
    FeTensor *src3 = iota(2, s31, 100);
    CHECK(fe_tensor_copy(&cut, src3) == FE_ERR_SHAPE && parent_ok(t, 0, none, dummy), "capped column refused");
    FeTensor rcut = *row;
    rcut.nbytes = 12;
    FeTensor *src4 = iota(2, s14, 100);
    CHECK(fe_tensor_copy(&rcut, src4) == FE_ERR_SHAPE && parent_ok(t, 0, none, dummy), "capped row refused");
    /* a slice of a parent whose own nbytes is below its extent keeps the cap */
    FeTensor h = *t;
    h.owns_data = false;
    h.nbytes = 40;                                  /* extent 48 */
    FeTensor *hc = fe_tensor_slice(&h, 1, 3, 1);    /* reach 36 from byte 12; cap 28 */
    CHECK(hc && hc->nbytes == 28 && fe_tensor_copy(hc, src3) == FE_ERR_SHAPE && parent_ok(t, 0, none, dummy),
          "slice of a short parent: nbytes %zu", hc ? hc->nbytes : 0);
    fe_tensor_free(hc);
    fe_tensor_free(src3); fe_tensor_free(src4); fe_tensor_free(si); fe_tensor_free(src5);
    fe_tensor_free(row); fe_tensor_free(col); fe_tensor_free(t);
}

/* ---- slice -> slice within one parent ------------------------------------ */
static void case_slice_to_slice(void) {
    const int s34[] = {3, 4};
    int mask[12];
    float want[12];
    /* row 0 -> row 2: disjoint, contiguous */
    {
        FeTensor *t = iota(2, s34, 0), *a = fe_tensor_slice(t, 0, 0, 1), *b = fe_tensor_slice(t, 0, 2, 1);
        memset(mask, 0, sizeof mask);
        for (int j = 0; j < 4; j++) { mask[8 + j] = 1; want[8 + j] = (float)j; }
        CHECK(fe_tensor_copy(b, a) == FE_OK && parent_ok(t, 0, mask, want), "row 0 -> row 2");
        fe_tensor_free(a); fe_tensor_free(b); fe_tensor_free(t);
    }
    /* rows 0..1 -> rows 1..2: overlapping contiguous, copied as through a temporary */
    {
        FeTensor *t = iota(2, s34, 0), *a = fe_tensor_slice(t, 0, 0, 2), *b = fe_tensor_slice(t, 0, 1, 2);
        memset(mask, 0, sizeof mask);
        for (int j = 0; j < 8; j++) { mask[4 + j] = 1; want[4 + j] = (float)j; }
        CHECK(fe_tensor_copy(b, a) == FE_OK && parent_ok(t, 0, mask, want), "rows 0-1 -> rows 1-2 (memmove)");
        fe_tensor_free(a); fe_tensor_free(b); fe_tensor_free(t);
    }
    /* column 0 -> column 2: elements disjoint but byte spans interleave:
     * refused (R-1's overlap rule for strided copies), parent unchanged */
    {
        FeTensor *t = iota(2, s34, 0), *a = fe_tensor_slice(t, 1, 0, 1), *b = fe_tensor_slice(t, 1, 2, 1);
        int none[12] = {0};
        CHECK(fe_tensor_copy(b, a) == FE_ERR_SHAPE && parent_ok(t, 0, none, want), "column 0 -> column 2 refused");
        /* the same column onto itself: identical layout, a no-op */
        CHECK(fe_tensor_copy(a, a) == FE_OK && parent_ok(t, 0, none, want), "column onto itself");
        fe_tensor_free(a); fe_tensor_free(b); fe_tensor_free(t);
    }
    /* column of one tensor -> row of another (strided -> contiguous) and back */
    {
        FeTensor *t = iota(2, s34, 0), *u = iota(2, s34, 50);
        FeTensor *col = fe_tensor_slice(t, 1, 1, 1);    /* 1 5 9 */
        FeTensor *ur = fe_tensor_slice(u, 0, 2, 1);     /* [1,4] */
        FeTensor *ur3 = fe_tensor_slice(ur, 1, 0, 3);   /* first 3 of u's row 2 */
        memset(mask, 0, sizeof mask);
        mask[8] = mask[9] = mask[10] = 1; want[8] = 1; want[9] = 5; want[10] = 9;
        CHECK(ur3 && fe_tensor_copy(ur3, col) == FE_OK && parent_ok(u, 50, mask, want), "column -> part of a row");
        fe_tensor_free(ur3); fe_tensor_free(ur); fe_tensor_free(col); fe_tensor_free(u); fe_tensor_free(t);
    }
}

/* ---- save / load of 3-D slices ------------------------------------------- */
static void case_save3d(void) {
    const int s234[] = {2, 3, 4};
    const char *path = "test_r1b_slice_views.tmp";
    long cases = 0;
    for (int ax = 0; ax < 3; ax++)
        for (int st = 0; st < s234[ax]; st++)
            for (int ln = 1; st + ln <= s234[ax]; ln++) {
                FeTensor *t = iota(3, s234, 0), *v = fe_tensor_slice(t, ax, st, ln);
                int vs[3] = {2, 3, 4};
                vs[ax] = ln;
                const int n = vs[0] * vs[1] * vs[2];
                float want[24];
                int k = 0;
                for (int a = 0; a < 2; a++)
                    for (int b = 0; b < 3; b++)
                        for (int c = 0; c < 4; c++) {
                            const int idx[3] = {a, b, c};
                            if (idx[ax] >= st && idx[ax] < st + ln) want[k++] = (float)(a * 12 + b * 4 + c);
                        }
                const FeStatus s = fe_tensor_save(v, path);
                long size = -1;
                FILE *f = fopen(path, "rb");
                if (f) { fseek(f, 0, SEEK_END); size = ftell(f); fclose(f); }
                FeTensor *back = NULL;
                const FeStatus l = s == FE_OK ? fe_tensor_load(path, &back) : s;
                /* header: magic 4, version 4, dtype 4, ndim 4, shape 4*3, data_len 8 = 36 */
                const long want_size = 36 + 4L * n;
                CHECK(s == FE_OK && size == want_size, "save axis %d start %d len %d: %d, %ld bytes (want %ld)", ax,
                      st, ln, (int)s, size, want_size);
                CHECK(l == FE_OK && back && back->dtype == DTYPE_FLOAT32 && back->ndim == 3 &&
                          !memcmp(back->shape, vs, sizeof vs) && back->nbytes == (size_t)n * 4 &&
                          fe_tensor_is_contiguous(back) && !memcmp(back->data, want, (size_t)n * 4),
                      "load axis %d start %d len %d: %d", ax, st, ln, (int)l);
                /* a contiguous slice's own nbytes is exactly its logical size */
                if (fe_tensor_is_contiguous(v))
                    CHECK(v->nbytes == (size_t)n * 4, "contiguous slice nbytes %zu, want %d", v->nbytes, n * 4);
                if (back) fe_tensor_free(back);
                fe_tensor_free(v); fe_tensor_free(t);
                cases++;
            }
    remove(path);
    CHECK(cases == 19, "3-D slice count %ld", cases);   /* axis 0: 3, axis 1: 6, axis 2: 10 */
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    static const struct { const char *name; void (*fn)(void); } groups[] = {
        {"numbers", case_numbers},   {"copy_into", case_copy_into}, {"refused", case_refused},
        {"slice_to_slice", case_slice_to_slice}, {"save3d", case_save3d},
    };
    const char *only = argc > 1 ? argv[1] : "all";
    int ran = 0;
    for (size_t i = 0; i < sizeof groups / sizeof groups[0]; i++)
        if (!strcmp(only, "all") || !strcmp(only, groups[i].name)) {
            const int f0 = g_fail, c0 = g_cases;
            groups[i].fn();
            printf("group %-14s %d checks, %d failed\n", groups[i].name, g_cases - c0, g_fail - f0);
            ran++;
        }
    if (!ran) { printf("unknown group '%s'\n", only); return 2; }
    printf("%s test_r1b_slice_views %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
