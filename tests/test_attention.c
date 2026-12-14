/*
 * tests/test_attention.c — sprint day 2, D1: fe_multihead_attention output.
 *
 * The heads' concatenation was scattered into out and projected with
 * raw_matmul(o, wo, o); raw_matmul zeroes c before reading a, so every
 * output element was 0 for every input (test_ops3's test_mha checked only
 * that the values were finite). Fixed in ops/sequence.c.
 *
 * Every valid case is compared element by element against an independent
 * double-precision reference written here from the definition in ops/ops.h
 * (no Ferrite kernel is called by the reference), and must be nonzero.
 * fe_attention, which shares the per-head routine, is checked the same way.
 * Refusals: the status, and the output's bytes and header unchanged.
 *
 * Failures are counted, not asserted, so one run lists every failing case
 * (the pre-fix evidence); exit 1 if any failed. `test_attention <group>`
 * runs one group: mha_reference, mha_closed_form, attention_reference,
 * mha_refused.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../ops/ops.h"

static int g_cases, g_fail;
static uint32_t g_seed = 12345u;

static float frand(void) {          /* uniform in [-1, 1) */
    g_seed = g_seed * 1664525u + 1013904223u;
    return 2.0f * ((float)(g_seed >> 8) / 16777216.0f) - 1.0f;
}

static FeTensor *rnd(int ndim, const int *shape, float scale) {
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, ndim, shape);
    if (!t) { printf("FATAL: alloc\n"); exit(2); }
    for (size_t i = 0; i < t->nbytes / 4; i++) ((float *)t->data)[i] = scale * frand();
    return t;
}

static void verdict(const char *name, int ok, const char *why) {
    g_cases++;
    if (ok) printf("  ok   %-40s\n", name);
    else { g_fail++; printf("  FAIL %-40s %s\n", name, why); }
}

/* ---- independent reference ---------------------------------------------- */

/* y[r, :] = x[r, :] @ W, W [D, D] row-major, all double. */
static void ref_proj(const double *x, const float *W, double *y, int rows, int D) {
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < D; j++) {
            double s = 0;
            for (int k = 0; k < D; k++) s += x[(size_t)r * D + k] * (double)W[(size_t)k * D + j];
            y[(size_t)r * D + j] = s;
        }
}

/* softmax(q k^T / sqrt(dk)) v over one [seq, dk] block, with row stride ld
 * and column offset c0 into [seq, ld] arrays; writes out the same way. */
static void ref_head(const double *q, const double *k, const double *v, double *out,
                     int seq, int dk, int ld, int c0) {
    double *p = malloc(sizeof(double) * (size_t)seq);
    for (int i = 0; i < seq; i++) {
        double mx = -INFINITY;
        for (int j = 0; j < seq; j++) {
            double s = 0;
            for (int c = 0; c < dk; c++)
                s += q[(size_t)i * ld + c0 + c] * k[(size_t)j * ld + c0 + c];
            p[j] = s / sqrt((double)dk);
            if (p[j] > mx) mx = p[j];
        }
        double sum = 0;
        for (int j = 0; j < seq; j++) { p[j] = exp(p[j] - mx); sum += p[j]; }
        for (int c = 0; c < dk; c++) {
            double s = 0;
            for (int j = 0; j < seq; j++) s += p[j] / sum * v[(size_t)j * ld + c0 + c];
            out[(size_t)i * ld + c0 + c] = s;
        }
    }
    free(p);
}

static void ref_mha(const FeTensor *x, const FeTensor *Wq, const FeTensor *Wk,
                    const FeTensor *Wv, const FeTensor *Wo, int heads, double *y) {
    const int B = x->shape[0], S = x->shape[1], D = x->shape[2], hd = D / heads;
    const size_t n = (size_t)B * S * D;
    double *xd = malloc(sizeof(double) * n), *q = malloc(sizeof(double) * n),
           *k = malloc(sizeof(double) * n), *v = malloc(sizeof(double) * n),
           *cat = malloc(sizeof(double) * n);
    for (size_t i = 0; i < n; i++) xd[i] = ((const float *)x->data)[i];
    ref_proj(xd, Wq->data, q, B * S, D);
    ref_proj(xd, Wk->data, k, B * S, D);
    ref_proj(xd, Wv->data, v, B * S, D);
    for (int b = 0; b < B; b++)
        for (int h = 0; h < heads; h++) {
            const size_t o = (size_t)b * S * D;
            ref_head(q + o, k + o, v + o, cat + o, S, hd, D, h * hd);
        }
    ref_proj(cat, Wo->data, y, B * S, D);
    free(xd); free(q); free(k); free(v); free(cat);
}

/* max |got - want| <= atol + rtol * |want|; and got not all zero. */
static int compare(const float *got, const double *want, size_t n, char *why, size_t wn) {
    double worst = 0, maxabs = 0;
    size_t at = 0;
    int nonzero = 0;
    for (size_t i = 0; i < n; i++) {
        const double e = fabs((double)got[i] - want[i]);
        const double lim = 1e-5 + 1e-4 * fabs(want[i]);
        if (e / lim > worst) { worst = e / lim; at = i; }
        if (got[i] != 0.0f) nonzero = 1;
        if (fabs(want[i]) > maxabs) maxabs = fabs(want[i]);
    }
    if (!nonzero) { snprintf(why, wn, "all outputs 0 (reference max |y| = %.4g)", maxabs); return 0; }
    if (worst > 1.0) {
        snprintf(why, wn, "element %zu: got %.7g want %.7g", at, (double)got[at], want[at]);
        return 0;
    }
    return 1;
}

/* ---- groups ---------------------------------------------------------------- */

static void mha_case(const char *name, int B, int S, int D, int heads) {
    const int sx[] = {B, S, D}, sw[] = {D, D};
    FeTensor *x = rnd(3, sx, 1.0f);
    FeTensor *Wq = rnd(2, sw, 0.7f), *Wk = rnd(2, sw, 0.7f), *Wv = rnd(2, sw, 0.7f),
             *Wo = rnd(2, sw, 0.7f);
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 3, sx);
    const size_t n = (size_t)B * S * D;
    double *want = malloc(sizeof(double) * n);
    ref_mha(x, Wq, Wk, Wv, Wo, heads, want);
    char why[160] = "";
    const FeStatus s = fe_multihead_attention(x, Wq, Wk, Wv, Wo, out, heads);
    int ok = s == FE_OK;
    if (!ok) snprintf(why, sizeof why, "status %d", (int)s);
    else ok = compare(out->data, want, n, why, sizeof why);
    verdict(name, ok, why);
    free(want);
    fe_tensor_free(out); fe_tensor_free(Wo); fe_tensor_free(Wv);
    fe_tensor_free(Wk); fe_tensor_free(Wq); fe_tensor_free(x);
}

static void group_mha_reference(void) {
    mha_case("mha_b1_s1_d1_h1", 1, 1, 1, 1);
    mha_case("mha_b1_s4_d4_h1", 1, 4, 4, 1);
    mha_case("mha_b2_s3_d4_h2", 2, 3, 4, 2);
    mha_case("mha_b1_s5_d6_h3", 1, 5, 6, 3);
    mha_case("mha_b2_s4_d8_h4", 2, 4, 8, 4);
    mha_case("mha_b1_s3_d4_h4_hd1", 1, 3, 4, 4);
    mha_case("mha_b3_s8_d4_h2_seq_gt_hd", 3, 8, 4, 2);
    mha_case("mha_b1_s16_d16_h4", 1, 16, 16, 4);
}

/* Wq = Wk = 0: every score is 0, attention is uniform, each head outputs
 * the mean of its V rows; with Wv = Wo = I the output row is the mean of
 * x's rows in its batch. A closed form that needs no reference code. Also
 * out aliasing x (allowed by the contract). */
static void group_mha_closed_form(void) {
    const int B = 2, S = 3, D = 4, sx[] = {B, S, D}, sw[] = {D, D};
    FeTensor *x = rnd(3, sx, 1.0f);
    FeTensor *Z = fe_tensor_alloc(DTYPE_FLOAT32, 2, sw), *I = fe_tensor_alloc(DTYPE_FLOAT32, 2, sw);
    memset(Z->data, 0, Z->nbytes);
    for (int i = 0; i < D * D; i++) ((float *)I->data)[i] = (i / D == i % D) ? 1.0f : 0.0f;
    float mean[2][4] = {{0}};
    for (int b = 0; b < B; b++)
        for (int t = 0; t < S; t++)
            for (int c = 0; c < D; c++)
                mean[b][c] += ((float *)x->data)[(b * S + t) * D + c] / (float)S;
    for (int pass = 0; pass < 2; pass++) {
        FeTensor *out = pass ? x : fe_tensor_alloc(DTYPE_FLOAT32, 3, sx);
        const FeStatus s = fe_multihead_attention(x, Z, Z, I, I, out, 2);
        int ok = s == FE_OK;
        char why[160] = "";
        if (!ok) snprintf(why, sizeof why, "status %d", (int)s);
        for (int i = 0; ok && i < B * S * D; i++) {
            const float got = ((float *)out->data)[i], want = mean[i / (S * D)][i % D];
            if (fabsf(got - want) > 1e-5f) {
                ok = 0;
                snprintf(why, sizeof why, "element %d: got %.7g want %.7g (mean of rows)", i, got, want);
            }
        }
        verdict(pass ? "mha_uniform_mean_out_aliases_x" : "mha_uniform_mean", ok, why);
        if (!pass) fe_tensor_free(out);
    }
    fe_tensor_free(I); fe_tensor_free(Z); fe_tensor_free(x);
}

/* fe_attention (single head, shared routine) against the same reference. */
static void group_attention_reference(void) {
    const int shapes[][3] = {{1, 3, 4}, {2, 5, 3}, {1, 1, 2}};
    for (int c = 0; c < 3; c++) {
        const int B = shapes[c][0], S = shapes[c][1], dk = shapes[c][2], s3[] = {B, S, dk};
        FeTensor *Q = rnd(3, s3, 1.0f), *K = rnd(3, s3, 1.0f), *V = rnd(3, s3, 1.0f);
        FeTensor *O = fe_tensor_alloc(DTYPE_FLOAT32, 3, s3);
        const size_t n = (size_t)B * S * dk;
        double *q = malloc(sizeof(double) * n), *k = malloc(sizeof(double) * n),
               *v = malloc(sizeof(double) * n), *want = malloc(sizeof(double) * n);
        for (size_t i = 0; i < n; i++) {
            q[i] = ((float *)Q->data)[i]; k[i] = ((float *)K->data)[i]; v[i] = ((float *)V->data)[i];
        }
        for (int b = 0; b < B; b++) {
            const size_t o = (size_t)b * S * dk;
            ref_head(q + o, k + o, v + o, want + o, S, dk, dk, 0);
        }
        char name[64], why[160] = "";
        snprintf(name, sizeof name, "attention_b%d_s%d_dk%d", B, S, dk);
        const FeStatus s = fe_attention(Q, K, V, O);
        int ok = s == FE_OK;
        if (!ok) snprintf(why, sizeof why, "status %d", (int)s);
        else ok = compare(O->data, want, n, why, sizeof why);
        verdict(name, ok, why);
        free(q); free(k); free(v); free(want);
        fe_tensor_free(O); fe_tensor_free(V); fe_tensor_free(K); fe_tensor_free(Q);
    }
}

/* Each refusal: the status, out's header and bytes unchanged. */
static void refused(const char *name, const FeTensor *x, const FeTensor *Wq,
                    const FeTensor *Wk, const FeTensor *Wv, const FeTensor *Wo,
                    FeTensor *out, int heads, FeStatus want) {
    FeTensor h0;
    memset(&h0, 0, sizeof h0);
    unsigned char snap[4096];
    const size_t nb = out && out->data ? (out->nbytes < sizeof snap ? out->nbytes : sizeof snap) : 0;
    if (out) h0 = *out;
    if (nb) memcpy(snap, out->data, nb);
    const FeStatus s = fe_multihead_attention(x, Wq, Wk, Wv, Wo, out, heads);
    char why[160] = "";
    int ok = s == want;
    if (!ok) snprintf(why, sizeof why, "got %d want %d", (int)s, (int)want);
    if (out && memcmp(&h0, out, sizeof h0) != 0) { ok = 0; strncat(why, " out header changed", 40); }
    if (nb && memcmp(snap, out->data, nb) != 0) { ok = 0; strncat(why, " out bytes changed", 40); }
    verdict(name, ok, why);
}

static void group_mha_refused(void) {
    const int B = 2, S = 3, D = 4, sx[] = {B, S, D}, sw[] = {D, D}, s2[] = {S, D},
              sw5[] = {D, D + 1}, sx5[] = {B, S, D + 1}, sxo[] = {B, S + 1, D};
    FeTensor *x = rnd(3, sx, 1.0f), *W = rnd(2, sw, 0.5f), *out = rnd(3, sx, 1.0f);
    FeTensor *x2 = rnd(2, s2, 1.0f), *W5 = rnd(2, sw5, 0.5f), *x5 = rnd(3, sx5, 1.0f),
             *oo = rnd(3, sxo, 1.0f);
    refused("x_rank_2", x2, W, W, W, W, out, 2, FE_ERR_SHAPE);
    refused("heads_not_dividing_d", x, W, W, W, W, out, 3, FE_ERR_SHAPE);
    refused("heads_zero", x, W, W, W, W, out, 0, FE_ERR_SHAPE);
    refused("heads_negative", x, W, W, W, W, out, -2, FE_ERR_SHAPE);
    refused("heads_over_d", x, W, W, W, W, out, 8, FE_ERR_SHAPE);
    refused("wq_d_by_d_plus_1", x, W5, W, W, W, out, 2, FE_ERR_SHAPE);
    refused("wo_d_by_d_plus_1", x, W, W, W, W5, out, 2, FE_ERR_SHAPE);
    refused("x_d_mismatch_weights", x5, W, W, W, W, out, 1, FE_ERR_SHAPE);
    refused("out_seq_mismatch", x, W, W, W, W, oo, 2, FE_ERR_SHAPE);
    refused("null_x", NULL, W, W, W, W, out, 2, FE_ERR_NULL);
    refused("null_out", x, W, W, W, W, NULL, 2, FE_ERR_NULL);
    /* dtype */
    FeTensor xi = *x; xi.dtype = DTYPE_INT32; xi.owns_data = false;
    refused("x_int32", &xi, W, W, W, W, out, 2, FE_ERR_DTYPE);
    FeTensor wi = *W; wi.dtype = DTYPE_INT32; wi.owns_data = false;
    refused("wv_int32", x, W, W, &wi, W, out, 2, FE_ERR_DTYPE);
    /* layout and capacity: a transposed weight, short nbytes, NULL data */
    FeTensor *Wt = fe_tensor_transpose(W, 0, 1);
    refused("wk_transposed_view", x, W, Wt, W, W, out, 2, FE_ERR_SHAPE);
    FeTensor xs = *x; xs.nbytes -= 4; xs.owns_data = false;
    refused("x_nbytes_short", &xs, W, W, W, W, out, 2, FE_ERR_SHAPE);
    FeTensor os = *out; os.nbytes -= 4; os.owns_data = false;
    refused("out_nbytes_short", x, W, W, W, W, &os, 2, FE_ERR_SHAPE);
    FeTensor xn = *x; xn.data = NULL; xn.owns_data = false;
    refused("x_data_null", &xn, W, W, W, W, out, 2, FE_ERR_NULL);
    fe_tensor_free(Wt);
    fe_tensor_free(oo); fe_tensor_free(x5); fe_tensor_free(W5); fe_tensor_free(x2);
    fe_tensor_free(out); fe_tensor_free(W); fe_tensor_free(x);
}

typedef struct { const char *name; void (*fn)(void); } Group;
static const Group groups[] = {
    {"mha_reference", group_mha_reference},
    {"mha_closed_form", group_mha_closed_form},
    {"attention_reference", group_attention_reference},
    {"mha_refused", group_mha_refused},
};

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);   /* a sanitizer abort keeps every earlier line */
    int ran = 0;
    for (size_t gi = 0; gi < sizeof groups / sizeof groups[0]; gi++) {
        if (argc > 1 && strcmp(argv[1], groups[gi].name) != 0) continue;
        ran++;
        printf("[%s]\n", groups[gi].name);
        groups[gi].fn();
    }
    if (!ran) { printf("unknown group '%s'\n", argv[1]); return 2; }
    if (g_fail) { printf("FAIL test_attention: %d of %d cases\n", g_fail, g_cases); return 1; }
    printf("PASS test_attention (%d cases)\n", g_cases);
    return 0;
}
