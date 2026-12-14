/* ops/conv2d.c — 2D convolution via im2col -> GEMM (Stage 3, CNN family).
 *
 * Mirrors fe_conv1d: the im2col scratch comes from the memory plan (`ws`,
 * sized by fe_node_workspace_bytes) and may be tiled by output position.
 * Only a direct caller passing ws == NULL gets the pre-planner behaviour,
 * a malloc'd full column matrix freed before returning.
 */
#include "ops.h"
#include "im2col_ws.h"
#include "op_check.h"
#include <stdlib.h>
#include <string.h>

/* Columns p0..p0+t of the im2col matrix for one batch element:
 *   col: [C_in*KH*KW, t], col[r, j] = input[n, c, oh*sh+i-ph, ow*sw+k-pw]
 * with (oh, ow) the output position p0 + j. Padding reads as 0. */
static void im2col2d_tile(const float *src, float *col,
                          int C_in, int H, int W, int KH, int KW, int OW,
                          int sh, int sw, int ph, int pw, int p0, int t) {
    size_t r = 0;
    for (int c = 0; c < C_in; c++) {
        for (int i = 0; i < KH; i++) {
            for (int k = 0; k < KW; k++, r++) {
                float *dst = col + r * (size_t)t;
                for (int j = 0; j < t; j++) {
                    int p  = p0 + j;
                    int ih = (p / OW) * sh + i - ph;
                    int iw = (p % OW) * sw + k - pw;
                    dst[j] = (ih < 0 || ih >= H || iw < 0 || iw >= W)
                           ? 0.0f : src[((size_t)c * H + ih) * W + iw];
                }
            }
        }
    }
}

FeStatus fe_conv2d_ws(const FeTensor *input, const FeTensor *weight,
                      const FeTensor *bias, FeTensor *out,
                      int sh, int sw, int ph, int pw,
                      void *ws, size_t ws_bytes, int tile) {
    if (!input || !weight || !out) return FE_ERR_NULL;
    /* The whole contract before anything is allocated, read or written:
     * dtypes were checked, but no tensor's nbytes against its shape, the
     * bias not at all (read for C_out floats whatever its dtype or length),
     * and 2 * pad overflowed int. */
    int n_in, n_w, n_out;
    FeStatus s = fe_op_dense(input, DTYPE_FLOAT32, 4, &n_in);
    if (s != FE_OK) return s;
    s = fe_op_dense(weight, DTYPE_FLOAT32, 4, &n_w);
    if (s != FE_OK) return s;
    s = fe_op_dense(out, DTYPE_FLOAT32, 4, &n_out);
    if (s != FE_OK) return s;

    int N = input->shape[0];
    int C_in = input->shape[1];
    int H = input->shape[2], W = input->shape[3];

    int C_out = weight->shape[0];
    int KH = weight->shape[2], KW = weight->shape[3];
    if (weight->shape[1] != C_in) return FE_ERR_SHAPE;
    if (bias) {
        s = fe_op_dense(bias, DTYPE_FLOAT32, 1, NULL);
        if (s != FE_OK) return s;
        if (bias->shape[0] != C_out) return FE_ERR_SHAPE;
    }

    int OH, OW;
    if (!fe_conv_out_len(H, KH, sh, ph, &OH) ||
        !fe_conv_out_len(W, KW, sw, pw, &OW)) return FE_ERR_SHAPE;
    if (OH < 1 || OW < 1) return FE_ERR_SHAPE;
    if (out->shape[0] != N || out->shape[1] != C_out ||
        out->shape[2] != OH || out->shape[3] != OW) return FE_ERR_SHAPE;
    /* Nothing to write; otherwise the dot products need a non-empty input
     * and weight (an empty one's data may be NULL, and is indexed). */
    if (n_out == 0) return FE_OK;
    if (n_in == 0 || n_w == 0) return FE_ERR_SHAPE;

    /* K: rows of the im2col matrix; P: output positions. */
    int K, P, ck;
    if (!fe_im2col_mul_int(C_in, KH, &ck) ||
        !fe_im2col_mul_int(ck, KW, &K) ||
        !fe_im2col_mul_int(OH, OW, &P)) return FE_ERR_SHAPE;
    int T = (tile <= 0 || tile >= P) ? P : tile;
    /* Checked in 64 bits: as a size_t product it wrapped on 32-bit targets
     * and a too-small workspace (or malloc) was accepted. Refused before
     * anything is allocated, compared or written. */
    size_t need_bytes;
    if (!fe_im2col_ws_bytes(K, C_out, P, T, &need_bytes))
        return FE_ERR_SHAPE;

    void *owned = NULL;
    if (!ws) {
        owned = malloc(need_bytes);
        if (!owned) return FE_ERR_NOMEM;
        ws = owned;
    } else if (ws_bytes < need_bytes) {
        return FE_ERR_NOMEM;
    } else if ((uintptr_t)ws % _Alignof(float) != 0) {
        return FE_ERR_BOUNDS;           /* used as a float array */
    }
    float *col   = (float *)ws;
    float *otile = col + (size_t)K * T;

    /* Weight as [C_out, K] — same memory, a stack view. */
    FeTensor Wv = *weight;
    Wv.ndim = 2;
    Wv.shape[0] = C_out; Wv.shape[1] = K;
    Wv.strides[0] = K;   Wv.strides[1] = 1;
    Wv.owns_data = false;

    for (int n = 0; n < N && s == FE_OK; n++) {
        const float *src = (const float *)input->data + (size_t)n * C_in * H * W;
        float *outn = (float *)out->data + (size_t)n * C_out * P;

        for (int p0 = 0; p0 < P; p0 += T) {
            int t = (P - p0 < T) ? P - p0 : T;
            im2col2d_tile(src, col, C_in, H, W, KH, KW, OW,
                          sh, sw, ph, pw, p0, t);

            FeTensor colT;
            memset(&colT, 0, sizeof(colT));
            colT.data = col; colT.dtype = DTYPE_FLOAT32; colT.ndim = 2;
            colT.shape[0] = K; colT.shape[1] = t;
            colT.strides[0] = t; colT.strides[1] = 1;
            colT.nbytes = (size_t)K * t * sizeof(float);

            int direct = (t == P);
            FeTensor C;
            memset(&C, 0, sizeof(C));
            C.data = direct ? (void *)outn : (void *)otile;
            C.dtype = DTYPE_FLOAT32; C.ndim = 2;
            C.shape[0] = C_out; C.shape[1] = t;
            C.strides[0] = t; C.strides[1] = 1;
            C.nbytes = (size_t)C_out * t * sizeof(float);

            s = fe_matmul(&Wv, &colT, &C);
            if (s != FE_OK) break;

            if (!direct)
                for (int oc = 0; oc < C_out; oc++)
                    memcpy(outn + (size_t)oc * P + p0,
                           otile + (size_t)oc * t, (size_t)t * sizeof(float));

            if (bias) {
                const float *b = (const float *)bias->data;
                for (int oc = 0; oc < C_out; oc++) {
                    float *o = outn + (size_t)oc * P + p0;
                    for (int j = 0; j < t; j++) o[j] += b[oc];
                }
            }
        }
    }

    free(owned);
    return s;
}

FeStatus fe_dwconv2d(const FeTensor *input, const FeTensor *weight,
                     const FeTensor *bias, FeTensor *out,
                     int sh, int sw, int ph, int pw) {
    if (!input || !weight || !out) return FE_ERR_NULL;
    /* As fe_conv2d_ws: every tensor's nbytes against its shape, the bias's
     * dtype and length (it was read for C floats unchecked), and the output
     * size in 64 bits. */
    int n_in, n_w, n_out;
    FeStatus s = fe_op_dense(input, DTYPE_FLOAT32, 4, &n_in);
    if (s != FE_OK) return s;
    s = fe_op_dense(weight, DTYPE_FLOAT32, 4, &n_w);
    if (s != FE_OK) return s;
    s = fe_op_dense(out, DTYPE_FLOAT32, 4, &n_out);
    if (s != FE_OK) return s;
    int N = input->shape[0], C = input->shape[1];
    int H = input->shape[2], W = input->shape[3];
    int KH = weight->shape[2], KW = weight->shape[3];
    if (weight->shape[0] != C || weight->shape[1] != 1) return FE_ERR_SHAPE;
    if (bias) {
        s = fe_op_dense(bias, DTYPE_FLOAT32, 1, NULL);
        if (s != FE_OK) return s;
        if (bias->shape[0] != C) return FE_ERR_SHAPE;
    }
    int OH, OW;
    if (!fe_conv_out_len(H, KH, sh, ph, &OH) ||
        !fe_conv_out_len(W, KW, sw, pw, &OW)) return FE_ERR_SHAPE;
    if (OH < 1 || OW < 1) return FE_ERR_SHAPE;
    if (out->shape[0] != N || out->shape[1] != C ||
        out->shape[2] != OH || out->shape[3] != OW) return FE_ERR_SHAPE;
    if (n_out == 0) return FE_OK;
    if (n_in == 0 || n_w == 0) return FE_ERR_SHAPE;

    const float *x = (const float *)input->data;
    const float *w = (const float *)weight->data;
    const float *b = bias ? (const float *)bias->data : NULL;
    float *y = (float *)out->data;
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            const float *xc = x + ((size_t)n * C + c) * H * W;
            const float *wc = w + (size_t)c * KH * KW;
            float *yc = y + ((size_t)n * C + c) * OH * OW;
            for (int oh = 0; oh < OH; oh++) {
                for (int ow = 0; ow < OW; ow++) {
                    float acc = 0.0f;
                    for (int i = 0; i < KH; i++) {
                        int ih = oh * sh + i - ph;
                        if (ih < 0 || ih >= H) continue;
                        for (int k = 0; k < KW; k++) {
                            int iw = ow * sw + k - pw;
                            if (iw < 0 || iw >= W) continue;
                            acc += xc[ih * W + iw] * wc[i * KW + k];
                        }
                    }
                    yc[oh * OW + ow] = acc + (b ? b[c] : 0.0f);
                }
            }
        }
    }
    return FE_OK;
}

FeStatus fe_conv2d(const FeTensor *input, const FeTensor *weight,
                   const FeTensor *bias, FeTensor *out,
                   int sh, int sw, int ph, int pw) {
    return fe_conv2d_ws(input, weight, bias, out, sh, sw, ph, pw, NULL, 0, 0);
}
