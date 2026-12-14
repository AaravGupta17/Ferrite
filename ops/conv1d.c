// ops/conv1d.c
#include "ops.h"
#include "im2col_ws.h"
#include "op_check.h"
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <stdlib.h>
/*
 * im2col for one batch element.
 *
 * Reshapes input patches into columns so that convolution
 * becomes a single matrix multiplication.
 *
 * For each output position p in [0, L_out):
 *   col[:, p] = input[batch_idx, :, p*stride : p*stride+K]  (flattened)
 *
 * col shape: [C_in * K, L_out]
 * Zero-padding is applied implicitly — out-of-bounds reads return 0.
 */
FeStatus fe_im2col(const FeTensor *input, FeTensor *col,
                   int K, int stride, int pad,
                   int batch_idx) {
    if (!input || !col) return FE_ERR_NULL;
    /* Nothing was validated: the column matrix was zeroed and filled for
     * C_in*K*L_out floats whatever its own shape, dtype and nbytes, and any
     * batch_idx was added to the input pointer. col must be exactly
     * [C_in*K, L_out] for this input, K, stride and pad. */
    FeStatus s = fe_op_dense(input, DTYPE_FLOAT32, 3, NULL);
    if (s != FE_OK) return s;
    s = fe_op_dense(col, DTYPE_FLOAT32, 2, NULL);
    if (s != FE_OK) return s;

    int C_in  = input->shape[1];
    int L     = input->shape[2];
    int rows, L_out;
    if (!fe_conv_out_len(L, K, stride, pad, &L_out) ||
        !fe_im2col_mul_int(C_in, K, &rows) ||
        col->shape[0] != rows || col->shape[1] != L_out)
        return FE_ERR_SHAPE;
    if (batch_idx < 0 || batch_idx >= input->shape[0]) return FE_ERR_BOUNDS;
    if (rows == 0) return FE_OK;        /* empty column matrix */

    const float *src = (const float *)input->data
                     + (size_t)batch_idx * C_in * L;
    float *dst = (float *)col->data;

    /* Zero the output — handles padding implicitly */
    memset(dst, 0, (size_t)C_in * K * L_out * sizeof(float));

    for (int ic = 0; ic < C_in; ic++) {
        for (int k = 0; k < K; k++) {
            for (int p = 0; p < L_out; p++) {
                int src_pos = p * stride + k - pad;
                if (src_pos < 0 || src_pos >= L) continue;  /* padding */
                dst[(ic * K + k) * L_out + p] =
                    src[ic * L + src_pos];
            }
        }
    }
    return FE_OK;
}

/*
 * Conv1d via im2col + matmul, in column tiles.
 *
 * For each batch element and each tile of T output positions:
 *   1. im2col(input[n], p0..p0+T) -> col [C_in*K, T]
 *   2. weight viewed as              W   [C_out, C_in*K]
 *   3. W @ col -> [C_out, T], scattered into out[n]
 *   4. add bias if provided
 *
 * Untiled (T == L_out) the GEMM writes straight into out[n] and the
 * workspace is the whole column matrix -- the original algorithm. Tiling
 * shrinks the workspace from C_in*K*L_out floats to (C_in*K + C_out)*T at
 * the price of more, smaller GEMMs. Every output element is still one dot
 * product over the same k order.
 *
 * `ws` is scratch the memory planner reserved inside the activation arena
 * (fe_node_workspace_bytes computes the same size). With ws == NULL the
 * kernel mallocs its own, the pre-planner behaviour kept for direct callers.
 */
FeStatus fe_conv1d_ws(const FeTensor *input, const FeTensor *weight,
                      const FeTensor *bias,  FeTensor *out,
                      int stride, int pad,
                      void *ws, size_t ws_bytes, int tile) {
    if (!input || !weight || !out) return FE_ERR_NULL;
    /*
     * The whole contract, before anything is allocated, read or written
     * (N3-B). No dtype was checked: the im2col, GEMM and bias stores wrote
     * float32 into whatever the output was (an INT8 output overran 4x, on
     * the untiled, tiled and workspace paths alike), an INT8 input or
     * weight was read as floats, and the bias was read for C_out floats
     * whatever its dtype or length. Each tensor's nbytes must also cover
     * its shape, stride 0 divided by zero, and 2 * pad overflowed int.
     */
    int n_in, n_w, n_out;
    FeStatus s = fe_op_dense(input, DTYPE_FLOAT32, 3, &n_in);
    if (s != FE_OK) return s;
    s = fe_op_dense(weight, DTYPE_FLOAT32, 3, &n_w);
    if (s != FE_OK) return s;
    s = fe_op_dense(out, DTYPE_FLOAT32, 3, &n_out);
    if (s != FE_OK) return s;

    int batch = input->shape[0];
    int C_in  = input->shape[1];
    int L     = input->shape[2];
    int C_out = weight->shape[0];
    int K     = weight->shape[2];

    if (weight->shape[1] != C_in) return FE_ERR_SHAPE;
    if (bias) {
        s = fe_op_dense(bias, DTYPE_FLOAT32, 1, NULL);
        if (s != FE_OK) return s;
        if (bias->shape[0] != C_out) return FE_ERR_SHAPE;
    }

    int L_out;
    if (!fe_conv_out_len(L, K, stride, pad, &L_out)) return FE_ERR_SHAPE;
    if (L_out <= 0)              return FE_ERR_SHAPE;
    if (out->shape[0] != batch)  return FE_ERR_SHAPE;
    if (out->shape[1] != C_out)  return FE_ERR_SHAPE;
    if (out->shape[2] != L_out)  return FE_ERR_SHAPE;
    /* Nothing to write. Otherwise every output element is a dot product
     * over C_in*K input and weight values, so neither may be empty (an
     * empty input's data may be NULL, and is indexed below). */
    if (n_out == 0) return FE_OK;
    if (n_in == 0 || n_w == 0) return FE_ERR_SHAPE;

    int rows;
    if (!fe_im2col_mul_int(C_in, K, &rows)) return FE_ERR_SHAPE;
    int T = (tile <= 0 || tile >= L_out) ? L_out : tile;
    /* Checked in 64 bits: as a size_t product it wrapped on 32-bit targets
     * and a too-small workspace (or malloc) was accepted. Refused before
     * anything is allocated, compared or written. */
    size_t need_bytes;
    if (!fe_im2col_ws_bytes(rows, C_out, L_out, T, &need_bytes))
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
    float *otile = col + (size_t)rows * T;

    /* Weight as [C_out, C_in*K]: the same bytes through a stack view, so
     * the kernel allocates nothing. */
    FeTensor W = *weight;
    W.ndim = 2;
    W.shape[0] = C_out;  W.shape[1] = rows;
    W.strides[0] = rows; W.strides[1] = 1;
    W.owns_data = false;

    for (int n = 0; n < batch && s == FE_OK; n++) {
        const float *src = (const float *)input->data + (size_t)n * C_in * L;
        float *outn = (float *)out->data + (size_t)n * C_out * L_out;

        for (int p0 = 0; p0 < L_out; p0 += T) {
            int t = (L_out - p0 < T) ? L_out - p0 : T;

            for (int ic = 0; ic < C_in; ic++) {
                for (int k = 0; k < K; k++) {
                    float *dst = col + (size_t)(ic * K + k) * t;
                    for (int j = 0; j < t; j++) {
                        int pos = (p0 + j) * stride + k - pad;
                        dst[j] = (pos < 0 || pos >= L) ? 0.0f
                                                       : src[ic * L + pos];
                    }
                }
            }

            FeTensor colT;
            memset(&colT, 0, sizeof(colT));
            colT.data = col; colT.dtype = DTYPE_FLOAT32; colT.ndim = 2;
            colT.shape[0] = rows; colT.shape[1] = t;
            colT.strides[0] = t;  colT.strides[1] = 1;
            colT.nbytes = (size_t)rows * t * sizeof(float);

            int direct = (t == L_out);
            FeTensor C;
            memset(&C, 0, sizeof(C));
            C.data = direct ? (void *)outn : (void *)otile;
            C.dtype = DTYPE_FLOAT32; C.ndim = 2;
            C.shape[0] = C_out; C.shape[1] = t;
            C.strides[0] = t;   C.strides[1] = 1;
            C.nbytes = (size_t)C_out * t * sizeof(float);

            s = fe_matmul(&W, &colT, &C);
            if (s != FE_OK) break;

            if (!direct)
                for (int oc = 0; oc < C_out; oc++)
                    memcpy(outn + (size_t)oc * L_out + p0,
                           otile + (size_t)oc * t, (size_t)t * sizeof(float));

            if (bias) {
                const float *b = (const float *)bias->data;
                for (int oc = 0; oc < C_out; oc++) {
                    float *o = outn + (size_t)oc * L_out + p0;
                    for (int j = 0; j < t; j++) o[j] += b[oc];
                }
            }
        }
    }

    free(owned);
    return s;
}

FeStatus fe_conv1d(const FeTensor *input, const FeTensor *weight,
                   const FeTensor *bias,  FeTensor *out,
                   int stride, int pad) {
    return fe_conv1d_ws(input, weight, bias, out, stride, pad, NULL, 0, 0);
}
