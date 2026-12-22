// ops/activations.c
#include "ops.h"
#include "backend.h"
#include "op_check.h"
#include <math.h>
#include <string.h>
#include <assert.h>
#include <float.h>

FeStatus fe_relu(const FeTensor *in, FeTensor *out) {
    if (!in || !out) return FE_ERR_NULL;
    /* Both sides are read and written as float32 (scalar loop and the SIMD
     * kernel alike). The output dtype was never checked: an INT8 output of
     * the same element count passed, and the float stores ran 4x past its
     * bytes (an ASan heap-buffer-overflow from a crafted FEMD file). */
    if (in->dtype != DTYPE_FLOAT32 || out->dtype != DTYPE_FLOAT32)
        return FE_ERR_DTYPE;

    int n = fe_tensor_numel(in);
    if (n < 0 || fe_tensor_numel(out) != n) return FE_ERR_SHAPE;
    /* D4: the loop (and the SIMD kernel) walks element i of each side at
     * data + i: a flat index, meaningful only for row-major contiguous
     * strides. A transpose, column slice or broadcast was read (or written)
     * in memory order, not logical order, and FE_OK returned. Any other
     * layout is refused; a caller packs it first (fe_tensor_contiguous). */
    if (!fe_tensor_is_contiguous(in) || !fe_tensor_is_contiguous(out))
        return FE_ERR_SHAPE;
    /* The flat loop touches n floats from each data pointer: both buffers
     * must hold them (a hand-built tensor's nbytes can disagree with its
     * shape). */
    if ((size_t)n > in->nbytes / sizeof(float) ||
        (size_t)n > out->nbytes / sizeof(float))
        return FE_ERR_SHAPE;
    if (n > 0 && (!in->data || !out->data)) return FE_ERR_NULL;

    const float *src = (const float *)in->data;
    float       *dst = (float *)out->data;

    /* In place (the planner's RELU in-place pair) is the same buffer and is
     * safe; a partial overlap is not: the AVX2 kernel loads 8 floats before
     * storing 8, the scalar loop one at a time, so a shifted output reads
     * elements already overwritten, differently on each backend. Compared
     * by distance, so no end pointer is formed. */
    if (n > 0 && src != dst) {
        const uintptr_t a = (uintptr_t)src, b = (uintptr_t)dst;
        const size_t span = (size_t)n * sizeof(float);
        if (a >= b ? a - b < span : b - a < span) return FE_ERR_SHAPE;
    }

    const FeSimdOps *ops = fe_simd_ops();
    if (ops->relu) {
        ops->relu(src, dst, n);
        return FE_OK;
    }

    for (int i = 0; i < n; i++) {
        /* NaN stays NaN; + 0.0f turns -0 into +0 */
        dst[i] = (src[i] < 0.0f ? 0.0f : src[i]) + 0.0f;
    }
    return FE_OK;
}

/*
 * Numerically stable softmax.
 *
 * Naive softmax: exp(x[i]) / sum(exp(x))
 * Problem: exp(large number) overflows float.
 *
 * Stable version: subtract max before exp.
 * exp(x[i] - max) / sum(exp(x - max))
 * This is mathematically identical but never overflows.
 *
 * Applied along the last axis only (standard for classification).
 */
FeStatus fe_softmax(const FeTensor *in, FeTensor *out) {
    if (!in || !out) return FE_ERR_NULL;
    /* Both sides are float32. Only the input's dtype was checked: an INT8
     * or INT16 output of the same element count passed, and the float
     * stores ran 4x / 2x past its bytes (N3-A). nbytes is checked against
     * each shape too, and the output must hold exactly the input's count. */
    int n, n_out;
    FeStatus s = fe_op_dense(in, DTYPE_FLOAT32, 0, &n);
    if (s != FE_OK) return s;
    s = fe_op_dense(out, DTYPE_FLOAT32, 0, &n_out);
    if (s != FE_OK) return s;
    if (n_out != n) return FE_ERR_SHAPE;
    /* Nothing to write; and with a zero extent the product of the other
     * extents need not fit in int, so no row count is formed. */
    if (n == 0) return FE_OK;

    int cols = in->shape[in->ndim - 1];
    int rows = n / cols;                /* cols >= 1 since n > 0 */

    const float *src = (const float *)in->data;
    float       *dst = (float *)out->data;

    for (int r = 0; r < rows; r++) {
        const float *row_in  = src + r * cols;
        float       *row_out = dst + r * cols;

        /* Step 1: find max for numerical stability */
        float max_val = -FLT_MAX;
        for (int c = 0; c < cols; c++) {
            if (row_in[c] > max_val) max_val = row_in[c];
        }

        /* Step 2: compute shifted exp and accumulate sum */
        float sum = 0.0f;
        for (int c = 0; c < cols; c++) {
            row_out[c] = expf(row_in[c] - max_val);
            sum += row_out[c];
        }

        /* Step 3: normalize */
        float inv_sum = 1.0f / sum;
        for (int c = 0; c < cols; c++) {
            row_out[c] *= inv_sum;
        }
    }
    return FE_OK;
}

FeStatus fe_bias_add(const FeTensor *in, const FeTensor *bias, FeTensor *out) {
    if (!in || !bias || !out) return FE_ERR_NULL;
    /* All three are dense float32. Only the input's dtype was checked: an
     * INT8 bias was read 4 bytes per element, an INT8 or smaller output was
     * written past its end, and cols == 0 divided by zero. The bias holds
     * exactly cols elements (shape[0] alone let a [cols, k] bias through). */
    int n, n_bias, n_out;
    FeStatus s = fe_op_dense(in, DTYPE_FLOAT32, 0, &n);
    if (s != FE_OK) return s;
    s = fe_op_dense(bias, DTYPE_FLOAT32, 0, &n_bias);
    if (s != FE_OK) return s;
    s = fe_op_dense(out, DTYPE_FLOAT32, 0, &n_out);
    if (s != FE_OK) return s;

    int cols = in->shape[in->ndim - 1];
    if (bias->shape[0] != cols || n_bias != cols || n_out != n)
        return FE_ERR_SHAPE;
    if (n == 0) return FE_OK;           /* and cols >= 1 below */

    int rows = n / cols;

    const float *src = (const float *)in->data;
    const float *b   = (const float *)bias->data;
    float       *dst = (float *)out->data;

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            dst[r * cols + c] = src[r * cols + c] + b[c];
        }
    }
    return FE_OK;
}

/* Shared shape/dtype validation for elementwise activations. */
static FeStatus validate_act(const FeTensor *in, const FeTensor *out) {
    if (!in || !out) return FE_ERR_NULL;
    if (in->dtype != DTYPE_FLOAT32 || out->dtype != DTYPE_FLOAT32)
        return FE_ERR_DTYPE;
    /* The loops touch numel floats of each: both nbytes must hold them
     * (equal counts alone let a shape larger than its buffer through). */
    int n, n_out;
    FeStatus s = fe_op_dense(in, DTYPE_FLOAT32, 0, &n);
    if (s != FE_OK) return s;
    s = fe_op_dense(out, DTYPE_FLOAT32, 0, &n_out);
    if (s != FE_OK) return s;
    if (n_out != n) return FE_ERR_SHAPE;
    return FE_OK;
}

FeStatus fe_sigmoid(const FeTensor *in, FeTensor *out) {
    FeStatus s = validate_act(in, out);
    if (s != FE_OK) return s;
    int n = fe_tensor_numel(in);
    const float *p = (const float *)in->data;
    float *o = (float *)out->data;
    for (int i = 0; i < n; i++) o[i] = 1.0f / (1.0f + expf(-p[i]));
    return FE_OK;
}

FeStatus fe_tanh(const FeTensor *in, FeTensor *out) {
    FeStatus s = validate_act(in, out);
    if (s != FE_OK) return s;
    int n = fe_tensor_numel(in);
    const float *p = (const float *)in->data;
    float *o = (float *)out->data;
    for (int i = 0; i < n; i++) o[i] = tanhf(p[i]);
    return FE_OK;
}

/* GELU via the tanh approximation (documented choice; no erf dependency). */
#define GELU_COEF 0.7978845608028654f  /* sqrt(2/pi) */

FeStatus fe_gelu(const FeTensor *in, FeTensor *out) {
    FeStatus s = validate_act(in, out);
    if (s != FE_OK) return s;
    int n = fe_tensor_numel(in);
    const float *p = (const float *)in->data;
    float *o = (float *)out->data;
    for (int i = 0; i < n; i++) {
        float x = p[i];
        o[i] = 0.5f * x * (1.0f + tanhf(GELU_COEF * (x + 0.044715f * x * x * x)));
    }
    return FE_OK;
}

/* Exact GELU, ONNX Gelu approximate="none". Differs from fe_gelu by up to
 * 4.7e-4 (at |x| ~ 2.7), which compounds through stacked layers. */
#define GELU_INV_SQRT2 0.7071067811865476f  /* 1/sqrt(2) */

FeStatus fe_gelu_erf(const FeTensor *in, FeTensor *out) {
    FeStatus s = validate_act(in, out);
    if (s != FE_OK) return s;
    int n = fe_tensor_numel(in);
    const float *p = (const float *)in->data;
    float *o = (float *)out->data;
    for (int i = 0; i < n; i++) {
        float x = p[i];
        o[i] = 0.5f * x * (1.0f + erff(x * GELU_INV_SQRT2));
    }
    return FE_OK;
}

FeStatus fe_leaky_relu(const FeTensor *in, FeTensor *out, float negative_slope) {
    FeStatus s = validate_act(in, out);
    if (s != FE_OK) return s;
    int n = fe_tensor_numel(in);
    const float *p = (const float *)in->data;
    float *o = (float *)out->data;
    for (int i = 0; i < n; i++)
        o[i] = p[i] > 0.0f ? p[i] : negative_slope * p[i];
    return FE_OK;
}

FeStatus fe_elu(const FeTensor *in, FeTensor *out, float alpha) {
    FeStatus s = validate_act(in, out);
    if (s != FE_OK) return s;
    int n = fe_tensor_numel(in);
    const float *p = (const float *)in->data;
    float *o = (float *)out->data;
    for (int i = 0; i < n; i++)
        o[i] = p[i] > 0.0f ? p[i] : alpha * (expf(p[i]) - 1.0f);
    return FE_OK;
}

/* Swish (SiLU): x * sigmoid(x). */
FeStatus fe_swish(const FeTensor *in, FeTensor *out) {
    FeStatus s = validate_act(in, out);
    if (s != FE_OK) return s;
    int n = fe_tensor_numel(in);
    const float *p = (const float *)in->data;
    float *o = (float *)out->data;
    for (int i = 0; i < n; i++)
        o[i] = p[i] / (1.0f + expf(-p[i]));
    return FE_OK;
}