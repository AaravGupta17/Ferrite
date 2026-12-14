#include "ops.h"
#include "backend.h"
#include "op_check.h"
#include <string.h>
#include <assert.h>

/*
 * Naive matmul: C = A @ B
 *
 * This is the reference implementation — correct but not optimized.
 * It exists to validate correctness before we add SIMD kernels, and
 * serves as the fallback path on hardware without vector support.
 *
 * Memory access pattern:
 *   A[i][k] — row-major access, stride 1 in inner loop. Cache-friendly.
 *   B[k][j] — column access, stride N in inner loop. Cache-unfriendly.
 *
 * This is the fundamental matmul performance problem.
 * The active SIMD backend (simd/backend.h) fixes this with tiling.
 */
FeStatus fe_matmul_scalar(const FeTensor *A, const FeTensor *B, FeTensor *C) {
    /* Dtypes and shapes were checked, but not one tensor's nbytes against
     * its shape: a C (or A, B) whose shape outgrew its buffer was zeroed
     * and accumulated past the end. */
    int M, K, N;
    FeStatus s = fe_op_matmul_check(A, B, C, &M, &K, &N);
    if (s != FE_OK) return s;
    if ((size_t)M * N == 0) return FE_OK;   /* empty C: nothing to write */

    const float *a = (const float *)A->data;
    const float *b = (const float *)B->data;
    float       *c = (float *)C->data;

    /* Zero output — caller may pass uninitialized buffer */
    memset(c, 0, (size_t)M * N * sizeof(float));

    /*
     * Standard triple loop.
     * Loop order i-k-j (not i-j-k) improves B access slightly
     * by keeping the k-stride on B in the innermost position,
     * but column access on B is still the bottleneck.
     */
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            float a_ik = a[i * K + k];
            for (int j = 0; j < N; j++) {
                c[i * N + j] += a_ik * b[k * N + j];
            }
        }
    }

    return FE_OK;
}

/*
 * Public entry point: C = A @ B
 *
 * Dispatches through the SIMD backend table (simd/backend.h): the active
 * backend's matmul kernel runs when present, falling back to the scalar
 * reference implementation either on a scalar-only build or if the vector
 * path returns anything other than FE_OK. New backends (NEON) slot in via
 * the table without touching ops/.
 */
FeStatus fe_matmul(const FeTensor *A, const FeTensor *B, FeTensor *C) {
    /*
     * The active SIMD backend's tiled kernel packs an MC=64-row tile of A
     * and an NR=8-col tile of B once, then reuses the packed B tile across
     * every row in that A-tile — the packing cost is amortized over up to
     * 64 rows of compute. With M == 1 there is exactly one row: zero
     * reuse, so packing is pure overhead with nothing to amortize it
     * against.
     *
     * Measured on AcousticLeakNet's post-flatten FC layer
     * (M=1, K=65536, N=128): naive 1.79 ms vs. AVX2 5.65 ms — a 3.2x
     * *regression*, not a speedup. Route M==1 straight to scalar, which
     * is faster here and has no packing overhead to begin with.
     */
    /* Validated here, before either path is chosen; each kernel checks
     * again on its own. */
    int M, K, N;
    FeStatus s = fe_op_matmul_check(A, B, C, &M, &K, &N);
    if (s != FE_OK) return s;
    if (M == 1) {
        return fe_matmul_scalar(A, B, C);
    }

    const FeSimdOps *ops = fe_simd_ops();
    if (ops->matmul) {
        s = ops->matmul(A, B, C);
        if (s == FE_OK) return s;
        /* fall through to scalar on any vector-path failure */
    }
    return fe_matmul_scalar(A, B, C);
}

FeStatus fe_linear(const FeTensor *A, const FeTensor *W,
                   const FeTensor *b, FeTensor *C) {
    /* The bias must be exactly [N], as the INT8/INT16 linear kernels already
     * require. fe_bias_add alone only compares shape[0] with N, so a
     * per-row [M,N] or [M,1] bias with M == N would pass and be applied as
     * if it were a row vector. It is checked in full (dtype, nbytes) here,
     * before the matmul writes C: an INT8 bias used to be found only by the
     * read past its end, after C was already overwritten. */
    if (!b) return FE_ERR_NULL;
    if (!W) return FE_ERR_NULL;
    FeStatus s = fe_op_dense(b, DTYPE_FLOAT32, 1, NULL);
    if (s != FE_OK) return s;
    if (W->ndim != 2 || b->shape[0] != W->shape[1])
        return FE_ERR_SHAPE;

    /* C = A @ W */
    s = fe_matmul(A, W, C);
    if (s != FE_OK) return s;

    /* C += b (broadcast) */
    return fe_bias_add(C, b, C);
}
