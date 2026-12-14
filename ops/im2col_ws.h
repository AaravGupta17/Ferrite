// ops/im2col_ws.h — overflow-checked im2col workspace size (internal).
//
// The one size computation shared by the memory planner
// (fe_node_workspace_bytes) and the conv kernels (fe_conv1d_ws,
// fe_conv2d_ws), so a plan, a FEMD artifact and a kernel always agree on
// what a node needs.
#ifndef FERRITE_IM2COL_WS_H
#define FERRITE_IM2COL_WS_H

#include <stddef.h>
#include <stdint.h>

/*
 * Bytes of im2col scratch for a [rows, cols] column matrix processed t
 * columns at a time: rows * t floats, plus c_out * t for the result tile
 * when t < cols. Every product and sum is formed in uint64_t and checked,
 * and the byte count must fit size_t. These used to be size_t products, so
 * on a 32-bit target rows 32768 x t 32772 (2^32 + 524288 bytes) wrapped to
 * 524288 and a 512 KiB workspace was accepted for it.
 *
 * Requires rows >= 0, c_out >= 0 and 1 <= t <= cols. Returns 1 and writes
 * *bytes, or 0 for any other input or an unrepresentable size (*bytes is
 * then left alone).
 */
static inline int fe_im2col_ws_bytes(int rows, int c_out, int cols, int t,
                                     size_t *bytes) {
    if (rows < 0 || c_out < 0 || t < 1 || t > cols) return 0;
    const uint64_t tt = (uint64_t)t;
    if ((uint64_t)rows > UINT64_MAX / tt) return 0;
    uint64_t floats = (uint64_t)rows * tt;
    if (t < cols) {
        if ((uint64_t)c_out > UINT64_MAX / tt) return 0;
        const uint64_t tile = (uint64_t)c_out * tt;
        if (tile > UINT64_MAX - floats) return 0;
        floats += tile;
    }
    if (floats > UINT64_MAX / sizeof(float)) return 0;
    const uint64_t b = floats * sizeof(float);
#if SIZE_MAX < UINT64_MAX
    if (b > (uint64_t)SIZE_MAX) return 0;
#endif
    *bytes = (size_t)b;
    return 1;
}

/*
 * a * b (and a * b * c) for non-negative ints, refused (0) when negative or
 * above INT32_MAX: the im2col row and position counts the kernels and the
 * planner form from shape fields.
 */
static inline int fe_im2col_mul_int(int a, int b, int *out) {
    if (a < 0 || b < 0) return 0;
    const int64_t p = (int64_t)a * b;
    if (p > INT32_MAX) return 0;
    *out = (int)p;
    return 1;
}

/*
 * Output length of a convolution along one axis: (in + 2*pad - k)/stride + 1,
 * formed in 64 bits. Refused (0) for a negative extent or pad, a stride below
 * 1 (it divided by zero), a kernel wider than the padded input, or a padded
 * extent in + 2*pad above INT32_MAX. In int, 2 * pad overflowed for
 * pad >= 2^30, and a span between -stride and 0 truncated to a length of 1
 * for a kernel that does not fit the input at all. With the padded extent in
 * int, every input position a kernel forms, o*stride + i (- pad), does too.
 */
static inline int fe_conv_out_len(int in, int k, int stride, int pad,
                                  int *out) {
    if (in < 0 || k < 0 || stride < 1 || pad < 0) return 0;
    const int64_t padded = (int64_t)in + 2 * (int64_t)pad;
    if (padded > INT32_MAX || padded < k) return 0;
    *out = (int)((padded - k) / stride + 1);
    return 1;
}

#endif /* FERRITE_IM2COL_WS_H */
