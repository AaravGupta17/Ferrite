// tests/test_conv1d.c
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <assert.h>
#include "../core/tensor.h"
#include "../ops/ops.h"

#define EPSILON 1e-4f

static int nearly_equal(float a, float b) {
    return fabsf(a - b) < EPSILON;
}

/*
 * Test 1: single filter, no padding, stride 1.
 *
 * input:  [1, 1, 5] = [1, 2, 3, 4, 5]
 * filter: [1, 1, 3] = [1, 0, -1]  (edge detector)
 * output: [1, 1, 3]
 *
 * Expected:
 *   p=0: 1*1 + 2*0 + 3*(-1) = -2
 *   p=1: 2*1 + 3*0 + 4*(-1) = -2
 *   p=2: 3*1 + 4*0 + 5*(-1) = -2
 */
static void test_conv1d_edge_detector(void) {
    int s_in[]  = {1, 1, 5};
    int s_w[]   = {1, 1, 3};
    int s_out[] = {1, 1, 3};

    FeTensor *input  = fe_tensor_alloc(DTYPE_FLOAT32, 3, s_in);
    FeTensor *weight = fe_tensor_alloc(DTYPE_FLOAT32, 3, s_w);
    FeTensor *out    = fe_tensor_alloc(DTYPE_FLOAT32, 3, s_out);

    float in_data[] = {1, 2, 3, 4, 5};
    float w_data[]  = {1, 0, -1};
    memcpy(input->data,  in_data, sizeof(in_data));
    memcpy(weight->data, w_data,  sizeof(w_data));

    assert(fe_conv1d(input, weight, NULL, out, 1, 0) == FE_OK);

    float *o = (float *)out->data;
    assert(nearly_equal(o[0], -2.0f));
    assert(nearly_equal(o[1], -2.0f));
    assert(nearly_equal(o[2], -2.0f));

    fe_tensor_free(input);
    fe_tensor_free(weight);
    fe_tensor_free(out);
    printf("PASS test_conv1d_edge_detector\n");
}

/*
 * Test 2: multiple channels and filters.
 *
 * input:  [1, 2, 4] — 2 channels, length 4
 * filter: [3, 2, 2] — 3 output channels, kernel size 2
 * output: [1, 3, 3]
 *
 * All weights = 1, all inputs = 1.
 * Each output = sum of C_in * K = 2 * 2 = 4 ones = 4.0
 */
static void test_conv1d_multichannel(void) {
    int s_in[]  = {1, 2, 4};
    int s_w[]   = {3, 2, 2};
    int s_out[] = {1, 3, 3};

    FeTensor *input  = fe_tensor_alloc(DTYPE_FLOAT32, 3, s_in);
    FeTensor *weight = fe_tensor_alloc(DTYPE_FLOAT32, 3, s_w);
    FeTensor *out    = fe_tensor_alloc(DTYPE_FLOAT32, 3, s_out);

    float *id = (float *)input->data;
    float *wd = (float *)weight->data;
    for (int i = 0; i < 2*4; i++) id[i] = 1.0f;
    for (int i = 0; i < 3*2*2; i++) wd[i] = 1.0f;

    assert(fe_conv1d(input, weight, NULL, out, 1, 0) == FE_OK);

    float *o = (float *)out->data;
    for (int i = 0; i < 3*3; i++)
        assert(nearly_equal(o[i], 4.0f));

    fe_tensor_free(input);
    fe_tensor_free(weight);
    fe_tensor_free(out);
    printf("PASS test_conv1d_multichannel\n");
}

/*
 * Test 3: padding correctness.
 *
 * input:  [1, 1, 3] = [1, 2, 3]
 * filter: [1, 1, 3] = [1, 1, 1]  (sum filter)
 * pad=1, stride=1 → L_out = (3 - 3 + 2) / 1 + 1 = 3
 *
 * Expected (with zero padding):
 *   p=0: 0*1 + 1*1 + 2*1 = 3
 *   p=1: 1*1 + 2*1 + 3*1 = 6
 *   p=2: 2*1 + 3*1 + 0*1 = 5
 */
static void test_conv1d_padding(void) {
    int s_in[]  = {1, 1, 3};
    int s_w[]   = {1, 1, 3};
    int s_out[] = {1, 1, 3};

    FeTensor *input  = fe_tensor_alloc(DTYPE_FLOAT32, 3, s_in);
    FeTensor *weight = fe_tensor_alloc(DTYPE_FLOAT32, 3, s_w);
    FeTensor *out    = fe_tensor_alloc(DTYPE_FLOAT32, 3, s_out);

    float in_data[] = {1, 2, 3};
    float w_data[]  = {1, 1, 1};
    memcpy(input->data,  in_data, sizeof(in_data));
    memcpy(weight->data, w_data,  sizeof(w_data));

    assert(fe_conv1d(input, weight, NULL, out, 1, 1) == FE_OK);

    float *o = (float *)out->data;
    assert(nearly_equal(o[0], 3.0f));
    assert(nearly_equal(o[1], 6.0f));
    assert(nearly_equal(o[2], 5.0f));

    fe_tensor_free(input);
    fe_tensor_free(weight);
    fe_tensor_free(out);
    printf("PASS test_conv1d_padding\n");
}

/*
 * F-07C: the conv kernels refuse an unrepresentable im2col workspace size
 * before allocating, comparing or writing. The audit's reproducer shapes
 * (32768 rows x 32772 columns = 2^32 + 524288 bytes) with a 512 KiB
 * workspace: on 32-bit the size cannot be represented (FE_ERR_SHAPE; it
 * used to wrap to exactly 512 KiB and pass); on 64-bit it is the true
 * 4 GiB, which 512 KiB does not cover (FE_ERR_NOMEM). The workspace is
 * guarded. Tensors are hand-built over a small dummy buffer: a kernel that
 * got past the size check would write it (and past it).
 */
static unsigned char g_ws_buf[524288 + 128];
static float g_dummy[64];

static FeTensor hand(int ndim, const int *shape) {
    FeTensor t;
    memset(&t, 0, sizeof t);
    t.data = g_dummy; t.dtype = DTYPE_FLOAT32; t.ndim = ndim;
    for (int d = 0; d < ndim; d++) t.shape[d] = shape[d];
    t.nbytes = sizeof g_dummy;
    return t;
}

/* A real tensor of this shape (at most ~128 KiB here), every byte 0x5A. N3:
 * the kernels now check each tensor's nbytes against its shape first, so the
 * reproducer shapes must be backed for the workspace-size check -- the thing
 * this test is about -- to be what refuses them. */
static FeTensor *backed(int ndim, const int *shape) {
    FeTensor *t = fe_tensor_alloc(DTYPE_FLOAT32, ndim, shape);
    assert(t);
    memset(t->data, 0x5A, t->nbytes);
    return t;
}

static void backed_free_intact(FeTensor *t) {
    for (size_t i = 0; i < t->nbytes; i++)
        assert(((unsigned char *)t->data)[i] == 0x5A);
    fe_tensor_free(t);
}

static void test_conv_ws_overflow(void) {
    const FeStatus want = sizeof(size_t) < 8 ? FE_ERR_SHAPE : FE_ERR_NOMEM;
    void *ws = g_ws_buf + 64;
    memset(g_ws_buf, 0xA5, sizeof g_ws_buf);
    memset(g_dummy, 0x5A, sizeof g_dummy);

    /* conv1d: L 1, K 32768, pad 32769 -> L_out 32772; rows 32768. */
    FeTensor *in1 = backed(3, (int[]){1, 1, 1});
    FeTensor *w1  = backed(3, (int[]){1, 1, 32768});
    FeTensor *o1  = backed(3, (int[]){1, 1, 32772});
    assert(fe_conv1d_ws(in1, w1, NULL, o1, 1, 32769, ws, 524288, 0) == want);
    backed_free_intact(in1); backed_free_intact(w1); backed_free_intact(o1);
    /* conv2d: 1x1 input, 32768x1 kernel, pads 16385/4096 -> 4 x 8193. */
    FeTensor *in2 = backed(4, (int[]){1, 1, 1, 1});
    FeTensor *w2  = backed(4, (int[]){1, 1, 32768, 1});
    FeTensor *o2  = backed(4, (int[]){1, 1, 4, 8193});
    assert(fe_conv2d_ws(in2, w2, NULL, o2, 1, 1, 16385, 4096, ws, 524288, 0) == want);
    backed_free_intact(in2); backed_free_intact(w2); backed_free_intact(o2);

    /* Row counts past int, no workspace given: refused before the malloc
     * (the int product used to overflow). Such shapes cannot be backed;
     * since N3 their nbytes refuses them first, the overflow-checked
     * products staying behind as a second line. */
    FeTensor w3 = hand(3, (int[]){1, 65536, 65536});
    FeTensor in3 = hand(3, (int[]){1, 65536, 1});
    FeTensor o3 = hand(3, (int[]){1, 1, 2});      /* L_out (1-65536+65536)+1 */
    assert(fe_conv1d_ws(&in3, &w3, NULL, &o3, 1, 32768, NULL, 0, 0) == FE_ERR_SHAPE);
    FeTensor w4 = hand(4, (int[]){1, 2, 32768, 32768});
    FeTensor in4 = hand(4, (int[]){1, 2, 32768, 32768});
    FeTensor o4 = hand(4, (int[]){1, 1, 1, 1});
    assert(fe_conv2d_ws(&in4, &w4, NULL, &o4, 1, 1, 0, 0, NULL, 0, 0) == FE_ERR_SHAPE);
    /* 65537 x 65537 wraps to a positive 131073 as an int product. */
    FeTensor w5 = hand(4, (int[]){1, 65537, 1, 65537});
    FeTensor in5 = hand(4, (int[]){1, 65537, 1, 65537});
    assert(fe_conv2d_ws(&in5, &w5, NULL, &o4, 1, 1, 0, 0, NULL, 0, 0) == FE_ERR_SHAPE);
    FeTensor w6 = hand(3, (int[]){1, 65537, 65537});
    FeTensor in6 = hand(3, (int[]){1, 65537, 65537});
    FeTensor o6 = hand(3, (int[]){1, 1, 1});
    assert(fe_conv1d_ws(&in6, &w6, NULL, &o6, 1, 0, NULL, 0, 0) == FE_ERR_SHAPE);

    for (size_t i = 0; i < sizeof g_ws_buf; i++) assert(g_ws_buf[i] == 0xA5);
    for (size_t i = 0; i < sizeof g_dummy; i++)
        assert(((unsigned char *)g_dummy)[i] == 0x5A);

    /* A small, representable need (3 rows x 2 columns = 24 bytes): one byte
     * short is refused, the exact size runs. */
    float x[4] = {1, 2, 3, 4}, k3[3] = {1, 1, 1}, y[2], wsb[13];
    FeTensor *xi = fe_tensor_from_data(x, DTYPE_FLOAT32, 3, (int[]){1, 1, 4});
    FeTensor *wk = fe_tensor_from_data(k3, DTYPE_FLOAT32, 3, (int[]){1, 1, 3});
    FeTensor *yo = fe_tensor_from_data(y, DTYPE_FLOAT32, 3, (int[]){1, 1, 2});
    assert(xi && wk && yo);
    assert(fe_conv1d_ws(xi, wk, NULL, yo, 1, 0, wsb, 3 * 2 * 4 - 1, 0) == FE_ERR_NOMEM);
    assert(fe_conv1d_ws(xi, wk, NULL, yo, 1, 0, wsb, 3 * 2 * 4, 0) == FE_OK);
    assert(y[0] == 6.0f && y[1] == 9.0f);
    fe_tensor_free(xi); fe_tensor_free(wk); fe_tensor_free(yo);
    printf("PASS test_conv_ws_overflow (size_t is %u bits)\n",
           (unsigned)(sizeof(size_t) * 8));
}

int main(void) {
    test_conv1d_edge_detector();
    test_conv1d_multichannel();
    test_conv1d_padding();
    test_conv_ws_overflow();
    printf("\nAll tests passed.\n");
    return 0;
}