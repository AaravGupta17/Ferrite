/*
 * tests/test_silent_wrong.c — models and graphs that used to load and then
 * crash, or compute something other than what they say.
 *
 * Every case here was found by running single-operator models through
 * Ferrite and ONNX Runtime side by side. A case now either gives the ONNX
 * answer or is refused at load; expected values are worked out by hand.
 *
 * The models are encoded by the small protobuf writer below, so the test
 * needs no fixture files and no Python.
 */
#include <assert.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/allocator.h"
#include "../core/tensor.h"
#include "../graph/graph.h"
#include "../importer/onnx.h"
#include "../ops/ops.h"
#include "../optim/optim.h"
#include "../optim/shape_infer.h"
#include "../planner/memory_planner.h"
#include "../quantization/quant.h"
#include "../runtime/engine.h"
#include "../runtime/model_ser.h"
#include "../simd/backend.h"

#define MODEL_PATH "tests/silent_wrong_case.onnx"

/* ---- protobuf writer ----------------------------------------------------- */

typedef struct { unsigned char b[8192]; size_t n; } Buf;

static void put(Buf *o, const void *p, size_t n) {
    assert(o->n + n <= sizeof o->b);
    if (n) memcpy(o->b + o->n, p, n);
    o->n += n;
}
static void varint(Buf *o, long long sv) {
    unsigned long long v = (unsigned long long)sv;
    do {
        unsigned char c = (unsigned char)(v & 0x7F);
        v >>= 7;
        if (v) c |= 0x80;
        put(o, &c, 1);
    } while (v);
}
static void f_int(Buf *o, int field, long long v) {
    varint(o, field << 3);
    varint(o, v);
}
static void f_bytes(Buf *o, int field, const void *p, size_t n) {
    varint(o, (field << 3) | 2);
    varint(o, (long long)n);
    put(o, p, n);
}
static void f_str(Buf *o, int field, const char *s) {
    f_bytes(o, field, s, strlen(s));
}
static void f_msg(Buf *o, int field, const Buf *m) {
    f_bytes(o, field, m->b, m->n);
}

/* ---- one model under construction ---------------------------------------- */

static Buf g_graph;
static int g_opset;

static void model_begin(void) { g_graph.n = 0; g_opset = 17; }

static void value(int field, const char *name, int nd, const int *dims) {
    static Buf shape, tt, type, vi;
    shape.n = tt.n = type.n = vi.n = 0;
    for (int d = 0; d < nd; d++) {
        Buf *dim = &type;               /* scratch until the shape is done */
        dim->n = 0;
        if (dims[d] > 0) f_int(dim, 1, dims[d]);
        else             f_str(dim, 2, "N");
        f_msg(&shape, 1, dim);
    }
    f_int(&tt, 1, 1);
    f_msg(&tt, 2, &shape);
    type.n = 0;
    f_msg(&type, 1, &tt);
    f_str(&vi, 1, name);
    f_msg(&vi, 2, &type);
    f_msg(&g_graph, field, &vi);
}
#define SHAPE(...) (int)(sizeof((int[]){__VA_ARGS__}) / sizeof(int)), \
                   (int[]){__VA_ARGS__}
#define INPUT(name, ...)  value(11, name, SHAPE(__VA_ARGS__))
#define OUTPUT(name, ...) value(12, name, SHAPE(__VA_ARGS__))

/* nd == 0 writes a scalar (no dims). */
static void init_f(const char *name, int nd, const int *dims,
                   const float *data, int n) {
    static Buf t;
    t.n = 0;
    for (int d = 0; d < nd; d++) f_int(&t, 1, dims[d]);
    f_int(&t, 2, 1);
    f_str(&t, 8, name);
    f_bytes(&t, 9, data, (size_t)n * sizeof(float));
    f_msg(&g_graph, 5, &t);
}

/*
 * Attributes: "name", kind, value(s).
 *   'i' int   's' string   'l' count, then that many ints.  NULL ends.
 */
static void node_dom(const char *op, const char *in, const char *out,
                     const char *domain, va_list ap) {
    static Buf n, a;
    n.n = 0;
    for (int side = 1; side <= 2; side++) {
        char tmp[128];
        snprintf(tmp, sizeof tmp, "%s", side == 1 ? in : out);
        for (char *t = strtok(tmp, ","); t; t = strtok(NULL, ","))
            f_str(&n, side, t);
    }
    f_str(&n, 3, op);
    f_str(&n, 4, op);
    for (const char *name; (name = va_arg(ap, const char *)) != NULL;) {
        a.n = 0;
        f_str(&a, 1, name);
        const int kind = va_arg(ap, int);
        if (kind == 'i') f_int(&a, 3, va_arg(ap, long long));
        else if (kind == 's') f_str(&a, 4, va_arg(ap, const char *));
        else for (int c = va_arg(ap, int); c > 0; c--)
            f_int(&a, 8, va_arg(ap, int));
        f_msg(&n, 5, &a);
    }
    if (domain) f_str(&n, 7, domain);
    f_msg(&g_graph, 1, &n);
}
static void node(const char *op, const char *in, const char *out, ...) {
    va_list ap;
    va_start(ap, out);
    node_dom(op, in, out, NULL, ap);
    va_end(ap);
}
static void node_in(const char *domain, const char *op, const char *in,
                    const char *out, ...) {
    va_list ap;
    va_start(ap, out);
    node_dom(op, in, out, domain, ap);
    va_end(ap);
}

/* ---- load and run -------------------------------------------------------- */

static unsigned char g_wbuf[1 << 16] __attribute__((aligned(64)));
static unsigned char g_abuf[1 << 16] __attribute__((aligned(64)));
static FeArena   g_load_arena;
static FeGraph   g_g;
static FeRuntime g_rt;

static FeStatus load(void) {
    static Buf m, op;
    m.n = op.n = 0;
    f_int(&m, 1, 8);
    f_msg(&m, 7, &g_graph);
    if (g_opset) { f_int(&op, 2, g_opset); f_msg(&m, 8, &op); }
    FILE *f = fopen(MODEL_PATH, "wb");
    assert(f);
    assert(fwrite(m.b, 1, m.n, f) == m.n);
    fclose(f);
    assert(fe_arena_init(&g_load_arena, g_wbuf, sizeof g_wbuf) == FE_OK);
    FeStatus s = fe_onnx_load(&g_g, &g_load_arena, MODEL_PATH);
    remove(MODEL_PATH);
    return s;
}

static FeStatus run(int xn, const int *xs, const float *x,
                    int yn, const int *ys, float *y) {
    FeTensor *in = fe_tensor_alloc(DTYPE_FLOAT32, xn, xs);
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, yn, ys);
    assert(in && out);
    memcpy(in->data, x, in->nbytes);
    FeStatus s = fe_runtime_init(&g_rt, &g_g, g_wbuf, sizeof g_wbuf,
                                 g_abuf, sizeof g_abuf);
    if (s == FE_OK) s = fe_runtime_run(&g_rt, in, out);
    if (s == FE_OK) memcpy(y, out->data, out->nbytes);
    fe_tensor_free(in);
    fe_tensor_free(out);
    return s;
}

static int near_all(const char *what, const float *got, const float *want,
                    int n) {
    for (int i = 0; i < n; i++)
        if (!(fabsf(got[i] - want[i]) <= 1e-5f)) {
            fprintf(stderr, "FAIL %s: [%d] got %g want %g\n", what, i,
                    (double)got[i], (double)want[i]);
            return 0;
        }
    return 1;
}

static void refused(const char *what) {
    FeStatus s = load();
    if (s != FE_ERR_SHAPE)
        fprintf(stderr, "FAIL %s: expected FE_ERR_SHAPE, got %d\n", what, s);
    assert(s == FE_ERR_SHAPE);
}

/* ---- cases --------------------------------------------------------------- */

static const float X6[6] = {1, -2, 3, -4, 5, -6};
static const int   S23[2] = {2, 3};

/* The engine returns the last node's output. With a dead node after it, or
 * an unused branch sorting last, that was not the declared output. */
static void test_declared_output_is_returned(void) {
    const float want[6] = {1, 0, 3, 0, 5, 0};
    float y[6];

    model_begin();                       /* y also feeds a dead node */
    INPUT("x", 2, 3); OUTPUT("y", 2, 3);
    node("Relu", "x", "y", NULL);
    node("Exp", "y", "z", NULL);
    assert(load() == FE_OK);
    assert(run(2, S23, X6, 2, S23, y) == FE_OK);
    assert(near_all("dead tail", y, want, 6));

    model_begin();                       /* an unused parallel branch */
    INPUT("x", 2, 3); OUTPUT("y", 2, 3);
    node("Relu", "x", "y", NULL);
    node("Neg", "x", "a", NULL);
    node("Neg", "a", "b", NULL);
    assert(load() == FE_OK);
    assert(g_g.n_nodes == 1);
    assert(run(2, S23, X6, 2, S23, y) == FE_OK);
    assert(near_all("dead branch", y, want, 6));

    model_begin();                       /* the output is the input itself */
    INPUT("x", 2, 3); OUTPUT("x", 2, 3);
    node("Relu", "x", "y", NULL);
    refused("output is a graph input");
    printf("PASS test_declared_output_is_returned\n");
}

/* Zero strides divided by zero in shape inference: the load crashed. */
static void test_zero_stride_refused(void) {
    static const float w[16] = {0};
    const struct { const char *op; int nd; } c[] = {{"Conv", 2},
                                                    {"MaxPool", 2}};
    for (int i = 0; i < 2; i++)
        for (int bad = 0; bad >= -1; bad--) {
            model_begin();
            INPUT("x", 1, 1, 4, 4); OUTPUT("y", 1, 1, 3, 3);
            if (i == 0) init_f("w", SHAPE(1, 1, 2, 2), w, 4);
            node(c[i].op, i == 0 ? "x,w" : "x", "y",
                 "kernel_shape", 'l', 2, 2, 2, "strides", 'l', 2, bad, bad,
                 NULL);
            refused(c[i].op);
        }
    model_begin();
    INPUT("x", 1, 1, 8); OUTPUT("y", 1, 1, 7);
    init_f("w", SHAPE(1, 1, 2), w, 2);
    node("Conv", "x,w", "y", "kernel_shape", 'l', 1, 2, "strides", 'l', 1, 0,
         NULL);
    refused("1-D stride 0");

    /* the same geometry in a hand-built graph */
    FeGraph *g = &g_g;
    fe_graph_init(g);
    int s4[] = {1, 1, 4, 4}, s0[] = {0};
    int t[2] = {fe_graph_add_tensor(g, "x", DTYPE_FLOAT32, 4, s4, 0),
                fe_graph_add_tensor(g, "y", DTYPE_FLOAT32, 1, s0, 0)};
    int p = fe_graph_add_node(g, "p", FE_OP_MAXPOOL, &t[0], 1, &t[1], 1);
    g->nodes[p].attrs.pool.kh = g->nodes[p].attrs.pool.kw = 2;
    assert(fe_infer_shapes(g) == FE_ERR_SHAPE);
    printf("PASS test_zero_stride_refused\n");
}

/* Attributes that change the result but are not implemented. */
static void test_unsupported_attrs_refused(void) {
#define X4 INPUT("x", 1, 2, 4, 4); OUTPUT("y", 1, 2, 2, 2)
#define POOL "kernel_shape", 'l', 2, 2, 2, "strides", 'l', 2, 2, 2
    static const char *const pools[] = {"MaxPool", "AveragePool"};
    for (int i = 0; i < 2; i++) {
        const char *op = pools[i];
        model_begin(); X4;
        node(op, "x", "y", POOL, "ceil_mode", 'i', 0LL, "pads", 'l', 4, 0, 0,
             0, 0, "auto_pad", 's', "NOTSET", NULL);
        assert(load() == FE_OK);          /* control: spelled-out defaults */
        model_begin(); X4;
        node(op, "x", "y", POOL, "pads", 'l', 4, 1, 1, 1, 1, NULL);
        refused("pool pads");
        model_begin(); X4;
        node(op, "x", "y", POOL, "ceil_mode", 'i', 1LL, NULL);
        refused("pool ceil_mode");
        model_begin(); X4;
        node(op, "x", "y", POOL, "auto_pad", 's', "SAME_UPPER", NULL);
        refused("pool auto_pad");
        model_begin(); X4;
        node(op, "x", "y", POOL, "dilations", 'l', 2, 2, 2, NULL);
        refused("pool dilations");
    }

    static const struct { long long axis; int ok; } sm[] = {
        {-1, 1}, {2, 1}, {1, 0}, {0, 0}, {-2, 0}, {9, 0}, {4294967298LL, 0}};
    for (size_t i = 0; i < sizeof sm / sizeof *sm; i++) {
        model_begin();
        INPUT("x", 2, 3, 4); OUTPUT("y", 2, 3, 4);
        node("Softmax", "x", "y", "axis", 'i', sm[i].axis, NULL);
        if (sm[i].ok) assert(load() == FE_OK);
        else          refused("softmax axis");
    }
    /* Before opset 13 the default axis is 1, not the last. */
    for (g_opset = 11; g_opset <= 13; g_opset += 2) {
        const int opset = g_opset;
        model_begin();
        g_opset = opset;
        INPUT("x", 2, 3, 4); OUTPUT("y", 2, 3, 4);
        node("Softmax", "x", "y", NULL);
        if (opset == 13) assert(load() == FE_OK);
        else             refused("opset 11 default softmax axis");
    }

    model_begin();
    INPUT("x", 3, 4); OUTPUT("y", 4, 3);
    node("Transpose", "x", "y", "perm", 'l', 2, 1, 0, NULL);
    assert(load() == FE_OK);
    model_begin();
    INPUT("x", 4, 4); OUTPUT("y", 4, 4);
    node("Transpose", "x", "y", "perm", 'l', 2, 0, 1, NULL);
    refused("identity perm computed as a transpose");
    model_begin();
    INPUT("x", 2, 3, 4); OUTPUT("y", 4, 3, 2);
    node("Transpose", "x", "y", NULL);
    refused("rank-3 transpose");

    const float ones[4] = {1, 1, 1, 1};
    for (int axis = -2; axis <= 2; axis++) {
        model_begin();
        INPUT("x", 2, 3, 4); OUTPUT("y", 2, 3, 4);
        init_f("s", SHAPE(4), ones, 4);
        init_f("b", SHAPE(4), ones, 4);
        node("LayerNormalization", "x,s,b", "y", "axis", 'i',
             (long long)axis, NULL);
        if (axis == -1 || axis == 2) assert(load() == FE_OK);
        else                         refused("layernorm axis");
    }

    model_begin();
    INPUT("x", 2, 4); OUTPUT("y", 2, 4);
    for (int i = 0; i < 4; i++)
        init_f((const char *[]){"s", "b", "m", "v"}[i], SHAPE(4), ones, 4);
    node("BatchNormalization", "x,s,b,m,v", "y", "training_mode", 'i', 1LL,
         NULL);
    refused("batchnorm training_mode");
    printf("PASS test_unsupported_attrs_refused\n");
}

/* A missing input read tensor 0; another domain's operator ran as ours. */
static void test_signature_checked(void) {
    static const struct { const char *op, *in; } bad[] = {
        {"Add", "x"}, {"Add", "x,x,x"}, {"MatMul", "x"}, {"Relu", "x,x"},
        {"Relu", ""}, {"Conv", "x"}, {"Add", "x,nowhere"}};
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        model_begin();
        INPUT("x", 3, 3); OUTPUT("y", 3, 3);
        node(bad[i].op, bad[i].in, "y", NULL);
        refused(bad[i].op);
    }
    model_begin();
    INPUT("x", 2, 3); INPUT("z", 2, 3); OUTPUT("y", 2, 3);
    node("Add", "x,z", "y", NULL);
    refused("two runtime inputs");

    static const struct { const char *domain; int ok; } dom[] = {
        {"", 1}, {"ai.onnx", 1}, {"com.example", 0}};
    for (int i = 0; i < 3; i++) {
        model_begin();
        INPUT("x", 2, 3); OUTPUT("y", 2, 3);
        node_in(dom[i].domain, "Relu", "x", "y", NULL);
        if (dom[i].ok) assert(load() == FE_OK);
        else           refused("foreign domain");
    }
    printf("PASS test_signature_checked\n");
}

/* Valid models that used to be refused or mis-shaped. */
static void test_conv_optional_attrs(void) {
    float x[16], y[16];
    for (int i = 0; i < 16; i++) x[i] = (float)i;
    const float w[4] = {1, 0, 0, 1};          /* x[i][j] + x[i+1][j+1] */
    const float want[9] = {5, 7, 9, 13, 15, 17, 21, 23, 25};
    const int xs[] = {1, 1, 4, 4}, ys[] = {1, 1, 3, 3};

    model_begin();                            /* no kernel_shape at all */
    INPUT("x", 1, 1, 4, 4); OUTPUT("y", 1, 1, 3, 3);
    init_f("w", SHAPE(1, 1, 2, 2), w, 4);
    node("Conv", "x,w", "y", NULL);
    assert(load() == FE_OK);
    assert(run(4, xs, x, 4, ys, y) == FE_OK);
    assert(near_all("conv without kernel_shape", y, want, 9));

    const float id3[9] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
    model_begin();                            /* SAME, stride 1, odd kernel */
    INPUT("x", 1, 1, 4, 4); OUTPUT("y", 1, 1, 4, 4);
    init_f("w", SHAPE(1, 1, 3, 3), id3, 9);
    node("Conv", "x,w", "y", "kernel_shape", 'l', 2, 3, 3, "auto_pad", 's',
         "SAME_UPPER", NULL);
    assert(load() == FE_OK);
    assert(run(4, xs, x, 4, xs, y) == FE_OK);
    assert(near_all("conv SAME_UPPER", y, x, 16));

    model_begin();                            /* SAME, stride 2: refused */
    INPUT("x", 1, 1, 4, 4); OUTPUT("y", 1, 1, 2, 2);
    init_f("w", SHAPE(1, 1, 3, 3), id3, 9);
    node("Conv", "x,w", "y", "kernel_shape", 'l', 2, 3, 3, "strides", 'l', 2,
         2, 2, "auto_pad", 's', "SAME_UPPER", NULL);
    refused("conv SAME stride 2");

    model_begin();                            /* kernel_shape != weight */
    INPUT("x", 1, 1, 4, 4); OUTPUT("y", 1, 1, 3, 3);
    init_f("w", SHAPE(1, 1, 3, 3), id3, 9);
    node("Conv", "x,w", "y", "kernel_shape", 'l', 2, 2, 2, NULL);
    refused("kernel_shape mismatch");
    printf("PASS test_conv_optional_attrs\n");
}

/* Flatten always split at axis 1, whatever axis said. */
static void test_flatten_axis(void) {
    static const struct { int axis, rows, cols; } c[] = {
        {0, 1, 24}, {1, 2, 12}, {2, 6, 4}, {3, 24, 1}, {-1, 6, 4},
        {-3, 1, 24}};
    for (size_t i = 0; i < sizeof c / sizeof *c; i++) {
        model_begin();
        INPUT("x", 2, 3, 4); OUTPUT("y", c[i].rows, c[i].cols);
        node("Flatten", "x", "f", "axis", 'i', (long long)c[i].axis, NULL);
        node("Neg", "f", "y", NULL);
        assert(load() == FE_OK);
        const FeTensorEntry *e = &g_g.tensors[g_g.nodes[1].inputs[0]];
        assert(e->ndim == 2 && e->shape[0] == c[i].rows &&
               e->shape[1] == c[i].cols);
    }
    /* On a 2-D input only a split at axis 1 is the identity. */
    model_begin();
    INPUT("x", 2, 3); OUTPUT("y", 1, 6);
    node("Flatten", "x", "f", "axis", 'i', 0LL, NULL);
    node("Neg", "f", "y", NULL);
    assert(load() == FE_OK && g_g.n_nodes == 2);
    model_begin();
    INPUT("x", 2, 3); OUTPUT("y", 1, 6);
    node("Flatten", "x", "y", "axis", 'i', 4LL, NULL);
    refused("flatten axis out of range");
    printf("PASS test_flatten_axis\n");
}

/* Sub, Mul, Div and Pow took equal shapes only; scalars did not load. */
static void test_broadcast_binary(void) {
    static const char *const ops[] = {"Add", "Sub", "Mul", "Div", "Pow"};
    const float x[6] = {1, 2, 3, 4, 5, 6};
    const float col[2] = {2, 3}, row[3] = {1, 2, 3}, two = 2;
    float y[6], want[6];
    for (int op = 0; op < 5; op++)
        for (int kind = 0; kind < 4; kind++)
            for (int lhs = 0; lhs < 2; lhs++) {
                model_begin();
                INPUT("x", 2, 3); OUTPUT("y", 2, 3);
                if (kind == 0)      init_f("c", 0, NULL, &two, 1);
                else if (kind == 1) init_f("c", SHAPE(1), &two, 1);
                else if (kind == 2) init_f("c", SHAPE(3), row, 3);
                else                init_f("c", SHAPE(2, 1), col, 2);
                node(ops[op], lhs ? "c,x" : "x,c", "y", NULL);
                assert(load() == FE_OK);
                assert(run(2, S23, x, 2, S23, y) == FE_OK);
                for (int i = 0; i < 6; i++) {
                    const float k = kind < 2 ? two : kind == 2 ? row[i % 3]
                                                               : col[i / 3];
                    const float a = lhs ? k : x[i], b = lhs ? x[i] : k;
                    want[i] = op == 0 ? a + b : op == 1 ? a - b
                            : op == 2 ? a * b : op == 3 ? a / b : powf(a, b);
                }
                assert(near_all(ops[op], y, want, 6));
            }

    /* Folding two constants of different shapes failed the whole load. */
    model_begin();
    INPUT("x", 2, 3); OUTPUT("y", 2, 3);
    init_f("r", SHAPE(3), row, 3);
    init_f("c", SHAPE(2, 1), col, 2);
    node("Mul", "r,c", "k", NULL);
    node("Add", "x,k", "y", NULL);
    assert(load() == FE_OK);
    assert(run(2, S23, x, 2, S23, y) == FE_OK);
    for (int i = 0; i < 6; i++) want[i] = x[i] + row[i % 3] * col[i / 3];
    assert(near_all("folded broadcast", y, want, 6));

    model_begin();
    INPUT("x", 2, 3); OUTPUT("y", 2, 3);
    init_f("c", SHAPE(2), col, 2);
    node("Mul", "x,c", "y", NULL);
    refused("[2,3] * [2]");
    printf("PASS test_broadcast_binary\n");
}

/* ReLU turned NaN into 0, hiding a broken model. Lengths cover the vector
 * body and the scalar tail; -0 still becomes +0. */
static void test_nan_is_not_hidden(void) {
    float in[11], out[11];
    for (int i = 0; i < 11; i++) in[i] = i % 3 == 0 ? NAN : i % 3 == 1 ? -0.0f
                                                                   : -1.0f;
    int s[] = {11};
    FeTensor *a = fe_tensor_from_data(in, DTYPE_FLOAT32, 1, s);
    FeTensor *b = fe_tensor_from_data(out, DTYPE_FLOAT32, 1, s);
    assert(a && b);
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 0) assert(fe_relu(a, b) == FE_OK);
        else           fe_simd_scalar_ops()->relu(in, out, 11);
        for (int i = 0; i < 11; i++) {
            if (i % 3 == 0) assert(isnan(out[i]));
            else            assert(out[i] == 0.0f && !signbit(out[i]));
        }
    }
    fe_tensor_free(a);
    fe_tensor_free(b);

    float p[4] = {NAN, NAN, NAN, NAN}, q;
    int ps[] = {1, 1, 2, 2}, qs[] = {1, 1, 1, 1};
    a = fe_tensor_from_data(p, DTYPE_FLOAT32, 4, ps);
    b = fe_tensor_from_data(&q, DTYPE_FLOAT32, 4, qs);
    assert(a && b);
    assert(fe_maxpool(a, b, 2, 2, 1, 1) == FE_OK && isnan(q));
    p[1] = 7;
    assert(fe_maxpool(a, b, 2, 2, 1, 1) == FE_OK && q == 7.0f);
    fe_tensor_free(a);
    fe_tensor_free(b);
    printf("PASS test_nan_is_not_hidden\n");
}

/* Loading weights into a buffer and giving fe_runtime_init the same buffer
 * (as the README does) restarted its arena at 0: the FP32 shadow of an
 * FP16 weight then overwrote the first loaded weights. */
static void test_weight_buffer_not_reused(void) {
    const float w1[4] = {1, 2, 3, 4}, w2[4] = {5, 6, 7, 8};
    const float x[2] = {1, 1}, want[2] = {62, 72};   /* [4,6] @ w2 */
    const int s12[] = {1, 2};
    for (int bf16 = 0; bf16 < 2; bf16++) {
        model_begin();
        INPUT("x", 1, 2); OUTPUT("y", 1, 2);
        init_f("w1", SHAPE(2, 2), w1, 4);
        init_f("w2", SHAPE(2, 2), w2, 4);
        node("MatMul", "x,w1", "h", NULL);
        node("MatMul", "h,w2", "y", NULL);
        assert(load() == FE_OK);
        /* repacked in the arena the weights were loaded into */
        assert(fe_repack_model_half(&g_g, &g_load_arena, bf16) == FE_OK);
        float y[2];
        assert(run(2, s12, x, 2, s12, y) == FE_OK);
        assert(near_all("half-precision weights", y, want, 2));
    }
    printf("PASS test_weight_buffer_not_reused\n");
}

/* Converting a NaN to an integer is undefined behaviour. The INT8 / INT16
 * kernels did it for a NaN activation, the quantizers for a NaN weight. */
static void test_quant_nan(void) {
    float av[2] = {NAN, 1}, wv[4] = {1, 2, 3, 4}, cv[2], sc[2];
    int s12[] = {1, 2}, s22[] = {2, 2};
    FeTensor *a = fe_tensor_from_data(av, DTYPE_FLOAT32, 2, s12);
    FeTensor *w = fe_tensor_from_data(wv, DTYPE_FLOAT32, 2, s22);
    FeTensor *c = fe_tensor_from_data(cv, DTYPE_FLOAT32, 2, s12);
    FeTensor *q8  = fe_tensor_alloc(DTYPE_INT8,  2, s22);
    FeTensor *q16 = fe_tensor_alloc(DTYPE_INT16, 2, s22);
    assert(a && w && c && q8 && q16);
    assert(fe_quantize_per_channel(w, q8, sc) == FE_OK);
    assert(fe_matmul_int8_dyn(a, q8, sc, c) == FE_OK);
    assert(isnan(cv[0]) && isnan(cv[1]));
    assert(fe_quantize_per_channel_16(w, q16, sc) == FE_OK);
    assert(fe_matmul_int16_dyn(a, q16, sc, c) == FE_OK);
    assert(isnan(cv[0]) && isnan(cv[1]));
    FeQuantParams p;
    const float bad[2] = {NAN, INFINITY};
    for (int i = 0; i < 2; i++) {
        wv[3] = bad[i];
        assert(fe_quantize(w, q8, &p) == FE_ERR_BOUNDS);
        assert(fe_quantize_per_channel(w, q8, sc) == FE_ERR_BOUNDS);
        assert(fe_quantize_per_channel_16(w, q16, sc) == FE_ERR_BOUNDS);
        assert(fe_quantize_int16(w, q16, sc) == FE_ERR_BOUNDS);
        assert(fe_matmul_int8(a, w, c) == FE_ERR_BOUNDS);
    }
    fe_tensor_free(a); fe_tensor_free(w); fe_tensor_free(c);
    fe_tensor_free(q8); fe_tensor_free(q16);
    printf("PASS test_quant_nan\n");
}

/* Conv+BN fusion read a computed (non-constant) weight as NULL. */
static void test_fusion_needs_constant_weight(void) {
    FeGraph *g = &g_g;
    fe_graph_init(g);
    int sx[] = {1, 2, 5}, sw[] = {2, 2, 3}, sc[] = {2}, sy[] = {1, 2, 3};
    static float ones[2] = {1, 1};
    int x = fe_graph_add_tensor(g, "x", DTYPE_FLOAT32, 3, sx, 0);
    int w = fe_graph_add_tensor(g, "w", DTYPE_FLOAT32, 3, sw, 0);
    int c = fe_graph_add_tensor(g, "c", DTYPE_FLOAT32, 3, sy, 0);
    int y = fe_graph_add_tensor(g, "y", DTYPE_FLOAT32, 3, sy, 0);
    int k = fe_graph_add_tensor(g, "k", DTYPE_FLOAT32, 1, sc, 1);
    g->tensors[k].tensor = fe_tensor_from_data(ones, DTYPE_FLOAT32, 1, sc);
    int ci[] = {x, w}, bi[] = {c, k, k, k, k};
    fe_graph_add_node(g, "conv", FE_OP_CONV1D, ci, 2, &c, 1);
    fe_graph_add_node(g, "bn", FE_OP_BATCHNORM, bi, 5, &y, 1);
    FeArena wa;
    assert(fe_arena_init(&wa, g_wbuf, sizeof g_wbuf) == FE_OK);
    assert(fe_pass_fuse_conv_bn(g, &wa) == FE_OK);
    assert(g->nodes[1].op == FE_OP_BATCHNORM);       /* left alone */
    fe_tensor_free(g->tensors[k].tensor);

    /* a rank past the ceiling wrote past shape[] */
    int big[FERRITE_MAX_DIMS + 1] = {0};
    assert(fe_graph_add_tensor(g, "r", DTYPE_FLOAT32, FERRITE_MAX_DIMS + 1,
                               big, 0) == -1);
    /* that -1, used as an index, was written through by the sort */
    const int none = -1;
    fe_graph_init(g);
    assert(fe_graph_add_tensor(g, "x", DTYPE_FLOAT32, 1, sc, 0) == 0);
    assert(fe_graph_add_node(g, "n", FE_OP_RELU, (int[]){0}, 1, &none, 1) == 0);
    assert(fe_graph_topo_sort(g) == FE_ERR_SHAPE);
    int many[FE_MAX_NODE_INPUTS + 1] = {0};
    assert(fe_graph_add_node(g, "m", FE_OP_ADD, many, FE_MAX_NODE_INPUTS + 1,
                             many, 1) == -1);
    printf("PASS test_fusion_needs_constant_weight\n");
}

/* An FEMD artifact stores no Softmax axis, so one that is not the last
 * must be refused by the writer; broadcasting works on the device path. */
static void test_femd_path(void) {
    const float row[3] = {1, 2, 3}, x[6] = {1, 2, 3, 4, 5, 6};
    static FeModel m;
    static FePlan plan;
    for (int axis = 1; axis <= 2; axis++) {
        model_begin();
        INPUT("x", 1, 2, 3); OUTPUT("y", 1, 2, 3);
        init_f("r", SHAPE(3), row, 3);
        node("Mul", "x,r", "h", NULL);
        node("Softmax", "h", "y", NULL);
        assert(load() == FE_OK);
        g_g.nodes[1].attrs.softmax.axis = axis;
        assert(fe_plan_memory(&g_g, &plan) == FE_OK);
        FILE *f = tmpfile();
        assert(f);
        FeStatus s = fe_model_save(f, &g_g, &plan, fe_graph_find_input(&g_g),
                                   fe_graph_find_output(&g_g));
        assert(s == (axis == 2 ? FE_OK : FE_ERR_SHAPE));
        if (s == FE_OK) {
            static unsigned char wb[8192] __attribute__((aligned(64)));
            FeArena wa, aa;
            rewind(f);
            assert(fe_arena_init(&wa, wb, sizeof wb) == FE_OK);
            assert(fe_arena_init(&aa, g_abuf, sizeof g_abuf) == FE_OK);
            assert(fe_model_load(f, &wa, &m) == FE_OK);
            int sx[] = {1, 2, 3};
            FeTensor *in = fe_tensor_alloc(DTYPE_FLOAT32, 3, sx);
            FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 3, sx);
            assert(in && out);
            memcpy(in->data, x, sizeof x);
            assert(fe_model_run(&m, &wa, &aa, in, out) == FE_OK);
            float want[6];
            for (int r = 0; r < 2; r++) {
                float sum = 0;
                for (int c = 0; c < 3; c++)
                    sum += expf(x[r * 3 + c] * row[c] - 18);
                for (int c = 0; c < 3; c++)
                    want[r * 3 + c] = expf(x[r * 3 + c] * row[c] - 18) / sum;
            }
            assert(near_all("femd broadcast", out->data, want, 6));
            fe_tensor_free(in);
            fe_tensor_free(out);
        }
        fclose(f);
    }
    printf("PASS test_femd_path\n");
}

int main(void) {
    test_declared_output_is_returned();
    test_zero_stride_refused();
    test_unsupported_attrs_refused();
    test_signature_checked();
    test_conv_optional_attrs();
    test_flatten_axis();
    test_broadcast_binary();
    test_nan_is_not_hidden();
    test_weight_buffer_not_reused();
    test_quant_nan();
    test_fusion_needs_constant_weight();
    test_femd_path();
    printf("All silent-wrong tests passed.\n");
    return 0;
}
