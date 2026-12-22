#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include <limits.h>
#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../importer/onnx.h"
#include "../runtime/engine.h"

#define WEIGHT_BUF_SIZE  (1024 * 1024)

static unsigned char weight_buf[WEIGHT_BUF_SIZE] __attribute__((aligned(64)));

#define OUT_CAP 2048

static void test_load_tiny_mlp(void) {
    FeGraph g;
    FeArena weight_arena;
    fe_arena_init(&weight_arena, weight_buf, WEIGHT_BUF_SIZE);

    FeStatus s = fe_onnx_load(&g, &weight_arena, "tests/tiny_mlp.onnx");
    assert(s == FE_OK);

    /* Must have loaded some nodes and tensors */
    assert(g.n_nodes   > 0);
    assert(g.n_tensors > 0);
    assert(g.topo_valid);

    /* Weight arena must have been used */
    assert(fe_arena_used(&weight_arena) > 0);

    printf("PASS test_load_tiny_mlp (%d nodes, %d tensors)\n",
           g.n_nodes, g.n_tensors);
}

/*
 * Softmax axis is recorded at parse time and judged against the FINAL rank.
 *
 * tiny_mlp writes axis=1 on a rank-2 output — that IS the last axis, so it is
 * fully supported. The axis used to be checked during attribute parsing, when
 * the output rank was still unresolved, which reported this valid model as
 * unsupported on every single load.
 */
static void test_softmax_axis_recorded_not_misflagged(void) {
    FeGraph g;
    FeArena weight_arena;
    fe_arena_init(&weight_arena, weight_buf, WEIGHT_BUF_SIZE);

    assert(fe_onnx_load(&g, &weight_arena, "tests/tiny_mlp.onnx") == FE_OK);

    int found = 0;
    for (int i = 0; i < g.n_nodes; i++) {
        if (g.nodes[i].op != FE_OP_SOFTMAX) continue;
        found++;
        int axis = g.nodes[i].attrs.softmax.axis;
        int rank = g.tensors[g.nodes[i].outputs[0]].ndim;

        /* The file's axis survived parsing rather than being dropped. */
        assert(axis == 1);
        /* Shape inference resolved the rank, so the axis is provably last. */
        assert(rank == 2);
        assert(axis == rank - 1);
    }
    assert(found == 1);

    printf("PASS test_softmax_axis_recorded_not_misflagged "
           "(axis=1 is the last axis of a rank-2 output)\n");
}

/*
 * An initializer that declares more raw_data than the file holds must be
 * rejected, not copied.
 *
 * Regression: fe_pb_bytes used to publish the pointer/length view and only
 * then report failure, and the raw_data call site ignored that return. The
 * sole remaining guard was `raw_len != numel * 4`, which the file controls
 * through dims — so a 43-byte file with dims=[10,10] and a raw_data length of
 * 400 passed the check and memcpy'd 400 bytes out of a 43-byte heap buffer.
 * The load returned FE_OK with ~392 bytes of adjacent heap as model weights.
 */
static void test_truncated_raw_data_rejected(void) {
    static const unsigned char model[] = {
        0x3A, 0x29,                          /* ModelProto.graph, len 41   */
          0x0A, 0x11,                        /*  GraphProto.node, len 17   */
            0x0A, 0x01, 'x',                 /*   input  "x"               */
            0x0A, 0x01, 'W',                 /*   input  "W"               */
            0x12, 0x01, 'y',                 /*   output "y"               */
            0x22, 0x06, 'M','a','t','M','u','l',
          0x2A, 0x14,                        /*  GraphProto.initializer,20 */
            0x08, 0x0A,                      /*   dims 10                  */
            0x08, 0x0A,                      /*   dims 10  -> numel*4 = 400*/
            0x10, 0x01,                      /*   data_type = FLOAT        */
            0x42, 0x01, 'W',                 /*   name "W"                 */
            0x4A, 0x90, 0x03,                /*   raw_data: DECLARES 400.. */
            0x00, 0x00, 0x00, 0x00,          /*   ..but only 8 bytes       */
            0x00, 0x00, 0x00, 0x00           /*     actually follow        */
    };

    const char *path = "tests/trunc_raw_data.onnx";
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(model, 1, sizeof model, f) == sizeof model);
    fclose(f);

    FeGraph g;
    FeArena weight_arena;
    fe_arena_init(&weight_arena, weight_buf, WEIGHT_BUF_SIZE);

    FeStatus s = fe_onnx_load(&g, &weight_arena, path);
    assert(s != FE_OK);          /* must fail loudly, never copy the lie */

    remove(path);
    printf("PASS test_truncated_raw_data_rejected "
           "(43-byte file claiming 400 bytes is refused)\n");
}

/*
 * A tensor with more dimensions than FERRITE_MAX_DIMS must be refused.
 *
 * Regression: both parsers used to drop the surplus extents silently -- the
 * initializer path discarded the varint, and parse_value_info simply skipped
 * the assignment. A rank-9 tensor then loaded as a rank-8 one with a
 * different shape, producing wrong results with no diagnostic, which breaks
 * the "nothing is ever silently dropped" invariant. The message also names
 * the CMake knob that lifts the ceiling.
 */
static void test_excess_dims_rejected(void) {
    /* MatMul(x, W) where initializer W declares 9 dims of 1 (rank 9 > 8). */
    static const unsigned char model[] = {
        0x3A, 0x32, 0x0A, 0x11, 0x0A, 0x01, 0x78, 0x0A, 0x01, 0x57,
        0x12, 0x01, 0x79, 0x22, 0x06, 0x4D, 0x61, 0x74, 0x4D, 0x75,
        0x6C, 0x2A, 0x1D, 0x08, 0x01, 0x08, 0x01, 0x08, 0x01, 0x08,
        0x01, 0x08, 0x01, 0x08, 0x01, 0x08, 0x01, 0x08, 0x01, 0x08,
        0x01, 0x10, 0x01, 0x42, 0x01, 0x57, 0x4A, 0x04, 0x00, 0x00,
        0x80, 0x3F,
    };

    const char *path = "tests/excess_dims.onnx";
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(model, 1, sizeof model, f) == sizeof model);
    fclose(f);

    FeGraph g;
    FeArena weight_arena;
    fe_arena_init(&weight_arena, weight_buf, WEIGHT_BUF_SIZE);

    FeStatus s = fe_onnx_load(&g, &weight_arena, path);
    assert(s != FE_OK);      /* refused, not silently truncated to rank 8 */

    remove(path);
    printf("PASS test_excess_dims_rejected "
           "(rank-9 tensor refused instead of truncated)\n");
}

/* ---------------------------------------------------------------- */
/* Hand-rolled protobuf wire format                                  */
/* ---------------------------------------------------------------- */

static FILE *tmp;

static void wr_varint(unsigned long long v) {
    while (v >= 0x80) {
        fputc((int)(v & 0x7F) | 0x80, tmp);
        v >>= 7;
    }
    fputc((int)v, tmp);
}
static void wr_tag(int field, int wtype) { wr_varint((unsigned)(field << 3) | wtype); }
static void wr_len_delimited(int field, const unsigned char *data, size_t len) {
    wr_tag(field, 2);
    wr_varint(len);
    fwrite(data, 1, len, tmp);
}
static void wr_string(int field, const char *s) {
    wr_len_delimited(field, (const unsigned char *)s, strlen(s));
}
static void wr_int(int field, long long v) {
    wr_tag(field, 0);
    wr_varint((unsigned long long)v);
}
static void wr_float(int field, float f) {
    wr_tag(field, 5);
    unsigned bits;
    memcpy(&bits, &f, 4);
    fputc((int)(bits & 0xFF), tmp);
    fputc((int)((bits >> 8)  & 0xFF), tmp);
    fputc((int)((bits >> 16) & 0xFF), tmp);
    fputc((int)((bits >> 24) & 0xFF), tmp);
}

/* Drain the current tmp buffer into *out; returns length. */
static size_t tmp_drain(unsigned char *out, size_t cap) {
    fflush(tmp);
    long len = ftell(tmp);
    assert(len >= 0 && (size_t)len <= cap);
    rewind(tmp);
    assert(fread(out, 1, (size_t)len, tmp) == (size_t)len);
    fclose(tmp);
    return (size_t)len;
}

/* Write an already-encoded buffer into a fresh tmp file. */
static void begin_tmp(void) {
    tmp = tmpfile();
    assert(tmp);
}

/* ---- ValueInfoProto ---- */

/* {name, type{ tensor_type{ elem_type=1, shape{ dim{ value }, ... } } } } */
static size_t build_value_info(const char *name, const int *dims, int ndim,
                               unsigned char *out, size_t cap) {
    unsigned char dim_bufs[FERRITE_MAX_DIMS][16];
    size_t        dim_lens[FERRITE_MAX_DIMS];

    for (int d = 0; d < ndim; d++) {
        begin_tmp();
        wr_int(1, dims[d]);            /* Dimension.dim_value */
        dim_lens[d] = tmp_drain(dim_bufs[d], sizeof(dim_bufs[d]));
    }

    /* TensorShapeProto: repeated dim (field 1). */
    unsigned char shape[256];
    begin_tmp();
    for (int d = 0; d < ndim; d++)
        wr_len_delimited(1, dim_bufs[d], dim_lens[d]);
    size_t shape_len = tmp_drain(shape, sizeof(shape));

    /* TypeProto.Tensor: elem_type=1 (float32), shape=2. */
    unsigned char tensor_type[384];
    begin_tmp();
    wr_int(1, 1);                       /* elem_type = TensorProto.Tensor.TYPE_FLOAT */
    wr_len_delimited(2, shape, shape_len);
    size_t tt_len = tmp_drain(tensor_type, sizeof(tensor_type));

    /* TypeProto: tensor_type = field 1. */
    unsigned char type_proto[512];
    begin_tmp();
    wr_len_delimited(1, tensor_type, tt_len);
    size_t type_len = tmp_drain(type_proto, sizeof(type_proto));

    /* ValueInfoProto: name=1, type=2. */
    begin_tmp();
    wr_string(1, name);
    wr_len_delimited(2, type_proto, type_len);
    return tmp_drain(out, cap);
}

/* ---- AttributeProto ---- */

static size_t build_attr(const char *name, int has_f, float f,
                         int has_i, long long i,
                         const int *ints, int n_ints,
                         unsigned char *out, size_t cap) {
    unsigned char ints_buf[128];
    size_t ints_len = 0;
    if (n_ints > 0) {
        begin_tmp();
        for (int k = 0; k < n_ints; k++) wr_int(8, ints[k]);
        ints_len = tmp_drain(ints_buf, sizeof(ints_buf));
    }

    begin_tmp();
    wr_string(1, name);
    if (has_f) wr_float(2, f);
    if (has_i) wr_int(3, i);
    if (ints_len > 0) fwrite(ints_buf, 1, ints_len, tmp);
    return tmp_drain(out, cap);
}

/* ---- NodeProto ---- */

static size_t build_node(const char **inputs, int n_in,
                         const char **outputs, int n_out,
                         const char *op_type,
                         const char *attr_names[], const int attr_has_f[],
                         const float attr_f[], const int attr_has_i[],
                         const long long attr_i[], const int attr_ints[][4],
                         const int attr_n_ints[], int n_attrs,
                         unsigned char *out, size_t cap) {
    unsigned char bus[16][512];
    size_t        blen[16];

    for (int a = 0; a < n_attrs; a++) {
        blen[a] = build_attr(attr_names[a],
                             attr_has_f[a], attr_f[a],
                             attr_has_i[a], attr_i[a],
                             attr_ints[a], attr_n_ints[a],
                             bus[a], sizeof(bus[a]));
    }

    begin_tmp();
    for (int k = 0; k < n_in;  k++) wr_string(1, inputs[k]);
    for (int k = 0; k < n_out; k++) wr_string(2, outputs[k]);
    wr_string(4, op_type);
    for (int a = 0; a < n_attrs; a++)
        wr_len_delimited(5, bus[a], blen[a]);
    return tmp_drain(out, cap);
}

/* ---- TensorProto (initializer / weight) ---- */

static size_t build_initializer(const char *name, int data_type,
                                const int *dims, int ndim,
                                const float *v, int nv,
                                const unsigned char *raw, size_t raw_len,
                                unsigned char *out, size_t cap) {
    begin_tmp();
    for (int d = 0; d < ndim; d++) wr_int(1, dims[d]);
    wr_int(2, data_type);                          /* 1 = float32 */
    wr_string(8, name);
    /* float_data is TensorProto field 4 (onnx.proto); written unpacked
     * here, one fixed32 per value. Field 7 is int64_data. */
    for (int k = 0; k < nv; k++) wr_float(4, v[k]);  /* float_data */
    if (raw) wr_len_delimited(9, raw, raw_len);      /* raw_data */
    return tmp_drain(out, cap);
}

/* ---- GraphProto + ModelProto ---- */

/* Nodes + initializers + value_info variant of build_model (initializers
 * are GraphProto field 5). */
static size_t build_model2(const unsigned char *node_bufs[], const size_t node_lens[],
                           int n_nodes,
                           const unsigned char *init_bufs[], const size_t init_lens[],
                           int n_inits,
                           const unsigned char *value_info_bufs[],
                           const size_t value_info_lens[],
                           int n_value_info,
                           unsigned char *out, size_t cap) {
    unsigned char graph[4096];
    begin_tmp();
    for (int n = 0; n < n_nodes; n++)
        wr_len_delimited(1, node_bufs[n], node_lens[n]);
    for (int k = 0; k < n_inits; k++)
        wr_len_delimited(5, init_bufs[k], init_lens[k]);
    for (int v = 0; v < n_value_info; v++)
        wr_len_delimited(13, value_info_bufs[v], value_info_lens[v]);
    size_t graph_len = tmp_drain(graph, sizeof(graph));

    /* ModelProto: graph = field 7. */
    begin_tmp();
    wr_len_delimited(7, graph, graph_len);
    return tmp_drain(out, cap);
}

static size_t build_model(const unsigned char *node_bufs[], const size_t node_lens[],
                          int n_nodes,
                          const unsigned char *value_info_bufs[],
                          const size_t value_info_lens[],
                          int n_value_info,
                          unsigned char *out, size_t cap) {
    return build_model2(node_bufs, node_lens, n_nodes,
                        NULL, NULL, 0,
                        value_info_bufs, value_info_lens, n_value_info,
                        out, cap);
}

static int tensor_idx(FeGraph *g, const char *name) {
    for (int i = 0; i < g->n_tensors; i++)
        if (strcmp(g->tensors[i].name, name) == 0) return i;
    return -1;
}

/* ---- Tests ---- */

/* Negative test: a node with op_type "TotallyUnknownOp" must fail loudly. */
static void test_unsupported_op_fails_loudly(void) {
    unsigned char node[128];
    begin_tmp();
    wr_string(4, "TotallyUnknownOp");
    size_t ln = tmp_drain(node, sizeof(node));

    const unsigned char *nb[] = {node};
    const size_t nl[] = {ln};
    unsigned char model[512];
    size_t lm = build_model(nb, nl, 1, NULL, NULL, 0, model, sizeof(model));

    FILE *f = fopen("tests/unsupported_op.onnx", "wb");
    assert(f);
    fwrite(model, 1, lm, f);
    fclose(f);

    FeGraph g;
    FeArena weight_arena;
    fe_arena_init(&weight_arena, weight_buf, WEIGHT_BUF_SIZE);
    FeStatus s = fe_onnx_load(&g, &weight_arena, "tests/unsupported_op.onnx");
    assert(s != FE_OK);

    remove("tests/unsupported_op.onnx");
    printf("PASS test_unsupported_op_fails_loudly\n");
}

/* A LeakyRelu node with alpha attr + value_info shapes must map op, attr,
 * and fill tensor registry shapes. */
static void test_value_info_and_attrs(void) {
    unsigned char vi_x[OUT_CAP], vi_y[OUT_CAP], vi_w[OUT_CAP];
    int sx[] = {1, 4}, sy[] = {1, 4}, sw[] = {4, 4};
    size_t lx = build_value_info("x", sx, 2, vi_x, sizeof(vi_x));
    size_t ly = build_value_info("y", sy, 2, vi_y, sizeof(vi_y));
    size_t lw = build_value_info("w", sw, 2, vi_w, sizeof(vi_w));
    const unsigned char *vis[] = {vi_x, vi_y, vi_w};
    const size_t vil[] = {lx, ly, lw};

    /* LeakyRelu(x) -> h, MatMul(h, w) -> y: LeakyRelu takes one input. */
    const char *ins[]  = {"x"};
    const char *outs[] = {"h"};
    const char *mins[] = {"h", "w"};
    const char *mout[] = {"y"};
    const char *an[]   = {"alpha"};
    const int a_has_f[] = {1};
    const float af[]   = {0.02f};
    const int a_has_i[] = {0};
    const long long ai[] = {0};
    const int ai_ints[][4] = {{0}};
    const int ai_n[] = {0};
    unsigned char node[OUT_CAP];
    size_t ln = build_node(ins, 1, outs, 1, "LeakyRelu",
                           an, a_has_f, af, a_has_i, ai,
                           ai_ints, ai_n, 1, node, sizeof(node));
    unsigned char node2[OUT_CAP];
    size_t ln2 = build_node(mins, 2, mout, 1, "MatMul", an, a_has_f, af,
                            a_has_i, ai, ai_ints, ai_n, 0,
                            node2, sizeof(node2));

    const unsigned char *nb[] = {node, node2};
    const size_t nl[] = {ln, ln2};
    unsigned char model[OUT_CAP];
    size_t lm = build_model(nb, nl, 2, vis, vil, 3, model, sizeof(model));

    FILE *f = fopen("tests/value_info.onnx", "wb");
    assert(f);
    fwrite(model, 1, lm, f);
    fclose(f);

    FeGraph g;
    FeArena weight_arena;
    fe_arena_init(&weight_arena, weight_buf, WEIGHT_BUF_SIZE);
    assert(fe_onnx_load(&g, &weight_arena, "tests/value_info.onnx") == FE_OK);

    assert(g.n_nodes == 2);
    assert(g.topo_valid);

    /* Op mapped to LeakyReLU with alpha from the attribute. */
    assert(g.nodes[0].op == FE_OP_LEAKY_RELU);
    assert(fabsf(g.nodes[0].attrs.leaky_relu.negative_slope - 0.02f) < 1e-6f);

    /* Shapes from value_info landed in the tensor registry. */
    int ix = tensor_idx(&g, "x");
    int iy = tensor_idx(&g, "y");
    int iw = tensor_idx(&g, "w");
    assert(ix >= 0 && iy >= 0 && iw >= 0);
    assert(g.tensors[ix].ndim == 2 && g.tensors[ix].shape[0] == 1 &&
           g.tensors[ix].shape[1] == 4);
    assert(g.tensors[iy].ndim == 2 && g.tensors[iy].shape[0] == 1 &&
           g.tensors[iy].shape[1] == 4);
    assert(g.tensors[iw].ndim == 2 && g.tensors[iw].shape[0] == 4 &&
           g.tensors[iw].shape[1] == 4);

    remove("tests/value_info.onnx");
    printf("PASS test_value_info_and_attrs\n");
}

/* MaxPool + LayerNormalization + GroupNormalization nodes must map their
 * attrs (kernel/strides, epsilon, num_groups) onto the node union. */
static void test_pool_and_norm_attrs(void) {
    unsigned char n1[OUT_CAP], n2[OUT_CAP], n3[OUT_CAP];
    size_t l1, l2, l3;

    {
        const char *ins[]  = {"x"};
        const char *outs[] = {"p"};
        const char *an[] = {"kernel_shape", "strides"};
        const int a_has_f[] = {0, 0};
        const float af[] = {0, 0};
        const int a_has_i[] = {0, 0};
        const long long ai[] = {0, 0};
        const int ai_ints[][4] = {{2, 2}, {1, 1}};
        const int ai_n[] = {2, 2};
        l1 = build_node(ins, 1, outs, 1, "MaxPool",
                        an, a_has_f, af, a_has_i, ai,
                        ai_ints, ai_n, 2, n1, sizeof(n1));
    }
    {
        const char *ins[]  = {"p", "gamma", "beta"};
        const char *outs[] = {"n"};
        const char *an[] = {"epsilon"};
        const int a_has_f[] = {1};
        const float af[] = {1e-5f};
        const int a_has_i[] = {0};
        const long long ai[] = {0};
        const int ai_ints[][4] = {{0}};
        const int ai_n[] = {0};
        l2 = build_node(ins, 3, outs, 1, "LayerNormalization",
                        an, a_has_f, af, a_has_i, ai,
                        ai_ints, ai_n, 1, n2, sizeof(n2));
    }
    {
        const char *ins[]  = {"n", "g", "b"};
        const char *outs[] = {"gn"};
        const char *an[] = {"num_groups", "epsilon"};
        const int a_has_f[] = {0, 1};
        const float af[] = {0.0f, 1e-5f};
        const int a_has_i[] = {1, 0};
        const long long ai[] = {2, 0};
        const int ai_ints[][4] = {{0}, {0}};
        const int ai_n[] = {0, 0};
        l3 = build_node(ins, 3, outs, 1, "GroupNormalization",
                        an, a_has_f, af, a_has_i, ai,
                        ai_ints, ai_n, 2, n3, sizeof(n3));
    }

    const unsigned char *nb[] = {n1, n2, n3};
    const size_t nl[] = {l1, l2, l3};
    unsigned char model[OUT_CAP];
    size_t lm = build_model(nb, nl, 3, NULL, NULL, 0, model, sizeof(model));

    FILE *f = fopen("tests/norm_pool.onnx", "wb");
    assert(f);
    fwrite(model, 1, lm, f);
    fclose(f);

    FeGraph g;
    FeArena weight_arena;
    fe_arena_init(&weight_arena, weight_buf, WEIGHT_BUF_SIZE);
    assert(fe_onnx_load(&g, &weight_arena, "tests/norm_pool.onnx") == FE_OK);

    assert(g.n_nodes == 3);

    assert(g.nodes[0].op == FE_OP_MAXPOOL);
    assert(g.nodes[0].attrs.pool.kh == 2 && g.nodes[0].attrs.pool.kw == 2);
    assert(g.nodes[0].attrs.pool.sh == 1 && g.nodes[0].attrs.pool.sw == 1);

    assert(g.nodes[1].op == FE_OP_LAYERNORM);
    assert(fabsf(g.nodes[1].attrs.layernorm.eps - 1e-5f) < 1e-9f);

    assert(g.nodes[2].op == FE_OP_GROUPNORM);
    assert(g.nodes[2].attrs.groupnorm.groups == 2);
    assert(fabsf(g.nodes[2].attrs.groupnorm.eps - 1e-5f) < 1e-9f);

    remove("tests/norm_pool.onnx");
    printf("PASS test_pool_and_norm_attrs\n");
}

/* A node whose length prefix is larger than the remaining bytes must fail
 * loudly (dead-length detection), not crash or silently succeed. */
static void test_malformed_node_len_fails(void) {
    unsigned char graph[64];
    begin_tmp();
    wr_tag(1, 2);      /* node, length-delimited */
    wr_varint(100000); /* len — far larger than the model */
    size_t graph_len = tmp_drain(graph, sizeof(graph));

    unsigned char model[128];
    begin_tmp();
    wr_len_delimited(7, graph, graph_len);
    size_t lm = tmp_drain(model, sizeof(model));

    FILE *f = fopen("tests/malformed.onnx", "wb");
    assert(f);
    fwrite(model, 1, lm, f);
    fclose(f);

    FeGraph g;
    FeArena weight_arena;
    fe_arena_init(&weight_arena, weight_buf, WEIGHT_BUF_SIZE);
    FeStatus s = fe_onnx_load(&g, &weight_arena, "tests/malformed.onnx");
    assert(s != FE_OK);

    remove("tests/malformed.onnx");
    printf("PASS test_malformed_node_len_fails\n");
}

/* BatchNorm weights serialized as float_data (TensorProto field 4) instead
 * of raw_data must load with the correct shapes and values. */
static void test_float_data_initializers(void) {
    const char *ins[]  = {"x", "gamma", "beta", "mean", "var"};
    const char *outs[] = {"y"};
    const char *an[]   = {"epsilon"};
    const int a_has_f[] = {1};
    const float af[]   = {1e-5f};
    const int a_has_i[] = {0};
    const long long ai[] = {0};
    const int ai_ints[][4] = {{0}};
    const int ai_n[] = {0};
    unsigned char node[OUT_CAP];
    size_t ln = build_node(ins, 5, outs, 1, "BatchNormalization",
                           an, a_has_f, af, a_has_i, ai,
                           ai_ints, ai_n, 1, node, sizeof(node));

    /* Four float_data weights, C=2. */
    unsigned char i_gamma[OUT_CAP], i_beta[OUT_CAP];
    unsigned char i_mean[OUT_CAP],  i_var[OUT_CAP];
    size_t       l_gamma, l_beta, l_mean, l_var;
    const int dims_c[] = {2};
    const float v_gamma[] = {1.5f, 2.0f};
    const float v_beta[]  = {0.25f, -0.5f};
    const float v_mean[]  = {0.125f, 0.375f};
    const float v_var[]   = {1.0f, 4.0f};
    l_gamma = build_initializer("gamma", 1, dims_c, 1, v_gamma, 2, NULL, 0, i_gamma, sizeof(i_gamma));
    l_beta  = build_initializer("beta",  1, dims_c, 1, v_beta,  2, NULL, 0, i_beta,  sizeof(i_beta));
    l_mean  = build_initializer("mean",  1, dims_c, 1, v_mean,  2, NULL, 0, i_mean,  sizeof(i_mean));
    l_var   = build_initializer("var",   1, dims_c, 1, v_var,   2, NULL, 0, i_var,   sizeof(i_var));

    const unsigned char *nb[]  = {node};
    const size_t nl[]   = {ln};
    const unsigned char *ib[]  = {i_gamma, i_beta, i_mean, i_var};
    const size_t      il[] = {l_gamma, l_beta, l_mean, l_var};

    unsigned char model[OUT_CAP];
    size_t lm = build_model2(nb, nl, 1, ib, il, 4, NULL, NULL, 0, model, sizeof(model));

    FILE *f = fopen("tests/float_data.onnx", "wb");
    assert(f);
    fwrite(model, 1, lm, f);
    fclose(f);

    FeGraph g;
    FeArena weight_arena;
    fe_arena_init(&weight_arena, weight_buf, WEIGHT_BUF_SIZE);
    assert(fe_onnx_load(&g, &weight_arena, "tests/float_data.onnx") == FE_OK);
    assert(g.n_nodes == 1);
    assert(g.nodes[0].op == FE_OP_BATCHNORM);

    const char *wts[] = {"gamma", "beta", "mean", "var"};
    const float expect[][2] = {{1.5f, 2.0f}, {0.25f, -0.5f},
                               {0.125f, 0.375f}, {1.0f, 4.0f}};
    for (int k = 0; k < 4; k++) {
        int ti = tensor_idx(&g, wts[k]);
        assert(ti >= 0);
        FeTensorEntry *e = &g.tensors[ti];
        assert(e->is_weight == 1);
        assert(e->ndim == 1 && e->shape[0] == 2);
        assert(e->tensor && e->tensor->dtype == DTYPE_FLOAT32);
        const float *d = (const float *)e->tensor->data;
        assert(fabsf(d[0] - expect[k][0]) < 1e-6f);
        assert(fabsf(d[1] - expect[k][1]) < 1e-6f);
    }

    remove("tests/float_data.onnx");
    printf("PASS test_float_data_initializers\n");
}

/* Registry exhaustion: a model declaring more unique tensors than
 * FE_MAX_TENSORS must fail with FE_ERR_NOMEM, never leak a -1 tensor index
 * into the graph (which previously dereferenced g->tensors[-1]). */
static void test_registry_exhaustion_fails_loudly(void) {
    const int N = FE_MAX_TENSORS + 1;   /* one past the registry ceiling */
    unsigned char (*vis)[256] = malloc((size_t)N * 256);
    size_t *vil = malloc((size_t)N * sizeof(size_t));
    assert(vis && vil);

    int s1[] = {1};
    for (int i = 0; i < N; i++) {
        char name[24];
        snprintf(name, sizeof(name), "t_%d", i);
        vil[i] = build_value_info(name, s1, 1, vis[i], 256);
    }

    unsigned char *graph = malloc((size_t)N * 64 + 128);
    assert(graph);
    begin_tmp();
    for (int i = 0; i < N; i++)
        wr_len_delimited(13, vis[i], vil[i]);   /* GraphProto.value_info */
    size_t graph_len = tmp_drain(graph, (size_t)N * 64 + 128);

    unsigned char *model = malloc(graph_len + 64);
    assert(model);
    begin_tmp();
    wr_len_delimited(7, graph, graph_len);      /* ModelProto.graph */
    size_t lm = tmp_drain(model, graph_len + 64);

    FILE *f = fopen("tests/exhaust.onnx", "wb");
    assert(f);
    fwrite(model, 1, lm, f);
    fclose(f);

    FeGraph g;
    FeArena weight_arena;
    fe_arena_init(&weight_arena, weight_buf, WEIGHT_BUF_SIZE);
    FeStatus s = fe_onnx_load(&g, &weight_arena, "tests/exhaust.onnx");
    assert(s == FE_ERR_NOMEM);

    remove("tests/exhaust.onnx");
    free(vis);
    free(vil);
    free(graph);
    free(model);
    printf("PASS test_registry_exhaustion_fails_loudly\n");
}

/* Deterministic parser fuzz: every truncated prefix of a real model plus
 * random byte flips must either load a valid graph or fail loudly — never
 * overrun, hang, or crash. (The hardening that makes this safe lives in
 * fe_pb_varint's 10-byte cap and the reader's sticky err, which stops every
 * read at the first truncated or mis-framed field.) */
static unsigned xorshift(unsigned *s) {
    *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5;
    return *s;
}

static FeStatus try_load(const unsigned char *data, size_t len) {
    FILE *f = fopen("tests/fuzz.onnx", "wb");
    if (!f) return FE_ERR_NULL;
    size_t w = fwrite(data, 1, len, f);
    fclose(f);
    if (w != len) return FE_ERR_NULL;
    if (len == 0) { remove("tests/fuzz.onnx"); return FE_ERR_NULL; }

    FeGraph g;
    FeArena arena;
    unsigned char *tmpbuf = malloc(len);
    if (!tmpbuf) { remove("tests/fuzz.onnx"); return FE_ERR_NOMEM; }
    fe_arena_init(&arena, tmpbuf, len);
    FeStatus s = fe_onnx_load(&g, &arena, "tests/fuzz.onnx");
    free(tmpbuf);
    remove("tests/fuzz.onnx");
    return s;
}

static void test_parser_fuzz(void) {
    FILE *f = fopen("tests/tiny_mlp.onnx", "rb");
    assert(f);
    fseek(f, 0, SEEK_END);
    long flen = ftell(f);
    rewind(f);
    unsigned char *model = malloc((size_t)flen);
    assert(model);
    assert(fread(model, 1, (size_t)flen, f) == (size_t)flen);
    fclose(f);

    int ok = 0, err = 0;
    for (long len = 0; len <= flen; len++) {
        FeStatus s = try_load(model, (size_t)len);
        assert(s == FE_OK || s != FE_OK);   /* the parser never crashes */
        if (s == FE_OK) ok++; else err++;
    }
    assert(ok >= 1);   /* full model and prefix-free-cases must still load */

    /* Random byte flips over the validated whole file. */
    unsigned seed = 0xFE7E15u;
    for (int i = 0; i < 400; i++) {
        unsigned char *buf = malloc((size_t)flen);
        assert(buf);
        memcpy(buf, model, (size_t)flen);
        int flips = 1 + (int)(xorshift(&seed) % 8);
        for (int j = 0; j < flips; j++) {
            int pos = (int)(xorshift(&seed) % (unsigned)flen);
            buf[pos] ^= (unsigned char)(1u << (xorshift(&seed) % 8));
        }
        (void)try_load(buf, (size_t)flen);
        free(buf);
    }

    free(model);
    printf("PASS test_parser_fuzz (trunc: %d ok / %d err, 400 flips)\n", ok, err);
}

/* Negative int64 attributes are 10-byte varints (two's complement, sign
 * extended). They must decode to the right value and consume all 10 bytes;
 * an 11-byte varint is still refused as runaway. */
static void test_negative_varint(void) {
    const unsigned char minus_one[10] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                                         0xFF, 0xFF, 0xFF, 0xFF, 0x01};
    FePbReader r;
    fe_pb_init(&r, minus_one, sizeof minus_one);
    assert((int64_t)fe_pb_varint(&r) == -1);
    assert(r.pos == 10);
    assert(!r.err);

    const unsigned char runaway[11] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                                       0xFF, 0xFF, 0xFF, 0xFF, 0x01};
    fe_pb_init(&r, runaway, sizeof runaway);
    assert(fe_pb_varint(&r) == 0);
    assert(r.err);
    printf("PASS test_negative_varint\n");
}

/* ================================================================ */
/* ONNX Gemm: Y = alpha * A' * B' + beta * C  (audit finding F-01)   */
/* ================================================================ */
/*
 * Each case writes a small Gemm model, loads it through fe_onnx_load and
 * runs it end to end on the engine. Expected values are computed by hand
 * from the ONNX definition, independently of Ferrite:
 *
 *   X = [[1,2],[3,4]]   B = [[5,6],[7,8]]   C = [1,2]
 *   X@B = [[19,22],[43,50]]      X@B^T = [[17,23],[39,53]]
 *
 * Every expected value is exactly representable in float32.
 */

typedef struct {
    const char *name;
    int ndim;
    int dims[3];
    const float *v;
    int data_type;            /* 0 -> FLOAT (1) */
} GInit;

typedef struct {
    const char *name, *op;    /* op: "Gemm" or "Relu" */
    const char *in[10];       /* "" = an empty (omitted) optional input */
    int n_in;
    const char *out;
    const char *outs[6];      /* when n_out > 0, used instead of out */
    int n_out;
    int has_transA, transA, has_transB, transB;
    int has_alpha;  float alpha;
    int has_beta;   float beta;
    const char *bad_attr;     /* an unknown int attribute, or NULL */
    int ks[2];                /* kernel_shape (INTS) when ks[0] > 0 */
} GNode;

typedef struct {
    const char *name;
    int ndim;
    int dims[4];              /* < 0 -> symbolic dim_param */
} GDecl;

typedef struct {
    GNode nodes[2];  int n_nodes;
    GInit inits[5];  int n_inits;
    GDecl inputs[2]; int n_inputs;   /* GraphProto.input  (field 11) */
    GDecl output;                    /* GraphProto.output (field 12) */
    GDecl output2;                   /* a second graph output when .name */
} GModel;

static const float GX[4]  = {1, 2, 3, 4};
static const float GB[4]  = {5, 6, 7, 8};
static const float GC[2]  = {1, 2};

static size_t gm_attr_i(const char *name, long long v,
                        unsigned char *out, size_t cap) {
    begin_tmp();
    wr_string(1, name);
    wr_int(3, v);
    wr_int(20, 2);                       /* AttributeProto.type = INT */
    return tmp_drain(out, cap);
}

static size_t gm_attr_f(const char *name, float v,
                        unsigned char *out, size_t cap) {
    begin_tmp();
    wr_string(1, name);
    wr_float(2, v);
    wr_int(20, 1);                       /* AttributeProto.type = FLOAT */
    return tmp_drain(out, cap);
}

static size_t gm_attr_ks(const int ks[2], unsigned char *out, size_t cap) {
    begin_tmp();
    wr_string(1, "kernel_shape");
    wr_int(8, ks[0]);
    wr_int(8, ks[1]);
    wr_int(20, 7);                       /* AttributeProto.type = INTS */
    return tmp_drain(out, cap);
}

static size_t gm_node(const GNode *n, unsigned char *out, size_t cap) {
    unsigned char a[6][128];
    size_t al[6];
    int na = 0;
    if (n->has_transA) { al[na] = gm_attr_i("transA", n->transA, a[na], 128); na++; }
    if (n->has_transB) { al[na] = gm_attr_i("transB", n->transB, a[na], 128); na++; }
    if (n->has_alpha)  { al[na] = gm_attr_f("alpha",  n->alpha,  a[na], 128); na++; }
    if (n->has_beta)   { al[na] = gm_attr_f("beta",   n->beta,   a[na], 128); na++; }
    if (n->bad_attr)   { al[na] = gm_attr_i(n->bad_attr, 1,      a[na], 128); na++; }
    if (n->ks[0] > 0)  { al[na] = gm_attr_ks(n->ks, a[na], 128); na++; }

    begin_tmp();
    for (int k = 0; k < n->n_in; k++) wr_string(1, n->in[k]);
    if (n->n_out > 0)
        for (int k = 0; k < n->n_out; k++) wr_string(2, n->outs[k]);
    else
        wr_string(2, n->out);
    wr_string(3, n->name);
    wr_string(4, n->op);
    for (int k = 0; k < na; k++) wr_len_delimited(5, a[k], al[k]);
    return tmp_drain(out, cap);
}

static size_t gm_init(const GInit *t, unsigned char *out, size_t cap) {
    int numel = 1;
    for (int d = 0; d < t->ndim; d++) numel *= t->dims[d];
    begin_tmp();
    for (int d = 0; d < t->ndim; d++) wr_int(1, t->dims[d]);
    wr_int(2, t->data_type ? t->data_type : 1);
    wr_string(8, t->name);
    wr_len_delimited(9, (const unsigned char *)t->v, (size_t)numel * 4);
    return tmp_drain(out, cap);
}

static size_t gm_decl(const GDecl *d, unsigned char *out, size_t cap) {
    unsigned char dim[4][32];
    size_t dl[4];
    for (int i = 0; i < d->ndim; i++) {
        begin_tmp();
        if (d->dims[i] < 0) wr_string(2, "N");       /* dim_param */
        else                wr_int(1, d->dims[i]);   /* dim_value */
        dl[i] = tmp_drain(dim[i], sizeof dim[i]);
    }
    unsigned char shape[128], tt[192], tp[256];
    begin_tmp();
    for (int i = 0; i < d->ndim; i++) wr_len_delimited(1, dim[i], dl[i]);
    size_t sl = tmp_drain(shape, sizeof shape);
    begin_tmp();
    wr_int(1, 1);                                    /* elem_type FLOAT */
    wr_len_delimited(2, shape, sl);
    size_t tl = tmp_drain(tt, sizeof tt);
    begin_tmp();
    wr_len_delimited(1, tt, tl);
    size_t pl = tmp_drain(tp, sizeof tp);
    begin_tmp();
    wr_string(1, d->name);
    wr_len_delimited(2, tp, pl);
    return tmp_drain(out, cap);
}

static size_t gm_model(const GModel *m, unsigned char *out, size_t cap) {
    static unsigned char part[12][1024];
    size_t pl[12];
    int    pf[12];
    int    np = 0;
    for (int i = 0; i < m->n_nodes; i++) {
        pf[np] = 1;  pl[np] = gm_node(&m->nodes[i], part[np], 1024);  np++;
    }
    for (int i = 0; i < m->n_inits; i++) {
        pf[np] = 5;  pl[np] = gm_init(&m->inits[i], part[np], 1024);  np++;
    }
    for (int i = 0; i < m->n_inputs; i++) {
        pf[np] = 11; pl[np] = gm_decl(&m->inputs[i], part[np], 1024); np++;
    }
    pf[np] = 12; pl[np] = gm_decl(&m->output, part[np], 1024); np++;
    if (m->output2.name) {
        pf[np] = 12; pl[np] = gm_decl(&m->output2, part[np], 1024); np++;
    }

    static unsigned char graph[8192];
    begin_tmp();
    for (int i = 0; i < np; i++) wr_len_delimited(pf[i], part[i], pl[i]);
    wr_string(2, "gemm_case");
    size_t gl = tmp_drain(graph, sizeof graph);

    begin_tmp();
    wr_int(1, 8);                                    /* ir_version */
    wr_len_delimited(7, graph, gl);
    return tmp_drain(out, cap);
}

/* The common fixture: Gemm(X[2,2], W=B[2,2], C=[1,2]) -> Y[2,2]. */
static void gm_default(GModel *m) {
    memset(m, 0, sizeof *m);
    m->nodes[0] = (GNode){ .name = "fc", .op = "Gemm",
                           .in = {"X", "W", "C"}, .n_in = 3, .out = "Y" };
    m->n_nodes  = 1;
    m->inits[0] = (GInit){ "W", 2, {2, 2}, GB, 0 };
    m->inits[1] = (GInit){ "C", 1, {2},    GC, 0 };
    m->n_inits  = 2;
    m->inputs[0] = (GDecl){ "X", 2, {2, 2} };
    m->n_inputs  = 1;
    m->output    = (GDecl){ "Y", 2, {2, 2} };
}

static FeGraph       gm_graph;
static unsigned char gm_act_buf[64 * 1024] __attribute__((aligned(64)));

static FeStatus gm_load(const GModel *m) {
    static unsigned char model[16384];
    size_t lm = gm_model(m, model, sizeof model);
    FILE *f = fopen("tests/gemm_case.onnx", "wb");
    assert(f);
    fwrite(model, 1, lm, f);
    fclose(f);
    FeArena wa;
    fe_arena_init(&wa, weight_buf, WEIGHT_BUF_SIZE);
    FeStatus s = fe_onnx_load(&gm_graph, &wa, "tests/gemm_case.onnx");
    remove("tests/gemm_case.onnx");
    return s;
}

/* Load + run; x is [M,K], y receives [M,N]. Returns the first failure. */
static FeStatus gm_run(const GModel *m, const float *x, int M, int K,
                       int N, float *y) {
    FeStatus s = gm_load(m);
    if (s != FE_OK) return s;
    FeRuntime rt;
    s = fe_runtime_init(&rt, &gm_graph, weight_buf, WEIGHT_BUF_SIZE,
                        gm_act_buf, sizeof gm_act_buf);
    if (s != FE_OK) return s;
    int si[2] = {M, K}, so[2] = {M, N};
    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 2, si);
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, so);
    assert(in && out);
    memcpy(in->data, x, (size_t)(M * K) * sizeof(float));
    s = fe_runtime_run(&rt, in, out);
    if (s == FE_OK) memcpy(y, out->data, (size_t)(M * N) * sizeof(float));
    fe_tensor_free(in);
    fe_tensor_free(out);
    return s;
}

static void gm_expect(const char *label, const GModel *m, const float *x,
                      int M, int K, int N, const float *want) {
    float y[16] = {0};
    FeStatus s = gm_run(m, x, M, K, N, y);
    int ok = s == FE_OK;
    for (int i = 0; ok && i < M * N; i++)
        if (!(fabsf(y[i] - want[i]) <= 1e-5f)) ok = 0;
    if (!ok) {
        fprintf(stderr, "FAIL %s: status=%d got", label, s);
        for (int i = 0; i < M * N; i++) fprintf(stderr, " %g", y[i]);
        fprintf(stderr, " want");
        for (int i = 0; i < M * N; i++) fprintf(stderr, " %g", want[i]);
        fprintf(stderr, "\n");
    }
    assert(ok);
}

static void gm_expect_reject(const char *label, const GModel *m) {
    FeStatus s = gm_load(m);
    if (s != FE_ERR_SHAPE)
        fprintf(stderr, "FAIL %s: expected load to fail with FE_ERR_SHAPE, "
                "got %d\n", label, s);
    assert(s == FE_ERR_SHAPE);
}

static const float *gm_tensor_data(const char *name, int *ndim, int dims[2]) {
    int t = tensor_idx(&gm_graph, name);
    if (t < 0) return NULL;
    const FeTensor *ft = gm_graph.tensors[t].tensor;
    *ndim = ft->ndim;
    dims[0] = ft->shape[0];
    dims[1] = ft->ndim > 1 ? ft->shape[1] : 0;
    return (const float *)ft->data;
}

static int gm_has_prefix(const char *prefix) {
    for (int i = 0; i < gm_graph.n_tensors; i++)
        if (strncmp(gm_graph.tensors[i].name, prefix, strlen(prefix)) == 0)
            return 1;
    return 0;
}

static void test_gemm_default_attributes(void) {
    GModel m;
    gm_default(&m);                 /* no attributes: alpha=beta=1, no T */
    const float want[4] = {20, 24, 44, 52};
    gm_expect("defaults", &m, GX, 2, 2, 2, want);
    printf("PASS test_gemm_default_attributes\n");
}

static void test_gemm_transB(void) {
    GModel m;
    gm_default(&m);
    m.nodes[0].has_transB = 1; m.nodes[0].transB = 1;
    const float want_sq[4] = {18, 25, 40, 55};        /* X@B^T + C */
    gm_expect("transB square", &m, GX, 2, 2, 2, want_sq);

    /* W's only reader is this Gemm: it was transposed in place, with no
     * private copy. */
    int nd, d[2];
    const float *w = gm_tensor_data("W", &nd, d);
    assert(w && nd == 2 && d[0] == 2 && d[1] == 2);
    assert(w[0] == 5 && w[1] == 7 && w[2] == 6 && w[3] == 8);
    assert(!gm_has_prefix("fc/gemm0_W"));

    /* Rectangular, M=2 K=3 N=2: B [N,K] = [[1,0,-1],[2,1,0]], C = [10,20].
     * X@B^T = [[-2,4],[0,1]]  ->  Y = [[8,24],[10,21]]. */
    static const float x3[6]  = {1, 2, 3, 0, 1, 0};
    static const float bt[6]  = {1, 0, -1, 2, 1, 0};
    static const float c2[2]  = {10, 20};
    gm_default(&m);
    m.nodes[0].has_transB = 1; m.nodes[0].transB = 1;
    m.inits[0]  = (GInit){ "W", 2, {2, 3}, bt, 0 };
    m.inits[1]  = (GInit){ "C", 1, {2}, c2, 0 };
    m.inputs[0] = (GDecl){ "X", 2, {2, 3} };
    const float want_rect[4] = {8, 24, 10, 21};
    gm_expect("transB rect", &m, x3, 2, 3, 2, want_rect);
    w = gm_tensor_data("W", &nd, d);
    assert(w && nd == 2 && d[0] == 3 && d[1] == 2);
    assert(w[0] == 1 && w[1] == 2 && w[2] == 0 && w[3] == 1 &&
           w[4] == -1 && w[5] == 0);

    /* The same product with B already [K,N] and transB=0. */
    static const float bk[6] = {1, 2, 0, 1, -1, 0};
    m.nodes[0].has_transB = 0; m.nodes[0].transB = 0;
    m.inits[0] = (GInit){ "W", 2, {3, 2}, bk, 0 };
    gm_expect("transB=0 rect", &m, x3, 2, 3, 2, want_rect);

    /* Explicit transB=0 on the square fixture is the default result. */
    gm_default(&m);
    m.nodes[0].has_transB = 1; m.nodes[0].transB = 0;
    const float want_def[4] = {20, 24, 44, 52};
    gm_expect("transB=0 explicit", &m, GX, 2, 2, 2, want_def);
    printf("PASS test_gemm_transB\n");
}

static void test_gemm_alpha(void) {
    GModel m;
    gm_default(&m);
    m.nodes[0].has_alpha = 1; m.nodes[0].alpha = 0.5f;
    const float want[4] = {10.5f, 13, 22.5f, 27};      /* 0.5*X@B + C */
    gm_expect("alpha=0.5", &m, GX, 2, 2, 2, want);

    m.nodes[0].has_transB = 1; m.nodes[0].transB = 1;
    const float want_t[4] = {9.5f, 13.5f, 20.5f, 28.5f}; /* 0.5*X@B^T + C */
    gm_expect("alpha=0.5 transB=1", &m, GX, 2, 2, 2, want_t);
    printf("PASS test_gemm_alpha\n");
}

static void test_gemm_beta(void) {
    GModel m;
    gm_default(&m);
    m.nodes[0].has_beta = 1; m.nodes[0].beta = 0.0f;
    const float want0[4] = {19, 22, 43, 50};
    gm_expect("beta=0", &m, GX, 2, 2, 2, want0);

    /* beta=0 never reads C: a NaN/Inf C must not leak into Y. */
    static const float cbad[2] = {NAN, INFINITY};
    m.inits[1] = (GInit){ "C", 1, {2}, cbad, 0 };
    gm_expect("beta=0 NaN C", &m, GX, 2, 2, 2, want0);

    gm_default(&m);
    m.nodes[0].has_beta = 1; m.nodes[0].beta = 2.0f;
    const float want2[4] = {21, 26, 45, 54};
    gm_expect("beta=2", &m, GX, 2, 2, 2, want2);

    /* C itself is never modified: a beta=2 node and a default node share C;
     * the second still sees C = [1,2]. Y = (X@B + 2C) @ B + C. */
    gm_default(&m);
    m.nodes[0] = (GNode){ .name = "g1", .op = "Gemm", .in = {"X", "W", "C"},
                          .n_in = 3, .out = "H", .has_beta = 1, .beta = 2 };
    m.nodes[1] = (GNode){ .name = "g2", .op = "Gemm", .in = {"H", "W", "C"},
                          .n_in = 3, .out = "Y" };
    m.n_nodes = 2;
    /* H = [[21,26],[45,54]]; H@B = [[287,334],[603,702]]; + C */
    const float want_sh[4] = {288, 336, 604, 704};
    gm_expect("beta=2 shared C", &m, GX, 2, 2, 2, want_sh);
    printf("PASS test_gemm_beta\n");
}

static void test_gemm_absent_c(void) {
    GModel m;
    const float want[4] = {19, 22, 43, 50};

    gm_default(&m);
    m.nodes[0].n_in = 2;                       /* C omitted entirely */
    m.n_inits = 1;
    gm_expect("C omitted", &m, GX, 2, 2, 2, want);

    gm_default(&m);
    m.nodes[0].in[2] = "";                     /* C given as "" */
    m.n_inits = 1;
    gm_expect("C empty name", &m, GX, 2, 2, 2, want);
    assert(tensor_idx(&gm_graph, "") < 0);     /* "" was never registered */

    /* Omitted C with beta=2 is still zero (spec: C acts as scalar 0). */
    m.nodes[0].has_beta = 1; m.nodes[0].beta = 2.0f;
    gm_expect("C empty beta=2", &m, GX, 2, 2, 2, want);
    printf("PASS test_gemm_absent_c\n");
}

static void test_gemm_c_shapes(void) {
    GModel m;
    static const float c3[1]  = {3};
    static const float cmn[4] = {1, 2, 3, 4};
    static const float cm1[2] = {1, 2};
    static const float c3v[3] = {1, 2, 3};
    const float want_row[4] = {20, 24, 44, 52};
    const float want_3[4]   = {22, 25, 46, 53};

    gm_default(&m);
    m.inits[1] = (GInit){ "C", 2, {1, 2}, GC, 0 };            /* [1,N] */
    gm_expect("C [1,N]", &m, GX, 2, 2, 2, want_row);
    m.inits[1] = (GInit){ "C", 1, {1}, c3, 0 };               /* [1]   */
    gm_expect("C [1]", &m, GX, 2, 2, 2, want_3);
    m.inits[1] = (GInit){ "C", 2, {1, 1}, c3, 0 };            /* [1,1] */
    gm_expect("C [1,1]", &m, GX, 2, 2, 2, want_3);
    m.nodes[0].has_beta = 1; m.nodes[0].beta = 2.0f;          /* 2*[1,1] */
    const float want_6[4] = {25, 28, 49, 56};
    gm_expect("C [1,1] beta=2", &m, GX, 2, 2, 2, want_6);

    /* C varying per row cannot become a [N] bias: refused. With M == N
     * these used to load and silently use row 0 only. */
    gm_default(&m);
    m.inits[1] = (GInit){ "C", 2, {2, 2}, cmn, 0 };           /* [M,N] */
    gm_expect_reject("C [M,N]", &m);
    m.inits[1] = (GInit){ "C", 2, {2, 1}, cm1, 0 };           /* [M,1] */
    gm_expect_reject("C [M,1]", &m);
    m.inits[1] = (GInit){ "C", 1, {3}, c3v, 0 };              /* [3]   */
    gm_expect_reject("C [3] vs N=2", &m);
    m.inits[1] = (GInit){ "C", 3, {1, 1, 2}, GC, 0 };         /* rank 3 */
    gm_expect_reject("C rank 3", &m);

    /* A scalar (0-D) C is stored as [1], which broadcasts the same way. */
    m.inits[1] = (GInit){ "C", 0, {0}, c3, 0 };
    gm_expect("C scalar", &m, GX, 2, 2, 2, want_3);
    printf("PASS test_gemm_c_shapes\n");
}

static void test_gemm_shared_initializer(void) {
    /* g1 (transB=1) and g2 (transB=0) read the same W and C. g1 must get a
     * private transposed copy; g2 must still see W untransposed.
     * H = X@B^T + C = [[18,25],[40,55]]; Y = H@B + C. */
    GModel m;
    gm_default(&m);
    m.nodes[0] = (GNode){ .name = "g1", .op = "Gemm", .in = {"X", "W", "C"},
                          .n_in = 3, .out = "H",
                          .has_transB = 1, .transB = 1 };
    m.nodes[1] = (GNode){ .name = "g2", .op = "Gemm", .in = {"H", "W", "C"},
                          .n_in = 3, .out = "Y" };
    m.n_nodes = 2;
    const float want[4] = {266, 310, 586, 682};
    gm_expect("shared W", &m, GX, 2, 2, 2, want);

    int nd, d[2];
    const float *w = gm_tensor_data("W", &nd, d);
    assert(w && nd == 2 && d[0] == 2 && d[1] == 2);
    assert(w[0] == 5 && w[1] == 6 && w[2] == 7 && w[3] == 8);  /* untouched */
    assert(gm_has_prefix("g1/gemm0_W"));

    /* Both readers transpose: each still gets the right answer.
     * Y = (X@B^T + C)@B^T + C = [[18,25],[40,55]]@[[5,7],[6,8]] + C
     *   = [[240,326],[530,720]] + C */
    m.nodes[1].has_transB = 1; m.nodes[1].transB = 1;
    const float want_tt[4] = {241, 328, 531, 722};
    gm_expect("shared W both transB", &m, GX, 2, 2, 2, want_tt);
    printf("PASS test_gemm_shared_initializer\n");
}

static void test_gemm_initializer_graph_input(void) {
    GModel m;
    int nd, d[2];

    /* W is also declared as a graph input. Ferrite has no way to override
     * a weight, so it is a constant; it is transformed into a private copy
     * rather than in place. */
    gm_default(&m);
    m.nodes[0].has_transB = 1; m.nodes[0].transB = 1;
    m.inputs[1] = (GDecl){ "W", 2, {2, 2} };
    m.n_inputs = 2;
    const float want_t[4] = {18, 25, 40, 55};
    gm_expect("W graph input transB", &m, GX, 2, 2, 2, want_t);
    assert(gm_has_prefix("fc/gemm0_W"));
    const float *w = gm_tensor_data("W", &nd, d);
    if (w) assert(w[0] == 5 && w[1] == 6 && w[2] == 7 && w[3] == 8);

    /* Symbolic declared dim: must not overwrite the initializer's [2,2]. */
    gm_default(&m);
    m.inputs[1] = (GDecl){ "W", 2, {2, -1} };
    m.n_inputs = 2;
    const float want[4] = {20, 24, 44, 52};
    gm_expect("W graph input symbolic", &m, GX, 2, 2, 2, want);

    /* Conflicting static declaration: refused. */
    m.inputs[1] = (GDecl){ "W", 2, {4, 1} };
    gm_expect_reject("W graph input conflict", &m);
    m.inputs[1] = (GDecl){ "W", 1, {4} };
    gm_expect_reject("W graph input rank conflict", &m);
    printf("PASS test_gemm_initializer_graph_input\n");
}

static void test_gemm_long_names(void) {
    char n63[64], n64[65], a70[71], b70[71];
    memset(n63, 'w', 63); n63[63] = '\0';
    memset(n64, 'w', 64); n64[64] = '\0';
    memset(a70, 'a', 70); a70[70] = '\0';
    memcpy(b70, a70, sizeof b70); b70[69] = 'b';   /* differ after byte 63 */

    GModel m;
    gm_default(&m);
    m.nodes[0].in[1] = n63;                 /* longest supported name */
    m.inits[0].name  = n63;
    const float want[4] = {20, 24, 44, 52};
    gm_expect("63-byte name", &m, GX, 2, 2, 2, want);

    m.nodes[0].in[1] = n64;
    m.inits[0].name  = n64;
    gm_expect_reject("64-byte name", &m);

    /* Two names equal in their first 63 bytes used to collapse into one
     * registry entry, the second initializer overwriting the first. */
    gm_default(&m);
    m.nodes[0].in[1] = a70;
    m.nodes[0].in[2] = b70;
    m.inits[0].name  = a70;
    m.inits[1].name  = b70;
    gm_expect_reject("colliding long names", &m);
    printf("PASS test_gemm_long_names\n");
}

static void test_gemm_unsupported(void) {
    GModel m;
    static const float b3[8] = {5, 6, 7, 8, 5, 6, 7, 8};
    static const float b32[6] = {1, 2, 3, 4, 5, 6};

    gm_default(&m);
    m.nodes[0].has_transA = 1; m.nodes[0].transA = 1;
    gm_expect_reject("transA=1", &m);

    /* B computed by another node. */
    gm_default(&m);
    m.nodes[0] = (GNode){ .name = "r", .op = "Relu", .in = {"X"},
                          .n_in = 1, .out = "R" };
    m.nodes[1] = (GNode){ .name = "fc", .op = "Gemm", .in = {"X", "R", "C"},
                          .n_in = 3, .out = "Y", .has_transB = 1, .transB = 1 };
    m.n_nodes = 2;
    gm_expect_reject("computed B transB", &m);
    m.nodes[1].has_transB = 0;
    m.nodes[1].has_alpha = 1; m.nodes[1].alpha = 2.0f;
    gm_expect_reject("computed B alpha", &m);

    /* C computed by another node, with beta needing a constant C. */
    m.nodes[1] = (GNode){ .name = "fc", .op = "Gemm", .in = {"X", "W", "R"},
                          .n_in = 3, .out = "Y", .has_beta = 1, .beta = 2 };
    gm_expect_reject("computed C beta", &m);

    gm_default(&m);
    m.nodes[0].has_alpha = 1; m.nodes[0].alpha = INFINITY;
    gm_expect_reject("alpha=inf", &m);
    gm_default(&m);
    m.nodes[0].has_beta = 1; m.nodes[0].beta = NAN;
    gm_expect_reject("beta=nan", &m);

    gm_default(&m);
    m.nodes[0].bad_attr = "frobnicate";
    gm_expect_reject("unknown attribute", &m);

    gm_default(&m);
    m.inits[0].data_type = 6;                  /* INT32 B */
    gm_expect_reject("int32 B", &m);

    gm_default(&m);
    m.inits[0] = (GInit){ "W", 3, {2, 2, 2}, b3, 0 };
    gm_expect_reject("rank-3 B", &m);

    gm_default(&m);
    m.inits[0] = (GInit){ "W", 2, {3, 2}, b32, 0 };   /* K=3 vs X K=2 */
    gm_expect_reject("K mismatch", &m);

    gm_default(&m);
    m.nodes[0].in[1] = "";                     /* empty required B */
    m.n_inits = 1;
    m.inits[0] = (GInit){ "C", 1, {2}, GC, 0 };
    gm_expect_reject("empty B", &m);
    m.nodes[0].n_in = 2;                       /* trailing: only A left */
    gm_expect_reject("only A", &m);
    printf("PASS test_gemm_unsupported\n");
}

/* ---- Omitted ("") node inputs and outputs ------------------------------
 *
 * ONNX writes "" for an omitted optional input or output. Whether that is
 * legal depends on the operator's signature, so these tests go through
 * several operators. A "" must never become a tensor named "".
 */

static const FeNode *gm_node_named(const char *name) {
    for (int i = 0; i < gm_graph.n_nodes; i++)
        if (strcmp(gm_graph.nodes[i].name, name) == 0)
            return &gm_graph.nodes[i];
    return NULL;
}

static void gm_expect_reject_no_empty(const char *label, const GModel *m) {
    gm_expect_reject(label, m);
    assert(tensor_idx(&gm_graph, "") < 0);
}

static void test_omitted_inputs_operator_aware(void) {
    GModel m;
    static const float zero4[4] = {0, 0, 0, 0};

    /* Gemm: a trailing "" past C is dropped like an omitted C; the result
     * is the ordinary Gemm. */
    gm_default(&m);
    m.nodes[0].in[3] = "";
    m.nodes[0].n_in  = 4;
    const float want_gemm[4] = {20, 24, 44, 52};
    gm_expect("Gemm X,W,C,\"\"", &m, GX, 2, 2, 2, want_gemm);
    assert(tensor_idx(&gm_graph, "") < 0);

    /* Conv: an omitted optional bias B. The node keeps inputs X and W
     * only, and runs as a bias-free convolution:
     * X [1,1,4] = 1 2 3 4, W [1,1,2] = 1 2  ->  Y = 5 8 11. */
    static const float cw[2] = {1, 2};
    memset(&m, 0, sizeof m);
    m.nodes[0] = (GNode){ .name = "conv", .op = "Conv",
                          .in = {"X", "W", ""}, .n_in = 3, .out = "Y" };
    m.n_nodes  = 1;
    m.inits[0] = (GInit){ "W", 3, {1, 1, 2}, cw, 0 };
    m.n_inits  = 1;
    m.inputs[0] = (GDecl){ "X", 3, {1, 1, 4} };
    m.n_inputs  = 1;
    m.output    = (GDecl){ "Y", 3, {1, 1, 3} };
    assert(gm_load(&m) == FE_OK);
    assert(tensor_idx(&gm_graph, "") < 0);
    const FeNode *cn = gm_node_named("conv");
    assert(cn && cn->n_inputs == 2);
    {
        FeRuntime rt;
        assert(fe_runtime_init(&rt, &gm_graph, weight_buf, WEIGHT_BUF_SIZE,
                               gm_act_buf, sizeof gm_act_buf) == FE_OK);
        int si[3] = {1, 1, 4}, so[3] = {1, 1, 3};
        FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 3, si);
        FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 3, so);
        assert(in && out);
        memcpy(in->data, GX, sizeof GX);
        assert(fe_runtime_run(&rt, in, out) == FE_OK);
        const float *y = (const float *)out->data;
        assert(y[0] == 5 && y[1] == 8 && y[2] == 11);
        fe_tensor_free(in);
        fe_tensor_free(out);
    }

    /* Conv with the required input X empty. */
    m.nodes[0].in[0] = "";
    m.nodes[0].in[2] = "B";
    m.nodes[0].n_in  = 3;
    gm_expect_reject_no_empty("Conv \"\",W,B", &m);

    /* LayerNormalization: Scale (input 1) is required even though the
     * later B is optional, so an empty Scale is refused. */
    memset(&m, 0, sizeof m);
    m.nodes[0] = (GNode){ .name = "ln", .op = "LayerNormalization",
                          .in = {"X", "", "B"}, .n_in = 3, .out = "Y" };
    m.n_nodes  = 1;
    m.inits[0] = (GInit){ "B", 1, {2}, zero4, 0 };
    m.n_inits  = 1;
    m.inputs[0] = (GDecl){ "X", 2, {2, 2} };
    m.n_inputs  = 1;
    m.output    = (GDecl){ "Y", 2, {2, 2} };
    gm_expect_reject_no_empty("LayerNorm X,\"\",B", &m);

    /* Add: B is required; an empty trailing B must be refused as a
     * missing required input, not dropped as if optional. */
    memset(&m, 0, sizeof m);
    m.nodes[0] = (GNode){ .name = "add", .op = "Add",
                          .in = {"X", ""}, .n_in = 2, .out = "Y" };
    m.n_nodes  = 1;
    m.inputs[0] = (GDecl){ "X", 2, {2, 2} };
    m.n_inputs  = 1;
    m.output    = (GDecl){ "Y", 2, {2, 2} };
    gm_expect_reject_no_empty("Add X,\"\"", &m);

    /* Relu with its only (required) input empty. */
    m.nodes[0] = (GNode){ .name = "r", .op = "Relu",
                          .in = {""}, .n_in = 1, .out = "Y" };
    gm_expect_reject_no_empty("Relu \"\"", &m);

    printf("PASS test_omitted_inputs_operator_aware\n");
}

/* com.microsoft MultiHeadAttention takes (query, key, value, bias, masks,
 * past state) and no projection weights; Ferrite's MHA kernel takes
 * (x, Wq, Wk, Wv, Wo). The importer refuses the ONNX op outright, whatever
 * its inputs look like, rather than running key/value/bias as weights. */
static void test_multihead_attention_refused(void) {
    GModel m;
    static const float eye[4] = {1, 0, 0, 1};
    static const float b6[6]  = {0, 0, 0, 0, 0, 0};

    /* Contrib-shaped: query, key, value activations and a packed bias. */
    memset(&m, 0, sizeof m);
    m.nodes[0] = (GNode){ .name = "mha", .op = "MultiHeadAttention",
                          .in = {"Q", "K", "V", "bias"}, .n_in = 4,
                          .out = "Y" };
    m.n_nodes  = 1;
    m.inits[0] = (GInit){ "bias", 1, {6}, b6, 0 };
    m.n_inits  = 1;
    m.inputs[0] = (GDecl){ "Q", 3, {1, 2, 2} };
    m.inputs[1] = (GDecl){ "K", 3, {1, 2, 2} };
    m.n_inputs  = 2;
    m.output    = (GDecl){ "Y", 3, {1, 2, 2} };
    gm_expect_reject_no_empty("MHA contrib signature", &m);

    /* Query only (every other contrib input omitted). */
    m.nodes[0].n_in = 1;
    gm_expect_reject_no_empty("MHA query only", &m);

    /* Ferrite-shaped five inputs with trailing "": loaded before this
     * change, now refused like every other MultiHeadAttention node. */
    memset(&m, 0, sizeof m);
    m.nodes[0] = (GNode){ .name = "mha", .op = "MultiHeadAttention",
                          .in = {"X", "Wq", "Wk", "Wv", "Wo", "", ""},
                          .n_in = 7, .out = "Y" };
    m.n_nodes  = 1;
    m.inits[0] = (GInit){ "Wq", 2, {2, 2}, eye, 0 };
    m.inits[1] = (GInit){ "Wk", 2, {2, 2}, eye, 0 };
    m.inits[2] = (GInit){ "Wv", 2, {2, 2}, eye, 0 };
    m.inits[3] = (GInit){ "Wo", 2, {2, 2}, eye, 0 };
    m.n_inits  = 4;
    m.inputs[0] = (GDecl){ "X", 2, {2, 2} };
    m.n_inputs  = 1;
    m.output    = (GDecl){ "Y", 2, {2, 2} };
    gm_expect_reject_no_empty("MHA x,Wq,Wk,Wv,Wo", &m);

    printf("PASS test_multihead_attention_refused\n");
}

static void test_omitted_outputs(void) {
    GModel m;
    static const float scale[2] = {1, 2};
    static const float bias[2]  = {0.5f, -1};

    /* LayerNormalization with its optional Mean and InvStdDev outputs
     * omitted: the node has one output and computes Y as usual. */
    memset(&m, 0, sizeof m);
    m.nodes[0] = (GNode){ .name = "ln", .op = "LayerNormalization",
                          .in = {"X", "S", "B"}, .n_in = 3,
                          .outs = {"Y", "", ""}, .n_out = 3 };
    m.n_nodes  = 1;
    m.inits[0] = (GInit){ "S", 1, {2}, scale, 0 };
    m.inits[1] = (GInit){ "B", 1, {2}, bias, 0 };
    m.n_inits  = 2;
    m.inputs[0] = (GDecl){ "X", 2, {2, 2} };
    m.n_inputs  = 1;
    m.output    = (GDecl){ "Y", 2, {2, 2} };
    /* Each row of X (1 2 / 3 4) has mean +-0.5 deviations and variance
     * 0.25, so the normalised row is (-k, k) with k = 0.5/sqrt(0.25+eps). */
    const float k = (float)(0.5 / sqrt(0.25 + 1e-5));
    const float want_ln[4] = {-k * 1 + 0.5f, k * 2 - 1,
                              -k * 1 + 0.5f, k * 2 - 1};
    gm_expect("LayerNorm Y,\"\",\"\"", &m, GX, 2, 2, 2, want_ln);
    assert(tensor_idx(&gm_graph, "") < 0);
    const FeNode *ln = gm_node_named("ln");
    assert(ln && ln->n_outputs == 1);

    /* Named optional outputs Ferrite never computes: Mean, InvStdDev, or
     * both. Each would be a tensor nothing writes, so each is refused. */
    m.nodes[0].outs[2] = "Inv";
    gm_expect_reject_no_empty("LayerNorm Y,\"\",Inv", &m);
    m.nodes[0].outs[1] = "Mean";
    m.nodes[0].outs[2] = "";
    gm_expect_reject_no_empty("LayerNorm Y,Mean,\"\"", &m);
    m.nodes[0].n_out   = 2;
    gm_expect_reject_no_empty("LayerNorm Y,Mean", &m);
    m.nodes[0].outs[2] = "Inv";
    m.nodes[0].n_out   = 3;
    gm_expect_reject_no_empty("LayerNorm Y,Mean,Inv", &m);

    /* Mean declared as the graph output while the node omits it: the
     * declared output is never written, so the load fails. */
    m.nodes[0].outs[1] = "";
    m.nodes[0].outs[2] = "";
    m.output = (GDecl){ "Mean", 2, {2, 1} };
    gm_expect_reject_no_empty("graph output Mean, node omits it", &m);
    m.output = (GDecl){ "Y", 2, {2, 2} };

    /* The required output Y empty. */
    m.nodes[0].outs[0] = "";
    m.nodes[0].outs[1] = "Mean";
    m.nodes[0].n_out   = 2;
    gm_expect_reject_no_empty("LayerNorm \"\",Mean", &m);

    /* MaxPool: Indices omitted loads and pools; Indices named is refused.
     * X [1,1,2,2] = 1 2 / 3 4 with a 2x2 window -> Y = 4. */
    memset(&m, 0, sizeof m);
    m.nodes[0] = (GNode){ .name = "mp", .op = "MaxPool", .in = {"X"},
                          .n_in = 1, .outs = {"Y", ""}, .n_out = 2,
                          .ks = {2, 2} };
    m.n_nodes  = 1;
    m.inputs[0] = (GDecl){ "X", 4, {1, 1, 2, 2} };
    m.n_inputs  = 1;
    m.output    = (GDecl){ "Y", 4, {1, 1, 1, 1} };
    assert(gm_load(&m) == FE_OK);
    assert(tensor_idx(&gm_graph, "") < 0);
    assert(gm_node_named("mp") && gm_node_named("mp")->n_outputs == 1);
    {
        FeRuntime rt;
        assert(fe_runtime_init(&rt, &gm_graph, weight_buf, WEIGHT_BUF_SIZE,
                               gm_act_buf, sizeof gm_act_buf) == FE_OK);
        int si[4] = {1, 1, 2, 2}, so[4] = {1, 1, 1, 1};
        FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 4, si);
        FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 4, so);
        assert(in && out);
        memcpy(in->data, GX, sizeof GX);
        assert(fe_runtime_run(&rt, in, out) == FE_OK);
        assert(((const float *)out->data)[0] == 4);
        fe_tensor_free(in);
        fe_tensor_free(out);
    }
    m.nodes[0].outs[1] = "Indices";
    gm_expect_reject_no_empty("MaxPool Y,Indices", &m);

    /* A declared graph output no node lists at all. */
    memset(&m, 0, sizeof m);
    m.nodes[0] = (GNode){ .name = "r", .op = "Relu", .in = {"X"}, .n_in = 1,
                          .out = "Y" };
    m.n_nodes  = 1;
    m.inputs[0] = (GDecl){ "X", 2, {2, 2} };
    m.n_inputs  = 1;
    m.output    = (GDecl){ "Z", 2, {2, 2} };
    gm_expect_reject_no_empty("graph output Z, never produced", &m);

    /* Gemm's only output empty. */
    gm_default(&m);
    m.nodes[0].out = "";
    gm_expect_reject_no_empty("Gemm -> \"\"", &m);

    /* Relu with a trailing "" past its single output: dropped. */
    memset(&m, 0, sizeof m);
    m.nodes[0] = (GNode){ .name = "r", .op = "Relu", .in = {"X"}, .n_in = 1,
                          .outs = {"Y", ""}, .n_out = 2 };
    m.n_nodes  = 1;
    m.inputs[0] = (GDecl){ "X", 2, {2, 2} };
    m.n_inputs  = 1;
    m.output    = (GDecl){ "Y", 2, {2, 2} };
    static const float xr[4] = {1, -2, 3, -4};
    const float want_relu[4] = {1, 0, 3, 0};
    gm_expect("Relu -> Y,\"\"", &m, xr, 2, 2, 2, want_relu);
    assert(tensor_idx(&gm_graph, "") < 0);
    assert(gm_node_named("r")->n_outputs == 1);

    printf("PASS test_omitted_outputs\n");
}

/* FE_MAX_NODE_INPUTS = 8, FE_MAX_NODE_OUTPUTS = 4. A node that names more
 * slots than that is refused, not cut short; trailing "" entries past the
 * limit need no slot and are fine. */
static void test_node_capacity(void) {
    GModel m;

    /* Nine named inputs. */
    memset(&m, 0, sizeof m);
    m.nodes[0] = (GNode){ .name = "add9", .op = "Add",
                          .in = {"X", "X", "X", "X", "X", "X", "X", "X", "X"},
                          .n_in = 9, .out = "Y" };
    m.n_nodes  = 1;
    m.inputs[0] = (GDecl){ "X", 2, {2, 2} };
    m.n_inputs  = 1;
    m.output    = (GDecl){ "Y", 2, {2, 2} };
    gm_expect_reject_no_empty("9 named inputs", &m);

    /* Nine input slots, the last six empty: needs three, loads, and is an
     * ordinary Gemm. */
    gm_default(&m);
    for (int k = 3; k < 9; k++) m.nodes[0].in[k] = "";
    m.nodes[0].n_in = 9;
    const float want_gemm[4] = {20, 24, 44, 52};
    gm_expect("Gemm X,W,C + 6 x \"\"", &m, GX, 2, 2, 2, want_gemm);
    assert(tensor_idx(&gm_graph, "") < 0);

    /* Five named outputs: refused for capacity before anything else. */
    memset(&m, 0, sizeof m);
    m.nodes[0] = (GNode){ .name = "r5", .op = "Relu", .in = {"X"}, .n_in = 1,
                          .outs = {"Y", "o1", "o2", "o3", "o4"}, .n_out = 5 };
    m.n_nodes  = 1;
    m.inputs[0] = (GDecl){ "X", 2, {2, 2} };
    m.n_inputs  = 1;
    m.output    = (GDecl){ "Y", 2, {2, 2} };
    gm_expect_reject_no_empty("5 named outputs", &m);

    /* Five output slots, only the first named: loads. */
    for (int k = 1; k < 5; k++) m.nodes[0].outs[k] = "";
    static const float xr[4] = {1, -2, 3, -4};
    const float want_relu[4] = {1, 0, 3, 0};
    gm_expect("Relu -> Y + 4 x \"\"", &m, xr, 2, 2, 2, want_relu);
    assert(gm_node_named("r5")->n_outputs == 1);

    printf("PASS test_node_capacity\n");
}

/* The runtime hands back exactly one output tensor, so a model declaring
 * two graph outputs is refused even when both are properly produced. */
static void test_multiple_graph_outputs_refused(void) {
    GModel m;
    memset(&m, 0, sizeof m);
    m.nodes[0] = (GNode){ .name = "r1", .op = "Relu", .in = {"X"}, .n_in = 1,
                          .out = "Y" };
    m.nodes[1] = (GNode){ .name = "r2", .op = "Relu", .in = {"Y"}, .n_in = 1,
                          .out = "Z" };
    m.n_nodes  = 2;
    m.inputs[0] = (GDecl){ "X", 2, {2, 2} };
    m.n_inputs  = 1;
    m.output    = (GDecl){ "Z", 2, {2, 2} };

    /* One declared output: loads and runs. */
    static const float xr[4] = {1, -2, 3, -4};
    const float want[4] = {1, 0, 3, 0};
    gm_expect("one graph output", &m, xr, 2, 2, 2, want);

    /* Y and Z both declared: refused. */
    m.output2 = (GDecl){ "Y", 2, {2, 2} };
    gm_expect_reject("two graph outputs", &m);

    printf("PASS test_multiple_graph_outputs_refused\n");
}

/* ---- Initializer data types and payloads (F-02) ------------------------
 *
 * Every case loads Add(X [1,2], B) -> Y, where B is a hand-encoded
 * TensorProto, and X = (10, 20) at run time. TensorProto field numbers are
 * those of onnx/onnx.proto: dims 1, data_type 2, segment 3, float_data 4,
 * int32_data 5, string_data 6, int64_data 7, name 8, raw_data 9,
 * double_data 10, uint64_data 11, external_data 13, data_location 14.
 */

typedef struct {
    const char *name;          /* NULL -> "B"; "" -> an empty name */
    int  no_type;              /* omit data_type entirely */
    long long type;            /* 0 -> FLOAT (1) unless no_type */
    int  explicit_type_zero;   /* write data_type = 0 */
    int  nd;
    long long dims[10];
    int  packed_dims;
    const void *raw;  size_t raw_len;
    int  raw_twice;
    const float *fd;  int n_fd;
    int  fd_packed;
    size_t fd_bytes;           /* packed byte count override (0 -> n_fd*4) */
    int  extra;                /* another payload field to add (3,5,6,7,10,11,13,14) */
} TI;

static const float TI_B[2] = {1, 2};

static size_t ti_encode(const TI *t, unsigned char *out, size_t cap) {
    unsigned char packed[128];
    size_t pl = 0;
    if (t->packed_dims) {
        begin_tmp();
        for (int d = 0; d < t->nd; d++) wr_varint((unsigned long long)t->dims[d]);
        pl = tmp_drain(packed, sizeof packed);
    }
    begin_tmp();
    if (t->packed_dims) wr_len_delimited(1, packed, pl);
    else for (int d = 0; d < t->nd; d++) wr_int(1, t->dims[d]);
    if (t->explicit_type_zero) wr_int(2, 0);
    else if (!t->no_type) wr_int(2, t->type ? t->type : 1);
    wr_string(8, t->name ? t->name : "B");
    if (t->raw) {
        wr_len_delimited(9, (const unsigned char *)t->raw, t->raw_len);
        if (t->raw_twice)
            wr_len_delimited(9, (const unsigned char *)t->raw, t->raw_len);
    }
    if (t->fd && t->fd_packed)
        wr_len_delimited(4, (const unsigned char *)t->fd,
                         t->fd_bytes ? t->fd_bytes : (size_t)t->n_fd * 4);
    else if (t->fd)
        for (int k = 0; k < t->n_fd; k++) wr_float(4, t->fd[k]);
    static const unsigned char seg[]  = {0x08, 0x00, 0x10, 0x02};
    static const unsigned char ext[]  = {0x0A, 0x08, 'l', 'o', 'c', 'a', 't',
                                         'i', 'o', 'n', 0x12, 0x05, 'w', '.',
                                         'b', 'i', 'n'};
    static const double dbl[1] = {1.0};
    switch (t->extra) {
        case 3:  wr_len_delimited(3, seg, sizeof seg); break;
        case 5:  wr_int(5, 1); break;
        case 6:  wr_string(6, "x"); break;
        case 7:  wr_float(7, 1.0f); break;     /* the old float_data mix-up */
        case 10: wr_len_delimited(10, (const unsigned char *)dbl, 8); break;
        case 11: wr_int(11, 1); break;
        case 13: wr_len_delimited(13, ext, sizeof ext); break;
        case 14: wr_int(14, 1); break;
        default: break;
    }
    return tmp_drain(out, cap);
}

/* How to build the Add(X, B) -> Y model. Every byte string is spliced in
 * verbatim, so a test can put hand-encoded (and malformed) protobuf at a
 * chosen nesting level. */
typedef struct {
    const unsigned char *tp;  size_t tl;    /* initializer (field 5), or NULL */
    const unsigned char *tp2; size_t tl2;   /* a second initializer, or NULL */
    int nodes_first;                        /* node before the initializers */
    const unsigned char *node_tail;  size_t ntl;  /* inside the NodeProto */
    const unsigned char *x_tail;     size_t xtl;  /* inside X's ValueInfoProto */
    const unsigned char *graph_tail; size_t gtl;  /* end of the GraphProto */
    const unsigned char *model_tail; size_t mtl;  /* end of the ModelProto */
    int graph_wtype0;     /* write ModelProto.graph with wire type 0 */
    size_t arena;         /* weight-arena bytes; 0 -> WEIGHT_BUF_SIZE */
} TL;

static size_t ti_arena_used;   /* weight-arena bytes in use after a load */

/* Build and load the Add model. nodes_first places the node before the
 * initializer, so "B" is already a registered name when B is parsed;
 * otherwise the initializer comes first and a refused B must leave no
 * registry entry at all. */
static FeStatus ti_load_ex(const TL *o) {
    GNode n = { .name = "add", .op = "Add", .in = {"X", "B"}, .n_in = 2,
                .out = "Y" };
    GDecl x = { "X", 2, {1, 2} }, y = { "Y", 2, {1, 2} };
    static unsigned char nb[1024], xb[256], yb[256], graph[8192], model[8192];
    size_t nl = gm_node(&n, nb, sizeof nb);
    size_t xl = gm_decl(&x, xb, sizeof xb);
    size_t yl = gm_decl(&y, yb, sizeof yb);
    assert(nl + o->ntl <= sizeof nb && xl + o->xtl <= sizeof xb);
    if (o->ntl) { memcpy(nb + nl, o->node_tail, o->ntl); nl += o->ntl; }
    if (o->xtl) { memcpy(xb + xl, o->x_tail, o->xtl); xl += o->xtl; }
    begin_tmp();
    if (o->nodes_first) wr_len_delimited(1, nb, nl);
    if (o->tp)  wr_len_delimited(5, o->tp, o->tl);
    if (o->tp2) wr_len_delimited(5, o->tp2, o->tl2);
    if (!o->nodes_first) wr_len_delimited(1, nb, nl);
    wr_len_delimited(11, xb, xl);
    wr_len_delimited(12, yb, yl);
    wr_string(2, "init_case");
    if (o->gtl) fwrite(o->graph_tail, 1, o->gtl, tmp);
    size_t gl = tmp_drain(graph, sizeof graph);
    begin_tmp();
    wr_int(1, 8);
    if (o->graph_wtype0) {                /* same bytes, wrong wire type */
        wr_tag(7, 0);
        wr_varint(gl);
        fwrite(graph, 1, gl, tmp);
    } else {
        wr_len_delimited(7, graph, gl);
    }
    if (o->mtl) fwrite(o->model_tail, 1, o->mtl, tmp);
    size_t ml = tmp_drain(model, sizeof model);

    FILE *f = fopen("tests/init_case.onnx", "wb");
    assert(f);
    fwrite(model, 1, ml, f);
    fclose(f);
    FeArena wa;
    fe_arena_init(&wa, weight_buf, o->arena ? o->arena : WEIGHT_BUF_SIZE);
    FeStatus s = fe_onnx_load(&gm_graph, &wa, "tests/init_case.onnx");
    ti_arena_used = fe_arena_used(&wa);
    remove("tests/init_case.onnx");
    return s;
}

static FeStatus ti_load_tp(const unsigned char *tp, size_t tl,
                           const unsigned char *tp2, size_t tl2,
                           int nodes_first) {
    TL o = { .tp = tp, .tl = tl, .tp2 = tp2, .tl2 = tl2,
             .nodes_first = nodes_first };
    return ti_load_ex(&o);
}

/* Accepted: loads, B is a FLOAT32 weight [2] = (1, 2), Y = (11, 22). */
static void tp_expect_ok(const char *label,
                         const unsigned char *tp, size_t tl) {
    FeStatus s = ti_load_tp(tp, tl, NULL, 0, 0);
    if (s != FE_OK) fprintf(stderr, "FAIL %s: load status %d\n", label, s);
    assert(s == FE_OK);
    int bi = tensor_idx(&gm_graph, "B");
    assert(bi >= 0);
    const FeTensorEntry *e = &gm_graph.tensors[bi];
    assert(e->is_weight && e->dtype == DTYPE_FLOAT32 && e->tensor);
    assert(e->ndim == 1 && e->shape[0] == 2);
    assert(e->tensor->dtype == DTYPE_FLOAT32);
    const float *b = (const float *)e->tensor->data;
    assert(b[0] == 1 && b[1] == 2);

    FeRuntime rt;
    assert(fe_runtime_init(&rt, &gm_graph, weight_buf, WEIGHT_BUF_SIZE,
                           gm_act_buf, sizeof gm_act_buf) == FE_OK);
    int sh[2] = {1, 2};
    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 2, sh);
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, sh);
    assert(in && out);
    ((float *)in->data)[0] = 10;
    ((float *)in->data)[1] = 20;
    assert(fe_runtime_run(&rt, in, out) == FE_OK);
    const float *yv = (const float *)out->data;
    if (!(yv[0] == 11 && yv[1] == 22))
        fprintf(stderr, "FAIL %s: Y = %g %g\n", label, yv[0], yv[1]);
    assert(yv[0] == 11 && yv[1] == 22);
    fe_tensor_free(in);
    fe_tensor_free(out);
}

static void ti_expect_ok(const char *label, const TI *t) {
    static unsigned char tp[1024];
    size_t tl = ti_encode(t, tp, sizeof tp);
    tp_expect_ok(label, tp, tl);
}

/* Refused, both with the initializer first (no entry may exist at all)
 * and with the node first (the node's "B" entry must still be a plain,
 * dataless non-weight). B is the only initializer, so the weight arena
 * must also be untouched. */
static void tp_expect_reject(const char *label, const char *nm,
                             const unsigned char *tp, size_t tl) {
    for (int nodes_first = 0; nodes_first < 2; nodes_first++) {
        FeStatus s = ti_load_tp(tp, tl, NULL, 0, nodes_first);
        if (s != FE_ERR_SHAPE)
            fprintf(stderr, "FAIL %s (nodes_first=%d): expected FE_ERR_SHAPE, "
                    "got %d\n", label, nodes_first, s);
        assert(s == FE_ERR_SHAPE);
        assert(ti_arena_used == 0);
        assert(tensor_idx(&gm_graph, "") < 0);
        int bi = tensor_idx(&gm_graph, nm);
        if (!nodes_first) {
            assert(bi < 0);
        } else if (bi >= 0) {
            const FeTensorEntry *e = &gm_graph.tensors[bi];
            assert(!e->is_weight && e->tensor == NULL);
        }
        for (int i = 0; i < gm_graph.n_tensors; i++)
            assert(!gm_graph.tensors[i].is_weight);
    }
}

static void ti_expect_reject(const char *label, const TI *t) {
    static unsigned char tp[1024];
    size_t tl = ti_encode(t, tp, sizeof tp);
    tp_expect_reject(label, t->name ? t->name : "B", tp, tl);
}

static void test_initializer_float32_accepted(void) {
    /* raw_data. */
    ti_expect_ok("FLOAT raw_data",
                 &(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 8 });
    /* float_data, packed (what onnx.helper writes) and unpacked. */
    ti_expect_ok("FLOAT float_data packed",
                 &(TI){ .nd = 1, .dims = {2}, .fd = TI_B, .n_fd = 2,
                        .fd_packed = 1 });
    ti_expect_ok("FLOAT float_data unpacked",
                 &(TI){ .nd = 1, .dims = {2}, .fd = TI_B, .n_fd = 2 });
    /* dims written packed. */
    ti_expect_ok("FLOAT packed dims",
                 &(TI){ .nd = 1, .dims = {2}, .packed_dims = 1,
                        .raw = TI_B, .raw_len = 8 });
    printf("PASS test_initializer_float32_accepted\n");
}

static void test_initializer_unsupported_types_rejected(void) {
    const int32_t  i32[2] = {1, 2};
    const int64_t  i64[2] = {1, 2};
    const uint16_t f16[4] = {0x3C00, 0x4000, 0x3C00, 0x4000};  /* 1, 2, 1, 2 */
    const double   f64[2] = {1, 2};
    const uint8_t  u8[2]  = {1, 2};

    /* INT32: 4 bytes per element, so raw_data length matches FLOAT
     * exactly. Before F-02 this loaded as float bit patterns (~1e-45). */
    ti_expect_reject("INT32 raw", &(TI){ .type = 6, .nd = 1, .dims = {2},
                                         .raw = i32, .raw_len = 8 });
    ti_expect_reject("UINT32 raw", &(TI){ .type = 12, .nd = 1, .dims = {2},
                                          .raw = i32, .raw_len = 8 });
    ti_expect_reject("INT64 raw", &(TI){ .type = 7, .nd = 1, .dims = {2},
                                         .raw = i64, .raw_len = 16 });
    ti_expect_reject("FLOAT16 raw", &(TI){ .type = 10, .nd = 1, .dims = {2},
                                           .raw = f16, .raw_len = 4 });
    /* FLOAT16 whose byte count happens to equal 4 * numel. */
    ti_expect_reject("FLOAT16 raw, FLOAT-sized",
                     &(TI){ .type = 10, .nd = 1, .dims = {2},
                            .raw = f16, .raw_len = 8 });
    ti_expect_reject("BFLOAT16 raw", &(TI){ .type = 16, .nd = 1, .dims = {2},
                                            .raw = f16, .raw_len = 4 });
    ti_expect_reject("DOUBLE raw", &(TI){ .type = 11, .nd = 1, .dims = {2},
                                          .raw = f64, .raw_len = 16 });
    ti_expect_reject("UINT8 raw", &(TI){ .type = 2, .nd = 1, .dims = {2},
                                         .raw = u8, .raw_len = 2 });
    ti_expect_reject("BOOL raw", &(TI){ .type = 9, .nd = 1, .dims = {2},
                                        .raw = u8, .raw_len = 2 });
    /* Typed payloads of other types. */
    ti_expect_reject("INT32 int32_data",
                     &(TI){ .type = 6, .nd = 1, .dims = {1}, .extra = 5 });
    ti_expect_reject("DOUBLE double_data",
                     &(TI){ .type = 11, .nd = 1, .dims = {1}, .extra = 10 });
    ti_expect_reject("STRING string_data",
                     &(TI){ .type = 8, .nd = 1, .dims = {1}, .extra = 6 });
    /* UNDEFINED, absent or explicit, and identifiers outside the enum. */
    ti_expect_reject("no data_type", &(TI){ .no_type = 1, .nd = 1,
                                            .dims = {2}, .raw = TI_B,
                                            .raw_len = 8 });
    ti_expect_reject("data_type 0", &(TI){ .explicit_type_zero = 1, .nd = 1,
                                           .dims = {2}, .raw = TI_B,
                                           .raw_len = 8 });
    ti_expect_reject("data_type 99", &(TI){ .type = 99, .nd = 1, .dims = {2},
                                            .raw = TI_B, .raw_len = 8 });
    ti_expect_reject("data_type 2^40 + 1",
                     &(TI){ .type = (1LL << 40) + 1, .nd = 1, .dims = {2},
                            .raw = TI_B, .raw_len = 8 });
    ti_expect_reject("data_type -1", &(TI){ .type = -1, .nd = 1, .dims = {2},
                                            .raw = TI_B, .raw_len = 8 });
    printf("PASS test_initializer_unsupported_types_rejected\n");
}

static void test_initializer_malformed_payloads_rejected(void) {
    const float f3[3] = {1, 2, 3};

    /* raw_data length vs shape. */
    ti_expect_reject("raw 4 bytes for [2]",
                     &(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 4 });
    ti_expect_reject("raw 12 bytes for [2]",
                     &(TI){ .nd = 1, .dims = {2}, .raw = f3, .raw_len = 12 });
    ti_expect_reject("raw 7 bytes for [2]",
                     &(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 7 });
    /* float_data count vs shape, and a packed length not a multiple of 4. */
    ti_expect_reject("float_data 1 value for [2]",
                     &(TI){ .nd = 1, .dims = {2}, .fd = TI_B, .n_fd = 1 });
    ti_expect_reject("float_data 3 values for [2]",
                     &(TI){ .nd = 1, .dims = {2}, .fd = f3, .n_fd = 3,
                            .fd_packed = 1 });
    ti_expect_reject("packed float_data 6 bytes",
                     &(TI){ .nd = 1, .dims = {2}, .fd = f3, .n_fd = 2,
                            .fd_packed = 1, .fd_bytes = 6 });
    ti_expect_reject("empty packed float_data",
                     &(TI){ .nd = 1, .dims = {2}, .fd = TI_B, .n_fd = 0,
                            .fd_packed = 1 });
    /* Conflicting or duplicated payloads. */
    ti_expect_reject("raw_data + float_data",
                     &(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 8,
                            .fd = TI_B, .n_fd = 2 });
    ti_expect_reject("raw_data twice",
                     &(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 8,
                            .raw_twice = 1 });
    ti_expect_reject("FLOAT + int32_data",
                     &(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 8,
                            .extra = 5 });
    /* fixed32 floats on field 7 (int64_data): the encoding the importer
     * and the old fixture used to mistake for float_data. */
    ti_expect_reject("FLOAT + fixed32 on field 7 (int64_data)",
                     &(TI){ .nd = 1, .dims = {1}, .extra = 7 });
    ti_expect_reject("FLOAT + double_data",
                     &(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 8,
                            .extra = 10 });
    ti_expect_reject("FLOAT + uint64_data",
                     &(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 8,
                            .extra = 11 });
    ti_expect_reject("FLOAT + string_data",
                     &(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 8,
                            .extra = 6 });
    ti_expect_reject("no payload", &(TI){ .nd = 1, .dims = {2} });
    /* External and segmented storage. With a complete, valid inline
     * raw_data payload the external marker is the only defect, so these
     * pass only if the external-data check itself refuses them (without a
     * payload they would also fail as "has no data"). */
    ti_expect_reject("data_location EXTERNAL + valid raw_data",
                     &(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 8,
                            .extra = 14 });
    ti_expect_reject("external_data + valid raw_data",
                     &(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 8,
                            .extra = 13 });
    ti_expect_reject("data_location EXTERNAL, no inline payload",
                     &(TI){ .nd = 1, .dims = {2}, .extra = 14 });
    ti_expect_reject("external_data, no inline payload",
                     &(TI){ .nd = 1, .dims = {2}, .extra = 13 });
    ti_expect_reject("segment",
                     &(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 8,
                            .extra = 3 });
    /* Names. */
    ti_expect_reject("empty name",
                     &(TI){ .name = "", .nd = 1, .dims = {2}, .raw = TI_B,
                            .raw_len = 8 });

    /* B defined twice: the second is refused and the first is left as it
     * was, data intact. */
    {
        static unsigned char t1[256], t2[256];
        static const float other[2] = {7, 8};
        size_t l1 = ti_encode(&(TI){ .nd = 1, .dims = {2}, .raw = TI_B,
                                     .raw_len = 8 }, t1, sizeof t1);
        size_t l2 = ti_encode(&(TI){ .nd = 1, .dims = {2}, .raw = other,
                                     .raw_len = 8 }, t2, sizeof t2);
        assert(ti_load_tp(t1, l1, t2, l2, 0) == FE_ERR_SHAPE);
        int bi = tensor_idx(&gm_graph, "B");
        assert(bi >= 0 && gm_graph.tensors[bi].is_weight);
        const float *b = (const float *)gm_graph.tensors[bi].tensor->data;
        assert(b[0] == 1 && b[1] == 2);
    }
    printf("PASS test_initializer_malformed_payloads_rejected\n");
}

static void test_initializer_count_overflow_rejected(void) {
    /* Per-dimension bound (2^20): exactly at it passes the dim check and
     * fails on payload size; one past it, zero, negative, and a value that
     * an (int) cast would truncate to 2 are refused as dimensions. */
    ti_expect_reject("dim 2^20, 8-byte payload",
                     &(TI){ .nd = 1, .dims = {1 << 20}, .raw = TI_B,
                            .raw_len = 8 });
    ti_expect_reject("dim 2^20 + 1",
                     &(TI){ .nd = 1, .dims = {(1 << 20) + 1}, .raw = TI_B,
                            .raw_len = 8 });
    ti_expect_reject("dim 0", &(TI){ .nd = 1, .dims = {0}, .raw = TI_B,
                                     .raw_len = 0 });
    ti_expect_reject("dim -1", &(TI){ .nd = 1, .dims = {-1}, .raw = TI_B,
                                      .raw_len = 8 });
    ti_expect_reject("dim 2^32 + 2 (would truncate to 2)",
                     &(TI){ .nd = 1, .dims = {(1LL << 32) + 2}, .raw = TI_B,
                            .raw_len = 8 });
    ti_expect_reject("packed dim 2^32 + 2",
                     &(TI){ .nd = 1, .dims = {(1LL << 32) + 2},
                            .packed_dims = 1, .raw = TI_B, .raw_len = 8 });
    /* Element-count bound (2^28 elements = 1 GiB of float32): exactly at
     * it the byte count (2^30) is computed without overflow and the 8-byte
     * payload is refused; one dim more is refused on the count. */
    ti_expect_reject("numel 2^28 exactly",
                     &(TI){ .nd = 2, .dims = {1 << 14, 1 << 14},
                            .raw = TI_B, .raw_len = 8 });
    ti_expect_reject("numel 2^28 + 2^14",
                     &(TI){ .nd = 2, .dims = {(1 << 14) + 1, 1 << 14},
                            .raw = TI_B, .raw_len = 8 });
    /* A product that overflows int64 if multiplied unchecked (2^120). */
    ti_expect_reject("numel 2^120",
                     &(TI){ .nd = 6, .dims = {1 << 20, 1 << 20, 1 << 20,
                                              1 << 20, 1 << 20, 1 << 20},
                            .raw = TI_B, .raw_len = 8 });
    /* Rank above FERRITE_MAX_DIMS (8), via packed dims. */
    ti_expect_reject("rank 9 packed",
                     &(TI){ .nd = 9, .dims = {1, 1, 1, 1, 1, 1, 1, 1, 2},
                            .packed_dims = 1, .raw = TI_B, .raw_len = 8 });
    printf("PASS test_initializer_count_overflow_rejected\n");
}

/* ---- Protobuf framing (F-02 parser hardening) --------------------------
 *
 * Each case hand-encodes the exact bytes under test. Where a case documents
 * a regression, the comment gives what the importer did before.
 */

static void wr_bytes(const void *p, size_t n) { fwrite(p, 1, n, tmp); }

/* A tag with any field number, including ones a valid encoder never
 * writes (0, >= 2^29, >= 2^32). */
static void wr_tag64(unsigned long long field, int wtype) {
    wr_varint((field << 3) | (unsigned)wtype);
}

static size_t enc_varint(unsigned char *out, unsigned long long v) {
    size_t n = 0;
    while (v >= 0x80) { out[n++] = (unsigned char)(v | 0x80); v >>= 7; }
    out[n++] = (unsigned char)v;
    return n;
}

/* One unknown field of each valid wire type (0, 1, 2, 5), a 10-byte varint
 * value, and the largest legal field number. A conforming parser skips all
 * of them (protobuf forward compatibility). */
static void wr_unknown_fields(void) {
    static const unsigned char eight[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    wr_int(100, 5);                          /* varint                 */
    wr_tag(101, 1); wr_bytes(eight, 8);      /* fixed64                */
    wr_string(102, "xyz");                   /* length-delimited       */
    wr_tag(103, 5); wr_bytes(eight, 4);      /* fixed32                */
    wr_int(104, -1);                         /* 10-byte varint         */
    wr_tag64(FE_PB_MAX_FIELD, 0); wr_varint(7);   /* field 2^29 - 1    */
}

/* The standard B: FLOAT [2] = (1, 2) as raw_data. */
static void wr_valid_b(void) {
    wr_int(1, 2);
    wr_int(2, 1);
    wr_string(8, "B");
    wr_len_delimited(9, (const unsigned char *)TI_B, 8);
}

/* FePbReader primitives in isolation. */
static void test_pb_reader_errors(void) {
    FePbReader r;
    int f = 0, w = 0;
    unsigned char b[32];
    size_t n;

    /* L-3: a varint that ends with its continuation bit set, or that is
     * missing entirely, is an error, not its partial value. */
    static const unsigned char cont[1] = {0x81};
    fe_pb_init(&r, cont, 1);
    assert(fe_pb_varint(&r) == 0 && r.err && r.pos == r.len);
    fe_pb_init(&r, cont, 0);
    assert(fe_pb_varint(&r) == 0 && r.err);
    /* An over-long but valid encoding: the value 1 in 10 bytes. */
    static const unsigned char ten[10] = {0x81, 0x80, 0x80, 0x80, 0x80,
                                          0x80, 0x80, 0x80, 0x80, 0x00};
    fe_pb_init(&r, ten, sizeof ten);
    assert(fe_pb_varint(&r) == 1 && !r.err && r.pos == 10);

    /* L-2: field numbers are range-checked before narrowing. */
    static const unsigned char f0[2] = {0x00, 0x00};       /* field 0 */
    fe_pb_init(&r, f0, sizeof f0);
    assert(!fe_pb_tag(&r, &f, &w) && r.err);
    n = enc_varint(b, (unsigned long long)FE_PB_MAX_FIELD << 3);
    fe_pb_init(&r, b, n);
    assert(fe_pb_tag(&r, &f, &w) && !r.err);
    assert(f == (int)FE_PB_MAX_FIELD && w == 0);
    n = enc_varint(b, (1ULL << 29) << 3);                   /* field 2^29 */
    fe_pb_init(&r, b, n);
    assert(!fe_pb_tag(&r, &f, &w) && r.err);
    /* (2^32 + 9) << 3 | 2: an (int) cast used to make this raw_data. */
    n = enc_varint(b, (((1ULL << 32) + 9) << 3) | 2);
    fe_pb_init(&r, b, n);
    assert(!fe_pb_tag(&r, &f, &w) && r.err);
    /* A truncated tag. */
    fe_pb_init(&r, cont, 1);
    assert(!fe_pb_tag(&r, &f, &w) && r.err);
    /* The end of the buffer is not an error. */
    fe_pb_init(&r, cont, 0);
    assert(!fe_pb_tag(&r, &f, &w) && !r.err);

    /* M-1: wire types 3, 4, 6 and 7 cannot be skipped. */
    static const unsigned char pad[16] = {0};
    for (int wt = 3; wt <= 7; wt++) {
        if (wt == 5) continue;
        fe_pb_init(&r, pad, sizeof pad);
        fe_pb_skip(&r, wt);
        assert(r.err && r.pos == r.len);
    }
    /* Valid wire types skip exactly their field and leave err clear. */
    static const unsigned char v0[3] = {0x96, 0x01, 0xAA};
    fe_pb_init(&r, v0, sizeof v0);
    fe_pb_skip(&r, 0);
    assert(!r.err && r.pos == 2);
    fe_pb_init(&r, pad, 9);
    fe_pb_skip(&r, 1);
    assert(!r.err && r.pos == 8);
    static const unsigned char ld[4] = {0x02, 'a', 'b', 0xAA};
    fe_pb_init(&r, ld, sizeof ld);
    fe_pb_skip(&r, 2);
    assert(!r.err && r.pos == 3);
    fe_pb_init(&r, pad, 5);
    fe_pb_skip(&r, 5);
    assert(!r.err && r.pos == 4);
    /* Truncated fields of valid wire types used to be clamped silently. */
    fe_pb_init(&r, pad, 7);
    fe_pb_skip(&r, 1);
    assert(r.err);
    fe_pb_init(&r, pad, 3);
    fe_pb_skip(&r, 5);
    assert(r.err);
    static const unsigned char ld_short[2] = {0x05, 'a'};
    fe_pb_init(&r, ld_short, sizeof ld_short);
    fe_pb_skip(&r, 2);
    assert(r.err);
    const unsigned char *d;
    size_t dl;
    fe_pb_init(&r, ld_short, sizeof ld_short);
    assert(!fe_pb_bytes(&r, &d, &dl) && r.err);

    /* err is sticky: after it is set, no read makes progress. */
    fe_pb_init(&r, v0, sizeof v0);
    fe_pb_skip(&r, 7);
    assert(r.err && !fe_pb_tag(&r, &f, &w));
    printf("PASS test_pb_reader_errors\n");
}

/* TensorProto framing: unknown fields, wire types, field numbers and
 * truncated varints inside an initializer. */
static void test_initializer_framing(void) {
    static unsigned char tp[512];
    size_t tl;

    /* Forward compatibility: unknown fields of every valid wire type,
     * before and after the real fields, are skipped. */
    begin_tmp(); wr_unknown_fields(); wr_valid_b(); wr_unknown_fields();
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_ok("TensorProto unknown fields", tp, tl);

    /* M-1: an invalid wire type is an error wherever it appears. Before,
     * one placed after a complete B loaded B and dropped everything after
     * it -- here a data_location=EXTERNAL that is then never seen. */
    for (int wt = 3; wt <= 7; wt++) {
        if (wt == 5) continue;
        char label[64];
        begin_tmp(); wr_valid_b(); wr_tag(100, wt);
        tl = tmp_drain(tp, sizeof tp);
        snprintf(label, sizeof label, "TensorProto wire type %d at end", wt);
        tp_expect_reject(label, "B", tp, tl);
    }
    begin_tmp(); wr_valid_b(); wr_tag(100, 7); wr_int(14, 1);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_reject("wire type 7 hiding data_location=EXTERNAL", "B", tp, tl);

    /* L-1: name and raw_data must be length-delimited. These bytes differ
     * from a valid B only in the tag's wire-type bits (0x40 vs 0x42, 0x48
     * vs 0x4A), and both used to load as if they were valid. */
    begin_tmp();
    wr_int(1, 2); wr_int(2, 1);
    wr_tag(8, 0); wr_varint(1); wr_bytes("B", 1);
    wr_len_delimited(9, (const unsigned char *)TI_B, 8);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_reject("name with wire type 0", "B", tp, tl);
    begin_tmp();
    wr_int(1, 2); wr_int(2, 1); wr_string(8, "B");
    wr_tag(9, 0); wr_varint(8); wr_bytes(TI_B, 8);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_reject("raw_data with wire type 0", "B", tp, tl);
    begin_tmp();
    wr_int(1, 2); wr_int(2, 1); wr_string(8, "B");
    wr_tag(9, 5); wr_bytes(TI_B, 4);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_reject("raw_data with wire type 5", "B", tp, tl);
    /* data_location must be a varint; it used to be skipped otherwise. */
    begin_tmp(); wr_valid_b(); wr_len_delimited(14, (const unsigned char *)"\x01", 1);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_reject("data_location with wire type 2", "B", tp, tl);
    /* data_location = DEFAULT (0) is valid and changes nothing. */
    begin_tmp(); wr_valid_b(); wr_int(14, 0);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_ok("data_location DEFAULT", tp, tl);

    /* L-2: field numbers. */
    begin_tmp(); wr_valid_b(); wr_bytes("\x00\x00", 2);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_reject("field number 0", "B", tp, tl);
    begin_tmp(); wr_valid_b(); wr_tag64(1ULL << 29, 0); wr_varint(0);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_reject("field number 2^29", "B", tp, tl);
    /* The only payload sits on field 2^32 + 9; an (int) cast used to make
     * it field 9 (raw_data) and load B from it. */
    begin_tmp();
    wr_int(1, 2); wr_int(2, 1); wr_string(8, "B");
    wr_tag64((1ULL << 32) + 9, 2); wr_varint(8); wr_bytes(TI_B, 8);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_reject("field number 2^32 + 9 (truncates to raw_data)", "B",
                     tp, tl);

    /* L-3: truncated varints at the end of the TensorProto. Before, the
     * partial value was used: 0x10 0x81 loaded B as FLOAT and 0x08 0x82
     * gave it dims [2]. */
    begin_tmp();
    wr_int(1, 2); wr_string(8, "B");
    wr_len_delimited(9, (const unsigned char *)TI_B, 8);
    wr_bytes("\x10\x81", 2);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_reject("truncated data_type varint", "B", tp, tl);
    begin_tmp();
    wr_int(2, 1); wr_string(8, "B");
    wr_len_delimited(9, (const unsigned char *)TI_B, 8);
    wr_bytes("\x08\x82", 2);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_reject("truncated dims varint", "B", tp, tl);
    begin_tmp();
    wr_len_delimited(1, (const unsigned char *)"\x02\x82", 2);  /* packed */
    wr_int(2, 1); wr_string(8, "B");
    wr_len_delimited(9, (const unsigned char *)TI_B, 8);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_reject("truncated packed dims varint", "B", tp, tl);
    /* Over-long but valid: data_type = 1 in 10 bytes is accepted. */
    begin_tmp();
    wr_int(1, 2);
    wr_tag(2, 0);
    wr_bytes("\x81\x80\x80\x80\x80\x80\x80\x80\x80\x00", 10);
    wr_string(8, "B");
    wr_len_delimited(9, (const unsigned char *)TI_B, 8);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_ok("10-byte data_type varint", tp, tl);
    /* More than 10 bytes is refused. */
    begin_tmp();
    wr_int(1, 2);
    wr_tag(2, 0);
    wr_bytes("\x81\x80\x80\x80\x80\x80\x80\x80\x80\x80\x00", 11);
    wr_string(8, "B");
    wr_len_delimited(9, (const unsigned char *)TI_B, 8);
    tl = tmp_drain(tp, sizeof tp);
    tp_expect_reject("11-byte data_type varint", "B", tp, tl);
    printf("PASS test_initializer_framing\n");
}

static void tl_expect(const char *label, const TL *o, FeStatus want) {
    FeStatus s = ti_load_ex(o);
    if (s != want)
        fprintf(stderr, "FAIL %s: expected status %d, got %d\n",
                label, want, s);
    assert(s == want);
}

/* GraphProto, ModelProto, NodeProto, AttributeProto and ValueInfoProto
 * framing. B is valid throughout; only the spliced bytes vary. */
static void test_graph_framing(void) {
    static unsigned char tp[256], u32[256], uf[256], tail[1024], nb[256];
    static const int32_t i32[2] = {1, 2};
    size_t tl  = ti_encode(&(TI){ .nd = 1, .dims = {2}, .raw = TI_B,
                                  .raw_len = 8 }, tp, sizeof tp);
    size_t u32l = ti_encode(&(TI){ .name = "U", .type = 6, .nd = 1,
                                   .dims = {2}, .raw = i32, .raw_len = 8 },
                            u32, sizeof u32);
    size_t ufl = ti_encode(&(TI){ .name = "U", .nd = 1, .dims = {2},
                                  .raw = TI_B, .raw_len = 8 }, uf, sizeof uf);
    GNode relu = { .name = "relu", .op = "Relu", .in = {"Y"}, .n_in = 1,
                   .out = "Z" };
    size_t nl = gm_node(&relu, nb, sizeof nb);
    size_t gtl;
    TL o;

    /* Forward compatibility at GraphProto and ModelProto level. */
    begin_tmp(); wr_unknown_fields(); gtl = tmp_drain(tail, sizeof tail);
    o = (TL){ .tp = tp, .tl = tl, .graph_tail = tail, .gtl = gtl };
    tl_expect("GraphProto unknown fields", &o, FE_OK);
    assert(gm_graph.n_nodes == 1);
    o = (TL){ .tp = tp, .tl = tl, .model_tail = tail, .mtl = gtl };
    tl_expect("ModelProto unknown fields", &o, FE_OK);

    /* M-1, a node after an invalid wire type. Control: the same node
     * without it loads. It reads the declared output Y, so it is dead and
     * pruned (its Z used to be returned in place of Y); the same splice
     * with an unsupported op is refused, which shows the node was read.
     * Before, the invalid tag ended the GraphProto silently and the load
     * returned FE_OK with one node. */
    begin_tmp(); wr_len_delimited(1, nb, nl); gtl = tmp_drain(tail, sizeof tail);
    o = (TL){ .tp = tp, .tl = tl, .graph_tail = tail, .gtl = gtl };
    tl_expect("control: second node", &o, FE_OK);
    assert(gm_graph.n_nodes == 1);
    {
        static unsigned char bad[256];
        GNode nope = relu;
        nope.op = "Nope";
        size_t bl = gm_node(&nope, bad, sizeof bad);
        begin_tmp(); wr_len_delimited(1, bad, bl);
        gtl = tmp_drain(tail, sizeof tail);
        o = (TL){ .tp = tp, .tl = tl, .graph_tail = tail, .gtl = gtl };
        tl_expect("control: second node is parsed", &o, FE_ERR_SHAPE);
    }
    for (int wt = 3; wt <= 7; wt++) {
        if (wt == 5) continue;
        char label[64];
        begin_tmp(); wr_tag(100, wt); wr_len_delimited(1, nb, nl);
        gtl = tmp_drain(tail, sizeof tail);
        o = (TL){ .tp = tp, .tl = tl, .graph_tail = tail, .gtl = gtl };
        snprintf(label, sizeof label, "GraphProto wire type %d before node",
                 wt);
        tl_expect(label, &o, FE_ERR_SHAPE);
    }

    /* M-1, an initializer after an invalid wire type. Controls: an INT32
     * U is refused when it is reached; a FLOAT U loads. Before, the
     * invalid tag hid U and the load returned FE_OK either way. */
    begin_tmp(); wr_len_delimited(5, u32, u32l); gtl = tmp_drain(tail, sizeof tail);
    o = (TL){ .tp = tp, .tl = tl, .graph_tail = tail, .gtl = gtl };
    tl_expect("control: INT32 initializer U", &o, FE_ERR_SHAPE);
    begin_tmp(); wr_tag(100, 7); wr_len_delimited(5, u32, u32l);
    gtl = tmp_drain(tail, sizeof tail);
    o = (TL){ .tp = tp, .tl = tl, .graph_tail = tail, .gtl = gtl };
    tl_expect("wire type 7 before INT32 initializer U", &o, FE_ERR_SHAPE);
    begin_tmp(); wr_len_delimited(5, uf, ufl); gtl = tmp_drain(tail, sizeof tail);
    o = (TL){ .tp = tp, .tl = tl, .graph_tail = tail, .gtl = gtl };
    tl_expect("control: FLOAT initializer U", &o, FE_OK);
    begin_tmp(); wr_tag(100, 7); wr_len_delimited(5, uf, ufl);
    gtl = tmp_drain(tail, sizeof tail);
    o = (TL){ .tp = tp, .tl = tl, .graph_tail = tail, .gtl = gtl };
    tl_expect("wire type 7 before FLOAT initializer U", &o, FE_ERR_SHAPE);

    /* A truncated unknown field at the end of the GraphProto (declared
     * length 50, 2 bytes present) used to be clamped silently. */
    begin_tmp(); wr_tag(100, 2); wr_varint(50); wr_bytes("ab", 2);
    gtl = tmp_drain(tail, sizeof tail);
    o = (TL){ .tp = tp, .tl = tl, .graph_tail = tail, .gtl = gtl };
    tl_expect("truncated unknown GraphProto field", &o, FE_ERR_SHAPE);
    /* A varint ending with its continuation bit set, at GraphProto end. */
    begin_tmp(); wr_tag(100, 0); wr_bytes("\x80", 1);
    gtl = tmp_drain(tail, sizeof tail);
    o = (TL){ .tp = tp, .tl = tl, .graph_tail = tail, .gtl = gtl };
    tl_expect("truncated varint at GraphProto end", &o, FE_ERR_SHAPE);

    /* ModelProto: invalid wire type after the graph. */
    begin_tmp(); wr_tag(100, 6); gtl = tmp_drain(tail, sizeof tail);
    o = (TL){ .tp = tp, .tl = tl, .model_tail = tail, .mtl = gtl };
    tl_expect("ModelProto wire type 6", &o, FE_ERR_SHAPE);

    /* L-1: GraphProto.initializer, GraphProto.node and ModelProto.graph
     * with wire type 0. The initializer case is byte-for-byte a valid B
     * except for the tag (0x28 vs 0x2A), and used to load. Control: the
     * same B appended with the right wire type loads. */
    begin_tmp(); wr_len_delimited(5, tp, tl); gtl = tmp_drain(tail, sizeof tail);
    o = (TL){ .graph_tail = tail, .gtl = gtl };
    tl_expect("control: B as a late initializer", &o, FE_OK);
    begin_tmp(); wr_tag(5, 0); wr_varint(tl); wr_bytes(tp, tl);
    gtl = tmp_drain(tail, sizeof tail);
    o = (TL){ .graph_tail = tail, .gtl = gtl };
    tl_expect("GraphProto.initializer with wire type 0", &o, FE_ERR_SHAPE);
    begin_tmp(); wr_tag(1, 0); wr_varint(nl); wr_bytes(nb, nl);
    gtl = tmp_drain(tail, sizeof tail);
    o = (TL){ .tp = tp, .tl = tl, .graph_tail = tail, .gtl = gtl };
    tl_expect("GraphProto.node with wire type 0", &o, FE_ERR_SHAPE);
    o = (TL){ .tp = tp, .tl = tl, .graph_wtype0 = 1 };
    tl_expect("ModelProto.graph with wire type 0", &o, FE_ERR_SHAPE);

    /* Nested messages: an invalid wire type inside the NodeProto, inside
     * an AttributeProto, and inside a ValueInfoProto. Controls: the same
     * position holding a valid unknown field loads. */
    static unsigned char attr[64], ntail[128];
    size_t al, ntl;
    begin_tmp(); wr_int(100, 1); ntl = tmp_drain(ntail, sizeof ntail);
    o = (TL){ .tp = tp, .tl = tl, .node_tail = ntail, .ntl = ntl };
    tl_expect("control: NodeProto unknown field", &o, FE_OK);
    begin_tmp(); wr_tag(100, 7); ntl = tmp_drain(ntail, sizeof ntail);
    o = (TL){ .tp = tp, .tl = tl, .node_tail = ntail, .ntl = ntl };
    tl_expect("NodeProto wire type 7", &o, FE_ERR_SHAPE);

    begin_tmp(); wr_string(1, "doc"); wr_int(100, 1);
    al = tmp_drain(attr, sizeof attr);
    begin_tmp(); wr_len_delimited(5, attr, al); ntl = tmp_drain(ntail, sizeof ntail);
    o = (TL){ .tp = tp, .tl = tl, .node_tail = ntail, .ntl = ntl };
    tl_expect("control: AttributeProto unknown field", &o, FE_OK);
    begin_tmp(); wr_string(1, "doc"); wr_tag(100, 7);
    al = tmp_drain(attr, sizeof attr);
    begin_tmp(); wr_len_delimited(5, attr, al); ntl = tmp_drain(ntail, sizeof ntail);
    o = (TL){ .tp = tp, .tl = tl, .node_tail = ntail, .ntl = ntl };
    tl_expect("AttributeProto wire type 7", &o, FE_ERR_SHAPE);

    begin_tmp(); wr_int(100, 1); ntl = tmp_drain(ntail, sizeof ntail);
    o = (TL){ .tp = tp, .tl = tl, .x_tail = ntail, .xtl = ntl };
    tl_expect("control: ValueInfoProto unknown field", &o, FE_OK);
    begin_tmp(); wr_tag(100, 7); ntl = tmp_drain(ntail, sizeof ntail);
    o = (TL){ .tp = tp, .tl = tl, .x_tail = ntail, .xtl = ntl };
    tl_expect("ValueInfoProto wire type 7", &o, FE_ERR_SHAPE);
    printf("PASS test_graph_framing\n");
}

/* L-4: a refused initializer leaves nothing in the weight arena, even when
 * the refusal comes from the arena or the registry. */
static void test_initializer_arena_failure(void) {
    static float zeros[1000];
    static unsigned char tp[4200];
    TL o;

    /* The FeTensor header (~100 bytes) fits in 512 bytes, the 4000-byte
     * data does not. The header used to stay allocated. */
    size_t tl = ti_encode(&(TI){ .nd = 1, .dims = {1000}, .raw = zeros,
                                 .raw_len = sizeof zeros }, tp, sizeof tp);
    o = (TL){ .tp = tp, .tl = tl, .arena = 512 };
    tl_expect("B [1000] in a 512-byte arena", &o, FE_ERR_NOMEM);
    assert(ti_arena_used == 0);
    assert(tensor_idx(&gm_graph, "B") < 0);
    /* Control: the same arena holds a [2] B. */
    tl = ti_encode(&(TI){ .nd = 1, .dims = {2}, .raw = TI_B, .raw_len = 8 },
                   tp, sizeof tp);
    o = (TL){ .tp = tp, .tl = tl, .arena = 512 };
    tl_expect("B [2] in a 512-byte arena", &o, FE_OK);
    assert(ti_arena_used > 0);

    /* Registry full when the initializer arrives: FE_MAX_TENSORS
     * value_info names, then a new initializer name. The registry used to
     * be found full only after the tensor was allocated and filled. */
    const int N = FE_MAX_TENSORS;
    size_t cap = (size_t)N * 64 + 512;
    unsigned char *graph = malloc(cap), *model = malloc(cap + 64);
    unsigned char vi[128], init[128];
    assert(graph && model);
    /* build_value_info uses the shared tmp stream itself, so the GraphProto
     * is assembled by hand: tag, length, bytes per field. */
    size_t gl = 0;
    int s1[] = {1};
    for (int i = 0; i < N; i++) {
        char name[24];
        snprintf(name, sizeof name, "t_%d", i);
        size_t vl = build_value_info(name, s1, 1, vi, sizeof vi);
        gl += enc_varint(graph + gl, (13u << 3) | 2);   /* value_info */
        gl += enc_varint(graph + gl, vl);
        memcpy(graph + gl, vi, vl);
        gl += vl;
    }
    const int d2[] = {2};
    size_t il = build_initializer("W", 1, d2, 1, NULL, 0,
                                  (const unsigned char *)TI_B, 8,
                                  init, sizeof init);
    gl += enc_varint(graph + gl, (5u << 3) | 2);        /* initializer */
    gl += enc_varint(graph + gl, il);
    memcpy(graph + gl, init, il);
    gl += il;
    assert(gl <= cap);
    begin_tmp();
    wr_len_delimited(7, graph, gl);
    size_t ml = tmp_drain(model, cap + 64);
    FILE *f = fopen("tests/init_registry.onnx", "wb");
    assert(f);
    fwrite(model, 1, ml, f);
    fclose(f);
    FeArena wa;
    fe_arena_init(&wa, weight_buf, WEIGHT_BUF_SIZE);
    FeStatus s = fe_onnx_load(&gm_graph, &wa, "tests/init_registry.onnx");
    remove("tests/init_registry.onnx");
    assert(s == FE_ERR_NOMEM);
    assert(gm_graph.n_tensors == N);
    assert(fe_arena_used(&wa) == 0);
    free(graph);
    free(model);
    printf("PASS test_initializer_arena_failure\n");
}

/* ---- AttributeProto encodings (N-1 ints, N-2 f) ------------------------
 *
 * Each case loads a one-node model op(X) -> Y whose AttributeProto bytes are
 * hand-encoded, then checks the decoded values on the node -- not just that
 * the load returned FE_OK.
 */

/* Load op(X) -> Y. attrs holds complete NodeProto.attribute fields (tag 5,
 * length, AttributeProto), spliced into the node verbatim. */
static FeStatus at_load(const char *op, const unsigned char *attrs, size_t al,
                        const GDecl *x, const GDecl *y) {
    static unsigned char node[1024], xb[256], yb[256], graph[2048], model[2048];
    size_t xl = gm_decl(x, xb, sizeof xb);
    size_t yl = gm_decl(y, yb, sizeof yb);
    begin_tmp();
    wr_string(1, "X");
    wr_string(2, "Y");
    wr_string(3, "n");
    wr_string(4, op);
    if (al) wr_bytes(attrs, al);
    size_t nl = tmp_drain(node, sizeof node);
    begin_tmp();
    wr_len_delimited(1, node, nl);
    wr_len_delimited(11, xb, xl);
    wr_len_delimited(12, yb, yl);
    size_t gl = tmp_drain(graph, sizeof graph);
    begin_tmp();
    wr_int(1, 8);
    wr_len_delimited(7, graph, gl);
    size_t ml = tmp_drain(model, sizeof model);
    FILE *f = fopen("tests/attr_case.onnx", "wb");
    assert(f);
    fwrite(model, 1, ml, f);
    fclose(f);
    FeArena wa;
    fe_arena_init(&wa, weight_buf, WEIGHT_BUF_SIZE);
    FeStatus s = fe_onnx_load(&gm_graph, &wa, "tests/attr_case.onnx");
    remove("tests/attr_case.onnx");
    return s;
}

/* An INTS AttributeProto. mode 0: one varint field per value (unpacked);
 * 1: one packed run; 2: one packed run per value; 3: value 0 packed, the
 * rest unpacked. Protobuf requires a parser to accept all four. */
static size_t at_ints(const char *name, const long long *v, int n, int mode,
                      unsigned char *out, size_t cap) {
    unsigned char run[128];
    size_t rl = 0;
    for (int k = 0; k < n; k++)
        rl += enc_varint(run + rl, (unsigned long long)v[k]);
    begin_tmp();
    wr_string(1, name);
    for (int k = 0; k < n; k++) {
        unsigned char one[16];
        size_t ol = enc_varint(one, (unsigned long long)v[k]);
        if (mode == 1) { if (k == 0) wr_len_delimited(8, run, rl); }
        else if (mode == 2 || (mode == 3 && k == 0)) wr_len_delimited(8, one, ol);
        else wr_int(8, v[k]);
    }
    wr_int(20, 7);                                  /* type = INTS */
    return tmp_drain(out, cap);
}

/* Wrap AttributeProto bytes as a NodeProto.attribute field, appended at
 * *len in buf. */
static void at_append(unsigned char *buf, size_t *len, size_t cap,
                      const unsigned char *attr, size_t al) {
    unsigned char hdr[16];
    size_t hl = enc_varint(hdr, (5u << 3) | 2);
    hl += enc_varint(hdr + hl, al);
    assert(*len + hl + al <= cap);
    memcpy(buf + *len, hdr, hl);
    memcpy(buf + *len + hl, attr, al);
    *len += hl + al;
}

static const GDecl AT_X4 = { "X", 4, {1, 1, 64, 64} };
static const GDecl AT_Y4 = { "Y", 4, {-1, -1, -1, -1} };   /* inferred */

/* MaxPool with the given kernel_shape attribute bytes (and optional strides
 * bytes). Returns the status; on success checks kernel, stride and the
 * inferred output shape, which depends on both. */
static void at_pool_expect(const char *label,
                           const unsigned char *ks, size_t kl,
                           const unsigned char *st, size_t sl,
                           FeStatus want, int kh, int kw, int sh, int sw) {
    unsigned char attrs[512];
    size_t al = 0;
    at_append(attrs, &al, sizeof attrs, ks, kl);
    if (st) at_append(attrs, &al, sizeof attrs, st, sl);
    FeStatus s = at_load("MaxPool", attrs, al, &AT_X4, &AT_Y4);
    if (s != want)
        fprintf(stderr, "FAIL %s: expected status %d, got %d\n", label, want, s);
    assert(s == want);
    if (want != FE_OK) {
        assert(gm_graph.n_nodes == 0);         /* refused at the node */
        return;
    }
    assert(gm_graph.n_nodes == 1 && gm_graph.nodes[0].op == FE_OP_MAXPOOL);
    const FeNode *n = &gm_graph.nodes[0];
    if (n->attrs.pool.kh != kh || n->attrs.pool.kw != kw ||
        n->attrs.pool.sh != sh || n->attrs.pool.sw != sw)
        fprintf(stderr, "FAIL %s: kernel %dx%d stride %dx%d\n", label,
                n->attrs.pool.kh, n->attrs.pool.kw,
                n->attrs.pool.sh, n->attrs.pool.sw);
    assert(n->attrs.pool.kh == kh && n->attrs.pool.kw == kw);
    assert(n->attrs.pool.sh == sh && n->attrs.pool.sw == sw);
    /* Shape inference used the decoded kernel and stride. */
    const FeTensorEntry *y = &gm_graph.tensors[n->outputs[0]];
    assert(y->ndim == 4);
    assert(y->shape[2] == (64 - kh) / sh + 1);
    assert(y->shape[3] == (64 - kw) / sw + 1);
}

static void test_attr_ints_encodings(void) {
    static unsigned char ks[256], st[256];
    size_t kl, sl;
    const long long k16[2] = {16, 16}, k245[2] = {24, 5};
    const long long k22[2] = {2, 2}, k88[2] = {8, 8};

    /* Controls: unpacked, the encoding Ferrite always read. */
    kl = at_ints("kernel_shape", k16, 2, 0, ks, sizeof ks);
    at_pool_expect("kernel_shape [16,16] unpacked", ks, kl, NULL, 0,
                   FE_OK, 16, 16, 1, 1);
    kl = at_ints("kernel_shape", k245, 2, 0, ks, sizeof ks);
    at_pool_expect("kernel_shape [24,5] unpacked", ks, kl, NULL, 0,
                   FE_OK, 24, 5, 1, 1);

    /* N-1: the same values packed. These loaded as a 2x2 kernel (the run's
     * length byte read as a value), or were refused, before. */
    kl = at_ints("kernel_shape", k16, 2, 1, ks, sizeof ks);
    at_pool_expect("kernel_shape [16,16] packed", ks, kl, NULL, 0,
                   FE_OK, 16, 16, 1, 1);
    kl = at_ints("kernel_shape", k245, 2, 1, ks, sizeof ks);
    at_pool_expect("kernel_shape [24,5] packed", ks, kl, NULL, 0,
                   FE_OK, 24, 5, 1, 1);
    kl = at_ints("kernel_shape", k22, 2, 1, ks, sizeof ks);
    at_pool_expect("kernel_shape [2,2] packed", ks, kl, NULL, 0,
                   FE_OK, 2, 2, 1, 1);
    kl = at_ints("kernel_shape", k88, 2, 1, ks, sizeof ks);
    at_pool_expect("kernel_shape [8,8] packed", ks, kl, NULL, 0,
                   FE_OK, 8, 8, 1, 1);
    /* Several packed runs, and packed mixed with unpacked, concatenate. */
    kl = at_ints("kernel_shape", k245, 2, 2, ks, sizeof ks);
    at_pool_expect("kernel_shape [24],[5] two packed runs", ks, kl, NULL, 0,
                   FE_OK, 24, 5, 1, 1);
    kl = at_ints("kernel_shape", k245, 2, 3, ks, sizeof ks);
    at_pool_expect("kernel_shape [24] packed + 5 unpacked", ks, kl, NULL, 0,
                   FE_OK, 24, 5, 1, 1);
    /* Multi-byte varints inside a packed run: strides [130, 2]. */
    const long long s130[2] = {130, 2};
    kl = at_ints("kernel_shape", k16, 2, 1, ks, sizeof ks);
    sl = at_ints("strides", s130, 2, 1, st, sizeof st);
    at_pool_expect("strides [130,2] packed", ks, kl, st, sl,
                   FE_OK, 16, 16, 130, 2);

    /* Malformed packed runs are refused. A varint cut off by the end of
     * the run (0x10 0x90): */
    begin_tmp();
    wr_string(1, "kernel_shape");
    wr_len_delimited(8, (const unsigned char *)"\x10\x90", 2);
    kl = tmp_drain(ks, sizeof ks);
    at_pool_expect("packed run ends mid-varint", ks, kl, NULL, 0,
                   FE_ERR_SHAPE, 0, 0, 0, 0);
    /* A run whose length passes the end of the attribute: */
    begin_tmp();
    wr_string(1, "kernel_shape");
    wr_tag(8, 2); wr_varint(10); wr_bytes("\x10\x10", 2);
    kl = tmp_drain(ks, sizeof ks);
    at_pool_expect("packed run longer than the attribute", ks, kl, NULL, 0,
                   FE_ERR_SHAPE, 0, 0, 0, 0);
    /* Wire types other than 0 and 2: */
    begin_tmp();
    wr_string(1, "kernel_shape");
    wr_tag(8, 5); wr_bytes("\x10\x00\x00\x00", 4);
    kl = tmp_drain(ks, sizeof ks);
    at_pool_expect("ints with wire type 5", ks, kl, NULL, 0,
                   FE_ERR_SHAPE, 0, 0, 0, 0);
    begin_tmp();
    wr_string(1, "kernel_shape");
    wr_tag(8, 1); wr_bytes("\x10\x00\x00\x00\x00\x00\x00\x00", 8);
    kl = tmp_drain(ks, sizeof ks);
    at_pool_expect("ints with wire type 1", ks, kl, NULL, 0,
                   FE_ERR_SHAPE, 0, 0, 0, 0);

    /* Values that cannot be stored exactly. More than FE_ATTR_MAX_INTS (8)
     * values used to be cut to 8, and an int64 outside the int range was
     * narrowed: unpacked 2^32 + 16 loaded as 16. Both are refused for an
     * attribute Ferrite uses... */
    const long long nine[9] = {16, 16, 1, 1, 1, 1, 1, 1, 1};
    const long long wide[2] = {(1LL << 32) + 16, 16};
    kl = at_ints("kernel_shape", nine, 9, 0, ks, sizeof ks);
    at_pool_expect("kernel_shape with 9 values, unpacked", ks, kl, NULL, 0,
                   FE_ERR_SHAPE, 0, 0, 0, 0);
    kl = at_ints("kernel_shape", nine, 9, 1, ks, sizeof ks);
    at_pool_expect("kernel_shape with 9 values, packed", ks, kl, NULL, 0,
                   FE_ERR_SHAPE, 0, 0, 0, 0);
    kl = at_ints("kernel_shape", wide, 2, 0, ks, sizeof ks);
    at_pool_expect("kernel_shape 2^32 + 16, unpacked", ks, kl, NULL, 0,
                   FE_ERR_SHAPE, 0, 0, 0, 0);
    kl = at_ints("kernel_shape", wide, 2, 1, ks, sizeof ks);
    at_pool_expect("kernel_shape 2^32 + 16, packed", ks, kl, NULL, 0,
                   FE_ERR_SHAPE, 0, 0, 0, 0);
    /* ...but an attribute Ferrite ignores is left alone, as before. */
    kl = at_ints("kernel_shape", k16, 2, 1, ks, sizeof ks);
    sl = at_ints("unused_ints", nine, 9, 1, st, sizeof st);
    at_pool_expect("ignored attribute with 9 values", ks, kl, st, sl,
                   FE_OK, 16, 16, 1, 1);
    printf("PASS test_attr_ints_encodings\n");
}

/* LeakyRelu(X [1,2]) with the given attribute bytes (al == 0: no alpha).
 * On success checks the decoded slope and runs X = (-4, 2), so the result
 * depends on the value actually used. */
static void at_leaky_expect(const char *label, const unsigned char *attr,
                            size_t al, FeStatus want, float slope) {
    static const GDecl x = { "X", 2, {1, 2} }, y = { "Y", 2, {1, 2} };
    unsigned char attrs[256];
    size_t nl = 0;
    if (al) at_append(attrs, &nl, sizeof attrs, attr, al);
    FeStatus s = at_load("LeakyRelu", attrs, nl, &x, &y);
    if (s != want)
        fprintf(stderr, "FAIL %s: expected status %d, got %d\n", label, want, s);
    assert(s == want);
    if (want != FE_OK) {
        assert(gm_graph.n_nodes == 0);
        return;
    }
    assert(gm_graph.n_nodes == 1 && gm_graph.nodes[0].op == FE_OP_LEAKY_RELU);
    float got = gm_graph.nodes[0].attrs.leaky_relu.negative_slope;
    if (got != slope)
        fprintf(stderr, "FAIL %s: slope %g, expected %g\n", label,
                (double)got, (double)slope);
    assert(got == slope);

    FeRuntime rt;
    assert(fe_runtime_init(&rt, &gm_graph, weight_buf, WEIGHT_BUF_SIZE,
                           gm_act_buf, sizeof gm_act_buf) == FE_OK);
    int sh[2] = {1, 2};
    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 2, sh);
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, sh);
    assert(in && out);
    ((float *)in->data)[0] = -4.0f;
    ((float *)in->data)[1] = 2.0f;
    assert(fe_runtime_run(&rt, in, out) == FE_OK);
    const float *yv = (const float *)out->data;
    assert(yv[0] == -4.0f * slope && yv[1] == 2.0f);
    fe_tensor_free(in);
    fe_tensor_free(out);
}

static void test_attr_float_encodings(void) {
    static unsigned char a[128];
    size_t al;
    const float q = 0.25f;

    /* Valid fixed32 alpha: decoded exactly and used. */
    begin_tmp();
    wr_string(1, "alpha"); wr_float(2, q); wr_int(20, 1);   /* type FLOAT */
    al = tmp_drain(a, sizeof a);
    at_leaky_expect("alpha 0.25 fixed32", a, al, FE_OK, 0.25f);
    /* Genuinely absent alpha: the ONNX default, 0.01. */
    at_leaky_expect("alpha absent", NULL, 0, FE_OK, 0.01f);

    /* N-2: each of these used to load with the default 0.01, silently
     * replacing the file's alpha. A fixed32 cut to 2 bytes: */
    begin_tmp();
    wr_string(1, "alpha"); wr_tag(2, 5); wr_bytes(&q, 2);
    al = tmp_drain(a, sizeof a);
    at_leaky_expect("alpha truncated to 2 bytes", a, al, FE_ERR_SHAPE, 0);
    /* Wrong wire types: varint, 64-bit, length-delimited. The varint case
     * is followed by the type field so exactly 4 bytes follow the tag: a
     * reader that ignored the wire type would read them as a float and
     * load, so only the wire-type check refuses this one. */
    begin_tmp();
    wr_string(1, "alpha"); wr_int(2, 7); wr_int(20, 1);
    al = tmp_drain(a, sizeof a);
    at_leaky_expect("alpha with wire type 0", a, al, FE_ERR_SHAPE, 0);
    begin_tmp();
    wr_string(1, "alpha"); wr_tag(2, 1); wr_bytes("\0\0\0\0\0\0\xD0\x3F", 8);
    al = tmp_drain(a, sizeof a);
    at_leaky_expect("alpha with wire type 1", a, al, FE_ERR_SHAPE, 0);
    begin_tmp();
    wr_string(1, "alpha"); wr_len_delimited(2, (const unsigned char *)&q, 4);
    al = tmp_drain(a, sizeof a);
    at_leaky_expect("alpha with wire type 2", a, al, FE_ERR_SHAPE, 0);
    printf("PASS test_attr_float_encodings\n");
}

/* Gelu(X [1,2]) with the given attribute bytes (al == 0: none). On success
 * checks which kernel the importer chose and runs X = (-2, 2): the exact
 * and tanh forms differ by ~1e-4 at -2, so the value pins the kernel. */
static void at_gelu_expect(const char *label, const unsigned char *attr,
                           size_t al, FeStatus want, FeOpType op) {
    static const GDecl x = { "X", 2, {1, 2} }, y = { "Y", 2, {1, 2} };
    unsigned char attrs[256];
    size_t nl = 0;
    if (al) at_append(attrs, &nl, sizeof attrs, attr, al);
    FeStatus s = at_load("Gelu", attrs, nl, &x, &y);
    if (s != want)
        fprintf(stderr, "FAIL %s: expected status %d, got %d\n", label, want, s);
    assert(s == want);
    if (want != FE_OK) {
        assert(gm_graph.n_nodes == 0);
        return;
    }
    assert(gm_graph.n_nodes == 1);
    if (gm_graph.nodes[0].op != op)
        fprintf(stderr, "FAIL %s: op %d, expected %d\n", label,
                (int)gm_graph.nodes[0].op, (int)op);
    assert(gm_graph.nodes[0].op == op);

    FeRuntime rt;
    assert(fe_runtime_init(&rt, &gm_graph, weight_buf, WEIGHT_BUF_SIZE,
                           gm_act_buf, sizeof gm_act_buf) == FE_OK);
    int sh[2] = {1, 2};
    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 2, sh);
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, sh);
    assert(in && out);
    ((float *)in->data)[0] = -2.0f;
    ((float *)in->data)[1] = 2.0f;
    assert(fe_runtime_run(&rt, in, out) == FE_OK);
    const float *yv = (const float *)out->data;
    /* exact: -0.04550026, 1.95449974; tanh: -0.04540230, 1.95459770 */
    const float want0 = op == FE_OP_GELU_ERF ? -0.04550026f : -0.04540230f;
    const float want1 = op == FE_OP_GELU_ERF ?  1.95449974f :  1.95459770f;
    assert(fabsf(yv[0] - want0) < 2e-6f && fabsf(yv[1] - want1) < 2e-6f);
    fe_tensor_free(in);
    fe_tensor_free(out);
}

static void test_gelu_approximate(void) {
    static unsigned char a[128];
    size_t al;

    /* Absent: the ONNX default is "none", the exact erf form. */
    at_gelu_expect("approximate absent", NULL, 0, FE_OK, FE_OP_GELU_ERF);

    begin_tmp();
    wr_string(1, "approximate"); wr_string(4, "none"); wr_int(20, 3);
    al = tmp_drain(a, sizeof a);
    at_gelu_expect("approximate=none", a, al, FE_OK, FE_OP_GELU_ERF);

    begin_tmp();
    wr_string(1, "approximate"); wr_string(4, "tanh"); wr_int(20, 3);
    al = tmp_drain(a, sizeof a);
    at_gelu_expect("approximate=tanh", a, al, FE_OK, FE_OP_GELU);

    /* Anything else is refused, never mapped to a guess. */
    begin_tmp();
    wr_string(1, "approximate"); wr_string(4, "fast"); wr_int(20, 3);
    al = tmp_drain(a, sizeof a);
    at_gelu_expect("approximate=fast", a, al, FE_ERR_SHAPE, FE_OP_GELU);

    begin_tmp();
    wr_string(1, "approximate");
    wr_string(4, "tanh-but-much-longer-than-sixteen"); wr_int(20, 3);
    al = tmp_drain(a, sizeof a);
    at_gelu_expect("approximate over-long", a, al, FE_ERR_SHAPE, FE_OP_GELU);

    begin_tmp();
    wr_string(1, "approximate"); wr_int(3, 1); wr_int(20, 2);  /* an INT */
    al = tmp_drain(a, sizeof a);
    at_gelu_expect("approximate as int", a, al, FE_ERR_SHAPE, FE_OP_GELU);

    /* s with the wrong wire type is a malformed attribute. */
    begin_tmp();
    wr_string(1, "approximate"); wr_int(4, 7);
    al = tmp_drain(a, sizeof a);
    at_gelu_expect("approximate s as varint", a, al, FE_ERR_SHAPE, FE_OP_GELU);
    printf("PASS test_gelu_approximate\n");
}

/* ================================================================ */
/* D1: ValueInfoProto Dimension.dim_value range and framing         */
/* ================================================================ */
/*
 * dim_value is an int64. parse_value_info used to cast it straight to int:
 * 2^32 + 3 loaded as a static 3 (a wrong model that planned and ran), 2^32
 * as a symbolic 0, a truncated varint as 0, and a dim_value with the wrong
 * wire type was read as a varint anyway. Malformed nested shape messages
 * were dropped without a word. Every case here goes through fe_onnx_load
 * only -- no planner, no FEMD -- so a refusal is the importer's own.
 *
 * Model: X -> Relu -> H -> Relu -> Y, with X declared as graph input
 * (field 11), H as value_info (13), Y as graph output (12), each [2,3].
 * The initializer variant replaces the second Relu by Add(H, B) with
 * B [2,3] a FLOAT initializer, optionally also declared (field 11 or 13).
 *
 * Values are written as long long and encoded through wr_int, whose
 * (unsigned long long) conversion is well defined; no test value relies on
 * an implementation-defined narrowing.
 */

typedef struct { const unsigned char *b; size_t n; } D1Raw;
enum { D1_VAL = 0, D1_PARAM, D1_EMPTY, D1_RAW };
typedef struct { int kind; long long v; D1Raw raw; } D1Dim;

typedef struct {
    const char *name;
    int   ndim;
    D1Dim dims[FERRITE_MAX_DIMS];
    int   no_shape;              /* TypeProto.Tensor with no shape field */
    int   name_last;             /* write name after type */
    D1Raw raw_shape;             /* replaces the encoded TensorShapeProto */
    D1Raw raw_tensor;            /* replaces the encoded TypeProto.Tensor  */
    D1Raw raw_type;              /* replaces the encoded TypeProto         */
} D1Decl;

typedef struct {
    D1Decl in, mid, out;         /* X, H, Y */
    int    with_init;            /* Y = Add(H, B) */
    int    bdecl_field;          /* 0, 11 or 13: declare B as well */
    int    bdecl_first;          /* B's declaration precedes the initializer */
    D1Decl bdecl;
} D1Model;

#define D1V(x) ((D1Dim){ D1_VAL, (x), { NULL, 0 } })
#define D1P    ((D1Dim){ D1_PARAM, 0, { NULL, 0 } })
#define D1E    ((D1Dim){ D1_EMPTY, 0, { NULL, 0 } })
#define D1R(a) ((D1Dim){ D1_RAW, 0, { (a), sizeof (a) } })
#define D1RAW(a) ((D1Raw){ (a), sizeof (a) })

#define D1_INT64_MIN (-9223372036854775807LL - 1)
#define D1_INT64_MAX 9223372036854775807LL
#define D1_2_31 2147483648LL
#define D1_2_32 4294967296LL

static const float D1_B[6] = {10, 20, 30, 40, 50, 60};
static const float D1_X[6] = {-1, 2, -3, 4, -5, 6};

static size_t d1_dim(const D1Dim *d, unsigned char *out, size_t cap) {
    if (d->kind == D1_RAW) {
        assert(d->raw.n <= cap);
        memcpy(out, d->raw.b, d->raw.n);
        return d->raw.n;
    }
    begin_tmp();
    if (d->kind == D1_VAL)        wr_int(1, d->v);         /* dim_value */
    else if (d->kind == D1_PARAM) wr_string(2, "N");       /* dim_param */
    /* D1_EMPTY: a Dimension with neither field set */
    return tmp_drain(out, cap);
}

static size_t d1_decl(const D1Decl *d, unsigned char *out, size_t cap) {
    unsigned char shape[512], tt[640], tp[768];
    size_t sl, tl, pl;
    if (d->raw_shape.b) {
        memcpy(shape, d->raw_shape.b, d->raw_shape.n);
        sl = d->raw_shape.n;
    } else {
        unsigned char dim[FERRITE_MAX_DIMS][32];
        size_t dl[FERRITE_MAX_DIMS];
        for (int i = 0; i < d->ndim; i++)
            dl[i] = d1_dim(&d->dims[i], dim[i], sizeof dim[i]);
        begin_tmp();
        for (int i = 0; i < d->ndim; i++) wr_len_delimited(1, dim[i], dl[i]);
        sl = tmp_drain(shape, sizeof shape);
    }
    if (d->raw_tensor.b) {
        memcpy(tt, d->raw_tensor.b, d->raw_tensor.n);
        tl = d->raw_tensor.n;
    } else {
        begin_tmp();
        wr_int(1, 1);                                /* elem_type FLOAT */
        if (!d->no_shape) wr_len_delimited(2, shape, sl);
        tl = tmp_drain(tt, sizeof tt);
    }
    if (d->raw_type.b) {
        memcpy(tp, d->raw_type.b, d->raw_type.n);
        pl = d->raw_type.n;
    } else {
        begin_tmp();
        wr_len_delimited(1, tt, tl);                 /* tensor_type */
        pl = tmp_drain(tp, sizeof tp);
    }
    begin_tmp();
    if (!d->name_last) wr_string(1, d->name);
    wr_len_delimited(2, tp, pl);
    if (d->name_last) wr_string(1, d->name);
    return tmp_drain(out, cap);
}

static size_t d1_node(const char *name, const char *op, const char *in0,
                      const char *in1, const char *out,
                      unsigned char *buf, size_t cap) {
    begin_tmp();
    wr_string(1, in0);
    if (in1) wr_string(1, in1);
    wr_string(2, out);
    wr_string(3, name);
    wr_string(4, op);
    return tmp_drain(buf, cap);
}

static D1Decl d1_decl23(const char *name) {
    D1Decl d;
    memset(&d, 0, sizeof d);
    d.name = name;
    d.ndim = 2;
    d.dims[0] = D1V(2);
    d.dims[1] = D1V(3);
    return d;
}

static void d1_default(D1Model *m) {
    memset(m, 0, sizeof *m);
    m->in  = d1_decl23("X");
    m->mid = d1_decl23("H");
    m->out = d1_decl23("Y");
    m->bdecl = d1_decl23("B");
}

static D1Decl *d1_ctx(D1Model *m, int c) {
    return c == 0 ? &m->in : c == 1 ? &m->mid : &m->out;
}
static const char *const D1_CTX_NAME[3] = {
    "graph input", "value_info", "graph output"
};

static FeGraph d1_graph;

static FeStatus d1_load(const D1Model *m) {
    static unsigned char part[8][1024];
    size_t pl[8];
    int    pf[8];
    int    np = 0;

    pf[np] = 1;
    pl[np] = d1_node("r1", "Relu", "X", NULL, "H", part[np], 1024); np++;
    pf[np] = 1;
    pl[np] = m->with_init
           ? d1_node("add", "Add", "H", "B", "Y", part[np], 1024)
           : d1_node("r2", "Relu", "H", NULL, "Y", part[np], 1024);
    np++;
    if (m->with_init && m->bdecl_field && m->bdecl_first) {
        pf[np] = m->bdecl_field;
        pl[np] = d1_decl(&m->bdecl, part[np], 1024); np++;
    }
    if (m->with_init) {
        const GInit b = { "B", 2, {2, 3}, D1_B, 0 };
        pf[np] = 5; pl[np] = gm_init(&b, part[np], 1024); np++;
    }
    if (m->with_init && m->bdecl_field && !m->bdecl_first) {
        pf[np] = m->bdecl_field;
        pl[np] = d1_decl(&m->bdecl, part[np], 1024); np++;
    }
    pf[np] = 11; pl[np] = d1_decl(&m->in,  part[np], 1024); np++;
    pf[np] = 13; pl[np] = d1_decl(&m->mid, part[np], 1024); np++;
    pf[np] = 12; pl[np] = d1_decl(&m->out, part[np], 1024); np++;

    static unsigned char graph[8192], model[8448];
    begin_tmp();
    for (int i = 0; i < np; i++) wr_len_delimited(pf[i], part[i], pl[i]);
    wr_string(2, "d1_case");
    size_t gl = tmp_drain(graph, sizeof graph);
    begin_tmp();
    wr_int(1, 8);                                    /* ir_version */
    wr_len_delimited(7, graph, gl);
    size_t ml = tmp_drain(model, sizeof model);

    FILE *f = fopen("tests/d1_dims.onnx", "wb");
    assert(f);
    assert(fwrite(model, 1, ml, f) == ml);
    fclose(f);
    FeArena wa;
    fe_arena_init(&wa, weight_buf, WEIGHT_BUF_SIZE);
    FeStatus s = fe_onnx_load(&d1_graph, &wa, "tests/d1_dims.onnx");
    remove("tests/d1_dims.onnx");
    return s;
}

static void d1_expect(const char *label, const D1Model *m, FeStatus want) {
    FeStatus s = d1_load(m);
    if (s != want)
        fprintf(stderr, "FAIL D1 %s: fe_onnx_load returned %d, want %d\n",
                label, (int)s, (int)want);
    assert(s == want);
}

/* After an FE_OK load: tensor `name` has rank 2 and shape [d0, d1]. */
static void d1_expect_shape(const char *label, const char *name,
                            int d0, int d1) {
    int t = tensor_idx(&d1_graph, name);
    const FeTensorEntry *e = t >= 0 ? &d1_graph.tensors[t] : NULL;
    int ok = e && e->ndim == 2 && e->shape[0] == d0 && e->shape[1] == d1;
    if (!ok)
        fprintf(stderr, "FAIL D1 %s: '%s' is rank %d [%d,%d], want [%d,%d]\n",
                label, name, e ? e->ndim : -1, e ? e->shape[0] : -1,
                e && e->ndim > 1 ? e->shape[1] : -1, d0, d1);
    assert(ok);
}

/* Out-of-range dim_value in each of the three ValueInfoProto contexts. */
static void test_d1_dim_value_range(void) {
    static const long long bad[] = {
        (long long)INT_MAX + 1,          /* 2^31: used to wrap negative */
        D1_2_32 - 1,                     /* 2^32 - 1: used to become -1 */
        D1_2_32,                         /* 2^32: used to become 0 */
        D1_2_32 + 3,                     /* used to load as a static 3 */
        3 * D1_2_32 + 3,                 /* 2^32*k + 3 */
        D1_2_32 + INT_MAX,               /* low word INT_MAX */
        D1_INT64_MAX,
        -1,                              /* 10-byte varint */
        -3,
        (long long)INT_MIN,
        -D1_2_32 + 3,                    /* low word 3, negative */
        D1_INT64_MIN,
    };
    char label[160];
    int n = 0;
    for (int c = 0; c < 3; c++) {
        for (size_t k = 0; k < sizeof bad / sizeof *bad; k++) {
            D1Model m;
            d1_default(&m);
            d1_ctx(&m, c)->dims[1] = D1V(bad[k]);
            snprintf(label, sizeof label, "%s dim_value %lld",
                     D1_CTX_NAME[c], bad[k]);
            d1_expect(label, &m, FE_ERR_SHAPE);
            n++;
        }

        /* INT_MAX is representable and accepted at import. The other two
         * declarations leave that axis symbolic, so inference does not
         * contradict it; only the importer's verdict is asserted. */
        D1Model m;
        d1_default(&m);
        for (int o = 0; o < 3; o++) d1_ctx(&m, o)->dims[1] = D1P;
        d1_ctx(&m, c)->dims[1] = D1V(INT_MAX);
        snprintf(label, sizeof label, "%s dim_value INT_MAX", D1_CTX_NAME[c]);
        d1_expect(label, &m, FE_OK);
        d1_expect_shape(label, d1_ctx(&m, c)->name, 2, INT_MAX);
        n++;

        /* Also in dim 0, the extent ferrite_compile's dynamic gate reads. */
        d1_default(&m);
        d1_ctx(&m, c)->dims[0] = D1V(D1_2_32 + 2);
        snprintf(label, sizeof label, "%s dim 0 = 2^32 + 2", D1_CTX_NAME[c]);
        d1_expect(label, &m, FE_ERR_SHAPE);
        n++;
    }
    printf("PASS test_d1_dim_value_range (%d cases)\n", n);
}

/* One bad dimension among several valid ones refuses the whole import. */
static void test_d1_one_bad_among_many(void) {
    char label[160];
    int n = 0;
    for (int c = 0; c < 3; c++) {
        D1Model m;
        D1Decl *d;

        d1_default(&m);                  /* rank 4, last dim bad */
        d = d1_ctx(&m, c);
        d->ndim = 4;
        d->dims[0] = D1V(1); d->dims[1] = D1V(2); d->dims[2] = D1V(3);
        d->dims[3] = D1V(D1_2_32 + 3);
        snprintf(label, sizeof label, "%s rank 4, last bad", D1_CTX_NAME[c]);
        d1_expect(label, &m, FE_ERR_SHAPE);
        n++;

        d1_default(&m);                  /* rank 8, middle dim bad */
        d = d1_ctx(&m, c);
        d->ndim = 8;
        for (int i = 0; i < 8; i++) d->dims[i] = D1V(1);
        d->dims[7] = D1V(3);
        d->dims[4] = D1V(-1);
        snprintf(label, sizeof label, "%s rank 8, dim 4 = -1",
                 D1_CTX_NAME[c]);
        d1_expect(label, &m, FE_ERR_SHAPE);
        n++;

        d1_default(&m);                  /* first bad, rest symbolic/valid */
        d = d1_ctx(&m, c);
        d->ndim = 3;
        d->dims[0] = D1V(D1_2_32);
        d->dims[1] = D1P;
        d->dims[2] = D1V(3);
        snprintf(label, sizeof label, "%s rank 3, first = 2^32",
                 D1_CTX_NAME[c]);
        d1_expect(label, &m, FE_ERR_SHAPE);
        n++;

        d1_default(&m);                  /* name written after the type */
        d = d1_ctx(&m, c);
        d->name_last = 1;
        d->dims[1] = D1V(D1_2_32 + 3);
        snprintf(label, sizeof label, "%s name after type, 2^32 + 3",
                 D1_CTX_NAME[c]);
        d1_expect(label, &m, FE_ERR_SHAPE);
        n++;
    }
    printf("PASS test_d1_one_bad_among_many (%d cases)\n", n);
}

/* Explicit zero, dim_param, an empty Dimension and a missing shape keep
 * their existing meaning: unknown, filled later by shape inference. */
static void test_d1_dynamic_semantics_preserved(void) {
    const D1Dim dyn[3] = { D1V(0), D1P, D1E };
    const char *const dyn_name[3] = { "dim_value 0", "dim_param", "empty" };
    char label[160];
    int n = 0;

    /* Baseline: fully static model, every shape as declared. */
    D1Model m;
    d1_default(&m);
    d1_expect("static baseline", &m, FE_OK);
    d1_expect_shape("static baseline", "X", 2, 3);
    d1_expect_shape("static baseline", "H", 2, 3);
    d1_expect_shape("static baseline", "Y", 2, 3);
    n++;

    for (int k = 0; k < 3; k++) {
        /* Graph input: nothing infers an input, so the 0 stays. */
        d1_default(&m);
        m.in.dims[1] = dyn[k];
        snprintf(label, sizeof label, "graph input %s", dyn_name[k]);
        d1_expect(label, &m, FE_OK);
        d1_expect_shape(label, "X", 2, 0);
        n++;

        /* value_info / output: unknown, then filled from X [2,3]. */
        for (int c = 1; c < 3; c++) {
            d1_default(&m);
            d1_ctx(&m, c)->dims[1] = dyn[k];
            snprintf(label, sizeof label, "%s %s", D1_CTX_NAME[c],
                     dyn_name[k]);
            d1_expect(label, &m, FE_OK);
            d1_expect_shape(label, d1_ctx(&m, c)->name, 2, 3);
            n++;
        }
    }

    /* No shape field at all: the registry keeps the importer placeholder
     * (rank 1, [0]) for X, and H and Y keep their declarations. With no
     * shape for H instead, H is inferred from X [2,3]. */
    d1_default(&m);
    m.in.no_shape = 1;
    d1_expect("graph input without shape", &m, FE_OK);
    {
        int t = tensor_idx(&d1_graph, "X");
        assert(t >= 0);
        const FeTensorEntry *e = &d1_graph.tensors[t];
        assert(e->ndim <= 0 || (e->ndim == 1 && e->shape[0] == 0));
    }
    n++;
    d1_default(&m);
    m.mid.no_shape = 1;
    d1_expect("value_info without shape", &m, FE_OK);
    d1_expect_shape("value_info without shape", "H", 2, 3);
    n++;
    printf("PASS test_d1_dynamic_semantics_preserved (%d cases)\n", n);
}

/* Malformed Dimension / TensorShapeProto / TypeProto framing. */
static void test_d1_dim_framing(void) {
    static const unsigned char dv_ok[]      = {0x08, 0x03};
    static const unsigned char dv_trunc[]   = {0x08, 0x80};
    static const unsigned char dv_overlong[] = {0x08, 0xFF, 0xFF, 0xFF, 0xFF,
                                                0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                                                0xFF, 0x01};
    static const unsigned char dv_wt2[]     = {0x0A, 0x01, 0x03};
    static const unsigned char dv_wt1[]     = {0x09, 3, 0, 0, 0, 0, 0, 0, 0};
    static const unsigned char dv_wt5[]     = {0x0D, 3, 0, 0, 0};
    static const unsigned char dp_trunc[]   = {0x12, 0x05, 'N'};
    static const unsigned char d_field0[]   = {0x00, 0x03};
    static const unsigned char d_wt7[]      = {0x0F};

    static const unsigned char sh_ok[]        = {0x0A, 0x02, 0x08, 0x02,
                                                 0x0A, 0x02, 0x08, 0x03};
    static const unsigned char sh_trunc_dim[] = {0x0A, 0x05, 0x08, 0x02};
    static const unsigned char sh_dim_wt0[]   = {0x0A, 0x02, 0x08, 0x02,
                                                 0x08, 0x03};
    static const unsigned char tt_trunc[]     = {0x08, 0x01, 0x12, 0x09,
                                                 0x0A, 0x02, 0x08, 0x02};
    static const unsigned char tt_shape_wt0[] = {0x08, 0x01, 0x10, 0x01};
    static const unsigned char tp_trunc[]     = {0x0A, 0x20, 0x08, 0x01};
    static const unsigned char tp_wt0[]       = {0x08, 0x01};

    const struct { const char *what; D1Dim dim; } bad_dims[] = {
        { "truncated dim_value varint",       D1R(dv_trunc) },
        { "11-byte dim_value varint",         D1R(dv_overlong) },
        { "dim_value wire type 2",            D1R(dv_wt2) },
        { "dim_value wire type 1",            D1R(dv_wt1) },
        { "dim_value wire type 5",            D1R(dv_wt5) },
        { "truncated dim_param",              D1R(dp_trunc) },
        { "Dimension field number 0",         D1R(d_field0) },
        { "Dimension wire type 7",            D1R(d_wt7) },
    };
    const struct { const char *what; int level; D1Raw raw; } bad_msgs[] = {
        { "TensorShapeProto: truncated dim",      0, D1RAW(sh_trunc_dim) },
        { "TensorShapeProto: dim wire type 0",    0, D1RAW(sh_dim_wt0) },
        { "TypeProto.Tensor: truncated shape",    1, D1RAW(tt_trunc) },
        { "TypeProto.Tensor: shape wire type 0",  1, D1RAW(tt_shape_wt0) },
        { "TypeProto: truncated tensor_type",     2, D1RAW(tp_trunc) },
        { "TypeProto: tensor_type wire type 0",   2, D1RAW(tp_wt0) },
    };
    char label[200];
    int n = 0;
    for (int c = 0; c < 3; c++) {
        D1Model m;

        /* Control: the raw-bytes paths themselves load a valid shape. */
        d1_default(&m);
        d1_ctx(&m, c)->dims[1] = D1R(dv_ok);
        snprintf(label, sizeof label, "%s raw dim_value 3", D1_CTX_NAME[c]);
        d1_expect(label, &m, FE_OK);
        d1_expect_shape(label, d1_ctx(&m, c)->name, 2, 3);
        d1_default(&m);
        d1_ctx(&m, c)->raw_shape = D1RAW(sh_ok);
        snprintf(label, sizeof label, "%s raw shape [2,3]", D1_CTX_NAME[c]);
        d1_expect(label, &m, FE_OK);
        d1_expect_shape(label, d1_ctx(&m, c)->name, 2, 3);
        n += 2;

        for (size_t k = 0; k < sizeof bad_dims / sizeof *bad_dims; k++) {
            d1_default(&m);
            d1_ctx(&m, c)->dims[1] = bad_dims[k].dim;
            snprintf(label, sizeof label, "%s %s", D1_CTX_NAME[c],
                     bad_dims[k].what);
            d1_expect(label, &m, FE_ERR_SHAPE);
            n++;
        }
        for (size_t k = 0; k < sizeof bad_msgs / sizeof *bad_msgs; k++) {
            d1_default(&m);
            D1Decl *d = d1_ctx(&m, c);
            if (bad_msgs[k].level == 0)      d->raw_shape  = bad_msgs[k].raw;
            else if (bad_msgs[k].level == 1) d->raw_tensor = bad_msgs[k].raw;
            else                             d->raw_type   = bad_msgs[k].raw;
            snprintf(label, sizeof label, "%s %s", D1_CTX_NAME[c],
                     bad_msgs[k].what);
            d1_expect(label, &m, FE_ERR_SHAPE);
            n++;
        }
    }
    printf("PASS test_d1_dim_framing (%d cases)\n", n);
}

/* Declarations of an initializer's name: validated before the declared-
 * shape comparison, which ignores non-positive dims. Each bad value below
 * used to load: narrowed to 3 it matched B's [2,3]; narrowed to 0 or a
 * negative it was skipped as "symbolic". */
static void test_d1_initializer_declared_shape(void) {
    static const long long bad[] = {
        D1_2_32 + 3, D1_2_32, D1_2_31, -1, D1_INT64_MIN,
    };
    const int fields[2] = {13, 11};
    char label[160];
    int n = 0;
    for (int fi = 0; fi < 2; fi++) {
        for (int first = 0; first < 2; first++) {
            D1Model m;
            for (size_t k = 0; k < sizeof bad / sizeof *bad; k++) {
                d1_default(&m);
                m.with_init = 1;
                m.bdecl_field = fields[fi];
                m.bdecl_first = first;
                m.bdecl.dims[1] = D1V(bad[k]);
                snprintf(label, sizeof label, "B declared (field %d, %s) "
                         "[2,%lld]", fields[fi],
                         first ? "before init" : "after init", bad[k]);
                d1_expect(label, &m, FE_ERR_SHAPE);
                n++;
            }

            /* Existing behaviour: a static mismatch is refused... */
            d1_default(&m);
            m.with_init = 1;
            m.bdecl_field = fields[fi];
            m.bdecl_first = first;
            m.bdecl.dims[1] = D1V(4);
            snprintf(label, sizeof label, "B declared (field %d) [2,4]",
                     fields[fi]);
            d1_expect(label, &m, FE_ERR_SHAPE);
            n++;

            /* ...a symbolic or explicit-zero dim is allowed... */
            m.bdecl.dims[1] = D1P;
            d1_expect("B declared [2,N]", &m, FE_OK);
            d1_expect_shape("B declared [2,N]", "B", 2, 3);
            m.bdecl.dims[1] = D1V(0);
            d1_expect("B declared [2,0]", &m, FE_OK);
            d1_expect_shape("B declared [2,0]", "B", 2, 3);
            n += 2;

            /* ...and a matching declaration loads with B's data intact. */
            m.bdecl.dims[1] = D1V(3);
            snprintf(label, sizeof label, "B declared (field %d) [2,3]",
                     fields[fi]);
            d1_expect(label, &m, FE_OK);
            d1_expect_shape(label, "B", 2, 3);
            int t = tensor_idx(&d1_graph, "B");
            assert(t >= 0 && d1_graph.tensors[t].tensor);
            assert(memcmp(d1_graph.tensors[t].tensor->data, D1_B,
                          sizeof D1_B) == 0);
            n++;
        }
    }

    /* End to end: the valid initializer model (B declared as value_info
     * [2,3]) runs and computes Relu(X) + B. */
    D1Model m;
    d1_default(&m);
    m.with_init = 1;
    m.bdecl_field = 13;
    assert(d1_load(&m) == FE_OK);
    FeRuntime rt;
    assert(fe_runtime_init(&rt, &d1_graph, weight_buf, WEIGHT_BUF_SIZE,
                           gm_act_buf, sizeof gm_act_buf) == FE_OK);
    int s23[2] = {2, 3};
    FeTensor *in  = fe_tensor_alloc(DTYPE_FLOAT32, 2, s23);
    FeTensor *out = fe_tensor_alloc(DTYPE_FLOAT32, 2, s23);
    assert(in && out);
    memcpy(in->data, D1_X, sizeof D1_X);
    assert(fe_runtime_run(&rt, in, out) == FE_OK);
    const float want[6] = {10, 22, 30, 44, 50, 66};
    for (int i = 0; i < 6; i++)
        assert(fabsf(((const float *)out->data)[i] - want[i]) <= 1e-6f);
    fe_tensor_free(in);
    fe_tensor_free(out);
    n++;
    printf("PASS test_d1_initializer_declared_shape (%d cases)\n", n);
}

int main(void) {
    test_negative_varint();
    test_load_tiny_mlp();
    test_softmax_axis_recorded_not_misflagged();
    test_truncated_raw_data_rejected();
    test_excess_dims_rejected();
    test_unsupported_op_fails_loudly();
    test_value_info_and_attrs();
    test_pool_and_norm_attrs();
    test_malformed_node_len_fails();
    test_float_data_initializers();
    test_registry_exhaustion_fails_loudly();
    test_parser_fuzz();
    test_gemm_default_attributes();
    test_gemm_transB();
    test_gemm_alpha();
    test_gemm_beta();
    test_gemm_absent_c();
    test_gemm_c_shapes();
    test_gemm_shared_initializer();
    test_gemm_initializer_graph_input();
    test_gemm_long_names();
    test_gemm_unsupported();
    test_omitted_inputs_operator_aware();
    test_omitted_outputs();
    test_multihead_attention_refused();
    test_node_capacity();
    test_multiple_graph_outputs_refused();
    test_initializer_float32_accepted();
    test_initializer_unsupported_types_rejected();
    test_initializer_malformed_payloads_rejected();
    test_initializer_count_overflow_rejected();
    test_pb_reader_errors();
    test_initializer_framing();
    test_graph_framing();
    test_initializer_arena_failure();
    test_attr_ints_encodings();
    test_attr_float_encodings();
    test_gelu_approximate();
    test_d1_dim_value_range();
    test_d1_one_bad_among_many();
    test_d1_dynamic_semantics_preserved();
    test_d1_dim_framing();
    test_d1_initializer_declared_shape();
    printf("\nAll tests passed.\n");
    return 0;
}