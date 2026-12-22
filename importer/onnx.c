// importer/onnx.c
#include "onnx.h"
#include "tensor.h"
#include "optim.h"
#include "shape_infer.h"
#include "log.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <limits.h>
#include <math.h>

/* ------------------------------------------------------------------ */
/* Importer-local load context                                         */
/* ------------------------------------------------------------------ */

/*
 * Facts the graph registry does not record but the Gemm canonicalisation
 * needs: which names the file declares as graph inputs/outputs (such an
 * initializer must never be rewritten in place), and each initializer's
 * ONNX TensorProto.data_type (the registry stores every weight as FLOAT32).
 * Indexed by tensor-registry index; allocated per load, never global.
 */
#define FE_IO_GRAPH_INPUT  1
#define FE_IO_GRAPH_OUTPUT 2

typedef struct {
    unsigned char io[FE_MAX_TENSORS];
    int           data_type[FE_MAX_TENSORS];

    /* Per node, by registry index, for the checks that need the whole graph
     * (weights, ranks, opset) and so cannot run while the node is parsed. */
    int           conv_kernel[FE_MAX_NODES][2]; /* kernel_shape; 0 = absent */
    unsigned char conv_rank_open[FE_MAX_NODES]; /* Conv: rank not stated */
    unsigned char softmax_no_axis[FE_MAX_NODES];
    int           ln_axis[FE_MAX_NODES];        /* LayerNormalization axis */

    uint64_t      opset;     /* default-domain opset version; 0 = not given */
} FeOnnxCtx;

/* Marks an ONNX input or output given as "" (an omitted optional slot)
 * while a node is parsed. Never stored in a graph node. */
#define FE_SLOT_ABSENT (-1)

/* ------------------------------------------------------------------ */
/* Protobuf wire format parser                                          */
/* ------------------------------------------------------------------ */

void fe_pb_init(FePbReader *r, const unsigned char *data, size_t len) {
    r->data = data;
    r->pos  = 0;
    r->len  = len;
    r->err  = 0;
}

int fe_pb_done(const FePbReader *r) {
    return r->pos >= r->len;
}

/* Mark the reader malformed and finish it: no later read can resynchronise
 * on bytes whose framing is already known to be wrong. */
static void pb_fail(FePbReader *r) {
    r->err = 1;
    r->pos = r->len;
}

uint64_t fe_pb_varint(FePbReader *r) {
    uint64_t result = 0;
    int      shift  = 0;
    while (r->pos < r->len) {
        unsigned char b = r->data[r->pos++];
        result |= (uint64_t)(b & 0x7F) << shift;
        if (!(b & 0x80)) return result;   /* MSB clear = last byte */
        shift += 7;
        /* A varint is at most 10 bytes (the 10th carries bit 63). Every
         * negative int64 -- Softmax axis=-1, say -- takes all 10, so the
         * cap is > 10 bytes. It was > 9, which decoded every negative
         * attribute as 0 and left its last byte to be misread as a tag. */
        if (shift >= 64) { pb_fail(r); return 0; }   /* > 10 bytes */
    }
    /* The input ended while the continuation bit was still set (or before
     * the varint began). Its partial value is not a value: returning it
     * used to load `0x10 0x81` as data_type 1 and `0x08 0x82` as dim 2. */
    pb_fail(r);
    return 0;
}

uint32_t fe_pb_fixed32(FePbReader *r) {
    if (r->pos > r->len || r->len - r->pos < 4) {   /* truncated field */
        pb_fail(r);
        return 0;
    }
    uint32_t v = (uint32_t)r->data[r->pos]
               | ((uint32_t)r->data[r->pos + 1] << 8)
               | ((uint32_t)r->data[r->pos + 2] << 16)
               | ((uint32_t)r->data[r->pos + 3] << 24);
    r->pos += 4;
    return v;
}

int fe_pb_tag(FePbReader *r, int *field_number, int *wire_type) {
    if (r->err || fe_pb_done(r)) return 0;
    uint64_t tag = fe_pb_varint(r);
    if (r->err) return 0;                  /* truncated or runaway tag */
    /* Range-check before narrowing: an (int) cast of tag >> 3 used to turn
     * field 2^32 + 9 into field 9 (raw_data). Field 0 is never valid. */
    uint64_t field = tag >> 3;
    if (field == 0 || field > FE_PB_MAX_FIELD) {
        pb_fail(r);
        return 0;
    }
    *wire_type    = (int)(tag & 0x07);
    *field_number = (int)field;
    return 1;
}

/*
 * Skip a field of an already-read tag. Wire types 3 and 4 (deprecated
 * groups, unused by ONNX) and 6 and 7 (undefined) cannot be skipped: their
 * length is unknown. This used to move pos to len and return as if the
 * message had ended, silently dropping every later field -- a second node,
 * or an initializer that was then never validated.
 */
void fe_pb_skip(FePbReader *r, int wire_type) {
    if (r->err) return;
    if (r->pos > r->len) { pb_fail(r); return; }
    size_t remaining = r->len - r->pos;
    switch (wire_type) {
        case 0:                                                 /* varint  */
            fe_pb_varint(r);
            return;
        case 1:                                                 /* 64-bit  */
            if (remaining < 8) pb_fail(r); else r->pos += 8;
            return;
        case 2: {                                               /* length-delimited */
            uint64_t len = fe_pb_varint(r);
            if (r->err) return;
            if (len > (uint64_t)(r->len - r->pos)) pb_fail(r);
            else r->pos += (size_t)len;
            return;
        }
        case 5:                                                 /* 32-bit  */
            if (remaining < 4) pb_fail(r); else r->pos += 4;
            return;
        default:                                                /* 3, 4, 6, 7 */
            pb_fail(r);
            return;
    }
}

/*
 * Hand out a bounds-checked view of a length-delimited field.
 *
 * The declared length is validated against the bytes actually remaining
 * BEFORE the view is published, and neither out_data nor out_len is written
 * unless the whole field is present. A caller that ignores the return value
 * therefore cannot be handed a pointer/length pair describing memory past the
 * end of the buffer — the earlier version published the view first and only
 * then reported failure, so a truncated raw_data field became an over-read.
 *
 * On failure err is set and r->pos moves to r->len: a message that lies
 * about a length is finished, not resynchronised, and its parser reports it.
 */
int fe_pb_bytes(FePbReader *r,
                const unsigned char **out_data, size_t *out_len) {
    if (r->err) return 0;
    if (fe_pb_done(r)) { pb_fail(r); return 0; }   /* tag with no length */
    uint64_t len       = fe_pb_varint(r);
    if (r->err) return 0;
    size_t   remaining = r->len - r->pos;   /* varint never passes len */
    if (len > (uint64_t)remaining) {
        pb_fail(r);
        return 0;
    }
    *out_len  = (size_t)len;
    *out_data = r->data + r->pos;
    r->pos   += *out_len;
    return 1;
}

/* Read a length-delimited field into a NUL-terminated string.
 * Returns 1 on success. buf must be at least FE_NAME_LEN bytes. */
static int pb_string(FePbReader *r, char *buf, size_t buflen) {
    const unsigned char *data;
    size_t len;
    if (!fe_pb_bytes(r, &data, &len)) return 0;
    size_t copy = len < buflen - 1 ? len : buflen - 1;
    memcpy(buf, data, copy);
    buf[copy] = '\0';
    return 1;
}

/*
 * Read a tensor name. Names are registry keys, so truncating one could merge
 * two different tensors into one entry (the second silently overwriting the
 * first). A name that does not fit in FE_NAME_LEN is refused instead.
 */
static FeStatus pb_name(FePbReader *r, char *buf) {
    const unsigned char *data;
    size_t len;
    buf[0] = '\0';
    if (!fe_pb_bytes(r, &data, &len)) return FE_ERR_SHAPE;
    if (len >= FE_NAME_LEN) {
        fprintf(stderr, "ONNX: tensor name '%.40s...' is %zu bytes; names of "
                "%d bytes or more are not supported (raise FE_NAME_LEN)\n",
                (const char *)data, len, FE_NAME_LEN);
        return FE_ERR_SHAPE;
    }
    memcpy(buf, data, len);
    buf[len] = '\0';
    return FE_OK;
}

/* A message-typed field must be length-delimited (wire type 2). Any other
 * wire type would have its varint or fixed bytes misread as a length. */
static FeStatus pb_wire_type_error(const char *msg, const char *field,
                                   int wtype) {
    fprintf(stderr, "ONNX: %s.%s has wire type %d; expected 2 "
            "(length-delimited)\n", msg, field, wtype);
    return FE_ERR_SHAPE;
}

/* A reader whose field loop stopped on malformed framing, rather than at the
 * end of its bytes, makes the whole message malformed. */
static FeStatus pb_check_reader(const FePbReader *r, const char *msg) {
    if (!r->err) return FE_OK;
    fprintf(stderr, "ONNX: malformed %s: a field is truncated or has an "
            "invalid wire type or field number\n", msg);
    return FE_ERR_SHAPE;
}

/* Format a shape as "[d0,d1,...]" for diagnostics. */
static const char *fmt_shape(char *buf, size_t cap, int ndim, const int *dims) {
    size_t n = 0;
    n += (size_t)snprintf(buf + n, cap - n, "[");
    for (int d = 0; d < ndim && n < cap; d++)
        n += (size_t)snprintf(buf + n, cap - n, d ? ",%d" : "%d", dims[d]);
    if (n < cap) snprintf(buf + n, cap - n, "]");
    return buf;
}

/* A registry entry that has only the importer's placeholder shape ({0},
 * rank 1) or no shape at all carries no declared-shape information. */
static int shape_unknown(const FeTensorEntry *e) {
    return e->ndim <= 0 || (e->ndim == 1 && e->shape[0] == 0);
}

/*
 * An initializer's own dims are authoritative. A declaration of the same
 * name (graph input / output / value_info) may leave a dimension symbolic
 * (0), but a static dimension or rank that disagrees is a malformed model.
 */
static FeStatus check_declared_shape(const char *name,
                                     int init_ndim, const int *init_dims,
                                     int decl_ndim, const int *decl_dims) {
    int ok = decl_ndim == init_ndim;
    for (int d = 0; ok && d < decl_ndim; d++)
        if (decl_dims[d] > 0 && decl_dims[d] != init_dims[d]) ok = 0;
    if (ok) return FE_OK;
    char a[96], b[96];
    fprintf(stderr, "ONNX: initializer '%s' has shape %s but is declared "
            "with shape %s\n", name,
            fmt_shape(a, sizeof a, init_ndim, init_dims),
            fmt_shape(b, sizeof b, decl_ndim, decl_dims));
    return FE_ERR_SHAPE;
}

/* ------------------------------------------------------------------ */
/* ONNX op_type string → FeOpType                                      */
/* ------------------------------------------------------------------ */

static FeOpType op_type_from_string(const char *s) {
    if (strcmp(s, "MatMul")             == 0) return FE_OP_MATMUL;
    if (strcmp(s, "Gemm")               == 0) return FE_OP_LINEAR;
    if (strcmp(s, "Relu")               == 0) return FE_OP_RELU;
    if (strcmp(s, "Softmax")            == 0) return FE_OP_SOFTMAX;
    if (strcmp(s, "Conv")               == 0) return FE_OP_CONV1D;   /* upgraded to CONV2D from kernel_shape */
    if (strcmp(s, "BatchNormalization") == 0) return FE_OP_BATCHNORM;
    if (strcmp(s, "Add")                == 0) return FE_OP_ADD;
    if (strcmp(s, "Flatten")            == 0) return FE_OP_FLATTEN;
    /* ---- Basic math ---- */
    if (strcmp(s, "Sub") == 0) return FE_OP_SUB;
    if (strcmp(s, "Mul") == 0) return FE_OP_MUL;
    if (strcmp(s, "Div") == 0) return FE_OP_DIV;
    if (strcmp(s, "Neg") == 0) return FE_OP_NEG;
    if (strcmp(s, "Exp") == 0) return FE_OP_EXP;
    if (strcmp(s, "Log") == 0) return FE_OP_LOG;
    if (strcmp(s, "Pow") == 0) return FE_OP_POW;
    /* ---- Activations ---- */
    if (strcmp(s, "Sigmoid") == 0) return FE_OP_SIGMOID;
    if (strcmp(s, "Tanh")    == 0) return FE_OP_TANH;
    if (strcmp(s, "Gelu")    == 0) return FE_OP_GELU;
    if (strcmp(s, "LeakyRelu") == 0) return FE_OP_LEAKY_RELU;
    if (strcmp(s, "Elu")     == 0) return FE_OP_ELU;
    if (strcmp(s, "Swish")   == 0) return FE_OP_SWISH;
    /* ---- Linear algebra / views ---- */
    if (strcmp(s, "Transpose") == 0) return FE_OP_TRANSPOSE;
    /* ---- CNN ---- */
    if (strcmp(s, "MaxPool")      == 0) return FE_OP_MAXPOOL;
    if (strcmp(s, "AveragePool")  == 0) return FE_OP_AVGPOOL;
    /* ---- Norms ---- */
    if (strcmp(s, "LayerNormalization")       == 0) return FE_OP_LAYERNORM;
    if (strcmp(s, "GroupNormalization")       == 0) return FE_OP_GROUPNORM;
    /* ---- Sequence (ONNX contrib opset 'MultiHeadAttention') ---- */
    if (strcmp(s, "MultiHeadAttention")       == 0) return FE_OP_MULTIHEAD_ATTN;
    return (FeOpType)-1;   /* unsupported */
}

/* ------------------------------------------------------------------ */
/* Tensor name → graph tensor index lookup                             */
/* ------------------------------------------------------------------ */

static int find_or_add_tensor(FeGraph *g, const char *name) {
    /* Search existing tensors by name */
    for (int i = 0; i < g->n_tensors; i++) {
        if (strncmp(g->tensors[i].name, name, FE_NAME_LEN) == 0)
            return i;
    }
    /* Not found — add a placeholder (shape filled in later) */
    int shape[] = {0};
    int idx = fe_graph_add_tensor(g, name, DTYPE_FLOAT32, 1, shape, 0);
    if (idx < 0)
        fprintf(stderr,
                "ONNX: tensor registry full at %d entries while adding '%s' "
                "— raise FE_MAX_TENSORS to load this model\n",
                FE_MAX_TENSORS, name);
    return idx;
}

/* ------------------------------------------------------------------ */
/* Parse TensorProto (initializer / weight)                            */
/* ------------------------------------------------------------------ */

/* ONNX TensorProto.DataType names (onnx/onnx.proto), for diagnostics. */
static const char *onnx_dtype_name(uint64_t t) {
    static const char *const names[] = {
        "UNDEFINED", "FLOAT", "UINT8", "INT8", "UINT16", "INT16", "INT32",
        "INT64", "STRING", "BOOL", "FLOAT16", "DOUBLE", "UINT32", "UINT64",
        "COMPLEX64", "COMPLEX128", "BFLOAT16", "FLOAT8E4M3FN",
        "FLOAT8E4M3FNUZ", "FLOAT8E5M2", "FLOAT8E5M2FNUZ", "UINT4", "INT4",
        "FLOAT4E2M1", "FLOAT8E8M0", "UINT2", "INT2", "FLOAT6E2M3",
        "FLOAT6E3M2" };
    return t < sizeof names / sizeof *names ? names[t] : "not a known type";
}

static int find_tensor(const FeGraph *g, const char *name) {
    for (int i = 0; i < g->n_tensors; i++)
        if (strncmp(g->tensors[i].name, name, FE_NAME_LEN) == 0) return i;
    return -1;
}

/*
 * TensorProto field numbers (onnx/onnx.proto):
 *   1 = dims          repeated int64 (packed or not)
 *   2 = data_type     int32, TensorProto.DataType
 *   3 = segment       (refused)
 *   4 = float_data    repeated float, packed (unpacked also accepted)
 *   5 = int32_data, 6 = string_data, 7 = int64_data,
 *  10 = double_data, 11 = uint64_data   typed payloads of other types
 *   8 = name
 *   9 = raw_data      bytes, little-endian
 *  13 = external_data, 14 = data_location   external storage (refused)
 *
 * Ferrite's weights are float32, so only data_type FLOAT is loaded; every
 * other type is refused by name rather than having its bytes read as
 * float32. The payload must be exactly one of raw_data (4 bytes per
 * element) or float_data (one value per element).
 *
 * Every check runs before the graph is touched: a refused initializer
 * leaves no registry entry, shape, dtype or arena tensor behind. That
 * includes an arena too small for the data and a full registry; only the
 * arena's peak (a profiling high-water mark) may have risen.
 */
#define FE_MAX_INIT_ELEMS (1 << 28)   /* 1 GiB of float32 */
#define FE_MAX_INIT_DIM   (1 << 20)

/* TensorProto payload fields that belong to other data types. */
#define FE_TP_SEGMENT   (1u << 3)
#define FE_TP_INT32     (1u << 5)
#define FE_TP_STRING    (1u << 6)
#define FE_TP_INT64     (1u << 7)
#define FE_TP_DOUBLE    (1u << 10)
#define FE_TP_UINT64    (1u << 11)
#define FE_TP_EXTERNAL  (1u << 13)

static FeStatus parse_initializer(FePbReader *r, FeGraph *g,
                                   FeArena *weight_arena, FeOnnxCtx *ctx) {
    char     name[FE_NAME_LEN] = {0};
    int      dims[FERRITE_MAX_DIMS];
    int      ndim       = 0;
    uint64_t data_type  = 0;
    int      has_type   = 0;
    const unsigned char *raw_data = NULL;
    size_t   raw_len    = 0;
    int      n_raw      = 0;
    int      has_fdata  = 0;
    unsigned other      = 0;     /* FE_TP_* fields seen */
    char     err[224]   = "";    /* first problem found */
    int      fatal      = 0;     /* the stream itself is unreadable */

    /* float_data values, accumulated across (possibly several) fields. */
    float   *fvals      = NULL;
    size_t   n_fvals    = 0;
    size_t   cap_fvals  = 0;

#define INIT_FAIL(...) \
    do { if (!err[0]) snprintf(err, sizeof err, __VA_ARGS__); } while (0)

    /* After an ordinary problem keep scanning, so the diagnostic can name
     * the initializer even when its name comes later; stop only when the
     * field stream itself cannot be followed. */
    while (!fe_pb_done(r) && !fatal) {
        int field, wtype;
        if (!fe_pb_tag(r, &field, &wtype)) break;

        switch (field) {
            case 1: { /* dims */
                FePbReader pr = {0};
                FePbReader *src = r;
                int packed = wtype == 2;
                if (packed) {
                    const unsigned char *pd;
                    size_t pl;
                    if (!fe_pb_bytes(r, &pd, &pl)) {
                        INIT_FAIL("dims field runs past the end of the file");
                        fatal = 1;
                        break;
                    }
                    fe_pb_init(&pr, pd, pl);
                    src = &pr;
                } else if (wtype != 0) {
                    INIT_FAIL("dims field has wire type %d", wtype);
                    fatal = 1;
                    break;
                }
                while (packed ? !fe_pb_done(&pr) : 1) {
                    uint64_t v = fe_pb_varint(src);
                    if (src->err) {
                        INIT_FAIL("dims holds a truncated or over-long varint");
                        fatal = 1;
                        break;
                    }
                    /* Dropping an extent silently would load a rank-9
                     * tensor as a rank-8 one with a different shape. */
                    if (ndim >= FERRITE_MAX_DIMS) {
                        INIT_FAIL("has more than %d dimensions; raise "
                                  "FERRITE_MAX_DIMS to load this model",
                                  FERRITE_MAX_DIMS);
                        break;
                    }
                    /* Range-check the full 64-bit value before narrowing:
                     * an (int) cast would turn 2^32 + 2 into 2. */
                    if (v == 0 || v > FE_MAX_INIT_DIM) {
                        INIT_FAIL("dimension %d is %lld; each dimension "
                                  "must be between 1 and %d", ndim,
                                  (long long)(int64_t)v, FE_MAX_INIT_DIM);
                        break;
                    }
                    dims[ndim++] = (int)v;
                    if (!packed) break;
                }
                break;
            }
            case 2:
                if (wtype != 0) {
                    INIT_FAIL("data_type has wire type %d", wtype);
                    fatal = 1;
                    break;
                }
                data_type = fe_pb_varint(r);
                if (r->err) {
                    INIT_FAIL("data_type is a truncated or over-long varint");
                    fatal = 1;
                    break;
                }
                has_type  = 1;
                break;
            case 4: /* float_data */
                has_fdata = 1;
                if (wtype == 5 || wtype == 2) {
                    const unsigned char *pd = NULL;
                    size_t pl = 4;
                    uint32_t one;
                    if (wtype == 2) {
                        if (!fe_pb_bytes(r, &pd, &pl)) {
                            INIT_FAIL("float_data runs past the end of the file");
                            fatal = 1;
                            break;
                        }
                        if (pl % 4 != 0) {
                            INIT_FAIL("packed float_data is %zu bytes, not a "
                                      "multiple of 4", pl);
                            break;
                        }
                    } else {
                        if (r->len - r->pos < 4) {
                            INIT_FAIL("float_data runs past the end of the "
                                      "file");
                            fatal = 1;
                            break;
                        }
                        one = fe_pb_fixed32(r);
                        pd  = (const unsigned char *)&one;
                    }
                    size_t k = pl / 4;
                    /* Bound the count before growing the buffer: the file
                     * may list more values than any valid shape needs. */
                    if (k > (size_t)FE_MAX_INIT_ELEMS - n_fvals) {
                        INIT_FAIL("float_data lists more than %d values",
                                  FE_MAX_INIT_ELEMS);
                        break;
                    }
                    if (n_fvals + k > cap_fvals) {
                        size_t nc = cap_fvals ? cap_fvals : 64;
                        while (nc < n_fvals + k) nc *= 2;
                        float *nf = (float *)realloc(fvals, nc * sizeof(float));
                        if (!nf) { free(fvals); return FE_ERR_NOMEM; }
                        fvals = nf;
                        cap_fvals = nc;
                    }
                    /* An empty packed run (k == 0) adds nothing. Before
                     * any value fvals is still NULL, and &fvals[0] plus a
                     * zero-length memcpy to it are both undefined (F1;
                     * fatal UBSan stopped on it). */
                    if (k) {
                        memcpy(&fvals[n_fvals], pd, k * 4);
                        n_fvals += k;
                    }
                } else {
                    INIT_FAIL("float_data has wire type %d", wtype);
                    fatal = 1;
                }
                break;
            case 3: other |= FE_TP_SEGMENT;  fe_pb_skip(r, wtype); break;
            case 5: other |= FE_TP_INT32;    fe_pb_skip(r, wtype); break;
            case 6: other |= FE_TP_STRING;   fe_pb_skip(r, wtype); break;
            case 7: other |= FE_TP_INT64;    fe_pb_skip(r, wtype); break;
            case 10: other |= FE_TP_DOUBLE;  fe_pb_skip(r, wtype); break;
            case 11: other |= FE_TP_UINT64;  fe_pb_skip(r, wtype); break;
            case 13: other |= FE_TP_EXTERNAL; fe_pb_skip(r, wtype); break;
            case 14: /* data_location: 0 = DEFAULT, 1 = EXTERNAL */
                if (wtype != 0) {
                    INIT_FAIL("data_location has wire type %d", wtype);
                    fatal = 1;
                    break;
                }
                if (fe_pb_varint(r) != 0) other |= FE_TP_EXTERNAL;
                break;
            case 8:
                if (wtype != 2) {
                    INIT_FAIL("name has wire type %d", wtype);
                    fatal = 1;
                    break;
                }
                if (pb_name(r, name) != FE_OK) { free(fvals); return FE_ERR_SHAPE; }
                break;
            case 9: /* raw_data — a truncated field is fatal, never partial */
                if (wtype != 2) {
                    INIT_FAIL("raw_data has wire type %d", wtype);
                    fatal = 1;
                    break;
                }
                if (!fe_pb_bytes(r, &raw_data, &raw_len)) {
                    INIT_FAIL("declares more raw_data than the file holds");
                    fatal = 1;
                    break;
                }
                n_raw++;
                break;
            default: fe_pb_skip(r, wtype); break;
        }
    }
    /* The loop also ends when a read hits malformed framing (an invalid
     * wire type or field number, a truncated field): that is an error, not
     * the end of the message. */
    if (r->err)
        INIT_FAIL("is malformed: a field is truncated or has an invalid "
                  "wire type or field number");

    /* ---- Validate, in an order that reports the root problem first ---- */
    int64_t numel = 1;
    if (!err[0] && name[0] == '\0')
        INIT_FAIL("has no name");
    if (!err[0] && (!has_type || data_type == 0))
        INIT_FAIL("has no data_type (UNDEFINED); its payload cannot be "
                  "interpreted");
    if (!err[0] && data_type != 1)
        INIT_FAIL("has ONNX data type %llu (%s); Ferrite loads only FLOAT "
                  "(1) initializers, and reading these bytes as float32 "
                  "would produce wrong weights. Convert the initializer to "
                  "float32 before loading",
                  (unsigned long long)data_type, onnx_dtype_name(data_type));
    if (!err[0] && (other & FE_TP_EXTERNAL))
        INIT_FAIL("stores its data externally (external_data / "
                  "data_location=EXTERNAL), which is not supported");
    if (!err[0] && (other & FE_TP_SEGMENT))
        INIT_FAIL("is a segmented tensor (segment field), which is not "
                  "supported");
    if (!err[0] && (other & ~(FE_TP_EXTERNAL | FE_TP_SEGMENT)))
        INIT_FAIL("is FLOAT but carries a %s payload, which belongs to "
                  "another data type",
                  (other & FE_TP_INT32)  ? "int32_data"  :
                  (other & FE_TP_INT64)  ? "int64_data"  :
                  (other & FE_TP_DOUBLE) ? "double_data" :
                  (other & FE_TP_UINT64) ? "uint64_data" : "string_data");
    /* A 0-D (scalar) tensor has no dims field. The registry, the arena
     * allocator and the kernels all assume rank >= 1, so it is stored as
     * [1]: under broadcasting (Add ... Pow, Gemm's C), the only place the
     * supported operators accept a scalar, the two mean the same. The
     * payload checks below still require exactly one element. */
    if (!err[0] && ndim == 0) dims[ndim++] = 1;
    /* Every dim is in [1, 2^20], so a running product capped at 2^28 can
     * never overflow int64 (2^28 * 2^20 < 2^63), and numel * 4 fits in
     * size_t. */
    for (int d = 0; !err[0] && d < ndim; d++) {
        numel *= dims[d];
        if (numel > FE_MAX_INIT_ELEMS)
            INIT_FAIL("claims more than %d elements", FE_MAX_INIT_ELEMS);
    }
    size_t nbytes = err[0] ? 0 : (size_t)numel * sizeof(float);
    if (!err[0] && n_raw > 1)
        INIT_FAIL("has %d raw_data fields", n_raw);
    if (!err[0] && n_raw && has_fdata)
        INIT_FAIL("has both raw_data and float_data; only one payload is "
                  "allowed");
    if (!err[0] && n_raw && raw_len != nbytes)
        INIT_FAIL("raw_data is %zu bytes, but %lld FLOAT elements need %zu",
                  raw_len, (long long)numel, nbytes);
    if (!err[0] && has_fdata && (int64_t)n_fvals != numel)
        INIT_FAIL("float_data has %zu value(s), but its shape needs %lld",
                  n_fvals, (long long)numel);
    if (!err[0] && !n_raw && !has_fdata)
        INIT_FAIL("has no data (neither raw_data nor float_data)");

    int existing = err[0] ? -1 : find_tensor(g, name);
    if (!err[0] && existing >= 0 && g->tensors[existing].is_weight)
        INIT_FAIL("is defined more than once");

    if (err[0]) {
        fprintf(stderr, "ONNX: initializer '%s' %s\n",
                name[0] ? name : "(unnamed)", err);
        free(fvals);
        return FE_ERR_SHAPE;
    }
#undef INIT_FAIL

    /* A graph input / value_info declaration parsed before this initializer
     * may have recorded a shape; it must agree with the data. */
    if (existing >= 0 && !shape_unknown(&g->tensors[existing])) {
        const FeTensorEntry *de = &g->tensors[existing];
        FeStatus ds = check_declared_shape(name, ndim, dims, de->ndim,
                                           de->shape);
        if (ds != FE_OK) { free(fvals); return ds; }
    }

    /* A new name needs a registry slot. Check before allocating: finding
     * the registry full after the copy would strand the tensor's arena
     * bytes, since a bump arena cannot free them. */
    if (existing < 0 && g->n_tensors >= FE_MAX_TENSORS) {
        fprintf(stderr, "ONNX: tensor registry full at %d entries while "
                "adding initializer '%s' — raise FE_MAX_TENSORS to load "
                "this model\n", FE_MAX_TENSORS, name);
        free(fvals);
        return FE_ERR_NOMEM;
    }

    /* Allocate and fill the data before registering anything, so a failure
     * here leaves the registry untouched. fe_arena_alloc_tensor gives back
     * its header when the data allocation fails, so the arena is too. */
    FeTensor *t = fe_arena_alloc_tensor(weight_arena, DTYPE_FLOAT32, ndim,
                                        dims);
    if (!t) {
        fprintf(stderr, "ONNX: initializer '%s' (%zu bytes) does not fit in "
                "the weight arena\n", name, nbytes);
        free(fvals);
        return FE_ERR_NOMEM;
    }
    memcpy(t->data, n_raw ? (const void *)raw_data : (const void *)fvals,
           nbytes);
    free(fvals);

    int tidx = existing >= 0 ? existing : find_or_add_tensor(g, name);
    if (tidx < 0) return FE_ERR_NOMEM;   /* unreachable: capacity checked above */
    FeTensorEntry *e = &g->tensors[tidx];
    ctx->data_type[tidx] = (int)data_type;
    e->ndim      = ndim;
    e->dtype     = DTYPE_FLOAT32;
    e->is_weight = 1;
    memcpy(e->shape, dims, ndim * sizeof(int));
    e->tensor    = t;
    return FE_OK;
}

/* ------------------------------------------------------------------ */
/* Node attributes                                                     */
/* ------------------------------------------------------------------ */

/* No operator Ferrite maps has this many; a node listing more is refused,
 * since dropping the excess could drop one that matters. */
#define FE_MAX_ATTRIBUTES 32

/*
 * AttributeProto field numbers:
 *   1 = name    (string)
 *   2 = f       (float, fixed32: wire type 5)
 *   3 = i       (int64)
 *   7 = floats  (repeated float)
 *   8 = ints    (repeated int64: unpacked varints, wire type 0, or one or
 *                more packed runs, wire type 2; a parser must accept both)
 */
#define FE_ATTR_MAX_INTS 8

typedef struct {
    char name[64];
    int  ints[FE_ATTR_MAX_INTS];
    int  n_ints;
    int  ints_lossy;   /* a value (of ints, or i) was dropped or out of range */
    int  int_val;
    float float_val;
    int  has_i;
    int  has_f;
    char str_val[16];  /* AttributeProto.s, when it fits (NUL-terminated) */
    int  has_s;        /* 1: str_val holds s; 2: s was too long to hold */
} FeAttr;

/* Append one ints value. Values past FE_ATTR_MAX_INTS or outside the int
 * range cannot be stored exactly; they are flagged, never silently dropped
 * or narrowed. parse_node refuses a flagged attribute that Ferrite uses. */
static void attr_push_int(FeAttr *a, uint64_t raw) {
    int64_t v = (int64_t)raw;            /* int64 is two's complement on the wire */
    if (a->n_ints >= FE_ATTR_MAX_INTS || v < INT_MIN || v > INT_MAX) {
        a->ints_lossy = 1;
        return;
    }
    a->ints[a->n_ints++] = (int)v;
}

/* Report a malformed attribute field and mark the reader failed; parse_node
 * turns the reader error into a refused load. */
static void attr_fail(FePbReader *r, const FeAttr *a, const char *field,
                      const char *why, int wtype) {
    fprintf(stderr, "ONNX: attribute '%s': %s %s (wire type %d)\n",
            a->name[0] ? a->name : "(unnamed)", field, why, wtype);
    pb_fail(r);
}

/* Parse a single AttributeProto sub-message into *a. Malformed framing sets
 * r->err; the caller must check it. */
static void parse_attr(FePbReader *r, FeAttr *a) {
    memset(a, 0, sizeof(*a));

    while (!fe_pb_done(r)) {
        int af, awt;
        if (!fe_pb_tag(r, &af, &awt)) break;
        switch (af) {
            case 1: pb_string(r, a->name, sizeof(a->name)); break;
            case 2: { /* f — fixed32, little-endian IEEE float */
                /* Any other wire type, or fewer than 4 bytes, used to leave
                 * has_f = 0, so the operator default (LeakyRelu 0.01, say)
                 * replaced the file's value without a word. */
                if (awt != 5) {
                    attr_fail(r, a, "f", "is not a fixed32 float", awt);
                    break;
                }
                uint32_t bits = fe_pb_fixed32(r);
                if (r->err) {
                    attr_fail(r, a, "f", "is truncated", awt);
                    break;
                }
                memcpy(&a->float_val, &bits, 4);
                a->has_f = 1;
                break;
            }
            case 3: { /* i: narrowed only if it fits (2^32 + 1 is not 1) */
                int64_t v = (int64_t)fe_pb_varint(r);
                if (v < INT_MIN || v > INT_MAX) a->ints_lossy = 1;
                else a->int_val = (int)v;
                a->has_i = 1;
                break;
            }
            case 4: { /* s — bytes. Only short enum-like strings are used
                       * (Gelu 'approximate'); a longer one is flagged so a
                       * consumer refuses it rather than reading a prefix. */
                if (awt != 2) {
                    attr_fail(r, a, "s", "is not length-delimited", awt);
                    break;
                }
                const unsigned char *sd;
                size_t sl;
                if (!fe_pb_bytes(r, &sd, &sl)) {
                    attr_fail(r, a, "s", "runs past the attribute", awt);
                    break;
                }
                if (sl < sizeof(a->str_val) && !memchr(sd, 0, sl)) {
                    memcpy(a->str_val, sd, sl);
                    a->str_val[sl] = '\0';
                    a->has_s = 1;
                } else {
                    a->has_s = 2;
                }
                break;
            }
            case 8: /* ints */
                if (awt == 0) {                       /* one unpacked value */
                    uint64_t v = fe_pb_varint(r);
                    if (r->err) break;                /* reported by caller */
                    attr_push_int(a, v);
                } else if (awt == 2) {                /* a packed run */
                    /* This branch used to read the run's length as the
                     * first value and then parse the payload as tags:
                     * packed kernel_shape [16,16] loaded as 2x2. */
                    const unsigned char *pd;
                    size_t pl;
                    if (!fe_pb_bytes(r, &pd, &pl)) {
                        attr_fail(r, a, "ints", "runs past the attribute",
                                  awt);
                        break;
                    }
                    FePbReader pr;
                    fe_pb_init(&pr, pd, pl);
                    while (!fe_pb_done(&pr)) {
                        uint64_t v = fe_pb_varint(&pr);
                        if (pr.err) break;
                        attr_push_int(a, v);
                    }
                    if (pr.err)
                        attr_fail(r, a, "ints",
                                  "holds a truncated or over-long varint", awt);
                } else {
                    attr_fail(r, a, "ints", "is neither varint nor packed",
                              awt);
                }
                break;
            default: fe_pb_skip(r, awt); break;
        }
    }
}

/* Integer attributes the importer reads. A lossy one would change the
 * computation, so it is refused; a lossy attribute Ferrite ignores is left
 * alone, as unknown attributes always are. */
static int attr_ints_used(const FeAttr *a) {
    static const char *const used[] = {
        "pads", "strides", "kernel_shape", "dilations", "perm", "axis",
        "group", "num_groups", "ceil_mode", "training_mode", "transA",
        "transB" };
    for (size_t k = 0; k < sizeof used / sizeof *used; k++)
        if (strcmp(a->name, used[k]) == 0) return 1;
    return 0;
}

static const FeAttr *find_attr(const FeAttr *attrs, int n, const char *name) {
    const FeAttr *a = NULL;
    for (int i = 0; i < n; i++)
        if (strcmp(attrs[i].name, name) == 0) a = &attrs[i];
    return a;
}

/* Apply one parsed attribute to a node whose op is already known.
 * Unknown attributes on a supported op are a warning, never an error. */
static void apply_attr(FeNode *node, FeOpType op,
                       const FeAttr *a) {
    if (strcmp(a->name, "pads") == 0 || strcmp(a->name, "strides") == 0 ||
        strcmp(a->name, "kernel_shape") == 0) {
        switch (op) {
            case FE_OP_CONV1D:
                /* pads = [begin, end]; the kernel pads both sides equally */
                if (strcmp(a->name, "pads") == 0 && a->n_ints >= 1)
                    node->attrs.conv1d.pad = a->ints[0];
                if (strcmp(a->name, "pads") == 0 && a->n_ints >= 2 &&
                    a->ints[0] != a->ints[1])
                    node->attrs.conv1d.bad = 2;
                if (strcmp(a->name, "strides") == 0 && a->n_ints >= 1)
                    node->attrs.conv1d.stride = a->ints[0];
                break;
            case FE_OP_CONV2D:
                /* ONNX orders 2-D pads [h_begin, w_begin, h_end, w_end]. The
                 * width pad is ints[1]; ints[2] is h_end, which used to be
                 * read as the width pad -- right only for square padding. */
                if (strcmp(a->name, "pads") == 0 && a->n_ints >= 4) {
                    node->attrs.conv2d.pad_h = a->ints[0];
                    node->attrs.conv2d.pad_w = a->ints[1];
                    if (a->ints[0] != a->ints[2] || a->ints[1] != a->ints[3])
                        node->attrs.conv2d.bad = 2;
                } else if (strcmp(a->name, "pads") == 0 && a->n_ints >= 2) {
                    node->attrs.conv2d.pad_h = a->ints[0];
                    node->attrs.conv2d.pad_w = a->ints[1];
                }
                if (strcmp(a->name, "strides") == 0 && a->n_ints >= 2) {
                    node->attrs.conv2d.stride_h = a->ints[0];
                    node->attrs.conv2d.stride_w = a->ints[1];
                } else if (strcmp(a->name, "strides") == 0 && a->n_ints >= 1) {
                    node->attrs.conv2d.stride_h = a->ints[0];
                    node->attrs.conv2d.stride_w = a->ints[0];
                }
                break;
            case FE_OP_MAXPOOL:
            case FE_OP_AVGPOOL:
                if (strcmp(a->name, "kernel_shape") == 0 && a->n_ints >= 2) {
                    node->attrs.pool.kh = a->ints[0];
                    node->attrs.pool.kw = a->ints[1];
                } else if (strcmp(a->name, "kernel_shape") == 0 && a->n_ints == 1) {
                    node->attrs.pool.kh = a->ints[0];
                    node->attrs.pool.kw = a->ints[0];
                }
                if (strcmp(a->name, "strides") == 0 && a->n_ints >= 2) {
                    node->attrs.pool.sh = a->ints[0];
                    node->attrs.pool.sw = a->ints[1];
                } else if (strcmp(a->name, "strides") == 0 && a->n_ints == 1) {
                    node->attrs.pool.sh = a->ints[0];
                    node->attrs.pool.sw = a->ints[0];
                }
                /* nonzero pads: refused by check_node_attrs */
                break;
            default: break;
        }
        return;
    }

    switch (op) {
        case FE_OP_CONV1D:
        case FE_OP_CONV2D: {
            /* Attributes that change the arithmetic. Anything but the
             * default used to be ignored, silently computing a different
             * convolution; now it is either supported or refused. */
            int *groups = op == FE_OP_CONV1D ? &node->attrs.conv1d.groups
                                             : &node->attrs.conv2d.groups;
            int *bad    = op == FE_OP_CONV1D ? &node->attrs.conv1d.bad
                                             : &node->attrs.conv2d.bad;
            if (strcmp(a->name, "group") == 0 && a->has_i)
                *groups = a->int_val;
            if (strcmp(a->name, "dilations") == 0)
                for (int k = 0; k < a->n_ints; k++)
                    if (a->ints[k] != 1) *bad = 1;
            break;
        }
        case FE_OP_LEAKY_RELU:
            if (strcmp(a->name, "alpha") == 0 && a->has_f)
                node->attrs.leaky_relu.negative_slope = a->float_val;
            break;
        case FE_OP_ELU:
            if (strcmp(a->name, "alpha") == 0 && a->has_f)
                node->attrs.elu.alpha = a->float_val;
            break;
        case FE_OP_BATCHNORM:
            if (strcmp(a->name, "epsilon") == 0 && a->has_f)
                node->attrs.batchnorm.eps = a->float_val;
            break;
        case FE_OP_LAYERNORM:
            if (strcmp(a->name, "epsilon") == 0 && a->has_f)
                node->attrs.layernorm.eps = a->float_val;
            break;
        case FE_OP_GROUPNORM:
            if (strcmp(a->name, "epsilon") == 0 && a->has_f)
                node->attrs.groupnorm.eps = a->float_val;
            if (strcmp(a->name, "num_groups") == 0 && a->has_i)
                node->attrs.groupnorm.groups = a->int_val;
            break;
        case FE_OP_FLATTEN:
            if (strcmp(a->name, "axis") == 0 && a->has_i)
                node->attrs.flatten.axis_code =     /* see graph.h */
                    a->int_val >= 0 ? a->int_val + 1 : a->int_val;
            break;
        case FE_OP_SOFTMAX:
            /* Engine computes softmax over the last axis always. ONNX writes
             * axis=-1 for "last", or the explicit last-axis index. Record the
             * axis here and judge it in check_softmax_axes() once shape
             * inference has run — output ranks are not yet known at parse
             * time, and guessing off an unresolved rank reports valid models
             * as unsupported. */
            if (strcmp(a->name, "axis") == 0 && a->has_i)
                node->attrs.softmax.axis = (int)a->int_val;
            break;
        case FE_OP_LINEAR:
            /* Gemm: Y = alpha * A' * B' + beta * C. The attributes are
             * stored here; parse_node() validates them and
             * canonicalize_gemm() folds them into the weights. */
            if (strcmp(a->name, "transA") == 0 && a->has_i)
                node->attrs.gemm.transA = a->int_val != 0;
            if (strcmp(a->name, "transB") == 0 && a->has_i)
                node->attrs.gemm.transB = a->int_val != 0;
            if (strcmp(a->name, "alpha") == 0 && a->has_f)
                node->attrs.gemm.alpha = a->float_val;
            if (strcmp(a->name, "beta") == 0 && a->has_f)
                node->attrs.gemm.beta = a->float_val;
            break;
        default:
            break;
    }
}

/* ------------------------------------------------------------------ */
/* Parse NodeProto                                                      */
/* ------------------------------------------------------------------ */

/*
 * NodeProto field numbers:
 *   1 = input     (repeated string)
 *   2 = output    (repeated string)
 *   3 = name      (string)
 *   4 = op_type   (string)
 *   5 = attribute (repeated AttributeProto)
 */

/*
 * ONNX signature of a supported operator, as far as omitted ("") slots are
 * concerned: the slot names (for diagnostics) and the first slot the ONNX
 * operator spec marks optional. Every slot from opt_from on is optional;
 * slots before it are required. Slots past the listed names (which the
 * ONNX checker would refuse anyway) are treated as optional when empty and
 * left to the per-op arity checks when present.
 */
typedef struct {
    const char *const *names;
    int n_names;
    int opt_from;
} FeOnnxSlots;

static FeOnnxSlots onnx_slots(FeOpType op, int is_output) {
    static const char *const x[]       = {"X"};
    static const char *const y[]       = {"Y"};
    static const char *const ab[]      = {"A", "B"};
    static const char *const gemm[]    = {"A", "B", "C"};
    static const char *const conv[]    = {"X", "W", "B"};
    static const char *const bn_in[]   = {"X", "scale", "B", "input_mean",
                                          "input_var"};
    static const char *const bn_out[]  = {"Y", "running_mean", "running_var"};
    static const char *const ln_in[]   = {"X", "Scale", "B"};
    static const char *const ln_out[]  = {"Y", "Mean", "InvStdDev"};
    static const char *const gn_in[]   = {"X", "scale", "bias"};
    static const char *const mp_out[]  = {"Y", "Indices"};
#define SLOTS(arr, opt) ((FeOnnxSlots){ arr, (int)(sizeof arr / sizeof *arr), opt })
    if (is_output) {
        switch (op) {
            case FE_OP_BATCHNORM:      return SLOTS(bn_out, 1);
            case FE_OP_LAYERNORM:      return SLOTS(ln_out, 1);
            case FE_OP_MAXPOOL:        return SLOTS(mp_out, 1);
            default:                   return SLOTS(y, 1);
        }
    }
    switch (op) {
        case FE_OP_LINEAR:         return SLOTS(gemm, 2);
        case FE_OP_CONV1D:
        case FE_OP_CONV2D:         return SLOTS(conv, 2);
        case FE_OP_BATCHNORM:      return SLOTS(bn_in, 5);
        case FE_OP_LAYERNORM:      return SLOTS(ln_in, 2);
        case FE_OP_GROUPNORM:      return SLOTS(gn_in, 3);
        case FE_OP_MATMUL:
        case FE_OP_ADD:
        case FE_OP_SUB:
        case FE_OP_MUL:
        case FE_OP_DIV:
        case FE_OP_POW:            return SLOTS(ab, 2);
        default:                   return SLOTS(x, 1);
    }
#undef SLOTS
}

/*
 * Resolve the "" (omitted) entries of a node's input or output list:
 *   - an empty required slot is refused;
 *   - trailing empty optional slots are dropped, which is exactly how a
 *     node that never listed them is represented;
 *   - outputs only: a named output after output 0 is refused. Every
 *     Ferrite kernel writes exactly one output (outputs[0]); a named
 *     optional output such as LayerNormalization's Mean or MaxPool's
 *     Indices would be a tensor nothing ever writes;
 *   - an empty optional slot followed by a present one is refused: Ferrite
 *     node slots are positional, so the gap cannot be stored without
 *     moving every later slot into the wrong position, and no Ferrite
 *     kernel has a way to receive it.
 * On success no FE_SLOT_ABSENT remains in slots[0 .. *n).
 */
static FeStatus resolve_omitted_slots(FeOpType op, const char *op_str,
                                      const char *node_name, int is_output,
                                      int *slots, int *n) {
    const char  *what = is_output ? "output" : "input";
    FeOnnxSlots  sig  = onnx_slots(op, is_output);
    char         nb[2][16];

    for (int k = 0; k < *n; k++) {
        if (slots[k] != FE_SLOT_ABSENT || k >= sig.opt_from) continue;
        fprintf(stderr, "ONNX: %s '%s': %s %d (%s) is required, but its "
                "name is empty\n", op_str, node_name, what, k,
                k < sig.n_names ? sig.names[k] : "?");
        return FE_ERR_SHAPE;
    }

    while (*n > 0 && slots[*n - 1] == FE_SLOT_ABSENT) (*n)--;

    if (is_output) {
        for (int k = 1; k < *n; k++) {
            if (slots[k] == FE_SLOT_ABSENT) continue;
            const char *kn = k < sig.n_names ? sig.names[k] : NULL;
            if (!kn) { snprintf(nb[0], sizeof nb[0], "#%d", k); kn = nb[0]; }
            fprintf(stderr, "ONNX: %s '%s': output %d (%s) is requested, "
                    "but Ferrite computes only output 0 (%s) of this "
                    "operator; omit it (\"\") or drop it from the node\n",
                    op_str, node_name, k, kn, sig.names[0]);
            return FE_ERR_SHAPE;
        }
    }

    for (int k = 0; k < *n; k++) {
        if (slots[k] != FE_SLOT_ABSENT) continue;
        int p = k + 1;
        while (slots[p] == FE_SLOT_ABSENT) p++;     /* p < *n: trimmed */
        const char *kn = k < sig.n_names ? sig.names[k] : NULL;
        const char *pn = p < sig.n_names ? sig.names[p] : NULL;
        if (!kn) { snprintf(nb[0], sizeof nb[0], "#%d", k); kn = nb[0]; }
        if (!pn) { snprintf(nb[1], sizeof nb[1], "#%d", p); pn = nb[1]; }
        fprintf(stderr, "ONNX: %s '%s': optional %s %d (%s) is omitted "
                "but %s %d (%s) is given; Ferrite cannot represent an "
                "omitted %s before a present one for this operator\n",
                op_str, node_name, what, k, kn, what, p, pn, what);
        return FE_ERR_SHAPE;
    }
    return FE_OK;
}

/*
 * Every supported operator has a fixed input count, apart from a few
 * optional trailing inputs. A node with too few used to read registry
 * entry 0 in place of the missing one (Add(x) computed x + tensor 0), and
 * extra inputs were ignored.
 */
static FeStatus check_arity(FeOpType op, const char *op_str,
                            const char *node_name, int n_in, int n_out) {
    int lo = 1, hi = 1;
    switch (op) {
        case FE_OP_MATMUL: case FE_OP_ADD: case FE_OP_SUB: case FE_OP_MUL:
        case FE_OP_DIV: case FE_OP_POW:
            lo = hi = 2; break;
        case FE_OP_LINEAR: case FE_OP_CONV1D: case FE_OP_CONV2D:
        case FE_OP_LAYERNORM:                    /* bias checked by itself */
            lo = 2; hi = 3; break;
        case FE_OP_GROUPNORM: lo = hi = 3; break;
        case FE_OP_BATCHNORM: lo = hi = 5; break;
        default: break;
    }
    if (n_in < lo || n_in > hi) {
        fprintf(stderr, "ONNX: %s '%s': expected %d%s input(s), got %d\n",
                op_str, node_name, lo, hi > lo ? " or 3" : "", n_in);
        return FE_ERR_SHAPE;
    }
    if (n_out < 1) {
        fprintf(stderr, "ONNX: %s '%s' has no output\n", op_str, node_name);
        return FE_ERR_SHAPE;
    }
    return FE_OK;
}

static FeStatus attr_reject(const char *op_str, const char *node_name,
                            const char *why) {
    fprintf(stderr, "ONNX: %s '%s': %s\n", op_str, node_name, why);
    return FE_ERR_SHAPE;
}

/*
 * Attributes that change the result but that no Ferrite kernel implements.
 * Each was once ignored (some with a warning), so the model loaded and
 * computed something else. A value equal to the operator's default changes
 * nothing and is accepted.
 */
static FeStatus check_node_attrs(FeOpType op, const char *op_str,
                                 const char *node_name,
                                 const FeAttr *attrs, int n_attrs) {
    const int conv = op == FE_OP_CONV1D || op == FE_OP_CONV2D;
    const int pool = op == FE_OP_MAXPOOL || op == FE_OP_AVGPOOL;
    const FeAttr *a;
#define ATTR(name) (a = find_attr(attrs, n_attrs, (name)))
    if (conv || pool) {
        static const char *const pos[] = {"kernel_shape", "strides",
                                          "dilations", "pads"};
        for (int p = 0; p < 4; p++) {
            if (!ATTR(pos[p])) continue;
            for (int k = 0; k < a->n_ints; k++) {
                if (a->ints[k] >= (p < 3 ? 1 : 0)) continue;
                fprintf(stderr, "ONNX: %s '%s': %s holds %d; values must be "
                        "at least %d\n", op_str, node_name, pos[p],
                        a->ints[k], p < 3 ? 1 : 0);
                return FE_ERR_SHAPE;
            }
        }
        if (ATTR("kernel_shape") && a->n_ints > 2)
            return attr_reject(op_str, node_name,
                               "only 1-D and 2-D kernels are supported");
    }
    if (conv && ATTR("group") && a->has_i && a->int_val < 1)
        return attr_reject(op_str, node_name, "group must be at least 1");
    if (pool) {
        if (ATTR("kernel_shape") && a->n_ints == 1)
            return attr_reject(op_str, node_name,
                               "1-D pooling is not supported");
        if (ATTR("pads"))
            for (int k = 0; k < a->n_ints; k++)
                if (a->ints[k] != 0)
                    return attr_reject(op_str, node_name,
                                       "nonzero pads are not supported");
        if (ATTR("dilations"))
            for (int k = 0; k < a->n_ints; k++)
                if (a->ints[k] != 1)
                    return attr_reject(op_str, node_name,
                                       "dilations other than 1 are not "
                                       "supported");
        if (ATTR("ceil_mode") && a->int_val != 0)
            return attr_reject(op_str, node_name,
                               "ceil_mode=1 is not supported");
        if (ATTR("auto_pad") &&
            !(a->has_s == 1 && (strcmp(a->str_val, "NOTSET") == 0 ||
                                strcmp(a->str_val, "VALID") == 0)))
            return attr_reject(op_str, node_name,
                               "auto_pad other than NOTSET or VALID is not "
                               "supported");
    }
    if (op == FE_OP_TRANSPOSE && ATTR("perm") &&
        !(a->n_ints == 2 && a->ints[0] == 1 && a->ints[1] == 0))
        return attr_reject(op_str, node_name, "only the 2-D transpose "
                           "(perm=[1,0]) is supported");
    if (op == FE_OP_BATCHNORM && ATTR("training_mode") && a->int_val != 0)
        return attr_reject(op_str, node_name,
                           "training_mode=1 is not supported");
    if (op == FE_OP_SWISH && ATTR("alpha") && a->float_val != 1.0f)
        return attr_reject(op_str, node_name,
                           "alpha other than 1 is not supported");
    if (op == FE_OP_FLATTEN && ATTR("axis") &&
        (a->int_val > FERRITE_MAX_DIMS || a->int_val < -FERRITE_MAX_DIMS))
        return attr_reject(op_str, node_name, "axis is out of range");
#undef ATTR
    return FE_OK;
}

/*
 * Conv auto_pad. SAME_UPPER / SAME_LOWER pad so that the output length is
 * ceil(input / stride). With stride 1 and an odd kernel that is (k - 1) / 2
 * on both sides whatever the input, which the kernels can do; every other
 * case needs a per-side pad computed from the input and is refused.
 */
static FeStatus apply_conv_auto_pad(FeNode *node, const char *op_str,
                                    const char *node_name,
                                    const FeAttr *attrs, int n_attrs) {
    const FeAttr *a = find_attr(attrs, n_attrs, "auto_pad");
    if (!a || (a->has_s == 1 && strcmp(a->str_val, "NOTSET") == 0))
        return FE_OK;
    const int two_d = node->op == FE_OP_CONV2D;
    if (a->has_s == 1 && strcmp(a->str_val, "VALID") == 0) {
        if (two_d) node->attrs.conv2d.pad_h = node->attrs.conv2d.pad_w = 0;
        else       node->attrs.conv1d.pad = 0;
        return FE_OK;
    }
    const FeAttr *k = find_attr(attrs, n_attrs, "kernel_shape");
    const FeAttr *s = find_attr(attrs, n_attrs, "strides");
    int ok = a->has_s == 1 && (strcmp(a->str_val, "SAME_UPPER") == 0 ||
                               strcmp(a->str_val, "SAME_LOWER") == 0) &&
             k && k->n_ints == (two_d ? 2 : 1);
    for (int i = 0; ok && i < k->n_ints; i++) ok = k->ints[i] % 2 == 1;
    for (int i = 0; ok && s && i < s->n_ints; i++) ok = s->ints[i] == 1;
    if (!ok)
        return attr_reject(op_str, node_name, "this auto_pad is not "
                           "supported (SAME_* needs an explicit odd "
                           "kernel_shape and stride 1)");
    if (two_d) {
        node->attrs.conv2d.pad_h = (k->ints[0] - 1) / 2;
        node->attrs.conv2d.pad_w = (k->ints[1] - 1) / 2;
    } else {
        node->attrs.conv1d.pad = (k->ints[0] - 1) / 2;
    }
    return FE_OK;
}

/*
 * Capacity check, run on a copy of the reader before any slot is copied.
 * A node needs as many input (output) slots as its last non-empty input
 * (output) position + 1: trailing "" entries need no slot, since they are
 * dropped anyway. A node needing more than FE_MAX_NODE_INPUTS /
 * FE_MAX_NODE_OUTPUTS is refused here instead of having its later slots
 * silently cut off.
 */
static FeStatus check_node_capacity(const FePbReader *node_r) {
    FePbReader r = *node_r;
    char node_name[FE_NAME_LEN] = {0};
    char op_str   [FE_NAME_LEN] = {0};
    int  n_in = 0, n_out = 0, need_in = 0, need_out = 0;

    while (!fe_pb_done(&r)) {
        int field, wtype;
        if (!fe_pb_tag(&r, &field, &wtype)) break;
        if (field == 1 || field == 2) {
            const unsigned char *d;
            size_t len;
            if (!fe_pb_bytes(&r, &d, &len)) break;  /* parse_node reports */
            if (field == 1) { n_in++;  if (len > 0) need_in  = n_in;  }
            else            { n_out++; if (len > 0) need_out = n_out; }
        } else if (field == 3) {
            pb_string(&r, node_name, FE_NAME_LEN);
        } else if (field == 4) {
            pb_string(&r, op_str, FE_NAME_LEN);
        } else {
            fe_pb_skip(&r, wtype);
        }
    }
    if (need_in <= FE_MAX_NODE_INPUTS && need_out <= FE_MAX_NODE_OUTPUTS)
        return FE_OK;
    fprintf(stderr, "ONNX: %s '%s': node lists %d input(s) and %d "
            "output(s); Ferrite nodes hold at most %d inputs and %d "
            "outputs (FE_MAX_NODE_INPUTS / FE_MAX_NODE_OUTPUTS)\n",
            op_str, node_name[0] ? node_name : op_str, need_in, need_out,
            FE_MAX_NODE_INPUTS, FE_MAX_NODE_OUTPUTS);
    return FE_ERR_SHAPE;
}

static FeStatus parse_node(FePbReader *r, FeGraph *g, FeOnnxCtx *ctx) {
    char     domain   [FE_NAME_LEN] = {0};
    char     node_name[FE_NAME_LEN] = {0};
    char     op_str   [FE_NAME_LEN] = {0};
    int      inputs [FE_MAX_NODE_INPUTS];
    int      outputs[FE_MAX_NODE_OUTPUTS];
    int      n_in = 0, n_out = 0;
    FeAttr   attrs[FE_MAX_ATTRIBUTES];
    int      n_attrs = 0;
    int      kernel_dims = 0;

    if (check_node_capacity(r) != FE_OK) return FE_ERR_SHAPE;

    while (!fe_pb_done(r)) {
        int field, wtype;
        if (!fe_pb_tag(r, &field, &wtype)) break;

        switch (field) {
            case 1: {
                char tname[FE_NAME_LEN];
                if (pb_name(r, tname) != FE_OK) return FE_ERR_SHAPE;
                if (n_in < FE_MAX_NODE_INPUTS) {
                    /* "" is ONNX's spelling of an omitted optional input.
                     * It names no tensor, so nothing is registered. */
                    if (tname[0] == '\0') {
                        inputs[n_in++] = FE_SLOT_ABSENT;
                        break;
                    }
                    int t = find_or_add_tensor(g, tname);
                    if (t < 0) return FE_ERR_NOMEM;   /* registry exhausted */
                    inputs[n_in++] = t;
                }
                break;
            }
            case 2: {
                char tname[FE_NAME_LEN];
                if (pb_name(r, tname) != FE_OK) return FE_ERR_SHAPE;
                if (n_out < FE_MAX_NODE_OUTPUTS) {
                    /* "" is an omitted optional output: never a tensor. */
                    if (tname[0] == '\0') {
                        outputs[n_out++] = FE_SLOT_ABSENT;
                        break;
                    }
                    int t = find_or_add_tensor(g, tname);
                    if (t < 0) return FE_ERR_NOMEM;   /* registry exhausted */
                    outputs[n_out++] = t;
                }
                break;
            }
            case 3: pb_string(r, node_name, FE_NAME_LEN); break;
            case 4: pb_string(r, op_str,    FE_NAME_LEN); break;
            case 5: {
                const unsigned char *attr_data;
                size_t attr_len;
                if (!fe_pb_bytes(r, &attr_data, &attr_len)) break;
                if (n_attrs >= FE_MAX_ATTRIBUTES) {
                    fprintf(stderr, "ONNX: node '%s' has more than %d "
                            "attributes\n", node_name, FE_MAX_ATTRIBUTES);
                    return FE_ERR_SHAPE;
                }
                {
                    FePbReader ar;
                    fe_pb_init(&ar, attr_data, attr_len);
                    parse_attr(&ar, &attrs[n_attrs]);
                    if (pb_check_reader(&ar, "AttributeProto") != FE_OK)
                        return FE_ERR_SHAPE;
                    if (attrs[n_attrs].ints_lossy &&
                        attr_ints_used(&attrs[n_attrs])) {
                        fprintf(stderr, "ONNX: attribute '%s' has more than "
                                "%d values or a value outside the int range; "
                                "it cannot be represented exactly\n",
                                attrs[n_attrs].name, FE_ATTR_MAX_INTS);
                        return FE_ERR_SHAPE;
                    }
                    if (strcmp(attrs[n_attrs].name, "kernel_shape") == 0)
                        kernel_dims = attrs[n_attrs].n_ints;
                    n_attrs++;
                }
                break;
            }
            case 7: pb_string(r, domain, FE_NAME_LEN); break;
            default: fe_pb_skip(r, wtype); break;
        }
    }
    /* A truncated or mis-framed field would otherwise drop every later
     * input, output or attribute (transB, say) without a word. */
    if (pb_check_reader(r, "NodeProto") != FE_OK) return FE_ERR_SHAPE;

    FeOpType op = op_type_from_string(op_str);
    if ((int)op == -1) {
        fprintf(stderr, "ONNX: unsupported op '%s'\n", op_str);
        return FE_ERR_SHAPE;
    }

    /* The same op_type in another domain is another operator. Contrib
     * operators (com.microsoft) that share a standard name, such as Gelu,
     * share its meaning. */
    if (domain[0] && strcmp(domain, "ai.onnx") != 0 &&
        strcmp(domain, "com.microsoft") != 0) {
        fprintf(stderr, "ONNX: unsupported op '%s' of domain '%s'\n",
                op_str, domain);
        return FE_ERR_SHAPE;
    }

    /* ONNX "Conv" is N-D; pick 1D or 2D from kernel_shape's rank. That
     * attribute is optional: without it, strides, dilations or pads (two per
     * axis) give the rank, and failing those the weight does, once loaded
     * (resolve_convs). */
    int conv_rank_open = 0;
    if (op == FE_OP_CONV1D) {
        const FeAttr *a;
        if (!kernel_dims && ((a = find_attr(attrs, n_attrs, "strides")) ||
                             (a = find_attr(attrs, n_attrs, "dilations"))))
            kernel_dims = a->n_ints;
        if (!kernel_dims && (a = find_attr(attrs, n_attrs, "pads")))
            kernel_dims = a->n_ints / 2;
        conv_rank_open = kernel_dims == 0;
        if (kernel_dims >= 2) op = FE_OP_CONV2D;
    }

    if (node_name[0] == '\0') snprintf(node_name, FE_NAME_LEN, "%s", op_str);

    /* com.microsoft MultiHeadAttention takes activations (query, key,
     * value), a 1-D packed projection bias, masks and past state; the
     * projections themselves happen outside the op. Ferrite's MHA kernel
     * takes (x, Wq, Wk, Wv, Wo) and does the projections itself. Feeding
     * one to the other would treat key/value/bias as weight matrices, so
     * the ONNX op is refused rather than mis-executed. */
    if (op == FE_OP_MULTIHEAD_ATTN) {
        fprintf(stderr, "ONNX: MultiHeadAttention '%s': not supported. The "
                "com.microsoft operator's inputs (query, key, value, bias, "
                "key_padding_mask, ...) do not match Ferrite's attention "
                "kernel (x, Wq, Wk, Wv, Wo)\n", node_name);
        return FE_ERR_SHAPE;
    }

    /* Omitted ("") inputs and outputs, judged against the operator's own
     * ONNX signature. */
    if (resolve_omitted_slots(op, op_str, node_name, 0, inputs, &n_in)
            != FE_OK ||
        resolve_omitted_slots(op, op_str, node_name, 1, outputs, &n_out)
            != FE_OK)
        return FE_ERR_SHAPE;

    if (check_arity(op, op_str, node_name, n_in, n_out) != FE_OK ||
        check_node_attrs(op, op_str, node_name, attrs, n_attrs) != FE_OK)
        return FE_ERR_SHAPE;

    /* ONNX Gelu (opset 20): approximate = "none" (the default, exact erf
     * form) or "tanh". Every Gelu used to run the tanh form, so an exported
     * nn.GELU() was off by up to 4.7e-4 per layer without a word. Anything
     * else is refused here, before the node exists, rather than guessed. */
    if (op == FE_OP_GELU) {
        const FeAttr *ap = NULL;
        for (int i = 0; i < n_attrs; i++)
            if (strcmp(attrs[i].name, "approximate") == 0) ap = &attrs[i];
        if (!ap || (ap->has_s == 1 && strcmp(ap->str_val, "none") == 0)) {
            op = FE_OP_GELU_ERF;
        } else if (!(ap->has_s == 1 && strcmp(ap->str_val, "tanh") == 0)) {
            fprintf(stderr, "ONNX: Gelu '%s': unsupported approximate=%s%s%s"
                    " (expected \"none\" or \"tanh\")\n", node_name,
                    ap->has_s == 1 ? "\"" : "",
                    ap->has_s == 1 ? ap->str_val
                                   : ap->has_s ? "(over-long string)"
                                               : "(not a string)",
                    ap->has_s == 1 ? "\"" : "");
            return FE_ERR_SHAPE;
        }
    }

    int idx = fe_graph_add_node(g, node_name, op,
                                 inputs, n_in, outputs, n_out);
    if (idx < 0) {
        fprintf(stderr,
                "ONNX: graph node limit of %d reached while adding '%s' "
                "— raise FE_MAX_NODES to load this model\n",
                FE_MAX_NODES, node_name[0] ? node_name : op_str);
        return FE_ERR_NOMEM;
    }

    FeNode *node = &g->nodes[idx];

    /* Per-op default attribute values (attrs union is zeroed at init). */
    switch (op) {
        case FE_OP_CONV2D:
            node->attrs.conv2d.stride_h = 1;
            node->attrs.conv2d.stride_w = 1;
            break;
        case FE_OP_MAXPOOL:
        case FE_OP_AVGPOOL:
            node->attrs.pool.sh = 1;
            node->attrs.pool.sw = 1;
            break;
        case FE_OP_LEAKY_RELU:
            node->attrs.leaky_relu.negative_slope = 0.01f;
            break;
        case FE_OP_ELU:
            node->attrs.elu.alpha = 1.0f;
            break;
        case FE_OP_SOFTMAX:
            /* ONNX opset-13 default. -1 also encodes "no axis attribute",
             * which is exactly what the engine does (last axis). */
            node->attrs.softmax.axis = -1;
            break;
        case FE_OP_BATCHNORM:
            node->attrs.batchnorm.eps = 1e-5f;
            break;
        case FE_OP_LAYERNORM:
            node->attrs.layernorm.eps = 1e-5f;
            break;
        case FE_OP_GROUPNORM:
            node->attrs.groupnorm.eps = 1e-5f;
            break;
        case FE_OP_LINEAR:
            /* ONNX Gemm defaults. The union is zeroed, which would read as
             * alpha = beta = 0 (Y = 0) if left alone. */
            node->attrs.gemm.transA = 0;
            node->attrs.gemm.transB = 0;
            node->attrs.gemm.alpha  = 1.0f;
            node->attrs.gemm.beta   = 1.0f;
            break;
        default: break;
    }

    for (int i = 0; i < n_attrs; i++)
        apply_attr(node, op, &attrs[i]);

    if (op == FE_OP_CONV1D || op == FE_OP_CONV2D) {
        if (apply_conv_auto_pad(node, op_str, node_name, attrs, n_attrs)
                != FE_OK)
            return FE_ERR_SHAPE;
        const FeAttr *k = find_attr(attrs, n_attrs, "kernel_shape");
        for (int d = 0; k && d < k->n_ints && d < 2; d++)
            ctx->conv_kernel[idx][d] = k->ints[d];
        ctx->conv_rank_open[idx] = (unsigned char)conv_rank_open;
    }
    if (op == FE_OP_SOFTMAX)
        ctx->softmax_no_axis[idx] = !find_attr(attrs, n_attrs, "axis");
    if (op == FE_OP_LAYERNORM) {
        const FeAttr *ax = find_attr(attrs, n_attrs, "axis");
        ctx->ln_axis[idx] = ax && ax->has_i ? ax->int_val : -1;
    }

    /* Gemm attributes change the result, so none may be ignored. */
    if (op == FE_OP_LINEAR) {
        for (int i = 0; i < n_attrs; i++) {
            const FeAttr *a = &attrs[i];
            int is_f = strcmp(a->name, "alpha") == 0 ||
                       strcmp(a->name, "beta") == 0;
            int is_i = strcmp(a->name, "transA") == 0 ||
                       strcmp(a->name, "transB") == 0;
            /* Gemm-1/6 'broadcast': C is unidirectionally broadcast in
             * every C shape canonicalize_gemm() accepts, so it does not
             * change the result. */
            if (strcmp(a->name, "broadcast") == 0) continue;
            if ((is_f && !a->has_f) || (is_i && !a->has_i)) {
                fprintf(stderr, "ONNX: Gemm '%s': attribute '%s' has the "
                        "wrong type (expected %s)\n", node_name, a->name,
                        is_f ? "float" : "int");
                return FE_ERR_SHAPE;
            }
            if (!is_f && !is_i) {
                fprintf(stderr, "ONNX: Gemm '%s': unsupported attribute "
                        "'%s'\n", node_name, a->name);
                return FE_ERR_SHAPE;
            }
        }
        if (!isfinite(node->attrs.gemm.alpha) ||
            !isfinite(node->attrs.gemm.beta)) {
            fprintf(stderr, "ONNX: Gemm '%s': non-finite alpha=%g or "
                    "beta=%g is not supported\n", node_name,
                    (double)node->attrs.gemm.alpha,
                    (double)node->attrs.gemm.beta);
            return FE_ERR_SHAPE;
        }
        if (node->attrs.gemm.transA) {
            fprintf(stderr, "ONNX: Gemm '%s': transA=1 is not supported\n",
                    node_name);
            return FE_ERR_SHAPE;
        }
    }

    /* Required attributes and inputs must be present — fail loudly. */
    static const char *const bad_why[] = {
        "", "dilations other than 1", "asymmetric padding" };
    switch (op) {
        case FE_OP_CONV1D:
            if (node->attrs.conv1d.bad ||
                (node->attrs.conv1d.groups > 1 && !conv_rank_open)) {
                fprintf(stderr, "ONNX: Conv '%s': unsupported %s\n",
                        node_name, node->attrs.conv1d.bad
                            ? bad_why[node->attrs.conv1d.bad]
                            : "grouped 1-D convolution");
                return FE_ERR_SHAPE;
            }
            break;
        case FE_OP_CONV2D:
            if (node->attrs.conv2d.bad) {
                fprintf(stderr, "ONNX: Conv '%s': unsupported %s\n",
                        node_name, bad_why[node->attrs.conv2d.bad]);
                return FE_ERR_SHAPE;
            }
            /* group > 1 is only supported as depthwise; check_depthwise()
             * confirms group == channels once the weights are loaded. */
            if (node->attrs.conv2d.groups > 1) node->op = FE_OP_DWCONV2D;
            break;
        case FE_OP_MAXPOOL:
        case FE_OP_AVGPOOL:
            if (node->attrs.pool.kh == 0 || node->attrs.pool.kw == 0) {
                fprintf(stderr, "ONNX: %s missing required 'kernel_shape'\n",
                        op_str);
                return FE_ERR_SHAPE;
            }
            break;
        case FE_OP_GROUPNORM:
            if (node->attrs.groupnorm.groups <= 0) {
                fprintf(stderr, "ONNX: GroupNormalization missing required "
                        "'num_groups'\n");
                return FE_ERR_SHAPE;
            }
            break;
        default: break;
    }

    /* Gemm: A and B are required, C is optional (opset >= 11). A missing C
     * becomes a zero bias in canonicalize_gemm(). The norm ops have
     * optional extra ONNX inputs (bias / beta) that our kernels require —
     * refuse without them. */
    if (op == FE_OP_LINEAR && (n_in < 2 || n_in > 3)) {
        fprintf(stderr, "ONNX: Gemm '%s': expected inputs A, B and an "
                "optional C, got %d non-empty input(s)\n", node_name, n_in);
        return FE_ERR_SHAPE;
    }
    if ((op == FE_OP_LAYERNORM || op == FE_OP_GROUPNORM) && n_in < 3) {
        fprintf(stderr, "ONNX: %s requires a bias (B) input\n", op_str);
        return FE_ERR_SHAPE;
    }
    if (op == FE_OP_BATCHNORM && n_in != 5) {
        fprintf(stderr, "ONNX: BatchNormalization requires 5 inputs\n");
        return FE_ERR_SHAPE;
    }

    return FE_OK;
}

/* ------------------------------------------------------------------ */
/* Parse ValueInfoProto (graph inputs / outputs / value_info)          */
/* ------------------------------------------------------------------ */

/*
 * GraphProto fields 11 (input), 12 (output) and 13 (value_info) are all
 * repeated ValueInfoProto describing a tensor's name and shape:
 *
 *   ValueInfoProto: name = 1, type = 2 (TypeProto)
 *   TypeProto:      tensor_type = 1 (TypeProto.Tensor)
 *   Tensor:         elem_type = 1, shape = 2 (TensorShapeProto)
 *   TensorShape:    dim = 1 (repeated Dimension)
 *   Dimension:      dim_value = 1 (int64), dim_param = 2 (string)
 *
 * Shapes are filled into the tensor registry. A dim_param (dynamic
 * dimension) parses as 0, preserving the graph's "shape unknown, fill
 * later" contract used by the runtime's infer_shapes. So do an empty
 * Dimension and an explicit dim_value of 0.
 *
 * D1: dim_value is an int64. It used to be cast straight to int, so
 * 2^32 + 3 loaded as a static 3 (a wrong model that planned and ran), 2^32
 * as a symbolic 0, and a truncated varint as 0. A dimension is now refused
 * unless it is a well-formed varint in [0, INT_MAX], checked on the full
 * 64-bit value before it is narrowed.
 */

/* Format the int64 that a dim_value's raw varint encodes, without an
 * implementation-defined uint64 -> int64 conversion. */
static long long dim_as_int64(uint64_t raw) {
    if (raw <= (uint64_t)LLONG_MAX) return (long long)raw;
    return -(long long)(~raw) - 1;           /* ~raw <= LLONG_MAX here */
}

/* Parse one TensorShapeProto.Dimension. On success *out is the extent, or 0
 * for a symbolic (dim_param), empty or explicit-zero dimension. On failure
 * writes a reason to err and returns FE_ERR_SHAPE; *out is not touched. */
static FeStatus parse_dimension(const unsigned char *dd, size_t dl, int index,
                                int *out, char *err, size_t cap) {
    FePbReader dr;
    fe_pb_init(&dr, dd, dl);
    int dim_val = 0;
    while (!fe_pb_done(&dr)) {
        int df, dwt;
        if (!fe_pb_tag(&dr, &df, &dwt)) break;
        if (df != 1) {
            fe_pb_skip(&dr, dwt);            /* dim_param, denotation, ... */
            continue;
        }
        if (dwt != 0) {
            snprintf(err, cap, "dimension %d: dim_value has wire type %d; "
                     "expected 0 (varint)", index, dwt);
            return FE_ERR_SHAPE;
        }
        uint64_t raw = fe_pb_varint(&dr);
        if (dr.err) break;                   /* reported below */
        if (raw > (uint64_t)INT_MAX) {
            long long v = dim_as_int64(raw);
            snprintf(err, cap, "dimension %d: dim_value %lld is %s; each "
                     "dimension must be between 0 and %d", index, v,
                     v < 0 ? "negative" : "out of range", INT_MAX);
            return FE_ERR_SHAPE;
        }
        dim_val = (int)raw;                  /* in [0, INT_MAX]: exact */
    }
    if (dr.err) {
        snprintf(err, cap, "dimension %d is malformed: a field is truncated "
                 "or has an invalid wire type or field number", index);
        return FE_ERR_SHAPE;
    }
    *out = dim_val;
    return FE_OK;
}

static FeStatus parse_value_info(FePbReader *r, FeGraph *g,
                                 FeOnnxCtx *ctx, unsigned io_flag) {
    char name[FE_NAME_LEN] = {0};
    int  dims[FERRITE_MAX_DIMS];
    int  ndim = 0;
    int  have_shape = 0;
    /* First malformed-shape reason. The name may come after the type, so
     * the message is printed once the whole ValueInfoProto is read. */
    char derr[160] = "";

    while (!fe_pb_done(r)) {
        int field, wtype;
        if (!fe_pb_tag(r, &field, &wtype)) break;

        switch (field) {
            case 1:
                if (pb_name(r, name) != FE_OK) return FE_ERR_SHAPE;
                break;
            case 2: {
                /* TypeProto */
                const unsigned char *td; size_t tl;
                if (!fe_pb_bytes(r, &td, &tl)) break;
                /* D1: every nested reader's err is checked and the message
                 * fields on the path to a dim must be length-delimited; a
                 * failure used to end the loop silently, dropping or
                 * zeroing dims. */
                FePbReader tr;
                fe_pb_init(&tr, td, tl);
                while (!fe_pb_done(&tr) && !derr[0]) {
                    int tf, twt;
                    if (!fe_pb_tag(&tr, &tf, &twt)) break;
                    if (tf == 1) {
                        /* tensor_type */
                        if (twt != 2) {
                            snprintf(derr, sizeof derr, "TypeProto."
                                     "tensor_type has wire type %d; "
                                     "expected 2 (length-delimited)", twt);
                            break;
                        }
                        const unsigned char *ts; size_t sl;
                        if (!fe_pb_bytes(&tr, &ts, &sl)) break;
                        FePbReader sr;
                        fe_pb_init(&sr, ts, sl);
                        while (!fe_pb_done(&sr) && !derr[0]) {
                            int sf, swt;
                            if (!fe_pb_tag(&sr, &sf, &swt)) break;
                            if (sf == 2) {
                                /* shape */
                                if (swt != 2) {
                                    snprintf(derr, sizeof derr, "TypeProto."
                                             "Tensor.shape has wire type %d; "
                                             "expected 2 (length-delimited)",
                                             swt);
                                    break;
                                }
                                const unsigned char *sh; size_t hl;
                                if (!fe_pb_bytes(&sr, &sh, &hl)) break;
                                FePbReader hr;
                                fe_pb_init(&hr, sh, hl);
                                while (!fe_pb_done(&hr) && !derr[0]) {
                                    int hf, hwt;
                                    if (!fe_pb_tag(&hr, &hf, &hwt)) break;
                                    if (hf == 1) {
                                        /* dim */
                                        if (hwt != 2) {
                                            snprintf(derr, sizeof derr,
                                                "dimension %d has wire type "
                                                "%d; expected 2 "
                                                "(length-delimited)",
                                                ndim, hwt);
                                            break;
                                        }
                                        const unsigned char *dd; size_t dl;
                                        if (!fe_pb_bytes(&hr, &dd, &dl)) break;
                                        int dim_val = 0;
                                        if (parse_dimension(dd, dl, ndim,
                                                &dim_val, derr, sizeof derr)
                                                != FE_OK)
                                            break;
                                        if (ndim >= FERRITE_MAX_DIMS) {
                                            fprintf(stderr,
                                                "ONNX: tensor '%s' declares more "
                                                "than %d dimensions — raise "
                                                "FERRITE_MAX_DIMS to load this "
                                                "model\n",
                                                name[0] ? name : "(unnamed)",
                                                FERRITE_MAX_DIMS);
                                            return FE_ERR_SHAPE;
                                        }
                                        dims[ndim++] = dim_val;
                                    } else {
                                        fe_pb_skip(&hr, hwt);
                                    }
                                }
                                if (!derr[0] && hr.err)
                                    snprintf(derr, sizeof derr,
                                             "malformed TensorShapeProto: a "
                                             "field is truncated or has an "
                                             "invalid wire type or field "
                                             "number");
                                have_shape = 1;
                            } else {
                                fe_pb_skip(&sr, swt);
                            }
                        }
                        if (!derr[0] && sr.err)
                            snprintf(derr, sizeof derr,
                                     "malformed TypeProto.Tensor: a field is "
                                     "truncated or has an invalid wire type "
                                     "or field number");
                    } else {
                        fe_pb_skip(&tr, twt);
                    }
                }
                if (!derr[0] && tr.err)
                    snprintf(derr, sizeof derr,
                             "malformed TypeProto: a field is truncated or "
                             "has an invalid wire type or field number");
                break;
            }
            default: fe_pb_skip(r, wtype); break;
        }
    }
    if (derr[0]) {
        fprintf(stderr, "ONNX: tensor '%s': %s\n",
                name[0] ? name : "(unnamed)", derr);
        return FE_ERR_SHAPE;
    }
    if (pb_check_reader(r, "ValueInfoProto") != FE_OK) return FE_ERR_SHAPE;

    /* Fill the graph entry for this name. */
    if (name[0] != '\0') {
        int tidx = find_or_add_tensor(g, name);
        if (tidx < 0) return FE_ERR_NOMEM;
        FeTensorEntry *e = &g->tensors[tidx];
        ctx->io[tidx] |= (unsigned char)io_flag;
        if (have_shape && ndim > 0) {
            if (e->is_weight && e->tensor) {
                /* An initializer's dims are authoritative: a declaration
                 * may leave dims symbolic (0) but must not overwrite them
                 * (the registry would then disagree with the data). */
                FeStatus ds = check_declared_shape(name, e->tensor->ndim,
                                                   e->tensor->shape,
                                                   ndim, dims);
                if (ds != FE_OK) return ds;
            } else {
                e->ndim = ndim;
                memcpy(e->shape, dims, ndim * sizeof(int));
            }
        }
    }

    return FE_OK;
}

static FeStatus parse_graph(FePbReader *r, FeGraph *g,
                              FeArena *weight_arena, FeOnnxCtx *ctx) {
    while (!fe_pb_done(r)) {
        int field, wtype;
        if (!fe_pb_tag(r, &field, &wtype)) break;

        const unsigned char *sub_data;
        size_t               sub_len;

        switch (field) {
            case 1: { /* node */
                if (wtype != 2)
                    return pb_wire_type_error("GraphProto", "node", wtype);
                if (!fe_pb_bytes(r, &sub_data, &sub_len)) return FE_ERR_SHAPE;
                FePbReader sub;
                fe_pb_init(&sub, sub_data, sub_len);
                FeStatus s = parse_node(&sub, g, ctx);
                if (s != FE_OK) return s;
                break;
            }
            case 5: { /* initializer — weight tensor */
                if (wtype != 2)
                    return pb_wire_type_error("GraphProto", "initializer",
                                              wtype);
                if (!fe_pb_bytes(r, &sub_data, &sub_len)) return FE_ERR_SHAPE;
                FePbReader sub;
                fe_pb_init(&sub, sub_data, sub_len);
                FeStatus s = parse_initializer(&sub, g, weight_arena, ctx);
                if (s != FE_OK) return s;
                break;
            }
            case 11: /* input — ValueInfoProto */
            case 12: /* output — ValueInfoProto */
            case 13: /* value_info — ValueInfoProto */
                if (wtype != 2)
                    return pb_wire_type_error("GraphProto",
                                              field == 11 ? "input" :
                                              field == 12 ? "output" :
                                                            "value_info",
                                              wtype);
                if (!fe_pb_bytes(r, &sub_data, &sub_len)) return FE_ERR_SHAPE;
                {
                    FePbReader sub;
                    fe_pb_init(&sub, sub_data, sub_len);
                    unsigned io = field == 11 ? FE_IO_GRAPH_INPUT
                                : field == 12 ? FE_IO_GRAPH_OUTPUT : 0;
                    FeStatus s = parse_value_info(&sub, g, ctx, io);
                    if (s != FE_OK) return s;
                }
                break;
            default:
                fe_pb_skip(r, wtype);   /* unknown field: forward-compatible */
                break;
        }
    }
    return pb_check_reader(r, "GraphProto");
}

/*
 * Settle each Conv's rank from its weight, and check a stated kernel_shape
 * against it. A Conv that states no rank at all (no kernel_shape, strides,
 * dilations or pads) has default attributes only, so it can still become a
 * 2-D one here.
 */
static FeStatus resolve_convs(FeGraph *g, const FeOnnxCtx *ctx) {
    for (int i = 0; i < g->n_nodes; i++) {
        FeNode *n = &g->nodes[i];
        if (n->op != FE_OP_CONV1D && n->op != FE_OP_CONV2D &&
            n->op != FE_OP_DWCONV2D) continue;
        const FeTensorEntry *w = &g->tensors[n->inputs[1]];
        if (!w->is_weight) continue;             /* computed: kernel checks */

        if (ctx->conv_rank_open[i]) {
            const int groups = n->attrs.conv1d.groups;
            if (w->ndim == 4) {
                memset(&n->attrs, 0, sizeof n->attrs);
                n->op = groups > 1 ? FE_OP_DWCONV2D : FE_OP_CONV2D;
                n->attrs.conv2d.stride_h = n->attrs.conv2d.stride_w = 1;
                n->attrs.conv2d.groups   = groups;
            } else if (groups > 1) {
                return attr_reject("Conv", n->name,
                                   "unsupported grouped 1-D convolution");
            }
        }
        const int spatial = n->op == FE_OP_CONV1D ? 1 : 2;
        int ok = w->ndim == spatial + 2;
        for (int d = 0; ok && d < spatial; d++)
            ok = ctx->conv_kernel[i][d] == 0 ||
                 ctx->conv_kernel[i][d] == w->shape[2 + d];
        if (!ok) {
            char s[96];
            fprintf(stderr, "ONNX: Conv '%s': weight '%s' of shape %s does "
                    "not match a %d-D kernel%s\n", n->name, w->name,
                    fmt_shape(s, sizeof s, w->ndim, w->shape), spatial,
                    ctx->conv_kernel[i][0] ? " of the stated kernel_shape"
                                           : "");
            return FE_ERR_SHAPE;
        }
    }
    return FE_OK;
}

/*
 * A grouped Conv was imported as depthwise; that is only right when there is
 * one group per channel -- weight [C, 1, KH, KW] with group == C. Any other
 * grouping is refused rather than computed wrongly.
 */
static FeStatus check_depthwise(const FeGraph *g) {
    for (int i = 0; i < g->n_nodes; i++) {
        const FeNode *n = &g->nodes[i];
        if (n->op != FE_OP_DWCONV2D) continue;
        const FeTensorEntry *w = &g->tensors[n->inputs[1]];
        if (w->ndim != 4 || w->shape[1] != 1 ||
            w->shape[0] != n->attrs.conv2d.groups) {
            fprintf(stderr, "ONNX: Conv '%s': group=%d is not depthwise "
                    "(only group == channels is supported)\n",
                    n->name, n->attrs.conv2d.groups);
            return FE_ERR_SHAPE;
        }
    }
    return FE_OK;
}

/* A node's input rank, or 0 while it is unknown. */
static int input_rank(const FeGraph *g, const FeNode *n) {
    const FeTensorEntry *in = &g->tensors[n->inputs[0]];
    return shape_unknown(in) ? 0 : in->ndim;
}

/*
 * Axis checks, run once shape inference has settled every rank it can: at
 * parse time a rank is usually unknown, and an axis that merely looks wrong
 * against an unresolved rank is the common case for valid models (axis=1 on
 * a rank-2 tensor is the last axis, not an unsupported one).
 *
 * Softmax: the kernel always reduces over the last axis, so any other axis
 * is refused. It used to be reported and then computed anyway. Before
 * opset 13 the default axis is 1, and Softmax normalises over all axes from
 * it on; that equals the last-axis form exactly when the axis is the last.
 * A positive axis with a rank still unknown is left to the kernel, which
 * refuses it if it turns out not to be the last.
 *
 * LayerNormalization: the kernel normalises over as many trailing axes as
 * Scale has. An axis that asks for more (Scale broadcast) is refused.
 *
 * Transpose: the kernel is 2-D. Flatten: the axis must lie in [-r, r]; shape
 * inference checks that only for an output with no declared shape.
 */
static FeStatus check_axes(FeGraph *g, const FeOnnxCtx *ctx) {
    for (int i = 0; i < g->n_nodes; i++) {
        FeNode *n = &g->nodes[i];
        const int rank = n->n_inputs > 0 ? input_rank(g, n) : 0;

        if (n->op == FE_OP_SOFTMAX) {
            int axis = n->attrs.softmax.axis;
            if (ctx->softmax_no_axis[i] && ctx->opset > 0 && ctx->opset < 13)
                axis = n->attrs.softmax.axis = 1;
            const int last = axis == -1 || (rank > 0 && axis == rank - 1);
            if (last || (rank == 0 && axis > 0)) {
                /* 0 reads as "unset" in the graph; -1 says the same. */
                if (axis == 0) n->attrs.softmax.axis = -1;
                continue;
            }
            fprintf(stderr, "ONNX: Softmax '%s': unsupported axis=%d", n->name,
                    axis);
            if (rank > 0) fprintf(stderr, " on a rank-%d tensor", rank);
            fprintf(stderr, " (only the last axis is supported)\n");
            return FE_ERR_SHAPE;
        }
        if (n->op == FE_OP_LAYERNORM) {
            const FeTensorEntry *sc = &g->tensors[n->inputs[1]];
            const int axis = ctx->ln_axis[i];
            const int dims = axis < 0 ? -axis : rank > 0 ? rank - axis : 0;
            if (shape_unknown(sc)) continue;
            if (axis >= 0 && rank == 0) {
                fprintf(stderr, "ONNX: warning: LayerNormalization '%s': "
                        "axis=%d cannot be checked (input rank unknown); "
                        "normalising over the last %d axes\n", n->name, axis,
                        sc->ndim);
                continue;
            }
            if (dims != sc->ndim) {
                fprintf(stderr, "ONNX: LayerNormalization '%s': axis=%d "
                        "normalises %d axes but Scale has %d; broadcasting "
                        "Scale is not supported\n", n->name, axis, dims,
                        sc->ndim);
                return FE_ERR_SHAPE;
            }
        }
        if (n->op == FE_OP_FLATTEN && rank > 0) {
            const int code = n->attrs.flatten.axis_code;  /* see graph.h */
            if (code > rank + 1 || code < -rank) {
                fprintf(stderr, "ONNX: Flatten '%s': axis=%d is out of range "
                        "for a rank-%d tensor\n", n->name,
                        code > 0 ? code - 1 : code, rank);
                return FE_ERR_SHAPE;
            }
        }
        if (n->op == FE_OP_TRANSPOSE && rank > 0 && rank != 2) {
            fprintf(stderr, "ONNX: Transpose '%s': rank-%d input; only 2-D "
                    "transposes are supported\n", n->name, rank);
            return FE_ERR_SHAPE;
        }
    }
    return FE_OK;
}

/* ------------------------------------------------------------------ */
/* Gemm canonicalisation                                                */
/* ------------------------------------------------------------------ */

/*
 * ONNX Gemm computes Y = alpha * A' * B' + beta * C. Ferrite executes it as
 * FE_OP_LINEAR, Y = A @ W + b with W [K,N] and b [N] -- the layout the FP32,
 * INT8/INT16, IR and FEMD paths all share. canonicalize_gemm() rewrites each
 * Gemm into exactly that form at load time:
 *
 *   transB=1        B [N,K] is transposed into W [K,N]
 *   alpha != 1      alpha is folded into W
 *   beta, C         b = beta * C, broadcast to [N]
 *   C absent/beta=0 b = zeros [N]  (C is not read: 0 * NaN would be NaN)
 *
 * and resets the node's attributes to the identity. Anything it cannot
 * express exactly is refused with the node's name.
 *
 * Ownership: an initializer may be read by several nodes, so W is rewritten
 * in place only when this Gemm's B slot is its sole reader and the name is
 * not declared as a graph input or output; otherwise the node gets its own
 * transformed copy. The bias is always a fresh tensor (it is at most N
 * floats), so C is never modified.
 */

/* Per-slot consumer count: a node reading t in two slots counts twice. */
static int count_input_slots(const FeGraph *g, int t) {
    int c = 0;
    for (int i = 0; i < g->n_nodes; i++)
        for (int k = 0; k < g->nodes[i].n_inputs; k++)
            if (g->nodes[i].inputs[k] == t) c++;
    return c;
}

static int has_data(const FeGraph *g, int t) {
    const FeTensorEntry *e = &g->tensors[t];
    return e->is_weight && e->tensor && e->tensor->data &&
           e->tensor->dtype == DTYPE_FLOAT32;
}

static int name_taken(const FeGraph *g, const char *name) {
    for (int i = 0; i < g->n_tensors; i++)
        if (strncmp(g->tensors[i].name, name, FE_NAME_LEN) == 0) return 1;
    return 0;
}

/* Register a new weight tensor named after its Gemm node, e.g.
 * "fc1/gemm3_W". Returns its index, or -1. */
static int add_gemm_weight(FeGraph *g, const FeNode *n, int node_idx,
                           char kind, FeTensor *t) {
    char name[FE_NAME_LEN];
    for (int k = 0; k < 1000; k++) {
        if (k == 0)
            snprintf(name, sizeof name, "%.32s/gemm%d_%c",
                     n->name, node_idx, kind);
        else
            snprintf(name, sizeof name, "%.32s/gemm%d_%c%d",
                     n->name, node_idx, kind, k);
        if (name_taken(g, name)) continue;
        int idx = fe_graph_add_tensor(g, name, DTYPE_FLOAT32,
                                      t->ndim, t->shape, 1);
        if (idx < 0) {
            fprintf(stderr, "ONNX: Gemm '%s': tensor registry full "
                    "(FE_MAX_TENSORS=%d)\n", n->name, FE_MAX_TENSORS);
            return -1;
        }
        g->tensors[idx].tensor = t;
        return idx;
    }
    return -1;
}

static FeStatus gemm_reject(const FeNode *n, const char *why) {
    fprintf(stderr, "ONNX: Gemm '%s': %s\n", n->name, why);
    return FE_ERR_SHAPE;
}

/* parse_initializer registers only FLOAT (1) initializers, so this holds for
 * every weight it loads. It stays as a guard on the Gemm rewrite, which
 * reinterprets B and C as float32. */
static int onnx_float_type(int data_type) {
    return data_type == 1;
}

/* W = alpha * op(B) as [K,N]. */
static FeStatus canon_gemm_weight(FeGraph *g, FeArena *arena,
                                  const FeOnnxCtx *ctx, FeNode *n,
                                  int node_idx, int K, int N) {
    int   bt     = n->inputs[1];
    int   transB = n->attrs.gemm.transB;
    float alpha  = n->attrs.gemm.alpha;
    if (!transB && alpha == 1.0f) return FE_OK;     /* already [K,N] */

    FeTensorEntry *be = &g->tensors[bt];
    size_t numel = (size_t)K * (size_t)N;
    int in_place = count_input_slots(g, bt) == 1 &&
                   !(ctx->io[bt] & (FE_IO_GRAPH_INPUT | FE_IO_GRAPH_OUTPUT));

    const float *src = (const float *)be->tensor->data;
    float *scratch = NULL;
    FeTensor *dst_t;
    if (in_place) {
        dst_t = be->tensor;
        if (transB) {               /* a transpose cannot run over itself */
            scratch = (float *)malloc(numel * sizeof(float));
            if (!scratch) return FE_ERR_NOMEM;
            memcpy(scratch, src, numel * sizeof(float));
            src = scratch;
        }
    } else {
        int shape[2] = {K, N};
        dst_t = fe_arena_alloc_tensor(arena, DTYPE_FLOAT32, 2, shape);
        if (!dst_t) return FE_ERR_NOMEM;
    }

    float *dst = (float *)dst_t->data;
    for (int k = 0; k < K; k++)
        for (int j = 0; j < N; j++)
            dst[(size_t)k * N + j] =
                alpha * (transB ? src[(size_t)j * K + k]
                                : src[(size_t)k * N + j]);
    free(scratch);

    if (in_place) {
        /* Same element count; only the logical shape changes. */
        dst_t->ndim       = 2;
        dst_t->shape[0]   = K;
        dst_t->shape[1]   = N;
        dst_t->strides[0] = N;
        dst_t->strides[1] = 1;
        be->ndim     = 2;
        be->shape[0] = K;
        be->shape[1] = N;
    } else {
        int idx = add_gemm_weight(g, n, node_idx, 'W', dst_t);
        if (idx < 0) return FE_ERR_NOMEM;
        n = &g->nodes[node_idx];
        n->inputs[1] = idx;
    }
    return FE_OK;
}

/* b = beta * C broadcast to [N], or zeros when C is absent or beta == 0. */
static FeStatus canon_gemm_bias(FeGraph *g, FeArena *arena,
                                const FeOnnxCtx *ctx, FeNode *n,
                                int node_idx, int N) {
    float beta  = n->attrs.gemm.beta;
    int   has_c = n->n_inputs > 2;
    char  msg[512], s[96];      /* sized so no diagnostic can truncate */

    const float *c = NULL;
    int per_column = 0;               /* C varies along N (else one value) */
    if (has_c && beta != 0.0f) {
        int ct = n->inputs[2];
        const FeTensorEntry *ce = &g->tensors[ct];
        if (!has_data(g, ct)) {
            /* Computed C: only the identity is expressible, and the
             * runtime then requires it to be [N] (fe_linear). */
            if (beta != 1.0f) {
                snprintf(msg, sizeof msg, "beta=%g requires C to be a "
                         "constant initializer ('%s' is computed)",
                         (double)beta, ce->name);
                return gemm_reject(n, msg);
            }
            if (!shape_unknown(ce) &&
                !(ce->ndim == 1 && (ce->shape[0] == N || ce->shape[0] == 0))) {
                snprintf(msg, sizeof msg, "computed C '%s' has shape %s; "
                         "only [%d] is supported", ce->name,
                         fmt_shape(s, sizeof s, ce->ndim, ce->shape), N);
                return gemm_reject(n, msg);
            }
            return FE_OK;
        }
        if (!onnx_float_type(ctx->data_type[ct])) {
            snprintf(msg, sizeof msg, "C '%s' has ONNX data type %d; only "
                     "float32 is supported", ce->name, ctx->data_type[ct]);
            return gemm_reject(n, msg);
        }
        const FeTensor *t = ce->tensor;
        /* Unidirectional broadcast to [M,N]: right-aligned, each dim equal
         * or 1. A leading dim > 1 makes C vary per row, which a [N] bias
         * cannot express. */
        int ok = 0;
        if (t->ndim == 1) {
            ok = t->shape[0] == N || t->shape[0] == 1;
            per_column = t->shape[0] == N;
        } else if (t->ndim == 2) {
            ok = t->shape[0] == 1 && (t->shape[1] == N || t->shape[1] == 1);
            per_column = t->shape[1] == N;
        }
        if (!ok) {
            snprintf(msg, sizeof msg, "C '%s' has shape %s; only [%d], "
                     "[1,%d], [1] and [1,1] are supported (C must not vary "
                     "per row)", ce->name,
                     fmt_shape(s, sizeof s, t->ndim, t->shape), N, N);
            return gemm_reject(n, msg);
        }
        if (t->ndim == 1 && t->shape[0] == N && beta == 1.0f)
            return FE_OK;             /* already the canonical [N] bias */
        c = (const float *)t->data;
    }

    int shape[1] = {N};
    FeTensor *bt = fe_arena_alloc_tensor(arena, DTYPE_FLOAT32, 1, shape);
    if (!bt) return FE_ERR_NOMEM;
    float *b = (float *)bt->data;
    if (!c) {
        memset(b, 0, (size_t)N * sizeof(float));   /* arena is not zeroed */
    } else {
        for (int j = 0; j < N; j++)
            b[j] = beta * c[per_column ? j : 0];
    }

    int idx = add_gemm_weight(g, n, node_idx, 'b', bt);
    if (idx < 0) return FE_ERR_NOMEM;
    n = &g->nodes[node_idx];
    n->inputs[2] = idx;
    n->n_inputs  = 3;
    return FE_OK;
}

static FeStatus canonicalize_gemm(FeGraph *g, FeArena *arena,
                                  const FeOnnxCtx *ctx) {
    char msg[512], s1[96], s2[96];  /* sized so no diagnostic can truncate */
    for (int i = 0; i < g->n_nodes; i++) {
        FeNode *n = &g->nodes[i];
        if (n->op != FE_OP_LINEAR) continue;
        if (n->n_inputs < 2) return gemm_reject(n, "missing input B");

        int transB = n->attrs.gemm.transB;
        float alpha = n->attrs.gemm.alpha;
        int bt = n->inputs[1];
        const FeTensorEntry *be = &g->tensors[bt];
        const FeTensorEntry *ae = &g->tensors[n->inputs[0]];

        /* B: K and N, from the data when B is constant. */
        int K = -1, N = -1;
        if (has_data(g, bt)) {
            const FeTensor *t = be->tensor;
            if (!onnx_float_type(ctx->data_type[bt])) {
                snprintf(msg, sizeof msg, "B '%s' has ONNX data type %d; "
                         "only float32 is supported", be->name,
                         ctx->data_type[bt]);
                return gemm_reject(n, msg);
            }
            if (t->ndim != 2) {
                snprintf(msg, sizeof msg, "B '%s' must be 2-D, got shape %s",
                         be->name, fmt_shape(s1, sizeof s1, t->ndim, t->shape));
                return gemm_reject(n, msg);
            }
            K = transB ? t->shape[1] : t->shape[0];
            N = transB ? t->shape[0] : t->shape[1];
        } else {
            if (transB || alpha != 1.0f) {
                snprintf(msg, sizeof msg, "%s requires B to be a constant "
                         "initializer ('%s' is computed)",
                         transB ? "transB=1" : "alpha != 1", be->name);
                return gemm_reject(n, msg);
            }
            if (!shape_unknown(be) && be->ndim != 2) {
                snprintf(msg, sizeof msg, "B '%s' must be 2-D, got shape %s",
                         be->name,
                         fmt_shape(s1, sizeof s1, be->ndim, be->shape));
                return gemm_reject(n, msg);
            }
            if (be->ndim == 2 && be->shape[0] > 0) K = be->shape[0];
            if (be->ndim == 2 && be->shape[1] > 0) N = be->shape[1];
            /* Without a declared N, a constant [N] C still pins it. */
            if (N < 0 && n->n_inputs > 2 && has_data(g, n->inputs[2]) &&
                g->tensors[n->inputs[2]].tensor->ndim == 1)
                N = g->tensors[n->inputs[2]].tensor->shape[0];
            if (N < 0) {
                snprintf(msg, sizeof msg, "cannot determine N: computed B "
                         "'%s' has no static shape", be->name);
                return gemm_reject(n, msg);
            }
        }

        /* A: refuse a known rank other than 2 or a known K mismatch. A
         * dynamic A is checked by the kernel at run time. */
        if (!shape_unknown(ae)) {
            if (ae->ndim != 2) {
                snprintf(msg, sizeof msg, "A '%s' must be 2-D, got shape %s",
                         ae->name,
                         fmt_shape(s1, sizeof s1, ae->ndim, ae->shape));
                return gemm_reject(n, msg);
            }
            if (K > 0 && ae->shape[1] > 0 && ae->shape[1] != K) {
                int bk[2] = {transB ? N : K, transB ? K : N};
                snprintf(msg, sizeof msg, "A '%s' %s and B %s%s are "
                         "incompatible (K=%d vs %d)", ae->name,
                         fmt_shape(s1, sizeof s1, ae->ndim, ae->shape),
                         fmt_shape(s2, sizeof s2, 2, bk),
                         transB ? " (transB=1)" : "", ae->shape[1], K);
                return gemm_reject(n, msg);
            }
        }

        FeStatus st;
        if (has_data(g, bt)) {
            st = canon_gemm_weight(g, arena, ctx, n, i, K, N);
            if (st != FE_OK) return st;
        }
        n = &g->nodes[i];
        st = canon_gemm_bias(g, arena, ctx, n, i, N);
        if (st != FE_OK) return st;

        n = &g->nodes[i];
        n->attrs.gemm.transA = 0;
        n->attrs.gemm.transB = 0;
        n->attrs.gemm.alpha  = 1.0f;
        n->attrs.gemm.beta   = 1.0f;
    }
    return FE_OK;
}

/* ------------------------------------------------------------------ */
/* Public entry point                                                   */
/* ------------------------------------------------------------------ */

/*
 * The declared graph output must be written by a node. Anything else (a name
 * no node lists, a graph input, an initializer) is refused: the runtime
 * returns the last node's output, so the caller would get another tensor.
 *
 * The runtime returns exactly one output tensor, so a model declaring
 * more than one graph output is refused: the others would be silently
 * missing from every result.
 */
static FeStatus check_graph_outputs(const FeGraph *g, const FeOnnxCtx *ctx) {
    int n_out = 0, first = -1, second = -1;
    for (int t = 0; t < g->n_tensors; t++) {
        if (!(ctx->io[t] & FE_IO_GRAPH_OUTPUT)) continue;
        if (n_out == 0) first = t;
        else if (n_out == 1) second = t;
        n_out++;
    }
    if (n_out > 1) {
        fprintf(stderr, "ONNX: model declares %d graph outputs ('%s', '%s'%s); "
                "Ferrite returns a single output, so only one may be "
                "declared\n", n_out, g->tensors[first].name,
                g->tensors[second].name, n_out > 2 ? ", ..." : "");
        return FE_ERR_SHAPE;
    }

    for (int t = 0; t < g->n_tensors; t++) {
        if (!(ctx->io[t] & FE_IO_GRAPH_OUTPUT)) continue;
        int produced = g->n_nodes == 0;      /* nothing can run anyway */
        for (int i = 0; i < g->n_nodes && !produced; i++)
            for (int o = 0; o < g->nodes[i].n_outputs; o++)
                if (g->nodes[i].outputs[o] == t) { produced = 1; break; }
        if (!produced) {
            fprintf(stderr, "ONNX: graph output '%s' is not produced by any "
                    "node%s\n", g->tensors[t].name,
                    g->tensors[t].is_weight ? " (it is an initializer)" :
                    (ctx->io[t] & FE_IO_GRAPH_INPUT) ? " (it is a graph input)"
                                                     : "");
            return FE_ERR_SHAPE;
        }
    }
    return FE_OK;
}

/*
 * Drop every node the declared graph output does not depend on.
 *
 * An ONNX-loaded graph has no OUTPUT node: the optimiser, the planner, the
 * engine and the FEMD writer all take the last node in topological order as
 * the graph output. A dead node could sort after the real one (an unused
 * branch, or a node reading the output), and its result was then returned
 * in place of the declared output. Once only ancestors of the output's
 * producer remain, that producer is necessarily the last node.
 *
 * Tensors left unused are reclaimed by dead-code elimination. A file that
 * declares no output keeps every node.
 */
static void prune_to_output(FeGraph *g, const FeOnnxCtx *ctx) {
    unsigned char need[FE_MAX_TENSORS] = {0}, live[FE_MAX_NODES] = {0};
    int declared = 0;
    for (int t = 0; t < g->n_tensors; t++)
        if (ctx->io[t] & FE_IO_GRAPH_OUTPUT) need[t] = 1, declared = 1;
    if (!declared) return;

    /* topo_order is valid here, so one backward sweep reaches everything. */
    for (int i = g->n_nodes - 1; i >= 0; i--) {
        const int n = g->topo_order[i];
        const FeNode *node = &g->nodes[n];
        for (int o = 0; o < node->n_outputs; o++)
            if (need[node->outputs[o]]) live[n] = 1;
        for (int k = 0; live[n] && k < node->n_inputs; k++)
            need[node->inputs[k]] = 1;
    }
    int kept = 0;
    for (int n = 0; n < g->n_nodes; n++) {
        if (!live[n]) continue;
        if (kept != n) g->nodes[kept] = g->nodes[n];
        kept++;
    }
    if (kept == g->n_nodes) return;
    memset(&g->nodes[kept], 0, (size_t)(g->n_nodes - kept) * sizeof(FeNode));
    g->n_nodes    = kept;
    g->topo_valid = 0;
}

/*
 * The runtime binds one input tensor. A second one was left unbound, and
 * every run then failed inside whichever kernel read it first, with no name
 * given. Inputs that are initializers, or that nothing reads, do not count.
 * With inputs declared, a tensor that is read but never defined is a typo in
 * the file; a file that declares none is not judged.
 */
static FeStatus check_graph_inputs(const FeGraph *g, const FeOnnxCtx *ctx) {
    unsigned char read[FE_MAX_TENSORS] = {0}, made[FE_MAX_TENSORS] = {0};
    int declared = 0, first = -1;
    for (int i = 0; i < g->n_nodes; i++) {
        const FeNode *n = &g->nodes[i];
        for (int k = 0; k < n->n_inputs; k++)  read[n->inputs[k]]  = 1;
        for (int o = 0; o < n->n_outputs; o++) made[n->outputs[o]] = 1;
    }
    for (int t = 0; t < g->n_tensors; t++)
        if ((ctx->io[t] & FE_IO_GRAPH_INPUT) && !g->tensors[t].is_weight)
            declared = 1;
    if (!declared) return FE_OK;
    for (int t = 0; t < g->n_tensors; t++) {
        if (!read[t] || made[t] || g->tensors[t].is_weight) continue;
        if (!(ctx->io[t] & FE_IO_GRAPH_INPUT)) {
            fprintf(stderr, "ONNX: tensor '%s' is read by a node but is not "
                    "a graph input, an initializer or a node output\n",
                    g->tensors[t].name);
            return FE_ERR_SHAPE;
        }
        if (first >= 0) {
            fprintf(stderr, "ONNX: model reads more than one graph input "
                    "('%s', '%s'); Ferrite takes a single input\n",
                    g->tensors[first].name, g->tensors[t].name);
            return FE_ERR_SHAPE;
        }
        first = t;
    }
    return FE_OK;
}

/* OperatorSetIdProto (domain = 1, version = 2): record the default domain's
 * version. Softmax's default axis depends on it. */
static FeStatus parse_opset(FePbReader *r, FeOnnxCtx *ctx) {
    char     domain[FE_NAME_LEN] = {0};
    uint64_t version = 0;
    while (!fe_pb_done(r)) {
        int field, wtype;
        if (!fe_pb_tag(r, &field, &wtype)) break;
        if (field == 1 && wtype == 2)      pb_string(r, domain, sizeof domain);
        else if (field == 2 && wtype == 0) version = fe_pb_varint(r);
        else                               fe_pb_skip(r, wtype);
    }
    if (pb_check_reader(r, "OperatorSetIdProto") != FE_OK) return FE_ERR_SHAPE;
    if (!domain[0] || strcmp(domain, "ai.onnx") == 0) ctx->opset = version;
    return FE_OK;
}

FeStatus fe_onnx_load(FeGraph *graph, FeArena *weight_arena,
                       const char *path) {
    /* Read entire file into memory */
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ONNX: cannot open '%s'\n", path);
        return FE_ERR_NULL;
    }

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    rewind(f);
    if (fsize <= 0) {
        fprintf(stderr, "ONNX: '%s' is empty or cannot be read\n", path);
        fclose(f);
        return FE_ERR_SHAPE;
    }

    unsigned char *buf = malloc((size_t)fsize);
    if (!buf) { fclose(f); return FE_ERR_NOMEM; }

    if ((long)fread(buf, 1, (size_t)fsize, f) != fsize) {
        free(buf); fclose(f); return FE_ERR_NULL;
    }
    fclose(f);

    fe_graph_init(graph);

    FeOnnxCtx *ctx = (FeOnnxCtx *)calloc(1, sizeof(FeOnnxCtx));
    if (!ctx) { free(buf); return FE_ERR_NOMEM; }

    /*
     * ModelProto field numbers:
     *   7 = graph (GraphProto)
     *   8 = opset_import (repeated OperatorSetIdProto)
     */
    FePbReader r;
    fe_pb_init(&r, buf, (size_t)fsize);

    FeStatus status = FE_OK;
    while (!fe_pb_done(&r)) {
        int field, wtype;
        if (!fe_pb_tag(&r, &field, &wtype)) break;

        if (field == 7) {  /* graph */
            const unsigned char *sub_data;
            size_t               sub_len;
            if (wtype != 2) {
                status = pb_wire_type_error("ModelProto", "graph", wtype);
                break;
            }
            if (!fe_pb_bytes(&r, &sub_data, &sub_len)) {
                status = FE_ERR_SHAPE;
                break;
            }
            FePbReader sub;
            fe_pb_init(&sub, sub_data, sub_len);
            status = parse_graph(&sub, graph, weight_arena, ctx);
            if (status != FE_OK) break;
        } else if (field == 8 && wtype == 2) {
            const unsigned char *od;
            size_t ol;
            if (!fe_pb_bytes(&r, &od, &ol)) break;   /* reported below */
            FePbReader sub;
            fe_pb_init(&sub, od, ol);
            status = parse_opset(&sub, ctx);
            if (status != FE_OK) break;
        } else {
            fe_pb_skip(&r, wtype);
        }
    }
    if (status == FE_OK)
        status = pb_check_reader(&r, "ModelProto");

    free(buf);

    if (status == FE_OK)
        status = check_graph_outputs(graph, ctx);
    if (status == FE_OK)
        status = fe_graph_topo_sort(graph);
    if (status == FE_OK)
        status = fe_graph_validate(graph);
    if (status == FE_OK)
        status = resolve_convs(graph, ctx);
    if (status == FE_OK)
        status = check_depthwise(graph);
    /* Needs initializer data and every consumer, so it runs after the whole
     * graph is parsed, and before fe_optimize() reads the weights. */
    if (status == FE_OK)
        status = canonicalize_gemm(graph, weight_arena, ctx);
    /* Ranks first, then the checks that need them, while node indices still
     * match ctx; pruning renumbers the nodes. */
    if (status == FE_OK)
        status = fe_infer_shapes(graph);         /* names the node it refuses */
    if (status == FE_OK)
        status = check_axes(graph, ctx);
    if (status == FE_OK) {
        prune_to_output(graph, ctx);
        status = check_graph_inputs(graph, ctx);
    }
    free(ctx);
    if (status == FE_OK)
        status = fe_optimize(graph, weight_arena);
    /*
     * Report success through the logger, not stdout. A library that prints
     * unconditionally corrupts any caller whose stdout carries data (run_model
     * piping a tensor, a tool emitting JSON), and core/log.h already sets the
     * policy: INFO compiles out at the default WARN level, so release builds
     * stay silent. Callers wanting the node dump call fe_graph_print.
     */
    if (status == FE_OK)
        fe_log_info("loaded %d nodes, %d tensors from %s",
                    graph->n_nodes, graph->n_tensors, path);

    return status;
}