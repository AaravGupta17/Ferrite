// importer/onnx.h
#ifndef FERRITE_ONNX_H
#define FERRITE_ONNX_H

#include "types.h"
#include "graph.h"
#include "allocator.h"
#include <stddef.h>

/*
 * Load an ONNX model from a file.
 *
 * Parses the protobuf binary, builds an FeGraph, and loads all
 * weight tensors into the provided weight arena.
 *
 * graph:        caller-provided, will be initialised by this function
 * weight_arena: weights are allocated here; must outlive the graph
 * path:         path to the .onnx file
 *
 * Returns FE_OK on success.
 * On failure, graph state is undefined — do not use it.
 */
FeStatus fe_onnx_load(FeGraph *graph, FeArena *weight_arena,
                       const char *path);

/*
 * Internal protobuf reader — exposed for testing.
 *
 * A cursor into a byte buffer. All parse functions advance
 * the cursor and return parsed values.
 *
 * err is sticky: once a read finds malformed input (a truncated field, a
 * varint longer than 10 bytes, a field number outside [1, 2^29-1] or a wire
 * type other than 0, 1, 2 or 5) it is set to 1 and pos moves to len, so
 * every later read stops. A message parser must check err after its field
 * loop: fe_pb_tag returns 0 both at the end of the message and on error, and
 * only err tells the two apart.
 */
typedef struct {
    const unsigned char *data;
    size_t               pos;
    size_t               len;
    int                  err;
} FePbReader;

#define FE_PB_MAX_FIELD ((1u << 29) - 1)   /* protobuf field-number limit */

void     fe_pb_init  (FePbReader *r, const unsigned char *data, size_t len);
int      fe_pb_done  (const FePbReader *r);

/* Read a varint. Returns 0 and sets err if the input ends mid-varint or the
 * varint runs past 10 bytes. */
uint64_t fe_pb_varint(FePbReader *r);

/* Read a raw little-endian fixed32 (wire type 5). Returns 0 and sets err if
 * truncated. */
uint32_t fe_pb_fixed32(FePbReader *r);

/* Read tag: sets *field_number and *wire_type. Returns 0 at the end of the
 * buffer, or with err set if the tag is truncated or its field number is
 * 0 or above FE_PB_MAX_FIELD. */
int      fe_pb_tag   (FePbReader *r, int *field_number, int *wire_type);

/* Skip a field. Sets err for a truncated field or a wire type other than
 * 0, 1, 2 or 5 (3/4 are deprecated groups, which ONNX never uses; 6/7 do
 * not exist). */
void     fe_pb_skip  (FePbReader *r, int wire_type);

/* Read a length-delimited field into *out_data, *out_len. Returns 0 and sets
 * err if the field is truncated. */
int      fe_pb_bytes (FePbReader *r,
                       const unsigned char **out_data, size_t *out_len);

#endif // FERRITE_ONNX_H