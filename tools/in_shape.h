/*
 * tools/in_shape.h — applying ferrite_compile's --in-shape to a loaded graph
 * (NEW-8B). Header-only so tests/test_new8b_in_shape.c can call the exact
 * code ferrite_compile runs.
 *
 * The defect: ferrite_compile wrote the --in-shape extents into the graph
 * input after fe_onnx_load had already optimised the graph and inferred its
 * shapes, then called fe_infer_shapes and ignored its result. Two routes let
 * an overflowing shape reach planning and fe_model_save (exit 0, an artifact
 * only fe_model_load refused):
 *   - a dynamic input: the shape rules ran and refused (FLATTEN's NEW-8 check,
 *     FE_ERR_SHAPE), and the refusal was dropped; with no FLATTEN at all
 *     (e.g. x -> Relu -> y) no rule refuses an overflowing input either;
 *   - a static input: every downstream shape was already known, so no rule
 *     re-derived anything (rule_flatten skips a known output) and the new
 *     input never met a check. A valid-sized override of a static input was
 *     wrong in the same way: the stale downstream shapes were planned and
 *     saved ([2,3,4] -> --in-shape 4x3x2 ran and returned [2,12], not [4,6]).
 *
 * The boundary: the shape is validated where it enters the graph, before
 * anything is written; a static input cannot be re-shaped; shape inference
 * must succeed. Returns:
 *   FE_OK          the input has the shape and fe_infer_shapes succeeded;
 *   FE_ERR_NULL    g or shape is NULL;
 *   FE_ERR_BOUNDS  in_tidx is not a tensor of g;
 *   FE_ERR_SHAPE   the shape is not a fixed shape fe_shape_bytes accepts for
 *                  the input's dtype (rank 1..FERRITE_MAX_DIMS, every extent
 *                  > 0, element count and strides within int, bytes within
 *                  size_t -- each product checked before it is formed), or
 *                  the input already has a fixed shape and this one differs;
 *   FE_ERR_DTYPE   the input's dtype is not a known dtype;
 *   anything fe_infer_shapes returns (FE_ERR_SHAPE when a rule refuses,
 *   e.g. a FLATTEN whose input overflows after a broadcast).
 * The graph is unchanged on every refusal except the last, where the input
 * shape is set and inference stopped part way (fe_infer_shapes is not
 * transactional); ferrite_compile then exits without planning or writing.
 * *why (optional) receives a short reason for the refusal.
 */
#ifndef FERRITE_TOOLS_IN_SHAPE_H
#define FERRITE_TOOLS_IN_SHAPE_H

#include <stddef.h>

#include "../core/tensor.h"
#include "../graph/graph.h"
#include "../optim/shape_infer.h"

static inline FeStatus fe_compile_apply_in_shape(FeGraph *g, int in_tidx,
                                                 int ndim, const int *shape,
                                                 const char **why) {
    const char *dummy;
    if (!why) why = &dummy;
    *why = "";
    if (!g || !shape) return FE_ERR_NULL;
    if (in_tidx < 0 || in_tidx >= g->n_tensors) return FE_ERR_BOUNDS;
    FeTensorEntry *ie = &g->tensors[in_tidx];

    size_t bytes;
    const FeStatus v = fe_shape_bytes(ie->dtype, ndim, shape, &bytes);
    if (v != FE_OK) {
        *why = "not a representable shape for the input's dtype (element "
               "count or strides beyond int, or bytes beyond size_t)";
        return v;
    }
    for (int d = 0; d < ndim; d++)
        if (shape[d] <= 0) {
            *why = "every extent must be positive";
            return FE_ERR_SHAPE;
        }

    int fixed = ie->ndim > 0;
    for (int d = 0; fixed && d < ie->ndim; d++)
        if (ie->shape[d] <= 0) fixed = 0;
    if (fixed) {
        int same = ie->ndim == ndim;
        for (int d = 0; same && d < ndim; d++)
            same = ie->shape[d] == shape[d];
        if (!same) {
            *why = "the model's input shape is already fixed and every shape "
                   "after it was inferred from it; --in-shape only fills a "
                   "dynamic input";
            return FE_ERR_SHAPE;
        }
    }

    ie->ndim = ndim;
    for (int d = 0; d < ndim; d++) ie->shape[d] = shape[d];
    const FeStatus s = fe_infer_shapes(g);
    if (s != FE_OK) *why = "shape inference refused the graph with this input";
    return s;
}

#endif /* FERRITE_TOOLS_IN_SHAPE_H */
