// optim/shape_infer.h
#ifndef FERRITE_SHAPE_INFER_H
#define FERRITE_SHAPE_INFER_H

#include "graph.h"

/*
 * General shape-inference pass (Stage 12).
 *
 * Propagates tensor shapes forward through the graph, keyed by operator, in
 * a single per-op rule table. Runs in place on the graph's tensor registry:
 * every tensor that already has a concrete (all-dims-positive) shape is left
 * untouched, `{...}` unknowns are filled from the producer's rule once all
 * its inputs are concrete, and the walk repeats to a fixpoint so ordering
 * never matters.
 *
 * Only genuine geometry contradictions (e.g. a MatMul whose inner dims don't
 * line up) return FE_ERR_SHAPE, as does a FLATTEN whose input or output
 * shape fe_shape_bytes refuses (an element count or stride beyond int, a
 * byte count beyond size_t: NEW-8); that rule writes nothing before it
 * refuses, though tensors inferred earlier in the same call keep their new
 * shapes. Unknown dims are never an error — a dim that
 * cannot be resolved yet simply stays unresolved, and the runtime's own
 * dispatch will fail loudly later if a kernel actually needs it.
 */
FeStatus fe_infer_shapes(FeGraph *g);

#endif // FERRITE_SHAPE_INFER_H