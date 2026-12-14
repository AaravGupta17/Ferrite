// planner/memory_planner.c
#include "memory_planner.h"
#include "tensor.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>

#include "types.h"
#include "graph.h"
#include "allocator.h"
#include "im2col_ws.h"
#include <stddef.h>
/* Alignment for every tensor buffer. 64 bytes keeps SIMD backends aligned;
 * a scalar-only device build (Section 4.3) lowers it via the build-time
 * FERRITE_PLANNER_ALIGN (generated core/config.h); the committed config.h
 * provides the desktop default of 64 for Makefile builds. */
#ifndef FERRITE_PLANNER_ALIGN
#define FERRITE_PLANNER_ALIGN 64
#endif

static size_t align_up(size_t x, size_t align) {
    return (x + align - 1) & ~(align - 1);
}

/* A2: the int size_bytes of a planned tensor, or FE_ERR_SHAPE. The single
 * place a lifetime's size is formed: fe_shape_bytes checks every product
 * (count, strides, bytes) before forming it, and the result must fit the
 * int field and the FEMD 32-bit field (FE_PLAN_MAX_TENSOR_BYTES) before it
 * is narrowed. The unchecked size_t product used to be cast straight to
 * int: 2^31 bytes became -2^31, 2^32 became 0. */
_Static_assert(INT_MAX >= FE_PLAN_MAX_TENSOR_BYTES,
               "FeTensorLifetime.size_bytes must hold FE_PLAN_MAX_TENSOR_BYTES");
static FeStatus lifetime_bytes(const FeTensorEntry *e, int *size_bytes) {
    size_t nbytes;
    if (fe_shape_bytes(e->dtype, e->ndim, e->shape, &nbytes) != FE_OK)
        return FE_ERR_SHAPE;
    if (nbytes > (size_t)FE_PLAN_MAX_TENSOR_BYTES) return FE_ERR_SHAPE;
    *size_bytes = (int)nbytes;
    return FE_OK;
}

/* *out = align_up(x, align) (align a power of two), or 0 if it would not
 * fit size_t. */
static int align_up_checked(size_t x, size_t align, size_t *out) {
    if (x > SIZE_MAX - (align - 1)) return 0;
    *out = (x + align - 1) & ~(align - 1);
    return 1;
}

/* *acc += x, or 0 if the sum would not fit size_t. No placement puts a
 * buffer's end past the sum of all buffer sizes (first-fit and greedy both
 * start a buffer at 0 or at the end of one already placed, or reuse a slot
 * below the high-water mark), so once that sum fits, every offset + size the
 * placers form, the lower bound and the total fit too. */
static int add_checked(size_t *acc, size_t x) {
    if (x > SIZE_MAX - *acc) return 0;
    *acc += x;
    return 1;
}

/* The bytes fe_plan_required_arena adds to the data region: alignment slack
 * and one FeTensor per lifetime (at most FE_MAX_ALLOCS, so no overflow). */
static size_t arena_header_bytes(int n_lifetimes) {
    return (_Alignof(FeTensor) - 1) + (size_t)n_lifetimes * sizeof(FeTensor);
}

/*
 * Step 1: Compute tensor lifetimes.
 *
 * Walk the graph in topological order.
 * For each node at step s:
 *   - Each output tensor: first_use = s
 *   - Each input tensor:  last_use  = s  (update if already set)
 *
 * Weights and the input tensor are excluded from planning —
 * they have fixed storage.
 */
static FeStatus compute_lifetimes(const FeGraph *g, FeTensorLifetime *lifetimes,
                                  int *n_lifetimes) {
    /* Initialize lifetime table */
    int n = 0;
    int tensor_to_lt[FE_MAX_ALLOCS];
    memset(tensor_to_lt, -1, sizeof(tensor_to_lt));

    for (int step = 0; step < g->n_nodes; step++) {
        const FeNode *node = &g->nodes[g->topo_order[step]];

        /* Outputs: record first_use = this step */
        for (int o = 0; o < node->n_outputs; o++) {
            int tidx = node->outputs[o];
            if (g->tensors[tidx].is_weight) continue;

            if (tensor_to_lt[tidx] == -1) {
                tensor_to_lt[tidx] = n;
                lifetimes[n].tensor_idx = tidx;
                lifetimes[n].first_use  = step;
                lifetimes[n].last_use   = step;

                /* Compute size (A2: checked before it is narrowed) */
                FeStatus s = lifetime_bytes(&g->tensors[tidx],
                                            &lifetimes[n].size_bytes);
                if (s != FE_OK) return s;
                n++;
            }
        }

        /* Inputs: update last_use = this step */
        for (int i = 0; i < node->n_inputs; i++) {
            int tidx = node->inputs[i];
            if (g->tensors[tidx].is_weight) continue;
            int lt = tensor_to_lt[tidx];
            if (lt != -1) lifetimes[lt].last_use = step;
        }
    }

    /* The graph output is copied to the caller after the last step, so it
     * stays live to the end: an OUTPUT node can be followed by (dead) nodes
     * that must not reuse its bytes. When the output is the last node's,
     * its lifetime already ends there and nothing changes. */
    int out_tidx = fe_graph_find_output(g);
    if (out_tidx >= 0 && tensor_to_lt[out_tidx] != -1)
        lifetimes[tensor_to_lt[out_tidx]].last_use = g->n_nodes - 1;

    *n_lifetimes = n;
    return FE_OK;
}

/*
 * Step 2: Greedy buffer assignment.
 *
 * Process tensors in order of first_use.
 * For each tensor, find the smallest free buffer that fits.
 * If none found, allocate a new buffer at the current high-water mark.
 *
 * A buffer is "free" at step s if its owning tensor's last_use < s.
 *
 * This is a greedy interval graph coloring — not optimal but
 * produces good results in practice and runs in O(n^2).
 */
FeStatus fe_plan_memory(const FeGraph *g, FePlan *plan) {
    if (!g || !plan) return FE_ERR_NULL;
    if (!g->topo_valid) return FE_ERR_SHAPE;

    memset(plan, 0, sizeof(FePlan));

    /* Compute lifetimes */
    FeTensorLifetime *lts = plan->lifetimes;
    FeStatus ls = compute_lifetimes(g, lts, &plan->n_lifetimes);
    if (ls != FE_OK) {
        memset(plan, 0, sizeof(FePlan));    /* no partial plan (A2) */
        return ls;
    }
    /* A2: the sum of every aligned lifetime size bounds high_water and
     * every offset below (a slot is reused or appended at high_water), so
     * once it and the arena headers fit size_t, nothing below can wrap. */
    size_t sum = 0;
    for (int i = 0; i < plan->n_lifetimes; i++) {
        size_t need;
        if (!align_up_checked((size_t)lts[i].size_bytes,
                              FERRITE_PLANNER_ALIGN, &need) ||
            !add_checked(&sum, need)) {
            memset(plan, 0, sizeof(FePlan));
            return FE_ERR_BOUNDS;
        }
    }
    if (sum > SIZE_MAX - arena_header_bytes(plan->n_lifetimes)) {
        memset(plan, 0, sizeof(FePlan));
        return FE_ERR_BOUNDS;
    }

    /*
     * Greedy assignment.
     *
     * free_pool: list of (offset, size, last_freed_at_step) entries
     * representing buffer regions that have been released.
     */
    typedef struct {
        size_t offset;
        size_t size;
        int    freed_at;   /* last_use of the tensor that owned this */
    } FreeSlot;

    FreeSlot pool[FE_MAX_ALLOCS];
    int      n_pool = 0;
    size_t   high_water = 0;

    /* Initialize all offsets to invalid */
    memset(plan->offsets, 0xFF, sizeof(plan->offsets));

    for (int i = 0; i < plan->n_lifetimes; i++) {
        FeTensorLifetime *lt = &lts[i];
        size_t need = align_up((size_t)lt->size_bytes, FERRITE_PLANNER_ALIGN);

        /* Search free pool for a slot that:
         *   1. Was freed before this tensor's first_use
         *   2. Is large enough to hold this tensor */
        int best = -1;
        size_t best_size = SIZE_MAX;

        for (int p = 0; p < n_pool; p++) {
            if (pool[p].freed_at < lt->first_use &&
                pool[p].size >= need &&
                pool[p].size < best_size) {
                best = p;
                best_size = pool[p].size;
            }
        }

        size_t assigned_offset;
        if (best != -1) {
            /* Reuse existing slot */
            assigned_offset = pool[best].offset;
            /* Remove from pool by swapping with last */
            pool[best] = pool[--n_pool];
        } else {
            /* Allocate new region at high-water mark */
            assigned_offset = high_water;
            high_water += need;
        }

        plan->offsets[lt->tensor_idx] = assigned_offset;

        /* Return this slot to the pool after last_use */
        pool[n_pool].offset   = assigned_offset;
        pool[n_pool].size     = need;
        pool[n_pool].freed_at = lt->last_use;
        n_pool++;
    }

    plan->total_activation_bytes = high_water;
    return FE_OK;
}

/* ======================================================================
 * Planner v2.
 *
 * Everything below extends the plan from "activation tensors" to "every
 * byte an inference touches": the graph input, kernel workspace, and
 * in-place elementwise ops. The v1 path above is untouched so earlier
 * measurements stay reproducible.
 * ====================================================================== */

void fe_plan_options_default(FePlanOptions *o) {
    memset(o, 0, sizeof(*o));
    o->algorithm      = FE_PLAN_PORTFOLIO;
    o->plan_input     = 1;
    o->plan_workspace = 1;
    o->in_place       = 1;
}

void fe_plan_options_v1(FePlanOptions *o) {
    memset(o, 0, sizeof(*o));
    o->algorithm = FE_PLAN_GREEDY_V1;
}

/* Rows (C_in * kernel extent), output channels and output columns of a
 * convolution's im2col GEMM. Returns 0 when the node is not a convolution
 * or its shapes are not yet known. */
static int conv_gemm_dims(const FeGraph *g, const FeNode *node,
                          int *rows, int *c_out, int *cols) {
    if (node->n_inputs < 2 || node->n_outputs < 1) return 0;
    const FeTensorEntry *w = &g->tensors[node->inputs[1]];
    const FeTensorEntry *o = &g->tensors[node->outputs[0]];
    /* Products checked: an int overflow here was undefined and could
     * produce a small positive row count. */
    int r2;
    if (node->op == FE_OP_CONV1D) {
        if (w->ndim != 3 || o->ndim != 3) return 0;
        if (!fe_im2col_mul_int(w->shape[1], w->shape[2], rows)) return 0;
        *c_out = w->shape[0];
        *cols  = o->shape[2];
        return *rows > 0 && *cols > 0 && *c_out >= 0;
    }
    if (node->op == FE_OP_CONV2D) {
        if (w->ndim != 4 || o->ndim != 4) return 0;
        if (!fe_im2col_mul_int(w->shape[1], w->shape[2], &r2) ||
            !fe_im2col_mul_int(r2, w->shape[3], rows) ||
            !fe_im2col_mul_int(o->shape[2], o->shape[3], cols)) return 0;
        *c_out = w->shape[0];
        return *rows > 0 && *cols > 0 && *c_out >= 0;
    }
    return 0;
}

/*
 * im2col workspace. Untiled, the kernel materialises the whole
 * [rows, cols] column matrix and multiplies straight into the output.
 * Tiled at T columns it materialises [rows, T] plus a [c_out, T] result
 * tile it then scatters into the output -- so tiling trades a smaller
 * workspace for more, smaller GEMMs.
 */
size_t fe_node_workspace_bytes(const FeGraph *g, const FeNode *node,
                               int tile, int *eff_tile) {
    int rows, c_out, cols;
    if (eff_tile) *eff_tile = 0;
    if (!conv_gemm_dims(g, node, &rows, &c_out, &cols)) return 0;
    int t = (tile <= 0 || tile >= cols) ? cols : tile;
    /* 0 when the size does not fit size_t: the planner then gives the node
     * no workspace, the FEMD loader refuses one for it, and the kernel
     * refuses the shape itself (fe_im2col_ws_bytes). */
    size_t bytes;
    if (!fe_im2col_ws_bytes(rows, c_out, cols, t, &bytes)) return 0;
    if (eff_tile) *eff_tile = t;
    return bytes;
}

/* Elementwise ops whose kernels read x[i] and write y[i] and nothing
 * else, so the output may overwrite the input. FLATTEN is a byte copy. */
static int op_is_inplace_safe(FeOpType op) {
    switch (op) {
    case FE_OP_RELU: case FE_OP_SIGMOID: case FE_OP_TANH: case FE_OP_GELU:
    case FE_OP_GELU_ERF: case FE_OP_LEAKY_RELU: case FE_OP_ELU: case FE_OP_SWISH:
    case FE_OP_NEG: case FE_OP_EXP: case FE_OP_LOG: case FE_OP_FLATTEN:
        return 1;
    default:
        return 0;
    }
}

/* One region to place: a tensor (or an in-place chain of tensors sharing
 * bytes), or one node's workspace. Declared in the header (FePlanPBuf_)
 * only so FePlanWorkspace has a size. */
typedef FePlanPBuf_ PBuf;

/*
 * All planner scratch lives in a FePlanWorkspace, never in a static: a plan
 * for FE_MAX_ALLOCS tensors does not belong on a device task stack, and a
 * static would make planning non-reentrant. The legacy entry points
 * (fe_plan_memory_ex, fe_plan_place, fe_plan_last_buffers) share this one
 * private workspace and are therefore not reentrant themselves.
 */
static FePlanWorkspace s_default_ws;

/* The orders first-fit can visit buffers in. Size-descending is the
 * classic choice (and TFLM's); the others win on other graphs, which is why
 * the portfolio tries all of them. */
enum { ORD_SIZE, ORD_AREA, ORD_LIFETIME, ORD_FIRST_USE, N_ORD };

/* Order buffer indices ia and ib (negative: ia first). A total order: every
 * tie falls through to the index, so any correct sort yields the same
 * permutation. The buffers and the visiting order come from the workspace,
 * never from a global. */
static int cmp_order(const FePlanWorkspace *ws, int ia, int ib) {
    const PBuf *x = &ws->sort_base[ia];
    const PBuf *y = &ws->sort_base[ib];
    size_t lx = (size_t)(x->last - x->first + 1);
    size_t ly = (size_t)(y->last - y->first + 1);
    switch (ws->sort_ord) {
    case ORD_AREA:          /* bytes x steps: the buffer's footprint */
        if (x->size * lx != y->size * ly)
            return x->size * lx > y->size * ly ? -1 : 1;
        break;
    case ORD_LIFETIME:      /* longest-lived first */
        if (lx != ly) return lx > ly ? -1 : 1;
        break;
    case ORD_FIRST_USE:     /* execution order, but gap-filling */
        if (x->first != y->first) return x->first < y->first ? -1 : 1;
        break;
    default:
        break;
    }
    if (x->size != y->size) return x->size > y->size ? -1 : 1;
    if (x->first != y->first) return x->first < y->first ? -1 : 1;
    return ia - ib;
}

/* Restore the max-heap property below a[root], within a[0 .. end). */
static void sift_down(const FePlanWorkspace *ws, int *a, int root, int end) {
    for (;;) {
        int c = 2 * root + 1;
        if (c >= end) return;
        if (c + 1 < end && cmp_order(ws, a[c], a[c + 1]) < 0) c++;
        if (cmp_order(ws, a[root], a[c]) >= 0) return;
        int t = a[root];
        a[root] = a[c];
        a[c] = t;
        root = c;
    }
}

/* In-place heapsort of a[0 .. n) by cmp_order: no recursion, no scratch,
 * no library sort (qsort has no context argument, which is what made the
 * comparator read globals). cmp_order is a total order, so the result is
 * exactly the permutation qsort produced. */
static void sort_order(const FePlanWorkspace *ws, int *a, int n) {
    for (int start = n / 2 - 1; start >= 0; start--)
        sift_down(ws, a, start, n);
    for (int end = n - 1; end > 0; end--) {
        int t = a[0];
        a[0] = a[end];
        a[end] = t;
        sift_down(ws, a, 0, end);
    }
}

static int overlaps(const PBuf *a, const PBuf *b) {
    return !(a->last < b->first || b->last < a->first);
}

/* v1's assignment, applied to an arbitrary buffer list in list order. */
/* v1's assignment; pool is the workspace's free-slot array. */
static size_t place_greedy_v1(PBuf *b, int n, FePlanSlot_ *pool) {
    int n_pool = 0;
    size_t high = 0;
    for (int i = 0; i < n; i++) {
        int best = -1;
        size_t best_size = SIZE_MAX;
        for (int p = 0; p < n_pool; p++) {
            if (pool[p].freed_at < b[i].first && pool[p].size >= b[i].size &&
                pool[p].size < best_size) {
                best = p;
                best_size = pool[p].size;
            }
        }
        if (best != -1) {
            /* v1 returns only the new tensor's size to the pool, so the
             * tail of a larger reused slot is never offered again. */
            b[i].offset = pool[best].offset;
            pool[best] = pool[--n_pool];
        } else {
            b[i].offset = high;
            high += b[i].size;
        }
        pool[n_pool].offset   = b[i].offset;
        pool[n_pool].size     = b[i].size;
        pool[n_pool].freed_at = b[i].last;
        n_pool++;
    }
    return high;
}

/* First-fit in a given visiting order: each buffer goes into the lowest
 * gap left by the already-placed buffers whose lifetimes overlap it. */
/* The first-fit pass proper, over buffers in `order`; nbr is the
 * workspace's neighbour scratch. */
static size_t first_fit_scan(PBuf *b, int n, const int *order, int *nbr) {
    size_t high = 0;
    for (int k = 0; k < n; k++) {
        PBuf *cur = &b[order[k]];
        int m = 0;
        for (int j = 0; j < n; j++)
            if (b[j].placed && overlaps(cur, &b[j])) nbr[m++] = j;
        /* insertion sort by offset: m is small in practice */
        for (int x = 1; x < m; x++) {
            int v = nbr[x], y = x - 1;
            while (y >= 0 && b[nbr[y]].offset > b[v].offset) {
                nbr[y + 1] = nbr[y];
                y--;
            }
            nbr[y + 1] = v;
        }
        size_t cand = 0;
        for (int x = 0; x < m; x++) {
            const PBuf *p = &b[nbr[x]];
            if (cand + cur->size <= p->offset) break;
            if (p->offset + p->size > cand) cand = p->offset + p->size;
        }
        cur->offset = cand;
        cur->placed = 1;
        if (cand + cur->size > high) high = cand + cur->size;
    }
    return high;
}

static size_t place_first_fit(FePlanWorkspace *ws, PBuf *b, int n, int ord) {
    int *order = ws->order;
    for (int i = 0; i < n; i++) { order[i] = i; b[i].placed = 0; }
    ws->sort_base = b;
    ws->sort_ord = ord;
    sort_order(ws, order, n);
    return first_fit_scan(b, n, order, ws->nbr);
}

static size_t place_size_first_fit(FePlanWorkspace *ws, PBuf *b, int n) {
    return place_first_fit(ws, b, n, ORD_SIZE);
}

/* Every order, keep the smallest. Never worse than any single order, and
 * a result equal to the lower bound is a certificate of optimality. */
static size_t place_portfolio(FePlanWorkspace *ws, PBuf *b, int n) {
    size_t *best_off = ws->best_off;
    size_t best = SIZE_MAX;
    for (int ord = 0; ord < N_ORD; ord++) {
        size_t peak = place_first_fit(ws, b, n, ord);
        if (peak < best) {
            best = peak;
            for (int i = 0; i < n; i++) best_off[i] = b[i].offset;
        }
    }
    for (int i = 0; i < n; i++) b[i].offset = best_off[i];
    return best;
}

static size_t place(FePlanWorkspace *ws, PBuf *b, int n, FePlanAlgo algo) {
    switch (algo) {
    case FE_PLAN_GREEDY_V1:      return place_greedy_v1(b, n, ws->pool);
    case FE_PLAN_SIZE_FIRST_FIT: return place_size_first_fit(ws, b, n);
    default:                     return place_portfolio(ws, b, n);
    }
}

/* A refused pass leaves no partial plan behind (A2): the caller sees an
 * empty plan and the status, never lifetimes up to the refused tensor. */
static FeStatus plan_refuse(FePlan *plan, FeStatus s) {
    memset(plan, 0, sizeof(FePlan));
    return s;
}

/* One planning pass at a fixed tile size. The workspace's buffer set is
 * empty for the whole pass and published only when it succeeds, so no
 * failure path can leave a half-built or stale set behind. */
static FeStatus plan_once(const FeGraph *g, FePlan *plan,
                          const FePlanOptions *opt, int tile,
                          FePlanWorkspace *ws) {
    ws->last_nb = 0;
    size_t A = opt->align ? opt->align : FERRITE_PLANNER_ALIGN;
    if (A & (A - 1)) return FE_ERR_SHAPE;
    memset(plan, 0, sizeof(FePlan));
    int  *root     = ws->root;
    int  *buf_of   = ws->buf_of;
    PBuf *pbuf     = ws->buf;
    plan->algorithm = (int)opt->algorithm;

    int tensor_to_lt[FE_MAX_ALLOCS];
    memset(tensor_to_lt, -1, sizeof(tensor_to_lt));
    FeTensorLifetime *lts = plan->lifetimes;
    int n = 0;

    int in_tidx  = fe_graph_find_input(g);
    int out_tidx = fe_graph_find_output(g);

    /* The graph input is live from before step 0 until its last reader. */
    if (opt->plan_input && in_tidx >= 0 && !g->tensors[in_tidx].is_weight &&
        g->tensors[in_tidx].ndim > 0) {
        tensor_to_lt[in_tidx] = n;
        lts[n].tensor_idx = in_tidx;
        lts[n].first_use  = 0;
        lts[n].last_use   = 0;
        FeStatus s = lifetime_bytes(&g->tensors[in_tidx], &lts[n].size_bytes);
        if (s != FE_OK) return plan_refuse(plan, s);
        n++;
        plan->input_planned = 1;
    }

    for (int step = 0; step < g->n_nodes; step++) {
        const FeNode *node = &g->nodes[g->topo_order[step]];
        for (int o = 0; o < node->n_outputs; o++) {
            int tidx = node->outputs[o];
            if (g->tensors[tidx].is_weight || tensor_to_lt[tidx] != -1)
                continue;
            if (n >= FE_MAX_ALLOCS) return FE_ERR_BOUNDS;
            tensor_to_lt[tidx] = n;
            lts[n].tensor_idx = tidx;
            lts[n].first_use  = step;
            lts[n].last_use   = step;
            FeStatus s = lifetime_bytes(&g->tensors[tidx], &lts[n].size_bytes);
            if (s != FE_OK) return plan_refuse(plan, s);
            n++;
        }
        for (int i = 0; i < node->n_inputs; i++) {
            int tidx = node->inputs[i];
            if (g->tensors[tidx].is_weight) continue;
            int lt = tensor_to_lt[tidx];
            if (lt != -1) lts[lt].last_use = step;
        }
    }
    /* The graph output must survive to the end of the run: it is copied
     * out afterwards, so nothing scheduled after its producer may reuse
     * its bytes. fe_plan_memory does the same, so v1 options stay
     * byte-identical to it. */
    if (out_tidx >= 0 && tensor_to_lt[out_tidx] != -1)
        lts[tensor_to_lt[out_tidx]].last_use = g->n_nodes - 1;
    plan->n_lifetimes = n;

    /* In-place: an elementwise op that is the last reader of its input
     * writes its output over it, so the two share one region. */
    for (int i = 0; i < n; i++) root[i] = i;
    if (opt->in_place) {
        for (int step = 0; step < g->n_nodes; step++) {
            const FeNode *node = &g->nodes[g->topo_order[step]];
            if (!op_is_inplace_safe(node->op) || node->n_inputs < 1 ||
                node->n_outputs != 1) continue;
            int ti = node->inputs[0], to = node->outputs[0];
            int li = tensor_to_lt[ti], lo = tensor_to_lt[to];
            if (li < 0 || lo < 0) continue;
            if (lts[li].last_use != step) continue;   /* read again later */
            if (ti == out_tidx) continue;
            if (lts[li].size_bytes != lts[lo].size_bytes) continue;
            if (g->tensors[ti].dtype != DTYPE_FLOAT32 ||
                g->tensors[to].dtype != DTYPE_FLOAT32) continue;
            root[lo] = root[li];
            plan->n_inplace++;
        }
    }

    /* Buffers, in the order v1 would have visited them: the input, then
     * per step its outputs and then its workspace. */
    int nb = 0;
    for (int i = 0; i < n; i++) buf_of[i] = -1;
    int li = 0;
    size_t naive = 0;
    /* Lifetimes were created in first-use order (the input, first_use 0,
     * leads), so one cursor walks them alongside the steps. */
    for (int step = 0; step < g->n_nodes; step++) {
        for (; li < n && lts[li].first_use == step; li++) {
            size_t sz;
            if (!align_up_checked((size_t)lts[li].size_bytes, A, &sz))
                return plan_refuse(plan, FE_ERR_BOUNDS);   /* A2 */
            /* naive is a report figure only: saturate, never wrap */
            if (!add_checked(&naive, sz)) naive = SIZE_MAX;
            int r = root[li];
            while (root[r] != r) r = root[r];
            if (buf_of[r] == -1) {
                buf_of[r] = nb;
                pbuf[nb].size  = sz;
                pbuf[nb].first = lts[li].first_use;
                pbuf[nb].last  = lts[li].last_use;
                pbuf[nb].kind  = 0;
                pbuf[nb].id    = r;
                nb++;
            } else {
                PBuf *b = &pbuf[buf_of[r]];
                if (lts[li].last_use > b->last) b->last = lts[li].last_use;
                if (sz > b->size) b->size = sz;
            }
            buf_of[li] = buf_of[r];
        }
        if (!opt->plan_workspace) continue;
        int nidx = g->topo_order[step];
        int eff;
        size_t kws = fe_node_workspace_bytes(g, &g->nodes[nidx], tile, &eff);
        if (kws == 0) continue;
        size_t sz;
        if (!align_up_checked(kws, A, &sz))
            return plan_refuse(plan, FE_ERR_BOUNDS);       /* A2 */
        if (!add_checked(&naive, sz)) naive = SIZE_MAX;
        pbuf[nb].size  = sz;
        pbuf[nb].first = step;
        pbuf[nb].last  = step;
        pbuf[nb].kind  = 1;
        pbuf[nb].id    = nidx;
        nb++;
        plan->ws_bytes[nidx] = kws;
        plan->ws_tile[nidx]  = eff;
        if (kws > plan->workspace_peak_bytes) plan->workspace_peak_bytes = kws;
    }

    /* A2: the sum of every buffer's size (a chain buffer is the largest of
     * its members) bounds the lower bound, every offset + size place()
     * forms and the total; with the arena's headers on top it must fit
     * size_t, or the plan is refused before anything is placed. */
    size_t bufsum = 0;
    for (int b = 0; b < nb; b++)
        if (!add_checked(&bufsum, pbuf[b].size))
            return plan_refuse(plan, FE_ERR_BOUNDS);
    if (bufsum > SIZE_MAX - arena_header_bytes(n))
        return plan_refuse(plan, FE_ERR_BOUNDS);

    /* Lower bound: no placement of these buffers can need less than the
     * most bytes simultaneously live at any one step. */
    size_t lb = 0;
    for (int step = 0; step < g->n_nodes; step++) {
        size_t live = 0;
        for (int b = 0; b < nb; b++)
            if (pbuf[b].first <= step && step <= pbuf[b].last)
                live += pbuf[b].size;
        if (live > lb) lb = live;
    }
    plan->lower_bound_bytes = lb;
    plan->naive_bytes = naive;

    size_t total = place(ws, pbuf, nb, opt->algorithm);
    plan->total_activation_bytes = total;

    memset(plan->offsets, 0xFF, sizeof(plan->offsets));
    for (int i = 0; i < n; i++)
        plan->offsets[lts[i].tensor_idx] = pbuf[buf_of[i]].offset;
    for (int b = 0; b < nb; b++)
        if (pbuf[b].kind == 1) plan->ws_offset[pbuf[b].id] = pbuf[b].offset;
    ws->last_nb = nb;      /* publish: this pass succeeded */
    return FE_OK;
}

void fe_plan_workspace_init(FePlanWorkspace *ws) {
    if (ws) ws->last_nb = 0;   /* the only state that outlives a call */
}

size_t fe_plan_place_ws(FePlanBuffer *b, int n, FePlanAlgo algo,
                        FePlanWorkspace *ws) {
    if (!ws) return 0;
    ws->last_nb = 0;   /* ws->buf is about to stop holding a model's buffers */
    if (!b || n < 0 || n > FE_PLAN_MAX_BUFFERS) return 0;
    PBuf *pbuf = ws->buf;
    for (int i = 0; i < n; i++) {
        memset(&pbuf[i], 0, sizeof(PBuf));
        pbuf[i].size  = b[i].size;
        pbuf[i].first = b[i].first;
        pbuf[i].last  = b[i].last;
    }
    size_t peak = place(ws, pbuf, n, algo);
    for (int i = 0; i < n; i++) b[i].offset = pbuf[i].offset;
    return peak;
}

size_t fe_plan_place(FePlanBuffer *b, int n, FePlanAlgo algo) {
    return fe_plan_place_ws(b, n, algo, &s_default_ws);
}

size_t fe_plan_lower_bound(const FePlanBuffer *b, int n) {
    int max_step = -1;
    for (int i = 0; i < n; i++) if (b[i].last > max_step) max_step = b[i].last;
    size_t lb = 0;
    for (int s = 0; s <= max_step; s++) {
        size_t live = 0;
        for (int i = 0; i < n; i++)
            if (b[i].first <= s && s <= b[i].last) live += b[i].size;
        if (live > lb) lb = live;
    }
    return lb;
}

int fe_plan_workspace_buffers(const FePlanWorkspace *ws,
                              FePlanBuffer *out, int max) {
    if (!ws || !out || max <= 0) return 0;
    /* Clamp to the array: an uninitialised workspace may hold any count. */
    int n = ws->last_nb;
    if (n < 0) n = 0;
    if (n > FE_PLAN_MAX_BUFFERS) n = FE_PLAN_MAX_BUFFERS;
    if (n > max) n = max;
    for (int i = 0; i < n; i++) {
        out[i].size   = ws->buf[i].size;
        out[i].first  = ws->buf[i].first;
        out[i].last   = ws->buf[i].last;
        out[i].offset = ws->buf[i].offset;
    }
    return n;
}

int fe_plan_last_buffers(FePlanBuffer *out, int max) {
    return fe_plan_workspace_buffers(&s_default_ws, out, max);
}

size_t fe_plan_required_arena(int n_tensors, const FePlan *plan) {
    (void)n_tensors;
    size_t data = plan->total_activation_bytes;
    data = (data + _Alignof(FeTensor) - 1) & ~(size_t)(_Alignof(FeTensor) - 1);
    return data + (size_t)plan->n_lifetimes * sizeof(FeTensor);
}

FeStatus fe_plan_memory_ws(const FeGraph *g, FePlan *plan,
                           const FePlanOptions *opt, FePlanWorkspace *ws) {
    if (!ws) return FE_ERR_NULL;
    ws->last_nb = 0;
    if (!g || !plan || !opt) return FE_ERR_NULL;
    if (!g->topo_valid) return FE_ERR_SHAPE;

    /* Each successful plan_once publishes its own buffer set, so when the
     * budget search below gives up with FE_ERR_NOMEM, the published set is
     * the one for the plan it leaves in `plan`. */
    if (!opt->budget_bytes || !opt->plan_workspace)
        return plan_once(g, plan, opt, opt->conv_tile, ws);

    /* Budget: the largest tile that fits, halving from untiled. */
    int max_cols = 0;
    for (int i = 0; i < g->n_nodes; i++) {
        int r, c, cols;
        if (conv_gemm_dims(g, &g->nodes[i], &r, &c, &cols) && cols > max_cols)
            max_cols = cols;
    }
    int tile = 0;   /* untiled first */
    for (;;) {
        FeStatus s = plan_once(g, plan, opt, tile, ws);
        if (s != FE_OK) return s;
        if (fe_plan_required_arena(g->n_tensors, plan) <= opt->budget_bytes)
            return FE_OK;
        if (max_cols <= 1 || tile == 1) return FE_ERR_NOMEM;
        tile = tile == 0 ? max_cols / 2 : tile / 2;
        if (tile < 1) tile = 1;
    }
}

FeStatus fe_plan_memory_ex(const FeGraph *g, FePlan *plan,
                           const FePlanOptions *opt) {
    return fe_plan_memory_ws(g, plan, opt, &s_default_ws);
}

/* Is lifetime b an in-place output written over lifetime a? */
static int inplace_pair(const FeGraph *g, const FePlan *p,
                        const FeTensorLifetime *a, const FeTensorLifetime *b) {
    if (a->last_use != b->first_use) return 0;
    if (p->offsets[a->tensor_idx] != p->offsets[b->tensor_idx]) return 0;
    const FeNode *node = &g->nodes[g->topo_order[b->first_use]];
    return op_is_inplace_safe(node->op) && node->n_inputs >= 1 &&
           node->inputs[0] == a->tensor_idx &&
           node->outputs[0] == b->tensor_idx;
}

FeStatus fe_plan_verify(const FeGraph *g, const FePlan *p) {
    if (!g || !p) return FE_ERR_NULL;
    size_t total = p->total_activation_bytes;
    for (int i = 0; i < p->n_lifetimes; i++) {
        const FeTensorLifetime *a = &p->lifetimes[i];
        size_t ao = p->offsets[a->tensor_idx];
        if (ao + (size_t)a->size_bytes > total) return FE_ERR_BOUNDS;
        for (int j = i + 1; j < p->n_lifetimes; j++) {
            const FeTensorLifetime *b = &p->lifetimes[j];
            if (a->last_use < b->first_use || b->last_use < a->first_use)
                continue;
            size_t bo = p->offsets[b->tensor_idx];
            if (ao + (size_t)a->size_bytes <= bo ||
                bo + (size_t)b->size_bytes <= ao) continue;
            if (inplace_pair(g, p, a, b) || inplace_pair(g, p, b, a))
                continue;
            return FE_ERR_BOUNDS;
        }
    }
    for (int step = 0; step < g->n_nodes; step++) {
        int nidx = g->topo_order[step];
        size_t wb = p->ws_bytes[nidx];
        if (!wb) continue;
        size_t wo = p->ws_offset[nidx];
        if (wo + wb > total) return FE_ERR_BOUNDS;
        for (int i = 0; i < p->n_lifetimes; i++) {
            const FeTensorLifetime *a = &p->lifetimes[i];
            if (step < a->first_use || step > a->last_use) continue;
            size_t ao = p->offsets[a->tensor_idx];
            if (ao + (size_t)a->size_bytes <= wo || wo + wb <= ao) continue;
            return FE_ERR_BOUNDS;
        }
    }
    return FE_OK;
}

void fe_plan_report(const FeGraph *g, const FePlan *p, FePlanReport *r) {
    memset(r, 0, sizeof(*r));
    r->data_bytes         = p->total_activation_bytes;
    r->workspace_bytes    = p->workspace_peak_bytes;
    r->metadata_bytes     = (size_t)p->n_lifetimes * sizeof(FeTensor);
    r->lower_bound_bytes  = p->lower_bound_bytes;
    r->naive_bytes        = p->naive_bytes;
    r->n_tensor_lifetimes = p->n_lifetimes;
    r->n_inplace          = p->n_inplace;
    for (int i = 0; i < g->n_nodes; i++)
        if (p->ws_bytes[i]) r->n_workspace++;
}

/*
 * Every arena allocation fe_plan_apply makes, in order: the planned data
 * region, then one FeTensor header for each planned tensor that has none,
 * once per tensor however often the plan lists it. The rehearsal runs it on
 * a copy of the arena with bind == 0 and leaves g alone; the commit runs it
 * on the real arena with bind == 1 and stores each header in its entry.
 * Being one sequence, the commit makes exactly the requests the rehearsal
 * just made (same sizes, alignments, order, from the same starting state),
 * so it cannot fail and ends in the rehearsed arena state. Returns 0 if an
 * allocation fails. The caller has checked every tensor_idx.
 */
static int plan_reserve(FeArena *a, FeGraph *g, const FePlan *plan,
                        size_t data_bytes, int bind) {
    unsigned char seen[(FE_MAX_TENSORS + 7) / 8];
    memset(seen, 0, sizeof seen);
    if (data_bytes > 0 &&
        !fe_arena_alloc(a, data_bytes, FERRITE_PLANNER_ALIGN))
        return 0;
    for (int i = 0; i < plan->n_lifetimes; i++) {
        const int tidx = plan->lifetimes[i].tensor_idx;
        const unsigned char bit = (unsigned char)(1u << (tidx & 7));
        if (g->tensors[tidx].tensor || (seen[tidx >> 3] & bit)) continue;
        seen[tidx >> 3] |= bit;
        FeTensor *t = fe_arena_alloc(a, sizeof(FeTensor), _Alignof(FeTensor));
        if (!t) return 0;
        if (bind) g->tensors[tidx].tensor = t;
    }
    return 1;
}

/* Is base + off a multiple of align (nonzero)? Computed from the two
 * residues, each below align, so nothing is added that can overflow and no
 * out-of-range pointer is ever formed. */
static int addr_aligned(const void *base, size_t off, size_t align) {
    return ((size_t)((uintptr_t)base % align) + off % align) % align == 0;
}

FeStatus fe_plan_apply(FeGraph *g, FePlan *plan,
                        void *activation_buf, size_t buf_size,
                        FeArena *metadata_arena) {
    if (!g || !plan || !activation_buf || !metadata_arena) return FE_ERR_NULL;
    if (plan->n_lifetimes < 0 || plan->n_lifetimes > FE_MAX_ALLOCS)
        return FE_ERR_BOUNDS;

    /*
     * Everything is checked before anything is written, so a failure leaves
     * the graph, the plan and the arena exactly as they were. The plan may
     * come from a FEMD file (fe_model_load), so none of it is trusted.
     *
     * Capacity by subtraction: `data_bytes + meta_bytes` wrapped for a total
     * near SIZE_MAX and passed this check. meta_bytes cannot overflow:
     * n_lifetimes <= FE_MAX_ALLOCS.
     */
    const size_t data_bytes = plan->total_activation_bytes;
    const size_t meta_bytes = (size_t)plan->n_lifetimes *
                              align_up(sizeof(FeTensor), _Alignof(FeTensor));
    if (data_bytes > buf_size || meta_bytes > buf_size - data_bytes)
        return FE_ERR_NOMEM;

    /*
     * Every planned tensor must be a valid non-weight tensor whose bytes are
     * exactly its shape's bytes (kernels write by shape, and fe_tensor_copy
     * copies nbytes) and whose range lies inside the data region, checked
     * without forming off + size.
     */
    for (int i = 0; i < plan->n_lifetimes; i++) {
        const FeTensorLifetime *lt = &plan->lifetimes[i];
        const int tidx = lt->tensor_idx;
        if (tidx < 0 || tidx >= g->n_tensors || tidx >= FE_MAX_TENSORS)
            return FE_ERR_BOUNDS;
        const FeTensorEntry *e = &g->tensors[tidx];
        size_t nbytes;
        if (e->is_weight ||
            fe_shape_bytes(e->dtype, e->ndim, e->shape, &nbytes) != FE_OK ||
            lt->size_bytes < 0 || (size_t)lt->size_bytes != nbytes)
            return FE_ERR_SHAPE;
        const size_t off = plan->offsets[tidx];
        if (off > data_bytes || nbytes > data_bytes - off)
            return FE_ERR_BOUNDS;
        /* In range is not enough: an offset of 1 bound a float32 tensor
         * at a misaligned address (undefined behaviour; a trap on Xtensa).
         * The tensor's absolute address must be a multiple of its dtype's
         * element size -- checking the offset alone let a misaligned
         * activation_buf through. */
        if (!addr_aligned(activation_buf, off, fe_dtype_size(e->dtype)))
            return FE_ERR_BOUNDS;
    }

    /*
     * Rehearse every arena allocation on a copy of the arena (fe_arena_alloc
     * never writes the buffer); the buf_size check alone ignores alignment
     * padding. Only then commit, through the same plan_reserve, which
     * therefore cannot fail part-way.
     *
     * The data region is reserved before the headers: in the runtime the
     * metadata arena IS the activation buffer, and without the reservation
     * the header bump would land on the data offsets the planner carved
     * out (offset 0 when the input tensor has no lifetime), where kernels
     * writing tensor data would clobber the metadata.
     */
    FeArena dry = *metadata_arena;
    if (!plan_reserve(&dry, g, plan, data_bytes, 0)) return FE_ERR_NOMEM;
    if (!plan_reserve(metadata_arena, g, plan, data_bytes, 1))
        return FE_ERR_NOMEM;                      /* unreachable, see above */

    unsigned char *base = (unsigned char *)activation_buf;

    for (int i = 0; i < plan->n_lifetimes; i++) {
        int tidx = plan->lifetimes[i].tensor_idx;
        FeTensorEntry *e = &g->tensors[tidx];

        /* Fill the non-owning header (bound above, or the caller's own)
         * to point into the activation buffer. */
        e->tensor->data     = base + plan->offsets[tidx];
        e->tensor->dtype     = e->dtype;
        e->tensor->ndim      = e->ndim;
        e->tensor->nbytes    = (size_t)plan->lifetimes[i].size_bytes;
        e->tensor->owns_data = false;
        memcpy(e->tensor->shape, e->shape, e->ndim * sizeof(int));

        /* Compute strides */
        e->tensor->strides[e->ndim - 1] = 1;
        for (int d = e->ndim - 2; d >= 0; d--)
            e->tensor->strides[d] = e->tensor->strides[d+1] * e->shape[d+1];
    }

    /* Workspace: a window of the data region, or NULL for a v1 plan. */
    for (int n = 0; n < g->n_nodes; n++) {
        FeNode *node = &g->nodes[n];
        size_t wb = plan->ws_bytes[n];
        /* Without forming ws_offset + wb, which wrapped to a small value
         * for an offset near SIZE_MAX and pointed ws outside the buffer. */
        /* The kernels use it as a float array: a misaligned absolute
         * address is unusable too, whatever the offset. */
        if (wb && wb <= data_bytes && plan->ws_offset[n] <= data_bytes - wb &&
            addr_aligned(base, plan->ws_offset[n], sizeof(float))) {
            node->ws       = base + plan->ws_offset[n];
            node->ws_bytes = wb;
            node->ws_tile  = plan->ws_tile[n];
        } else {
            node->ws       = NULL;
            node->ws_bytes = 0;
            node->ws_tile  = 0;
        }
    }

    return FE_OK;
}

void fe_plan_print(const FeGraph *g, const FePlan *plan) {
    printf("Memory Plan: %zu bytes total activation memory\n",
           plan->total_activation_bytes);
    printf("%-20s %6s %8s %8s %8s\n",
           "Tensor", "Bytes", "Offset", "First", "Last");
    printf("%-20s %6s %8s %8s %8s\n",
           "------", "-----", "------", "-----", "----");

    for (int i = 0; i < plan->n_lifetimes; i++) {
        const FeTensorLifetime *lt = &plan->lifetimes[i];
        printf("%-20s %6d %8zu %8d %8d\n",
               g->tensors[lt->tensor_idx].name,
               lt->size_bytes,
               plan->offsets[lt->tensor_idx],
               lt->first_use,
               lt->last_use);
    }

    /* Compute how much memory buffer reuse saved */
    size_t naive_total = 0;
    for (int i = 0; i < plan->n_lifetimes; i++)
        naive_total += align_up((size_t)plan->lifetimes[i].size_bytes,
                                FERRITE_PLANNER_ALIGN);

    printf("\nNaive (no reuse): %zu bytes\n", naive_total);
    printf("Planned (reuse):  %zu bytes\n", plan->total_activation_bytes);
    if (naive_total > 0)
        printf("Savings:          %.1f%%\n",
               100.0 * (1.0 - (double)plan->total_activation_bytes
                                     / naive_total));
}