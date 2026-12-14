// planner/memory_planner.h
#ifndef FERRITE_MEMORY_PLANNER_H
#define FERRITE_MEMORY_PLANNER_H

#include "types.h"
#include "graph.h"
#include "allocator.h"
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

/* FE_MAX_ALLOCS (planner allocation ceiling) comes from core/config.h via
 * types.h, itself included above. */

/* The planner indexes its tables by tensor index, so the allocation ceiling
 * can never be smaller than the registry ceiling. A device preset that
 * overrides one without the other is a build-time error, not an OOB runtime
 * surprise. */
_Static_assert(FE_MAX_ALLOCS >= FE_MAX_TENSORS,
               "FE_MAX_ALLOCS must be >= FE_MAX_TENSORS (planner tables "
               "are indexed by tensor index)");

/*
 * Lifetime of a single tensor in the graph.
 * Expressed as indices into the topological order.
 */
typedef struct {
    int tensor_idx;   /* index into g->tensors[]         */
    int first_use;    /* topo step when first produced   */
    int last_use;     /* topo step when last consumed    */
    int size_bytes;   /* bytes required, 0..FE_PLAN_MAX_TENSOR_BYTES */
} FeTensorLifetime;

/*
 * The most bytes one planned tensor may have (A2). size_bytes above is an
 * int, a FEMD file stores it in a 32-bit field, and fe_model_load refuses
 * anything above INT32_MAX, so this is the largest size every stage can
 * represent: 2^31 - 4 bytes of float32 plans, saves and loads; 2^31 is
 * refused. Every planner entry point (fe_plan_memory, fe_plan_memory_ex,
 * fe_plan_memory_ws) refuses a planned tensor whose shape fe_shape_bytes
 * rejects or whose bytes exceed this, with FE_ERR_SHAPE and no plan, and
 * refuses with FE_ERR_BOUNDS a plan whose buffer bytes (summed, aligned,
 * plus the arena's tensor headers) would not fit size_t. The size was
 * converted to int unchecked, so a 2^31-byte tensor planned as -2^31 and
 * a 2^32-byte one as 0, and ferrite_compile wrote artifacts the loader
 * refused.
 */
#define FE_PLAN_MAX_TENSOR_BYTES INT32_MAX

/*
 * A buffer allocation: a contiguous region of the activation buffer
 * assigned to one or more tensors whose lifetimes don't overlap.
 */
typedef struct {
    size_t offset;      /* byte offset from activation buffer base */
    size_t size_bytes;  /* size of this region                     */
    int    tensor_idx;  /* which tensor currently owns this region  */
} FeBufferAlloc;

/*
 * FePlan — the result of memory planning.
 *
 * Contains:
 *   - per-tensor buffer offsets (index into activation buffer)
 *   - total activation buffer size required
 *   - lifetime analysis results for inspection/debugging
 *   - (v2) the graph input's lifetime and every kernel workspace
 */
typedef struct {
    size_t          total_activation_bytes;  /* size of the data region:
                                              * tensors + planned workspace */
    size_t          offsets[FE_MAX_ALLOCS];  /* offset per tensor index    */
    FeTensorLifetime lifetimes[FE_MAX_ALLOCS];
    int             n_lifetimes;

    /* --- v2 plan contents (all zero for a v1 plan) ------------------- */

    /* The graph input has a lifetime in the plan: the caller's input is
     * copied into the arena at the start of a run, and its bytes are
     * reused once its last consumer has executed. */
    int             input_planned;

    /* Kernel workspace, indexed by node index. ws_bytes[n] == 0 means node
     * n has none planned (a v1 plan: the kernel falls back to malloc). The
     * workspace is live only while its node executes. ws_tile[n] is the
     * number of im2col columns the kernel may materialise at once. */
    size_t          ws_offset[FE_MAX_NODES];
    size_t          ws_bytes [FE_MAX_NODES];
    int             ws_tile  [FE_MAX_NODES];

    /* Host-side analysis, not serialised. */
    int             algorithm;          /* FePlanAlgo used              */
    int             n_inplace;          /* ops that write over input    */
    size_t          lower_bound_bytes;  /* max over steps of live bytes */
    size_t          naive_bytes;        /* every buffer its own region  */
    size_t          workspace_peak_bytes;
} FePlan;

/* How buffers are assigned offsets. */
typedef enum {
    /* The original planner: visit tensors in order of first use and reuse
     * the smallest whole freed slot that fits. Slots are never split or
     * merged. Kept, byte for byte, as the baseline every earlier result
     * was measured against. */
    FE_PLAN_GREEDY_V1 = 0,
    /* Size-ordered first-fit: visit buffers largest first and place each
     * at the lowest offset that does not collide with any already-placed
     * buffer whose lifetime overlaps. The strategy family TFLM's
     * GreedyMemoryPlanner belongs to. */
    FE_PLAN_SIZE_FIRST_FIT = 1,
    /* First-fit under several visiting orders -- size, size x lifetime,
     * lifetime, first use -- keeping the smallest. Never worse than
     * size-ordered first-fit; the planner v2 default. */
    FE_PLAN_PORTFOLIO = 2,
} FePlanAlgo;

typedef struct {
    FePlanAlgo algorithm;
    int    plan_input;      /* give the graph input a reusable lifetime   */
    int    plan_workspace;  /* plan kernel scratch instead of malloc      */
    int    in_place;        /* elementwise unary ops overwrite their input */
    int    conv_tile;       /* im2col columns per tile; 0 = untiled       */
    size_t budget_bytes;    /* >0: pick the largest conv_tile whose arena
                             * (data + metadata) fits; fail if none does  */
    size_t align;           /* buffer alignment; 0 = FERRITE_PLANNER_ALIGN.
                             * Plan a device artifact at the device's own
                             * alignment (4 on the ESP32's scalar kernels),
                             * not the host's SIMD 64. Power of two.       */
} FePlanOptions;

/* Everything on: the planner ferrite-compile uses. */
void fe_plan_options_default(FePlanOptions *o);
/* Exactly the original behaviour of fe_plan_memory. */
void fe_plan_options_v1(FePlanOptions *o);

/*
 * Analyse tensor lifetimes and produce a static memory plan.
 *
 * After this call:
 *   plan->offsets[i] = byte offset in activation buffer for tensor i
 *   plan->total_activation_bytes = minimum buffer size required
 *
 * Weights are excluded — they have their own arena.
 * Input tensor is excluded — it's provided by the caller.
 *
 * This is the original (v1) planner: fe_plan_memory_ex with
 * fe_plan_options_v1 produces an identical plan. The graph output
 * (fe_graph_find_output) stays live to the last step, because the runtime
 * copies it out after the run; a graph whose output is the last node's (or
 * read by a final OUTPUT node) gets the same plan as before that rule.
 */
FeStatus fe_plan_memory(const FeGraph *g, FePlan *plan);

/*
 * Plan with explicit options. With a budget set, returns FE_ERR_NOMEM when
 * no tile size fits it -- a build-time refusal, where the alternative is a
 * run-time allocation failure on the device -- and leaves the smallest plan
 * it found in `plan` so the caller can report the shortfall.
 *
 * NOT reentrant and NOT thread-safe: this is fe_plan_memory_ws on one
 * private, file-static workspace. Use fe_plan_memory_ws to plan from more
 * than one thread.
 */
FeStatus fe_plan_memory_ex(const FeGraph *g, FePlan *plan,
                           const FePlanOptions *opt);

/*
 * Arena bytes fe_plan_apply will consume: the data region plus one FeTensor
 * per planned lifetime. Exact, given an arena whose base is aligned to
 * FERRITE_PLANNER_ALIGN. This is the number to size the arena with.
 */
size_t fe_plan_required_arena(int n_tensors, const FePlan *plan);

/* Workspace bytes a node needs at the given im2col tile (0 = untiled), and
 * the tile it will actually use. The single definition both the planner and
 * the kernels use (ops/im2col_ws.h), so the two cannot disagree. Returns 0,
 * with *eff_tile 0, for a node with no workspace or one whose size does not
 * fit size_t (computed in 64 bits and checked, never wrapped). */
size_t fe_node_workspace_bytes(const FeGraph *g, const FeNode *node,
                               int tile, int *eff_tile);

/*
 * Check a plan is sound: every pair of buffers live at the same step
 * occupies disjoint bytes (in-place pairs excepted, which share by design),
 * and every buffer lies inside the data region. FE_OK or FE_ERR_BOUNDS.
 * O(n^2); for tests and tools.
 */
FeStatus fe_plan_verify(const FeGraph *g, const FePlan *plan);

typedef struct {
    size_t data_bytes;          /* == total_activation_bytes      */
    size_t workspace_bytes;     /* largest single workspace       */
    size_t metadata_bytes;      /* FeTensor structs in the arena  */
    size_t lower_bound_bytes;
    size_t naive_bytes;
    int    n_tensor_lifetimes;
    int    n_workspace;
    int    n_inplace;
} FePlanReport;

void fe_plan_report(const FeGraph *g, const FePlan *plan, FePlanReport *r);

/*
 * The placement problem on its own, for comparing algorithms on identical
 * inputs: n buffers, each `size` bytes (already aligned) and live over the
 * inclusive step interval [first, last]. fe_plan_place assigns `offset`s
 * and returns the peak; fe_plan_lower_bound returns the most bytes live at
 * any one step, below which no placement can go. fe_plan_last_buffers
 * copies out the buffer set the most recent fe_plan_memory_ex placed (after
 * in-place merging), so a model's buffers can be handed to another planner.
 */
typedef struct {
    size_t size;
    int    first, last;
    size_t offset;
} FePlanBuffer;

/* fe_plan_place and fe_plan_last_buffers are the workspace functions below
 * on the same private file-static workspace fe_plan_memory_ex uses: NOT
 * reentrant and NOT thread-safe. fe_plan_last_buffers reports the buffer
 * set of the last successful planning pass made through that workspace, and
 * 0 after any failed planning call or any fe_plan_place call. (Before the
 * workspace API it returned the previous plan's buffers after an early
 * failure.) */
size_t fe_plan_place(FePlanBuffer *b, int n, FePlanAlgo algo);
size_t fe_plan_lower_bound(const FePlanBuffer *b, int n);
int    fe_plan_last_buffers(FePlanBuffer *out, int max);

/* ------------------------------------------------------------------------
 * Reentrant planning: caller-owned workspaces.
 *
 * FePlanWorkspace holds every byte of scratch the v2 planner and the
 * placement algorithms use, plus the published buffer set. Its fields are
 * private: they are declared here only so callers can allocate it.
 *
 * Ownership and lifetime
 *   - The caller owns each workspace. It is large (about 128 KiB with the
 *     desktop ceilings, about 8 KiB with the ESP32 preset), so give it
 *     static or heap storage, never an automatic (stack) variable.
 *   - The scratch needs no initialisation: every planning or placement call
 *     writes it before reading it. fe_plan_workspace_init resets only the
 *     published buffer set; a zero-filled workspace is already initialised.
 *     A workspace of arbitrary bytes is safe to plan with, and
 *     fe_plan_workspace_buffers never reads past its arrays.
 *
 * Published buffer set (fe_plan_workspace_buffers)
 *   - Every fe_plan_memory_ws / fe_plan_place_ws call empties it on entry.
 *   - Each successful planning pass publishes that pass's buffers. A budget
 *     search that ends in FE_ERR_NOMEM keeps the buffers of the plan it
 *     leaves in `plan`; any other failure leaves the set empty.
 *   - fe_plan_place_ws leaves it empty: placed offsets go to the caller's
 *     array, not the workspace.
 *
 * Concurrency
 *   - A workspace serves one planning or placement call at a time.
 *   - Calls with distinct workspaces and distinct output FePlans may run
 *     concurrently, on different graphs or on the same graph.
 *   - The planner only reads the graph. Concurrent planning of a graph is
 *     safe only while no thread modifies that graph: fe_plan_apply, shape
 *     inference, optimisation, graph construction, and runtimes sharing a
 *     graph all write it and are outside this guarantee.
 *   - fe_plan_memory (v1) uses no workspace and only its own stack; the
 *     legacy v2 functions above use one shared workspace and must not be
 *     called concurrently with each other.
 * ------------------------------------------------------------------------ */

#define FE_PLAN_MAX_BUFFERS (FE_MAX_ALLOCS + FE_MAX_NODES)

/* Private to the planner: one region to place (a tensor, an in-place chain
 * of tensors sharing bytes, or one node's workspace). */
typedef struct {
    size_t size;     /* aligned */
    int    first, last;
    int    kind;     /* 0 tensor root, 1 workspace */
    int    id;       /* lifetime index or node index */
    size_t offset;
    int    placed;
} FePlanPBuf_;

/* Private to the planner: a free slot of the v1-style greedy placement. */
typedef struct {
    size_t offset, size;
    int    freed_at;
} FePlanSlot_;

typedef struct FePlanWorkspace {
    /* All fields private. */
    FePlanPBuf_        buf[FE_PLAN_MAX_BUFFERS];      /* buffers to place     */
    int                order[FE_PLAN_MAX_BUFFERS];    /* first-fit visit order */
    int                root[FE_MAX_ALLOCS];           /* in-place union-find   */
    int                buf_of[FE_MAX_ALLOCS];         /* lifetime -> buffer    */
    int                last_nb;                       /* published buffer count */
    const FePlanPBuf_ *sort_base;                     /* sort comparator: buffers */
    int                sort_ord;                      /* sort comparator: order   */
    FePlanSlot_        pool[FE_PLAN_MAX_BUFFERS];     /* greedy v1 free list   */
    int                nbr[FE_PLAN_MAX_BUFFERS];      /* first-fit neighbours  */
    size_t             best_off[FE_PLAN_MAX_BUFFERS]; /* portfolio best offsets */
} FePlanWorkspace;

/* Reset the published buffer set. Optional for zero-filled storage. */
void     fe_plan_workspace_init(FePlanWorkspace *ws);

/* fe_plan_memory_ex on a caller-owned workspace. Same results, byte for
 * byte. FE_ERR_NULL if any pointer is NULL. */
FeStatus fe_plan_memory_ws(const FeGraph *g, FePlan *plan,
                           const FePlanOptions *opt, FePlanWorkspace *ws);

/* fe_plan_place on a caller-owned workspace. Returns 0 (and places nothing)
 * for a NULL pointer or n outside [0, FE_PLAN_MAX_BUFFERS]. */
size_t   fe_plan_place_ws(FePlanBuffer *b, int n, FePlanAlgo algo,
                          FePlanWorkspace *ws);

/* Copy out up to max buffers of the workspace's published set (after
 * in-place merging, so it can be handed to another planner). Returns the
 * number copied; 0 for a NULL pointer or max <= 0. */
int      fe_plan_workspace_buffers(const FePlanWorkspace *ws,
                                   FePlanBuffer *out, int max);

/*
 * Apply the plan to the graph: assign tensor data pointers
 * from the provided activation buffer using pre-computed offsets.
 *
 * Must be called once before fe_runtime_run when using the planner.
 * The activation_buf must be at least plan->total_activation_bytes bytes.
 *
 * FeTensor metadata structs are arena-allocated from metadata_arena;
 * the first plan->total_activation_bytes bytes of that arena are
 * reserved as the data region so metadata never collides with data
 * (the runtime passes the activation arena itself as metadata_arena).
 *
 * With a v2 plan it also points each node's workspace (node->ws) into the
 * data region, and the graph input gets an arena tensor like any other;
 * the caller copies its input into that tensor's data. A workspace whose
 * range does not lie inside the data region, or whose absolute address
 * (activation_buf + offset) is not a multiple of 4, is left NULL (the
 * kernel then allocates its own).
 *
 * Alignment is checked on absolute addresses: activation_buf + offset must
 * be a multiple of the tensor's element size (1, 2, 4 or 8 bytes) for
 * every planned tensor, so both a misaligned offset and a misaligned
 * activation_buf are refused. Align activation_buf to FERRITE_PLANNER_ALIGN
 * (which the planner's offsets and the SIMD kernels assume, and
 * fe_plan_required_arena's sizing depends on); the element-size check is
 * the minimum enforced. A plan made with FePlanOptions.align below a
 * planned tensor's element size is refused for the same reason.
 *
 * The plan is validated before anything is written, so on failure the
 * graph, plan and arena are unchanged:
 *   FE_ERR_NOMEM  total_activation_bytes plus the metadata does not fit
 *                 buf_size, or the reservation and headers (alignment
 *                 padding included) do not fit metadata_arena
 *   FE_ERR_BOUNDS n_lifetimes out of range, a lifetime's tensor index out
 *                 of range, its [offset, offset + size) outside the data
 *                 region, or activation_buf + offset not a multiple of its
 *                 element size
 *   FE_ERR_SHAPE  a lifetime names a weight, a tensor whose shape
 *                 fe_shape_bytes rejects, or size_bytes differing from the
 *                 shape's byte count
 */
FeStatus fe_plan_apply(FeGraph *g, FePlan *plan,
                        void *activation_buf, size_t buf_size,
                        FeArena *metadata_arena);

/* Print the memory plan for debugging. */
void fe_plan_print(const FeGraph *g, const FePlan *plan);

#endif // FERRITE_MEMORY_PLANNER_H
