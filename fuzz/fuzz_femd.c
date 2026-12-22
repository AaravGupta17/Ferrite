/*
 * fuzz/fuzz_femd.c — the FEMD-artifact fuzz target.
 *
 * Feeds arbitrary bytes to fe_model_load_mem and, when the loader accepts
 * them, runs the model once on a fixed input. The contract under test: a
 * hostile artifact is refused by the loader or fails with an FeStatus from
 * a kernel; it never crashes, hangs or reads outside its buffers.
 *
 * Built two ways, like the ONNX target:
 *   - fuzz_femd_runner: replays the files named on the command line (CTest);
 *   - fuzz_femd_fuzzer: libFuzzer (FERRITE_FUZZ=ON), which defines
 *     FERRITE_LIBFUZZER and supplies main().
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/allocator.h"
#include "../core/tensor.h"
#include "../planner/memory_planner.h"
#include "../runtime/model_ser.h"

/* Artifacts asking for more than this are not run: the limit bounds the time
 * of one input, not what the loader accepts. */
#define FUZZ_ARENA_BYTES (1u << 20)

static unsigned char g_weights[FUZZ_ARENA_BYTES] __attribute__((aligned(64)));
static unsigned char g_act[FUZZ_ARENA_BYTES]     __attribute__((aligned(64)));
static FeModel g_model;

static int fuzz_femd_input(const uint8_t *data, size_t size) {
    /* An exact-size heap copy, so ASan sees a read past the artifact. */
    uint8_t *buf = malloc(size ? size : 1);
    if (!buf) return 0;
    if (size) memcpy(buf, data, size);

    int ran = 0;
    FeArena wa, aa;
    FeModel *m = &g_model;
    if (fe_arena_init(&wa, g_weights, sizeof g_weights) == FE_OK &&
        fe_arena_init(&aa, g_act, sizeof g_act) == FE_OK &&
        fe_model_load_mem(buf, size, &wa, m) == FE_OK) {
        const FeTensorEntry *oe = &m->graph.tensors[m->out_tidx];
        const FeTensorEntry *ie = &m->graph.tensors[m->in_tidx];
        size_t in_bytes = 0, out_bytes = 0;
        if (fe_plan_required_arena(m->graph.n_tensors, &m->plan)
                <= sizeof g_act &&
            fe_shape_bytes(ie->dtype, m->in_ndim, m->in_shape, &in_bytes)
                == FE_OK && in_bytes <= FUZZ_ARENA_BYTES &&
            fe_shape_bytes(oe->dtype, oe->ndim, oe->shape, &out_bytes)
                == FE_OK && out_bytes <= FUZZ_ARENA_BYTES) {
            FeTensor *in  = fe_tensor_alloc(ie->dtype, m->in_ndim, m->in_shape);
            FeTensor *out = fe_tensor_alloc(oe->dtype, oe->ndim, oe->shape);
            if (in && out) {
                memset(in->data, 0, in->nbytes);
                ran = fe_model_run(m, &wa, &aa, in, out) == FE_OK;
            }
            fe_tensor_free(in);
            fe_tensor_free(out);
        }
    }
    free(buf);
    return ran;
}

#ifdef FERRITE_LIBFUZZER
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fuzz_femd_input(data, size);
    return 0;
}
#else
/* `--run` before the files: every one must also load and run, so a seed that
 * a format change made useless fails the test instead of passing vacuously. */
int main(int argc, char **argv) {
    int first = 1, must_run = 0;
    if (argc > 1 && strcmp(argv[1], "--run") == 0) must_run = 1, first = 2;
    if (argc <= first) {
        fprintf(stderr, "usage: %s [--run] <artifact>...\n", argv[0]);
        return 2;
    }
    for (int i = first; i < argc; i++) {
        FILE *f = fopen(argv[i], "rb");
        if (!f) {
            fprintf(stderr, "fuzz: cannot open %s\n", argv[i]);
            return 2;
        }
        uint8_t *buf = malloc(FUZZ_ARENA_BYTES);
        size_t n = buf ? fread(buf, 1, FUZZ_ARENA_BYTES, f) : 0;
        fclose(f);
        const int ran = fuzz_femd_input(buf, n);

        /* Deterministic mutations: every prefix, then every byte flipped
         * three ways. Cheap, and it needs no fuzzer runtime. */
        const size_t cap = n < 4096 ? n : 4096;
        for (size_t k = 0; k < cap; k++) fuzz_femd_input(buf, k);
        for (size_t k = 0; k < cap; k++) {
            static const uint8_t flip[3] = {0x01, 0x80, 0xFF};
            for (int j = 0; j < 3; j++) {
                buf[k] ^= flip[j];
                fuzz_femd_input(buf, n);
                buf[k] ^= flip[j];
            }
        }
        free(buf);
        if (must_run && !ran) {
            fprintf(stderr, "fuzz: %s did not load and run\n", argv[i]);
            return 1;
        }
    }
    printf("fuzz: replayed %d FEMD artifacts and their mutations, no crash\n",
           argc - first);
    return 0;
}
#endif
