/* Scratch harness (not part of Ferrite): load a FEMD file through
 * fe_model_load_mem exactly as the firmware does with its embedded array,
 * run the firmware's 12-window test bank and mem_audit's LCG input, and
 * print raw outputs as %.9g for comparison against ONNX Runtime.
 * usage: femd_bank_run <model.femd> */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "allocator.h"
#include "tensor.h"
#include "model_ser.h"
#include "test_bank.h"

static unsigned char femd[256 * 1024] __attribute__((aligned(16)));
static unsigned char wbuf[112u * 1024u] __attribute__((aligned(64)));   /* firmware WEIGHT_ARENA */
static unsigned char abuf[512u * 1024u] __attribute__((aligned(64)));
static unsigned char iobuf[8u * 1024u]  __attribute__((aligned(64)));   /* firmware IO_ARENA */

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    size_t n = fread(femd, 1, sizeof femd, f);
    fclose(f);

    FeArena wa, aa, io;
    FeModel m;
    fe_arena_init(&wa, wbuf, sizeof wbuf);
    fe_arena_init(&io, iobuf, sizeof iobuf);
    FeStatus s = fe_model_load_mem(femd, n, &wa, &m);
    printf("load status %d  femd %zu bytes  weight arena used %zu of %zu\n",
           (int)s, n, fe_arena_used(&wa), sizeof wbuf);
    if (s != FE_OK) return 4;
    /* Same sizing rule as the firmware: plan bound + 16 KB slack. */
    size_t act_want = (size_t)m.plan.total_activation_bytes + 16u * 1024u;
    fe_arena_init(&aa, abuf, act_want);
    printf("nodes %d tensors %d planned %zu act arena %zu\n", m.graph.n_nodes,
           m.graph.n_tensors, (size_t)m.plan.total_activation_bytes, act_want);

    FeTensor *in = fe_arena_alloc_tensor(&io, DTYPE_FLOAT32, m.in_ndim, m.in_shape);
    int osh[2] = {1, 3};
    FeTensor *out = fe_arena_alloc_tensor(&io, DTYPE_FLOAT32, 2, osh);
    if (!in || !out) return 5;

    for (int w = 0; w < TEST_BANK_WINDOWS + 1; w++) {
        float *x = (float *)in->data;
        if (w < TEST_BANK_WINDOWS) {
            for (int i = 0; i < TEST_BANK_CHANNELS * TEST_BANK_LENGTH; i++) x[i] = test_bank[w][i];
        } else { /* mem_audit's seeded LCG input */
            uint32_t seed = 12345u;
            for (int i = 0; i < 2 * 512; i++) {
                seed = seed * 1664525u + 1013904223u;
                float u = (float)(seed >> 8) / 16777216.0f;
                x[i] = 2.0f * u - 1.0f;
            }
        }
        s = fe_model_run(&m, &wa, &aa, in, out);
        const float *y = (const float *)out->data;
        printf("OUT %d %d %.9g %.9g %.9g\n", w, (int)s, y[0], y[1], y[2]);
        if (s != FE_OK) return 6;
    }
    printf("act arena peak %zu\n", fe_arena_peak(&aa));
    return 0;
}
