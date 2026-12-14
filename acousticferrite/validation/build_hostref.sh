#!/bin/sh
# Build the host reference harness (femd_bank_run.c) against the Ferrite
# device-runtime sources with the ESP-IDF component's config.h first on the
# include path, so the device ceilings and FERRITE_PLANNER_ALIGN 4 apply.
# Run from the repository root:   sh acousticferrite/validation/build_hostref.sh OUTPUT
# CC defaults to cc. The one expected warning is an unused variable in
# test_bank.h (test_bank_labels).
set -eu
out=${1:?usage: build_hostref.sh OUTPUT}
CC=${CC:-cc}
SRC="core/allocator.c core/tensor.c core/log.c core/fp16.c core/platform.c graph/graph.c
 optim/shape_infer.c ops/matmul.c ops/activations.c ops/conv1d.c ops/conv2d.c ops/elementwise.c
 ops/gemm.c ops/math.c ops/norm.c ops/pool.c ops/sequence.c simd/backend.c simd/scalar.c
 planner/memory_planner.c quantization/quant.c tools/profiler.c runtime/kernels.c
 runtime/exec_plan.c runtime/engine.c runtime/model_ser.c"
INC="-Iidf/ferrite/config -Icore -Igraph -Ioptim -Iops -Isimd -Iplanner -Iquantization -Itools -Iruntime -Iacousticferrite/firmware/main"
DEF="-DFERRITE_NO_IMPORTER -DFERRITE_NO_OPTIM -DFERRITE_NO_COMPILER -DFERRITE_NO_PARALLEL -DFERRITE_NO_AVX2 -DFERRITE_NO_PROFILER -DFERRITE_NO_FLOAT64 -D_POSIX_C_SOURCE=199309L"
# shellcheck disable=SC2086
$CC -std=c11 -O2 -Wall -Wextra $DEF $INC acousticferrite/validation/femd_bank_run.c $SRC -lm -lpthread -o "$out"
echo "built $out"
