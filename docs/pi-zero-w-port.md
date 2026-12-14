# Raspberry Pi Zero W port — experimental, not validated

> **Status in v0.1.0: experimental and not validated. Do not rely on it.**
> A local reproduction of the CI `pi` job's exact steps (2026-12-14) found:
>
> 1. **The build fails.** `tools/bench.c` includes the x86-only `<cpuid.h>`
>    unconditionally, so `ferrite_tools`, and every test that links it
>    (29 of 43), does not compile for ARM.
> 2. **The tests that do build fail under QEMU.** `FERRITE_SANITIZE` defaults to
>    ON, and LeakSanitizer aborts under qemu-user. With
>    `ASAN_OPTIONS=detect_leaks=0`, the 14 tests that built passed (diagnostic
>    only).
> 3. **The binaries are not ARMv6.** The preset sets no `-mcpu`/`-march`, and
>    Ubuntu's `arm-linux-gnueabihf` toolchain and libc target ARMv7 (Thumb-2,
>    VFPv3). Under QEMU's ARM1176 model (`QEMU_CPU=arm1176`), the binaries stop
>    with SIGILL. A real Pi Zero W build needs an ARMv6 hard-float sysroot
>    (Raspberry Pi OS) and `-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard`.
> 4. **Host packaging differs.** Newer Ubuntu releases (26.04) ship no
>    `qemu-user-static`, only `qemu-user`'s `qemu-arm`, while the preset
>    hard-codes `qemu-arm-static`.
>
> The CI `pi` job is therefore non-gating (`continue-on-error`).

Intended target: Raspberry Pi Zero W / Pi Zero 2 W running Raspberry Pi OS Lite
(64-bit kernel, 32-bit userspace ARMv6 hard-float build). See the status above:
this release does not meet that target.

## What ships

- `cmake/raspberry-pi-zero-w.toolchain.cmake` — cross toolchain preset using
  `arm-linux-gnueabihf-gcc`, intended for the ARM1176 (Armv6), but it sets no
  CPU flags (see status, item 3): AVX2/NEON off,
  parallel/profiler/quant on, device-sized ceilings, and a
  `CMAKE_CROSSCOMPILING_EMULATOR` entry intended to let `ctest` run the suite
  under QEMU user-mode emulation.
- `-mavx2 -mfma` flags: now only emitted for x86 builds; `bench_avx2`/
  `bench_matmul_avx2` are excluded entirely when the AVX2 backend is off. An
  x86-only-SIMD request on a non-x86 target is a CMake-time `FATAL_ERROR`,
  not a silent scalar downgrade.

## Build

```sh
sudo apt-get install gcc-arm-linux-gnueabihf qemu-user-static ninja-build
cmake -S . -B build-pi -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE=cmake/raspberry-pi-zero-w.toolchain.cmake
cmake --build build-pi
ctest --test-dir build-pi        # under QEMU, nothing to flash
```

As of v0.1.0 these commands fail; see the status at the top.

To cross the same build to a board (or run tests there), override
`CMAKE_CROSSCOMPILING_EMULATOR`.

To include the full host stack on-device (the Pi has RAM + a filesystem, so
the importer/optimizer are viable), add
`-DFERRITE_ENABLE_IMPORTER=ON -DFERRITE_ENABLE_OPTIM=ON`. The model family
that these ceilings fit is in `docs/roadmap.md`; raise `FE_MAX_NODES` etc.
for bigger graphs.

## Runtime choice

The Pi is a full-Linux target and single-core, so the scalar **and** the
row-parallel scheduler both matter less than cache behavior. Run-time
recommendations for the shipped model class:

- prefer INT8 (per-channel) quantized weights via `fe_quantize_model` —
  halves memory-bandwidth pressure, the dominant cost on ARM1176;
- keep `FERRITE_ENABLE_PARALLEL=ON` in the toolchain preset — the chunked
  row-parallel GEMM (`fe_gemm_parallel`) spreads one core's cycles across the
  system scheduler only when it wins; pool calls report "unsupported"
  otherwise.

## Stretch (not done)

- NEON backend (`FERRITE_ENABLE_NEON`): the original Pi Zero's ARM1176 has no
  NEON; a `fe_matmul_neon` backend belongs on Pi Zero 2 W+ (Cortex-A53+). The
  simd backend-selection seam (`simd/backend.h`) already supports the slot.

## Verification status

- **Not validated.** The CI `pi` job's steps were reproduced locally on 2026-12-14
  with Ubuntu's armhf cross toolchain and `qemu-arm`; they fail as described in
  the status at the top. The job is non-gating.
- No run on Pi hardware has been made.