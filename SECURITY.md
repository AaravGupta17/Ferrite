# Security policy

## Supported versions

Ferrite is pre-1.0 software (v0.1.0 is its first public release). Only the latest commit on `main` and the most recent tagged release receive fixes.

## Reporting a vulnerability

Please report suspected vulnerabilities **privately**, through GitHub's "Report a vulnerability" (private security advisory) on this repository. Do not open a public issue.

Include:
* the affected commit;
* the input (an ONNX or FEMD file, or a minimal generator for one);
* the build configuration (host or ESP-IDF, sanitizer flags);
* what you observed.

We aim to acknowledge within 7 days. There is no bug bounty.

## Threat model: what is and is not in scope

| Input | Status |
|---|---|
| **ONNX files** given to `ferrite_compile` / the importer | Parsed defensively and fuzzed (libFuzzer harness `fuzz/fuzz_onnx.c`, run in CI). Memory-safety bugs here are in scope. |
| **FEMD artifacts** given to `fe_model_load` / `fe_model_load_mem` | The loader validates structure, extents, plan bounds and lifetimes (see `docs/FEMD_FORMAT.md`). It does **not** validate node attributes or operator dtype/shape signatures, although the loader and executor are fuzzed (`fuzz/fuzz_femd.c`, run in CI). Loading an FEMD from an untrusted source is **not currently a supported use**. Reports are still welcome. |
| Tensors passed to `fe_model_run` | Checked against the artifact's input shape, dtype, density and alignment (`runtime/model_ser.h`). In scope. |
| Firmware images, ESP-IDF, toolchains, Python export dependencies | Out of scope. Report upstream. |

In the reference firmware, the model is compiled into flash at build time, so the FEMD is part of the firmware image, not a runtime input.

## Known limitations relevant to security

* The FEMD loader does not validate node attributes (see above).
* Heap fragmentation after load-time weight-arena sizing on ESP32-S3 (internal measurement; see `docs/esp32s3/REPRODUCE.md`). This is a resource issue, not a memory-safety issue.
