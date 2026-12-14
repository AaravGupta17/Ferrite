# ESP32-S3 validation: tools and reference data

The procedure is in [`../../docs/esp32s3/REPRODUCE.md`](../../docs/esp32s3/REPRODUCE.md).
This folder holds what that procedure uses. All of it was produced or used by the Ferrite authors on one ESP32-S3 board on 2026-12-08. **None of it is an independent result.**

## Tools

| File | What it is | Provenance |
|---|---|---|
| `capture.py` | Resets the board through RTS and records the raw UART log until `done.` (pyserial) | The script used for the Stage 2, repeat and heap-layout captures, unchanged. Its comment names our port (COM5); the port is an argument. |
| `femd_bank_run.c` | Host reference: loads the FEMD with `fe_model_load_mem` and runs the firmware's 12-window bank | Unchanged from the version that produced `reference/host_reference_femd_bank_run_devcfg.log` (its header still calls it a scratch harness) |
| `build_hostref.sh` | Builds `femd_bank_run` against the device configuration | New; the command line recorded with the reference log |
| `compare_host_ref.py` | Compares two host-reference logs | New |
| `elf_symbol_sha256.py` | Hashes the embedded `acoustic_model_femd` and `test_bank` symbols in a firmware ELF | New; checked against the Stage 2 ELF |
| `make_expected_outputs.py` | Device vs host table per window | Unchanged from the one that produced `reference/expected_outputs.csv` |
| `make_source_manifest.py` | Line-ending-independent sha256 of every file the firmware compiles from | Unchanged from the one that produced `reference/validated_source_manifest_lf.tsv` |
| `../check_device_log.py`, `../test_check_device_log.py` | Stage 2 criteria checker and its tests | Byte-identical to the copies used for the Stage 2 verdict (sha256 `22d4ea18…`, `87c10944…`) |
| `../check_heap_layout.py`, `../test_check_heap_layout.py` | Heap-layout criteria checker and its tests | The file hash was not recorded at the time. On the archived raw log, its output is identical to the recorded verdict apart from line endings. |
| `check_ferrite_code.py`, `test_check_ferrite_code.py` | Compares the Ferrite library code in your firmware ELF with the frozen Stage 2 reference (see [below](#ferrite-library-code-check)); its tests (35 synthetic tests that need no firmware, plus one optional sweep over the real reference functions, skipped unless `FERRITE_SWEEP_ELF` names the Stage 2 ELF) | New, written after the 2026-12-08 runs. Tested on Windows only. |

## Reference data (`reference/`)

| File | Content |
|---|---|
| `stage2_device_raw.log` | Raw Stage 2 UART capture (sha256 `16d8dc0d5552bfbe…`, 21,498 B). The reference for `--stage1` (I1) in the checker. |
| `stage2_PROSPECTIVE_CRITERIA.md` | Stage 2 criteria, written before the run |
| `stage1_device_raw.log`, `stage1_RESULT.md` | Stage 1 capture (`e9a3962e…`) and result, **including the historical C5 failure** (criterion mis-specified; recorded, not revised) |
| `heaplayout_device_raw.log`, `heaplayout_PROSPECTIVE_CRITERIA.md`, `main.c.heaplayout` | Heap-layout instrumentation run (`7b237840…`) and its firmware variant. That variant is **not** the release firmware. |
| `host_reference_femd_bank_run_devcfg.log` | Host reference outputs (GCC 15.2.0 MinGW) |
| `expected_outputs.csv` | Per-window device and host raw outputs, max difference and sign agreement |
| `ferrite_code_stage2.json` | Reference manifest for `check_ferrite_code.py`, generated from the Stage 2 ELF and `libferrite.a` and the Stage 1 ELF. It holds function names, sizes, instruction hashes and resolved address descriptions; no addresses or binary content beyond hashes. |
| `validated_source_manifest_lf.tsv` | LF-normalised sha256 of the 74 files under the directories the firmware is built from, including the generated `acoustic_model.femd` and `.femd.h`. This is a superset of the 52 repository files the validated build compiled or included (its Ninja dependency record) and the 4 CMake / `sdkconfig.defaults` inputs. |

### Names used in the pre-registered criteria

`stage2_PROSPECTIVE_CRITERIA.md` was written before the files were shipped and is not edited. Its names map to the shipped files as follows:

| Criterion | Name in the criteria | Shipped file |
|---|---|---|
| I1 | Stage 1 `device_raw.log` | `reference/stage1_device_raw.log`. For a reproduction run, `docs/esp32s3/REPRODUCE.md` passes `reference/stage2_device_raw.log` as `--stage1`. On the committed Stage 2 log the checker gives the same I1 result against either file (12/12 windows identical). |
| I2 | `host_ref/femd_exact_run_devcfg.log` | `reference/host_reference_femd_bank_run_devcfg.log`. On the committed Stage 2 log it gives the recorded I2 result, max \|device − host\| 1.140e-05. |

`check_device_log.py` prints `OVERALL FAIL` and exits 1 if any item fails, I1 included. The rule that I1 failing alone on a different board is a deviation, not a failed reproduction, is applied by the reader (`REPRODUCE.md` step 7), not by the checker.

Raw logs are stored byte for byte (`-text` in `.gitattributes`): they contain the device's CRLF line endings, and their hashes are of those bytes.


## Ferrite library code check

`check_ferrite_code.py` answers one question: is the Ferrite library code linked into your firmware the same code as in our validated Stage 2 firmware? It needs only Python (standard library) and two files from your own build; no board.

### What it compares

* **Inventory.** Every FUNC symbol defined in your `libferrite.a`, checked against the reference inventory of 229 names. Every name gets one `FUNC` line; none is skipped.
  * 133 are linked into the reference firmware. Each must be linked exactly once in yours, and its body must match (below).
  * 96 are in the library but not linked into the reference firmware (listed below). They must still be unlinked.
  * A name that is not in the reference inventory is reported as `NEW_LINKED` or `NEW_UNLINKED`; a name that has disappeared from your `libferrite.a` as `REMOVED_FROM_LIBRARY`. All three are FAIL: the library inventory changed.
* **Function bodies.** Each linked function is cut into instructions using boundaries frozen in the manifest. They were derived jointly from the Stage 1 and Stage 2 builds and are never re-derived from your build.
  * Ordinary instructions must be byte-identical. Padding bytes must be zero.
  * Instructions that carry an address (`l32r`, `call0/4/8/12`, `j`) are compared by what they point to, not by the address:
    * a call or jump by the name of the function it reaches;
    * an `l32r` by the value it loads, resolved to a symbol, a string, a ROM address or a number.
* **Dispatch tables** `k_fns` (36 entries) and `k_scalar_ops` (4 entries). They are compared entry by entry as function names. A reordered, changed, missing or unexpected entry is a FAIL.
* **One normalisation.** `runtime/kernels.c` is embedded as an absolute path (`__FILE__`) and loaded by `ex_linear` and `ex_matmul`. It is compared as `<SRC>/runtime/kernels.c`, so your checkout path does not matter. Each use is counted in `path_normalisations=` (4 in the reference). Any other path-like string makes the function INCONCLUSIVE.
* **Preconditions.**
  * The ELF must be Xtensa ELF32 little-endian.
  * The ELF and every archive member must carry the toolchain string `GCC: (crosstool-NG esp-14.2.0_20260121) 14.2.0` in `.comment`.
  * The app descriptor must report ESP-IDF `v5.4.4`.
  * If any of these is not met, the result is INCONCLUSIVE, never PASS or FAIL.

### What a PASS does not cover

A PASS covers the Ferrite library functions, its two dispatch tables and the values they load. It does **not** show equivalence of:
* `main.c` (it differs between Stage 1 and Stage 2, which both pass);
* ESP-IDF, FreeRTOS, newlib or the bootloader;
* the model data, the input bank or `sdkconfig`;
* the complete firmware image.

The embedded model and input bank are checked separately by `elf_symbol_sha256.py` (`REPRODUCE.md` step 5). Runtime behaviour is checked by `check_device_log.py` (step 7).

### Running it

Build the firmware as in `REPRODUCE.md` step 5. Then, from the repository root, where `$B` is your build directory:

```sh
python3 acousticferrite/validation/check_ferrite_code.py check \
    --elf     "$B/acoustic_micro.elf" \
    --archive "$B/esp-idf/ferrite/libferrite.a"
```

`--manifest` defaults to `reference/ferrite_code_stage2.json` next to the script. The checker only reads its inputs. To test the checker itself (synthetic ELFs, no firmware): `python3 acousticferrite/validation/test_check_ferrite_code.py`. Expected: `Ran 36 tests`, `OK (skipped=1)`.

### Output and exit status

One line per item: `PRECOND`, `FUNC` (229), `TABLE` (2), `OBJECT`, then `SUMMARY`. The last line is always `OVERALL PASS`, `OVERALL FAIL` or `OVERALL INCONCLUSIVE`.

| Exit | Result | Meaning |
|---|---|---|
| 0 | `OVERALL PASS` | All preconditions met; all 133 functions match; the 96 expected-unlinked functions are unlinked; both tables match. |
| 1 | `OVERALL FAIL` | Preconditions met, and at least one real difference: `DIFF`, `MISSING`, `UNEXPECTED_LINKED`, `NEW_LINKED`, `NEW_UNLINKED`, `REMOVED_FROM_LIBRARY`, or a table `FAIL`. The line names the function and the first difference. |
| 2 | `OVERALL INCONCLUSIVE` | The comparison could not be decided. Causes: a precondition failed (other toolchain or IDF, missing `--archive`, unreadable input); a symbol was ambiguous; a changed number lies in an ESP32-S3 address range; an unrecognised path string; or a missing or corrupt manifest. A different toolchain is reported as INCONCLUSIVE even when the code really differs. |

`FUNC` verdicts for a matching function are:
* `SAME_RAW`: identical bytes;
* `SAME_SYMBOLIC`: identical except for addresses, which resolve to the same targets;
* `SAME_AFTER_PATH_NORMALISATION`: as `SAME_SYMBOLIC`, after the source-path normalisation.

A build of the same source at a different location is expected to give PASS with a mix of these three. Our three builds gave:
* Stage 2 against itself: 133 `SAME_RAW`.
* Stage 1 (different `main.c`): `SAME_RAW=51 SAME_SYMBOLIC=80 SAME_AFTER_PATH_NORMALISATION=2`. This run used the Stage 2 `libferrite.a`, because the Stage 1 archive was not kept.
* The heap-layout build, which was not used to make the manifest: the same counts.

The checker has been tested on Windows only (CPython 3.13 and 3.15). No other platform has been tested yet.

### When the manifest must be regenerated

The manifest is valid only for this Ferrite source, toolchain (`esp-14.2.0_20260121`), ESP-IDF `v5.4.4` and the compile flags of the validated build.

After any change to the Ferrite runtime source, those versions or flags, the manifest must be regenerated. Regeneration needs two validated builds of the new source with different layouts, plus the reference build's archive:

`python3 acousticferrite/validation/check_ferrite_code.py manifest --ref-elf … --pair-elf … --archive … --repo . --out NEW.json`

`--out` must not exist. Generation fails closed if the manifest would contain a user name, home or absolute path, MAC address or host name. Until a new manifest exists, the check for a new release reports differences against this Stage 2 reference.

### Function inventory

`libferrite.a` defines 229 FUNC names, listed in the manifest under `inventory.archive_functions`:
* 133 are linked into the reference firmware (`inventory.linked`);
* 96 are not linked (`inventory.unlinked`). The reference firmware does not reference them (for example file-based loading, quantisation, graph building, profiling and printing entry points). Each must report `UNLINKED_AS_EXPECTED`:

> `bump_arena_to_weights`, `cmp_float_asc`, `cmp_order$isra$0`, `fe_add_scalar`, `fe_bf16_to_f32`, `fe_conv1d`, `fe_conv2d`, `fe_dequantize`, `fe_dequantize_per_channel`, `fe_div_scalar`, `fe_exec_build`, `fe_exec_run`, `fe_f32_to_bf16`, `fe_f32_to_bf16_buf`, `fe_f32_to_fp16`, `fe_f32_to_fp16_buf`, `fe_graph_add_node`, `fe_graph_add_tensor`, `fe_graph_find_input`, `fe_graph_find_output`, `fe_graph_init`, `fe_graph_print`, `fe_graph_topo_sort`, `fe_graph_validate`, `fe_im2col`, `fe_infer_shapes`, `fe_matmul_int8`, `fe_matmul_int8_per_channel`, `fe_model_load`, `fe_model_save`, `fe_mul_scalar`, `fe_plan_last_buffers`, `fe_plan_lower_bound`, `fe_plan_memory`, `fe_plan_memory_ex`, `fe_plan_memory_ws`, `fe_plan_options_default`, `fe_plan_options_v1`, `fe_plan_place`, `fe_plan_place_ws`, `fe_plan_print`, `fe_plan_report`, `fe_plan_required_arena`, `fe_plan_verify`, `fe_plan_workspace_buffers`, `fe_plan_workspace_init`, `fe_platform_cpu_count`, `fe_platform_thread_create`, `fe_platform_thread_join`, `fe_platform_threads_supported`, `fe_profiler_init`, `fe_profiler_now_ns`, `fe_profiler_print`, `fe_profiler_record`, `fe_profiler_reset`, `fe_quantize`, `fe_quantize_int16`, `fe_quantize_model`, `fe_quantize_model_int16`, `fe_quantize_model_static`, `fe_quantize_per_channel`, `fe_quantize_per_channel$part$0`, `fe_quantize_per_channel_16`, `fe_quantize_per_channel_16$part$0`, `fe_quantize_weights`, `fe_repack_model_half`, `fe_runtime_alloc_weights`, `fe_runtime_calibrate`, `fe_runtime_calibrate_pct`, `fe_runtime_init`, `fe_runtime_print_trace`, `fe_runtime_run`, `fe_runtime_run_batch`, `fe_simd_backend`, `fe_sub_scalar`, `fe_tensor_allclose`, `fe_tensor_alloc`, `fe_tensor_broadcast_to`, `fe_tensor_contiguous`, `fe_tensor_free`, `fe_tensor_from_data`, `fe_tensor_get_f32`, `fe_tensor_print`, `fe_tensor_reshape`, `fe_tensor_set_f32`, `fe_tensor_slice`, `fe_tensor_transpose`, `inplace_pair$isra$0`, `place`, `place_first_fit`, `plan_once`, `repack_linear_weights_core`, `rule_conv2d`, `rule_same_shape$isra$0`, `sift_down`, `wr_bytes`

Archive data objects: `k_fns` and `k_scalar_ops` (dispatch tables, compared); `__func__$0`–`__func__$3` (compiler strings, compared by content where loaded); `s_default_ws` (not linked; must stay unlinked).
