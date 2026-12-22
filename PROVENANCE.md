# Provenance of this release tree

> **This file describes the tree tagged `v0.1.0`.** Later commits on `main` edit files the validated firmware is built from (among them `graph/graph.c`, `runtime/engine.c`, `ops/` and `optim/`), so those files no longer match the manifest below. The ESP32-S3 results have not been re-run on the changed sources; to check or reproduce them, use `git checkout v0.1.0`.

This tree was assembled from commit `93ff0ca51f2676a05bf2b428c1f70a349ddbbd8e` (`93ff0ca`) of the authors' development repository (branch `release/v0.1.0-rc.1`), plus documentation, checker and build/CI changes made after that commit and before release. The development repository also holds research notes, papers and other internal material that is not part of Ferrite; that material was left out.

The 2026-12-10 post-commit firmware rebuild and the reference manifests refer to `93ff0ca`. That hash does not exist in this repository's history; this file is the mapping. The 2026-12-08 ESP32-S3 runs used earlier firmware (`1ae3d3b-dirty`, see `docs/validation-evidence.md`). The 2026-12-14 run used firmware built from a clean checkout of this release tree's firmware sources, which match the manifest below.

## Firmware source integrity

`acousticferrite/validation/reference/validated_source_manifest_lf.tsv` lists the 74 files the validated firmware is built from (LF-normalised sha256). In this tree:

* 72 files match their manifest hash and are byte-identical to `93ff0ca`.
* `acousticferrite/firmware/main/acoustic_model.femd` and `.femd.h` are generated at `docs/esp32s3/REPRODUCE.md` step 3 and are not tracked. The FEMD's manifest hash equals `acousticferrite/artifacts/acoustic_model.femd`.
* `acousticferrite/firmware/sdkconfig.s3` is the pinned configuration, added after the validation run (REPRODUCE step 1 documents it).

No file the firmware is built from was edited for this release.

**Line endings.** `graph/graph.c`, `graph/graph.h` and `planner/memory_planner.c` are stored at `93ff0ca` with CRLF line endings and a trailing lone CR. `.gitattributes` marks them `-text`, so Git stores and checks them out byte for byte, as validated, on every platform. Every other text file is stored and checked out with LF. The manifest hashes are LF-normalised (`make_source_manifest.py`), so all 72 files match after a fresh clone with any `core.autocrlf` setting.

## Files in this tree, by origin

| Origin | Files |
|---|---|
| identical to 93ff0ca | 208 |
| changed after 93ff0ca, before release | 6 |
| changed after 93ff0ca, then edited for the public release | 11 |
| edited from 93ff0ca for the public release | 10 |
| rewritten for the public release | 2 |
| new | 2 |
| copied unchanged from the development repository (historical result data) | 1 |
| **total** | **240** |

"Changed after 93ff0ca" means a change made in the development repository after that commit and not committed there. Of those, the checker files (`check_ferrite_code.py`, its tests and its reference manifest) were tested (36 tests). The build and CI changes were tested on Linux: the libFuzzer instrumentation (`FERRITE_FUZZ`), and atomic profile counters for the coverage build, in `CMakeLists.txt`, `.github/workflows/ci.yml` and `CONTRIBUTING.md` (fuzzing instructions). The documentation changes were reviewed, not tested. None of them is a file the firmware is built from.

The 208 files not listed below are byte-identical to `93ff0ca`.

**Copied unchanged from the development repository (historical result data):**

* `docs/results/results-esp32.json`

**Edited from 93ff0ca for the public release:**

* `.gitattributes`
* `.gitignore`
* `cmake/esp32.toolchain.cmake` (comment: no CI job uses it)
* `cmake/raspberry-pi-zero-w.toolchain.cmake` (comments: experimental, not validated)
* `docs/esp32-port.md`
* `docs/install.md`
* `docs/pi-zero-w-port.md` (experimental, not validated)
* `idf/README.md`
* `SECURITY.md` (positioning wording)
* `tools/golden_gen.py` (`external_data=False` for the torch exports)

**New:**

* `PROVENANCE.md` (this file)
* `docs/results/README.md`

**Rewritten for the public release:**

* `acousticferrite/README.md`
* `docs/validation-evidence.md`

**Changed after 93ff0ca, before release:**

* `acousticferrite/validation/README.md`
* `acousticferrite/validation/check_ferrite_code.py`
* `acousticferrite/validation/reference/ferrite_code_stage2.json`
* `acousticferrite/validation/test_check_ferrite_code.py`
* `docs/documentation-standards.md`
* `docs/getting-started.md`

**Changed after 93ff0ca, then edited for the public release:**

* `.github/workflows/ci.yml` (fuzz leg `-DFERRITE_FUZZ=ON`; then the `pi` leg made non-gating, the ESP-IDF container pinned to `v5.4.4`, and comments updated)
* `CHANGELOG.md`
* `CMakeLists.txt` (fuzz and coverage fixes; `plan_bench` target removed for the public release)
* `CONTRIBUTING.md` (fuzzing build instructions; then one sentence about commit trailers removed)
* `README.md`
* `docs/benchmarks.md`
* `docs/deep-dive.md`
* `docs/esp32s3/REPRODUCE.md`
* `docs/esp32s3/TOOLCHAIN.md`
* `docs/guide.md`
* `docs/roadmap.md`

## Left out of this tree

341 files present at `93ff0ca` are not in this tree:

* research and paper material, internal notes and research-phase logs: 255 files
* demo, benchmark and comparison applications outside the v0.1.0 scope, with their models and tooling: 85 files
* rewritten for this release (the original is not shipped): 1 file

None of them is needed to build Ferrite, run its tests, or reproduce the ESP32-S3 validation.

## Authorship

Ferrite is written by Aarav Gupta and Armaan Guha (see `LICENSE`). The development history, with per-commit authorship, is kept in the development repository.
