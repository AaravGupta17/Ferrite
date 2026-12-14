# Historical result data

`results-esp32.json` holds the ESP32-WROOM-32 measurements cited by `docs/esp32-port.md`, `docs/roadmap.md` and `idf/README.md`: the 64-128-64-10 MLP at 690 µs/inference, its planned activations, and host-device output agreement. It was recorded in September 2026, on a development version of Ferrite earlier than v0.1.0, and is shipped unchanged.

Read it with these caveats:

* **Commit hashes.** The development history was later rewritten, so the commit hashes it cites do not exist in any published history.
* **Missing references.** It mentions a flashing guide (`iris/flashing.md`) that is not part of this release. To capture device numbers today, follow `docs/esp32-port.md` and `tools/device_bench.py`.
* **Out-of-scope entries.** It also records demo applications (`chatdemo`, `webdemo`) that are not part of this release. Those entries are kept as recorded; they are not v0.1.0 claims.

The ESP32-S3 validation of v0.1.0 is documented separately, in `docs/esp32s3/REPRODUCE.md` and `docs/validation-evidence.md`.
