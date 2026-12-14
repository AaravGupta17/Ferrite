# AcousticLeakNet-Micro on Ferrite

This directory holds the model and firmware used to validate Ferrite on an ESP32-S3. The model is AcousticLeakNet-Micro, a 28-node 1-D CNN reduced from a larger dual-sensor network so that Ferrite can lower it to FEMD and run it on a microcontroller.

**It is a runtime workload, not a leak detector.** The model is trained on synthetic pipe acoustics. Nothing here is a detection result. The directory measures the *runtime* (memory plan, numerical agreement, latency) on a workload shaped like a real sensing problem.

**ESP32-S3 validation.** The authors ran this model on one ESP32-S3 board with a 12-window synthetic input bank, against criteria fixed in advance. The procedure to reproduce it and the reference results are in [`../docs/esp32s3/REPRODUCE.md`](../docs/esp32s3/REPRODUCE.md). The evidence and its limits are listed in [`../docs/validation-evidence.md`](../docs/validation-evidence.md).

## Shipped artifacts

| File | What it is |
|---|---|
| `artifacts/micro_trained.onnx` | The trained model, exported at opset 20 |
| `artifacts/acoustic_model.femd` | The same model compiled to FEMD for the device (81,708 B) |
| `artifacts/SHA256SUMS` | Hashes of both |
| `measurements/micro-trained.pt` | The trained PyTorch checkpoint the ONNX file is exported from |

## Reproducing the host steps

Build Ferrite first (see the top-level `README.md`). Then, from this directory:

```sh
# export the trained checkpoint, with the op-support check
python export_onnx.py --base 6 --signal-length 512 \
    --weights measurements/micro-trained.pt --out build/micro_trained.onnx

# does Ferrite agree with ONNX Runtime?
python verify_host.py --onnx build/micro_trained.onnx --run-model ../build/run_model
```

The full, pinned procedure (artifact hashes, FEMD regeneration, the host reference, firmware build, flashing, capture and the log checks) is `docs/esp32s3/REPRODUCE.md`. Tool versions are in `docs/esp32s3/TOOLCHAIN.md`.

To regenerate the synthetic input bank and the firmware's embedded test bank:

```sh
python pipe_noise.py --n-per-class 400 --out build/bank \
    --emit-header firmware/main/test_bank.h --bank-size 12
```

Regenerating `firmware/main/test_bank.h` changes the validated firmware source; the shipped file is the one the validation used.

## Files

| File | Purpose |
|---|---|
| `model_micro.py` | The architecture. Its docstring lists every reduction from the reference model |
| `ferrite_ops.py` | The ops Ferrite's importer maps, transcribed from `importer/onnx.c`, so an export can be checked mechanically |
| `export_onnx.py` | Export at opset 20, strip `Identity`, fold `transB`, then validate |
| `im2col.py` | Reports the `fe_conv1d` scratch memory that the planner does not bound |
| `pipe_noise.py` | Synthetic two-sensor pipe acoustics; also emits the flash-resident test bank |
| `train_micro.py` | Trains on that bank; prints in-domain metrics only |
| `compare_bank.py` | Three-way diff: ONNX Runtime, Ferrite on the host, Ferrite on the device |
| `plan_report.c` | Prints `FePlan.total_activation_bytes`, which `ferrite-compile` does not |
| `verify_host.py` | Ferrite against ONNX Runtime |
| `check_device_log.py`, `check_heap_layout.py` | Checkers for the device logs (`REPRODUCE.md` step 7), with their tests |
| `firmware/` | The ESP-IDF application, with the pinned `sdkconfig.s3` |
| `validation/` | Reference logs, criteria, manifests and the Ferrite library code checker; see `validation/README.md` |
| `requirements-export.txt` | Python packages for the export step |
