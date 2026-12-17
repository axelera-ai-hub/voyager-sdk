---
title: "Verify Your Setup"
---
# Verify Your Setup

Run these checks to confirm your hardware, driver, and SDK are working correctly.

> [!CAUTION]
> **Before you start**
> Make sure you have activated your environment:
> ```bash
> source venv_<version>/bin/activate   # or axelera-env/bin/activate after a pip install
> ```


## Step 1: Check that the system sees the hardware

```bash
lspci | grep Axelera
```

Expected output (example for a single Metis PCIe card):

```
01:00.0 Processing accelerators: Axelera AI Metis AIPU (rev 02)
```

The device string depends on the card and on the PCI ID database of your host. What matters is that a line for `Axelera AI` appears for every installed card.

If no output appears:
- Verify the card is physically seated correctly
- Check that the power supply meets the requirements
- Restart the system and try again

## Step 2: Check the device with [`axdevice`](../reference/tools/axdevice.md)

```bash
axdevice
```

Expected output (format varies by SDK version):

```
Device 0: metis-0-1-0 130p 4GiB flver=1.8.0 bcver=7.4 clock=800MHz
```

The key information: device index, name (AIPU generation and PCIe bus address), board model, memory, firmware version (`flver`), board controller version (`bcver`, only on applicable boards), and clock speed. A Metis device is named `metis-...` and a Europa device `europa-...`; the board model tells you which card it is (for example `130p`). If multiple devices are installed, each appears on its own line.

> [!TIP]
> If `axdevice` is not found, your environment is not activated. Run `source venv_<version>/bin/activate` and try again.


## Step 3: Run a test inference

This runs a quick object detection on a sample video to verify the full stack (driver, runtime, compiler, and device). It uses [`inference.py`](../reference/tools/inference-py.md), which runs a Model Zoo model in one command. `inference.py` is part of the deprecated YAML pipeline flow: build your own application with the [Pipeline Builder](../tutorials/pipeline-builder/quickstart.md).

```bash
./inference.py yolov5s-v7-coco media/h265/traffic1_1080p.mp4 --no-display
```

> [!NOTE]
> The first run compiles the model for your hardware. This takes a few minutes and shows a progress bar. Subsequent runs start immediately.
>
> To skip compilation, you can pre-download a compiled model:
> ```bash
> axdownloadmodel yolov5s-v7-coco
> ```


Expected output (illustrative; the exact lines depend on the SDK version):

```
[INFO] Building pipeline...
[INFO] Compiling model yolov5s-v7-coco...
████████████████████████████████████████ 100%
[INFO] Running inference...
[INFO] Processed 900 frames
[INFO] System throughput: XX.X FPS
[INFO] Device throughput: XX.X FPS
```

If this completes without errors, your setup is fully working.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `lspci` shows nothing | Card not seated or powered | Reseat card, check power, reboot |
| `axdevice` not found | Environment not activated | `source venv_<version>/bin/activate` |
| `axdevice` finds 0 devices | Driver not loaded | Run `axdevice driver` to check it, `axdevice driver --install` to install it (see [Install the SDK](../user-guides/sdk-install.md#step-3-install-the-aipu-kernel-driver)), then `axdevice --refresh` |
| Inference fails at compilation | SDK/firmware mismatch | Check versions match with `axdevice` |
| Permission denied errors | The driver's udev rules are not applied | Reinstall the driver with `axdevice driver --install`, or reload the rules with `sudo udevadm control --reload-rules && sudo udevadm trigger` |

---

## Setup complete

Your Axelera AI hardware is installed, the SDK is working, and inference runs successfully.

Proceed to the [Pipeline Builder quickstart](../tutorials/pipeline-builder/quickstart.md) to run your first pipeline.
