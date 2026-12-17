---
title: "inference.py"
---
# inference.py

> [!WARNING]
> **Deprecated:** the YAML pipeline flow (`deploy.py`, `inference.py`, YAML network files and
> `InferenceStream`). Build new applications with the
> [Pipeline Builder](../pipeline-builder/README.md), starting from a Model Zoo recipe.
> [Moving from YAML pipelines](../pipeline-builder/README.md#moving-from-yaml-pipelines) gives the replacement for each step.

The SDK's command-line tool for running [models](../../glossary.md#model) on Axelera AI devices ([Metis](../../glossary.md#metis) and [Europa](../../glossary.md#europa)). It handles [compilation](../../glossary.md#compilation-model), execution, display, and performance reporting.

## Basic usage

```bash
./inference.py <model-name> <source> [options]
```

| Argument | What it is | Example |
|----------|-----------|---------|
| `<model-name>` | A model from the [Model Zoo](../../glossary.md#model-zoo) | `yolov5s-v7-coco` |
| `<source>` | Where the video comes from (see [Video Sources](../../tutorials/video-sources.md)) | `usb:0`, `media/h265/traffic1_1080p.mp4` |

### Examples

Run object detection on a USB camera:
```bash
./inference.py yolov5s-v7-coco usb:0
```

Run classification on a video file with no display:
```bash
./inference.py resnet50-imagenet media/h265/traffic1_1080p.mp4 --no-display
```

Measure accuracy against a validation [dataset](../../glossary.md#dataset):
```bash
./inference.py yolov5s-v7-coco dataset --no-display
```

Run on multiple sources simultaneously:
```bash
./inference.py yolov8s-coco-onnx usb:0 usb:1 media/h265/traffic1_1080p.mp4
```

## What happens when you run it

1. **First run only:** The [pipeline compiler](../../glossary.md#compilation-model) builds the model for your hardware. This takes a few minutes and shows a progress bar. The result is cached.
2. **Every run:** The [pipeline](../../glossary.md#pipeline) starts — [pre-processing](../../glossary.md#pre-processing), [inference](../../glossary.md#inference) on the [AIPU](../../glossary.md#aipu), [post-processing](../../glossary.md#post-processing).
3. **Display:** A window shows the video with results overlaid (bounding boxes for detection, labels for classification) and performance metrics.
4. **On completion:** Average [throughput](../../glossary.md#fps) and CPU usage are printed to the terminal.

> [!NOTE]
> **Single images**
> If you pass a single image instead of a video, the window stays open until you press `q`. No end-of-run summary is printed.


## Options

### Display

| Option | What it does |
|--------|-------------|
| `--no-display` | Run headless. No window, just terminal output. Use for benchmarking or remote sessions. Alias for `--display none`. |
| `--display auto` | The default: OpenGL if `DISPLAY` is set (OpenCV when OpenGL is unavailable), otherwise the console renderer |
| `--display opengl` | Force OpenGL renderer (most efficient) |
| `--display vulkan` | Force Vulkan renderer |
| `--display opencv` | Force OpenCV renderer (slower, works on more systems) |
| `--display console` | Render to terminal using ANSI colors. Useful over SSH. |
| `--display iterm2` | Experimental: render images in the iTerm2 terminal and some other terminals |
| `--window-size WxH` | Set window size, e.g., `--window-size 1920x1080` |
| `--window-size fullscreen` | Fullscreen display |

### Performance

| Option | What it does |
|--------|-------------|
| `--frames N` | Stop after N frames (across all sources). Default: run all frames. |
| `--aipu-cores N` | Use N [AIPU](../../glossary.md#aipu) cores (default: all available, 4 on Metis and 8 on Europa). Useful for testing multi-model scenarios. |
| `--show-device-fps` | Display device FPS alongside the default metrics (off by default). |
| `--show-host-fps` | Display host-specific FPS alongside the default metrics (off by default). |
| `--show-stream-timing` | Show latency and jitter information during the run. |
| `--no-show-device-log` | Stop logging the errors that the device reports in its AI core and sysctrl logs. They are logged as warnings by default. Warnings are included too: sysctrl warnings if `AXELERA_SLOG_LEVEL` is `wrn` or more verbose (default `err`), AI core warnings with `--show-device-fps`. |

### Pipeline

| Option | What it does |
|--------|-------------|
| `--pipe gst` | Use [GStreamer](../../glossary.md#gstreamer) pipeline (default). Runs on AIPU. |
| `--pipe torch` | Use PyTorch pipeline with ONNX Runtime. Runs on CPU. |
| `--pipe torch-aipu` | Use PyTorch pipeline with the model offloaded to AIPU. |
| `--pipe quantized` | Use PyTorch pipeline with the Axelera mixed-precision quantized model on the host. Runs on CPU. |

> [!TIP]
> The default `gst` pipeline is almost always what you want. The `torch` option is useful for comparing AIPU results against CPU-only execution.


### Hardware acceleration

| Option | What it does |
|--------|-------------|
| `--enable-hardware-codec` | Prefer hardware video decoding. Default uses software decoding (better pipeline performance on most systems). |
| `--enable-vaapi` / `--disable-vaapi` | Control Intel VA-API acceleration for pre-processing. Auto-detected by default. |
| `--enable-opencl` / `--disable-opencl` | Control OpenCL acceleration for pre-processing. Auto-detected by default. `--enable-opencl` fails if there is no OpenCL device. |
| `--enable-vulkan` / `--disable-vulkan` | Control Vulkan compute for pre-processing. By default it is used only when OpenCL is not available. `--enable-vulkan` prefers it to OpenCL and fails if Vulkan compute cannot be used. |
| `--enable-opengl` / `--disable-opengl` | Control OpenGL for rendering. Auto-detected by default. |

> [!NOTE]
> VAAPI requires a VA-API compatible driver (iHD for Intel, radeonsi for AMD) and is not available on hosts without a supported GPU or VA-API driver

### Output

| Option | What it does |
|--------|-------------|
| `--save-output path.mp4` | Save the rendered output to an MP4 file. |
| `--save-output output%02d.mp4` | Save multiple streams separately (e.g., `output00.mp4`, `output01.mp4`). |

> [!NOTE]
> When saving output, all frames must be rendered. This may reduce system [FPS](../../glossary.md#fps) as the pipeline waits for video encoding.


## Output metrics

When a run completes, inference.py reports:

| Metric | What it means |
|--------|--------------|
| **System FPS** | End-to-end [throughput](../../glossary.md#system-throughput) including all processing and display |
| **Device FPS** | Raw [AIPU](../../glossary.md#aipu) [throughput](../../glossary.md#device-throughput) (what the hardware can do). Only with `--show-device-fps`. |
| **CPU usage** | How much host CPU the pipeline consumes |
| **mAP** | [Accuracy](../../glossary.md#map) score (only when using `dataset` source) |

## Full option list

For all available options:

```bash
./inference.py --help
```
