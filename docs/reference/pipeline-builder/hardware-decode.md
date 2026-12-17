---
title: "Hardware decode"
---

# Hardware decode

> [!NOTE]
> The current runtime wheel decodes in software whatever you choose, and the
> decode line every run prints says `software`. The setting and the flags
> below are accepted already, and `--enable-hardware-decoder` names the reason
> it fell back.

A Pipeline Builder source can decode video on the GPU instead of the CPU. On
an Intel iGPU this moves the whole decode off the host, and the GPU also lays
each frame out in a buffer the pipeline reads in place, so no frame is copied
back through the host. That second part is what makes it pay off: decoding on
the GPU and then downloading every frame can cost more than decoding in
software.

## Choosing the decoder

One setting, `hardware_decoder`, chooses the decoder. It names no vendor API.

| You set | Python API | Command line | What happens |
| --- | --- | --- | --- |
| nothing (the default) | `hardware_decoder=None` | no flag | On a Rockchip board, the runtime takes Rockchip MPP for an 8-bit 4:2:0 stream. Elsewhere, it takes the hardware decoder only when frames can reach the pipeline without being downloaded, and otherwise decodes in software. A still image (a JPEG or PNG file) decodes in software, because setting up the hardware decoder for one frame costs more than decoding it. |
| enable | `hardware_decoder=True` | `--enable-hardware-decoder` | The hardware decoder, even when every frame has to be downloaded. When no hardware decoder is usable, the source decodes in software and logs a warning that says why. |
| disable | `hardware_decoder=False` | `--disable-hardware-decoder` | Software decode. |

In Python, pass it where the source is opened:

```python
from axelera.runtime import cv

with cv.create_source('traffic.mp4', hardware_decoder=True) as source:
    for image, objects in cv.iter_results(pipeline, source):
        ...
```

`pipeline.stream(path, hardware_decoder=...)` and
`cv.iter_results(pipeline, path, hardware_decoder=...)` pass it on when you
give them a path. Given a source that is already open, they refuse it with a
`ValueError`, because that source's decoder was chosen when it was opened.
`bench.benchmark_pipeline(pipeline, path, hardware_decoder=...)` opens every
pass it measures the same way. The opencv backend (`backend='opencv'`) has no
hardware decoder, so `cv.create_source` refuses `hardware_decoder=True` there
with a `ValueError`.

On the command line, a model recipe takes the flags with `--run` and
`--benchmark`, and `axzoo` takes them with `run` and `benchmark`. Passing both
flags is an error. `--eval` and `axzoo eval` refuse them by name: the accuracy
datasets are read as images and no video is decoded. `axzoo run` on an axscript
model, and `axzoo benchmark` on an LLM, a VLM or an axscript vision model,
refuse them by name too: none of these decodes video.

```bash
python model_recipes/detection/yolov8n_coco_axrelay.py --run traffic.mp4 --enable-hardware-decoder
axzoo benchmark yolov8n_coco --video traffic.mp4 --disable-hardware-decoder
```

## The environment variable

`AXELERA_VAAPI` chooses VA-API for a program that does not expose the
argument, or that you cannot change. The first of these that is set decides:

1. The `hardware_decoder` argument, or the command-line flag that sets it.
2. `AXELERA_VAAPI`: `1` enables, `0` disables. `true`/`false`, `yes`/`no` and
   `on`/`off` work too, in any case.
3. Neither: the runtime decides, as in the table above.

The variable speaks for VA-API only. With no argument, `AXELERA_VAAPI=1` takes
VA-API in place of Rockchip MPP, but `AXELERA_VAAPI=0` leaves MPP on. The
argument `True` keeps MPP whatever `AXELERA_VAAPI` says. `AXELERA_RKMPP=0`
turns MPP off for every choice. In code, the argument `False` turns off both;
from the environment it takes both variables:

```bash
AXELERA_VAAPI=0 python my_app.py                  # no VA-API, whatever my_app.py leaves unset
AXELERA_VAAPI=0 AXELERA_RKMPP=0 python my_app.py  # software decode on a Rockchip board too
```

On Windows the hardware decoder is D3D11VA, and `AXELERA_VAAPI` has no effect
there: only the argument or the flag turns it on.

Four more variables tune the hardware path and have no argument:

| Variable | Default | Effect |
| --- | --- | --- |
| `AXELERA_VAAPI_DEVICE` | `/dev/dri/renderD128` | The render node to decode on, for a host with more than one GPU. On Windows, the DXGI adapter index instead: `0` is the default adapter, and on a machine with one GPU `1` is Microsoft's software renderer, which cannot decode. |
| `AXELERA_VAAPI_VPP_DEPTH` | sized from the frame | How many frames the GPU may lay out ahead of the pipeline. The run warns when it was too few; see below. |
| `AXELERA_VAAPI_VPP_BUDGET_MB` | `384` | The memory those frames take, per stream, when `AXELERA_VAAPI_VPP_DEPTH` is not set. It is reserved when the first frame decodes, so lower it for a run with many streams. |
| `AXELERA_VAAPI_SURFACE` | off | `1` hands the decoded surface itself to the OpenCL preprocess, skipping the layout step. Suits a pipeline that never reads the pixels on the host: once two lent frames have been read, frames come as de-tiled copies until the consumer drops the frames it read, and then lending resumes. It needs `AXELERA_VAAPI=1` as well: the OpenCL context is shared by the whole run and is usually created before any source, so it can only follow the environment, not the argument. |

Each of those frames keeps a file descriptor open, so a 1080p stream holds
about 130 at the default budget. Linux's usual limit of 1024 per process then
runs out at the eighth 1080p stream, and that stream downloads every frame
instead, reporting `Too many open files`. For a run with that many streams,
raise the limit before starting it (`ulimit -n 65536`), or lower
`AXELERA_VAAPI_VPP_BUDGET_MB`.

Frames that land in host memory (software decode, a download from the GPU, a
`VideoBuffer` allocated with a width, height and format) come from a pool that keeps freed frames, and the
GPU's handles over them, for the next frame of the same size.
There is one pool per process. `AXELERA_HOST_BUFFER_POOL_MB` caps the memory
it keeps idle, `256` by default, and it keeps at most 256 idle frames; over
either, the oldest idle frames are freed first, and
`0` turns the pool off. It is read once, the first time the pool is used.

## Confirming which path ran

Every front door prints the decode path that ran:

- A recipe's `--run` ends with `Decode: <path>` on standard error.
- `axzoo run` prints `Decode      : <path>` in its end-of-run summary.
- A benchmark report has a `Decode: <path>` line above the source queue
  depth, and `--json` carries it as `source.decode`.

`<path>` is one of:

| Path | Meaning |
| --- | --- |
| `hardware, zero-copy` | Decoded on the GPU, and frames reached the pipeline without being downloaded. This is the fast path. |
| `hardware, frames downloaded` | Decoded on the GPU, but each frame came back through the host. Correct frames, little or none of the speedup. Check the media driver (below). |
| `software` | Decoded on the CPU. |

In your own code, read `source.hardware_decode` and `source.zero_copy` after
the first frame, or `cv.decode_path(source)` for the same names. A directory
source reports a path once any of its files took it.

A hardware-decoded frame is NV12, where a software-decoded one is I420. Read
the planes through the frame's format, not by position.

A run that started on the fast path can still download some frames, when the
pipeline holds every buffer the GPU lays frames out into. The source warns at
the end of the run with the count. Raise `AXELERA_VAAPI_VPP_DEPTH` above the
number of frames your pipeline holds at once.

## Host requirements

Hardware decode uses VA-API, and the fast path has been validated on Intel
iGPUs with the `iHD` media driver. The current wheel decodes in software (see
the note at the top), and `--enable-hardware-decoder` names that as the
reason: `this build of libavcodec has no VA-API hwaccel for h264`. Install the packages in
[Host Hardware Acceleration, section 4](../../user-guides/hw-acceleration.md#4-intel-host-prerequisites-and-installation),
and add your user to the `render` group
([section 6](../../user-guides/hw-acceleration.md#6-common-setup-user-group-membership)).
Three points decide whether you get the fast path or the download path, and
none of them report an error when they are wrong:

1. **The kernel must bind the GPU.** `/dev/dri/renderD128` must exist. A GPU
   newer than the kernel has no render node: Raptor Lake-S on the Ubuntu 22.04
   5.15 kernel is one example, and `linux-generic-hwe-22.04` fixes it.
2. **The media driver must be the non-free build.** Ubuntu ships two:
   `intel-media-va-driver` (universe) and `intel-media-va-driver-non-free`
   (multiverse). The first decodes on the GPU but cannot lay frames out for
   the pipeline, so every frame is downloaded, and `vainfo` still lists the
   capability it then refuses. Install `intel-media-va-driver-non-free`.
3. **libva and the media driver must come from the same source.** A newer
   driver needs a newer libva, and the mismatch fails inside VA-API
   initialization, which reads as "no hardware decoder". Take both from your
   distribution, or both from Intel's graphics repository.

Then check, in this order:

```bash
ls /dev/dri/renderD128                 # 1. the kernel bound the GPU
vainfo | grep -E "Driver version|VLD"  # 2. libva loads the driver, and it decodes your codec
python model_recipes/detection/yolov8n_coco_axrelay.py --run traffic.mp4 --display none \
  --enable-hardware-decoder            # 3. ends with: Decode: hardware, zero-copy
```

When step 3 prints `software`, the warning above it names the reason. When it
prints `hardware, frames downloaded`, the media driver is the usual cause (point
2 above). 10-bit video always decodes in software: its decoded format cannot be
carried to the pipeline.
