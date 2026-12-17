---
title: "InferenceStream API"
---
# InferenceStream API

> [!WARNING]
> **Deprecated:** the YAML pipeline flow (`deploy.py`, `inference.py`, YAML network files and
> `InferenceStream`). Build new applications with the
> [Pipeline Builder](../pipeline-builder/README.md), starting from a Model Zoo recipe.
> [Moving from YAML pipelines](../pipeline-builder/README.md#moving-from-yaml-pipelines) gives the replacement for each step.

The Python API for integrating AIPU inference into your own applications. See [Run Inference in Python](../../tutorials/run-inference-in-python.md) for a step-by-step guide.

---

## create_inference_stream

```python
from axelera.app.stream import create_inference_stream

stream = create_inference_stream(network, sources, **options)
```

Creates an inference pipeline, deploying any models that are not yet compiled. The pipeline starts running when you first iterate over the returned `Stream` object.

### Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `network` | string | Yes | Model name (as in Model Zoo), or absolute path to a YAML pipeline file |
| `sources` | list of strings | Yes | One or more input sources (file paths, `usb:N`, or RTSP URLs) |
| `pipe_type` | string | No | Pipeline backend: `'gst'` (default), `'torch'`, `'torch-aipu'`, `'quantized'` |
| `log_level` | constant | No | Verbosity level. Default: `logging_utils.INFO` |
| `specified_frame_rate` | int | No | Frame rate control (see below). Default: `0` |
| `rtsp_latency` | int | No | RTSP buffer in milliseconds. Default: `500` |
| `hardware_caps` | `HardwareCaps` | No | GPU acceleration settings (see below) |
| `tracers` | list | No | Metrics collectors from `inf_tracers.create_tracers()` |
| `render_config` | `RenderConfig` | No | Controls how annotations (boxes, labels) are rendered (see below) |

Most `inference.py` command-line options are also accepted as keyword arguments. The keyword is the name of the matching configuration field, which is not always the option name: for example `--pipe` is `pipe_type` and `--devices` is `device_selector`. An unknown keyword raises a `ValueError` that lists the valid ones.

### specified_frame_rate values

| Value | Behavior |
|-------|-----------|
| `0` | Match the input frame rate (default) |
| `N > 0` | Produce exactly N frames per second |
| `-1` | Downstream-leaky: drop frames if the application loop is slow |

Use `-1` when your application has variable processing time and you want to avoid latency buildup.

### hardware_caps

```python
from axelera.app import config

stream = create_inference_stream(
    network="yolov5s-v7-coco",
    sources=["usb:0"],
    hardware_caps=config.HardwareCaps(
        vaapi=config.HardwareEnable.detect,    # VA-API video decode
        opencl=config.HardwareEnable.detect,  # OpenCL for pre/post-processing
        opengl=config.HardwareEnable.detect,  # OpenGL for display
    ),
)
```

`HardwareEnable` values: `detect` (auto), `enable` (force on), `disable` (force off).

### render_config

Controls per-task annotation rendering:

```python
from axelera.app import config

stream = create_inference_stream(
    network="yolov5s-v7-coco",
    sources=["usb:0"],
    render_config=config.RenderConfig(
        detections=config.TaskRenderConfig(
            show_annotations=False,
            show_labels=False,
        ),
    ),
)
```

`TaskRenderConfig` options:

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `show_annotations` | bool | `True` | Draw bounding boxes / masks |
| `show_labels` | bool | `True` | Draw class labels and scores |

The key in `RenderConfig` (e.g., `detections=`) matches the task name in your pipeline YAML.

---

## Stream

The object returned by `create_inference_stream`.

### Iteration

```python
for frame_result in stream:
    ...
```

Iterating yields one `FrameResult` per input frame per source, in arrival order.

### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `stream.stop()` | None | Stop the pipeline and release all resources. Always call this when done. |
| `stream.get_all_metrics()` | dict | Current tracer values, keyed by tracer name. Returns empty dict if no tracers configured. |

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `stream.sources` | dict | Maps stream ID (int) to source string |

---

## FrameResult

Yielded by the stream iterator. Contains the frame image, inference metadata, and per-task results.

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `frame_result.image` | `Image` | The raw input frame at original resolution |
| `frame_result.meta` | `MetaMap` | All inference results from all tasks, keyed by task name |
| `frame_result.stream_id` | int | Index of the source this frame came from (0-based) |
| `frame_result.<task_name>` | metadata object | Direct attribute access to a task's results by its YAML task name |

### Task name attributes

Task names come from your pipeline YAML. If your YAML defines:

```yaml
pipeline:
  - detections:
      model_name: yolov5s
  - tracks:
      model_name: oc_sort
```

Then `frame_result.detections` and `frame_result.tracks` are available as attributes.

---

## Image

Accessed via `frame_result.image`.

| Method / Property | Returns | Description |
|-------------------|---------|-------------|
| `image.asarray(format=None)` | `numpy.ndarray` | Frame as NumPy array. Format: `'RGB'`, `'BGR'`, `'GRAY'`, `'BGRA'`. Defaults to input format. |
| `image.aspil()` | `PIL.Image` | Frame as a PIL Image object |
| `image.color_format` | string | Color format of the raw image (`'RGB'`, `'BGR'`, etc.) |

`frame_result.image` is an `axelera.types.Image`. The display's `Surface` methods `render`, `pop_latest` and `latest` return an `axelera.runtime2.Image` instead, and `read_frame` returns a `FrameRead` whose `result()` is one; it has `to_numpy()` and `convert(format)` in place of `asarray`. `axelera.runtime2.Image.from_any(frame_result.image)` makes one from a frame.

---

## Metadata types

The type of `frame_result.<task_name>` depends on the `task_category` in the pipeline YAML.

### ObjectDetectionMeta

Returned when `task_category: ObjectDetection`.

```python
for obj in frame_result.detections:   # iterate over detected objects
    obj.bbox      # (x1, y1, x2, y2) in pixels
    obj.score     # float, confidence 0.0–1.0
    obj.class_id  # int, class index
    obj.label     # label enum value (if classlabels_file was set)
    obj.label.name  # string label name
```

### TrackerMeta

Returned when `task_category: ObjectTracking`.

```python
for obj in frame_result.tracks:       # iterate over tracked objects
    obj.track_id      # int, unique persistent ID across frames
    obj.history       # list of past bboxes: history[0]=first seen, history[-1]=current
    obj.bbox          # current (x1, y1, x2, y2)
    obj.score         # float, confidence
    obj.label         # label enum value
    obj.is_a(labels)  # bool — True if obj.label.name is in the given list/tuple
    obj.appearance_embedding  # np.ndarray or None, see below
    obj.merged_from   # list[int], track ids this track replaced in this frame, see below
```

`history` length is controlled by the `history_length` option in the tracker's YAML config.

With an OC-SORT tracker fed by a re-ID model (`embeddings_task_name`) and `report_embedding: true`
in the tracker step, `appearance_embedding` is the track's running average of its re-ID
embeddings, unit-norm (zero if the re-ID model returned a zero vector). It is the vector the
tracker itself uses for association, so it is steadier than one detection's embedding and suits
deciding whether a track id seen later is the same object, for example by cosine similarity.
It is `None` otherwise. Reporting it costs host time on every frame, so it is off by default.

The re-ID models in the model zoo (OSNet x1_0, SBS50) are trained on people only
(Market-1501). For other classes, such as vehicles, their embeddings do not reliably tell
objects apart, so with these models the tracker's appearance-based association and ID recovery,
and comparisons of `appearance_embedding`, are dependable for people only.

With OC-SORT ID recovery (`enable_id_recovery`), the tracker can find that a track is the
same object as an earlier one and merge the two under one id. `merged_from` lists the ids the
track replaced, so that anything an application keyed by one of them, such as an alert, can be
folded into `track_id`. Each id is reported once, in the frame of the merge. That can be the
first frame that shows the track, so the replaced id can be one the application never saw. The tracker meta's
`merge_events` lists the frame's merges as `(replaced id, surviving id)` pairs.

### ClassificationMeta

Returned when `task_category: Classification`.

```python
for obj in frame_result.classification:
    obj.label     # top predicted label
    obj.score     # confidence of top prediction
```

### KeypointDetectionMeta

Returned when `task_category: KeypointDetection`.

```python
for obj in frame_result.poses:
    obj.keypoints   # list of (x, y) or (x, y, visibility) tuples
    obj.bbox        # bounding box (if available)
    obj.score       # confidence
```

### InstanceSegmentationMeta

Returned when `task_category: InstanceSegmentation`.

```python
for obj in frame_result.segments:
    obj.mask    # pixel-level segmentation mask
    obj.bbox    # bounding box
    obj.label   # class label
    obj.score   # confidence
```

---

## Display API

### display.App

Context manager for the display system.

```python
from axelera.app import display

with display.App(renderer=True) as app:
    wnd = app.create_window("Title", (width, height))
    app.start_thread(my_function, (wnd, stream), name="InferenceThread")
    app.run()
```

| Parameter | Description |
|-----------|-------------|
| `renderer=True` | Enable frame rendering (bounding boxes, overlays) |
| `renderer=False` | Disable rendering — use when only accessing raw results |

`app.run()` handles the windows' events until the worker ends or the window is closed.
`app.run(interval=...)` sets the shortest time in seconds between two frames a window
draws; without it each renderer takes its own, 1/60 s on Vulkan. A Vulkan window draws only
when something it shows changes.

### Window

Created by `app.create_window(title, size)`.

`layout=display.Layout(...)` says where each stream goes, on the Vulkan, OpenCV and console renderers; see [Layout](../../tutorials/custom-vulkan-rendering.md#layout).

`keys={'p': pause, 'ctrl+s': save}` says what the window's keys do, on the Vulkan renderer: each action is called with the key's event on a thread of the App's, `display.CLOSE` closes the window, and None takes a default away. q, Escape and Space close the window unless given another action; see [Keys and what they do](../../tutorials/custom-vulkan-rendering.md#keys-and-what-they-do).

| Method | Description |
|--------|-------------|
| `window.show(image, meta, stream_id)` | Render inference results onto the frame and display |
| `window.options(stream_id, **kwargs)` | Configure display options for a source stream |
| `window.text(position, text, **kwargs)` | Create a text overlay layer; returns a handle |
| `window.image(position, image, **kwargs)` | Create an image overlay layer; returns a handle |
| `window.request_frame()` | Ask the window to draw a frame, for a change it cannot see, such as an extension's state set from another thread |
| `window.locate((x, y))` | What lies under a point of the window: a stream and the point in its frame, an area of the window's layout, or None; see [Layout](../../tutorials/custom-vulkan-rendering.md#layout) |
| `window.swap_panes(a, b)` | Exchange the panes of two streams in the window's layout |
| `window.hit_test((x, y))` | What a point of the window hits: a `display.Hit` naming the object that the box, label or claimed region under the point was drawn for, from the frame drawn last, or None. A claim is a region an extension registers for an object with `draw.claim`. Vulkan; see [Hit-testing](../../tutorials/custom-vulkan-rendering.md#hit-testing) |
| `window.events(timeout=0.0)` | The pointer, scroll, key, resize and close events since the last call, from any thread; with a timeout it waits for one. Vulkan; see [Input](../../tutorials/custom-vulkan-rendering.md#input) |
| `window.input_state` | The window's pointer, buttons, modifiers and keys held, as of now; None without input |
| `window.resize(width, height)` | Ask for a size in logical pixels, on the Vulkan and OpenCV renderers; the window system has the last word. See [Resizing](../../tutorials/custom-vulkan-rendering.md#resizing) |
| `window.width`, `window.height`, `window.scale` | The size the window drew its last frame at, in logical pixels, and its device pixels per logical pixel; see [The display's scale](../../tutorials/custom-vulkan-rendering.md#the-displays-scale) |

**window.options kwargs:**

| Option | Description |
|--------|-------------|
| `title` | Label shown above the stream |
| `title_size` | Size of the title: pixels, such as `20`, or a percentage of the stream's height, such as `'4%'` |
| `grayscale` | Float 0–1: how gray to render the background frame (results stay colored) |
| `source_rect` | `(x, y, width, height)` in the frame's pixels: the part of the stream's frame to show, its pane fitted to it and its results following it; `None` (default) shows the whole frame. Vulkan, OpenCV and console; see [Showing part of a source](../../tutorials/custom-vulkan-rendering.md#showing-part-of-a-source) |
| `bbox_class_colors` | Dict mapping label name → `(R, G, B, A)` color tuple |
| `present_mode` | Vulkan, the window's own (`stream_id=-1`): `'fifo'` (default), `'mailbox'` or `'immediate'`, as the [Custom Vulkan Rendering](../../tutorials/custom-vulkan-rendering.md#presentation) guide describes |
| `fullscreen` | Vulkan and OpenCV, the window's own (`stream_id=-1`): `True` covers the screen the window is on, `False` gives it back its size and place; see [Resizing](../../tutorials/custom-vulkan-rendering.md#resizing) |

**window.text / window.image position format:**

Position is a CSS-style string: `"20px, 10%"` means 20 pixels from the left, 10% from the top. Use `stream_id=N` to position relative to a specific stream; use `stream_id=-1` (default) to position relative to the whole window.

**window.text / window.image size:**

`window.text(..., font_size=...)` takes pixels, such as `24` or `'24px'`, or a percentage of the height of the stream the text belongs to, such as `'5%'`, or of the window's with `stream_id=-1`. A caption sized as a percentage keeps its share of its stream however many streams the window shows. `window.image(..., scale=...)` sets the image's longer side as a fraction of the same side of its stream or window; without it, the image is drawn at its own size in pixels.

### Headless mode

```python
with display.App(renderer=False) as app:
    ...
```

An `App` created with `renderer=False` renders nothing and needs no display server: its windows and surfaces drop the frames shown or pushed to them. Use it to run display code on servers and in CI. It has no rendered frames to return, so it is not for `surface.render()`. A stream iterated without an `App` needs no display either.

### Surface (saving rendered frames)

Created by `app.create_surface(size)`. Use instead of `create_window` when you want rendered frames for saving or custom UIs.

| Method | Returns | Description |
|--------|---------|-------------|
| `surface.render(image, meta, stream_id)` | `Image` | Render immediately and return the result |
| `surface.push(image, meta, stream_id)` | None | Add to render queue (non-blocking) |
| `surface.read_frame(rect=None, color_format='RGB')` | `FrameRead` | Ask for the next frame drawn, or the region `rect` of it; `result(timeout)` returns it as an `Image` |
| `surface.pop_latest()` | `Image` or None | Get the latest rendered frame (None if not yet ready) |
| `surface.latest` | `Image` | Most recently rendered frame |

`pop_latest()` returns each new frame exactly once. `surface.latest` may return the same frame on multiple calls.

The `Image` these return is `axelera.runtime2.img.Image`, except on the OpenGL-based renderers (`'opengl'` and `'wx'`), which return the older `axelera.types.Image`. `img.Image.from_any()` takes either, so `img.Image.from_any(frame).convert('BGR').to_numpy()` gives an array for OpenCV on every renderer.

`read_frame` works on a window too, and copies back only the frame it asks for. The Vulkan
renderer reads frames back only when asked, with `read_frame` and `render`: it refuses
`pop_latest`, `latest`, the `save_output_*` methods and `create_window(..., expose_surface=True)`,
which hand back every frame drawn. A Vulkan surface draws only to answer them. To record a
video, write each frame `render` returns:

```python
import cv2

writer = cv2.VideoWriter('out.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 30, (1280, 720))
with display.App(renderer='vulkan') as app:
    surface = app.create_surface((1280, 720))
    for frame_result in stream:
        rendered = surface.render(frame_result.image, frame_result.meta, frame_result.stream_id)
        writer.write(rendered.convert('BGR').to_numpy())
writer.release()
```

---

## Tracers

```python
from axelera.app import inf_tracers

tracers = inf_tracers.create_tracers("end_to_end_fps", "core_temp", "cpu_usage", pipe_type="gst")

stream = create_inference_stream(..., tracers=tracers)

metrics = stream.get_all_metrics()
print(metrics["end_to_end_fps"].value)
```

**Available tracers:**

| Name | What it measures |
|------|-----------------|
| `end_to_end_fps` | Frames per second through the complete pipeline |
| `core_temp` | AIPU core temperature in °C |
| `cpu_usage` | Host CPU utilization percentage |
| `end_to_end_infs` | Inferences per second through the complete pipeline: the frame rate times the inferences per frame |
| `latency` | Per-stream frame latency: median, mean, minimum, maximum and standard deviation |
| `device_fps` | Frames per second on the AIPU, from the AI core logs |
| `host_fps` | Frames per second from the runtime's host-side time per inference (input copy, kernel and output copy), measured with the runtime's host profiling |
| `device_log` | No metric: logs the errors that the device reports in its AI core and sysctrl logs (sysctrl warnings too if `AXELERA_SLOG_LEVEL` is `wrn` or more verbose; AI core warnings when the device FPS tracer runs) |

`device_fps`, `host_fps`, `core_temp` and `device_log` read the device, so `create_tracers` creates them only when its `pipe_type` argument is `gst` or `torch-aipu` and the host has an Axelera AI device. It cannot see the stream's pipeline, so pass the pipeline type yourself, as the snippet above does; without it, these four are reported as unsupported in a warning and left out.

---

## See also

- [Run Inference in Python](../../tutorials/run-inference-in-python.md) — tutorial with worked examples
- [Pipelines — How Inference Works](../pipeline/pipeline-basics.md) — pipeline concepts
- [Model Zoo](https://docs.axelera.ai/sdk/reference/models/model-zoo/) — available models and their task categories
- [Video Sources](../../tutorials/video-sources.md) — input source reference
