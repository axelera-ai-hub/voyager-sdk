---
title: "Displaying Results"
---

# Displaying Results

`axelera.runtime.display` draws a pipeline's results over the frame they came from. Every
typed result (`DetectedObject`, `PoseObject`, `SegmentedObject`, `Classification`,
`TrackedObject` and the others) draws itself, so the same display code works for every
task. This tutorial shows the short form the model recipes use, then a window you own,
the choice of renderer, several streams, and how to show each frame before its results
are ready.

You need a compiled model and a video. The examples use `yolov8n-coco.axm` and `clip.mp4`;
the [Quickstart](quickstart.md) shows how to get the model.

## Show a pipeline's results in a window

```python
from axelera.runtime import cv, display, op

pipeline = op.seq(
    op.color_convert('RGB'),
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80, confidence_threshold=0.25),
    op.nms(iou_threshold=0.45, max_boxes=300),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)

with display.create_display(renderer='auto', title='detection', window_size='1280x720') as show:
    for image, detections in cv.iter_results(pipeline, 'clip.mp4'):
        show(image, detections)
```

`cv.iter_results(pipeline, source)` streams the source through the pipeline, as
`pipeline.stream` does, and yields each frame with its results. `show(image, results)`
draws them. `display.create_display` takes three keyword arguments:

- `renderer`: which renderer draws the frames. `'auto'` (the default) prefers Vulkan; the
  other values are in [Choose a renderer](#choose-a-renderer).
- `title`: the window title. The default is `'axelera'`.
- `window_size`: a `(width, height)` pair, or a string: `'1280x720'`, a bare width such as
  `'1280'`, or `'fullscreen'`. `None` (the default) opens a 900x600 window.

Close the window, or press Ctrl-C, and the next `show()` ends the loop cleanly. When the
loop finishes on its own, a single still image stays on screen until you close the window,
and a finished video closes by itself. With `renderer='none'` nothing is drawn: each
`show()` prints one line per result object (label, score and box), and no renderer is imported, so
this also works on a host with no display stack at all.

## Own the window: `display.App`

To keep more control, for example to open several windows, keep running after the window
closes, or decide yourself when to wait, use `display.App` and `create_window`:

```python
from axelera.runtime import display

renderer = 'auto'
with display.App(renderer=renderer) as app:
    window = app.create_window('detection', (1280, 720))
    for image, detections in pipeline.stream('clip.mp4'):
        if window.is_closed:
            break
        window(image, detections)
    if renderer != 'none':
        window.wait_for_close()
```

- `display.App(renderer=...)` selects the renderer. `renderer=True` means `'auto'` and
  `renderer=False` means `'none'`.
- `app.create_window(title, size)` opens a window of `size` logical pixels (points on
  macOS, 96 DPI pixels on Windows). Pass `display.FULL_SCREEN` as the size for full screen.
  You can call it from any thread, and the window can take a moment to appear.
- `window(image, results)` queues the frame and returns at once. If the renderer cannot
  keep up, frames are dropped from the queue with a warning, so the pipeline is never held
  back by the display. Pass `None` as `results` to show the frame alone.
- `window.is_closed` becomes true when the user closes the window: its close button, or
  `q`, Escape or Space on the OpenCV and Vulkan renderers.
- `window.wait_for_close()` blocks until the window closes, so the last frame stays on
  screen. A window of the `'none'` renderer never reports closed, so do not wait on it.
  `app.wait_for_close()` waits for every window of the app.

The renderer runs on a background thread, which starts with the first frame you push. An
application whose UI framework must own the main thread starts its work with
`app.start_thread(worker)` and then calls `app.run()` on the main thread, which handles the
window's events until the worker finishes or the window closes:

```python
def worker(window):
    for image, detections in pipeline.stream('clip.mp4'):
        if window.is_closed:
            break
        window(image, detections)

with display.App(renderer='auto') as app:
    window = app.create_window('detection', (1280, 720))
    app.start_thread(worker, (window,), name='InferenceThread')
    app.run()
```

## Choose a renderer

| `renderer` | Draws with | When it cannot run |
|---|---|---|
| `'auto'` | Vulkan when it can run here, else OpenCV when there is a display, else the console | falls back, with a warning |
| `'vulkan'` | the Vulkan renderer, in a window or offscreen with no display | raises `RuntimeError` |
| `'opencv'` | an OpenCV window | raises `RuntimeError` with no display |
| `'console'` | the terminal, with ANSI escape codes | |
| `'iterm2'` | inline images in iTerm2 | |
| `'none'` | nothing; draws nothing and imports no renderer | |

"A display" means an X11 `DISPLAY` on Linux, or a desktop with a monitor attached on
Windows. Vulkan is the preferred renderer, and it also renders offscreen when there is no
display. It compiles its shaders at run time with glslang, so `'auto'` uses it only where a
GLSL compiler is found; [Install a GLSL compiler](../../user-guides/windows-setup.md#4c-install-a-glsl-compiler-for-the-vulkan-renderer)
covers Windows, the `AX_GLSLANG` variable, and the order in which the compiler is looked
for. On Linux install the `glslang-tools` package. With no GLSL compiler, `'auto'` logs a
warning and falls back to OpenCV, or to the console when there is no display. Where Vulkan cannot present to the display (SSH X
forwarding, some remote desktops), `'auto'` falls back to OpenCV too. With no display
and Vulkan unavailable, `'auto'` uses the console renderer, or `'iterm2'` inside iTerm2.

Ask what a renderer can do before you open a window with `display.capabilities()`:

```python
caps = display.capabilities('auto')
print(caps.renderer, caps.can_present, caps.headless, sorted(caps.features))
```

`renderer` names the renderer `'auto'` selects on this host (`null` for `'none'`).
`can_present` says whether it can show a window to someone here and now, `headless`
whether it renders with no display, and `features` lists what it supports, such as
`layers`, `extensions` or `readback`. The answer is cached; call
`display.capabilities.cache_clear()` to ask again.

## Show several streams

Open one window per stream, or show every stream in one window, each in its own pane, by
passing a stream id as the third argument:

```python
window(image, results, stream_id)
```

Set a per-stream title with `window.options(stream_id, title='entrance')`. Every renderer
takes `title`; the other options depend on the renderer.

To run the streams themselves, see [Several streams at once](../../reference/pipeline-builder/running-pipelines.md#several-streams-at-once).
`multipipeline_multimodel.py` in the [examples](../../../examples/pipeline_builder/README.md)
opens one window per stream and titles each with its model.

## Show each frame before its results

A detector takes longer than a decoder, so a display fed only with finished results lags
the live picture by the pipeline's latency. To show each frame as soon as it is decoded
and draw the boxes when they arrive, push the frame from `stream()`'s `frame_callback`, and
the result later:

```python
from axelera.runtime import display, op

pipeline = op.seq(
    op.color_convert('RGB', name='decoded'),
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80, confidence_threshold=0.25),
    op.nms(iou_threshold=0.45, max_boxes=300),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)

with display.App(renderer='auto') as app:
    window = app.create_window('detection', (1280, 720))

    def show_frame(frame):
        window(frame)

    for image, detections in pipeline.stream(
        'clip.mp4', split_at='decoded', frame_callback=show_frame
    ):
        if window.is_closed:
            break
        window(image, detections)
```

`split_at='decoded'` runs `op.color_convert` on the thread that drives the stream, and
`frame_callback` receives its output before inference is submitted. The callback runs in
the frame's critical path, so it only pushes the frame: `window(frame)` queues it and
returns. The split operator must come before the first `op.load`, and `op.letterbox`
stays after it so that its geometry reaches `op.to_image_space()`.
[Streaming](../../reference/pipeline-builder/running-pipelines.md#streaming-pipelinestream)
in Running Pipelines has the full rules. `multipipeline_decoded_tee.py` in the examples
does this for several streams and prints how far the display runs ahead of the results.

## Next steps

- [Custom Vulkan Rendering](../custom-vulkan-rendering.md): draw your own content in the
  frame, from a `draw()` method to your own Vulkan graphics pipeline.
- [Driving the Vulkan Renderer](../driving-the-vulkan-renderer.md): run the renderer from
  a render loop your application owns.
- [Running Pipelines](../../reference/pipeline-builder/running-pipelines.md): devices,
  streaming, batching and several streams at once.
