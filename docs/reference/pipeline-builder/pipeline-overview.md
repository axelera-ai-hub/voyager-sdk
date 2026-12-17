---
title: "Pipeline Overview"
---
# Pipeline Overview

> [!TIP]
> **New here?**
> Start with the [Quickstart](../../tutorials/pipeline-builder/quickstart.md) for an overview,
> or [Model Compilation](../../tutorials/pipeline-builder/model-compilation.md) if you need to compile a model first.
> This page is the full pipeline reference.


This guide explains how pipeline stages fit together. All examples use
`from axelera.runtime import op`.

## Getting Started

```python
from axelera.runtime import op
import numpy as np

# Build a detection pipeline
pipeline = op.seq(
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)

# Run on an image (numpy array, HxWxC, uint8, in the channel order the model
# expects: RGB here). For an OpenCV BGR frame, start the pipeline with
# op.color_convert('rgb', src='bgr'), as the examples below do.
image = np.zeros((480, 640, 3), dtype=np.uint8)  # replace with your image
detections = pipeline(image)  # -> list[DetectedObject]

for det in detections:
    print(f"{det.class_id.name}: {det.score:.0%} at {det.bbox}")
```

---

## Pipeline Stages

Every inference pipeline follows the same pattern:

```
Image -> Transforms -> Model Inference -> Decode -> NMS -> Coordinate Transform -> Result Wrapper
         (preprocess)   (op.load)         (parse     (filter   (to_image_space)    (ax_detection,
                                          raw tensor  overlaps)                     ax_pose, etc.)
                                          output)
```

| Stage | What it does | Example operator |
|-------|-------------|-----------------|
| **Transforms** | Prepare image for model input (resize, normalize, etc.) | `op.letterbox()`, `op.to_tensor()`, `op.normalize()` |
| **Model Inference** | Run the neural network | `op.load('model.axm')` or `op.onnx_model('model.onnx')` |
| **Decode** | Parse raw tensor into structured array | `op.decode_detections()`, `op.decode_pose()`, `op.decode_segmentation()` |
| **NMS** | Remove duplicate overlapping detections | `op.nms()` |
| **Coordinate Transform** | Map from model input space to normalized [0,1] coordinates of the original image | `op.to_image_space()` |
| **Result Wrapper** (optional) | Convert array to typed Python objects. Without this step you get raw `np.ndarray` which is perfectly usable. | `op.ax_detection()`, `op.ax_pose()`, `op.ax_segmentation()` |

---

## Pipeline Form vs Step-by-Step

There are two ways to use operators: **pipeline form** (`op.seq`) and **step-by-step**.

**Pipeline form** is the recommended approach. `op.seq` chains operators together
into a pipeline. Frame context is managed automatically.

Calling `pipeline.optimized()` returns a new pipeline in which runs of operators
are replaced by fused kernels. For example, the color conversion, letterbox,
`to_tensor` and the model's own input quantize and pad become one resize kernel
that writes the model's input tensor, on the GPU where OpenCL is available. This
removes passes over the data and speeds up inference. The pipeline works without
`optimized()`; it runs faster with it.

A fused resize does not always give exactly the pixels the separate operators give:
the difference is within one level of an 8-bit channel for an RGB or BGR frame. A
model's scores can move by a little as a result, so if you set a per-class
confidence threshold, tune it on the pipeline you deploy, optimized or not.
[Pipeline Optimization](optimization.md) lists every fusion, when it applies, the
`policy=` argument that chooses the kernels, and `fusion_report()`, which shows
what the optimizer did.

```python
pipeline = op.seq(
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)
optimized = pipeline.optimized()   # fuse ops for speed (optional)
detections = optimized(image)
```

**Step-by-step** gives maximum flexibility. It is useful for debugging, mixing custom
Python logic between operators, or inspecting intermediate values. You must manage
the frame context manually with `op.frame_context(image)`.

```python
with op.frame_context(image):
    x = op.letterbox(640, 640)(image)
    x = op.to_tensor()(x)
    x = op.load('yolov8n-coco.axm')(x)
    print(f"Raw output shape: {x.shape}")  # inspect intermediate
    x = op.decode_detections(algo='yolov8', num_classes=80)(x)
    x = op.nms()(x)
    x = op.to_image_space()(x)
    detections = op.ax_detection(class_id_type=op.CocoClasses)(x)
```

**Mixing both:** You can use pipeline form for the model portion and step-by-step
for custom surrounding logic:

```python
model_pipeline = op.seq(
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
)

with op.frame_context(image):
    preprocessed = op.letterbox(640, 640)(image)
    preprocessed = op.to_tensor()(preprocessed)
    detections_raw = model_pipeline(preprocessed)
    # custom logic here ...
    detections = op.to_image_space()(detections_raw)
    result = op.ax_detection(class_id_type=op.CocoClasses)(detections)
```

---

## Detection Pipeline

```python
pipeline = op.seq(
    # Preprocessing
    op.letterbox(640, 640),                 # Resize with padding, maintain aspect ratio
    op.to_tensor(),                          # HWC uint8 -> CHW float32 [0,1]

    # Model inference
    op.load('yolov8n-coco.axm'),            # Run model, returns raw tensor

    # Postprocessing
    op.decode_detections(                   # Parse raw tensor -> (N, 6) array
        algo='yolov8',                      # [x0, y0, x1, y1, score, class_id]
        num_classes=80,
        confidence_threshold=0.25,
    ),
    op.nms(iou_threshold=0.45, max_boxes=300),  # Remove overlapping boxes
    op.to_image_space(),                    # model pixels -> normalized [0,1] image coords
    op.ax_detection(class_id_type=op.CocoClasses),  # -> list[DetectedObject]
)

# Use the pipeline
detections = pipeline(image)  # list[DetectedObject]
for det in detections:
    print(f"{det.class_id.name}: {det.score:.0%} at {det.bbox}")
```

---

## Classification Pipeline

```python
pipeline = op.seq(
    op.resize(size=256, half_pixel_centers=True),   # Resize smaller edge to 256
    op.center_crop((224, 224)),                       # Center crop to model input
    op.to_tensor(),
    op.normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),

    op.load('squeezenet1.0-imagenet.axm'),
    op.softmax(),                                            # logits -> probabilities
    op.ax_classification(class_id_type=op.ImagenetClasses),  # -> list[Classification]
    op.top_k(k=5),                                           # -> top 5 classifications
)
```

---

## Pose Pipeline

Pose detection adds keypoints to each detection. The keypoint columns flow through
NMS naturally alongside the bounding box.

```python
pose = op.decode_pose(algo='yolov8', num_keypoints=17)  # -> (N, 57) array
pipeline = op.seq(
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8npose-coco.axm'),
    pose,
    op.nms(iou_threshold=0.45, max_boxes=300),
    op.to_image_space(keypoint_cols=pose.point_columns),  # bbox AND keypoint coords
    op.ax_pose(),                                         # -> list[PoseObject]
)
```

`keypoint_cols` tells `to_image_space` which columns hold the x of a keypoint (the
y is the column after), so they move with the box. `decode_pose` states them as
`pose.point_columns`, here `range(6, 57, 3)`, so you pass them on rather than type
them. Without `keypoint_cols`, `to_image_space` moves only the box.

---

## What a decoder returns, and what it says about it

Every decoder returns plain values, never an `axelera.runtime` type: a numpy array, a plain
tuple for a multi-output head, or a Python list where the output is not one array
(`op.proto_to_mask` returns one mask per detection, `op.ctc_decode` one string per
image).
Only `op.ax_detection`, `op.ax_pose`, `op.ax_segmentation` and their siblings
produce result objects, and using them is opt-in. So a pipeline whose
postprocessing is OpenCV or your own numpy works with every operator here, and
gets typed results only where it asks for them.

Each decoder also has a `point_columns` property: the columns that hold the x of a
point, the y being the column after it. Every other column past the box is carried
untouched. No stage reads it for you. A stage that moves coordinates takes the
columns as an argument, so the pipeline you read is the pipeline that runs, and a
decoder of your own works the same way as ours.

A tiled block has to know which numbers are coordinates before it can move them
into frame space. There are two ways to tell it:

| the body ends in | who says where the coordinates are |
| --- | --- |
| a result operator (`op.ax_pose()`, ...) | the result type, through `HasBBox` and `Object.rebase` |
| a decoder's rows | you, through `point_columns=` on the block |

```python
pose = op.decode_pose(algo='yolov8', num_keypoints=17)
poser = op.seq(
    op.color_convert('RGB'), op.letterbox(640, 640), op.to_tensor(),
    op.load('yolov8npose-coco.axm'), pose, op.nms(),
    op.to_image_space(keypoint_cols=pose.point_columns),  # rows leave the body in tile space
)
op.seq(op.tiled(poser, size=640, point_columns=pose.point_columns), op.ax_pose())
```

A bare `(N, 6)` array needs no `point_columns`: those six columns are the
`[x0, y0, x1, y1, score, class]` row of `op.nms` and the detection decoders. Anything wider with no
`point_columns` is refused, because guessing would be silent. So is
`merge='adjacent'` with `point_columns`: rejoining a pose cut by a tile edge takes each
keypoint from the piece that saw it best, and only the result operator knows which
column says that. End the body in `op.ax_pose()` for that merge.

What a tiled block can reconcile, by task:

| task | body may end in | limits |
| --- | --- | --- |
| detection | `op.ax_detection()`, or the decoder's 6-column rows | none |
| pose | `op.ax_pose()`, or the decoder's rows with `point_columns=pose.point_columns` | rows are refused under `merge='adjacent'`: only `op.ax_pose()` knows which piece saw a keypoint best |
| oriented boxes | `op.ax_obb()` only | raw rows are refused; `merge='adjacent'` is refused |
| instance segmentation | `op.ax_segmentation()` only | raw rows are refused: mask coefficients index a per-tile prototype tensor |
| semantic segmentation, depth | not supported | the results carry no box to reconcile |
| classification | not supported | classify each detection after the block with `op.for_each` |

For axis-aligned boxes the block compares only boxes from different tiles.
Suppression inside one tile is the body's job: keep `op.nms` in the body for a dense head, and for a
one-to-one head such as yolo26 leave it out, or keep `op.nms(iou_threshold=1.0)`
as a top-k cap. A one-to-one head keeps overlapping boxes for distinct objects on
purpose, so suppressing them again would drop people in a crowd. The whole-frame
tile, on by default, is a tile too: its box for one person can still suppress a
neighbor that a grid tile kept. For a dense crowd, raise `iou_threshold` or set
`include_full_frame=False`. Oriented boxes are still suppressed over every
candidate, the same tile included.

`merge='adjacent'` is experimental. Under `merge='suppress'`, an object shorter
than the overlap in both directions comes back whole from some tile, but the
neighboring tile's clipped piece of it can come back too, as a second box, when
that piece overlaps the whole box less than `iou_threshold`. A longer, thinner
object, such as a bridge or a harbor in an aerial frame, that no tile saw whole
comes back only in pieces. `'adjacent'` drops a piece another tile saw whole and
rejoins the pieces no tile saw whole, before it suppresses. It pairs two pieces only when they run off the facing
sides of one seam of the grid, each piece with at most one partner per seam. When
two candidates score the same, the one from the tile earlier in the grid wins, so
the answer does not depend on the order the tiles finish in. A rejoined mask is every
piece's mask placed in the union box.

---

## Segmentation Pipeline

Instance segmentation returns two outputs from the model: detections and prototype
masks. `decode_segmentation` returns them as a plain tuple, so the pipeline routes
them explicitly with `par` and `itemgetter`.

```python
pipeline = op.seq(
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8nseg-coco.axm'),

    # decode_segmentation returns a plain tuple: (detections, protos)
    op.decode_segmentation(algo='yolov8', num_classes=80),

    # Process detections and protos separately, then recombine
    op.par(
        op.seq(op.itemgetter(0), op.nms(iou_threshold=0.45)),  # NMS on detections
        op.itemgetter(1),                                      # pass protos through
    ),
    # After an unnamed par: detections and protos are separate positional args

    op.par(
        op.seq(op.pack(), op.itemgetter(0), op.to_image_space()),  # transform det coords
        op.proto_to_mask(),                                        # masks from det + protos
    ),

    op.ax_segmentation(class_id_type=op.CocoClasses),  # -> list[SegmentedObject]
)
```

**Why par + itemgetter?** `decode_segmentation` returns `(detections, protos)`. NMS
applies only to the detections while the prototypes must arrive at `proto_to_mask`
intact. `par` runs two branches on the same input; `itemgetter(0)` takes the
detections, `itemgetter(1)` the prototypes. `to_image_space()` is given no
`keypoint_cols`, so it moves the box and carries the mask coefficients untouched.

**Step-by-step equivalent** (often clearer for segmentation):

```python
with op.frame_context(image):
    x = op.letterbox(640, 640)(image)
    x = op.to_tensor()(x)
    det_raw, proto_raw = op.load('yolov8nseg-coco.axm')(x)
    detections, protos = op.decode_segmentation(algo='yolov8', num_classes=80)(
        det_raw, proto_raw
    )
    detections = op.nms(iou_threshold=0.45, max_boxes=300)(detections)
    masks = op.proto_to_mask()(detections, protos)
    detections = op.to_image_space()(detections)
    segments = op.ax_segmentation()(detections, masks)
```

---

## Cascade Pipeline (for_each + crop_roi)

Cascade pipelines run a second-stage model on each detection from the first stage.
`for_each` iterates over a list, and `crop_roi` extracts the image region for each detection.

```python
pipeline = op.seq(
    # First stage: detect objects
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load(f'{MODEL_DIR}/yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),

    # Second stage: classify each detected region
    op.for_each(
        'classifications',                     # Name for output field
        op.crop_roi(property='bbox'),          # Crop image region from detection bbox
        op.resize(width=224, height=224),
        op.to_tensor(),
        op.normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        op.load(f'{MODEL_DIR}/resnet50-imagenet.axm'),
        op.softmax(),
        op.ax_classification(class_id_type=op.ImagenetClasses),
        op.top_k(k=1),
    ),
)
# Result: NamedTuple(input=[DetectedObject, ...], classifications=[Classification, ...])
```

Selecting which detections reach the second stage, cascading behind a tracker,
nesting one cascade inside another, and what the extra calls cost:
[Cascade Tutorial](../../tutorials/pipeline-builder/cascade-tutorial.md).

### Cascading over results or raw arrays

An item of `op.for_each` is placed in the frame by its box: what its body builds
lands inside that box. There are two ways to give an item a box, and the rest of the
cascade is the same for both:

| you have | describe it with | crop it with | each item is |
| --- | --- | --- | --- |
| result objects | `op.ax_detection()` (or `ax_pose`, ...) | `op.crop_roi(property='bbox')` | the result object |
| a raw array you keep | `op.to_boxes(columns=(0, 1, 2, 3))` | `op.crop_roi()` | a `BoxedRow`: `.bbox`, and `.row`, your row as numpy |

```python
# The same cascade over the rows op.nms returned, kept as numpy
op.seq(
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load(f'{MODEL_DIR}/yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),                 # rows: model pixels to frame, once
    op.to_boxes(columns=(0, 1, 2, 3)),   # which columns are the box
    op.for_each(
        'classifications',
        op.crop_roi(),                   # the item's own box
        op.resize(width=224, height=224),
        op.to_tensor(),
        op.normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        op.load(f'{MODEL_DIR}/resnet50-imagenet.axm'),
        op.softmax(),
        op.ax_classification(class_id_type=op.ImagenetClasses),
    ),
)
```

Pick the result objects when they carry what you need: class names, scores and
drawing come with them. Pick `op.to_boxes` when you want your own columns through the
cascade (a decoder of your own, extra columns, your own post-processing): `item.row`
is the row itself, every column intact. `op.to_boxes` takes XYXY, XYWH (center) or
LTWH boxes with `format=`. Describing the rows costs about 11 to 15 us per row on the
host, around 1% of what one crop's preprocessing costs.

The rows must be in frame coordinates, so `op.to_image_space()` comes first;
`op.to_boxes` refuses model pixels. `op.crop_roi(indices=)` cuts a raw row's model
pixels directly, but only at the top level: inside `op.for_each` a raw row has no box
of its own to place results in, so it is refused there and the message names
`op.to_boxes`. Inside an `op.tiled` body, end in the rows rather than in
`op.to_boxes`: the block reconciles rows by their score and class, and you describe
the survivors after the block.

---

## Tracker Integration

Tracking adds persistent identity to detections across video frames.
Place `op.tracker()` after `op.ax_detection()`:

```python
pipeline = op.seq(
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
    op.tracker(algo='bytetrack'),  # -> list[TrackedObject]
)

# TrackedObject has:
#   .track_id       - persistent ID across frames
#   .state          - lifecycle state (see table below)
#   .tracked        - the DetectedObject it matched this frame
#   .predicted_bbox - Kalman-filtered bbox (smoother than raw detection)
#   .embedding      - with OC-SORT, a reid pipeline and report_embedding=True, the
#                     track's running average re-ID embedding; None otherwise
#   .merged_from    - track ids this track replaced in this frame, when
#                     OC-SORT ID recovery found them to be the same object; () otherwise
```

By default only active tracks are returned. Pass `return_all_states=True` to
also receive `lost` and `removed` tracks. That is useful for visualization, but adds
~7% overhead and breaks MOT evaluation metrics.

### Track States

| State | Meaning |
|-------|---------|
| `new` | Just initialized; not yet confirmed (below `min_hits`) |
| `tracked` | Active and matched by a detection this frame |
| `lost` | No detection matched this frame; held alive for recovery |
| `removed` | Lost too long; will not be returned again (unless `return_all_states=True`) |

### Choosing an Algorithm

| Algorithm | Key Strength | Paper |
|-----------|-------------|-------|
| `'tracktrack'` | Iterative matching with track-aware NMS and appearance-based association; CMC on by default (SOTA) | CVPR 2025 |
| `'oc-sort'` | Observation-centric re-update + virtual trajectory; optional ReID embedding and CMC; boundary-based ID recovery | CVPR 2023 |
| `'bytetrack'` | Simple, robust; handles low-confidence detections via dual-threshold cascade | ECCV 2022 |
| `'sort'` | Pure IoU baseline; minimal overhead | ICIP 2016 |

`tracktrack` gives the highest accuracy with appearance-based association and
CMC on by default. `oc-sort` is a good alternative when you also need ReID
embedding or boundary-based ID recovery. `bytetrack` is a familiar choice if
you are coming from other frameworks, with only two tunable parameters. `sort`
is the lightest option when ID stability is less important.

The re-ID models in the model zoo (OSNet x1_0, SBS50) are trained on people only
(Market-1501). They return an embedding for any crop, but for other classes, such as
vehicles, those embeddings do not reliably tell objects apart, so with these models
appearance-based association and ID recovery are dependable for people only. To track other
classes by appearance, use a re-ID model trained on those classes.

### Tracking with Pose and Segmentation

The tracker also works after `op.ax_pose()` and `op.ax_segmentation()`.
`TrackedObject.tracked` holds the corresponding pose or segmentation object:

```python
pose_pipeline = op.seq(
    ...,
    op.ax_pose(class_id_type=op.CocoClasses),
    op.tracker(algo='tracktrack'),  # TrackedObject.tracked is a PoseObject
)
```

For the full parameter reference, see
[Tracker](api/axelera.runtime.op.tracker.md).

---

## Model Formats

`op.load()` takes either a compiled model (`.axm`), around which you build the
pipeline as on this page, or a saved pipeline package (`.axe`), which is ready
to call. `pipeline.save_axe('name.axe')` writes one. See
[Model Formats](model-formats.md) for what each holds and what an `.axe`
cannot carry.

### Loading options

`op.load()` takes five keyword options:

- `name`: the operator's name in the pipeline. It prefixes the profiler rows of
  the model's steps (`detector/AxRuntimeModel`). The default is the file name
  without its extension (`yolov8n-coco`).
- `core_allocation`: how many AIPU cores this model gets. `None` (default)
  shares the cores equally with the other models on the same scheduler; an int
  assigns that many cores; a percentage string such as `'50%'` takes that share
  of the cores left after absolute allocations, so it scales with the hardware.
  A model compiled to run on N cores at once counts in whole spans of N: an int
  must be a multiple of N, and a share is rounded down to one.
- `using_preamble`: a `Preamble` for the model's preamble, the host graph in front
  of the network: a kernel to run in its place, or the onnxruntime settings of
  that graph. See [Preambles](preamble.md).
- `using_postamble`: a `Postamble` for the model's postamble. Naming a kernel,
  `Postamble(fused_kernel='UltralyticsYoloPostamble', num_classes=80)`, runs a
  native kernel in place of the onnxruntime tail. With no kernel,
  `Postamble(session_options={'intra_op_num_threads': 4})` keeps the onnxruntime
  tail and configures its session. See [Postambles](postamble.md) and
  [Configure the onnxruntime tail](postamble.md#configure-the-onnxruntime-tail).
- `device_config`: board settings the cores running this model must hold, for
  example `DeviceConfig({'110m': BoardConfig(mvm_limitation=57)})`. See
  [`device_config`](api/axelera.runtime.device_config.md).

`core_allocation`, `using_preamble`, `using_postamble` and `device_config` apply
to an `.axm`. An `.axe` records the options each of its models was loaded with
and applies them again, and `op.load()` refuses any of the four for one.

```python
from axelera.runtime import op

detector = op.load('yolov8n-coco.axm', core_allocation='75%')
classifier = op.load('resnet50-imagenet.axm', core_allocation='25%')
```

A standalone ONNX model runs through `op.onnx_model(path, provider=None,
session_options=None, name='')`. `session_options` takes onnxruntime's own
`SessionOptions` attribute names, for example `{'intra_op_num_threads': 4}`, and
every caller of the operator shares its one session. See
[Inference](api/axelera.runtime.op.inference.md).

`op.load()` reads the host-side steps of an `.axm` from the execution plan the
compiler writes into it; [Model Formats](model-formats.md#the-execution-plan)
explains what that means for a model built with each compiler.

---

## Running a Pipeline

### Input Formats

The primary input format is a **numpy array** (H, W, C), dtype uint8. Torch tensors
and PIL Images are also accepted and converted automatically.

```python
import numpy as np
import cv2

# From file
image = cv2.imread('image.jpg')   # BGR, HxWx3, uint8

# From camera
ret, image = cap.read()           # BGR by default with OpenCV
```

#### The `Image` type

`rt.Image` (`axelera.runtime.Image`) is the runtime's own image type. Unlike a bare
numpy array, it carries its **color format** as metadata, so downstream operators know
whether pixels are RGB, BGR, I420, etc. without being told. `cv.create_source` yields
`Image` frames, and `op.color_convert` *returns* an `Image` so the rest of the pipeline
can track the format.

```python
import axelera.runtime as rt

# Wrap an array, declaring its format (so no fallback/auto-detect is needed)
img = rt.Image.from_array(cv2.imread('photo.jpg'), 'BGR')
img.color_format        # ColorFormat.BGR
img.shape               # (H, W, 3)
img.to_numpy()          # back to an ndarray (zero-copy where possible)
img.convert('RGB')      # -> new Image in RGB
```

`Image.from_any(x, fallback_color_format=...)` accepts an ndarray, torch tensor, PIL
image, or existing `Image`; the `fallback_color_format` is consulted only for formatless
inputs (numpy/torch). A format-carrying input (`Image`/PIL) always wins. Passing a plain
array straight to a pipeline works too (operators wrap it internally), but supplying an
`Image` (or an explicit `src=` on `op.color_convert`) avoids format guesswork.

### Streaming Over Video and Image Folders

Calling the pipeline directly (above) handles a single frame. To run a pipeline
over every frame of a **video file**, a **folder of images**, or a live **USB or
RTSP camera**, use `pipeline.stream`. It reads frames from the source, runs the
pipeline on each, and yields `(image, result)` pairs in source order:

```python
from axelera.runtime import op

pipeline = op.seq(
    op.color_convert('rgb', src='bgr'),
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)

# The source may be:
#   'clip.mp4'        a video file
#   'frames/'         a directory of images
#   '/dev/video0'     a USB camera
#   'rtsp://host/...' an RTSP/RTP/RTMP/SRT stream URL
#   or a generator that returns Image objects
for image, detections in pipeline.stream('rtsp://camera.local/stream'):
    for det in detections:
        print(f"{det.class_id.name}: {det.score:.0%} at {det.bbox}")
```

Results are yielded in source order, and many frames may be in flight at once:
`max_in_flight` bounds how many (default four per AIPU core; `1` runs inline,
which helps when debugging). A finished result does not wait for that window to
fill: on a source slower than the pipeline, such as a live camera, it is yielded
at most about one source frame after it completes. Frame context is managed
automatically, just as when you call the pipeline directly.

Two more `stream` arguments serve a low-latency display: `split_at` names an
operator before the first `op.load` at which to split the pipeline, and
`frame_callback(frame)` receives each frame as that prefix finishes, before
inference is submitted. The callback runs in the frame's critical path, so keep
it light. `multipipeline_decoded_tee.py`, `barrel_correct_yolo.py` and
`perspective_yolo.py` in the [examples](../../../examples/pipeline_builder/README.md)
show the pattern.

A camera or RTSP stream is **unbounded**: `pipeline.stream` keeps yielding frames
until the stream ends or you break out of the loop. Live sources stay real-time by
dropping frames when the consumer falls behind, whereas a file blocks so no frame
is skipped. Break out of the loop at any time to stop reading the source early.

### Video Sources (`cv.create_source`)

`pipeline.stream` accepts a path directly, but when you want the frames themselves,
plus metadata like frame rate and frame count, open the source explicitly with
`cv.create_source`. It returns a `VideoSource`: an iterable of `Image` frames that also
works as a context manager.

```python
from axelera.runtime import cv

with cv.create_source('clip.mp4') as source:
    print(source.fps, source.frame_count)   # metadata available up front
    for image in source:                     # each frame is an rt.Image
        result = pipeline(image)
```

Key arguments:

- `backend`: `"ffmpeg"` (default) or `"opencv"`. FFmpeg gives the widest format support;
  OpenCV is the fallback.
- `buffer_size`: decode queue depth. Defaults to 30 for a file, where a deep queue is
  read-ahead and costs only memory, and 2 for a live source, where it is a latency floor:
  a consumer that falls behind a camera trails it by the whole depth for the rest of the run.
- `live_source`: override the file-vs-live classification. RTSP/RTP/RTMP/SRT/UDP/MJPEG URIs
  and `/dev/video*` are auto-detected as live: on a full queue the arriving frame evicts the
  stale ones, so the consumer stays current and loses frames instead of accumulating lag.
  Everything else blocks the decoder to deliver every frame. Pass `live_source=True` for HTTP
  live streams (HLS), or `False` to force blocking. On a live-classified URI that block is
  capped at one second per frame: a camera cannot be asked to slow down, so the cap keeps the
  reader alive rather than preventing loss: a sustained stall still drops, just in counted
  frames rather than silently in the socket buffer.
- `source.dropped`: frames the consumer never saw, and the only way to tell a drop from slow
  inference (both show up downstream as nothing but a lower frame rate). `source.may_drop`
  says up front whether loss is possible at all; it is false only for a plain file, and
  `is_live` does not answer this, since forcing either policy against the classification also
  drops.
- `event_callback(code, message)`: decoder events/errors (FFmpeg backend only). A code of
  `FFmpegVideoDecoder.FRAME_FAILED` means a frame could not be processed and the stream ended
  there. Iterating the source then raises `RuntimeError` after the last good frame, so a
  cut-off video, or one whose VA-API downloads keep failing, does not look complete. That
  includes `pipeline.stream(source)`.

A `VideoSource` can be handed straight to `pipeline.stream(source)` to get pipelined
`(image, result)` pairs instead of iterating frames yourself.

### Batching (`pipeline.batch`)

To submit several inputs at once, letting the scheduler fill the AIPU more fully than
one-at-a-time calls, collect frames and pass them to `pipeline.batch`. It returns a list
of results in input order. Call `pipeline.optimized()` first so the preprocess/postprocess
ops are fused for the batched path.

```python
pipeline = pipeline.optimized()

queued = [img1, img2, img3, img4]
for img, result in zip(queued, pipeline.batch(queued)):
    ...
```

An operator can also call `.batch()` while a pipeline runs, inside `stream()` or an outer
`batch()`, for example to classify all of one frame's detections at once; see
[Classifying a frame's detections in one batch](../../tutorials/pipeline-builder/cascade-tutorial.md#classifying-a-frames-detections-in-one-batch).

`pipeline.batch` and `pipeline.stream` run on the current scheduler, which by default
uses every device. To target specific devices, or to give a thread its own scheduler,
wrap the run in `scheduler.create(devices=...)`; see
[`scheduler`](api/axelera.runtime.scheduler.md).

### Choosing `stream()` or `batch()`

| | `pipeline.stream(source)` | `pipeline.batch(items)` |
|---|---|---|
| Use for | frames that arrive over time: a video, a camera, a generator | a set of inputs you already hold |
| Returns | a generator of `(input, result)` pairs, in source order | a list of results, in input order |
| Concurrency | at most `max_in_flight` frames in flight | spread over as many cores as is worthwhile for this many inputs |
| When results arrive | a finished frame is yielded at the next source frame, without waiting for the window to refill | all at once, when every item is done |

The two nest. An operator running inside `stream()` or an outer `batch()` can call
`.batch()` itself, for example to classify all of a frame's detections at once (see
[Classifying a frame's detections in one batch](../../tutorials/pipeline-builder/cascade-tutorial.md#classifying-a-frames-detections-in-one-batch)).
The worker running that frame runs the items itself, and workers that are idle at the
time take some of them, so the call never waits behind other frames and cannot
deadlock. It uses the cores the running pipeline already has rather than planning its
own. When every worker is busy with a frame, the calling worker runs all its items, so
nesting shortens a frame's latency only when the source leaves workers idle.

A model keeps its share of the cores until its pipeline is closed, so close a pipeline
you are done with, or run it in a `with` block, before running a second model in the
same process; otherwise the second runs on its own share, not on all the cores:

```python
with detector_pipeline:
    detections = detector_pipeline.batch(images)
results = other_pipeline.batch(images)  # all the cores
```

Closing walks the pipeline's operators and every attribute of each, through lists,
tuples, sets and dicts, so a stage a custom operator keeps for itself is released with
the pipeline. So is a pipeline handed to one, until it next runs. The walk cannot reach:

- a stage held only in a closure, a global or a module-level cache, or by an object that
  is not an operator
- a stage built inside `__call__` and not kept
- a stage built after the close

Keep such a stage on an attribute of the operator, or close it yourself.

### Running a model on some frames (`op.inference_rate`)

`op.inference_rate(pipeline=..., every=N)` runs its pipeline on one frame in `N`
and returns the most recent result on the frames in between. Every frame still
gets a result to draw, so the video plays at the source's rate while the model
runs less often:

```python
from axelera.runtime import cv, op

detections = op.seq(
    op.color_convert('RGB'),
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)
gate = op.inference_rate(pipeline=detections, every=6)

for img in cv.create_source('traffic.mp4'):
    objects = gate(img)  # boxes at most 6 frames old
print(f'inferred on {gate.inferred} frames, held {gate.held}')
```

Pass `target_fps=F` instead of `every` to run the pipeline at most `F` times a
second, for a source whose frame rate varies; passing both raises `ValueError`.
`inferred` and `held` count the two outcomes. To run two models at two rates off
one source, give each its own gate inside an `op.par`.

A gate decides per frame in source order, so it drives one stream from one
thread. Under `pipeline.stream()` use `max_in_flight=1`, or give each stream its
own gate; a second caller raises rather than returning a result from the wrong
frame. `.optimized()` optimizes the pipeline inside the gate. The complete demo is
[`detection_inference_rate.py`](../../../examples/pipeline_builder/detection_inference_rate.py).

### Cores held elsewhere, and cores that stop answering

A scheduler runs on the cores another process leaves free, and bounds each device call:
a call that does not complete within `device_timeout` (10 seconds by default) fails its
frame and drops its core, and `stream()` goes on over the cores that still answer. See
[Running Pipelines](running-pipelines.md#cores-held-elsewhere-and-cores-that-stop-answering).

### Color Handling

Models are typically trained on **RGB** images, but OpenCV reads **BGR**. There are
two approaches:

**Convert before the pipeline** (explicit):

```python
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
detections = pipeline(image_rgb)
```

**Add color conversion inside the pipeline** (self-contained):

```python
pipeline = op.seq(
    op.color_convert('rgb', src='bgr'),  # first operator converts color
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    ...
)
detections = pipeline(image)  # pass BGR directly
```

Note the color convert here takes a src color, this is only used when the given
image does not have color format embedded e.g., numpy or torch tensor.  rt.Image or
pillow images both have an embedded color format, and in those cases the src color
is ignored.

### Output Types

Result wrappers (`op.ax_detection`, `op.ax_pose`, etc.) are **optional**. They convert
raw numpy arrays into typed Python objects (`DetectedObject`, `PoseObject`, etc.).

**Without wrappers**, you get raw `np.ndarray` directly, which is perfectly fine
for custom processing or when you want full control:

```python
pipeline_raw = op.seq(
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),
    # no ax_detection: returns np.ndarray (N, 6)
)
raw = pipeline_raw(image)  # np.ndarray: [x0, y0, x1, y1, score, class_id], boxes normalized [0,1]
```

**With wrappers**, you get typed objects with named attributes (`det.bbox`,
`det.score`, `det.class_id`). Use wrappers when you want:
- **Cascade pipelines**: `op.for_each` + `op.crop_roi` read the `.bbox` attribute from typed objects
- **Built-in rendering**: typed objects have a `.draw()` method for visualization
- **Cleaner code**: `det.class_id.name` instead of `int(row[5])`

```python
detections = pipeline(image)   # list[DetectedObject]
for det in detections:
    print(det.class_id, det.score, det.bbox)
```

For step-by-step use, `frame_context` tracks the original image for coordinate mapping:

```python
with op.frame_context(image) as fc:
    ...
    # fc.input is the original image
    # fc.saved contains letterbox metadata
```

---

## Supported Models

Decoders and result wrappers cover these model families:

- **YOLO object detection**: YOLOv5, YOLOv7, YOLOX, YOLOv8, YOLOv9, YOLOv10, YOLO11,
  YOLO26 (`op.decode_detections`)
- **YOLO pose estimation**: YOLOv8-pose, YOLO11-pose (`op.decode_pose`)
- **YOLO instance segmentation**: YOLOv8-seg, YOLO11-seg (`op.decode_segmentation`)
- **Oriented bounding boxes**: YOLOv8-obb, YOLO11-obb (`op.decode_obb`)
- **Other detectors and segmenters**: SSD (`op.decode_ssd`), RetinaFace
  (`op.decode_retina_face`), YOLACT (`op.decode_yolact`), semantic segmentation
  (`op.argmax(axis=1)` over the logits; a model that argmaxes in its own graph needs no step)
- **Classifiers**: any model with softmax output (ImageNet-style)
- **Dense and embedding outputs**: depth maps (`op.ax_depth_map`), embeddings
  (`op.ax_embedding`), and text reading such as LPRNet plates (`op.ctc_decode`)

See [Postprocess](api/axelera.runtime.op.postprocess.md) and
[Results](api/axelera.runtime.op.results.md) for each operator's parameters.

---

## Custom Operators

You can create custom operators by subclassing `op.Operator` and implementing `__call__`:

```python
from axelera.runtime import op
import numpy as np

class ScaleScores(op.Operator):
    """Scale all detection scores by a constant factor."""
    factor: float = 1.0

    def __call__(self, detections: np.ndarray) -> np.ndarray:
        result = detections.copy()
        result[:, 4] *= self.factor  # column 4 is score
        return result

# Use in a pipeline
pipeline = op.seq(
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    ScaleScores(factor=0.9),   # custom operator
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)
```

Custom operators work with typed result objects too. This example logs
detection counts and passes them through:

```python
class LogDetections(op.Operator):
    """Print how many detections were found."""
    label: str = ''

    def __call__(self, detections: list) -> list:
        print(f"[{self.label}] {len(detections)} detections")
        return detections

pipeline = op.seq(
    ...,
    op.ax_detection(class_id_type=op.CocoClasses),
    LogDetections(label='cam-0'),
)
```

Torch tensors are automatically converted to numpy before reaching `__call__`.

Custom operators are useful for business logic (zone counting, alerts),
drawing, debug logging, or domain-specific post-processing. Where a built-in
operator exists (e.g., `op.filter()` for class/score/bbox filtering), prefer it:
built-in operators can be fused by `.optimized()`, while a custom operator is
opaque to the optimizer and stops a fusion across it
(see [Postprocess](api/axelera.runtime.op.postprocess.md#filter) and
[Pipeline Optimization](optimization.md#where-fusion-stops)).

Defining the class registers it under its full address
(`my_app.steps:LogDetections`), so any name is yours to use: it cannot clash with
a built-in operator or with another module's, and defining it again, as running a
notebook cell twice does, replaces it. A custom operator is saved into an `.axe`
file like any other, and the process that loads the file must import the module
that defines it before calling `op.load()`; see
[Model Formats](model-formats.md#limitations).

---

## Combinators Quick Reference

| Combinator | Signature | What it does | When to use |
|-----------|-----------|-------------|-------------|
| `op.seq(a, b, c)` | `x -> a(x) -> b(...) -> c(...)` | Execute in order, pipe output to next | Building any pipeline |
| `op.par(a, b)` | `x -> (a(x), b(x))` | Run multiple ops on same input | Processing tuple elements separately |
| `op.for_each(name, ops...)` | `[x1, x2] -> NamedTuple(input, name)` | Apply ops to each list element | Cascade: second-stage model on each detection |
| `op.pack()` | `a, b -> (a, b)` | Collect positional args into tuple | After unnamed par, before itemgetter |
| `op.unpack()` | `(a, b) -> a, b` | Mark tuple for arg unpacking | When operator returns tuple but next expects separate args |
| `op.itemgetter(i)` | `(a, b) -> a` (if i=0) | Extract element from tuple | Selecting from decode output or par results |
| `op.identity()` | `x -> x` | Pass through unchanged | Placeholder in par branches |
| `op.inference_rate(pipeline=p, every=N)` | `x -> p(x)` on one frame in N, the last result otherwise | Run a pipeline on some frames only | A model slower than the video, or one of several streams |
| `op.tiled(ops..., size=S)` | `image -> merged results` | Run ops over a grid of crops and merge the results | Small objects in a large frame |
| `op.observer(fn)` | `x -> x`, calling `fn(x)` | Run a side effect, pass the input through | Logging or saving intermediate values |

**Key rule:** Unnamed `par` automatically unpacks its result. Named `par` (all operators have names) returns a NamedTuple that is NOT unpacked.
