---
title: "Tiling Large Frames"
---
# Tiling Large Frames

A detector with a 640 x 640 input sees a 4K frame downscaled 6 times, and an 8K frame
12 times, so a person 200 pixels tall reaches the model at about 17 pixels and is
missed. `op.tiled` runs the same pipeline over overlapping crops of the frame at
source resolution, then merges what each crop found into one list in frame
coordinates.

Use it when the objects you need are small compared with the frame. It costs one
inference per tile, so a frame the model already sees well does not need it.

**Before you start:** work through the [Quickstart](quickstart.md), then fetch the
compiled models the demos use:

```bash
python examples/pipeline_builder/download_axm.py
```

They land in `~/.cache/axelera/runtime2/`, which is what `MODEL_DIR` points at below.

## Tile a detector

Write the detector as you would for one image, then wrap it in `op.tiled`:

```python
from pathlib import Path

import cv2
import axelera.runtime as rt
from axelera.runtime import op

MODEL_DIR = str(Path.home() / ".cache" / "axelera" / "runtime2")

detector = op.seq(
    op.color_convert("RGB"),
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load(f"{MODEL_DIR}/yolov8n-coco.axm"),
    op.decode_detections(algo="yolov8", num_classes=80, confidence_threshold=0.25),
    op.nms(iou_threshold=0.45, max_boxes=300),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)
pipeline = op.tiled(detector, size=640, overlap=0.1)

image = rt.Image.from_array(cv2.imread("street_4k.jpg"), "BGR")
print(len(detector(image)), "objects without tiling")
print(len(pipeline(image)), "objects with tiling")

for det in pipeline(image):
    x0, y0, x1, y1 = det.bbox.to_pixels(image.width, image.height)
```

The result is a plain list of `DetectedObject`, the same type the detector returns on
its own, and each `bbox` is normalized to the whole frame. On a 3392 x 1920 mosaic of
16 street scenes, this detector found 30 objects on its own and 264 tiled.

Every frame from `cv.create_source` or `stream()` already carries its color format.
A bare NumPy array carries none, so give it one, as `rt.Image.from_array` does here,
or name it with `src=` on the `color_convert` inside the block.

Put the whole preprocess inside the block, `color_convert` included. Each tile then
gets its own letterbox at full detail, and `.optimized()` can fuse it per tile.
A step placed before the block runs once on the host over the whole frame.

Runnable: `examples/pipeline_builder/tiled_detection.py`.

## Choose the tile size

`size` is the crop size in source pixels, not the model input size. An int gives a
square tile; `(width, height)` gives a rectangle. `overlap` is the fraction of `size`
that neighbouring tiles share, in `[0, 1)`. It is a floor: the grid spreads its
leftover coverage over the gaps, so the real overlap is usually larger.

By default the block also runs the whole frame as one extra tile, first in the list.
That tile catches objects larger than one cell. Turn it off with
`include_full_frame=False`. An input no larger than `size` gives a single tile and no
extra one, so the same block also works on a small frame or a small crop.

Larger tiles mean fewer inferences per frame but more downscaling inside each one:

| Frame | `size`, `overlap=0.1` | Grid | Inferences per frame |
|---|---|---|---|
| 1920 x 1080 | 640 | 4 x 2 | 9 |
| 3840 x 2160 | 640 | 7 x 4 | 29 |
| 7680 x 4320 | 1920 | 5 x 3 | 16 |
| 7680 x 4320 | 640 | 14 x 8 | 113 |

To see the grid for your own frames before you run a model, call `op.tiles`. It
returns the tiles and crops nothing:

```python
tiles = op.tiles(size=640, overlap=0.1)(image)
print(len(tiles), tiles[0])  # tiles[0] is the whole-frame tile, is_full_frame=True
```

Each `Tile` has a `bbox` normalized to the frame, its `row` and `col` in the grid,
and `is_full_frame`.

## Choose how duplicates merge

An object near a tile edge is seen by more than one tile. `merge` decides what
happens to those copies:

| `merge` | What it does |
|---|---|
| `'suppress'` (default) | Drops the lower-scoring of two same-class boxes from different tiles that overlap more than `iou_threshold` (default 0.45). It cannot remove an object that is really there. |
| `'none'` | Returns every tile's results, concatenated. |
| `'adjacent'` | Experimental. Also rejoins the pieces of an object a tile edge cut in two, and drops a piece that a neighbouring tile saw whole, then suppresses. |

Under `'suppress'` an object longer than the overlap that no tile saw whole comes back
in pieces. `'adjacent'` rejoins them, but it matches by geometry, so it can join
distinct objects in strongly repetitive scenes, such as a car park seen from above.
Measure it on your own content before you turn it on.

Suppression inside one tile is the body's job, which is why the detector keeps its
own `op.nms`. The whole-frame tile counts as a tile too: in a dense crowd its box for
one person can suppress a neighbour that a grid tile kept. Raise `iou_threshold` or
set `include_full_frame=False` if that happens.

## What goes after the block

The block refuses an operator whose meaning changes when it runs per tile, and raises
a `ValueError` that names it when you build the pipeline:

| Refused inside the block | Why |
|---|---|
| `op.tracker` | Track ids would be unique only within one tile. |
| `op.for_each` | A detection cut by a tile edge is still two detections, so the second stage would run twice. |
| `op.top_k`, `op.sort_by(..., top=N)` | They would keep N per tile, not per frame. |
| `op.sort_by(by='area')`, `op.sort_by(by='center_distance')` | Inside a tile, boxes are normalized to the tile. |
| `op.filter(min_width=...)`, `op.filter(min_height=...)` | The size would be measured against the tile. |

`op.filter(class_ids=...)`, `op.filter(min_score=...)` and `op.sort_by(by='score')`
are accepted. Put the refused operators after the block, where they see one merged
list per frame in frame coordinates. A cascade, for example:

```python
classifier = op.seq(
    op.color_convert('RGB'),
    op.resize(size=256, half_pixel_centers=True),
    op.center_crop((224, 224)),
    op.to_tensor(),
    op.normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    op.load(f"{MODEL_DIR}/squeezenet1.0-imagenet.axm"),
    op.softmax(),
    op.ax_classification(class_id_type=op.ImagenetClasses),
    op.top_k(k=1),
)

pipeline = op.seq(
    op.tiled(detector, size=640, overlap=0.1),
    op.filter(class_ids=[op.CocoClasses.person], min_width=0.01),
    op.for_each("classes", op.crop_roi(property="bbox"), classifier),
)
result = pipeline(image)  # result.input: the people, result.classes: one top-1 each
```

If the second stage needs tiling as well, wrap it in `op.tiled` too. A crop smaller
than `size` gives one tile, so the nested block needs no size test.

Runnable: `examples/pipeline_builder/tiled_cascade.py`.

## What a block can tile

What the block merges depends on what the body returns:

| Task | Body ends in |
|---|---|
| Detection, pose | A result operator (`op.ax_detection()`, `op.ax_pose()`) or the decoder's rows |
| Oriented boxes | `op.ax_obb()` |
| Instance segmentation | `op.ax_segmentation()`; the mask coefficients mean nothing outside their own tile |
| Semantic segmentation, depth, classification | Not tiled: their results have no box to merge |

A body may stop at the rows `op.nms` returns and leave the result operator until after
the block. The block merges the rows, and objects are then built once for the
survivors rather than once per tile, which saves host time when there are many tiles:

```python
rows = op.seq(*detector.operators[:-1])  # the detector without op.ax_detection
pipeline = op.seq(
    op.tiled(rows, size=640, overlap=0.1),
    op.ax_detection(class_id_type=op.CocoClasses),
)
```

End a row body in `op.to_image_space()`. Rows still in model pixels are merged as if
they were normalized, with no error. A plain detection row has six columns; a wider
row, such as a pose row with keypoints, needs `point_columns=` to say which columns
hold point coordinates, or the block refuses it. Pass the decoder's own:

```python
pose = op.decode_pose(algo="yolov8", num_keypoints=17)
poser = op.seq(
    op.color_convert("RGB"),
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load(f"{MODEL_DIR}/yolov8npose-coco.axm"),
    pose,
    op.nms(iou_threshold=0.45, max_boxes=300),
    op.to_image_space(keypoint_cols=pose.point_columns),
)
pipeline = op.seq(
    op.tiled(poser, size=640, overlap=0.1, point_columns=pose.point_columns),
    op.ax_pose(),
)
```

`merge='adjacent'` is refused for rows with `point_columns`; end the body in
`op.ax_pose()` to use it.

Runnable: `examples/pipeline_builder/tiled_detection_raw.py`,
`examples/pipeline_builder/tiled_pose_raw.py` and
`examples/pipeline_builder/tiled_segmentation.py`.

## Speed

The tiles of one frame are independent inferences, so the block runs them as a batch
spread over the AIPU cores rather than one after another. That also holds inside
`stream()` and inside a cascade. `.optimized()` on a pipeline that holds a block fuses
the block's body, where it matters most because the body runs once per tile:

```python
pipeline = op.tiled(detector, size=640, overlap=0.1).optimized()
```

## See also

- [Tiling API reference](../../reference/pipeline-builder/api/axelera.runtime.op.tiling.md):
  every parameter of `op.tiled` and `op.tiles`.
- [Coordinate System Tutorial](coordinate-system-tutorial.md#the-one-exception-inside-a-tiled-block):
  how results move from tile coordinates into the frame.
- [Cascade Tutorial](cascade-tutorial.md): the second stage after the block.
