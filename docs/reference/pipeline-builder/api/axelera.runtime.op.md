---
title: "axelera.runtime.op"
---
# `axelera.runtime.op`


Operators and helpers for building inference pipelines, in one namespace.

Every operator is reachable from here in two spellings that name the same class,
`op.letterbox` and `op.Letterbox`:

    from axelera.runtime import op

    pipeline = op.seq(op.letterbox(640, 640), op.to_tensor(), op.load('yolov8n-coco.axm'))

The operators are documented on the page of the module that defines them
(transforms, postprocess, combinators and the others). This page lists the helpers
that no operator module defines: the `operator` decorator for custom operators, the
frame context, the class-label enums, and the enums that operators take as parameters.

## Summary

| Name | Description |
|------|-------------|
| [operator](#operator) | Turn a function into an operator class. |
| [frame_context](#frame_context) | Make a frame context active for the code inside the `with` block. |
| [get_frame_context](#get_frame_context) | Return the active frame context. |
| [FrameContext](#framecontext) | What the operators of one frame share: its input, its stream, and its geometry. |
| [load_classes](#load_classes) | Load class labels from a file into an enum, for a result operator's `class_id_type`. |
| [CocoClasses](#cococlasses) | The 80 COCO object classes, numbered 0 to 79 as a COCO-trained model numbers them. |
| [ImagenetClasses](#imagenetclasses) | The 1000 ImageNet classes, numbered 0 to 999 as an ImageNet classifier numbers them. |
| [DotaClasses](#dotaclasses) | The 15 DOTA aerial-image classes, numbered 0 to 14, for an oriented-box model. |
| [FaceClasses](#faceclasses) | The one class of a face detector, `face` (0). |
| [InterpolationMode](#interpolationmode) | Image interpolation modes, as a resize operator's `interpolation` takes them. |
| [TensorLayout](#tensorlayout) | Per-image tensor layout (3D, no batch dim). |

---

### operator

```python
operator(func, serialize: bool = True) -> Operator
```

Turn a function into an operator class.

The decorated name is an Operator subclass. Build an instance by calling it with
keyword arguments, then use the instance as a pipeline step: each call runs the
function on the step's inputs, with those keyword arguments. They are the
operator's parameters, so `save_axe` writes them and a load passes them back.

**Args:**

- **func**: The function. Its positional parameters take the step's inputs.
- **serialize**: False registers no type for the operator, so saving a pipeline that holds it raises ValueError. Use it for an operator that only a test builds. An operator made from a lambda is never saved.

**Examples:**

```python
@op.operator
def scale(x, *, factor=1.0):
    return x * factor

pipeline = op.seq(op.to_tensor(), scale(factor=0.5))
```

---

### frame_context

```python
frame_context(*args)
```

Make a frame context active for the code inside the `with` block.

Operators that map coordinates back to the input image, such as
`op.to_image_space` and `op.crop_roi`, read the context of the frame they run
on. A pipeline makes one for each frame it is called on, so you need this only to
call such operators one at a time, outside a pipeline.

If a frame context is already active, the block gets that one and `args` are
ignored. Otherwise the block gets a new one, which ends with the block.

**Args:**

- ***args**: The frame's input image. With exactly one argument, it becomes the new context's `input`.

**Examples:**

```python
with op.frame_context(image):
    x = op.letterbox(640, 640)(image)
    x = op.to_tensor()(x)
    x = op.load('yolov8n-coco.axm')(x)
    x = op.decode_detections(algo='yolov8', num_classes=80)(x)
    x = op.nms()(x)
    detections = op.to_image_space()(x)
```

---

### get_frame_context

```python
get_frame_context() -> FrameContext
```

Return the active frame context.

A custom operator calls this to read the frame it runs on, for example its
`input` or `stream_id`.

**Raises:**

- **TypeError**: No frame context is active: the caller runs outside a pipeline and outside a `frame_context` block.

---

### FrameContext

What the operators of one frame share: its input, its stream, and its geometry.

Preprocess operators record how they moved the pixels (a resize, a letterbox),
and postprocess operators read those records to map model coordinates back to
the input image. `get_frame_context()` returns the active one, and
`frame_context()` makes one active.

**Constructor:**

```python
__init__(stream_id: int = 0, frame_name: str = '', input: Any = None, coordinate_transforms: list[CoordinateTransform] = field(default_factory=list), saved: dict[str, Any] = field(default_factory=dict))
```

**Methods:**

#### map_coord

```python
map_coord(coord: Coord2D) -> Coord2D
```

Convert a coordinate in the range [0..1] to a pixel coordinate in the input image.

#### map_coord_normalized

```python
map_coord_normalized(coord: Coord2D) -> Coord2D
```

Convert a coordinate in [0..1] model space to [0..1] original image space.

Like map_coord but skips the final _Unscale, returning normalized coords
instead of pixel coords.

#### model_geometry

```python
model_geometry() -> dict | None
```

Return this stage's resize or letterbox record, whichever was written last.

The model sees the pixels of the last preprocess, so a resize followed by a
letterbox is described by the letterbox. `save` keeps the records in the
order they were written.

#### map_model_pixel_normalized

```python
map_model_pixel_normalized(coord: Coord2D) -> Coord2D
```

Convert a MODEL_PIXEL coordinate of this stage to [0..1] original image space.

#### save

```python
save(name: str, value: Any)
```

Save a value in the frame context under the given name.

#### map_bbox

```python
map_bbox(bbox: tuple[float, float, float, float], from_format: CoordFormat | None = None, from_space: CoordSpace | None = None) -> tuple[int, int, int, int]
```

Convert raw tensor bbox to IMAGE_PIXEL in original image.

This is the raw tensor equivalent of DetectedObject.to_pixel_coords().
It reads decoder_output info from context if format/space not specified.

**Args:**

- **bbox**: Raw bounding box coordinates (x0, y0, x1, y1) or other format.
- **from_format**: Coordinate format (XYXY, XYWH, LTWH). If None, reads from decoder_output.
- **from_space**: Coordinate space (NORMALIZED, MODEL_PIXEL). If None, reads from decoder_output.

**Returns:** `tuple[int, int, int, int]`: Tuple of (x0, y0, x1, y1) in IMAGE_PIXEL coordinates.

**Examples:**

```python
# With decoder info saved (automatic)
x0, y0, x1, y1 = fc.map_bbox(det_tensor[0:4])

# With explicit format/space
x0, y0, x1, y1 = fc.map_bbox(
    (320, 240, 480, 360),
    from_format=CoordFormat.XYXY,
    from_space=CoordSpace.MODEL_PIXEL
)
```

---

### load_classes

```python
load_classes(path: str | Path, name: str = 'CustomClasses')
```

Load class labels from a file into an enum, for a result operator's `class_id_type`.

A `.yaml` or `.yml` file lists the labels under a `names` key, as a list or
as a mapping from class id to label, read in id order. Any other file has one
label per line, and empty lines are skipped. The members are numbered from 0 in
that order and named after their labels, lower case, with each run of characters
that cannot appear in a Python name made one `_`. A label such as `'motorbike, moped'`
also makes `moped` another name for the same member.

**Args:**

- **path**: The labels file. A path that is not a file gives an enum with no members.
- **name**: The name of the enum class.

**Returns:** An integer enum class with one member per label.

**Examples:**

```python
MyClasses = op.load_classes('my_labels.txt')
op.ax_detection(class_id_type=MyClasses)
```

---

### CocoClasses

The 80 COCO object classes, numbered 0 to 79 as a COCO-trained model numbers them.

Pass it as `class_id_type` to a result operator such as `op.ax_detection` to
get each result's `class_id` as a member (`CocoClasses.person`) instead of an int.

**Members:**

- `person` = `0`
- `bicycle` = `1`
- `car` = `2`
- `motorcycle` = `3`
- `airplane` = `4`
- `bus` = `5`

80 members in all; the last is `toothbrush` = `79`.

---

### ImagenetClasses

The 1000 ImageNet classes, numbered 0 to 999 as an ImageNet classifier numbers them.

Pass it as `class_id_type` to `op.ax_classification`.

**Members:**

- `tench` = `0`
- `goldfish` = `1`
- `great_white_shark` = `2`
- `tiger_shark` = `3`
- `hammerhead` = `4`
- `electric_ray` = `5`

1000 members in all; the last is `toilet_tissue` = `999`.

---

### DotaClasses

The 15 DOTA aerial-image classes, numbered 0 to 14, for an oriented-box model.

Pass it as `class_id_type` to a result operator such as `op.ax_obb`.

**Members:**

- `plane` = `0`
- `ship` = `1`
- `storage_tank` = `2`
- `baseball_diamond` = `3`
- `tennis_court` = `4`
- `basketball_court` = `5`

15 members in all; the last is `swimming_pool` = `14`.

---

### FaceClasses

The one class of a face detector, `face` (0).

**Members:**

- `face` = `0`

---

### InterpolationMode

Image interpolation modes, as a resize operator's `interpolation` takes them.

An operator takes a member or its name as a string (`'bilinear'`).

**Members:**

- `nearest`
- `bilinear`
- `bicubic`
- `lanczos`
- `pillow_bilinear`

---

### TensorLayout

Per-image tensor layout (3D, no batch dim).

**Members:**

- `CHW`
- `HWC`
