---
title: "axelera.runtime.op.types"
---
# `axelera.runtime.op.types`


Data types for the op package: BBox, DetectedObject, TrackedObject, Classification, etc.

## Summary

| Name | Description |
|------|-------------|
| [BBox](#bbox) | Bounding box in XYXY format (x0, y0, x1, y1). |
| [BoxedRow](#boxedrow) | A raw row the caller described, with the frame box it names. |
| [Classification](#classification) | A classification result with class ID and confidence score. |
| [CoordFormat](#coordformat) | Coordinate format for bounding boxes. |
| [CoordSpace](#coordspace) | Coordinate space for bounding box values. |
| [DepthMap](#depthmap) | A depth estimation result holding a 2D depth array. |
| [DetectedObject](#detectedobject) | A detected object with bounding box and classification. |
| [Keypoint](#keypoint) | A single keypoint with position and confidence. |
| [OrientedObject](#orientedobject) | An oriented (rotated) detected object with XYWHR bounding box. |
| [PoseObject](#poseobject) | A detected pose with keypoints. |
| [SegmentedObject](#segmentedobject) | An instance segmentation with mask. |
| [SemanticSegmentation](#semanticsegmentation) | A semantic segmentation result holding a 2D class-id map. |
| [TrackedObject](#trackedobject) | A tracked object with persistent track ID and lifecycle state. |
| [TrackedObjectState](#trackedobjectstate) | Lifecycle state of a tracked object across video frames. |

---

### BBox

Bounding box in XYXY format (x0, y0, x1, y1).

The internal storage is always XYXY. Use the format methods to get
coordinates in other formats without modifying the instance.

Coordinates are normalized [0,1] relative to the FRAME, at every cascade
depth: a result composes into the frame when it is built. There is one
coordinate system, so `area` and a size predicate mean the same thing
wherever the detection came from.

**Constructor:**

```python
__init__(x0: float, y0: float, x1: float, y1: float)
```

**Properties:**

- **`width`** (`float`)
- **`height`** (`float`)
- **`area`** (`float`)
- **`center_distance`** (`float`): Euclidean distance from the bbox center to the image center (0.5, 0.5).

**Methods:**

#### in_frame_of

```python
in_frame_of(parent: BBox) -> BBox
```

Map local normalized coordinates into the parent's coordinate space.

Pure arithmetic composition: `parent.x0 + self.x0 * parent.width`.
Pure arithmetic; the result is in the parent's coordinates.

#### point_in_frame

```python
point_in_frame(x: float, y: float) -> tuple[float, float]
```

Map a normalized point inside this box into the parent's space.

The point counterpart of `in_frame_of`, so the composition arithmetic
lives in one place: a keypoint and a box must move identically or a
skeleton drifts off its own detection.

#### to_pixels

```python
to_pixels(w: int, h: int) -> tuple[int, int, int, int]
```

Convert normalized [0,1] coordinates to clamped pixel values.

#### frame_pixels

```python
frame_pixels(w: int, h: int) -> tuple[int, int, int, int]
```

Frame-space pixel coordinates. Identical to `to_pixels`.

Kept because callers use the name. Coordinates are frame coordinates at
every depth now, so there is nothing left to distinguish.

#### xyxy

```python
xyxy() -> tuple[float, float, float, float]
```

Return bbox as (x0, y0, x1, y1) tuple.

#### xywh

```python
xywh() -> tuple[float, float, float, float]
```

Return bbox as (center_x, center_y, width, height) tuple.

#### ltwh

```python
ltwh() -> tuple[float, float, float, float]
```

Return bbox as (left, top, width, height) tuple.

#### classmethod from_xywh

```python
from_xywh(cx: float, cy: float, w: float, h: float) -> BBox
```

Create BBox from center-width-height format.

#### classmethod from_ltwh

```python
from_ltwh(left: float, top: float, w: float, h: float) -> BBox
```

Create BBox from left-top-width-height format.

---

### BoxedRow

A raw row the caller described, with the frame box it names.

Made by `op.to_boxes` from rows the caller keeps as numpy. `bbox` is in
frame coordinates like every result's, so `op.for_each` places what its
body builds the same way it does for a `DetectedObject`; `row` is the
caller's row itself, a view, with every column it had.

**Attributes:**

- **bbox** (`BBox | None`): Bounding box with normalized [0,1] frame coordinates.
- **row** (`np.ndarray | None`): The row the box was read from.

**Constructor:**

```python
__init__(bbox: BBox | None = None, row: np.ndarray | None = field(default=None, repr=False))
```

---

### Classification

A classification result with class ID and confidence score.

**Attributes:**

- **class_id** (`int`): Class identifier (int or enum like ImagenetClasses).
- **score** (`float`): Classification confidence score [0-1].

**Constructor:**

```python
__init__(class_id: int, score: float)
```

**Methods:**

#### draw_row

```python
draw_row(draw, line)
```

Draw this result as row `line` of a list of classifications.

Row 0 draws the labeled frame box, each other row only its label, `line` label
rows down. `display.draw_recursive` draws the classifications sharing a list
this way, best score first.

---

### CoordFormat

Coordinate format for bounding boxes.

XYXY: (x0, y0, x1, y1) - top-left and bottom-right corners (exclusive)
XYWH: (x_center, y_center, width, height) - center point with dimensions
LTWH: (left, top, width, height) - top-left corner with dimensions

**Members:**

- `XYXY` = `'xyxy'`
- `XYWH` = `'xywh'`
- `LTWH` = `'ltwh'`

---

### CoordSpace

Coordinate space for bounding box values.

**Normalized:** This is the standard storage format for all DetectedObject.bbox values.

MODEL_PIXEL: Pixel coordinates in model input space (e.g., 0-640 for 640x640 model).
    This is typically what decoders output before normalization.
IMAGE_PIXEL: Pixel coordinates in original image space.
    Produced by fc.map_bbox() for power-user raw-tensor workflows;
    pipeline operators output NORMALIZED instead.

**Members:**

- `NORMALIZED` = `'normalized'`
- `MODEL_PIXEL` = `'model_pixel'`
- `IMAGE_PIXEL` = `'image_pixel'`

---

### DepthMap

A depth estimation result holding a 2D depth array.

The depth array is stored at the resolution the pipeline delivers: the model's
output, or the frame after `op.warp_to_image_space`.
Measurement/evaluation accesses the raw array directly via `depth`.
Rendering (via `draw()`) handles normalization and resize to canvas
using the INFERNO colormap.

**Attributes:**

- **depth** (`np.ndarray`): 2D float32 array (H, W) of depth values.

**Constructor:**

```python
__init__(depth: np.ndarray = field(default_factory=lambda: np.empty(0)))
```

---

### DetectedObject

A detected object with bounding box and classification.

**Attributes:**

- **index** (`int`): Sequential index of this detection in the current frame.
- **class_id** (`int | enum.Enum | None`): Class identifier (int or enum like CocoClasses).
- **bbox** (`BBox | None`): Bounding box with normalized [0,1] frame coordinates, at every cascade depth. Use `bbox.to_pixels(w, h)` (or its alias `bbox.frame_pixels(w, h)`) for frame pixel coordinates.
- **score** (`float | None`): Detection confidence score [0-1].

**Constructor:**

```python
__init__(index: int = 0, class_id: int | enum.Enum | None = None, bbox: BBox | None = None, score: float | None = None)
```

---

### Keypoint

A single keypoint with position and confidence.

Coordinates are normalized [0,1] relative to the FRAME, at every cascade
depth. Use `frame_x(w)` and `frame_y(h)` for frame pixel coordinates.

**Attributes:**

- **x** (`float`): X coordinate, normalized [0,1]
- **y** (`float`): Y coordinate, normalized [0,1]
- **confidence** (`float`): Detection confidence [0,1]
- **name** (`str | None`): Optional keypoint name (e.g., 'nose', 'left_eye')

**Constructor:**

```python
__init__(x: float, y: float, confidence: float)
```

**Methods:**

#### frame_x

```python
frame_x(w: int) -> int
```

Frame-space pixel x. Coordinates are frame coordinates at every depth.

#### frame_y

```python
frame_y(h: int) -> int
```

Frame-space pixel y. Coordinates are frame coordinates at every depth.

---

### OrientedObject

An oriented (rotated) detected object with XYWHR bounding box.

Separate from DetectedObject because OBB geometry is fundamentally different:
center-format boxes with rotation angle, no xyxy corners. Downstream operators
that assume xyxy (crop_roi, tracker) cannot work with OBB.

Coordinates are normalized [0,1] relative to the FRAME, at every cascade
depth. Use `to_corners_pixels(w, h)` (or its alias `frame_corners(w, h)`)
for frame pixel corners.

**Attributes:**

- **index** (`int`): Sequential index of this detection in the current frame.
- **class_id** (`int | enum.Enum | None`): Class identifier (int or enum like DotaClasses).
- **cx** (`float`): Center x in NORMALIZED [0,1] coordinates.
- **cy** (`float`): Center y in NORMALIZED [0,1] coordinates.
- **w** (`float`): Width in NORMALIZED [0,1] coordinates.
- **h** (`float`): Height in NORMALIZED [0,1] coordinates.
- **angle** (`float`): Rotation angle in radians.
- **score** (`float | None`): Detection confidence score [0-1].

**Constructor:**

```python
__init__(index: int = 0, class_id: int | enum.Enum | None = None, cx: float = 0.0, cy: float = 0.0, w: float = 0.0, h: float = 0.0, angle: float = 0.0, score: float | None = None)
```

**Properties:**

- **`xywhr`** (`tuple[float, float, float, float, float]`): Return box as (cx, cy, w, h, angle) tuple.
- **`corners`** (`list[tuple[float, float]]`): Compute 4 corner points of the rotated rectangle in normalized coords.
- **`bbox`** (`BBox`): Axis-aligned bounding box (AABB) enclosing the rotated rectangle.

**Methods:**

#### to_corners_pixels

```python
to_corners_pixels(w: int, h: int) -> list[tuple[int, int]]
```

Pixel-space corners of the rotated rectangle, clamped to (w, h).

Rotation is applied in pixel coordinates so the rectangle stays a
true rectangle on non-square images. Rotating in normalized [0,1]
space first and then scaling anisotropically by (w, h) would shear
the box into a parallelogram.

#### frame_corners

```python
frame_corners(w: int, h: int) -> list[tuple[int, int]]
```

Frame-level pixel corners. Identical to `to_corners_pixels`.

The center and extent are composed into the frame when the object is
built, so there is no parent left to map through.

#### rebase

```python
rebase(frame: BBox) -> None
```

Compose the center and the extent into `frame`. The angle does not move.

`bbox` here is a derived hull with no setter, so the default cannot be
used and this writes the stored geometry instead, for the same reason
`TrackedObject` overrides it. The composition is the one `AxObb`
already applies when a parent is in scope, so a tile and a nested crop
move an oriented box identically.

The angle is untouched because `w` and `h` are normalized per axis but
read as pixel extents, as `to_corners_pixels` documents, and a tile is a
crop at source scale: the map into the frame is a translation in pixel
space, which leaves both the rectangle and its rotation alone.

---

### PoseObject

A detected pose with keypoints.

Supports variable keypoint counts for different pose formats
(COCO body 17, face 5/68, hand 21, etc.).

**Attributes:**

- **index** (`int`): Detection index within the frame
- **keypoints** (`list[Keypoint]`): List of keypoints with normalized [0,1] coordinates
- **bbox** (`BBox | None`): Bounding box with normalized [0,1] coordinates
- **score** (`float | None`): Confidence score [0,1]
- **class_id** (`int | enum.Enum | None`): Class identifier (optional, for multi-class pose)

**Constructor:**

```python
__init__(index: int = 0, keypoints: list[Keypoint] = field(default_factory=list), bbox: BBox | None = None, score: float | None = None, class_id: int | enum.Enum | None = None)
```

---

### SegmentedObject

An instance segmentation with mask.

**Attributes:**

- **index** (`int`): Detection index within the frame
- **class_id** (`int | enum.Enum | None`): Class identifier (int or enum)
- **mask** (`np.ndarray | None`): Binary mask (H, W) in prototype resolution
- **bbox** (`BBox | None`): Bounding box with normalized [0,1] coordinates
- **score** (`float | None`): Confidence score [0,1]

**Constructor:**

```python
__init__(index: int = 0, class_id: int | enum.Enum | None = None, mask: np.ndarray | None = None, bbox: BBox | None = None, score: float | None = None)
```

---

### SemanticSegmentation

A semantic segmentation result holding a 2D class-id map.

The class map is stored at the resolution the pipeline delivers: the model's
output, or the frame after `op.warp_to_image_space`.
Measurement/evaluation accesses the raw array directly via `class_map`.
Rendering (via `draw()`) delegates to the renderer's `class_map_mask`
primitive with the shared `plot_utils.colormap` palette.

**Attributes:**

- **class_map** (`np.ndarray`): 2D integer array (H, W) where each pixel is a class id.

**Constructor:**

```python
__init__(class_map: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.uint8)))
```

---

### TrackedObject

A tracked object with persistent track ID and lifecycle state.

**Attributes:**

- **track_id** (`int`): Unique identifier for this track, persistent across frames.
- **predicted_bbox** (`BBox`): Kalman-filtered predicted bounding box.
- **state** (`TrackedObjectState`): Current lifecycle state (new, tracked, lost, removed).
- **tracked** (`DetectedObject | None`): The DetectedObject this track is associated with.
- **latest_det_id** (`int`): Index into the CURRENT frame's detection list. - >= 0: Valid index, can be used to access detections[latest_det_id] - -1: No detection in current frame (lost/removed track) Note: This refers to the current frame only. For lost/removed tracks, this is -1 because there is no matching detection in this frame.
- **embedding** (`np.ndarray | None`): The track's running average of its re-ID embeddings, unit-norm (zero if re-ID gave a zero vector), as the tracker uses it for association. Steadier than a single detection's embedding, so suited to deciding whether a track id seen later is the same object. None unless the tracker is OC-SORT with a `reid` pipeline and `report_embedding=True`.
- **merged_from** (`tuple[int, ...]`): Track ids this track replaced in this frame, when OC-SORT ID recovery found they were the same object as this one: anything keyed by one of them now belongs to `track_id`. Each is reported once. A track renamed in the frame it is first returned replaces an id no TrackedObject has carried. Empty otherwise.

**Constructor:**

```python
__init__(track_id: int, predicted_bbox: BBox, state: TrackedObjectState, tracked: DetectedObject | None, latest_det_id: int = -1, embedding: np.ndarray | None = None, merged_from: tuple[int, ...] = ())
```

**Properties:**

- **`bbox`** (`BBox | None`): Return predicted_bbox for protocol compatibility with Filter/Split.
- **`class_id`** (`int | enum.Enum | None`): Return class_id from tracked detection for protocol compatibility.
- **`score`** (`float | None`): Return score from tracked detection for protocol compatibility.

**Methods:**

#### rebase

```python
rebase(frame: BBox) -> None
```

Move the predicted box and, when there is one, the tracked detection.

`bbox` here returns `predicted_bbox` and has no setter, so the default
cannot be used: the Kalman prediction is moved here and the detection is
asked to move itself. A lost or removed track has no detection to move.

#### draw

```python
draw(draw)
```

Draw the tracked object using the unified visualization strategy.

Visualization Strategy (see display.draw_tracked_box for full details):
- COLOR = track identity: Each track_id gets a unique color, allowing
  viewers to follow specific objects across frames ("the red car").
- ALPHA = state: Opacity indicates lifecycle (tracked=100%, lost=40%, etc.)

This dual-property approach shows both identity and state simultaneously.

---

### TrackedObjectState

Lifecycle state of a tracked object across video frames.

**Attributes:**

- **new**: Track was just initialized; not yet confirmed (hit count below min_hits).
- **tracked**: Track is active and confirmed by consistent detections.
- **lost**: Track had no matching detection this frame; held alive for recovery. Only returned when return_all_states=True.
- **removed**: Track was lost for too long and will no longer be returned. Only returned when return_all_states=True.

**Members:**

- `new` = `0`
- `tracked` = `1`
- `lost` = `2`
- `removed` = `3`
