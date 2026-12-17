---
title: "Coordinate System Tutorial"
---
# Coordinate System Tutorial

How coordinates work in Pipeline Builder pipelines, from single-model detection to multi-level cascades.

## Quick Reference

```python
# Pixel coordinates for drawing, at any nesting depth
x0, y0, x1, y1 = det.bbox.to_pixels(img_width, img_height)

# Oriented boxes: rotated pixel corners
points = obb_det.to_corners_pixels(img_width, img_height)

# Keypoints: normalized in kp.x / kp.y, pixels via frame_x / frame_y
px, py = kp.frame_x(img_width), kp.frame_y(img_height)

# Composing coordinates by hand, outside a pipeline
frame_bbox = child_bbox.in_frame_of(parent_bbox)
fx, fy = parent_bbox.point_in_frame(child_x, child_y)
```

**Key rule:** a result's coordinates are normalized [0,1] relative to the FRAME,
at every cascade depth. A detection found inside a crop inside another crop still
reports where it is in the original frame, so there is one coordinate system to
reason about. Call `to_pixels(w, h)` when you need integers for drawing.

---

## Why one coordinate system

Composition happens once, when the result object is built, and the object's own
fields are the answer. That is what makes size and position mean the same thing
everywhere:

- `Object.area` is the fraction of the FRAME an object covers, whether it came
  from the full-frame detector or from three crops down.
- `Object.center_distance` measures against the center of the frame, so
  `op.sort_by(by='center_distance', descending=False, top=10)` ranks the same
  way at any depth.
- `op.filter(min_width=0.05)` keeps boxes at least 5% of the frame wide, at any
  depth.

---

## BBox API

### Storage: normalized [0,1] to the frame

```python
det.bbox.x0  # float in [0, 1]: left edge as a fraction of frame width
det.bbox.y0  # float in [0, 1]: top edge as a fraction of frame height
det.bbox.x1  # float in [0, 1]: right edge
det.bbox.y1  # float in [0, 1]: bottom edge
```

Why normalized? Because normalized coordinates compose via pure arithmetic.
`parent.x0 + child.x0 * parent.width` gives you the child's position in the
parent's coordinate system, with no image dimensions needed until you want
pixels. This is what makes multi-level cascades work without passing image sizes
around.

### `to_pixels(w, h)`: convert to pixel integers

```python
x0, y0, x1, y1 = bbox.to_pixels(img_width, img_height)
# Returns clamped integers: (int, int, int, int)
```

Multiplies the normalized coordinates by the image dimensions, rounds, and
clamps into `[0, w]` and `[0, h]`. This is the call to use in rendering code, at
any depth.

### `in_frame_of(parent)`: compose coordinates

```python
frame_bbox = child_bbox.in_frame_of(parent_bbox)
```

Computes the child's position within the parent's coordinate frame:

```
result.x0 = parent.x0 + child.x0 * parent.width
result.y0 = parent.y0 + child.y0 * parent.height
result.x1 = parent.x0 + child.x1 * parent.width
result.y1 = parent.y0 + child.y1 * parent.height
```

Returns a new BBox in the parent's coordinates. The pipeline applies this for
you when a result is built; call it yourself only when composing coordinates
outside a pipeline (see Line-by-Line Patterns below).

### `point_in_frame(x, y)`: compose a single point

```python
fx, fy = parent_bbox.point_in_frame(kp_x, kp_y)
```

The point counterpart of `in_frame_of`, returning a normalized `(x, y)` tuple.
A keypoint and its box have to move identically or a skeleton drifts off its own
detection, so both go through the same arithmetic.

### Derived properties

```python
bbox.width            # x1 - x0 (normalized width)
bbox.height           # y1 - y0 (normalized height)
bbox.area             # width * height, as a fraction of the frame
bbox.center_distance  # distance from the box center to the frame center (0.5, 0.5)
```

---

## Pipeline Patterns (op.seq users)

For regular pipeline users, coordinate composition is automatic.

### Single-level detection

```python
pipeline = op.seq(
    op.color_convert('RGB'),
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),      # model pixels -> normalized [0,1]
    op.ax_detection(),        # creates BBox with frame-normalized coords
)

detections = pipeline(img)

for det in detections:
    x0, y0, x1, y1 = det.bbox.to_pixels(w, h)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
```

This is the same code you would write at any depth: the bbox is already
frame-relative, so nothing about rendering changes when a stage is nested.

### Two-level cascade (nested detection)

```python
pipeline = op.seq(
    op.color_convert('RGB'),
    # Level 1: detect vehicles in the full frame
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
    # Level 2: for each vehicle, detect plates
    op.for_each(
        'plates',
        op.crop_roi(property='bbox'),
        op.resize(width=640, height=640),
        op.to_tensor(),
        op.load('plate-detector.axm', name='plates'),
        op.decode_detections(algo='yolov8', num_classes=1),
        op.nms(),
        op.to_image_space(),
        op.ax_detection(),
    ),
)
```

What happens automatically:

1. ForEach publishes the vehicle's bbox as the parent region for this iteration.
2. CropRoi crops that region out of the frame.
3. The plate model runs on the crop and reports boxes local to it.
4. AxDetection composes each one into the parent region as it builds the
   DetectedObject, so `plate.bbox` is frame-relative from the moment it exists.

`op.for_each` returns one result list per input item, so rendering iterates
twice:

```python
for per_vehicle in result.plates:
    for plate in per_vehicle:
        x0, y0, x1, y1 = plate.bbox.to_pixels(w, h)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 255), 1)
```

### Three levels, with the arithmetic

Each ForEach adds one composition step. Take a 1920x1080 frame where the vehicle
detector reports:

```python
vehicle.bbox            # BBox(0.20, 0.40, 0.60, 0.80)
vehicle.bbox.width      # 0.40
vehicle.bbox.height     # 0.40
```

The plate model sees only the vehicle crop, and reports `(0.25, 0.50, 0.75, 0.65)`
inside it. AxDetection composes that before you ever see it:

```
x0 = 0.20 + 0.25 * 0.40 = 0.30
y0 = 0.40 + 0.50 * 0.40 = 0.60
x1 = 0.20 + 0.75 * 0.40 = 0.50
y1 = 0.40 + 0.65 * 0.40 = 0.66
```

```python
plate.bbox              # BBox(0.30, 0.60, 0.50, 0.66)
plate.bbox.width        # 0.20
plate.bbox.height       # 0.06
```

The character model sees only the plate crop, and reports
`(0.10, 0.20, 0.20, 0.80)` inside it. That composes against the plate's box,
which is already a frame box:

```
x0 = 0.30 + 0.10 * 0.20 = 0.32
y0 = 0.60 + 0.20 * 0.06 = 0.612
x1 = 0.30 + 0.20 * 0.20 = 0.34
y1 = 0.60 + 0.80 * 0.06 = 0.648
```

```python
char.bbox                       # BBox(0.32, 0.612, 0.34, 0.648)
char.bbox.to_pixels(1920, 1080) # (614, 661, 653, 700)
char.area                       # 0.00072, i.e., 0.072% of the frame
```

Three levels down, `to_pixels` still takes the frame dimensions and draws in the
right place, and `area` is still a fraction of the frame. Nothing in the drawing
loop needs to know how deep the detection came from.

### The one exception: inside a tiled block

`op.tiled` runs its body once per tile, spread across the cores. Results come
back normalized to their own TILE and stay that way until the block closes and
the block's fan-in rebases them into the frame.

That is why a tiled block refuses children that measure or reduce, such as
`op.filter` with a size predicate, `op.sort_by(by='area')`, `op.top_k`,
`op.for_each` and the tracker: each means something different per tile than per
frame. The block raises a ValueError naming the child rather than letting it be
quietly wrong. Put those operators after the block, where they see one
reconciled list per frame. [Tiling Large Frames](tiling.md) covers the full set
of rules and how to choose the grid.

The block's fan-in moves each surviving result into the frame by calling
`Object.rebase(frame)` on it. A custom result type that carries coordinates
beyond its box overrides `rebase`; one that does not needs nothing.

### What a preprocess step does to the frame: `frame_geometry`

`op.to_image_space` maps a box back through the steps that resized or cropped the
frame. Each operator states that effect before the first frame, as its
`frame_geometry`:

```python
op.letterbox(640, 640).frame_geometry.output_size  # (640, 640)
op.resize(size=256).frame_geometry.fit             # Fit.SHORT_SIDE
op.center_crop(224).frame_geometry.kind            # FrameEffect.CROP
op.color_convert('RGB').frame_geometry.kind        # FrameEffect.UNCHANGED
op.crop_roi(property='bbox').frame_geometry        # None: declares nothing
```

`kind` is `unchanged` (pixels stay put), `resample` (the whole frame is scaled,
by `fit`: `letterbox`, `stretch` or `short_side`, then optionally center-cropped)
or `crop` (a centered window). `output_size` is the size the step outputs, or
`None` when it follows the input. A step that declares nothing returns `None`;
read that as "may move pixels", never as "unchanged". What a step records for
`to_image_space` comes from this declaration, and a fused kernel from
`optimized()` declares the geometry of the steps it replaced.

---

## Line-by-Line Patterns (power users)

If you drive models yourself instead of using `op.seq`, no parent region is in
scope and nothing is composed for you. Compose explicitly with `in_frame_of()`.

### Manual two-level cascade

```python
# Level 1
vehicles = detect_pipeline(img)

for vehicle in vehicles:
    # Crop the vehicle region
    vx0, vy0, vx1, vy1 = vehicle.bbox.to_pixels(w, h)
    roi = img[vy0:vy1, vx0:vx1]

    # Level 2: detect plates in the ROI; boxes come back relative to the ROI
    plates = plate_pipeline(roi)

    # Compose manually
    for plate in plates:
        frame_bbox = plate.bbox.in_frame_of(vehicle.bbox)
        px0, py0, px1, py1 = frame_bbox.to_pixels(w, h)
        cv2.rectangle(frame, (px0, py0), (px1, py1), color, 1)
```

The only difference from pipeline usage is where the composition happens. The
arithmetic is identical, and `point_in_frame(x, y)` does the same for keypoints.

Call each pipeline on its own image, and not inside an `op.frame_context` you
opened for a different image. A pipeline called inside an existing frame
context reuses it, so `plate_pipeline(roi)` inside `with op.frame_context(img):`
maps the plates against the wrong image.

---

## Upgrading from a Beta release

In the Beta releases, a result built inside `op.for_each` kept its coordinates
relative to its crop, and only the `frame_*` accessors gave frame positions. Now the
plain fields hold frame coordinates at every depth: `bbox.x0` to `bbox.y1`, `kp.x`
and `kp.y`, and the corners of an oriented box. Three things follow for code written
against a Beta release:

- Remove any `in_frame_of()` call you applied to results that came out of an
  `op.seq` cascade. The pipeline has already composed them, so a second call moves
  them again.
- A size or position predicate after `op.for_each`, such as `op.filter(min_width=...)`
  or `op.sort_by(by='area')`, now measures against the frame, not the crop. Check
  thresholds you tuned on a Beta release.
- The `frame_*` accessors still work and return the same pixels as the plain forms:

| Name kept from Beta | Equivalent |
|---|---|
| `bbox.frame_pixels(w, h)` | `bbox.to_pixels(w, h)` |
| `obb.frame_corners(w, h)` | `obb.to_corners_pixels(w, h)` |
| `kp.frame_x(w)`, `kp.frame_y(h)` | pixel form of `kp.x`, `kp.y` |

### IMAGE_PIXEL to NORMALIZED

Older pipelines stored pixel integers in the box. Pipeline operators emit
`CoordSpace.NORMALIZED`; `CoordSpace.IMAGE_PIXEL` survives only for
`fc.map_bbox()` in raw-tensor workflows.

| Before | After |
|--------|-------|
| `int(det.bbox.x0)` | `det.bbox.to_pixels(w, h)[0]` |
| `BBox(100, 200, 300, 400)` | `BBox(0.15, 0.4, 0.45, 0.8)` |
| `CoordSpace.IMAGE_PIXEL` | `CoordSpace.NORMALIZED` |
| Pixel coords in tests | Normalized [0,1] coords in tests |

To find code that still needs updating:

```bash
# Direct pixel access (needs to_pixels)
grep -rn 'int(.*bbox\.x0\|int(.*bbox\.y0\|int(.*box\.x0' .

# BBox with pixel integer values (needs normalization)
grep -rn 'BBox([0-9][0-9]' .

# Old coordinate format checks
grep -rn 'IMAGE_PIXEL' .
```

---

## Checking the result

When you draw a cascade's results on the original frame:

- **Level-2 boxes should appear inside their level-1 parent box.** Boxes piled
  in the top-left corner mean the coordinates were not composed.
- **Keypoints should align with visible body parts.** Dots clustered at (0,0)
  mean the keypoints were not composed.
- **Level-2 boxes should not be tiny.** If they are, they are still relative to
  their crop: in a manual loop, compose them with `in_frame_of()`.

[`fruit_demo.py`](../../../examples/pipeline_builder/fruit_demo.py) runs and
draws a cascade.
