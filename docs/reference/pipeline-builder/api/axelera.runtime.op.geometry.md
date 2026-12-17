---
title: "axelera.runtime.op.geometry"
---
# `axelera.runtime.op.geometry`


What an operator does to the frame's geometry, stated before the first frame.

Every operator answers `frame_geometry`: a `FrameGeometry` for one that declares
its effect, or `None` for one that declares nothing. A consumer that needs the
geometry refuses `None` rather than guessing; containers declare nothing.

The declaration is also what the operator records when it runs: the frame-context
record `to_image_space` reads and the coordinate transform that maps model
coordinates back to the frame both come from `FrameGeometry.inverse`, so the two
cannot disagree. A fused kernel declares the geometry of the operators it replaced.

```python
op.letterbox(640, 640).frame_geometry
# FrameGeometry(kind=<FrameEffect.RESAMPLE: 'resample'>, fit=<Fit.LETTERBOX: ...>,
#               resample_size=(640, 640), short_side=None, crop_size=None)
op.letterbox(640, 640).frame_geometry.output_size  # (640, 640)
op.resize(size=256).frame_geometry.output_size     # None: follows the frame
op.color_convert('RGB').frame_geometry.kind        # FrameEffect.UNCHANGED
op.crop_roi(property='bbox').frame_geometry        # None: declares nothing
```

## Summary

| Name | Description |
|------|-------------|
| [Fit](#fit) | How a resample fits the frame. |
| [FrameEffect](#frameeffect) | What an operator does to the frame's geometry. |
| [FrameGeometry](#framegeometry) | An operator's effect on the frame's geometry, readable before the first frame. |

---

### Fit

How a resample fits the frame.

A `str` enum: a member equals its value and serializes to JSON as it.

**Members:**

- `LETTERBOX` = `'letterbox'`
- `STRETCH` = `'stretch'`
- `SHORT_SIDE` = `'short_side'`

---

### FrameEffect

What an operator does to the frame's geometry.

A `str` enum: a member equals its value and serializes to JSON as it.

**Members:**

- `UNCHANGED` = `'unchanged'`
- `RESAMPLE` = `'resample'`
- `CROP` = `'crop'`

---

### FrameGeometry

An operator's effect on the frame's geometry, readable before the first frame.

The constructor refuses any field that does not belong to `kind` and `fit`:

| kind | fit | resample_size | short_side | crop_size |
|------|-----|---------------|------------|-----------|
| UNCHANGED | - | - | - | - |
| RESAMPLE | LETTERBOX | (w, h) | - | - |
| RESAMPLE | STRETCH | (w, h) | - | optional (w, h) |
| RESAMPLE | SHORT_SIDE | - | int | optional (w, h) |
| CROP | - | - | - | (w, h) |

A `crop_size` on a resample is a centered crop taken from the resampled image.
Sizes are `(width, height)` in pixels.

**Args:**

- **kind**: What the operator does to the frame (a `FrameEffect` or its value).
- **fit**: How a resample fits the frame (a `Fit` or its value); RESAMPLE only.
- **resample_size**: The resample's `(width, height)` for LETTERBOX and STRETCH.
- **short_side**: The shorter edge's length after a SHORT_SIDE resample.
- **crop_size**: The centered crop's `(width, height)`.

**Raises:**

- **ValueError**: A field that does not belong to the kind or fit, a missing one, or a size that is not positive.
- **TypeError**: A size that is not an integer.

**Constructor:**

```python
__init__(kind: FrameEffect, fit: Fit | None = None, resample_size: tuple[int, int] | None = None, short_side: int | None = None, crop_size: tuple[int, int] | None = None)
```

**Properties:**

- **`output_size`** (`tuple[int, int] | None`): The `(width, height)` the operator outputs, or None when it follows the input.
- **`record_key`** (`str | None`): The frame-context record the operator writes: 'letterbox', 'resize' or None.

**Methods:**

#### inverse

```python
inverse(width: int, height: int) -> tuple[dict[str, Any], CoordinateTransform]
```

Return the record to save and the model-to-input transform, for one input size.

`width` and `height` are the size of the image the operator receives. The
transform maps a normalized coordinate in the operator's output to a normalized
coordinate in its input, clamped to [0, 1]. The record is what the operator
saves under `record_key`.

**Raises:**

- **ValueError**: For an UNCHANGED geometry, which records and maps nothing, or a crop larger than the image it is taken from.
