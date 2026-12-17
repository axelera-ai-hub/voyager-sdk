---
title: "axelera.runtime.op.tiling"
---
# `axelera.runtime.op.tiling`


Tiling for the Pipeline Builder.

Split an image into overlapping crops, run a pipeline on
each, and reconcile the results back into one frame-relative list.

`Tiles` builds the grid as `Tile` objects normalized to the image it was
given, and `Tiled` crops that image, runs its body on each crop, then composes
what comes back into the frame and merges it.

The block is closed. It takes an image and returns objects in frame
coordinates, so `op.for_each` belongs after it, never inside it: tile merging
has not happened yet inside the block, and a detection truncated at a tile
boundary would dispatch its cascade stage once per tile.

## Summary

| Name | Description |
|------|-------------|
| [Tile](#tile) | One crop region of the input, addressed by its position in the grid. |
| [Tiled](#tiled) | Run a sub-pipeline over a grid of crops and reconcile the results. |
| [Tiles](#tiles) | Build the tile grid for an image. |

---

### Tile

One crop region of the input, addressed by its position in the grid.

`bbox` is normalized to the image the grid was built from, which is what
`CropRoi` needs. `is_full_frame` marks the whole-image tile that catches
objects too large to sit inside any single cell.

**Constructor:**

```python
__init__(bbox: BBox, row: int = 0, col: int = 0, is_full_frame: bool = False)
```

---

### Tiled

**Alias:** `tiled`

Run a sub-pipeline over a grid of crops and reconcile the results.

The block is the unit, not a composition a caller can assemble. It does what
`seq(tiles, for_each(crop_roi, *operators), gather)` would suggest, and
`op.tiles` is public because a grid is worth having on its own, but the
fan-in is not: written by hand, `ForEach` puts the tile in scope, so each
result composes itself into the tile as it is built and the fan-in then
composes it again. On a 2x2 grid that returns boxes at a quarter of their
true size, in plausible-looking positions. The block runs its body with no
parent region in scope precisely so composition happens exactly once.

Owning the parts buys the rest. A `Seq` has no owner, so nothing can refuse
the children that are silently wrong per tile; and a block that listed its own
cropping `ForEach` as a child could not tell it from a cascade stage placed
inside by mistake, which is the arrangement it exists to refuse. It also
spreads the tiles over the cores instead of looping, and carries the fusion
pass into the body, which the base `optimized` would not.

Naming the body reads better than inlining it, and the checks see through a
`Seq`:

    detector = op.seq(op.color_convert('RGB'), op.letterbox(640, 640), ..., op.ax_detection())
    pipeline = op.tiled(detector, size=1920)

Put preprocessing, `color_convert` included, inside the body. The block is opaque
to fusion, so a step outside it runs on the host over the whole frame, and the body
then fuses less per tile.

What the block reconciles depends on what the body returns:

- Detections and poses: typed results, or the decoder's raw rows.
- Oriented boxes: typed results, so the body ends in `op.ax_obb()`.
- Instance masks: typed results only, so the body ends in
  `op.ax_segmentation()`. Mask coefficients index a per-tile prototype
  tensor and mean nothing outside their tile.
- Semantic segmentation, depth and classification: not tiled. Their results
  carry no box to reconcile.

Suppression inside one tile belongs to the body. A dense head's body keeps its
own `op.nms`. A one-to-one head such as yolo26 needs none, or
`op.nms(iou_threshold=1.0)` as a top-k cap: the block then compares only
boxes from different tiles. The whole-frame tile, on by default, is a tile too,
so its box for one person can still suppress a neighbor that a grid tile kept.
For a dense crowd, raise `iou_threshold` or set `include_full_frame=False`.

Rows leave the body normalized to the tile, so end a row body in
`op.to_image_space()`. Rows still in model pixels are rebased as if they
were normalized, with no error. `merge='adjacent'` is refused for rows
with `point_columns`; end a pose body in `op.ax_pose()` for that merge.

A tiled block whose input is smaller than `size` produces a single tile
covering that input, so nesting one inside a cascade needs no conditional.

**Args:**

- ***operators**: The per-tile pipeline. A leading string names the block.
- **size**: Tile size in source pixels. See `Tiles`.
- **overlap**: Fraction of `size` shared by adjacent tiles.
- **include_full_frame**: Also run the whole input as one tile.
- **point_columns**: Which columns past the box hold the x of a point, when the body ends in rows rather than in typed results. Pass the decoder's own, `point_columns=pose.point_columns`; the block reads nothing off its body. Rows wider than six columns without it are refused, and so is `merge='adjacent'` with it.
- **merge**: How to reconcile an object that more than one tile returned. `'suppress'`, the default, drops the lower-scoring of two same-class boxes from different tiles that overlap above `iou_threshold`; it cannot remove an object that is really there. `'none'` concatenates. `'adjacent'` is experimental: it also rejoins the pieces of an object a tile edge cut, and drops a piece a neighboring tile saw whole, before suppressing. Under `'suppress'` an object shorter than the overlap in both directions comes back whole from some tile, but a neighbor's clipped piece of it can come back as a second box; a longer object no tile saw whole comes back only in pieces. `'adjacent'` handles both. At overlap 0, two objects closer across a seam than 2% of a tile on each side read as one cut object. It keys on geometry, so it costs accuracy on repetitive content, which is a common reason to tile; it is opt-in.
- **iou_threshold**: Overlap above which two same-class boxes are one object.

**Examples:**

```python
op.seq(
    op.tiled(
        op.color_convert('RGB'),
        op.letterbox(640, 640),
        op.to_tensor(),
        op.load('yolov8n-coco.axm'),
        op.decode_detections(algo='yolov8', num_classes=80),
        op.nms(iou_threshold=0.45, max_boxes=300),
        op.to_image_space(),
        op.ax_detection(class_id_type=op.CocoClasses),
        size=1920, overlap=0.1,
    ),
    op.for_each('crops', op.crop_roi(property='bbox'), classifier),
)
```

**Constructor:**

```python
__init__(*operators, size, overlap: float = 0.0, include_full_frame: bool = True, point_columns=NO_POINTS, merge: str = 'suppress', iou_threshold: float = 0.45, name: str = '', save: str = '')
```

**Methods:**

#### serialize

```python
serialize() -> dict
```

Emit the grid parameters, which the container base class drops.

`Operator.serialize` skips params for every `_OpContainer` because
`Seq` and `Par` have none. Every one is written, default or not, so a
default changed later cannot retune a saved block.

#### optimized

```python
optimized(policy: str | None = 'inherit') -> Tiled
```

Return the block with its per-tile pipeline fused.

Without this the base implementation returns self, and fusion would skip
the place with the most to gain: everything inside the block runs once
per tile, so a fused preprocess chain is worth the tile count.

---

### Tiles

**Alias:** `tiles`

Build the tile grid for an image. Emits `list[Tile]`, crops nothing.

**Args:**

- **size**: Tile size in SOURCE pixels, not model input pixels. An int is a square tile; a tuple is (width, height). Larger tiles mean fewer inferences per frame but more downscaling into the model, so this is the knob that trades small-object recall against throughput.
- **overlap**: Fraction of `size` that adjacent tiles share, in [0, 1). A fraction rather than pixels so it stays meaningful when `size` changes.
- **include_full_frame**: Prepend a tile covering the whole input, which is what still catches objects larger than one cell. Suppressed automatically when the grid is 1x1, since it would be a duplicate.

**Examples:**

```python
op.tiles(size=1920, overlap=0.1)  # 8K frame -> 5x3 grid plus full frame
```

**Constructor:**

```python
__init__(size: int | tuple[int, int] | list[int], overlap: float = field(default=0.0, metadata={'range': (0.0, 1.0)}), include_full_frame: bool = True)
```
