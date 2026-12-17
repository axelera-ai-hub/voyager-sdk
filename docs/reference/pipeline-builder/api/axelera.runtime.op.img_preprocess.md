---
title: "axelera.runtime.op.img_preprocess"
---
# `axelera.runtime.op.img_preprocess`


Image preprocessing operators: Perspective, BarrelCorrect and Polar.

## Summary

| Name | Description |
|------|-------------|
| [Perspective](#perspective) | Apply perspective transformation to an image using a 3x3 homography matrix. |
| [BarrelCorrect](#barrelcorrect) | Correct barrel (radial + tangential) lens distortion using the Brown-Conrady model. |
| [Polar](#polar) | Polar transform: unwrap a polar (fisheye, omni-directional) image, or wrap one. |

---

### Perspective

**Alias:** `perspective`

Apply perspective transformation to an image using a 3x3 homography matrix.

Takes an image and applies a perspective warp using the provided transformation matrix.
The transformation uses backward mapping where the matrix maps output coordinates to
input coordinates, which is the standard convention in image processing libraries
like OpenCV's warpPerspective.

**Args:**

- **matrix**: 3x3 homography matrix as a list/tuple of 9 floats in row-major order: [m00, m01, m02, m10, m11, m12, m20, m21, m22] For backward mapping: input_coord = matrix @ output_coord
- **width**: Output width in pixels.
- **height**: Output height in pixels.
- **dst_format**: Output color format (default: None, keeps input format, or RGB for a YUV input).

**Examples:**

```python
# Identity transformation (no change)
identity = [1.0, 0.0, 0.0,
           0.0, 1.0, 0.0,
           0.0, 0.0, 1.0]
op.perspective(matrix=identity, width=640, height=480)

# Translation: shift image by (10, 20) pixels
# Note: backward mapping, so use positive offsets to shift content left/up
translation = [1.0, 0.0, 10.0,
              0.0, 1.0, 20.0,
              0.0, 0.0, 1.0]
op.perspective(matrix=translation, width=640, height=480)

# Scale: zoom out by 2x
scale = [0.5, 0.0, 0.0,
        0.0, 0.5, 0.0,
        0.0, 0.0, 1.0]
op.perspective(matrix=scale, width=640, height=480)

# Pipeline with perspective correction
op.seq(
    op.perspective(matrix=homography, width=640, height=480),
    op.letterbox(640, 640),
    op.totensor(),
)
```

**Note:**

- The matrix uses backward mapping (output -> input coordinates)
- Bilinear interpolation is used for subpixel sampling
- Out-of-bounds pixels are filled with 0 (black), opaque on an RGBA/BGRA output
- Uses OpenCL acceleration for RGB/BGR/RGBA/BGRA/GRAY images, and for YUV
  ones already in a VideoBuffer, such as decoded frames
- Falls back to CPU (OpenCV) for other formats or if OpenCL fails; a YUV
  input is converted to RGB first
- Both OpenCL and OpenCV paths produce consistent results (within interpolation precision)

**Constructor:**

```python
__init__(matrix: list[float] | tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), width: int = 640, height: int = 480, dst_format: ColorFormat | str | None = None, vulkan: bool = False, cpu: bool = False)
```

---

### BarrelCorrect

**Alias:** `barrel_correct`

Correct barrel (radial + tangential) lens distortion using the Brown-Conrady model.

Takes an image and undistorts it using the provided camera intrinsics and distortion
coefficients, using backward mapping where for each output pixel the corresponding
source location in the distorted input is computed.

**Args:**

- **camera_props**: Original camera intrinsics as [fx, fy, cx, cy] in pixel space.
- **distort_coefs**: Distortion coefficients as [k1, k2, p1, p2, k3].
- **new_camera_props**: Intrinsics for the undistorted view as [fx, fy, cx, cy]. Defaults to camera_props (identity rectification).
- **width**: Output width in pixels (default: same as input).
- **height**: Output height in pixels (default: same as input).
- **dst_format**: Output color format (default: None, keeps input format, or RGB for a YUV input).

**Examples:**

```python

# Typical fisheye / wide-angle lens correction
camera_props = [800.0, 800.0, 640.0, 360.0]   # fx, fy, cx, cy
distort_coefs = [-0.3, 0.1, 0.0, 0.0, -0.02]  # k1, k2, p1, p2, k3
op.barrel_correct(
    camera_props=camera_props,
    distort_coefs=distort_coefs,
)

# With a different new camera matrix to change field of view
new_cam = [700.0, 700.0, 640.0, 360.0]
op.barrel_correct(
    camera_props=camera_props,
    distort_coefs=distort_coefs,
    new_camera_props=new_cam,
    width=1280,
    height=720,
            )
```

**Note:**

- Uses OpenCL acceleration for RGB/BGR/RGBA/BGRA/GRAY images, and for YUV
  ones already in a VideoBuffer, such as decoded frames.
- Falls back to CPU (cv2.remap + initUndistortRectifyMap) for other formats;
  a YUV input is converted to RGB first.
- camera_props and distort_coefs must match the format used during camera
  calibration (pixel-space intrinsics, not normalized).

**Constructor:**

```python
__init__(camera_props: list[float] | tuple[float, ...], distort_coefs: list[float] | tuple[float, ...], new_camera_props: list[float] | tuple[float, ...] | None = None, width: int = 0, height: int = 0, dst_format: ColorFormat | str | None = None, vulkan: bool = False, cpu: bool = False)
```

---

### Polar

**Alias:** `polar`

Polar transform: unwrap a polar (fisheye, omni-directional) image, or wrap one.

By default each output row is a radius and each column an angle around the pole,
so a circular view becomes a panorama. With `inverse` the mapping runs the
other way, from such a panorama back to a circular view. Matches the classic
pipeline's `polar` step (operators/src/AxTransformPolarCl.cpp).

**Args:**

- **width**: Output width in pixels (default: same as input).
- **height**: Output height in pixels (default: same as input).
- **center_x**: The pole's x, as a fraction of the cartesian image's width.
- **center_y**: The pole's y, as a fraction of the cartesian image's height.
- **max_radius**: Radius in pixels the polar image spans. 0 (the default) means the distance from the pole to the input's farthest corner.
- **inverse**: False maps polar to cartesian; True maps cartesian to polar.
- **linear_polar**: Linear radius when True, semi-log when False.
- **start_angle**: Angle in radians that the first column starts at.
- **rotate180**: Rotate the result by 180 degrees.
- **dst_format**: Output color format (default: None, keeps input format, or RGB for a YUV input).

**Examples:**

```python
# Unwrap a fisheye view centered in a 1280x1280 frame to a 2510x800 panorama
op.polar(width=2510, height=800, max_radius=800, center_y=0.495)
```

**Note:**

- Uses OpenCL acceleration for RGB/BGR/RGBA/BGRA/GRAY images, and for YUV
  ones already in a VideoBuffer, such as decoded frames.
- Falls back to CPU (cv2.remap of the kernel's own sampling map) for other
  formats; a YUV input is converted to RGB first.
- Samples that fall outside the input are filled with 0 (black), opaque on an
  RGBA/BGRA output.

**Constructor:**

```python
__init__(width: int = 0, height: int = 0, center_x: float = 0.5, center_y: float = 0.5, max_radius: float = 0.0, inverse: bool = False, linear_polar: bool = True, start_angle: float = math.pi / 2, rotate180: bool = True, dst_format: ColorFormat | str | None = None, vulkan: bool = False, cpu: bool = False)
```
