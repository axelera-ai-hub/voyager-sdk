// Copyright Axelera AI, 2026
//
//  The GLSL counterpart of the kernel fragments in AxOpenCl.cpp, for the
//  Vulkan compute path. Same arithmetic, same argument order, compiled by
//  glslang, whose 7.9 MB is what decides whether a small Arm board can build
//  its kernels at all.
//
//  Three things make the port close to line-for-line rather than a rewrite:
//
//    - GL_EXT_shader_8bit_storage. The OpenCL reads `y_image[y * stride + x]`
//      and reaches a second plane as `y_image + offsets.y`. With 8-bit storage
//      that is the same arithmetic on an index rather than on a pointer, so
//      the plane layout needs no rethinking. Without it every read would have
//      to be a masked 32-bit load and the correspondence would be lost.
//    - GLSL has a preprocessor, so the precision switch is the same REAL macro
//      the OpenCL uses.
//    - OpenCL's two rounding modes have exact GLSL spellings: convert_*_sat
//      truncates, which is trunc(), and convert_*_sat_rte rounds half to even,
//      which is roundEven(). These are the conversions that decide whether a
//      pixel lands one LSB out, so nothing here is left to a default.
//
//  What GLSL cannot do is take a buffer as a function parameter, which is how
//  the OpenCL passes a plane around. So where the OpenCL has one body and
//  several pointer arguments, here there is one body and a small accessor --
//  luma_at/chroma_at -- emitted to suit how the frame arrived. The body is
//  shared; only the accessor changes with the plane count.

#include "AxGlslKernels.hpp"
#include "AxVulkanCompute.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ax_glsl
{

//  The body below is written in the vocabulary the OpenCL fragments use, so
//  that the two read side by side; ax_glsl carries the same four types under
//  names that belong to no tree. Inside the namespace, not at file scope:
//  runtime2's axstreamer, which compiles this file too, has a global
//  AxVideoFormat of its own.
using AxVideoFormat = Format;
using Interpolation = Interp;
using kernel_args = Fragment;
using GlslImageDescription = ImageDescription;

namespace
{

//  ----------------------------------------------------------- shared preamble

const char *glsl_precision_fp32 = R"##(
#define REAL   float
#define REAL2  vec2
#define REAL4  vec4
)##";

//  float16_t needs the arithmetic-types extension; it is a different thing
//  from 8-bit storage, which is about how the buffer is addressed.
const char *glsl_precision_fp16 = R"##(
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define REAL   float16_t
#define REAL2  f16vec2
#define REAL4  f16vec4
)##";

//  Emitted after the uniform block, because color_convert_float reads it. The
//  pillow filter scales are the transform matrix's own scale terms, which is
//  what the OpenCL passes as xscale/yscale.
const char *glsl_common_utils = R"##(
//  OpenCL's convert_uchar_sat / convert_uchar4_sat: saturate, and with no
//  rounding suffix round toward zero.
uint sat_uchar(float v) {
    return uint(clamp(trunc(v), 0.0, 255.0));
}

uvec4 sat_uchar4(vec4 v) {
    return uvec4(clamp(trunc(v), vec4(0.0), vec4(255.0)));
}

//  OpenCL's convert_char_sat_rte / convert_char4_sat_rte: saturate into signed
//  char rounding to nearest even, then reinterpreted as unsigned. roundEven is
//  round-half-to-even; round() would be round-half-away-from-zero and would
//  disagree on exact .5, which is common after a bilinear step.
uint sat_char_rte_as_uchar(float v) {
    return uint(int(clamp(roundEven(v), -128.0, 127.0)) & 0xff);
}

//  OpenCL's convert_char_sat / convert_char4_sat: saturate into signed char
//  and, with no rounding suffix, round toward zero. Distinct from the _rte
//  forms below, which round half to even.
uint sat_char_as_uchar(float v) {
    return uint(int(clamp(trunc(v), -128.0, 127.0)) & 0xff);
}

uvec4 sat_char4_as_uchar4(vec4 v) {
    ivec4 c = ivec4(clamp(trunc(v), vec4(-128.0), vec4(127.0)));
    return uvec4(c & 0xff);
}

uvec4 sat_char4_rte_as_uchar4(vec4 v) {
    ivec4 c = ivec4(clamp(roundEven(v), vec4(-128.0), vec4(127.0)));
    return uvec4(c & 0xff);
}

REAL  bilinear1(REAL  a, REAL  b, REAL  c, REAL  d, float xf, float yf) {
    REAL i1 = floor(mix(a, b, REAL(xf)) + REAL(0.5));
    REAL i2 = floor(mix(c, d, REAL(xf)) + REAL(0.5));
    return floor(mix(i1, i2, REAL(yf)) + REAL(0.5));
}

REAL2 bilinear2(REAL2 a, REAL2 b, REAL2 c, REAL2 d, float xf, float yf) {
    REAL2 i1 = floor(mix(a, b, REAL(xf)) + REAL(0.5));
    REAL2 i2 = floor(mix(c, d, REAL(xf)) + REAL(0.5));
    return floor(mix(i1, i2, REAL(yf)) + REAL(0.5));
}

REAL4 bilinear4(REAL4 a, REAL4 b, REAL4 c, REAL4 d, float xf, float yf) {
    REAL4 i1 = floor(mix(a, b, REAL(xf)) + REAL(0.5));
    REAL4 i2 = floor(mix(c, d, REAL(xf)) + REAL(0.5));
    return floor(mix(i1, i2, REAL(yf)) + REAL(0.5));
}

float pillow_bilinear_weight(float x) {
    return max(0.0, 1.0 - abs(x));
}
)##";

//  Emitted with the store fragments rather than with the common utils, because
//  it reads the colour matrix and not every operator carries one: normalize
//  quantises with a plain scale and bias and has no matrix at all.
const char *glsl_color_convert = R"##(
//  The OpenCL writes this as mad(); left as multiply-add so the compiler has
//  the same freedom rather than being forced to fuse.
vec4 color_convert_float(uvec4 pixel) {
    vec4 in_pixel = vec4(pixel);
    vec4 color = in_pixel.x * p.color_matrix_r0
               + (in_pixel.y * p.color_matrix_r1
               + (in_pixel.z * p.color_matrix_r2 + p.color_matrix_r3));
    color.w = in_pixel.w;
    return color;
}
)##";

//  ------------------------------------------------------- buffers and by-value
//
//  The uniform block is declared in the OpenCL kernel's parameter order, so
//  member index is the argument ordinal and the host needs no mapping table.
//  The byte offsets are std140's business and are read back out of the SPIR-V
//  by the reflection parser rather than computed anywhere.
std::string
glsl_buffers(int num_planes)
{
  //  Bindings follow the kernel's pointer-parameter order: in, then any
  //  separate planes, then out. The host binds by ordinal, so this order is
  //  the contract.
  std::string out = R"##(
layout(std430, binding = 0) readonly buffer InBuf { uint8_t b[]; } src;
)##";
  if (num_planes == 2) {
    out += "layout(std430, binding = 1) readonly buffer UvBuf { uint8_t b[]; } uvp;\n";
  } else if (num_planes == 3) {
    out += "layout(std430, binding = 1) readonly buffer UBuf { uint8_t b[]; } up;\n";
    out += "layout(std430, binding = 2) readonly buffer VBuf { uint8_t b[]; } vp;\n";
  }
  //  writeonly promises every pixel is stored: without host import the output
  //  is not copied in first, so a byte the kernel skips comes back undefined.
  out += "layout(std430, binding = " + std::to_string(num_planes)
         + ") writeonly buffer OutBuf { uint8_t b[]; } dst;\n";
  return out;
}

//  ------------------------------------------------------------- plane access
//
//  luma_at and chroma_at are all that changes between one-, two- and
//  three-plane arrivals of the same format; every sampler body below is
//  written against them. In the OpenCL these are the pointer arguments.

const char *glsl_luma_accessor = R"##(
uint luma_at(int x, int y) {
    return uint(src.b[y * p.strides.x + x]);
}
)##";

//  Semi-planar (NV12/NV16): chroma is two interleaved bytes.
const char *glsl_chroma_semiplanar_one = R"##(
uvec2 chroma_at(int x, int y) {
    int i = p.offsets.y + y * p.strides.y + x * 2;
    return uvec2(uint(src.b[i]), uint(src.b[i + 1]));
}
)##";

const char *glsl_chroma_semiplanar_two = R"##(
uvec2 chroma_at(int x, int y) {
    int i = y * p.strides.y + x * 2;
    return uvec2(uint(uvp.b[i]), uint(uvp.b[i + 1]));
}
)##";

//  The same two accessors over images. A UNORM8 texel reads back as c/255, so
//  scaling by 255 and rounding recovers the byte exactly, and every body above
//  them computes on the same integers as from a buffer.
const char *glsl_luma_image_accessor = R"##(
uint luma_at(int x, int y) {
    return uint(round(texelFetch(luma_tex, ivec2(x, y), 0).r * 255.0));
}
)##";

const char *glsl_chroma_image_accessor = R"##(
uvec2 chroma_at(int x, int y) {
    return uvec2(round(texelFetch(chroma_tex, ivec2(x, y), 0).rg * 255.0));
}
)##";

//  Planar (I420/Y42B/Y444): U and V are separate planes, which may be two
//  offsets into one buffer, one buffer plus an offset, or two buffers.
const char *glsl_chroma_planar_one = R"##(
uvec2 chroma_at(int x, int y) {
    return uvec2(uint(src.b[p.offsets.y + y * p.strides.y + x]),
                 uint(src.b[p.offsets.z + y * p.strides.z + x]));
}
)##";

const char *glsl_chroma_planar_two = R"##(
uvec2 chroma_at(int x, int y) {
    return uvec2(uint(uvp.b[y * p.strides.y + x]),
                 uint(uvp.b[p.offsets.z + y * p.strides.z + x]));
}
)##";

const char *glsl_chroma_planar_three = R"##(
uvec2 chroma_at(int x, int y) {
    return uvec2(uint(up.b[y * p.strides.y + x]),
                 uint(vp.b[y * p.strides.z + x]));
}
)##";

//  ---------------------------------------------------------- sampler bodies
//
//  One body per interpolation per family, with the chroma subsampling factors
//  substituted in. UV_DIV_X / UV_DIV_Y are the uv_div_x / uv_div_y arguments
//  the OpenCL passes to its generic helper.

const char *glsl_yuv_bilinear = R"##(
uvec4 sample_pixel(float fx, float fy) {
    if (fx < float(CROP_X) || fx >= float(IMG_W)
        || fy < float(CROP_Y) || fy >= float(IMG_H)) {
        return uvec4(16u, 128u, 128u, 255u);
    }
    float xpixel_left = fx - 0.5;
    float ypixel_top  = fy - 0.5;

    int xi = int(floor(xpixel_left));
    int yi = int(floor(ypixel_top));
    float xfrac = xpixel_left - float(xi);
    float yfrac = ypixel_top  - float(yi);

    int x1 = max(xi,     CROP_X);
    int x2 = min(xi + 1, IMG_W - 1);
    int y1 = max(yi,     CROP_Y);
    int y2 = min(yi + 1, IMG_H - 1);

    REAL y_val = bilinear1(REAL(luma_at(x1, y1)), REAL(luma_at(x2, y1)),
                           REAL(luma_at(x1, y2)), REAL(luma_at(x2, y2)), xfrac, yfrac);

    //  Each luma tap takes the chroma that covers it, with the luma's weights,
    //  as the OpenCL does.
    int ux1 = x1 / UV_DIV_X;
    int uy1 = y1 / UV_DIV_Y;
    int ux2 = x2 / UV_DIV_X;
    int uy2 = y2 / UV_DIV_Y;

    REAL2 uv_val = bilinear2(REAL2(chroma_at(ux1, uy1)), REAL2(chroma_at(ux2, uy1)),
                             REAL2(chroma_at(ux1, uy2)), REAL2(chroma_at(ux2, uy2)),
                             xfrac, yfrac);

    return sat_uchar4(vec4(float(y_val), float(uv_val.x), float(uv_val.y), 255.0));
}
)##";

const char *glsl_yuv_nearest = R"##(
uvec4 sample_pixel(float fx, float fy) {
    ivec2 ic = ivec2(int(fx), int(fy));
    uint y = luma_at(ic.x, ic.y);
    uvec2 uv = chroma_at(ic.x / UV_DIV_X, ic.y / UV_DIV_Y);
    return uvec4(y, uv.x, uv.y, 255u);
}
)##";

//  The luma half is a pillow resample and the chroma half stays bilinear,
//  exactly as the OpenCL does it -- the two are not the same filter here.
//  yuv_pillow_with_luma is the border and chroma half alone, for a caller
//  that filters the luma itself, as runtime2's separable resize does.
const char *glsl_yuv_pillow = R"##(
uvec4 yuv_pillow_with_luma(float y_val, float fx, float fy) {
    if (fx < float(CROP_X) || fx >= float(IMG_W)
        || fy < float(CROP_Y) || fy >= float(IMG_H)) {
        return uvec4(16u, 128u, 128u, 255u);
    }
    float src_x = fx - 0.5;
    float src_y = fy - 0.5;
    float uv_xsrc = src_x / float(UV_DIV_X);
    float uv_ysrc = src_y / float(UV_DIV_Y);
    int uxi = int(floor(uv_xsrc));
    int uyi = int(floor(uv_ysrc));
    float uv_xfrac = uv_xsrc - float(uxi);
    float uv_yfrac = uv_ysrc - float(uyi);
    int ux1 = max(uxi, CROP_X / UV_DIV_X);
    int uy1 = max(uyi, CROP_Y / UV_DIV_Y);
    int ux2 = min(uxi + 1, (IMG_W + UV_DIV_X - 1) / UV_DIV_X - 1);
    int uy2 = min(uyi + 1, (IMG_H + UV_DIV_Y - 1) / UV_DIV_Y - 1);

    REAL2 uv00 = REAL2(chroma_at(ux1, uy1));
    REAL2 uv01 = REAL2(chroma_at(ux2, uy1));
    REAL2 uv10 = REAL2(chroma_at(ux1, uy2));
    REAL2 uv11 = REAL2(chroma_at(ux2, uy2));
    REAL2 uv_val = mix(mix(uv00, uv01, REAL(uv_xfrac)),
                       mix(uv10, uv11, REAL(uv_xfrac)), REAL(uv_yfrac));

    return sat_uchar4(vec4(y_val, float(uv_val.x), float(uv_val.y), 255.0));
}

uvec4 sample_pixel(float fx, float fy) {
    if (fx < float(CROP_X) || fx >= float(IMG_W)
        || fy < float(CROP_Y) || fy >= float(IMG_H)) {
        return uvec4(16u, 128u, 128u, 255u);
    }
    float src_x = fx - 0.5;
    float src_y = fy - 0.5;
    int cx = int(floor(src_x));
    int cy = int(floor(src_y));
    float fs_x = max(1.0, FILTER_SCALE_X);
    float fs_y = max(1.0, FILTER_SCALE_Y);
    int half_x = int(ceil(fs_x));
    int half_y = int(ceil(fs_y));

    float y_sum = 0.0, y_wsum = 0.0;
    for (int j = -(half_y - 1); j <= half_y; j++) {
        float wy = pillow_bilinear_weight((src_y - float(cy + j)) / fs_y);
        int sy = clamp(cy + j, CROP_Y, IMG_H - 1);
        for (int i = -(half_x - 1); i <= half_x; i++) {
            float w = wy * pillow_bilinear_weight((src_x - float(cx + i)) / fs_x);
            int sx = clamp(cx + i, CROP_X, IMG_W - 1);
            y_sum += w * float(luma_at(sx, sy));
            y_wsum += w;
        }
    }
    float y_val = (y_wsum != 0.0) ? (y_sum / y_wsum) : 16.0;
    return yuv_pillow_with_luma(y_val, fx, fy);
}
)##";

//  YUY2 is interleaved rather than planar, so it gets its own accessor and
//  body: a pixel pair is Y1 U Y2 V in four bytes, and which Y depends on the
//  parity of x.
const char *glsl_yuyv_common = R"##(
uvec4 yuyv_at(int x, int y) {
    int i = y * p.strides.x + (x >> 1) * 4;
    uint b0 = uint(src.b[i]), b1 = uint(src.b[i + 1]);
    uint b2 = uint(src.b[i + 2]), b3 = uint(src.b[i + 3]);
    return ((x & 1) != 0) ? uvec4(b2, b1, b3, 255u) : uvec4(b0, b1, b3, 255u);
}
)##";

const char *glsl_yuyv_bilinear = R"##(
uvec4 sample_pixel(float fx, float fy) {
    if (fx < float(CROP_X) || fx >= float(IMG_W)
        || fy < float(CROP_Y) || fy >= float(IMG_H)) {
        return uvec4(16u, 128u, 128u, 255u);
    }
    float xpixel_left = fx - 0.5;
    float ypixel_top  = fy - 0.5;
    int xi = int(floor(xpixel_left));
    int yi = int(floor(ypixel_top));
    float xfrac = xpixel_left - float(xi);
    float yfrac = ypixel_top  - float(yi);
    int x1 = max(xi,     CROP_X);
    int x2 = min(xi + 1, IMG_W - 1);
    int y1 = max(yi,     CROP_Y);
    int y2 = min(yi + 1, IMG_H - 1);

    REAL4 yuv = bilinear4(REAL4(yuyv_at(x1, y1)), REAL4(yuyv_at(x2, y1)),
                          REAL4(yuyv_at(x1, y2)), REAL4(yuyv_at(x2, y2)), xfrac, yfrac);
    return sat_uchar4(vec4(yuv));
}
)##";

const char *glsl_yuyv_nearest = R"##(
uvec4 sample_pixel(float fx, float fy) {
    ivec2 ic = ivec2(int(fx), int(fy));
    return yuyv_at(ic.x, ic.y);
}
)##";

const char *glsl_yuyv_pillow = R"##(
uvec4 sample_pixel(float fx, float fy) {
    if (fx < float(CROP_X) || fx >= float(IMG_W)
        || fy < float(CROP_Y) || fy >= float(IMG_H)) {
        return uvec4(16u, 128u, 128u, 255u);
    }
    float src_x = fx - 0.5;
    float src_y = fy - 0.5;
    int cx = int(floor(src_x));
    int cy = int(floor(src_y));
    float fs_x = max(1.0, FILTER_SCALE_X);
    float fs_y = max(1.0, FILTER_SCALE_Y);
    int half_x = int(ceil(fs_x));
    int half_y = int(ceil(fs_y));
    vec4 sum = vec4(0.0);
    float wsum = 0.0;
    for (int j = -(half_y - 1); j <= half_y; j++) {
        float wy = pillow_bilinear_weight((src_y - float(cy + j)) / fs_y);
        int sy = clamp(cy + j, CROP_Y, IMG_H - 1);
        for (int i = -(half_x - 1); i <= half_x; i++) {
            float w = wy * pillow_bilinear_weight((src_x - float(cx + i)) / fs_x);
            int sx = clamp(cx + i, CROP_X, IMG_W - 1);
            sum += w * vec4(yuyv_at(sx, sy));
            wsum += w;
        }
    }
    if (wsum != 0.0) { sum /= wsum; }
    return sat_uchar4(sum);
}
)##";

//  RGB families. PIXEL_AT is the only difference between RGBA (four bytes,
//  word aligned) and RGB (three bytes at a stride that is not a multiple of
//  four, which is the case that needs 8-bit storage).
const char *glsl_rgba_accessor = R"##(
uvec4 pixel_at(int x, int y) {
    int i = y * p.strides.x + x * 4;
    return uvec4(uint(src.b[i]), uint(src.b[i + 1]), uint(src.b[i + 2]), uint(src.b[i + 3]));
}
)##";

const char *glsl_rgb_accessor = R"##(
uvec4 pixel_at(int x, int y) {
    int i = y * p.strides.x + x * 3;
    return uvec4(uint(src.b[i]), uint(src.b[i + 1]), uint(src.b[i + 2]), 255u);
}
)##";

const char *glsl_gray_accessor = R"##(
uint gray_at(int x, int y) {
    return uint(src.b[y * p.strides.x + x]);
}
)##";

const char *glsl_rgb_bilinear = R"##(
uvec4 sample_pixel(float fx, float fy) {
    if (fx < float(CROP_X) || fx >= float(IMG_W)
        || fy < float(CROP_Y) || fy >= float(IMG_H)) {
        return uvec4(FILL, FILL, FILL, 255u);
    }
    float xpixel_left = fx - 0.5;
    float ypixel_top  = fy - 0.5;
    int xi = int(floor(xpixel_left));
    int yi = int(floor(ypixel_top));
    float xfrac = xpixel_left - float(xi);
    float yfrac = ypixel_top  - float(yi);
    int x1 = max(xi,     CROP_X);
    int x2 = min(xi + 1, IMG_W - 1);
    int y1 = max(yi,     CROP_Y);
    int y2 = min(yi + 1, IMG_H - 1);

    REAL4 v = bilinear4(REAL4(pixel_at(x1, y1)), REAL4(pixel_at(x2, y1)),
                        REAL4(pixel_at(x1, y2)), REAL4(pixel_at(x2, y2)), xfrac, yfrac);
    return sat_uchar4(vec4(v));
}
)##";

const char *glsl_rgb_nearest = R"##(
uvec4 sample_pixel(float fx, float fy) {
    ivec2 ic = ivec2(int(fx), int(fy));
    return pixel_at(ic.x, ic.y);
}
)##";

const char *glsl_rgb_pillow = R"##(
uvec4 sample_pixel(float fx, float fy) {
    if (fx < float(CROP_X) || fx >= float(IMG_W)
        || fy < float(CROP_Y) || fy >= float(IMG_H)) {
        return uvec4(FILL, FILL, FILL, 255u);
    }
    float src_x = fx - 0.5;
    float src_y = fy - 0.5;
    int cx = int(floor(src_x));
    int cy = int(floor(src_y));
    float fs_x = max(1.0, FILTER_SCALE_X);
    float fs_y = max(1.0, FILTER_SCALE_Y);
    int half_x = int(ceil(fs_x));
    int half_y = int(ceil(fs_y));
    vec4 sum = vec4(0.0);
    float wsum = 0.0;
    for (int j = -(half_y - 1); j <= half_y; j++) {
        float wy = pillow_bilinear_weight((src_y - float(cy + j)) / fs_y);
        int sy = clamp(cy + j, CROP_Y, IMG_H - 1);
        for (int i = -(half_x - 1); i <= half_x; i++) {
            float w = wy * pillow_bilinear_weight((src_x - float(cx + i)) / fs_x);
            int sx = clamp(cx + i, CROP_X, IMG_W - 1);
            sum += w * vec4(pixel_at(sx, sy));
            wsum += w;
        }
    }
    if (wsum != 0.0) { sum /= wsum; }
    return sat_uchar4(sum);
}
)##";

//  GRAY8 in stays a single channel all the way through, so its sampler
//  returns a scalar and the output fragments for it are different too.
const char *glsl_gray_bilinear = R"##(
uint sample_gray(float fx, float fy) {
    if (fx < float(CROP_X) || fx >= float(IMG_W)
        || fy < float(CROP_Y) || fy >= float(IMG_H)) {
        return FILL;
    }
    float xpixel_left = clamp(fx - 0.5, float(CROP_X), float(IMG_W - 1));
    float ypixel_top  = clamp(fy - 0.5, float(CROP_Y), float(IMG_H - 1));
    int x1 = int(floor(xpixel_left));
    int y1 = int(floor(ypixel_top));
    float xfrac = xpixel_left - float(x1);
    float yfrac = ypixel_top  - float(y1);
    int x2 = min(x1 + 1, IMG_W - 1);
    int y2 = min(y1 + 1, IMG_H - 1);

    REAL v = bilinear1(REAL(gray_at(x1, y1)), REAL(gray_at(x2, y1)),
                       REAL(gray_at(x1, y2)), REAL(gray_at(x2, y2)), xfrac, yfrac);
    return sat_uchar(float(v));
}
)##";

const char *glsl_gray_nearest = R"##(
uint sample_gray(float fx, float fy) {
    return gray_at(int(fx), int(fy));
}
)##";

const char *glsl_gray_pillow = R"##(
uint sample_gray(float fx, float fy) {
    if (fx < float(CROP_X) || fx >= float(IMG_W)
        || fy < float(CROP_Y) || fy >= float(IMG_H)) {
        return FILL;
    }
    float src_x = fx - 0.5;
    float src_y = fy - 0.5;
    int cx = int(floor(src_x));
    int cy = int(floor(src_y));
    float fs_x = max(1.0, FILTER_SCALE_X);
    float fs_y = max(1.0, FILTER_SCALE_Y);
    int half_x = int(ceil(fs_x));
    int half_y = int(ceil(fs_y));
    float sum = 0.0, wsum = 0.0;
    for (int j = -(half_y - 1); j <= half_y; j++) {
        float wy = pillow_bilinear_weight((src_y - float(cy + j)) / fs_y);
        int sy = clamp(cy + j, CROP_Y, IMG_H - 1);
        for (int i = -(half_x - 1); i <= half_x; i++) {
            float w = wy * pillow_bilinear_weight((src_x - float(cx + i)) / fs_x);
            int sx = clamp(cx + i, CROP_X, IMG_W - 1);
            sum += w * float(gray_at(sx, sy));
            wsum += w;
        }
    }
    if (wsum != 0.0) { sum /= wsum; }
    return sat_uchar(sum);
}
)##";

//  ------------------------------------------------------------ store fragments

const char *glsl_store_rgb = R"##(
void store_pixel(int col, int row, uvec4 v) {
    int i = row * p.strides.w + col * 3;
    dst.b[i]     = uint8_t(v.x);
    dst.b[i + 1] = uint8_t(v.y);
    dst.b[i + 2] = uint8_t(v.z);
}
)##";

const char *glsl_store_rgba = R"##(
void store_pixel(int col, int row, uvec4 v) {
    int i = row * p.strides.w + col * 4;
    dst.b[i]     = uint8_t(v.x);
    dst.b[i + 1] = uint8_t(v.y);
    dst.b[i + 2] = uint8_t(v.z);
    dst.b[i + 3] = uint8_t(v.w);
}
)##";

const char *glsl_store_gray = R"##(
void store_gray(int col, int row, uint v) {
    dst.b[row * p.strides.w + col] = uint8_t(v);
}
)##";

bool
is_yuv(AxVideoFormat format)
{
  switch (format) {
    case AxVideoFormat::NV12:
    case AxVideoFormat::NV16:
    case AxVideoFormat::I420:
    case AxVideoFormat::Y42B:
    case AxVideoFormat::Y444:
    case AxVideoFormat::YUY2:
      return true;
    default:
      return false;
  }
}

//  The chroma subsampling factors the OpenCL passes as uv_div_x / uv_div_y.
bool
chroma_divisors(AxVideoFormat format, int &x, int &y)
{
  switch (format) {
    case AxVideoFormat::NV12:
    case AxVideoFormat::I420:
      x = 2;
      y = 2;
      return true;
    case AxVideoFormat::NV16:
    case AxVideoFormat::Y42B:
      x = 2;
      y = 1;
      return true;
    case AxVideoFormat::Y444:
      x = 1;
      y = 1;
      return true;
    default:
      return false;
  }
}

bool
is_semiplanar(AxVideoFormat format)
{
  return format == AxVideoFormat::NV12 || format == AxVideoFormat::NV16;
}

//  How many buffers this format can actually arrive in, which is not always
//  what the caller asks for: a frame is described by a plane count taken from
//  how it was allocated, and NV12 has no third plane to put anywhere. The
//  OpenCL tolerates the mismatch because an unused kernel argument is still an
//  argument; in GLSL an unused buffer is stripped from the module and every
//  binding after it shifts, so the count has to be right here.
int
buffer_count(AxVideoFormat format, int num_planes)
{
  int most = 1;
  if (is_semiplanar(format)) {
    most = 2;
  } else if (format == AxVideoFormat::I420 || format == AxVideoFormat::Y42B
             || format == AxVideoFormat::Y444) {
    most = 3;
  }
  return std::clamp(num_planes, 1, most);
}

} // namespace

std::string
get_glsl_kernel_utils(bool use_fp16)
{
  //  8-bit storage is what makes every byte-addressed read below legal; it is
  //  required rather than optional because there is no fallback path.
  std::string out = R"##(#version 450
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

)##";
  //  The workgroup is left to the host, which sizes it for the device, as
  //  OpenCL sizes its local work size. One kernel turns on its shape:
  //  runtime2's pillow resize of NV12 fills shared memory a workgroup at a
  //  time, in chunks of 2048 / width rows, between barriers. The rest index by
  //  global invocation and bounds-check.
  out += "layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z = 1) in;\n";
  out += use_fp16 ? glsl_precision_fp16 : glsl_precision_fp32;
  return out;
}

std::string
get_glsl_buffer_declarations(AxVideoFormat format, int num_planes)
{
  return glsl_buffers(buffer_count(format, num_planes));
}

//  The by-value arguments, which every operator spells differently, so the
//  members come from the caller. Only the binding is shared knowledge: it sits
//  after the buffers, and the members must be declared in the order the host
//  binds them, because member index is the argument ordinal.
std::string
get_glsl_params_block(AxVideoFormat format, int num_planes, const std::string &members)
{
  return "\nlayout(std140, binding = "
         + std::to_string(buffer_count(format, num_planes) + 1)
         + ") uniform Params {\n" + members + "} p;\n";
}

//  The sampler bodies name the source geometry through these rather than
//  reaching into the uniform block directly, because the operators do not
//  agree on how it is spelled: resize carries an image_dims vector and a crop
//  origin, colour convert carries a plain width and height and crops nowhere.
//  The pillow filter scales come from here too, because they are the transform
//  matrix's scale terms and an operator that cannot resample has no such
//  matrix. Everything else the samplers touch -- strides, offsets, the colour
//  matrix -- is named the same way by every operator and read straight from p.
std::string
get_glsl_image_description(const GlslImageDescription &d)
{
  return "#define IMG_W  (" + d.width + ")\n" + "#define IMG_H  (" + d.height + ")\n"
         + "#define CROP_X (" + d.crop_x + ")\n" + "#define CROP_Y (" + d.crop_y + ")\n"
         + "#define FILL   (" + d.fill + ")\n" + "#define FILTER_SCALE_X (" + d.filter_scale_x
         + ")\n" + "#define FILTER_SCALE_Y (" + d.filter_scale_y + ")\n";
}

std::string
get_glsl_common_utils()
{
  return glsl_common_utils;
}

//  Returns the accessors and the sampler body for one input format, plus the
//  call site that produces `pixel` (or `gray_pixel`) in main().
kernel_args
get_glsl_input_details(AxVideoFormat format, Interpolation interp, int num_planes)
{
  std::string body;
  std::string call;

  int uv_x = 0, uv_y = 0;
  const int planes = buffer_count(format, num_planes);
  if (format == AxVideoFormat::GRAY8) {
    body = glsl_gray_accessor;
    body += interp == Interpolation::nearest         ? glsl_gray_nearest :
            interp == Interpolation::pillow_bilinear ? glsl_gray_pillow :
                                                       glsl_gray_bilinear;
    call = "    uint gray_pixel = sample_gray(corrected.x, corrected.y);\n";
  } else if (format == AxVideoFormat::YUY2) {
    body = glsl_yuyv_common;
    body += interp == Interpolation::nearest         ? glsl_yuyv_nearest :
            interp == Interpolation::pillow_bilinear ? glsl_yuyv_pillow :
                                                       glsl_yuyv_bilinear;
    call = "    uvec4 pixel = sample_pixel(corrected.x, corrected.y);\n";
  } else if (chroma_divisors(format, uv_x, uv_y)) {
    body = "#define UV_DIV_X " + std::to_string(uv_x) + "\n";
    body += "#define UV_DIV_Y " + std::to_string(uv_y) + "\n";
    body += glsl_luma_accessor;
    if (is_semiplanar(format)) {
      body += planes == 2 ? glsl_chroma_semiplanar_two : glsl_chroma_semiplanar_one;
    } else {
      body += planes == 3 ? glsl_chroma_planar_three :
              planes == 2 ? glsl_chroma_planar_two :
                            glsl_chroma_planar_one;
    }
    body += interp == Interpolation::nearest         ? glsl_yuv_nearest :
            interp == Interpolation::pillow_bilinear ? glsl_yuv_pillow :
                                                       glsl_yuv_bilinear;
    call = "    uvec4 pixel = sample_pixel(corrected.x, corrected.y);\n";
  } else {
    switch (format) {
      case AxVideoFormat::RGBA:
      case AxVideoFormat::RGBx:
      case AxVideoFormat::BGRA:
      case AxVideoFormat::BGRx:
        body = glsl_rgba_accessor;
        break;
      case AxVideoFormat::RGB:
      case AxVideoFormat::BGR:
        body = glsl_rgb_accessor;
        break;
      default:
        throw std::runtime_error("Unsupported input format");
    }
    body += interp == Interpolation::nearest         ? glsl_rgb_nearest :
            interp == Interpolation::pillow_bilinear ? glsl_rgb_pillow :
                                                       glsl_rgb_bilinear;
    call = "    uvec4 pixel = sample_pixel(corrected.x, corrected.y);\n";
  }
  return { "uchar", call, body };
}

std::string
get_glsl_image_declarations(AxVideoFormat format)
{
  if (format != AxVideoFormat::NV12) {
    throw std::runtime_error("Only NV12 can be sampled as images");
  }
  return R"##(
layout(binding = 0) uniform sampler2D luma_tex;
layout(binding = 1) uniform sampler2D chroma_tex;
layout(std430, binding = 2) writeonly buffer OutBuf { uint8_t b[]; } dst;
)##";
}

kernel_args
get_glsl_image_input_details(AxVideoFormat format, Interpolation interp)
{
  int uv_x = 0, uv_y = 0;
  if (format != AxVideoFormat::NV12 || !chroma_divisors(format, uv_x, uv_y)) {
    throw std::runtime_error("Only NV12 can be sampled as images");
  }
  std::string body = "#define UV_DIV_X " + std::to_string(uv_x) + "\n";
  body += "#define UV_DIV_Y " + std::to_string(uv_y) + "\n";
  body += glsl_luma_image_accessor;
  body += glsl_chroma_image_accessor;
  body += interp == Interpolation::nearest         ? glsl_yuv_nearest :
          interp == Interpolation::pillow_bilinear ? glsl_yuv_pillow :
                                                     glsl_yuv_bilinear;
  return { "uchar", "    uvec4 pixel = sample_pixel(corrected.x, corrected.y);\n", body };
}

//  The store, and the conversion in front of it. The normalised forms round to
//  nearest even into a signed char, because the quantisation scale is already
//  folded into the colour matrix; the plain forms truncate.
kernel_args
get_glsl_output_details(AxVideoFormat in_format, AxVideoFormat out_format, bool normalized)
{
  const bool gray_in = in_format == AxVideoFormat::GRAY8;
  const bool gray_out = out_format == AxVideoFormat::GRAY8;

  std::string decl = glsl_color_convert;
  std::string store;
  if (gray_out) {
    decl += glsl_store_gray;
    if (gray_in) {
      //  A gray-to-gray pipeline never builds a colour vector, so the
      //  normalised form applies the single scale and bias directly.
      store = normalized ? "    store_gray(col, row, sat_char_rte_as_uchar("
                           "float(gray_pixel) * p.color_matrix_r0.x + p.color_matrix_r3.x));\n" :
                           "    store_gray(col, row, gray_pixel);\n";
    } else {
      store = normalized ? "    store_gray(col, row, sat_char_rte_as_uchar("
                           "color_convert_float(pixel).x));\n" :
                           "    store_gray(col, row, sat_uchar("
                           "color_convert_float(pixel).x));\n";
    }
  } else {
    const bool three = out_format == AxVideoFormat::RGB || out_format == AxVideoFormat::BGR;
    decl += three ? glsl_store_rgb : glsl_store_rgba;
    const std::string source
        = gray_in ? "uvec4(gray_pixel, gray_pixel, gray_pixel, 255u)" : "pixel";
    store = normalized ? "    store_pixel(col, row, sat_char4_rte_as_uchar4(color_convert_float("
                             + source + ")));\n" :
                         "    store_pixel(col, row, sat_uchar4(color_convert_float("
                             + source + ")));\n";
  }
  return { "uchar", store, decl };
}

//  The border a pixel outside the ROI takes. A YUV input takes neutral chroma,
//  because the colour matrix is about to be applied to it.
std::string
get_glsl_border_write(AxVideoFormat in_format, AxVideoFormat out_format, bool normalized)
{
  const std::string chroma = is_yuv(in_format) ? "128u, 128u" : "border_fill, border_fill";
  const std::string border = "uvec4(border_fill, " + chroma + ", 255u)";
  if (out_format == AxVideoFormat::GRAY8) {
    return normalized ? "        store_gray(col, row, sat_char_rte_as_uchar("
                        "color_convert_float("
                            + border + ").x));\n" :
                        "        store_gray(col, row, sat_uchar("
                        "color_convert_float("
                            + border + ").x));\n";
  }
  return normalized ? "        store_pixel(col, row, sat_char4_rte_as_uchar4("
                      "color_convert_float("
                          + border + ")));\n" :
                      "        store_pixel(col, row, sat_uchar4("
                      "color_convert_float("
                          + border + ")));\n";
}

} // namespace ax_glsl
