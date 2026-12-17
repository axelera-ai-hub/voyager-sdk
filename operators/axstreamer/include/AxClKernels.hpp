// Copyright Axelera AI, 2026
#pragma once

#include <string>

//  Kernel text shared by the classic CL operators and runtime2, which compiles
//  against this directory, so a kernel fix lands in both at once: the OpenCL
//  kernels, and the GLSL bodies the same operators run on Vulkan compute.
//  Plain strings, plus kernel_utils() to join the prelude. A *_name
//  must match its text's __kernel name, or the lookup fails at run time.
namespace ax_cl_kernels
{

//  Perspective transform through a 3x3 homography, passed as the first three
//  rows of a float16 so each row is a float4 dot product.
//  %s slots: 1=input_params, 2=out_type. The input sampler and output code
//  follow it, and close the kernel.
inline constexpr const char *perspective_name = "perspective_kernel_cl";
inline constexpr const char *perspective = R"##(
float2
perspective_transform(int2 coord, float16 perspective_matrix)
{
  const float4 coord_f = (float4)(coord.x + 0.5F, coord.y + 0.5F, 1.0F, 0.0F);
  const float4 x_row = perspective_matrix.s0123;
  const float4 y_row = perspective_matrix.s4567;
  const float4 z_row = perspective_matrix.s89ab;
  const float w = 1.0F / dot(coord_f, z_row);
  const float new_x = dot(coord_f, x_row) * w;
  const float new_y = dot(coord_f, y_row) * w;
  return (float2) (new_x, new_y);
}

__kernel void perspective_kernel_cl(%s__global %s *out, int4 image_dims,
                        int4 strides, int4 offsets, float16 perspective_matrix, float16 color_matrix) {
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (row >= image_dims.w || col >= image_dims.z) {
      return;
    }
    float2 corrected = perspective_transform((int2)(col, row), perspective_matrix);
    image_description img = { .image_dims = image_dims, .strides = strides, .offsets = offsets };
    uchar fill = 0;
)##";

//  The perspective kernel's GLSL uniform members and its body up to the
//  sampler.
inline constexpr const char *perspective_glsl_params = R"##(    ivec4 image_dims;
    ivec4 strides;
    ivec4 offsets;
    vec4  perspective_matrix_r0;
    vec4  perspective_matrix_r1;
    vec4  perspective_matrix_r2;
    vec4  perspective_matrix_r3;
    vec4  color_matrix_r0;
    vec4  color_matrix_r1;
    vec4  color_matrix_r2;
    vec4  color_matrix_r3;
)##";
inline constexpr const char *perspective_glsl = R"##(
void main() {
    int col = int(gl_GlobalInvocationID.x);
    int row = int(gl_GlobalInvocationID.y);
    if (row >= p.image_dims.w || col >= p.image_dims.z) {
        return;
    }
    vec4 coord = vec4(float(col) + 0.5, float(row) + 0.5, 1.0, 0.0);
    float w = 1.0 / dot(coord, p.perspective_matrix_r2);
    vec2 corrected = vec2(dot(coord, p.perspective_matrix_r0) * w,
                          dot(coord, p.perspective_matrix_r1) * w);

)##";

//  Polar transform between cartesian and polar space, in either direction and
//  in a linear or semi-log radius. %s slots: 1=input_params, 2=out_type. The
//  input sampler and output code follow it, and close the kernel.
inline constexpr const char *polar_name = "polar_transform";
inline constexpr const char *polar = R"##(
#undef M_PI
#define M_PI 3.14159265358979323846f

float2 polar_to_cartesian(float start_angle, float rho, float theta, float center_x, float center_y, float max_radius, int linear_polar)
{
    if (linear_polar) {
        rho = rho * max_radius;
    } else {
        rho = exp(rho * log(max_radius + 1.0f)) - 1.0f;
    }
    float x = center_x + rho * cos(theta - start_angle);
    float y = center_y + rho * sin(theta - start_angle);
    return (float2)(x, y);
}

float2 cartesian_to_polar(float start_angle, float x, float y, float center_x, float center_y, float max_radius, int linear_polar)
{
    float dx = x - center_x;
    float dy = y - center_y;
    float rho = sqrt(dx * dx + dy * dy);
    // atan2(0, 0) is the pole, which devices disagree on; take 0 as C does.
    // On the axes the angle is exact, not atan2's: one ulp off pi/2 (Intel's
    // 22.x compiler) puts the column through the centre a whole width away.
    float theta = (dx == 0.0f && dy == 0.0f) ? 0.0f
                : (dx == 0.0f)               ? sign(dy) * (M_PI / 2.0f)
                : (dy == 0.0f)               ? (dx > 0.0f ? 0.0f : M_PI)
                                             : atan2(dy, dx);
    theta -= start_angle;
    // Off the axes atan2 can still come out under start_angle (Intel's, on the
    // diagonal); a pixel that close is on the seam, not past it.
    if (theta < 0.0f) theta = (theta > -1.0e-5f) ? 0.0f : theta + 2.0f * (float)M_PI;
    if (linear_polar) {
        rho = rho / max_radius;
    } else {
        rho = log(rho + 1.0f) / log(max_radius + 1.0f);
    }
    return (float2)(rho, theta);
}

float2 transform_coordinates(int row, int col, int in_width, int in_height, int out_width, int out_height,
                             float center_x, float center_y, float max_radius, int inverse, int linear_polar,
                             float start_angle, int rotate180)
{
    float2 src_coords;
    if (!inverse) {
        // Polar to cartesian (unwrap polar image back to cartesian)
        float rho = (float)row / (float)(out_height - 1);
        float theta = (float)col / (float)(out_width - 1) * 2.0f * (float)M_PI;
        if (rotate180) {
            rho = 1.0f - rho;
            theta += (float)M_PI;
            if (theta >= 2.0f * (float)M_PI) theta -= 2.0f * (float)M_PI;
        }
        src_coords = polar_to_cartesian(start_angle, rho, theta, center_x * in_width, center_y * in_height, max_radius, linear_polar);
    } else {
        // Cartesian to polar (wrap cartesian image to polar)
        float2 polar = cartesian_to_polar(start_angle, (float)col, (float)row, center_x * out_width, center_y * out_height, max_radius, linear_polar);
        float theta_norm = polar.y / (2.0f * (float)M_PI);
        src_coords.x = theta_norm * (in_width - 1);
        src_coords.y = polar.x * (in_height - 1);
        if (rotate180) {
            src_coords.x = in_width - 1 - src_coords.x;
            src_coords.y = in_height - 1 - src_coords.y;
        }
    }
    return src_coords;
}

__kernel void polar_transform(%s__global %s *out, int4 image_dims,
    int4 strides, int4 offsets, float center_x, float center_y, float max_radius,
    int inverse, int linear_polar, float start_angle, int rotate180, float16 color_matrix)
{
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (row >= image_dims.w || col >= image_dims.z) {
      return;
    }
    float2 corrected = transform_coordinates(row, col, image_dims.x, image_dims.y, image_dims.z,
        image_dims.w, center_x, center_y, max_radius, inverse, linear_polar, start_angle, rotate180);
    image_description img = { .image_dims = image_dims, .strides = strides, .offsets = offsets };
    uchar fill = 0;
)##";

//  The polar kernel's GLSL uniform members, in the OpenCL argument order, and
//  its body up to the sampler: the coordinate mapping and the top of main().
inline constexpr const char *polar_glsl_params = R"##(    ivec4 image_dims;
    ivec4 strides;
    ivec4 offsets;
    float center_x;
    float center_y;
    float max_radius;
    int   inverse;
    int   linear_polar;
    float start_angle;
    int   rotate180;
    vec4  color_matrix_r0;
    vec4  color_matrix_r1;
    vec4  color_matrix_r2;
    vec4  color_matrix_r3;
)##";
inline constexpr const char *polar_glsl = R"##(
#define AX_PI 3.14159265358979323846

vec2 polar_to_cartesian(float rho, float theta, float center_x, float center_y) {
    //  Linear, or semi-log in the radius.
    rho = (p.linear_polar != 0) ? rho * p.max_radius
                                : exp(rho * log(p.max_radius + 1.0)) - 1.0;
    return vec2(center_x + rho * cos(theta - p.start_angle),
                center_y + rho * sin(theta - p.start_angle));
}

vec2 cartesian_to_polar(float x, float y, float center_x, float center_y) {
    float dx = x - center_x;
    float dy = y - center_y;
    float rho = sqrt(dx * dx + dy * dy);
    //  GLSL leaves atan(0, 0) undefined: the pole takes 0, as C and the OpenCL do.
    //  On the axes the angle is exact, not atan's: an atan one ulp under pi/2
    //  (AMD's) puts the column under the centre on the far side of a
    //  start_angle of pi/2, a whole image width away.
    float theta = ((dx == 0.0 && dy == 0.0) ? 0.0
                   : (dx == 0.0)            ? sign(dy) * (AX_PI / 2.0)
                   : (dy == 0.0)            ? (dx > 0.0 ? 0.0 : AX_PI)
                                            : atan(dy, dx))
                  - p.start_angle;
    //  Off the axes atan can still come out under start_angle (Intel's, by more
    //  than 1e-6 on the diagonal); a pixel that close is on the seam, not past it.
    if (theta < 0.0) {
        theta = (theta > -1.0e-5) ? 0.0 : theta + 2.0 * AX_PI;
    }
    rho = (p.linear_polar != 0) ? rho / p.max_radius
                                : log(rho + 1.0) / log(p.max_radius + 1.0);
    return vec2(rho, theta);
}

vec2 transform_coordinates(int row, int col) {
    if (p.inverse == 0) {
        //  Polar to cartesian: unwrap a polar image back to cartesian.
        float rho = float(row) / float(p.image_dims.w - 1);
        float theta = float(col) / float(p.image_dims.z - 1) * 2.0 * AX_PI;
        if (p.rotate180 != 0) {
            rho = 1.0 - rho;
            theta += AX_PI;
            if (theta >= 2.0 * AX_PI) {
                theta -= 2.0 * AX_PI;
            }
        }
        return polar_to_cartesian(rho, theta, p.center_x * float(p.image_dims.x),
            p.center_y * float(p.image_dims.y));
    }
    //  Cartesian to polar: wrap a cartesian image to polar.
    vec2 polar = cartesian_to_polar(float(col), float(row),
        p.center_x * float(p.image_dims.z), p.center_y * float(p.image_dims.w));
    vec2 src_coords = vec2(polar.y / (2.0 * AX_PI) * float(p.image_dims.x - 1),
        polar.x * float(p.image_dims.y - 1));
    if (p.rotate180 != 0) {
        src_coords = vec2(float(p.image_dims.x - 1), float(p.image_dims.y - 1)) - src_coords;
    }
    return src_coords;
}

void main() {
    int col = int(gl_GlobalInvocationID.x);
    int row = int(gl_GlobalInvocationID.y);
    if (row >= p.image_dims.w || col >= p.image_dims.z) {
        return;
    }
    vec2 corrected = transform_coordinates(row, col);

)##";

//  Brown-Conrady barrel correction: samples at the distorted coordinate of
//  each output pixel. The five coefficients k1 k2 p1 p2 k3 travel by value, as
//  a float8. %s slots: 1=input_params, 2=out_type. The input sampler and
//  output code follow it, and close the kernel.
inline constexpr const char *barrel_name = "barrel_correct_cl";
inline constexpr const char *barrel = R"##(
float2
barrel_distortion_correction(float x, float y,
    float2 focal, float2 centre, float4 new_camera_props, float8 coeffs)
{
    const float k1 = coeffs.s0;
    const float k2 = coeffs.s1;
    const float p1 = coeffs.s2;
    const float p2 = coeffs.s3;
    const float k3 = coeffs.s4;
    const float fx_new = new_camera_props.x;
    const float fy_new = new_camera_props.y;
    const float cx_new = new_camera_props.z;
    const float cy_new = new_camera_props.w;
    const float2 new_xy = (float2)(x - cx_new, y - cy_new) / (float2)(fx_new, fy_new);
    const float x_n = new_xy.x;
    const float y_n = new_xy.y;
    const float r2 = x_n * x_n + y_n * y_n;
    const float r4 = r2 * r2;
    const float r6 = r4 * r2;
    const float radial = 1.0f + k1 * r2 + k2 * r4 + k3 * r6;
    const float2 tangential = (float2)(
        2.0f * p1 * x_n * y_n + p2 * (r2 + 2.0f * x_n * x_n),
        p1 * (r2 + 2.0f * y_n * y_n) + 2.0f * p2 * x_n * y_n);
    const float2 distorted = mad(radial, new_xy, tangential);
    return mad(focal, distorted, centre);
}

__kernel void barrel_correct_cl(%s__global %s *out, int4 image_dims,
    int4 strides, int4 offsets, float x_scale, float y_scale,
    float4 camera_props, float4 new_camera_props, float8 coeffs, float16 color_matrix)
{
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (row >= image_dims.w || col >= image_dims.z) {
      return;
    }
    float x = (col + 0.5F) * x_scale;
    float y = (row + 0.5F) * y_scale;
    float2 focal = camera_props.xy;
    float2 centre = camera_props.zw;
    float2 corrected = barrel_distortion_correction(x, y, focal, centre, new_camera_props, coeffs);
    image_description img = { .image_dims = image_dims, .strides = strides, .offsets = offsets };
    uchar fill = 0;
)##";

//  The barrel kernel's GLSL uniform members and its body up to the sampler.
//  std140 has no float8, so the coefficients arrive as two vec4s, and the call
//  site splits them: one argument more than the OpenCL takes.
inline constexpr const char *barrel_glsl_params = R"##(    ivec4 image_dims;
    ivec4 strides;
    ivec4 offsets;
    float x_scale;
    float y_scale;
    vec4  camera_props;
    vec4  new_camera_props;
    vec4  coeffs_lo;
    vec4  coeffs_hi;
    vec4  color_matrix_r0;
    vec4  color_matrix_r1;
    vec4  color_matrix_r2;
    vec4  color_matrix_r3;
)##";
inline constexpr const char *barrel_glsl = R"##(
void main() {
    int col = int(gl_GlobalInvocationID.x);
    int row = int(gl_GlobalInvocationID.y);
    if (row >= p.image_dims.w || col >= p.image_dims.z) {
        return;
    }
    float k1 = p.coeffs_lo.x, k2 = p.coeffs_lo.y;
    float p1 = p.coeffs_lo.z, p2 = p.coeffs_lo.w;
    float k3 = p.coeffs_hi.x;
    vec2 focal = p.camera_props.xy;
    vec2 centre = p.camera_props.zw;
    vec2 new_focal = p.new_camera_props.xy;
    vec2 new_centre = p.new_camera_props.zw;

    float x = (float(col) + 0.5) * p.x_scale;
    float y = (float(row) + 0.5) * p.y_scale;
    vec2 new_xy = (vec2(x, y) - new_centre) / new_focal;
    float x_n = new_xy.x, y_n = new_xy.y;
    float r2 = x_n * x_n + y_n * y_n;
    float r4 = r2 * r2;
    float r6 = r4 * r2;
    float radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
    vec2 tangential = vec2(
        2.0 * p1 * x_n * y_n + p2 * (r2 + 2.0 * x_n * x_n),
        p1 * (r2 + 2.0 * y_n * y_n) + 2.0 * p2 * x_n * y_n);
    vec2 distorted = radial * new_xy + tangential;
    vec2 corrected = focal * distorted + centre;

)##";

//  Colour conversion, sampled nearest through an affine matrix whose third
//  row is always {0,0,1}, so there is no perspective divide.
//  %s slots: 1=input_params, 2=out_type. The input sampler and output code
//  follow it, and close the kernel.
inline constexpr const char *color_convert_name = "color_convert_cl";
inline constexpr const char *color_convert = R"##(
__kernel void color_convert_cl(%s__global %s *out, int width, int height,
                               int4 strides, int4 offsets,
                               float16 color_matrix, float16 transform_matrix) {
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (row >= height || col >= width) {
        return;
    }
    const float col_c = col + 0.5f, row_c = row + 0.5f;
    float2 corrected = (float2)(
        transform_matrix.s0 * col_c + transform_matrix.s1 * row_c + transform_matrix.s2,
        transform_matrix.s4 * col_c + transform_matrix.s5 * row_c + transform_matrix.s6
    );
    //  The VA-API image sampler bounds its reads by img and fills outside it;
    //  the buffer samplers here read neither.
    image_description img = { .image_dims = (int4)(width, height, width, height),
                              .strides = strides, .offsets = offsets };
    uchar fill = 0;
)##";

//  The colour-convert kernel's GLSL uniform members and its body up to the
//  sampler.
inline constexpr const char *color_convert_glsl_params = R"##(    int   width;
    int   height;
    ivec4 strides;
    ivec4 offsets;
    vec4  color_matrix_r0;
    vec4  color_matrix_r1;
    vec4  color_matrix_r2;
    vec4  color_matrix_r3;
    vec4  transform_matrix_r0;
    vec4  transform_matrix_r1;
    vec4  transform_matrix_r2;
    vec4  transform_matrix_r3;
)##";
inline constexpr const char *color_convert_glsl = R"##(
void main() {
    int col = int(gl_GlobalInvocationID.x);
    int row = int(gl_GlobalInvocationID.y);
    if (row >= p.height || col >= p.width) {
        return;
    }
    float col_c = float(col) + 0.5;
    float row_c = float(row) + 0.5;
    vec2 corrected = vec2(
        p.transform_matrix_r0.x * col_c + p.transform_matrix_r0.y * row_c
            + p.transform_matrix_r0.z,
        p.transform_matrix_r1.x * col_c + p.transform_matrix_r1.y * row_c
            + p.transform_matrix_r1.z);

)##";

//  The prelude every resize-family program starts from: the precision
//  typedefs, then the bilinear, nearest and pillow samplers for each input
//  format. kernel_utils() joins one precision_* and every utils part, in order.
inline constexpr const char *precision_fp32 = R"##(
typedef float  REAL;
typedef float2 REAL2;
typedef float4 REAL4;
typedef float16 REAL16;
#define CONVERT_REAL4(x)  convert_float4(x)
#define CONVERT_REAL2(x)  convert_float2(x)
#define CONVERT_REAL(x)   convert_float(x)
)##";

inline constexpr const char *precision_fp16 = R"##(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef half   REAL;
typedef half2  REAL2;
typedef half4  REAL4;
typedef half16 REAL16;
#define CONVERT_REAL4(x)  convert_half4(x)
#define CONVERT_REAL2(x)  convert_half2(x)
#define CONVERT_REAL(x)   convert_half(x)
)##";

//  Parts, not one string: MSVC caps a single literal at 16,380 bytes (C2026)
//  and silently truncates past it, so keep each part well clear of that.
inline constexpr const char *utils[] = {
  R"##(

#define advance_uchar_ptr(ptr, offset) ((__global uchar *)ptr + offset)
#define advance_uchar2_ptr(ptr, offset) ((__global uchar2 *)((__global uchar *)ptr + offset))
#define advance_uchar3_ptr(ptr, offset) ((__global uchar3 *)((__global uchar *)ptr + offset))
#define advance_uchar4_ptr(ptr, offset) ((__global uchar4 *)((__global uchar *)ptr + offset))

REAL4 bilinear(REAL4 p00, REAL4 p01, REAL4 p10, REAL4 p11, float xfrac, float yfrac) {
    REAL4 i1 = floor(mix(p00, p01, (REAL)xfrac) + (REAL)0.5f);
    REAL4 i2 = floor(mix(p10, p11, (REAL)xfrac) + (REAL)0.5f);
    return floor(mix(i1, i2, (REAL)yfrac) + (REAL)0.5f);
}

REAL bilinear1(REAL p00, REAL p01, REAL p10, REAL p11, float xfrac, float yfrac) {
    REAL i1 = floor(mix(p00, p01, (REAL)xfrac) + (REAL)0.5f);
    REAL i2 = floor(mix(p10, p11, (REAL)xfrac) + (REAL)0.5f);
    return floor(mix(i1, i2, (REAL)yfrac) + (REAL)0.5f);
}

REAL2 bilinear2(REAL2 p00, REAL2 p01, REAL2 p10, REAL2 p11, float xfrac, float yfrac) {
    REAL2 i1 = floor(mix(p00, p01, (REAL)xfrac) + (REAL2)(0.5f));
    REAL2 i2 = floor(mix(p10, p11, (REAL)xfrac) + (REAL2)(0.5f));
    return floor(mix(i1, i2, (REAL)yfrac) + (REAL2)(0.5f));
}

typedef struct image_description {
    int4 image_dims;
    int4 strides;
    int4 offsets;
    int2 crop;
} image_description;


#define NV12_READ(x, y, p, stride) CONVERT_REAL2(p[y * stride + x])

uchar4 nv_semiplanar_sampler_two_plane(__global const uchar *y_image, __global const uchar *uv_image, float fx, float fy, const image_description *img, uchar fill, int uv_div_x, int uv_div_y) {
  if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
    return (uchar4)(16, 128, 128, 255);
  }
  float xpixel_left = fx - 0.5f;
  float ypixel_top = fy - 0.5f;

  int xi = (int)floor(xpixel_left);
  int yi = (int)floor(ypixel_top);
  float xfrac = xpixel_left - xi;
  float yfrac = ypixel_top - yi;

  int x1 = max(xi,     img->crop.x);
  int x2 = min(xi + 1, img->image_dims.x - 1);
  int y1 = max(yi,     img->crop.y);
  int y2 = min(yi + 1, img->image_dims.y - 1);

  int ystride = img->strides.x;
  REAL y00 = CONVERT_REAL(y_image[y1 * ystride + x1]);
  REAL y01 = CONVERT_REAL(y_image[y1 * ystride + x2]);
  REAL y10 = CONVERT_REAL(y_image[y2 * ystride + x1]);
  REAL y11 = CONVERT_REAL(y_image[y2 * ystride + x2]);
  REAL y_val = bilinear1(y00, y01, y10, y11, xfrac, yfrac);

  //  Each luma tap takes the chroma sample that covers it, with the luma's
  //  weights: what converting at full size and then resizing gives, as OpenCV
  //  does. Chroma interpolated on its own grid lands half a luma pixel off that.
  int ux1 = x1 / uv_div_x;
  int uy1 = y1 / uv_div_y;
  int ux2 = x2 / uv_div_x;
  int uy2 = y2 / uv_div_y;

  __global uchar2 *in_uv2 = (__global uchar2 *)uv_image;
  int uvstride = img->strides.y / 2;
  REAL2 uv00 = NV12_READ(ux1, uy1, in_uv2, uvstride);
  REAL2 uv01 = NV12_READ(ux2, uy1, in_uv2, uvstride);
  REAL2 uv10 = NV12_READ(ux1, uy2, in_uv2, uvstride);
  REAL2 uv11 = NV12_READ(ux2, uy2, in_uv2, uvstride);
  REAL2 uv_val = bilinear2(uv00, uv01, uv10, uv11, xfrac, yfrac);

  return convert_uchar4_sat((float4)((float)y_val, (float)uv_val.x, (float)uv_val.y, 255.0f));
}

uchar4 nv12_sampler_two_plane(__global const uchar *y_image, __global const uchar *uv_image, float fx, float fy, const image_description *img, uchar fill) {
  return nv_semiplanar_sampler_two_plane(y_image, uv_image, fx, fy, img, fill, 2, 2);
}

uchar4 nv12_sampler(__global const uchar *y_image, float fx, float fy, const image_description *img, uchar fill) {
  return nv12_sampler_two_plane(y_image, y_image + img->offsets.y, fx, fy, img, fill);
}

uchar4 nv16_sampler_two_plane(__global const uchar *y_image, __global const uchar *uv_image, float fx, float fy, const image_description *img, uchar fill) {
  return nv_semiplanar_sampler_two_plane(y_image, uv_image, fx, fy, img, fill, 2, 1);
}

uchar4 nv16_sampler(__global const uchar *y_image, float fx, float fy, const image_description *img, uchar fill) {
  return nv16_sampler_two_plane(y_image, y_image + img->offsets.y, fx, fy, img, fill);
}

)##",
  R"##(
#define I420_READ(x, y, pu, pv, ustride, vstride) CONVERT_REAL2((uchar2)(pu[y * ustride + x], pv[y * vstride + x]))

uchar4 yuv_planar_bilinear_three_plane(__global const uchar *y_image, __global const uchar *u_image, __global const uchar *v_image, float fx, float fy, const image_description *img, uchar fill, int uv_div_x, int uv_div_y) {
  if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
    return (uchar4)(16, 128, 128, 255);
  }
  float xpixel_left = fx - 0.5f;
  float ypixel_top = fy - 0.5f;

  int xi = (int)floor(xpixel_left);
  int yi = (int)floor(ypixel_top);
  float xfrac = xpixel_left - xi;
  float yfrac = ypixel_top - yi;

  int x1 = max(xi,     img->crop.x);
  int x2 = min(xi + 1, img->image_dims.x - 1);
  int y1 = max(yi,     img->crop.y);
  int y2 = min(yi + 1, img->image_dims.y - 1);

  int ystride = img->strides.x;
  REAL y00 = CONVERT_REAL(y_image[y1 * ystride + x1]);
  REAL y01 = CONVERT_REAL(y_image[y1 * ystride + x2]);
  REAL y10 = CONVERT_REAL(y_image[y2 * ystride + x1]);
  REAL y11 = CONVERT_REAL(y_image[y2 * ystride + x2]);
  REAL y_val = bilinear1(y00, y01, y10, y11, xfrac, yfrac);

  //  Per luma tap, as in nv_semiplanar_sampler_two_plane.
  int ux1 = x1 / uv_div_x;
  int uy1 = y1 / uv_div_y;
  int ux2 = x2 / uv_div_x;
  int uy2 = y2 / uv_div_y;

  REAL2 uv00 = I420_READ(ux1, uy1, u_image, v_image, img->strides.y, img->strides.z);
  REAL2 uv01 = I420_READ(ux2, uy1, u_image, v_image, img->strides.y, img->strides.z);
  REAL2 uv10 = I420_READ(ux1, uy2, u_image, v_image, img->strides.y, img->strides.z);
  REAL2 uv11 = I420_READ(ux2, uy2, u_image, v_image, img->strides.y, img->strides.z);
  REAL2 uv_val = bilinear2(uv00, uv01, uv10, uv11, xfrac, yfrac);

  return convert_uchar4_sat((float4)((float)y_val, (float)uv_val.x, (float)uv_val.y, 255.0f));
}

// I420 three-plane: Y in y_image, U in u_image, V in v_image (all offsets = 0).
uchar4 i420_sampler_three_plane(__global const uchar *y_image, __global const uchar *u_image, __global const uchar *v_image, float fx, float fy, const image_description *img, uchar fill) {
  return yuv_planar_bilinear_three_plane(y_image, u_image, v_image, fx, fy, img, fill, 2, 2);
}

// I420 two-plane: Y in y_image, U+V back-to-back in uv_image.
// U starts at offset 0; V starts at offsets.z within uv_image.
uchar4 i420_sampler_two_plane(__global const uchar *y_image, __global const uchar *uv_image, float fx, float fy, const image_description *img, uchar fill) {
  return i420_sampler_three_plane(y_image, uv_image, uv_image + img->offsets.z, fx, fy, img, fill);
}

uchar4 i420_sampler(__global const uchar *y_image, float fx, float fy, const image_description *img, uchar fill) {
  return i420_sampler_three_plane(y_image, y_image + img->offsets.y, y_image + img->offsets.z, fx, fy, img, fill);
}

uchar4 y444_sampler_three_plane(__global const uchar *y_image, __global const uchar *u_image, __global const uchar *v_image, float fx, float fy, const image_description *img, uchar fill) {
  return yuv_planar_bilinear_three_plane(y_image, u_image, v_image, fx, fy, img, fill, 1, 1);
}

uchar4 y444_sampler_two_plane(__global const uchar *y_image, __global const uchar *uv_image, float fx, float fy, const image_description *img, uchar fill) {
  return y444_sampler_three_plane(y_image, uv_image, uv_image + img->offsets.z, fx, fy, img, fill);
}

uchar4 y444_sampler(__global const uchar *y_image, float fx, float fy, const image_description *img, uchar fill) {
  return y444_sampler_three_plane(y_image, y_image + img->offsets.y, y_image + img->offsets.z, fx, fy, img, fill);
}

uchar4 y42b_sampler_three_plane(__global const uchar *y_image, __global const uchar *u_image, __global const uchar *v_image, float fx, float fy, const image_description *img, uchar fill) {
  return yuv_planar_bilinear_three_plane(y_image, u_image, v_image, fx, fy, img, fill, 2, 1);
}

uchar4 y42b_sampler_two_plane(__global const uchar *y_image, __global const uchar *uv_image, float fx, float fy, const image_description *img, uchar fill) {
  return y42b_sampler_three_plane(y_image, uv_image, uv_image + img->offsets.z, fx, fy, img, fill);
}

uchar4 y42b_sampler(__global const uchar *y_image, float fx, float fy, const image_description *img, uchar fill) {
  return y42b_sampler_three_plane(y_image, y_image + img->offsets.y, y_image + img->offsets.z, fx, fy, img, fill);
}

uchar4 yuyv_sampler(__global const uchar *in, float fx, float fy, const image_description *img, uchar fill) {
  __global const uchar4 *in4 = (__global const uchar4 *)in;
  if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
    return (uchar4)(16, 128, 128, 255);
  }
  float xpixel_left = fx - 0.5f;
  float ypixel_top = fy - 0.5f;

  int xi = (int)floor(xpixel_left);
  int yi = (int)floor(ypixel_top);
  float xfrac = xpixel_left - xi;
  float yfrac = ypixel_top - yi;

  int x1 = max(xi,     img->crop.x);
  int x2 = min(xi + 1, img->image_dims.x - 1);
  int y1 = max(yi,     img->crop.y);
  int y2 = min(yi + 1, img->image_dims.y - 1);

  int stride = img->strides.x / sizeof(uchar4);
  // Each YUYV pixel pair is stored as Y1 U Y2 V
  int idx1 = y1 * stride + (x1 >> 1);
  int idx2 = y1 * stride + (x2 >> 1);
  int idx3 = y2 * stride + (x1 >> 1);
  int idx4 = y2 * stride + (x2 >> 1);

  REAL4 p00 = CONVERT_REAL4(in4[idx1]);
  REAL4 p01 = CONVERT_REAL4(in4[idx2]);
  REAL4 p10 = CONVERT_REAL4(in4[idx3]);
  REAL4 p11 = CONVERT_REAL4(in4[idx4]);

  // Select correct Y and UV values based on even/odd position
  REAL4 in00 = (x1 & 1) ? (REAL4)(p00.z, p00.y, p00.w, 255) : (REAL4)(p00.x, p00.y, p00.w, 255);
  REAL4 in01 = (x2 & 1) ? (REAL4)(p01.z, p01.y, p01.w, 255) : (REAL4)(p01.x, p01.y, p01.w, 255);
  REAL4 in10 = (x1 & 1) ? (REAL4)(p10.z, p10.y, p10.w, 255) : (REAL4)(p10.x, p10.y, p10.w, 255);
  REAL4 in11 = (x2 & 1) ? (REAL4)(p11.z, p11.y, p11.w, 255) : (REAL4)(p11.x, p11.y, p11.w, 255);

  REAL4 yuv = bilinear(in00, in01, in10, in11, xfrac, yfrac);
  return convert_uchar4_sat(yuv);
}

uchar gray8_sampler_bl(__global const uchar *image, float fx, float fy, const image_description *img, uchar fill) {
    if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
      return fill;
    }
    float xpixel_left = clamp(fx - 0.5f, (float)img->crop.x, (float)(img->image_dims.x - 1));
    float ypixel_top = clamp(fy - 0.5f, (float)img->crop.y, (float)(img->image_dims.y - 1));

    int x1 = (int)floor(xpixel_left);
    int y1 = (int)floor(ypixel_top);

    float xfrac = xpixel_left - x1;
    float yfrac = ypixel_top - y1;

    int x2 = min(x1 + 1, img->image_dims.x - 1);
    int y2 = min(y1 + 1, img->image_dims.y - 1);


    REAL p00 = (REAL)image[y1 * img->strides.x + x1];
    REAL p01 = (REAL)image[y1 * img->strides.x + x2];
    REAL p10 = (REAL)image[y2 * img->strides.x + x1];
    REAL p11 = (REAL)image[y2 * img->strides.x + x2];

    REAL i1 = floor(mix(p00, p01, (REAL)xfrac) + (REAL)0.5f);
    REAL i2 = floor(mix(p10, p11, (REAL)xfrac) + (REAL)0.5f);
    REAL value = floor(mix(i1, i2, (REAL)yfrac) + (REAL)0.5f);

    return convert_uchar_sat(value);
}

uchar4 rgba_sampler_bl(__global const uchar *image, float fx, float fy, const image_description *img, uchar fill) {
    __global const uchar4 *image4 = (__global const uchar4 *)image;
    if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
      return (uchar4)(fill, fill, fill, 255);
    }
    float xpixel_left = fx - 0.5f;
    float ypixel_top = fy - 0.5f;

    int xi = (int)floor(xpixel_left);
    int yi = (int)floor(ypixel_top);
    float xfrac = xpixel_left - xi;
    float yfrac = ypixel_top - yi;

    int x1 = max(xi,     img->crop.x);
    int x2 = min(xi + 1, img->image_dims.x - 1);
    int y1 = max(yi,     img->crop.y);
    int y2 = min(yi + 1, img->image_dims.y - 1);

    int stride = img->strides.x / sizeof(uchar4);
    REAL4 p00 = CONVERT_REAL4(image4[y1 * stride + x1]);
    REAL4 p01 = CONVERT_REAL4(image4[y1 * stride + x2]);
    REAL4 p10 = CONVERT_REAL4(image4[y2 * stride + x1]);
    REAL4 p11 = CONVERT_REAL4(image4[y2 * stride + x2]);

    REAL4 i1 = floor(mix(p00, p01, (REAL)xfrac) + (REAL)0.5f);
    REAL4 i2 = floor(mix(p10, p11, (REAL)xfrac) + (REAL)0.5f);
    uchar4 result = convert_uchar4_sat(floor(mix(i1, i2, (REAL)yfrac) + (REAL)0.5f));
    return result;
}

)##",
  R"##(

uchar4 rgb_sampler_bl(__global const uchar *image, float fx, float fy, const image_description *img, uchar fill) {
    if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
      return (uchar4)(fill, fill, fill, 255);
    }
    float xpixel_left = fx - 0.5f;
    float ypixel_top = fy - 0.5f;

    int xi = (int)floor(xpixel_left);
    int yi = (int)floor(ypixel_top);
    float xfrac = xpixel_left - xi;
    float yfrac = ypixel_top - yi;

    int x1 = max(xi,     img->crop.x);
    int x2 = min(xi + 1, img->image_dims.x - 1);
    int y1 = max(yi,     img->crop.y);
    int y2 = min(yi + 1, img->image_dims.y - 1);

    int stride = img->strides.x;
    __global const uchar * p_in = advance_uchar_ptr(image, y1 * stride);
    REAL4 p00 = CONVERT_REAL4((uchar4)(vload3(x1, p_in), 255));
    REAL4 p01 = CONVERT_REAL4((uchar4)(vload3(x2, p_in), 255));
    p_in = advance_uchar_ptr(image, y2 * stride);
    REAL4 p10 = CONVERT_REAL4((uchar4)(vload3(x1, p_in), 255));
    REAL4 p11 = CONVERT_REAL4((uchar4)(vload3(x2, p_in), 255));

    REAL4 i1 = floor(mix(p00, p01, (REAL)xfrac) + (REAL)0.5f);
    REAL4 i2 = floor(mix(p10, p11, (REAL)xfrac) + (REAL)0.5f);
    uchar4 result = convert_uchar4_sat(floor(mix(i1, i2, (REAL)yfrac) + (REAL)0.5f));
    return result;
}

float4 color_convert_float(uchar4 pixel, float16 matrix) {
    float4 in_pixel = convert_float4(pixel);
    float4 color = mad(in_pixel.x, matrix.s0123, mad(in_pixel.y, matrix.s4567, mad(in_pixel.z, matrix.s89ab, matrix.scdef)));
    color.w = in_pixel.w;
    return color;
}

float pillow_bilinear_weight(float x) {
    return max(0.0f, 1.0f - fabs(x));
}

uchar4 rgba_sampler_pb(__global const uchar *image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
    if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
        return (uchar4)(fill, fill, fill, 255);
    }
    float src_x = fx - 0.5f;
    float src_y = fy - 0.5f;
    int cx = (int)floor(src_x);
    int cy = (int)floor(src_y);
    float fs_x = max(1.0f, filter_scale_x);
    float fs_y = max(1.0f, filter_scale_y);
    int half_x = (int)ceil(fs_x);
    int half_y = (int)ceil(fs_y);
    int stride = img->strides.x / 4;
    __global const uchar4 *image4 = (__global const uchar4 *)image;
    float4 sum = (float4)(0.0f);
    float wsum = 0.0f;
    for (int j = -(half_y - 1); j <= half_y; j++) {
        float wy = pillow_bilinear_weight((src_y - (float)(cy + j)) / fs_y);
        int sy = clamp(cy + j, img->crop.y, img->image_dims.y - 1);
        for (int i = -(half_x - 1); i <= half_x; i++) {
            float w = wy * pillow_bilinear_weight((src_x - (float)(cx + i)) / fs_x);
            int sx = clamp(cx + i, img->crop.x, img->image_dims.x - 1);
            sum += w * convert_float4(image4[sy * stride + sx]);
            wsum += w;
        }
    }
    if (wsum != 0.0f) sum /= wsum;
    return convert_uchar4_sat(sum);
}

uchar4 rgb_sampler_pb(__global const uchar *image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
    if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
        return (uchar4)(fill, fill, fill, 255);
    }
    float src_x = fx - 0.5f;
    float src_y = fy - 0.5f;
    int cx = (int)floor(src_x);
    int cy = (int)floor(src_y);
    float fs_x = max(1.0f, filter_scale_x);
    float fs_y = max(1.0f, filter_scale_y);
    int half_x = (int)ceil(fs_x);
    int half_y = (int)ceil(fs_y);
    int stride = img->strides.x;
    float4 sum = (float4)(0.0f);
    float wsum = 0.0f;
    for (int j = -(half_y - 1); j <= half_y; j++) {
        float wy = pillow_bilinear_weight((src_y - (float)(cy + j)) / fs_y);
        int sy = clamp(cy + j, img->crop.y, img->image_dims.y - 1);
        __global const uchar *p_in = advance_uchar_ptr(image, sy * stride);
        for (int i = -(half_x - 1); i <= half_x; i++) {
            float w = wy * pillow_bilinear_weight((src_x - (float)(cx + i)) / fs_x);
            int sx = clamp(cx + i, img->crop.x, img->image_dims.x - 1);
            float4 px = convert_float4((uchar4)(vload3(sx, p_in), 255));
            sum += w * px;
            wsum += w;
        }
    }
    if (wsum != 0.0f) sum /= wsum;
    return convert_uchar4_sat(sum);
}

uchar gray8_sampler_pb(__global const uchar *image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
    if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
        return fill;
    }
    float src_x = fx - 0.5f;
    float src_y = fy - 0.5f;
    int cx = (int)floor(src_x);
    int cy = (int)floor(src_y);
    float fs_x = max(1.0f, filter_scale_x);
    float fs_y = max(1.0f, filter_scale_y);
    int half_x = (int)ceil(fs_x);
    int half_y = (int)ceil(fs_y);
    float sum = 0.0f, wsum = 0.0f;
    for (int j = -(half_y - 1); j <= half_y; j++) {
        float wy = pillow_bilinear_weight((src_y - (float)(cy + j)) / fs_y);
        int sy = clamp(cy + j, img->crop.y, img->image_dims.y - 1);
        for (int i = -(half_x - 1); i <= half_x; i++) {
            float w = wy * pillow_bilinear_weight((src_x - (float)(cx + i)) / fs_x);
            int sx = clamp(cx + i, img->crop.x, img->image_dims.x - 1);
            sum += w * convert_float(image[sy * img->strides.x + sx]);
            wsum += w;
        }
    }
    if (wsum != 0.0f) sum /= wsum;
    return convert_uchar_sat(sum);
}

//  The pillow sampler's border and chroma half, around a luma already
//  filtered: the separable resize filters its luma itself and calls this.
uchar4 nv_semiplanar_pb_with_luma(__global const uchar *uv_image, float y_val, float fx, float fy, const image_description *img, int uv_div_x, int uv_div_y) {
  if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
    return (uchar4)(16, 128, 128, 255);
  }
  float src_x = fx - 0.5f;
  float src_y = fy - 0.5f;
  float uv_xsrc = src_x / uv_div_x;
  float uv_ysrc = src_y / uv_div_y;
  int uxi = (int)floor(uv_xsrc);
  int uyi = (int)floor(uv_ysrc);
  float uv_xfrac = uv_xsrc - uxi;
  float uv_yfrac = uv_ysrc - uyi;
  int ux1 = max(uxi, img->crop.x / uv_div_x);
  int uy1 = max(uyi, img->crop.y / uv_div_y);
  int ux2 = min(uxi + 1, (img->image_dims.x + uv_div_x - 1) / uv_div_x - 1);
  int uy2 = min(uyi + 1, (img->image_dims.y + uv_div_y - 1) / uv_div_y - 1);
  __global uchar2 *in_uv2 = (__global uchar2 *)uv_image;
  int uvstride = img->strides.y / 2;
  REAL2 uv00 = NV12_READ(ux1, uy1, in_uv2, uvstride);
  REAL2 uv01 = NV12_READ(ux2, uy1, in_uv2, uvstride);
  REAL2 uv10 = NV12_READ(ux1, uy2, in_uv2, uvstride);
  REAL2 uv11 = NV12_READ(ux2, uy2, in_uv2, uvstride);
  REAL2 uv_val = mix(mix(uv00, uv01, uv_xfrac), mix(uv10, uv11, uv_xfrac), uv_yfrac);
  return convert_uchar4_sat((float4)(y_val, (float)uv_val.x, (float)uv_val.y, 255.0f));
}

uchar4 nv_semiplanar_sampler_pb_two_plane(__global const uchar *y_image, __global const uchar *uv_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y, int uv_div_x, int uv_div_y) {
  if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
    return (uchar4)(16, 128, 128, 255);
  }
  float src_x = fx - 0.5f;
  float src_y = fy - 0.5f;
  int cx = (int)floor(src_x);
  int cy = (int)floor(src_y);
  float fs_x = max(1.0f, filter_scale_x);
  float fs_y = max(1.0f, filter_scale_y);
  int half_x = (int)ceil(fs_x);
  int half_y = (int)ceil(fs_y);
  int ystride = img->strides.x;
  float y_sum = 0.0f, y_wsum = 0.0f;
  for (int j = -(half_y - 1); j <= half_y; j++) {
    float wy = pillow_bilinear_weight((src_y - (float)(cy + j)) / fs_y);
    int sy = clamp(cy + j, img->crop.y, img->image_dims.y - 1);
    for (int i = -(half_x - 1); i <= half_x; i++) {
      float w = wy * pillow_bilinear_weight((src_x - (float)(cx + i)) / fs_x);
      int sx = clamp(cx + i, img->crop.x, img->image_dims.x - 1);
      y_sum += w * convert_float(y_image[sy * ystride + sx]);
      y_wsum += w;
    }
  }
  float y_val = (y_wsum != 0.0f) ? (y_sum / y_wsum) : 16.0f;
  return nv_semiplanar_pb_with_luma(uv_image, y_val, fx, fy, img, uv_div_x, uv_div_y);
}

)##",
  R"##(

uchar4 nv12_sampler_pb_two_plane(__global const uchar *y_image, __global const uchar *uv_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return nv_semiplanar_sampler_pb_two_plane(y_image, uv_image, fx, fy, img, fill, filter_scale_x, filter_scale_y, 2, 2);
}

uchar4 nv12_sampler_pb(__global const uchar *y_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return nv12_sampler_pb_two_plane(y_image, y_image + img->offsets.y, fx, fy, img, fill, filter_scale_x, filter_scale_y);
}

uchar4 nv16_sampler_pb_two_plane(__global const uchar *y_image, __global const uchar *uv_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return nv_semiplanar_sampler_pb_two_plane(y_image, uv_image, fx, fy, img, fill, filter_scale_x, filter_scale_y, 2, 1);
}

uchar4 nv16_sampler_pb(__global const uchar *y_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return nv16_sampler_pb_two_plane(y_image, y_image + img->offsets.y, fx, fy, img, fill, filter_scale_x, filter_scale_y);
}

uchar4 yuv_planar_sampler_pb_three_plane(__global const uchar *y_image, __global const uchar *u_image, __global const uchar *v_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y, int uv_div_x, int uv_div_y) {
  if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
    return (uchar4)(16, 128, 128, 255);
  }
  float src_x = fx - 0.5f;
  float src_y = fy - 0.5f;
  int cx = (int)floor(src_x);
  int cy = (int)floor(src_y);
  float fs_x = max(1.0f, filter_scale_x);
  float fs_y = max(1.0f, filter_scale_y);
  int half_x = (int)ceil(fs_x);
  int half_y = (int)ceil(fs_y);
  int ystride = img->strides.x;
  float y_sum = 0.0f, y_wsum = 0.0f;
  for (int j = -(half_y - 1); j <= half_y; j++) {
    float wy = pillow_bilinear_weight((src_y - (float)(cy + j)) / fs_y);
    int sy = clamp(cy + j, img->crop.y, img->image_dims.y - 1);
    for (int i = -(half_x - 1); i <= half_x; i++) {
      float w = wy * pillow_bilinear_weight((src_x - (float)(cx + i)) / fs_x);
      int sx = clamp(cx + i, img->crop.x, img->image_dims.x - 1);
      y_sum += w * convert_float(y_image[sy * ystride + sx]);
      y_wsum += w;
    }
  }
  float y_val = (y_wsum != 0.0f) ? (y_sum / y_wsum) : 16.0f;
  float uv_xsrc = src_x / uv_div_x;
  float uv_ysrc = src_y / uv_div_y;
  int uxi = (int)floor(uv_xsrc);
  int uyi = (int)floor(uv_ysrc);
  float uv_xfrac = uv_xsrc - uxi;
  float uv_yfrac = uv_ysrc - uyi;
  int ux1 = max(uxi, img->crop.x / uv_div_x);
  int uy1 = max(uyi, img->crop.y / uv_div_y);
  int ux2 = min(uxi + 1, (img->image_dims.x + uv_div_x - 1) / uv_div_x - 1);
  int uy2 = min(uyi + 1, (img->image_dims.y + uv_div_y - 1) / uv_div_y - 1);
  REAL2 uv00 = I420_READ(ux1, uy1, u_image, v_image, img->strides.y, img->strides.z);
  REAL2 uv01 = I420_READ(ux2, uy1, u_image, v_image, img->strides.y, img->strides.z);
  REAL2 uv10 = I420_READ(ux1, uy2, u_image, v_image, img->strides.y, img->strides.z);
  REAL2 uv11 = I420_READ(ux2, uy2, u_image, v_image, img->strides.y, img->strides.z);
  REAL2 uv_val = mix(mix(uv00, uv01, uv_xfrac), mix(uv10, uv11, uv_xfrac), uv_yfrac);
  return convert_uchar4_sat((float4)(y_val, (float)uv_val.x, (float)uv_val.y, 255.0f));
}

uchar4 i420_sampler_pb_three_plane(__global const uchar *y_image, __global const uchar *u_image, __global const uchar *v_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return yuv_planar_sampler_pb_three_plane(y_image, u_image, v_image, fx, fy, img, fill, filter_scale_x, filter_scale_y, 2, 2);
}

uchar4 i420_sampler_pb_two_plane(__global const uchar *y_image, __global const uchar *uv_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return i420_sampler_pb_three_plane(y_image, uv_image, uv_image + img->offsets.z, fx, fy, img, fill, filter_scale_x, filter_scale_y);
}

uchar4 i420_sampler_pb(__global const uchar *y_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return i420_sampler_pb_three_plane(y_image, y_image + img->offsets.y, y_image + img->offsets.z, fx, fy, img, fill, filter_scale_x, filter_scale_y);
}

uchar4 yuyv_sampler_pb(__global const uchar *in, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  if (fx < img->crop.x || fx >= img->image_dims.x || fy < img->crop.y || fy >= img->image_dims.y) {
    return (uchar4)(16, 128, 128, 255);
  }
  float src_x = fx - 0.5f;
  float src_y = fy - 0.5f;
  int cx = (int)floor(src_x);
  int cy = (int)floor(src_y);
  float fs_x = max(1.0f, filter_scale_x);
  float fs_y = max(1.0f, filter_scale_y);
  int half_x = (int)ceil(fs_x);
  int half_y = (int)ceil(fs_y);
  __global const uchar4 *in4 = (__global const uchar4 *)in;
  int stride = img->strides.x / 4;
  float4 sum = (float4)(0.0f);
  float wsum = 0.0f;
  for (int j = -(half_y - 1); j <= half_y; j++) {
    float wy = pillow_bilinear_weight((src_y - (float)(cy + j)) / fs_y);
    int sy = clamp(cy + j, img->crop.y, img->image_dims.y - 1);
    for (int i = -(half_x - 1); i <= half_x; i++) {
      float w = wy * pillow_bilinear_weight((src_x - (float)(cx + i)) / fs_x);
      int sx = clamp(cx + i, img->crop.x, img->image_dims.x - 1);
      float4 p = convert_float4(in4[sy * stride + (sx >> 1)]);
      float4 px = (sx & 1) ? (float4)(p.z, p.y, p.w, 255) : (float4)(p.x, p.y, p.w, 255);
      sum += w * px;
      wsum += w;
    }
  }
  if (wsum != 0.0f) sum /= wsum;
  return convert_uchar4_sat(sum);
}

uchar4 y444_sampler_pb_three_plane(__global const uchar *y_image, __global const uchar *u_image, __global const uchar *v_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return yuv_planar_sampler_pb_three_plane(y_image, u_image, v_image, fx, fy, img, fill, filter_scale_x, filter_scale_y, 1, 1);
}

uchar4 y444_sampler_pb_two_plane(__global const uchar *y_image, __global const uchar *uv_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return y444_sampler_pb_three_plane(y_image, uv_image, uv_image + img->offsets.z, fx, fy, img, fill, filter_scale_x, filter_scale_y);
}

uchar4 y444_sampler_pb(__global const uchar *y_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return y444_sampler_pb_three_plane(y_image, y_image + img->offsets.y, y_image + img->offsets.z, fx, fy, img, fill, filter_scale_x, filter_scale_y);
}

uchar4 y42b_sampler_pb_three_plane(__global const uchar *y_image, __global const uchar *u_image, __global const uchar *v_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return yuv_planar_sampler_pb_three_plane(y_image, u_image, v_image, fx, fy, img, fill, filter_scale_x, filter_scale_y, 2, 1);
}

uchar4 y42b_sampler_pb_two_plane(__global const uchar *y_image, __global const uchar *uv_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return y42b_sampler_pb_three_plane(y_image, uv_image, uv_image + img->offsets.z, fx, fy, img, fill, filter_scale_x, filter_scale_y);
}

uchar4 y42b_sampler_pb(__global const uchar *y_image, float fx, float fy, const image_description *img, uchar fill, float filter_scale_x, float filter_scale_y) {
  return y42b_sampler_pb_three_plane(y_image, y_image + img->offsets.y, y_image + img->offsets.z, fx, fy, img, fill, filter_scale_x, filter_scale_y);
}

)##",
};

inline std::string
kernel_utils(bool use_fp16)
{
  std::string source = use_fp16 ? precision_fp16 : precision_fp32;
  for (const char *part : utils) {
    source += part;
  }
  return source;
}

//  The input samplers and output stores the resize-family kernels are built
//  from, spliced in after the kernel's own coordinate code. A sampler leaves
//  the source pixel in a uchar4 `pixel`, opaque for GRAY as for RGB, and an
//  output stores it and closes the kernel.
inline constexpr const char *rgb_sampler = R"##(
    uchar4 pixel = rgb_sampler_bl(in, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *rgba_sampler = R"##(
    uchar4 pixel = rgba_sampler_bl(in, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *nv12_sampler = R"##(
    uchar4 pixel = nv12_sampler(in, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *nv12_sampler_two_plane = R"##(
    uchar4 pixel = nv12_sampler_two_plane(in, in_uv, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *nv16_sampler = R"##(
    uchar4 pixel = nv16_sampler(in, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *nv16_sampler_two_plane = R"##(
    uchar4 pixel = nv16_sampler_two_plane(in, in_uv, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *i420_sampler = R"##(
    uchar4 pixel = i420_sampler(in, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *i420_sampler_two_plane = R"##(
    uchar4 pixel = i420_sampler_two_plane(in, in_uv, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *i420_sampler_three_plane = R"##(
    uchar4 pixel = i420_sampler_three_plane(in, in_u, in_v, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *y444_sampler = R"##(
    uchar4 pixel = y444_sampler(in, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *y444_sampler_two_plane = R"##(
    uchar4 pixel = y444_sampler_two_plane(in, in_uv, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *y444_sampler_three_plane = R"##(
    uchar4 pixel = y444_sampler_three_plane(in, in_u, in_v, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *y42b_sampler = R"##(
    uchar4 pixel = y42b_sampler(in, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *y42b_sampler_two_plane = R"##(
    uchar4 pixel = y42b_sampler_two_plane(in, in_uv, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *y42b_sampler_three_plane = R"##(
    uchar4 pixel = y42b_sampler_three_plane(in, in_u, in_v, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *yuyv_sampler = R"##(
    uchar4 pixel = yuyv_sampler(in, corrected.x, corrected.y, &img, fill);
)##";

inline constexpr const char *gray8_sampler = R"##(
    uchar gray = gray8_sampler_bl(in, corrected.x, corrected.y, &img, fill);
    uchar4 pixel = (uchar4)(gray, gray, gray, 255);
)##";

inline constexpr const char *nv12_nn_sampler = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    __global const uchar *inuv = advance_uchar_ptr(in, offsets.y);
    int uv_idx = icorrected.y / 2 * strides.y + (icorrected.x & ~1);
    uchar4 pixel = (uchar4)(y, inuv[uv_idx], inuv[uv_idx + 1], 255);
)##";

inline constexpr const char *nv16_nn_sampler = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    __global const uchar *inuv = advance_uchar_ptr(in, offsets.y);
    int uv_idx = icorrected.y * strides.y + (icorrected.x & ~1);
    uchar4 pixel = (uchar4)(y, inuv[uv_idx], inuv[uv_idx + 1], 255);
)##";

inline constexpr const char *i420_nn_sampler = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    __global const uchar *u = advance_uchar_ptr(in, offsets.y);
    __global const uchar *v = advance_uchar_ptr(in, offsets.z);
    uchar4 pixel = (uchar4)(y, u[icorrected.y / 2 * strides.y + icorrected.x / 2], v[icorrected.y / 2 * strides.z + icorrected.x / 2], 255);
)##";

inline constexpr const char *yuyv_nn_sampler = R"##(
    int2 icorrected = convert_int2(corrected);
    __global uchar4 *in4 = advance_uchar4_ptr(in, icorrected.y * strides.x);
    uchar4 i = in4[icorrected.x / 2];
    uchar y = icorrected.x % 2 == 0 ? i.x : i.z;
    uchar4 pixel = (uchar4)(y, i.y, i.w, 255);
)##";

inline constexpr const char *rgba_nn_sampler = R"##(
    int2 icorrected = convert_int2(corrected);
    __global const uchar4 *row_ptr = advance_uchar4_ptr(in, icorrected.y * strides.x);
    uchar4 pixel = row_ptr[icorrected.x];
)##";

inline constexpr const char *rgb_nn_sampler = R"##(
    int2 icorrected = convert_int2(corrected);
    __global const uchar *in_row = advance_uchar_ptr(in, icorrected.y * strides.x);
    uchar4 pixel = (uchar4)(vload3(icorrected.x, in_row), 255);
)##";

inline constexpr const char *gray8_nn_sampler = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar gray = in[icorrected.y * strides.x + icorrected.x];
    uchar4 pixel = (uchar4)(gray, gray, gray, 255);
)##";

inline constexpr const char *nv12_nn_sampler_two_plane = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    int uv_idx = icorrected.y / 2 * strides.y + (icorrected.x & ~1);
    uchar4 pixel = (uchar4)(y, in_uv[uv_idx], in_uv[uv_idx + 1], 255);
)##";

inline constexpr const char *nv16_nn_sampler_two_plane = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    int uv_idx = icorrected.y * strides.y + (icorrected.x & ~1);
    uchar4 pixel = (uchar4)(y, in_uv[uv_idx], in_uv[uv_idx + 1], 255);
)##";

inline constexpr const char *i420_nn_sampler_two_plane = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    __global const uchar *inu = in_uv;
    __global const uchar *inv = advance_uchar_ptr(in_uv, offsets.z);
    uchar4 pixel = (uchar4)(y, inu[icorrected.y / 2 * strides.y + icorrected.x / 2], inv[icorrected.y / 2 * strides.z + icorrected.x / 2], 255);
)##";

inline constexpr const char *i420_nn_sampler_three_plane = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    uchar4 pixel = (uchar4)(y, in_u[icorrected.y / 2 * strides.y + icorrected.x / 2], in_v[icorrected.y / 2 * strides.z + icorrected.x / 2], 255);
)##";

inline constexpr const char *y444_nn_sampler = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    __global const uchar *u = advance_uchar_ptr(in, offsets.y);
    __global const uchar *v = advance_uchar_ptr(in, offsets.z);
    uchar4 pixel = (uchar4)(y, u[icorrected.y * strides.y + icorrected.x], v[icorrected.y * strides.z + icorrected.x], 255);
)##";

inline constexpr const char *y444_nn_sampler_two_plane = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    __global const uchar *inu = in_uv;
    __global const uchar *inv = advance_uchar_ptr(in_uv, offsets.z);
    uchar4 pixel = (uchar4)(y, inu[icorrected.y * strides.y + icorrected.x], inv[icorrected.y * strides.z + icorrected.x], 255);
)##";

inline constexpr const char *y444_nn_sampler_three_plane = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    uchar4 pixel = (uchar4)(y, in_u[icorrected.y * strides.y + icorrected.x], in_v[icorrected.y * strides.z + icorrected.x], 255);
)##";

// Y42B (planar 4:2:2): chroma full vertical resolution, half horizontal (corrected.x / 2).
inline constexpr const char *y42b_nn_sampler = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    __global const uchar *u = advance_uchar_ptr(in, offsets.y);
    __global const uchar *v = advance_uchar_ptr(in, offsets.z);
    uchar4 pixel = (uchar4)(y, u[icorrected.y * strides.y + icorrected.x / 2], v[icorrected.y * strides.z + icorrected.x / 2], 255);
)##";

inline constexpr const char *y42b_nn_sampler_two_plane = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    __global const uchar *inu = in_uv;
    __global const uchar *inv = advance_uchar_ptr(in_uv, offsets.z);
    uchar4 pixel = (uchar4)(y, inu[icorrected.y * strides.y + icorrected.x / 2], inv[icorrected.y * strides.z + icorrected.x / 2], 255);
)##";

inline constexpr const char *y42b_nn_sampler_three_plane = R"##(
    int2 icorrected = convert_int2(corrected);
    uchar y = in[icorrected.y * strides.x + icorrected.x];
    uchar4 pixel = (uchar4)(y, in_u[icorrected.y * strides.y + icorrected.x / 2], in_v[icorrected.y * strides.z + icorrected.x / 2], 255);
)##";

inline constexpr const char *nv12_pb_sampler = R"##(
    uchar4 pixel = nv12_sampler_pb(in, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *nv12_pb_sampler_two_plane = R"##(
    uchar4 pixel = nv12_sampler_pb_two_plane(in, in_uv, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *nv16_pb_sampler = R"##(
    uchar4 pixel = nv16_sampler_pb(in, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *nv16_pb_sampler_two_plane = R"##(
    uchar4 pixel = nv16_sampler_pb_two_plane(in, in_uv, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *i420_pb_sampler = R"##(
    uchar4 pixel = i420_sampler_pb(in, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *i420_pb_sampler_two_plane = R"##(
    uchar4 pixel = i420_sampler_pb_two_plane(in, in_uv, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *i420_pb_sampler_three_plane = R"##(
    uchar4 pixel = i420_sampler_pb_three_plane(in, in_u, in_v, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *yuyv_pb_sampler = R"##(
    uchar4 pixel = yuyv_sampler_pb(in, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *gray8_pb_sampler = R"##(
    uchar gray = gray8_sampler_pb(in, corrected.x, corrected.y, &img, fill, xscale, yscale);
    uchar4 pixel = (uchar4)(gray, gray, gray, 255);
)##";

inline constexpr const char *rgb_pb_sampler = R"##(
    uchar4 pixel = rgb_sampler_pb(in, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *rgba_pb_sampler = R"##(
    uchar4 pixel = rgba_sampler_pb(in, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *y444_pb_sampler = R"##(
    uchar4 pixel = y444_sampler_pb(in, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *y444_pb_sampler_two_plane = R"##(
    uchar4 pixel = y444_sampler_pb_two_plane(in, in_uv, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *y444_pb_sampler_three_plane = R"##(
    uchar4 pixel = y444_sampler_pb_three_plane(in, in_u, in_v, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *y42b_pb_sampler = R"##(
    uchar4 pixel = y42b_sampler_pb(in, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *y42b_pb_sampler_two_plane = R"##(
    uchar4 pixel = y42b_sampler_pb_two_plane(in, in_uv, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *y42b_pb_sampler_three_plane = R"##(
    uchar4 pixel = y42b_sampler_pb_three_plane(in, in_u, in_v, corrected.x, corrected.y, &img, fill, xscale, yscale);
)##";

inline constexpr const char *rgb_output_cl = R"##(
    int strideOut = strides.w;
    __global uchar* prgb = advance_uchar_ptr(out, row * strideOut);
    vstore3(convert_uchar3_sat(color_convert_float(pixel, color_matrix).xyz), col, prgb);
}
)##";

inline constexpr const char *rgba_output_cl = R"##(
    int strideOut = strides.w;
    __global uchar4* prgb = advance_uchar4_ptr(out, row * strideOut);
    prgb[col] = convert_uchar4_sat(color_convert_float(pixel, color_matrix));
}
)##";

inline constexpr const char *gray_output_cl = R"##(
    int strideOut = strides.w;
    __global uchar* p_gray = advance_uchar_ptr(out, row * strideOut);
    p_gray[col] = convert_uchar_sat(color_convert_float(pixel, color_matrix).x);
}
)##";

inline constexpr const char *gray_in_output_cl = R"##(
    int strideOut = strides.w;
    __global uchar* p_gray = advance_uchar_ptr(out, row * strideOut);
    p_gray[col] = pixel.x;
}
)##";

inline constexpr const char *rgb_output_norm_cl = R"##(
    int strideOut = strides.w;
    __global uchar* prgb = advance_uchar_ptr(out, row * strideOut);
    float4 new_pixel = color_convert_float(pixel, color_matrix);
    char4 pix = convert_char4_sat_rte(new_pixel);
    vstore3(convert_uchar3(pix.xyz), col, prgb);
}
)##";

inline constexpr const char *rgba_output_norm_cl = R"##(
    int strideOut = strides.w;
    __global uchar4* prgb = advance_uchar4_ptr(out, row * strideOut);
    float4 new_pixel = color_convert_float(pixel, color_matrix);
    char4 pix = convert_char4_sat_rte(new_pixel);
    prgb[col] = convert_uchar4(pix);
}
)##";

inline constexpr const char *gray_output_norm_cl = R"##(
    int strideOut = strides.w;
    __global uchar* p_gray = advance_uchar_ptr(out, row * strideOut);
    float4 new_pixel = color_convert_float(pixel, color_matrix);
    p_gray[col] = convert_uchar(convert_char_sat_rte(new_pixel.x));
}
)##";

inline constexpr const char *gray_in_output_norm_cl = R"##(
    int strideOut = strides.w;
    __global uchar* p_gray = advance_uchar_ptr(out, row * strideOut);
    float fgray = convert_float(pixel.x);
    fgray = fgray * color_matrix.s0 + color_matrix.sc;
    p_gray[col] = convert_uchar(convert_char_sat_rte(fgray));
}
)##";

} // namespace ax_cl_kernels
