// Copyright Axelera AI, 2026
#pragma once

#include <string>

//  The GLSL corpus for the Vulkan compute path, in its own namespace and on
//  its own types so that it depends on no tree's AxDataInterface.h. Both this
//  tree and runtime2's forked axstreamer compile AxGlslKernels.cpp, and each
//  has its own AxVideoFormat/Interpolation/kernel_args; carrying either one in
//  here would make the file unshareable. The enumerators are declared in the
//  same order as both, and each caller static_asserts that before casting.
namespace ax_glsl
{

enum class Format {
  UNDEFINED,
  RGB,
  RGBA,
  RGBx,
  BGR,
  BGRA,
  BGRx,
  GRAY8,
  NV12,
  NV16,
  I420,
  Y42B,
  Y444,
  YUY2,
};

enum class Interp { nearest, bilinear, pillow_bilinear };

//  The three pieces of GLSL a format contributes to a kernel: the element type
//  it is stored as, the body that reads or writes one pixel, and the buffer
//  declarations that body needs.
struct Fragment {
  std::string out_type;
  std::string sampler;
  std::string input_params;
};

//  How a given operator names the things the sampler bodies need. The
//  operators do not agree: resize carries an image_dims vector, a crop origin
//  and a transform matrix whose scale terms drive the pillow filter; roi crop
//  carries none of those. Each field is GLSL text, not a value.
struct ImageDescription {
  std::string width;
  std::string height;
  std::string crop_x = "0";
  std::string crop_y = "0";
  std::string fill = "0u";
  //  Only the pillow samplers read these; an operator that cannot resample
  //  leaves them at unity.
  std::string filter_scale_x = "1.0";
  std::string filter_scale_y = "1.0";
};

//  A kernel is assembled from these in order: utils, buffers, common utils,
//  the input details' declarations, the output details' declarations, then
//  main() with the sampler and store call sites. See AxGlslKernels.cpp.
std::string get_glsl_kernel_utils(bool use_fp16);
std::string get_glsl_buffer_declarations(Format format, int num_planes);
std::string get_glsl_params_block(Format format, int num_planes, const std::string &members);
std::string get_glsl_common_utils();
std::string get_glsl_image_description(const ImageDescription &d);
Fragment get_glsl_input_details(Format format, Interp interp, int num_planes);

//  The image counterparts, for an NV12 frame whose two planes are bound as
//  sampler2D -- a tiled or compressed decode surface, which no buffer can
//  describe. The declarations stand in for get_glsl_buffer_declarations and
//  bind luma, chroma, then out, so the uniform block is the one
//  get_glsl_params_block places for two planes. The sampler bodies are the
//  buffer ones; only luma_at and chroma_at differ.
std::string get_glsl_image_declarations(Format format);
Fragment get_glsl_image_input_details(Format format, Interp interp);
Fragment get_glsl_output_details(Format in_format, Format out_format, bool normalized);
std::string get_glsl_border_write(Format in_format, Format out_format, bool normalized);

} // namespace ax_glsl
