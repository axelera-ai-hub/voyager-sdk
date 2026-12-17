// Copyright Axelera AI, 2026
#include <array>
#include <filesystem>
#include <fstream>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include "AxDataInterface.h"
#include "AxLog.hpp"
#include "AxOpUtils.hpp"
#include "AxOpenCl.hpp"

#include <optional>
#include "AxPlugin.hpp"
#include "AxRoiCropCommon.h"
#include "AxStreamerUtils.hpp"
#include "AxUtils.hpp"
#include "AxVulkanFrame.hpp"

class CLRoiCrop;
struct roicrop_cl_properties : RoiCropParams {
  std::string out_format{};
  std::unique_ptr<CLRoiCrop> roicrop;
};

constexpr std::array valid_output_formats = {
  AxVideoFormat::RGB,
  AxVideoFormat::BGR,
  AxVideoFormat::RGBA,
  AxVideoFormat::BGRA,
  AxVideoFormat::GRAY8,
};

static AxVideoFormat
add_alpha(AxVideoFormat format)
{
  if (format == AxVideoFormat::BGR) {
    return AxVideoFormat::BGRA;
  } else if (format == AxVideoFormat::RGB) {
    return AxVideoFormat::RGBA;
  }
  return format;
}

// Returns a kernel snippet that checks whether top_left is out of bounds,
// writes black to the output pixel, and returns early.  This is inserted
// between the kernel preamble and the sampler so the sampler itself stays
// a clean, unconditional pixel read.
static std::string
oob_fill_snippet(AxVideoFormat out_format)
{
  switch (out_format) {
    case AxVideoFormat::RGBA:
    case AxVideoFormat::BGRA:
      return R"##(
    if (corrected.x < 0 || corrected.x >= width || corrected.y < 0 || corrected.y >= height) {
        __global uchar4 *pout = advance_uchar4_ptr(out, row * strides.w);
        pout[col] = (uchar4)(0, 0, 0, 255);
        return;
    }
)##";
    case AxVideoFormat::RGB:
    case AxVideoFormat::BGR:
      return R"##(
    if (corrected.x < 0 || corrected.x >= width || corrected.y < 0 || corrected.y >= height) {
        __global uchar *pout = advance_uchar_ptr(out, row * strides.w);
        vstore3((uchar3)(0, 0, 0), col, pout);
        return;
    }
)##";
    case AxVideoFormat::GRAY8:
      return R"##(
    if (corrected.x < 0 || corrected.x >= width || corrected.y < 0 || corrected.y >= height) {
        __global uchar *pout = advance_uchar_ptr(out, row * strides.w);
        pout[col] = 0;
        return;
    }
)##";
    default:
      return {};
  }
}

// Kernel template: %s placeholders filled with input and output element types
// (e.g. "uchar4" for RGBA, "uchar" for RGB/GRAY8).
// The kernel body is completed by appending the format-specific sampler snippet
// and output snippet from get_input_details / get_output_details, followed by
// the closing brace that comes from the output snippet.
const char *roicrop_kernel_template = R"##(
__kernel void roicrop_cl(%s__global %s *out, int4 image_dims,
                         int crop_x, int crop_y,
                         int4 strides, int4 offsets, float16 color_matrix) {
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (row >= image_dims.w || col >= image_dims.z) {
        return;
    }
    int width = image_dims.x;
    int height = image_dims.y;
    int2 corrected = (int2)(col + crop_x, row + crop_y);
)##";

//  The out-of-bounds fill, in GLSL. A cropped region can reach past the source
//  image, and those pixels are written black rather than sampled.
std::string
glsl_oob_fill(AxVideoFormat out_format)
{
  if (out_format == AxVideoFormat::GRAY8) {
    return R"##(    if (corrected.x < 0 || corrected.x >= IMG_W
        || corrected.y < 0 || corrected.y >= IMG_H) {
        store_gray(col, row, 0u);
        return;
    }
)##";
  }
  return R"##(    if (corrected.x < 0 || corrected.x >= IMG_W
        || corrected.y < 0 || corrected.y >= IMG_H) {
        store_pixel(col, row, uvec4(0u, 0u, 0u, 255u));
        return;
    }
)##";
}

//  The same kernel in GLSL, for the Vulkan compute path. Roi crop samples
//  nearest at an integer offset -- it never resamples -- so it reuses the
//  ported fragments and carries neither a transform matrix nor a filter.
std::string
build_glsl_kernel_source(AxVideoFormat in_format, AxVideoFormat out_format, int num_planes)
{
  const auto input = ax_utils::get_glsl_input_details(
      in_format, ax_utils::Interpolation::nearest, num_planes);
  const auto output = ax_utils::get_glsl_output_details(in_format, out_format,
      /*normalized=*/false);

  std::string src = ax_utils::get_glsl_kernel_utils(/*use_fp16=*/false);
  src += ax_utils::get_glsl_buffer_declarations(in_format, num_planes);
  src += ax_utils::get_glsl_params_block(in_format, num_planes, R"##(    ivec4 image_dims;
    int   crop_x;
    int   crop_y;
    ivec4 strides;
    ivec4 offsets;
    vec4  color_matrix_r0;
    vec4  color_matrix_r1;
    vec4  color_matrix_r2;
    vec4  color_matrix_r3;
)##");
  src += ax_utils::get_glsl_image_description({ "p.image_dims.x", "p.image_dims.y" });
  src += ax_utils::get_glsl_common_utils();
  src += input.input_params;
  src += output.input_params;
  src += R"##(
void main() {
    int col = int(gl_GlobalInvocationID.x);
    int row = int(gl_GlobalInvocationID.y);
    if (row >= p.image_dims.w || col >= p.image_dims.z) {
        return;
    }
    ivec2 corrected = ivec2(col + p.crop_x, row + p.crop_y);
)##";
  src += glsl_oob_fill(out_format);
  src += input.sampler;
  src += output.sampler;
  src += "}\n";
  return src;
}

using ax_utils::buffer_details;
using ax_utils::CLProgram;
using ax_utils::opencl_details;

class CLRoiCrop
{
  using buffer = CLProgram::ax_buffer;
  using kernel = CLProgram::ax_kernel;

  public:
  CLRoiCrop(opencl_details *ocl, Ax::Logger &logger)
      : cl_context(ocl ? std::optional<ax_utils::opencl_details>(*ocl) : std::nullopt),
        cl_logger(logger),
        vk_frames(logger, "roicrop_cl")
  {
  }

  kernel build_kernel(AxVideoFormat in_format, AxVideoFormat out_format, int num_planes)
  {
    std::string kernel_code = roicrop_kernel_template;

    auto input_details = ax_utils::get_input_details(
        in_format, ax_utils::Interpolation::nearest, num_planes);
    auto output_details = ax_utils::get_output_details(in_format, out_format);

    auto n = snprintf(nullptr, 0, kernel_code.c_str(),
        input_details.input_params.c_str(), output_details.out_type.c_str());
    std::vector<char> buf(n + 1);
    snprintf(buf.data(), buf.size(), kernel_code.c_str(),
        input_details.input_params.c_str(), output_details.out_type.c_str());
    auto final_kernel = std::string(buf.data());
    final_kernel += oob_fill_snippet(out_format);
    final_kernel += input_details.sampler;
    final_kernel += output_details.sampler;
    final_kernel = ax_utils::get_kernel_utils(0, cl().has_fp16()) + final_kernel;

    return cl().build_kernel_from_source(final_kernel, "roicrop_cl");
  }

  cl_kernel get_converter(AxVideoFormat in_format, AxVideoFormat out_format, int num_planes)
  {
    return kernel_cache.get_or_build(in_format, out_format,
        [&] { return build_kernel(in_format, out_format, num_planes); });
  }

  int run(const buffer_details &in, const buffer_details &out, int crop_x,
      int crop_y, bool downstream_supports_opencl)
  {
    auto num_planes = ax_utils::get_num_planes(in);
    bool start_flush = !downstream_supports_opencl;
    auto image_dims = (cl_int4){ in.width, in.height, out.width, out.height };

    if (auto frame = vk_frames.frame(in, out)) {
      auto &vk_kernel = vk_converter(*frame->program, in.format, out.format, num_planes);
      const auto color_matrix
          = ax_utils::get_color_conversion_matrix(in.format, out.format);
      frame->program->set_kernel_args(vk_kernel, 0, frame->in, frame->out, image_dims,
          (cl_int) crop_x, (cl_int) crop_y, ax_utils::build_strides(in, out),
          ax_utils::build_offsets(in, out, num_planes),
          ax_utils::VkProgram::Mat34Rows{ color_matrix.s });
      ax_utils::dispatch_vulkan(*frame->program, vk_kernel, out.width, out.height, in, out);
      return 0;
    }

    //  Everything below this point builds or touches OpenCL, so it all sits
    //  after the Vulkan decision: on a machine with no OpenCL device, asking
    //  for one is fatal rather than merely wasteful.
    auto converter = get_converter(in.format, out.format, num_planes);
    auto outbuf = cl().create_buffer(out, CL_MEM_WRITE_ONLY | CL_MEM_USE_HOST_PTR);
    auto ri = ax_utils::prepare_run_inputs(cl(), in, out, num_planes);
    cl().set_kernel_args(converter, 0, ri.in_bufs, *outbuf, image_dims,
        (cl_int) crop_x, (cl_int) crop_y, ri.strides, ri.offsets, ri.color_matrix);
    return run_kernel(cl(), converter, in, out, ri.in_bufs[0], outbuf, start_flush);
  }

  bool can_use_dmabuf() const
  {
    //  Asked during caps negotiation, before any frame. With Vulkan requested
    //  it must not build an OpenCL device to answer; the Vulkan device does.
    return vk_frames.requested() ? ax_utils::vulkan_compute_can_import_dmabuf() :
                                   cl().can_use_dmabuf();
  }

  ax_utils::VkProgram::Kernel &vk_converter(ax_utils::VkProgram &vk,
      AxVideoFormat in_format, AxVideoFormat out_format, int num_planes)
  {
    //  VkProgram caches on the source text, so recomposing it per frame costs
    //  the string build and no compilation.
    return vk.build_kernel_from_source(
        build_glsl_kernel_source(in_format, out_format, num_planes), "main");
  }

  //  The `vulkan` property: how a pipeline asks this operator to run its
  //  kernel on Vulkan rather than OpenCL.
  void request_vulkan(bool requested)
  {
    vk_frames.request(requested);
  }

  //  Built on first OpenCL use, never at construction: a run whose every frame
  //  goes to Vulkan must work on a box that has no OpenCL device at all, and
  //  CLProgram's constructor needs one.
  ax_utils::CLProgram &cl() const
  {
    if (!cl_program) {
      cl_program.emplace("", cl_context ? &*cl_context : nullptr, cl_logger);
    }
    return *cl_program;
  }

  private:
  //  A copy, not the caller's pointer: the handle behind it is destroyed when
  //  initialisation returns, while the device may not be built until the
  //  first frame that needs one.
  mutable std::optional<ax_utils::opencl_details> cl_context;
  Ax::Logger &cl_logger;
  mutable std::optional<ax_utils::CLProgram> cl_program;
  ax_utils::VulkanFrames vk_frames;
  ax_utils::KernelCache kernel_cache;
  AxVideoFormat last_in_format{ AxVideoFormat::UNDEFINED };
  AxVideoFormat last_out_format{ AxVideoFormat::UNDEFINED };
};

extern "C" const std::unordered_set<std::string> &
allowed_properties()
{
  static const std::unordered_set<std::string> props = [] {
    auto result = roicrop_allowed_properties();
    result.insert("format");
    result.insert("vulkan");
    return result;
  }();
  return props;
}

extern "C" std::shared_ptr<void>
init_and_set_static_properties_with_context(
    const std::unordered_map<std::string, std::string> &input, void *context, Ax::Logger &logger)
{
  auto prop = std::make_shared<roicrop_cl_properties>();
  parse_roicrop_params(input, *prop, "roicrop_cl", logger);
  prop->out_format = Ax::get_property(input, "format", "roicrop_cl", prop->out_format);
  prop->roicrop
      = std::make_unique<CLRoiCrop>(static_cast<opencl_details *>(context), logger);
  prop->roicrop->request_vulkan(Ax::get_property(input, "vulkan", "roicrop_cl", false));
  return prop;
}

extern "C" void
set_dynamic_properties(const std::unordered_map<std::string, std::string> &input,
    roicrop_cl_properties *prop, Ax::Logger & /*logger*/)
{
  prop->downstream_supports_opencl = Ax::get_property(input,
      "downstream_supports_opencl", "roicrop_cl", prop->downstream_supports_opencl);
}

extern "C" AxDataInterface
set_output_interface_from_meta(const AxDataInterface &interface,
    const roicrop_cl_properties *prop, unsigned int subframe_index, unsigned int number_of_subframes,
    std::unordered_map<std::string, std::unique_ptr<AxMetaBase>> &meta_map,
    Ax::Logger &logger)
{
  auto output = roicrop_set_output_interface(interface, *prop, subframe_index,
      number_of_subframes, meta_map, "roicrop_cl", logger);
  auto &out_info = std::get<AxVideoInterface>(output).info;
  if (!out_info.cropped) {
    // The kernel will run (ROI is out of bounds); apply format conversion.
    auto in_format = std::get<AxVideoInterface>(interface).info.format;
    auto effective_format = prop->out_format.empty() ?
                                add_alpha(in_format) :
                                AxVideoFormatFromString(prop->out_format);
    Ax::validate_output_format(
        effective_format, prop->out_format, "roicrop_cl", valid_output_formats);
    out_info.format = effective_format;
  }
  // else: crop is fully in bounds; transform is skipped via crop_meta, so
  // the output format stays the same as the input.
  return output;
}

extern "C" void
transform(const AxDataInterface &input, const AxDataInterface &output,
    const roicrop_cl_properties *prop, unsigned int subframe_index, unsigned int subframe_number,
    std::unordered_map<std::string, std::unique_ptr<AxMetaBase>> &map, Ax::Logger &logger)
{
  auto input_details = ax_utils::extract_buffer_details(input);
  if (input_details.size() != 1) {
    throw std::runtime_error("roicrop_cl works on single video input only");
  }
  auto output_details = ax_utils::extract_buffer_details(output);
  if (output_details.size() != 1) {
    throw std::runtime_error("roicrop_cl works on single video output only");
  }

  ax_utils::require_opencl_input_format(input_details[0].format, "roicrop_cl");

  auto [x1, y1, x2, y2] = roicrop_get_roi_with_margin(
      *prop, subframe_index, subframe_number, map, "roicrop_cl", logger);

  prop->roicrop->run(input_details[0], output_details[0], x1, y1,
      prop->downstream_supports_opencl);
}

extern "C" bool
query_supports(Ax::PluginFeature feature, const roicrop_cl_properties *prop, Ax::Logger &logger)
{
  if (feature == Ax::PluginFeature::opencl_buffers) {
    return true;
  }
  if (feature == Ax::PluginFeature::crop_meta) {
    return true;
  }
  if (feature == Ax::PluginFeature::dmabuf_buffers) {
    return prop->roicrop->can_use_dmabuf();
  }
  return Ax::PluginFeatureDefaults(feature);
}
