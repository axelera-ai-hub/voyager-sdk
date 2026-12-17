// Copyright Axelera AI, 2024
#include <array>
#include <filesystem>
#include <fstream>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include "AxClKernels.hpp"
#include "AxDataInterface.h"
#include "AxLog.hpp"
#include "AxMeta.hpp"
#include "AxOpUtils.hpp"
#include "AxOpenCl.hpp"

#include <optional>
#include "AxStreamerUtils.hpp"
#include "AxUtils.hpp"
#include "AxVulkanFrame.hpp"

class CLColorConvert;
struct cc_properties {
  std::string format{ "rgba" };
  std::string flip_method{ "none" };
  mutable std::unique_ptr<CLColorConvert> color_convert;
  mutable int total_time{};
  mutable int num_calls{};
  bool downstream_supports_opencl{};
};

using ax_utils::buffer_details;
using ax_utils::CLProgram;

using ax_utils::opencl_details;

ax_utils::CLProgram::ax_kernel
build_kernel(ax_utils::CLProgram &program, AxVideoFormat in_format,
    AxVideoFormat out_format, int num_planes)
{
  bool fp16 = program.has_fp16();
  auto input_details = ax_utils::get_input_details(
      in_format, ax_utils::Interpolation::nearest, num_planes);
  auto output_details = ax_utils::get_output_details(in_format, out_format);
  const auto &out_type = output_details.out_type;
  const auto &output_code = output_details.sampler;

  const auto &sampler_code = input_details.sampler;

  auto n = snprintf(nullptr, 0, ax_cl_kernels::color_convert,
      input_details.input_params.c_str(), out_type.c_str());
  std::vector<char> buffer(n + 1);
  snprintf(buffer.data(), buffer.size(), ax_cl_kernels::color_convert,
      input_details.input_params.c_str(), out_type.c_str());
  auto final_kernel = std::string(buffer.data());
  final_kernel += sampler_code;
  final_kernel += output_code;
  final_kernel = ax_utils::get_kernel_utils(0, fp16) + final_kernel;
  return program.build_kernel_from_source(final_kernel, ax_cl_kernels::color_convert_name);
}

//  The same kernel in GLSL, for the Vulkan compute path. Colour convert only
//  ever samples nearest -- there is no interpolation to choose -- so it needs
//  none of the bounds and border machinery resize does, and its by-value list
//  is correspondingly short.
std::string
build_glsl_kernel_source(AxVideoFormat in_format, AxVideoFormat out_format, int num_planes)
{
  const auto input = ax_utils::get_glsl_input_details(
      in_format, ax_utils::Interpolation::nearest, num_planes);
  const auto output = ax_utils::get_glsl_output_details(in_format, out_format,
      /*normalized=*/false);

  std::string src = ax_utils::get_glsl_kernel_utils(/*use_fp16=*/false);
  src += ax_utils::get_glsl_buffer_declarations(in_format, num_planes);
  src += ax_utils::get_glsl_params_block(
      in_format, num_planes, ax_cl_kernels::color_convert_glsl_params);
  //  Nothing here crops or fills, and the nearest samplers read neither, but
  //  the fragments name them so they have to be defined.
  src += ax_utils::get_glsl_image_description({ "p.width", "p.height" });
  src += ax_utils::get_glsl_common_utils();
  src += input.input_params;
  src += output.input_params;
  src += ax_cl_kernels::color_convert_glsl;
  src += input.sampler;
  src += output.sampler;
  src += "}\n";
  return src;
}

class CLColorConvert
{
  public:
  using buffer = CLProgram::ax_buffer;

  CLColorConvert(int flip_type, opencl_details *display, Ax::Logger &logger)
      : cl_context(display ? std::optional<ax_utils::opencl_details>(*display) : std::nullopt),
        cl_logger(logger),
        flip_type(flip_type),
        vk_frames(logger, "colorconvert_cl")
  {
  }

  cl_kernel get_converter(ax_utils::CLProgram &program, AxVideoFormat in_format,
      AxVideoFormat out_format, int num_planes)
  {
    return kernel_cache.get_or_build(in_format, out_format,
        [&] { return build_kernel(program, in_format, out_format, num_planes); });
  }

  int run(const buffer_details &in, const buffer_details &out,
      const std::string &format, const cc_properties *prop)
  {
    bool start_flush = prop && prop->downstream_supports_opencl == 0;
    auto num_planes = ax_utils::get_num_planes(in);

    auto transform = ax_utils::get_transform_matrix(flip_type, out.width, out.height);
    transform = ax_utils::fold_crop_into_transform(transform, in.crop_x, in.crop_y);

    if (auto frame = vk_frames.frame(in, out)) {
      //  Buffers first, then the by-value arguments in the order the GLSL
      //  block declares them.
      auto &vk_kernel = vk_converter(*frame->program, in.format, out.format, num_planes);
      const auto color_matrix
          = ax_utils::get_color_conversion_matrix(in.format, out.format);
      frame->program->set_kernel_args(vk_kernel, 0, frame->in, frame->out,
          (cl_int) out.width, (cl_int) out.height, ax_utils::build_strides(in, out),
          ax_utils::build_offsets(in, out, num_planes),
          ax_utils::VkProgram::Mat34Rows{ color_matrix.s },
          ax_utils::VkProgram::Mat34Rows{ transform.s });
      ax_utils::dispatch_vulkan(*frame->program, vk_kernel, out.width, out.height, in, out);
      return 0;
    }

    //  Everything below this point builds or touches OpenCL, so it all sits
    //  after the Vulkan decision: on a machine with no OpenCL device, asking
    //  for one is fatal rather than merely wasteful.
    auto converter = get_converter(cl(), in.format, out.format, num_planes);
    auto outbuf = cl().create_buffer(out, CL_MEM_WRITE_ONLY | CL_MEM_USE_HOST_PTR);
    auto ri = ax_utils::prepare_run_inputs(cl(), in, out, num_planes);
    cl().set_kernel_args(converter, 0, ri.in_bufs, *outbuf, out.width,
        out.height, ri.strides, ri.offsets, ri.color_matrix, transform);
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
  int flip_type{};
  ax_utils::VulkanFrames vk_frames;
  int error{};
  ax_utils::KernelCache kernel_cache;
};

std::string_view flips[] = {
  "none",
  "clockwise",
  "rotate-180",
  "counterclockwise",
  "horizontal-flip",
  "vertical-flip",
  "upper-left-diagonal",
  "upper-right-diagonal",
};

int
determine_flip_type(std::string_view flip)
{
  auto it = std::find(std::begin(flips), std::end(flips), flip);
  return it != std::end(flips) ? std::distance(std::begin(flips), it) : -1;
}

extern "C" const std::unordered_set<std::string> &
allowed_properties()
{
  static const std::unordered_set<std::string> allowed_properties{
    "format",
    "flip_method",
    "vulkan",
  };
  return allowed_properties;
}

extern "C" std::shared_ptr<void>
init_and_set_static_properties_with_context(
    const std::unordered_map<std::string, std::string> &input, void *context, Ax::Logger &logger)
{
  auto prop = std::make_shared<cc_properties>();
  prop->format = Ax::get_property(input, "format", "ColorConvertProperties", prop->format);
  prop->flip_method = Ax::get_property(
      input, "flip_method", "ColorConvertProperties", prop->flip_method);
  auto flip_type = determine_flip_type(prop->flip_method);
  if (flip_type == -1) {
    logger(AX_ERROR) << "Invalid flip_method type: " << prop->flip_method
                     << " defaulting to none" << std::endl;
    flip_type = 0;
  }
  prop->color_convert = std::make_unique<CLColorConvert>(
      flip_type, static_cast<ax_utils::opencl_details *>(context), logger);
  prop->color_convert->request_vulkan(
      Ax::get_property(input, "vulkan", "ColorConvertProperties", false));
  return prop;
}

extern "C" void
set_dynamic_properties(const std::unordered_map<std::string, std::string> &input,
    cc_properties *prop, Ax::Logger & /*logger*/)
{
  prop->downstream_supports_opencl = Ax::get_property(input, "downstream_supports_opencl",
      "ColorConvertProperties", prop->downstream_supports_opencl);
}

bool
is_a_rotate(std::string_view flip_type)
{
  static std::string_view rotates[] = {
    "clockwise",
    "counterclockwise",
    "upper-left-diagonal",
    "upper-right-diagonal",
  };
  return std::find(std::begin(rotates), std::end(rotates), flip_type) != std::end(rotates);
}

struct {
  std::string color;
  AxVideoFormat format;
} valid_formats[] = {
  { "rgba", AxVideoFormat::RGBA },
  { "bgra", AxVideoFormat::BGRA },
  { "rgb", AxVideoFormat::RGB },
  { "bgr", AxVideoFormat::BGR },
  { "gray", AxVideoFormat::GRAY8 },
};

extern "C" AxDataInterface
set_output_interface(const AxDataInterface &interface,
    const cc_properties *prop, Ax::Logger &logger)
{
  AxDataInterface output{};
  if (std::holds_alternative<AxVideoInterface>(interface)) {
    auto in_info = std::get<AxVideoInterface>(interface);
    auto out_info = in_info;
    auto stride_factor = (prop->format == "gray") ? 1 : 4;
    out_info.info.stride = out_info.info.width * stride_factor;
    if (is_a_rotate(prop->flip_method)) {
      std::swap(out_info.info.width, out_info.info.height);
      out_info.info.stride = out_info.info.width * stride_factor;
    };
    // Output is always a fresh, single-plane buffer; clear any crop/multi-plane
    // state inherited from the input.
    out_info.strides.assign(1, size_t(out_info.info.stride));
    out_info.offsets.assign(1, size_t{ 0 });
    out_info.info.cropped = false;
    out_info.info.x_offset = 0;
    out_info.info.y_offset = 0;
    out_info.info.actual_height = out_info.info.height;
    auto fmt_found = std::find_if(std::begin(valid_formats), std::end(valid_formats),
        [fmt = prop->format](auto f) { return f.color == fmt; });
    if (fmt_found == std::end(valid_formats)) {
      logger(AX_ERROR)
          << "Invalid output format given in color conversion: " << prop->format
          << std::endl;
      throw std::runtime_error(
          "Invalid output format given in color conversion: " + prop->format);
    }
    logger(AX_INFO) << "Setting output format to " << prop->format << std::endl;
    out_info.info.format = fmt_found->format;
    output = out_info;
  }
  return output;
}

/// @brief  Check if the plugin has any work to do
/// @param input
/// @param output
/// @param logger
/// @return true if the plugin can pass through the input to output
extern "C" bool
can_passthrough(const AxDataInterface &input, const AxDataInterface &output,
    const cc_properties *prop, Ax::Logger &logger)
{
  if (!std::holds_alternative<AxVideoInterface>(input)) {
    throw std::runtime_error("color_convert works on video input only");
  }

  if (!std::holds_alternative<AxVideoInterface>(output)) {
    throw std::runtime_error("color_convert works on video input only");
  }
  auto input_details = ax_utils::extract_buffer_details(input);
  if (input_details.size() != 1) {
    throw std::runtime_error("color_convert works on single video (possibly batched) input only");
  }

  auto output_details = ax_utils::extract_buffer_details(output);
  if (output_details.size() != 1) {
    throw std::runtime_error("color_convert works on single video (possibly batched) output only");
  }
  // When output is GRAY and input is a YUV format whose Y (luminance) plane
  // starts at byte 0 of the buffer (NV12, NV16, I420, Y42B), we can pass
  // through, as the buffer already begins with the gray image.
  // Only valid when there is no crop offset; otherwise the Y data for the
  // cropped region does not start at byte 0 of the buffer.
  bool gray_out_bypass = (input_details[0].crop_x == 0 && input_details[0].crop_y == 0)
                         && (input_details[0].format == AxVideoFormat::I420
                             || input_details[0].format == AxVideoFormat::NV12
                             || input_details[0].format == AxVideoFormat::NV16
                             || input_details[0].format == AxVideoFormat::Y42B)
                         && (output_details[0].format == AxVideoFormat::GRAY8
                             && input_details[0].width == output_details[0].width
                             && input_details[0].height == output_details[0].height);

  auto flip_type = determine_flip_type(prop->flip_method);
  if (flip_type == -1) {
    flip_type = 0;
  }

  return (flip_type == 0 && input_details[0].format == output_details[0].format
             && input_details[0].width == output_details[0].width
             && input_details[0].height == output_details[0].height)
         || gray_out_bypass;
}


extern "C" void
transform(const AxDataInterface &input, const AxDataInterface &output,
    const cc_properties *prop, unsigned int, unsigned int,
    std::unordered_map<std::string, std::unique_ptr<AxMetaBase>> &, Ax::Logger &logger)
{
  //  These must be video interfaces as we have already checked in can_passthrough
  auto in_info = std::get<AxVideoInterface>(input);
  auto out_info = std::get<AxVideoInterface>(output);
  //  Validate input and output formats

  auto input_details = ax_utils::extract_buffer_details(input);
  if (input_details.size() != 1) {
    throw std::runtime_error("color_convert works on single tensor (possibly batched) input only");
  }

  auto output_details = ax_utils::extract_buffer_details(output);
  if (output_details.size() != 1) {
    throw std::runtime_error(
        "color_convert works on single tensor (possibly batched) output only");
  }
  ax_utils::require_opencl_input_format(input_details[0].format, "ColorConvert");
  if (std::holds_alternative<void *>(input_details[0].data)) {
    const int pagesize = 4096;
    auto ptr = std::get<void *>(input_details[0].data);
    if ((reinterpret_cast<uintptr_t>(ptr) & (pagesize - 1)) != 0) {
      logger(AX_DEBUG) << "Input buffer is not page aligned" << std::endl;
    }
  }
  prop->color_convert->run(input_details[0], output_details[0], prop->format, prop);
}

extern "C" bool
query_supports(Ax::PluginFeature feature, const cc_properties *prop, Ax::Logger &logger)
{
  if (feature == Ax::PluginFeature::opencl_buffers) {
    return true;
  }
  if (feature == Ax::PluginFeature::dmabuf_buffers) {
    return prop->color_convert->can_use_dmabuf();
  }
  if (feature == Ax::PluginFeature::crop_meta) {
    return true;
  }
  return Ax::PluginFeatureDefaults(feature);
}
