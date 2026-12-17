// Copyright Axelera AI, 2025
#include <array>
#include <filesystem>
#include <fstream>
#include <set>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include "AxClKernels.hpp"
#include "AxDataInterface.h"
#include "AxLog.hpp"
#include "AxMeta.hpp"
#include "AxOpUtils.hpp"
#include "AxOpenCl.hpp"

#include <optional>
#include "AxUtils.hpp"
#include "AxVulkanFrame.hpp"


class CLPolarTransform;
struct polar_properties {
  int width{};
  int height{};
  int size{};
  float center_x{ 0.5f };
  float center_y{ 0.5f };
  float start_angle{ M_PI / 2.0f };
  bool rotate180{ true };
  float max_radius{};
  bool inverse{ false };
  bool linear_polar{ true };
  std::string format{};
  bool downstream_supports_opencl{ false };
  std::unique_ptr<CLPolarTransform> polar_transform;
};

//  The same kernel in GLSL, for the Vulkan compute path. Polar samples
//  bilinear at a coordinate found by mapping between cartesian and polar
//  space, in either direction and in either a linear or a semi-log radius.
std::string
build_glsl_kernel_source(AxVideoFormat in_format, AxVideoFormat out_format,
    int num_planes, bool has_fp16)
{
  const auto input = ax_utils::get_glsl_input_details(
      in_format, ax_utils::Interpolation::bilinear, num_planes);
  const auto output = ax_utils::get_glsl_output_details(in_format, out_format,
      /*normalized=*/false);

  std::string src = ax_utils::get_glsl_kernel_utils(has_fp16);
  src += ax_utils::get_glsl_buffer_declarations(in_format, num_planes);
  src += ax_utils::get_glsl_params_block(in_format, num_planes, ax_cl_kernels::polar_glsl_params);
  //  The OpenCL leaves the image description's crop at zero and passes fill 0.
  src += ax_utils::get_glsl_image_description({ "p.image_dims.x", "p.image_dims.y" });
  src += ax_utils::get_glsl_common_utils();
  src += input.input_params;
  src += output.input_params;
  src += ax_cl_kernels::polar_glsl;
  src += input.sampler;
  src += output.sampler;
  src += "}\n";
  return src;
}

using ax_utils::buffer_details;
using ax_utils::CLProgram;
using ax_utils::opencl_details;
class CLPolarTransform
{
  using buffer = CLProgram::ax_buffer;

  public:
  CLPolarTransform(opencl_details *context, Ax::Logger &logger)
      : cl_context(context ? std::optional<ax_utils::opencl_details>(*context) : std::nullopt),
        cl_logger(logger),
        vk_frames(logger, "polar_cl")
  {
  }

  float calculate_max_radius(const buffer_details &in, float center_x, float center_y)
  {
    float cx = center_x * in.width;
    float cy = center_y * in.height;

    // Calculate distance to corners
    float d1 = sqrt(cx * cx + cy * cy);
    float d2 = sqrt((in.width - cx) * (in.width - cx) + cy * cy);
    float d3 = sqrt(cx * cx + (in.height - cy) * (in.height - cy));
    float d4 = sqrt(
        (in.width - cx) * (in.width - cx) + (in.height - cy) * (in.height - cy));

    return fmax(fmax(d1, d2), fmax(d3, d4));
  }

  ax_utils::CLProgram::ax_kernel build_kernel(ax_utils::CLProgram &program,
      AxVideoFormat in_format, AxVideoFormat out_format, int flip_type, int num_planes)
  {
    auto input_details = ax_utils::get_input_details(
        in_format, ax_utils::Interpolation::bilinear, num_planes);
    auto output_details = ax_utils::get_output_details(in_format, out_format);

    const auto &out_type = output_details.out_type;
    const auto &output_code = output_details.sampler;
    const auto &sampler_code = input_details.sampler;

    auto n = snprintf(nullptr, 0, ax_cl_kernels::polar,
        input_details.input_params.c_str(), out_type.c_str());
    std::vector<char> buffer(n + 1);
    snprintf(buffer.data(), buffer.size(), ax_cl_kernels::polar,
        input_details.input_params.c_str(), out_type.c_str());
    auto final_kernel = std::string(buffer.data());

    final_kernel += sampler_code;
    final_kernel += output_code;
    final_kernel = ax_utils::get_kernel_utils(flip_type, program.has_fp16()) + final_kernel;

    return program.build_kernel_from_source(final_kernel, ax_cl_kernels::polar_name);
  }


  cl_kernel get_converter(ax_utils::CLProgram &program, AxVideoFormat in_format,
      AxVideoFormat out_format, int num_planes)
  {
    return kernel_cache.get_or_build(in_format, out_format, [&] {
      return build_kernel(program, in_format, out_format, 0, num_planes);
    });
  }

  int run(const buffer_details &in, const buffer_details &out, const polar_properties &prop)
  {
    auto num_planes = ax_utils::get_num_planes(in);
    bool start_flush = prop.downstream_supports_opencl == 0;
    cl_float max_radius = prop.max_radius;
    if (max_radius == 0.0f) {
      max_radius = calculate_max_radius(in, prop.center_x, prop.center_y);
    }
    cl_int4 image_dims = { in.width, in.height, out.width, out.height };

    if (auto frame = vk_frames.frame(in, out)) {
      auto &vk_kernel = frame->program->build_kernel_from_source(
          build_glsl_kernel_source(
              in.format, out.format, num_planes, frame->program->has_fp16()),
          "main");
      const auto color_matrix
          = ax_utils::get_color_conversion_matrix(in.format, out.format);
      frame->program->set_kernel_args(vk_kernel, 0, frame->in, frame->out, image_dims,
          ax_utils::build_strides(in, out), ax_utils::build_offsets(in, out, num_planes),
          static_cast<cl_float>(prop.center_x),
          static_cast<cl_float>(prop.center_y), max_radius,
          static_cast<cl_int>(prop.inverse), static_cast<cl_int>(prop.linear_polar),
          static_cast<cl_float>(prop.start_angle), static_cast<cl_int>(prop.rotate180),
          ax_utils::VkProgram::Mat34Rows{ color_matrix.s });
      ax_utils::dispatch_vulkan(*frame->program, vk_kernel, out.width, out.height, in, out);
      return 0;
    }

    //  Everything below this point builds or touches OpenCL, so it all sits
    //  after the Vulkan decision: on a machine with no OpenCL device, asking
    //  for one is fatal rather than merely wasteful.
    auto converter = get_converter(cl(), in.format, out.format, num_planes);
    auto outbuf = cl().create_buffer(out, CL_MEM_WRITE_ONLY | CL_MEM_USE_HOST_PTR);
    auto ri = ax_utils::prepare_run_inputs(cl(), in, out, num_planes);
    cl().set_kernel_args(converter, 0, ri.in_bufs, *outbuf, image_dims,
        ri.strides, ri.offsets, static_cast<cl_float>(prop.center_x),
        static_cast<cl_float>(prop.center_y), max_radius,
        static_cast<cl_int>(prop.inverse), static_cast<cl_int>(prop.linear_polar),
        static_cast<cl_float>(prop.start_angle),
        static_cast<cl_int>(prop.rotate180), ri.color_matrix);
    return run_kernel(cl(), converter, in, out, ri.in_bufs[0], outbuf, start_flush);
  }

  //  The `vulkan` property: how a pipeline asks this operator to run its
  //  kernel on Vulkan rather than OpenCL.
  void request_vulkan(bool requested)
  {
    vk_frames.request(requested);
  }

  bool can_use_dmabuf() const
  {
    //  Asked during caps negotiation, before any frame. With Vulkan requested
    //  it must not build an OpenCL device to answer; the Vulkan device does.
    return vk_frames.requested() ? ax_utils::vulkan_compute_can_import_dmabuf() :
                                   cl().can_use_dmabuf();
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
  int error{};
  ax_utils::KernelCache kernel_cache;
};

extern "C" const std::unordered_set<std::string> &
allowed_properties()
{
  static const std::unordered_set<std::string> allowed_properties{ "center_x",
    "center_y", "max_radius", "inverse", "linear_polar", "format", "width",
    "height", "size", "start_angle", "rotate180", "vulkan" };
  return allowed_properties;
}

extern "C" std::shared_ptr<void>
init_and_set_static_properties_with_context(
    const std::unordered_map<std::string, std::string> &input, void *context, Ax::Logger &logger)
{
  auto prop = std::make_shared<polar_properties>();

  prop->center_x
      = Ax::get_property(input, "center_x", "polar_static_properties", prop->center_x);
  prop->center_y
      = Ax::get_property(input, "center_y", "polar_static_properties", prop->center_y);
  prop->max_radius = Ax::get_property(
      input, "max_radius", "polar_static_properties", prop->max_radius);
  prop->inverse
      = Ax::get_property(input, "inverse", "polar_static_properties", prop->inverse);
  prop->linear_polar = Ax::get_property(
      input, "linear_polar", "polar_static_properties", prop->linear_polar);
  prop->format = Ax::get_property(input, "format", "polar_dynamic_properties", prop->format);
  prop->size = Ax::get_property(input, "size", "polar_static_properties", prop->size);
  prop->width = Ax::get_property(input, "width", "polar_static_properties", prop->width);
  prop->height = Ax::get_property(input, "height", "polar_static_properties", prop->height);
  prop->start_angle = Ax::get_property(
      input, "start_angle", "polar_static_properties", prop->start_angle);
  prop->rotate180 = Ax::get_property(
      input, "rotate180", "polar_static_properties", prop->rotate180);

  prop->polar_transform = std::make_unique<CLPolarTransform>(
      static_cast<opencl_details *>(context), logger);
  prop->polar_transform->request_vulkan(
      Ax::get_property(input, "vulkan", "polar_static_properties", false));
  if (prop->size > 0 && (prop->width > 0 || prop->height > 0)) {
    throw std::runtime_error("You must provide only one of width/height or size");
  }

  return prop;
}

extern "C" void
set_dynamic_properties(const std::unordered_map<std::string, std::string> &input,
    polar_properties *prop, Ax::Logger & /*logger*/)
{
  prop->downstream_supports_opencl = Ax::get_property(input, "downstream_supports_opencl",
      "polar_dynamic_properties", prop->downstream_supports_opencl);
}


std::pair<int, int>
determine_width_height(const AxVideoInterface &in_info, int size)
{
  auto width = in_info.info.width;
  auto height = in_info.info.height;
  auto height_is_shortest = height < width;
  auto scale = height_is_shortest ? static_cast<double>(size) / height :
                                    static_cast<double>(size) / width;
  return { static_cast<int>(std::round(width * scale)),
    static_cast<int>(std::round(height * scale)) };
}

constexpr auto &valid_formats = ax_utils::rgb_family_output_formats;

const char *name = "Polar Transform";

extern "C" AxDataInterface
set_output_interface(const AxDataInterface &interface,
    const polar_properties *prop, Ax::Logger &logger)
{
  AxDataInterface output{};
  if (std::holds_alternative<AxVideoInterface>(interface)) {
    auto in_info = std::get<AxVideoInterface>(interface);
    auto out_info = in_info;
    auto width = in_info.info.width;
    int height = in_info.info.height;
    if (prop->size) {
      std::tie(width, height) = determine_width_height(in_info, prop->size);
    } else if (prop->width != 0 && prop->height != 0) {
      width = prop->width;
      height = prop->height;
    }
    out_info.info.width = width;
    out_info.info.height = height;
    out_info.info.actual_height = height;

    auto format = prop->format.empty() ? out_info.info.format :
                                         AxVideoFormatFromString(prop->format);
    out_info.info.format = format;
    Ax::validate_output_format(out_info.info.format, prop->format, name, valid_formats);
    out_info.info.stride = width * AxVideoFormatNumChannels(format);
    out_info.strides.assign(1, size_t(out_info.info.stride));
    out_info.offsets.assign(1, size_t{ 0 });
    output = out_info;
  }
  return output;
}

extern "C" void
transform(const AxDataInterface &input, const AxDataInterface &output,
    const polar_properties *prop, unsigned int, unsigned int,
    std::unordered_map<std::string, std::unique_ptr<AxMetaBase>> &, Ax::Logger &logger)
{
  auto in_info = std::get<AxVideoInterface>(input);
  auto out_info = std::get<AxVideoInterface>(output);

  auto input_details = ax_utils::extract_buffer_details(input);
  if (input_details.size() != 1) {
    throw std::runtime_error("polar transform works on single video input only");
  }

  auto output_details = ax_utils::extract_buffer_details(output);
  if (output_details.size() != 1) {
    throw std::runtime_error("polar transform works on single video output only");
  }
  ax_utils::require_opencl_input_format(input_details[0].format, "Polar Transform");
  Ax::validate_output_format(output_details[0].format, prop->format, name, valid_formats);
  prop->polar_transform->run(input_details[0], output_details[0], *prop);
}

extern "C" int
query_supports(Ax::PluginFeature feature, const polar_properties *prop, Ax::Logger &logger)
{
  if (feature == Ax::PluginFeature::opencl_buffers) {
    return 1;
  }
  if (feature == Ax::PluginFeature::dmabuf_buffers) {
    return prop->polar_transform->can_use_dmabuf();
  }
  return 0;
}
