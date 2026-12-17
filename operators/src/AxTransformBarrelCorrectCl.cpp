// Copyright Axelera AI, 2024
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


class CLBarrelCorrect;
struct barrelcorrect_properties {
  int width{};
  int height{};
  int size{};
  std::vector<cl_float> camera_props;
  std::vector<cl_float> distort_coefs;
  bool normalised{ true };
  std::string out_format{};
  bool downstream_supports_opencl{ false };
  std::unique_ptr<CLBarrelCorrect> barrelcorrect;
};

//  The same kernel in GLSL, for the Vulkan compute path. Barrel correct
//  samples bilinear at a radially distorted coordinate.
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
  src += ax_utils::get_glsl_params_block(in_format, num_planes, ax_cl_kernels::barrel_glsl_params);
  //  The OpenCL leaves the image description's crop at zero and passes fill 0.
  src += ax_utils::get_glsl_image_description({ "p.image_dims.x", "p.image_dims.y" });
  src += ax_utils::get_glsl_common_utils();
  src += input.input_params;
  src += output.input_params;
  src += ax_cl_kernels::barrel_glsl;
  src += input.sampler;
  src += output.sampler;
  src += "}\n";
  return src;
}

using ax_utils::buffer_details;
using ax_utils::CLProgram;
using ax_utils::opencl_details;

ax_utils::CLProgram::ax_kernel
build_kernel(ax_utils::CLProgram &program, AxVideoFormat in_format,
    AxVideoFormat out_format, int num_planes)
{
  bool fp16 = program.has_fp16();
  auto input_details = ax_utils::get_input_details(
      in_format, ax_utils::Interpolation::bilinear, num_planes);
  auto output_details = ax_utils::get_output_details(in_format, out_format);

  const auto &out_type = output_details.out_type;
  const auto &output_code = output_details.sampler;
  const auto &sampler_code = input_details.sampler;

  auto n = snprintf(nullptr, 0, ax_cl_kernels::barrel,
      input_details.input_params.c_str(), out_type.c_str());
  std::vector<char> buffer(n + 1);
  snprintf(buffer.data(), buffer.size(), ax_cl_kernels::barrel,
      input_details.input_params.c_str(), out_type.c_str());
  auto final_kernel = std::string(buffer.data());
  final_kernel += sampler_code;
  final_kernel += output_code;
  final_kernel = ax_utils::get_kernel_utils(0, fp16) + final_kernel;
  return program.build_kernel_from_source(final_kernel, ax_cl_kernels::barrel_name);
}

cv::Mat
determine_optimal_matrix(const std::vector<cl_float> &distort_coefs,
    std::span<float> camera_props, const buffer_details &in)
{
  //  Create the input matrix
  auto input_matrix = cv::Mat({ 3, 3 }, {
                                            camera_props[0],
                                            0.0F,
                                            camera_props[2],
                                            0.0F,
                                            camera_props[1],
                                            camera_props[3],
                                            0.0F,
                                            0.0F,
                                            1.0F,
                                        });
  // [TODO]
  // return cv::getOptimalNewCameraMatrix(input_matrix, distort_coefs,
  //     cv::Size(in.width, in.height), 0, cv::Size(in.width, in.height));
  return input_matrix;
}

class CLBarrelCorrect
{
  using buffer = CLProgram::ax_buffer;

  public:
  CLBarrelCorrect(opencl_details *context, Ax::Logger &logger)
      : cl_context(context ? std::optional<ax_utils::opencl_details>(*context) : std::nullopt),
        cl_logger(logger),
        vk_frames(logger, "barrelcorrect_cl")
  {
  }

  cl_kernel get_converter(ax_utils::CLProgram &program, AxVideoFormat in_format,
      AxVideoFormat out_format, int num_planes)
  {
    return kernel_cache.get_or_build(in_format, out_format,
        [&] { return build_kernel(program, in_format, out_format, num_planes); });
  }

  int run(const buffer_details &in, const buffer_details &out,
      const barrelcorrect_properties &prop)
  {
    auto num_planes = ax_utils::get_num_planes(in);
    bool start_flush = !prop.downstream_supports_opencl;
    auto width = prop.normalised ? static_cast<float>(in.width) : 1.0F;
    auto height = prop.normalised ? static_cast<float>(in.height) : 1.0F;
    auto original_camera_props = std::array<cl_float, 4>{
      prop.camera_props[0] * width,
      prop.camera_props[1] * height,
      prop.camera_props[2] * width,
      prop.camera_props[3] * height,
    };
    auto x_scale = static_cast<float>(in.width) / static_cast<float>(out.width);
    auto y_scale = static_cast<float>(in.height) / static_cast<float>(out.height);
    if (camera_props.empty()) {
      auto new_matrix
          = determine_optimal_matrix(prop.distort_coefs, original_camera_props, in);
      camera_props = {
        new_matrix.at<float>(0, 0),
        new_matrix.at<float>(1, 1),
        new_matrix.at<float>(0, 2),
        new_matrix.at<float>(1, 2),
      };
    }
    cl_int4 image_dims = { in.width, in.height, out.width, out.height };
    //  init_and_set_static_properties_with_context checks there are five.
    const cl_float8 coefs{ { prop.distort_coefs[0], prop.distort_coefs[1],
        prop.distort_coefs[2], prop.distort_coefs[3], prop.distort_coefs[4] } };

    if (auto frame = vk_frames.frame(in, out)) {
      auto &vk_kernel = frame->program->build_kernel_from_source(
          build_glsl_kernel_source(
              in.format, out.format, num_planes, frame->program->has_fp16()),
          "main");
      //  The float8 split in two, as the GLSL block declares it.
      const cl_float4 coefs_lo{ { coefs.s[0], coefs.s[1], coefs.s[2], coefs.s[3] } };
      const cl_float4 coefs_hi{ { coefs.s[4], coefs.s[5], coefs.s[6], coefs.s[7] } };
      const cl_float4 original{ { original_camera_props[0], original_camera_props[1],
          original_camera_props[2], original_camera_props[3] } };
      const cl_float4 optimal{ { camera_props[0], camera_props[1],
          camera_props[2], camera_props[3] } };
      const auto color_matrix
          = ax_utils::get_color_conversion_matrix(in.format, out.format);
      frame->program->set_kernel_args(vk_kernel, 0, frame->in, frame->out,
          image_dims, ax_utils::build_strides(in, out),
          ax_utils::build_offsets(in, out, num_planes), x_scale, y_scale, original, optimal,
          coefs_lo, coefs_hi, ax_utils::VkProgram::Mat34Rows{ color_matrix.s });
      ax_utils::dispatch_vulkan(*frame->program, vk_kernel, out.width, out.height, in, out);
      return 0;
    }

    //  Everything below builds or touches OpenCL, so it all sits after the
    //  Vulkan decision: that path must not create a cl_mem it never uses, and
    //  on a machine with no OpenCL device it must not ask for one at all.
    auto converter = get_converter(cl(), in.format, out.format, num_planes);
    auto outbuf = cl().create_buffer(out, CL_MEM_WRITE_ONLY | CL_MEM_USE_HOST_PTR);
    auto ri = ax_utils::prepare_run_inputs(cl(), in, out, num_planes);
    cl().set_kernel_args(converter, 0, ri.in_bufs, *outbuf, image_dims,
        ri.strides, ri.offsets, x_scale, y_scale, original_camera_props,
        camera_props, coefs, ri.color_matrix);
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
  std::vector<cl_float> camera_props{};
};

extern "C" const std::unordered_set<std::string> &
allowed_properties()
{
  static const std::unordered_set<std::string> allowed_properties{
    "camera_props",
    "distort_coefs",
    "out_format",
    "format",
    "normalized_properties",
    "width",
    "height",
    "size",
    "vulkan",
  };
  return allowed_properties;
}

extern "C" std::shared_ptr<void>
init_and_set_static_properties_with_context(
    const std::unordered_map<std::string, std::string> &input, void *context, Ax::Logger &logger)
{
  auto prop = std::make_shared<barrelcorrect_properties>();

  prop->camera_props = Ax::get_property(input, "camera_props",
      "barrelcorrect_static_properties", prop->camera_props);
  prop->distort_coefs = Ax::get_property(input, "distort_coefs",
      "barrelcorrect_static_properties", prop->distort_coefs);
  prop->out_format = Ax::get_property(
      input, "out_format", "barrelcorrect_dynamic_properties", prop->out_format);
  prop->out_format = Ax::get_property(
      input, "format", "barrelcorrect_dynamic_properties", prop->out_format);

  prop->normalised = Ax::get_property(input, "normalized_properties",
      "barrelcorrect_static_properties", prop->normalised);
  prop->size = Ax::get_property(input, "size", "barrelcorrect_static_properties", prop->size);
  prop->width = Ax::get_property(
      input, "width", "barrelcorrect_static_properties", prop->width);
  prop->height = Ax::get_property(
      input, "height", "barrelcorrect_static_properties", prop->height);

  constexpr auto camera_props_size = 4;
  if (prop->camera_props.size() != camera_props_size) {
    throw std::runtime_error("camera_props must have 4 values");
  }
  constexpr auto distort_coefs_size = 5;
  if (prop->distort_coefs.size() != distort_coefs_size) {
    throw std::runtime_error("distort_coefs must have 5 values");
  }
  prop->barrelcorrect = std::make_unique<CLBarrelCorrect>(
      static_cast<opencl_details *>(context), logger);
  prop->barrelcorrect->request_vulkan(
      Ax::get_property(input, "vulkan", "barrelcorrect_static_properties", false));
  if (prop->size > 0 && (prop->width > 0 || prop->height > 0)) {
    throw std::runtime_error("You must provide only one of width/height or size");
  }

  return prop;
}

extern "C" void
set_dynamic_properties(const std::unordered_map<std::string, std::string> &input,
    barrelcorrect_properties *prop, Ax::Logger & /*logger*/)
{
  prop->downstream_supports_opencl = Ax::get_property(input, "downstream_supports_opencl",
      "barrelcorrect_dynamic_properties", prop->downstream_supports_opencl);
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

const char *const name = "Barrel Correction";

extern "C" AxDataInterface
set_output_interface(const AxDataInterface &interface,
    const barrelcorrect_properties *prop, Ax::Logger &logger)
{
  AxDataInterface output{};
  if (std::holds_alternative<AxVideoInterface>(interface)) {
    auto in_info = std::get<AxVideoInterface>(interface);
    auto out_info = in_info;
    auto width = in_info.info.width;
    int height = in_info.info.height;
    if (prop->size != 0) {
      std::tie(width, height) = determine_width_height(in_info, prop->size);
    } else if (prop->width != 0 && prop->height != 0) {
      width = prop->width;
      height = prop->height;
    }
    out_info.info.width = width;
    out_info.info.height = height;
    out_info.info.actual_height = height;

    auto format = prop->out_format.empty() ? out_info.info.format :
                                             AxVideoFormatFromString(prop->out_format);
    out_info.info.format = format;
    Ax::validate_output_format(out_info.info.format, prop->out_format, name, valid_formats);
    output = out_info;
  }
  return output;
}

extern "C" void
transform(const AxDataInterface &input, const AxDataInterface &output,
    const barrelcorrect_properties *prop, unsigned int /*subframe_idx*/,
    unsigned int /*total_subframes*/,
    std::unordered_map<std::string, std::unique_ptr<AxMetaBase>> & /*meta*/,
    Ax::Logger &logger)
{
  auto in_info = std::get<AxVideoInterface>(input);
  auto out_info = std::get<AxVideoInterface>(output);

  //  Validate input and output formats

  auto input_details = ax_utils::extract_buffer_details(input);
  if (input_details.size() != 1) {
    throw std::runtime_error("resize works on single video input only");
  }

  auto output_details = ax_utils::extract_buffer_details(output);
  if (output_details.size() != 1) {
    throw std::runtime_error("resize works on single video output only");
  }
  ax_utils::require_opencl_input_format(input_details[0].format, "Barrel Correction");
  Ax::validate_output_format(output_details[0].format, prop->out_format, name, valid_formats);
  prop->barrelcorrect->run(input_details[0], output_details[0], *prop);
}

extern "C" int
query_supports(Ax::PluginFeature feature, const barrelcorrect_properties *prop,
    Ax::Logger &logger)
{
  if (feature == Ax::PluginFeature::opencl_buffers) {
    return 1;
  }
  if (feature == Ax::PluginFeature::dmabuf_buffers) {
    return prop->barrelcorrect->can_use_dmabuf();
  }
  return Ax::PluginFeatureDefaults(feature);
}
