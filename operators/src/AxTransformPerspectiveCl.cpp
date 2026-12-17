// Copyright Axelera AI, 2024
#include <array>
#include <filesystem>
#include <fstream>
#include <set>
#include <string_view>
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

/**
 * This file implements perspective transformation using OpenCL.
 *
 * The transformation uses a 3x3 homography matrix provided in row-major order:
 * [ m00 m01 m02 ]
 * [ m10 m11 m12 ]
 * [ m20 m21 m22 ]
 *
 * For optimization and alignment purposes, we convert this to a 4x4 matrix:
 * [ m00 m01 m02 0 ]
 * [ m10 m11 m12 0 ]
 * [ m20 m21 m22 0 ]
 * [ 0   0   0   1 ]
 *
 * This allows us to use float4 operations in the kernel for better performance.
 */


class CLPerspective;
struct perspective_properties {
  std::vector<cl_float> matrix; // Original 3x3 matrix (row-major, 9 elements)
  std::vector<cl_float> matrix_4x4; // Converted 4x4 matrix (row-major, 16 elements)
  std::string out_format{};
  bool downstream_supports_opencl{ false };
  std::unique_ptr<CLPerspective> perspective;
};

//  The same kernel in GLSL, for the Vulkan compute path. Perspective samples
//  bilinear through a projective transform, so unlike the other operators it
//  keeps the perspective divide: its third matrix row is a real plane equation
//  rather than the constant {0,0,1} that resize and colour convert can assume.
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
  src += ax_utils::get_glsl_params_block(
      in_format, num_planes, ax_cl_kernels::perspective_glsl_params);
  //  The OpenCL leaves the image description's crop at zero and passes fill 0.
  src += ax_utils::get_glsl_image_description({ "p.image_dims.x", "p.image_dims.y" });
  src += ax_utils::get_glsl_common_utils();
  src += input.input_params;
  src += output.input_params;
  src += ax_cl_kernels::perspective_glsl;
  src += input.sampler;
  src += output.sampler;
  src += "}\n";
  return src;
}

using ax_utils::buffer_details;
using ax_utils::CLProgram;
using ax_utils::opencl_details;

class CLPerspective
{
  using buffer = CLProgram::ax_buffer;

  public:
  CLPerspective(opencl_details *ocl, Ax::Logger &logger)
      : cl_context(ocl ? std::optional<ax_utils::opencl_details>(*ocl) : std::nullopt),
        cl_logger(logger),
        vk_frames(logger, "perspective_cl")
  {
  }

  ax_utils::CLProgram::ax_kernel build_kernel(ax_utils::CLProgram &program,
      AxVideoFormat in_format, AxVideoFormat out_format, int flip_type, int num_planes)
  {
    auto input_details = ax_utils::get_input_details(
        in_format, ax_utils::Interpolation::bilinear, num_planes);
    auto output_details = ax_utils::get_output_details(in_format, out_format);

    const auto &output_code = output_details.sampler;
    const auto &sampler_code = input_details.sampler;

    auto n = snprintf(nullptr, 0, ax_cl_kernels::perspective,
        input_details.input_params.c_str(), output_details.out_type.c_str());
    std::vector<char> buffer(n + 1);
    snprintf(buffer.data(), buffer.size(), ax_cl_kernels::perspective,
        input_details.input_params.c_str(), output_details.out_type.c_str());
    auto final_kernel = std::string(buffer.data());

    final_kernel += sampler_code;
    final_kernel += output_code;
    final_kernel = ax_utils::get_kernel_utils(flip_type, program.has_fp16()) + final_kernel;

    return program.build_kernel_from_source(final_kernel, ax_cl_kernels::perspective_name);
  }

  cl_kernel get_converter(ax_utils::CLProgram &program, AxVideoFormat in_format,
      AxVideoFormat out_format, int num_planes)
  {
    return kernel_cache.get_or_build(in_format, out_format, [&] {
      return build_kernel(program, in_format, out_format, 0, num_planes);
    });
  }

  int run(const buffer_details &in, const buffer_details &out,
      const perspective_properties &prop)
  {
    auto num_planes = ax_utils::get_num_planes(in);
    bool start_flush = !prop.downstream_supports_opencl;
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
          ax_utils::VkProgram::Mat34Rows{ prop.matrix_4x4.data() },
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
        ri.strides, ri.offsets, prop.matrix_4x4, ri.color_matrix);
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
  static const std::unordered_set<std::string> allowed_properties{
    "matrix",
    "out_format",
    "format",
    "vulkan",
  };
  return allowed_properties;
}

extern "C" std::shared_ptr<void>
init_and_set_static_properties_with_context(
    const std::unordered_map<std::string, std::string> &input, void *context, Ax::Logger &logger)
{
  auto prop = std::make_shared<perspective_properties>();

  prop->matrix = Ax::get_property(
      input, "matrix", "perspective_static_properties", prop->matrix);
  prop->out_format = Ax::get_property(
      input, "out_format", "perspective_static_properties", prop->out_format);
  prop->out_format = Ax::get_property(
      input, "format", "perspective_static_properties", prop->out_format);

  constexpr auto matrix_size = 9;
  if (prop->matrix.size() != matrix_size) {
    throw std::runtime_error("Matrix size should be 9");
  }

  // Convert 3x3 row-major matrix to 4x4 row-major matrix
  prop->matrix_4x4.resize(16, 0.0f);

  // Copy the 3x3 matrix into the 4x4 matrix
  // [0 1 2]    [0 1 2 0]
  // [3 4 5] -> [3 4 5 0]
  // [6 7 8]    [6 7 8 0]
  //            [0 0 0 1]

  // First row
  prop->matrix_4x4[0] = prop->matrix[0]; // m00
  prop->matrix_4x4[1] = prop->matrix[1]; // m01
  prop->matrix_4x4[2] = prop->matrix[2]; // m02
  prop->matrix_4x4[3] = 0.0f; // m03

  // Second row
  prop->matrix_4x4[4] = prop->matrix[3]; // m10
  prop->matrix_4x4[5] = prop->matrix[4]; // m11
  prop->matrix_4x4[6] = prop->matrix[5]; // m12
  prop->matrix_4x4[7] = 0.0f; // m13

  // Third row
  prop->matrix_4x4[8] = prop->matrix[6]; // m20
  prop->matrix_4x4[9] = prop->matrix[7]; // m21
  prop->matrix_4x4[10] = prop->matrix[8]; // m22
  prop->matrix_4x4[11] = 0.0f; // m23

  // Fourth row
  prop->matrix_4x4[12] = 0.0f; // m30
  prop->matrix_4x4[13] = 0.0f; // m31
  prop->matrix_4x4[14] = 0.0f; // m32
  prop->matrix_4x4[15] = 1.0f; // m33

  logger(AX_INFO) << "Converted 3x3 perspective matrix to 4x4 matrix" << std::endl;

  prop->perspective = std::make_unique<CLPerspective>(
      static_cast<opencl_details *>(context), logger);
  prop->perspective->request_vulkan(
      Ax::get_property(input, "vulkan", "perspective_static_properties", false));
  return prop;
}

extern "C" void
set_dynamic_properties(const std::unordered_map<std::string, std::string> &input,
    perspective_properties *prop, Ax::Logger & /*logger*/)
{
  prop->downstream_supports_opencl = Ax::get_property(input, "downstream_supports_opencl",
      "perspective_dynamic_properties", prop->downstream_supports_opencl);
}

constexpr auto &valid_formats = ax_utils::rgb_family_output_formats;

const char *name = "Perspective";

extern "C" AxDataInterface
set_output_interface(const AxDataInterface &interface,
    const perspective_properties *prop, Ax::Logger &logger)
{
  AxDataInterface output{};
  if (std::holds_alternative<AxVideoInterface>(interface)) {
    auto in_info = std::get<AxVideoInterface>(interface);
    auto out_info = in_info;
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
    const perspective_properties *prop, unsigned int, unsigned int,
    std::unordered_map<std::string, std::unique_ptr<AxMetaBase>> &, Ax::Logger &logger)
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
  ax_utils::require_opencl_input_format(input_details[0].format, "Perspective");
  Ax::validate_output_format(output_details[0].format, prop->out_format, name, valid_formats);

  prop->perspective->run(input_details[0], output_details[0], *prop);
}

extern "C" bool
query_supports(Ax::PluginFeature feature, const perspective_properties *prop, Ax::Logger &logger)
{
  if (feature == Ax::PluginFeature::opencl_buffers) {
    return true;
  }
  if (feature == Ax::PluginFeature::dmabuf_buffers) {
    return prop->perspective->can_use_dmabuf();
  }
  return Ax::PluginFeatureDefaults(feature);
}
