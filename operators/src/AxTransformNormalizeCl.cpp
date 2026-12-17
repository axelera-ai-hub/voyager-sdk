// Copyright Axelera AI, 2024
#include <array>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <unordered_set>
#include "AxDataInterface.h"
#include "AxLog.hpp"
#include "AxMeta.hpp"
#include "AxOpUtils.hpp"
#include "AxUtils.hpp"

#include "AxOpenCl.hpp"

#include <optional>
#include "AxVulkanFrame.hpp"

class CLNormalize;

struct normalize_properties {
  float quant_scale;
  float quant_zeropoint;
  std::vector<cl_float> add;
  std::vector<cl_float> mul;
  std::unique_ptr<CLNormalize> normalize;
  bool to_tensor{};
  bool downstream_supports_opencl{};
};

const char *kernel_cl = R"##(
__kernel void quantize_rgba(const int heightA, const int widthA, const int strideIn, const int strideOut,
__global const uchar4 *in, __global char4 *out, REAL4 mul, REAL4 add) {
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (row < heightA && col < widthA){
      const int in_idx = row  * (strideIn >> 2) + col;
      const int out_idx = row * (strideOut >> 2) + col;
      out[out_idx] = convert_char4_sat(mad(CONVERT_REAL4(in[in_idx]), mul, add));
    }
}

__kernel void quantize_rgb(const int heightA, const int widthA, const int strideIn, const int strideOut,
__global const uchar *in, __global char4 *out, REAL4 mul, REAL4 add) {
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (row < heightA && col < widthA){
      __global const uchar * p_in = in + (row * strideIn);
      const int out_idx = row * (strideOut >> 2) + col;
      uchar4 in_val = (uchar4)(vload3(col, p_in), 0);
      out[out_idx] = convert_char4_sat(mad(CONVERT_REAL4(in_val), mul, add));
    }
}

__kernel void quantize_grey(const int heightA, const int widthA, const int strideIn, const int strideOut,
__global const uchar *in, __global char *out, REAL4 mul, REAL4 add) {
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (row < heightA && col < widthA){
      const int in_idx = row  * strideIn + col;
      const int out_idx = row * strideOut + col;
      out[out_idx] = convert_char_sat(mad(in[in_idx], mul.x, add.x));
    }
}

)##";

//  The same three kernels in GLSL, for the Vulkan compute path. Normalize does
//  not sample: it walks the image once, scales and biases each channel and
//  quantises into signed char. So it shares none of the sampler fragments,
//  only the saturating conversions -- and it carries no colour matrix, which
//  is why color_convert_float is emitted with the store fragments rather than
//  with the common utils.
//
//  One kernel per channel count, chosen the way the OpenCL chooses between its
//  three: 4 is packed RGBA, 3 is three bytes at a stride, 1 is grey.
//
//  mul and add reach the shader as vec4 and are converted to REAL inside it.
//  The OpenCL passes them already narrowed to half when the device has fp16;
//  narrowing the same float to the same half in the shader gives the same
//  value, and it keeps one uniform block for both precisions.
std::string
build_glsl_kernel_source(int channels, bool use_fp16)
{
  //  The same three the OpenCL path builds kernels for. Anything else would
  //  otherwise fall into the three-byte branch below and write nonsense.
  if (channels != 1 && channels != 3 && channels != 4) {
    throw std::runtime_error("Unsupported number of channels for normalize: "
                             + std::to_string(channels));
  }
  std::string src = ax_utils::get_glsl_kernel_utils(use_fp16);
  src += R"##(
layout(std430, binding = 0) readonly buffer InBuf { uint8_t b[]; } src;
layout(std430, binding = 1) writeonly buffer OutBuf { uint8_t b[]; } dst;

layout(std140, binding = 2) uniform Params {
    int  heightA;
    int  widthA;
    int  strideIn;
    int  strideOut;
    vec4 mul;
    vec4 add;
} p;
)##";
  src += ax_utils::get_glsl_common_utils();
  src += R"##(
void main() {
    int col = int(gl_GlobalInvocationID.x);
    int row = int(gl_GlobalInvocationID.y);
    if (row >= p.heightA || col >= p.widthA) {
        return;
    }
)##";
  if (channels == 1) {
    src += R"##(    float v = float(uint(src.b[row * p.strideIn + col]));
    float q = float(REAL(v) * REAL(p.mul.x) + REAL(p.add.x));
    dst.b[row * p.strideOut + col] = uint8_t(sat_char_as_uchar(q));
}
)##";
  } else {
    //  The three-channel form reads three bytes and leaves the fourth zero,
    //  which is what the OpenCL's vload3 into a uchar4 does -- not 255.
    src += channels == 4 ?
               R"##(    int i = row * p.strideIn + col * 4;
    vec4 v = vec4(uint(src.b[i]), uint(src.b[i + 1]), uint(src.b[i + 2]), uint(src.b[i + 3]));
)##" :
               R"##(    int i = row * p.strideIn + col * 3;
    vec4 v = vec4(uint(src.b[i]), uint(src.b[i + 1]), uint(src.b[i + 2]), 0.0);
)##";
    src += R"##(    vec4 q = vec4(REAL4(v) * REAL4(p.mul) + REAL4(p.add));
    uvec4 c = sat_char4_as_uchar4(q);
    int o = row * p.strideOut + col * 4;
    dst.b[o]     = uint8_t(c.x);
    dst.b[o + 1] = uint8_t(c.y);
    dst.b[o + 2] = uint8_t(c.z);
    dst.b[o + 3] = uint8_t(c.w);
}
)##";
  }
  return src;
}

/// This struct represents both video or tensor data
using ax_utils::buffer_details;

using ax_utils::CLProgram;

class CLNormalize
{
  public:
  using buffer = CLProgram::ax_buffer;
  using kernel = CLProgram::ax_kernel;

  CLNormalize(ax_utils::opencl_details *context, Ax::Logger &logger)
      : cl_context(context ? std::optional<ax_utils::opencl_details>(*context) : std::nullopt),
        cl_logger(logger),
        quantize_rgba{ nullptr },
        quantize_rgb{ nullptr },
        quantize_grey{ nullptr },
        vk_frames(logger, "normalize_cl")
  {
  }

  cl_kernel get_kernel(const buffer_details &in)
  {
    //  Built here rather than in the constructor, because building them needs
    //  an OpenCL device and only this, the OpenCL path, ever uses them.
    if (!quantize_rgba) {
      auto source = ax_utils::get_kernel_utils(0, cl().has_fp16()) + kernel_cl;
      quantize_rgba = cl().build_kernel_from_source(source, "quantize_rgba");
      quantize_rgb = cl().get_kernel("quantize_rgb");
      quantize_grey = cl().get_kernel("quantize_grey");
    }
    if (in.channels == 4) {
      return *quantize_rgba;
    } else if (in.channels == 3) {
      return *quantize_rgb;
    } else if (in.channels == 1) {
      return *quantize_grey;
    } else {
      throw std::runtime_error("Unsupported number of channels for normalize: "
                               + std::to_string(in.channels));
    }
  }

  void run(const buffer_details &in, const buffer_details &out, const normalize_properties &prop)
  {
    bool start_flush = !prop.downstream_supports_opencl;

    if (auto frame = vk_frames.frame(in, out)) {
      auto &vk_kernel = frame->program->build_kernel_from_source(
          build_glsl_kernel_source(in.channels, frame->program->has_fp16()), "main");
      const cl_float4 mul{ { prop.mul[0], prop.mul[1], prop.mul[2], prop.mul[3] } };
      const cl_float4 add{ { prop.add[0], prop.add[1], prop.add[2], prop.add[3] } };
      frame->program->set_kernel_args(vk_kernel, 0, frame->in, frame->out,
          (cl_int) out.height, (cl_int) out.width, (cl_int) in.stride,
          (cl_int) out.stride, mul, add);
      ax_utils::dispatch_vulkan(*frame->program, vk_kernel, out.width, out.height, in, out);
      return;
    }

    auto inpbuf = cl().create_buffer(in, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR);
    auto outbuf = cl().create_buffer(out, CL_MEM_WRITE_ONLY | CL_MEM_USE_HOST_PTR);

    auto kernel = get_kernel(in);
    if (cl().has_fp16()) {
      std::array<float, 4> mul_arr{ prop.mul[0], prop.mul[1], prop.mul[2], prop.mul[3] };
      std::array<float, 4> add_arr{ prop.add[0], prop.add[1], prop.add[2], prop.add[3] };
      cl().set_kernel_args(kernel, 0, out.height, out.width, in.stride, out.stride,
          *inpbuf, *outbuf, ax_utils::to_half4(mul_arr), ax_utils::to_half4(add_arr));
    } else {
      cl().set_kernel_args(kernel, 0, out.height, out.width, in.stride,
          out.stride, *inpbuf, *outbuf, prop.mul, prop.add);
    }
    run_kernel(cl(), kernel, in, out, inpbuf, outbuf, start_flush);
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
  int error{};
  kernel quantize_rgba{ nullptr };
  kernel quantize_rgb{ nullptr };
  kernel quantize_grey{ nullptr };
  ax_utils::VulkanFrames vk_frames;
};

extern "C" const std::unordered_set<std::string> &
allowed_properties()
{
  static const std::unordered_set<std::string> allowed_properties{
    "mean",
    "std",
    "quant_scale",
    "quant_zeropoint",
    "to_tensor",
    "vulkan",
  };
  return allowed_properties;
}

extern "C" std::shared_ptr<void>
init_and_set_static_properties_with_context(
    const std::unordered_map<std::string, std::string> &input, void *context, Ax::Logger &logger)
{
  auto prop = std::make_shared<normalize_properties>();
  prop->to_tensor = Ax::get_property(
      input, "to_tensor", "normalize_dynamic_properties", prop->to_tensor);

  prop->quant_scale = Ax::get_property(
      input, "quant_scale", "normalize_dynamic_properties", prop->quant_scale);
  prop->quant_zeropoint = Ax::get_property(input, "quant_zeropoint",
      "normalize_dynamic_properties", prop->quant_zeropoint);
  auto mean = Ax::get_property(
      input, "mean", "normalize_dynamic_properties", std::vector<cl_float>());
  auto std = Ax::get_property(
      input, "std", "normalize_dynamic_properties", std::vector<cl_float>());
  if (mean.empty() && std.empty()) {
    throw std::runtime_error("mean or std or both must be specified in inplace_normalize");
  }
  if (mean.empty()) {
    mean = std::vector<float>(std.size(), 0.0);
  }
  if (std.empty()) {
    std = std::vector<float>(mean.size(), 1.0);
  }
  if (mean.size() != std.size()) {
    throw std::runtime_error("mean and std must have equal lengths in inplace_normalize");
  }
  const auto max_size = 4;
  auto size = std::max(max_size, static_cast<int>(mean.size()));
  prop->add.resize(size, 0.0F);
  prop->mul.resize(size, 1.0F);
  for (int i = 0; i < mean.size(); ++i) {
    prop->mul[i] = 1.0 / (prop->quant_scale * std[i]);
    prop->add[i] = prop->quant_zeropoint - prop->mul[i] * mean[i];
    constexpr float inv_255 = 1.0 / 255.0;
    prop->mul[i] *= inv_255;
  }
  prop->normalize = std::make_unique<CLNormalize>(
      static_cast<ax_utils::opencl_details *>(context), logger);
  prop->normalize->request_vulkan(
      Ax::get_property(input, "vulkan", "normalize_cl_static_properties", false));
  return prop;
}

extern "C" void
set_dynamic_properties(const std::unordered_map<std::string, std::string> &input,
    normalize_properties *prop, Ax::Logger & /*logger*/)
{
  prop->downstream_supports_opencl = Ax::get_property(input, "downstream_supports_opencl",
      "normalize_cl_static_properties", prop->downstream_supports_opencl);
}

extern "C" AxDataInterface
set_output_interface(const AxDataInterface &interface,
    const normalize_properties *prop, Ax::Logger &logger)
{
  auto in_details = ax_utils::extract_buffer_details(interface);
  auto out_channels = in_details[0].channels == 1 ? 1 : 4;
  if (prop->to_tensor) {
    if (std::holds_alternative<AxVideoInterface>(interface)) {
      auto &info = std::get<AxVideoInterface>(interface).info;
      AxTensorsInterface output
          = { { { 1, info.height, info.width, out_channels }, 1, nullptr } };
      return AxDataInterface(output);
    }
  }
  AxDataInterface output = interface;
  if (auto *video = std::get_if<AxVideoInterface>(&output)) {
    //  Output is always 8-bit signed char
    video->info.format = AxVideoFormat::RGBA;
  } else if (auto *tensors = std::get_if<AxTensorsInterface>(&output)) {
    for (auto &tensor : *tensors) {
      if (tensor.sizes.size() < 4) {
        logger(AX_ERROR)
            << "normalize: tensor must have at least 4 dimensions" << std::endl;
        throw std::runtime_error("normalize: tensor must have at least 4 dimensions");
      }
      tensor.sizes[3] = out_channels;
    }
  }
  return output;
}


extern "C" void
transform(const AxDataInterface &input, const AxDataInterface &output,
    const normalize_properties *prop, unsigned int, unsigned int,
    std::unordered_map<std::string, std::unique_ptr<AxMetaBase>> &, Ax::Logger &logger)
{
  //  Here we need to configure the parameters for the OpenCL kernel
  //  and run the kernel
  auto input_details = ax_utils::extract_buffer_details(input);
  if (input_details.size() != 1) {
    throw std::runtime_error("normalize works on single tensor (possibly batched) input only");
  }

  auto output_details = ax_utils::extract_buffer_details(output);
  if (output_details.size() != 1) {
    throw std::runtime_error("normalize works on single tensor (possibly batched) output only");
  }
  prop->normalize->run(input_details[0], output_details[0], *prop);
}

extern "C" bool
query_supports(Ax::PluginFeature feature, const normalize_properties *prop, Ax::Logger &logger)
{
  if (feature == Ax::PluginFeature::dmabuf_buffers) {
    return prop->normalize->can_use_dmabuf();
  }
  return Ax::PluginFeatureDefaults(feature);
}
