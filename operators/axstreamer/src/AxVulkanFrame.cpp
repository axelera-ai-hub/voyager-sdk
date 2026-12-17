// Copyright Axelera AI, 2026
#include "AxVulkanFrame.hpp"

#include "AxGpuWraps.hpp"
#include "AxOpenCl.hpp"

#include <stdexcept>
#include <utility>
#include <variant>

namespace
{

//  The memory behind a frame, or nothing and a reason. The reason matters
//  more than it looks: with Vulkan requested, this is what turns "the frame
//  cannot be used" into a message naming one cause rather than listing every
//  possibility and leaving the reader to work out which applies.
//
//  An opencl_buffer owns its memory, so it also sets `wraps` to its own: that
//  buffer, not whoever handed it over, knows when the memory goes.
std::optional<ax_utils::VkProgram::Memory>
frame_memory(const ax_utils::buffer_details &b, std::string &why, ax_utils::GpuWraps *&wraps)
{
  const auto size = static_cast<std::size_t>(ax_utils::determine_buffer_size(b));
  if (auto *p = std::get_if<void *>(&b.data); p && *p) {
    return ax_utils::VkProgram::HostBuffer{ *p, size };
  }

  //  One OpenCL-allocated memory, however it arrived: directly, or as a
  //  single-memory frame that the allocator still wraps in a plane list.
  const auto from_opencl_buffer
      = [&size, &why, &wraps](
            opencl_buffer *ocl) -> std::optional<ax_utils::VkProgram::Memory> {
    if (ocl == nullptr) {
      why = "the OpenCL buffer behind it is null";
      return std::nullopt;
    }
    if (ocl->mapped != nullptr || ocl->event) {
      why = "the OpenCL buffer behind it has a mapping in flight";
      return std::nullopt;
    }
    if (ocl->data.data() == nullptr) {
      why = "the OpenCL buffer behind it exposes no host memory";
      return std::nullopt;
    }
    if (ocl->data.size() < size) {
      why = "the OpenCL buffer behind it spans " + std::to_string(ocl->data.size())
            + " bytes where the frame needs " + std::to_string(size);
      return std::nullopt;
    }
    wraps = ocl->gpu_wraps.get();
    return ax_utils::VkProgram::HostBuffer{ ocl->data.data(), size };
  };

  if (auto *p = std::get_if<opencl_buffer *>(&b.data); p && *p) {
    return from_opencl_buffer(*p);
  }
  //  A frame can be handed over as a plane list holding a single memory --
  //  1080p video arrives this way while 720p does not -- and that is the same
  //  thing as the case above, not the unsupported multi-memory one.
  if (auto *p = std::get_if<opencl_planes *>(&b.data); p && *p && (*p)->planes.size() == 1) {
    return from_opencl_buffer((*p)->planes.front());
  }

  if (ax_utils::is_dmabuf(b)) {
    if (ax_utils::vulkan_compute_can_import_dmabuf()) {
      return ax_utils::VkProgram::DmaBuf{ std::get<int>(b.data), size };
    }
    why = "it is a dma_buf file descriptor, and this Vulkan device cannot import one";
  } else if (std::holds_alternative<opencl_planes *>(b.data)) {
    const auto *planes = std::get<opencl_planes *>(b.data);
    why = "its planes arrive in " + std::to_string(planes ? planes->planes.size() : 0)
          + " separate memories, and this path binds one input buffer";
  } else if (std::holds_alternative<VASurfaceID_proxy *>(b.data)) {
    why = "it is a VA-API surface, which this path cannot import";
  } else {
    why = "it carries no host pointer";
  }
  return std::nullopt;
}

//  Binds host memory through the import its owner keeps, made on first use;
//  keyed by size as well as device, since an import covers one extent.
void
keep(ax_utils::VkProgram &program, ax_utils::VkProgram::Memory &memory,
    ax_utils::GpuWraps *wraps)
{
  auto *host = std::get_if<ax_utils::VkProgram::HostBuffer>(&memory);
  if (wraps == nullptr || host == nullptr || host->data == nullptr) {
    return;
  }
  host->kept = wraps->get(program.device_identity(), host->size,
      [&] { return program.keep_import(host->data, host->size); });
}

} // namespace

namespace ax_utils
{

VulkanFrames::VulkanFrames(Ax::Logger &logger, std::string operator_name)
    : logger_(logger),
      operator_name_(std::move(operator_name))
{
}

VulkanFrames::~VulkanFrames() = default;

std::optional<VulkanFrames::Frame>
VulkanFrames::frame(const buffer_details &in, const buffer_details &out,
    GpuWraps *in_wraps, GpuWraps *out_wraps)
{
  if (!requested_) {
    return std::nullopt;
  }
  if (!vulkan_compute_available()) {
    throw std::runtime_error("Vulkan compute was requested but is unavailable: "
                             + vulkan_compute_unavailable_reason());
  }

  std::string in_why, out_why;
  auto in_memory = frame_memory(in, in_why, in_wraps);
  auto out_memory = frame_memory(out, out_why, out_wraps);
  if (!in_memory || !out_memory) {
    throw std::runtime_error(std::string("Vulkan compute was requested but the ")
                             + (in_memory ? "output" : "input") + " frame cannot be used: "
                             + (in_memory ? out_why : in_why));
  }
  return make_frame(*in_memory, *out_memory, in_wraps, out_wraps);
}

std::optional<VulkanFrames::Frame>
VulkanFrames::output_frame(const buffer_details &out, GpuWraps *out_wraps)
{
  if (!requested_) {
    return std::nullopt;
  }
  if (!vulkan_compute_available()) {
    throw std::runtime_error("Vulkan compute was requested but is unavailable: "
                             + vulkan_compute_unavailable_reason());
  }
  std::string why;
  auto out_memory = frame_memory(out, why, out_wraps);
  if (!out_memory) {
    throw std::runtime_error(
        "Vulkan compute was requested but the output frame cannot be used: " + why);
  }
  return make_frame(VkProgram::HostBuffer{ nullptr, 0 }, *out_memory, nullptr, out_wraps);
}

VulkanFrames::Frame
VulkanFrames::make_frame(VkProgram::Memory in, VkProgram::Memory out,
    GpuWraps *in_wraps, GpuWraps *out_wraps)
{
  if (!program_) {
    program_ = std::make_unique<VkProgram>(logger_);
  }
  keep(*program_, in, in_wraps);
  keep(*program_, out, out_wraps);
  if (!std::exchange(decision_logged_, true)) {
    logger_(AX_INFO) << operator_name_ << ": running on Vulkan compute" << std::endl;
  }
  return Frame{ program_.get(), std::move(in), std::move(out) };
}

} // namespace ax_utils
