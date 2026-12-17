// Copyright Axelera AI, 2026
#pragma once

#include "AxVulkanCompute.hpp"

#include <memory>
#include <optional>
#include <string>

namespace ax_utils
{

//  Declared rather than included. AxOpenCl.hpp sits beside this header, and a
//  quoted include is searched in the including file's own directory first, so
//  including it here would drag this tree's whole axstreamer into runtime2,
//  which compiles this file against its own fork. Only the declaration is
//  needed here; AxVulkanFrame.cpp includes the real header, and from src/
//  that resolves down the include path like any other.
//
//  Guarded for the same reason AxVulkanCompute.hpp guards Ax::Logger: a tree
//  that supplies this name itself cannot also have it declared here.
#ifndef AX_VULKAN_HOST_TYPES_PROVIDED
struct buffer_details;
class GpuWraps;
#endif

//  The per-frame backend decision, which every CL operator has to make the
//  same way: can this frame's memory be handed to Vulkan, and was Vulkan asked
//  for at all.
//
//  Asking for Vulkan is a commitment, not a preference. If it cannot be
//  honoured the frame is an error rather than quietly going back to OpenCL,
//  because a fall-back is indistinguishable from success from the outside --
//  which is how a lost device, a miscompiled matrix and a kernel that would
//  not build all went unnoticed here.
class VulkanFrames
{
  public:
  struct Frame {
    VkProgram *program;
    VkProgram::Memory in;
    VkProgram::Memory out;
  };

  //  operator_name appears in the log line that says the backend was taken,
  //  which is the only outward sign that anything changed.
  VulkanFrames(Ax::Logger &logger, std::string operator_name);
  ~VulkanFrames();

  //  The operator's `vulkan` property, handed over once it is parsed. Asking
  //  and being able stay separate questions: conflating them would turn
  //  "requested but unavailable" into the silent fall-back this class exists
  //  to prevent.
  void request(bool requested)
  {
    requested_ = requested;
  }

  //  Whether Vulkan was asked for, for the questions that must be answered
  //  without touching OpenCL -- on a box with no OpenCL device, asking is
  //  fatal rather than merely slow.
  bool requested() const
  {
    return requested_;
  }

  //  std::nullopt when Vulkan was not asked for; otherwise a usable frame, or
  //  a throw naming what about this particular frame prevents it.
  //
  //  in_wraps and out_wraps are the GpuWraps of whoever owns each frame's host
  //  memory, which keep its import between dispatches; see GpuWraps. A frame in
  //  an opencl_buffer brings that buffer's own, and null otherwise imports the
  //  memory for the one dispatch.
  std::optional<Frame> frame(const buffer_details &in, const buffer_details &out,
      GpuWraps *in_wraps = nullptr, GpuWraps *out_wraps = nullptr);

  //  The same, for a kernel that samples its input as images and so binds only
  //  the output as memory. Frame::in is left empty.
  std::optional<Frame> output_frame(const buffer_details &out, GpuWraps *out_wraps = nullptr);

  private:
  Frame make_frame(VkProgram::Memory in, VkProgram::Memory out,
      GpuWraps *in_wraps, GpuWraps *out_wraps);

  Ax::Logger &logger_;
  std::string operator_name_;
  std::unique_ptr<VkProgram> program_;
  bool requested_ = false;
  bool decision_logged_ = false;
};

} // namespace ax_utils
