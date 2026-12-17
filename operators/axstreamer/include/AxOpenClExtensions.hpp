// Copyright Axelera AI, 2025
#pragma once

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#include <CL/cl_ext.h>
#endif

#ifndef CL_VERSION_3_0
typedef cl_ulong cl_mem_properties;
cl_mem clCreateBufferWithProperties(cl_context context, const cl_mem_properties *properties,
    cl_mem_flags flags, size_t size, void *host_ptr, cl_int *errcode_ret);
#endif

#ifdef HAVE_LIBVA
#include <va/va.h>
#if __has_include("CL//cl_va_api_media_sharing_intel.h")
#include "CL/cl_va_api_media_sharing_intel.h"
#define HAS_VAAPI_MEDIA_SHARING
#endif
#endif

#include "AxDataInterface.h"
#include "AxGpuWraps.hpp"
#include "AxVulkanCompute.hpp"

#include <memory>
#include <span>
#include <string>
#include <utility>
#include <variant>

namespace ax_utils
{

inline void
release_clobject(cl_mem obj)
{
  if (obj)
    clReleaseMemObject(obj);
}

inline void
release_clobject(cl_kernel obj)
{
  if (obj)
    clReleaseKernel(obj);
}

inline void
release_clobject(cl_event obj)
{
  if (obj)
    clReleaseEvent(obj);
}

inline void
retain_clobject(cl_mem obj)
{
  if (obj)
    clRetainMemObject(obj);
}

inline void
retain_clobject(cl_kernel obj)
{
  if (obj)
    clRetainKernel(obj);
}

inline void
retain_clobject(cl_event obj)
{
  if (obj)
    clRetainEvent(obj);
}

template <typename T> class cl_object
{
  public:
  explicit cl_object(T obj)
      : object(obj)
  {
  }

  cl_object(cl_object &&rhs) noexcept
      : object(std::exchange(rhs.object, nullptr))
  {
  }

  cl_object &operator=(cl_object &&rhs) noexcept
  {
    auto o = std::exchange(rhs.object, nullptr);
    release_clobject(std::exchange(object, o));
    return *this;
  }

  T &operator*()
  {
    return object;
  }

  const T &operator*() const
  {
    return object;
  }

  operator bool() const
  {
    return object != nullptr;
  }

  T release()
  {
    return std::exchange(object, nullptr);
  }

  void reset()
  {
    release_clobject(object);
    object = nullptr;
  }

  ~cl_object()
  {
    release_clobject(object);
  }

  // private:
  T object;
};
} // namespace ax_utils


extern "C" {
using clImportMemoryARM_fn = cl_mem (*)(cl_context context, cl_mem_flags flags,
    const cl_import_properties_arm *properties, void *memory, size_t size,
    cl_int *errorcode_ret);

using clEnqueueAcquireExternalMemObjectsKHR_fn = cl_int (*)(cl_command_queue command_queue,
    cl_uint num_mem_objects, const cl_mem *mem_objects, cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list, cl_event *event);

using clEnqueueReleaseExternalMemObjectsKHR_fn = cl_int (*)(cl_command_queue command_queue,
    cl_uint num_mem_objects, const cl_mem *mem_objects, cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list, cl_event *event);
#if defined(HAS_VAAPI_MEDIA_SHARING)
using clGetDeviceIDsFromVA_APIMediaINTEL_fn
    = cl_int (*)(cl_platform_id, cl_va_api_device_source_intel, void *,
        cl_va_api_device_set_intel, cl_uint, cl_device_id *, cl_uint *);

using clCreateFromVA_fn = cl_mem (*)(cl_context context, cl_mem_flags flags,
    VASurfaceID_proxy *surface, cl_uint plane, cl_int *errcode_ret);

using clEnqueueAcquireVA_fn = cl_int (*)(cl_command_queue command_queue,
    cl_uint num_objects, const cl_mem *mem_objects, cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list, cl_event *event);

using clEnqueueReleaseVA_fn = cl_int (*)(cl_command_queue command_queue,
    cl_uint num_objects, const cl_mem *mem_objects, cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list, cl_event *event);
#endif
}

struct cl_extensions {
  clImportMemoryARM_fn clImportMemoryARM_host{};
  clImportMemoryARM_fn clImportMemoryARM_dmabuf{};
  bool hasKhrDmaBufImport{ false };
  clEnqueueAcquireExternalMemObjectsKHR_fn clEnqueueAcquireExternalMemObjectsKHR{};
  clEnqueueReleaseExternalMemObjectsKHR_fn clEnqueueReleaseExternalMemObjectsKHR{};
  void *display{};
#if defined(HAS_VAAPI_MEDIA_SHARING)
  clGetDeviceIDsFromVA_APIMediaINTEL_fn clGetDeviceIDsFromVA{};
  clCreateFromVA_fn clCreateFromVA{};
  clEnqueueAcquireVA_fn clEnqueueAcquireVA{};
  clEnqueueReleaseVA_fn clEnqueueReleaseVA{};
#endif
  bool unified_memory{ false };
  bool has_fp16{ false };
};

constexpr int AX_ALLOCATION_CONTEXT_VERSION = 2;
struct AxAllocationContext {
  int version{ 0 };
  cl_device_id device_id{};
  cl_context context{};
  cl_command_queue commands{};
  cl_extensions extensions{};
  std::exception_ptr exception{};
  cl_command_queue map_commands{};
};

namespace ax_utils
{
using opencl_details = AxAllocationContext;
opencl_details copy_context_and_retain(opencl_details *context);
} // namespace ax_utils

cl_extensions init_extensions(cl_platform_id platform, void *display);

std::vector<cl_mem> create_optimal_buffer(cl_context ctx,
    const cl_extensions extensions, int elem_size, int num_elems, int flags,
    const std::variant<void *, int, opencl_planes *, opencl_buffer *, VASurfaceID_proxy *> &ptr,
    int plane, cl_int &error);

cl_context create_context(cl_platform_id platform, cl_device_id device,
    const cl_extensions &extensions);

bool can_import_dmabuf(const cl_extensions &extensions);

// True when the device advertises the dma_buf import handle type via
// CL_DEVICE_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR. Some drivers report this without
// advertising the cl_khr_external_memory_dma_buf platform string, so it is an extra
// accept-path for the dmabuf-import capability alongside the string check.
bool device_supports_dmabuf_import(cl_platform_id platform, cl_device_id device);

// True for a driver that claims dma_buf import but segfaults in clEnqueueNDRangeKernel
// on any imported dma_buf: Intel's OpenCL before 26.14 (26.09.37435.1 crashes,
// 26.14.37833.4 does not). Takes CL_PLATFORM_NAME and CL_DRIVER_VERSION.
bool dmabuf_import_crashes_driver(
    const std::string &platform_name, const std::string &driver_version);

// True when the kernels can run in half precision: CL_DEVICE_HALF_FP_CONFIG
// reports it is not emulated in software, and the platform (CL_PLATFORM_NAME)
// can build the fp16 kernels.
bool fp16_usable(cl_device_fp_config half_fp_config, const std::string &platform_name);

bool can_import_va(const cl_extensions &extensions);

int get_device_id(cl_platform_id platform, cl_device_id *device_id, cl_uint *num_devices,
    const cl_extensions &extensions, const std::string &which_cl);

cl_int acquire_va(cl_command_queue commands, const cl_extensions &extensions,
    std::span<cl_mem> buffers);

cl_int release_va(cl_command_queue commands, const cl_extensions &extensions,
    std::span<cl_mem> buffers);

struct opencl_buffer {
  cl_mem buffer{ nullptr };
  ax_utils::cl_object<cl_event> event{ nullptr };
  std::span<uint8_t> data{};
  //  This is all of the GstMemory that the buffer depends on. i.e they
  //  must be around until the kernel that creates this buffer has finished
  //  executing.
  void *mapped{ nullptr };
  std::vector<void *> gst_memories{};
  //  Vulkan imports of `data`, kept for as long as the memory is; see
  //  ax_utils::GpuWraps. Whoever frees `data` resets this first.
  std::unique_ptr<ax_utils::GpuWraps> gpu_wraps = std::make_unique<ax_utils::GpuWraps>();
  //  Vulkan dispatches still reading or writing `data`, the counterpart of
  //  `event`. Whoever reads or writes `data` finishes them first, and whoever
  //  frees it or returns it to a pool clears this first, which waits for them.
  ax_utils::VkPendingList vk_pending{};
};

//  Wraps opencl_buffer pointers for multi-plane formats when planes arrive in
//  separate GstMemory blocks. Stored in AxVideoInterface::vaapi as the base
//  VASurfaceID_proxy*, identified by type == VASurfaceID_proxy::opencl.
//
//  planes.size() == 2: NV12/NV16 two-memory (Y, UV) or I420 two-memory (Y, U+V
//  combined) planes.size() == 3: I420 three-memory (Y, U, V)
struct opencl_planes : VASurfaceID_proxy {
  opencl_planes()
      : VASurfaceID_proxy{ VASurfaceID_proxy::opencl }
  {
  }
  std::vector<opencl_buffer *> planes;
};
