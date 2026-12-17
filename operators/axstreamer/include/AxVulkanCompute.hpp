// Copyright Axelera AI, 2026
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

//  Declared rather than included. AxLog.hpp sits beside this header, and a
//  quoted include is searched in the including file's own directory first, so
//  including it would drag this tree's axstreamer into runtime2, which
//  compiles this file against its own fork. Only the declaration is needed
//  here; the .cpp includes the real header, and from src/ that resolves down
//  the include path like any other.
//
//  A tree whose Logger is not Ax's own defines AX_VULKAN_HOST_TYPES_PROVIDED
//  and supplies the name itself -- a using-declaration and a class declaration
//  of one name cannot both stand in one namespace. runtime2's AxVulkanShim.hpp
//  is the only thing that does.
#ifndef AX_VULKAN_HOST_TYPES_PROVIDED
namespace Ax
{
class Logger;
}
#endif

//  Runs the kernels this tree generates on Vulkan compute, as GLSL compiled by
//  glslang. Deliberately not a CLProgram: it covers host memory, linear
//  dma_buf (VK_EXT_external_memory_dma_buf) and dma_buf planes of any layout
//  sampled as images (VK_EXT_image_drm_format_modifier), and knows nothing
//  about VA surfaces, events or asynchronous mapping. Host buffers are imported
//  with VK_EXT_external_memory_host where the device has it, and copied through
//  driver memory where it does not (Mali, for one).
//
//  The argument-to-descriptor mapping is not hardcoded anywhere. It is read
//  back out of the compiled module -- OpDecorate Binding for the buffers,
//  OpMemberName and OpMemberDecorate Offset for the by-value arguments,
//  OpEntryPoint for the kernel -- so the layout never has to be restated by
//  hand alongside the generated GLSL, which is the one thing certain to
//  drift.

namespace ax_utils
{

//  A content key for a generated kernel source. Stable across compilers,
//  standard libraries and architectures, which std::hash is not: prebuilt
//  SPIR-V is produced on a build host and consumed on the target, so the two
//  have to agree on the name. FNV-1a, rendered as 16 hex digits.
std::string kernel_source_key(const std::string &source);

//  True when a kernel could actually be run here: the Vulkan loader offers a
//  compute device with the features the generated kernels need, and a glslang
//  binary can be found. Cheap after the first call.
bool vulkan_compute_available();

//  Why vulkan_compute_available() said no, for a log line or an error. Empty
//  when it said yes.
std::string vulkan_compute_unavailable_reason();

//  One device as the Vulkan loader lists it, and whether it is the one
//  vulkan_compute_available() selected.
struct vulkan_device_report {
  std::string name;
  std::string type;
  std::string api_version;
  bool selected;
};

//  Every device the loader offers, in its order. Empty without a loader, or
//  without an instance when vulkan_compute_available() is false;
//  vulkan_compute_unavailable_reason() then says why. Throws
//  std::runtime_error when the loader cannot create an instance after the
//  probe could, or cannot list its devices.
std::vector<vulkan_device_report> vulkan_compute_devices();

//  True when a kernel that is not already prebuilt could be compiled here,
//  which needs glslang. Running the prebuilt set needs no compiler, so a
//  caller that generates its own kernel source has to ask this rather than
//  vulkan_compute_available().
bool vulkan_compute_can_compile();

//  True when vulkan_compute_available() found a hardware device, not a
//  software one such as lavapipe, which runs the kernels on the CPU.
bool vulkan_compute_on_hardware();

//  True when the device vulkan_compute_available() found can also import a
//  dma_buf. A capability rather than a requirement: host memory still works
//  on a device without it.
bool vulkan_compute_can_import_dmabuf();

//  True when that device binds host memory over its own pages rather than
//  copying it, which is what VkProgram::keep_import needs.
bool vulkan_compute_can_import_host();

//  Has `forget` called with a device's identity (VkProgram::device_identity)
//  once the device has gone, for an owner that keeps imports past every
//  operator to drop those made on it. A later call replaces the hook.
void on_vulkan_device_gone(void (*forget)(const void *identity));

//  True when that device can sample one plane of a dma_buf with this DRM
//  fourcc and format modifier as a VkImage: the modifier is listed for the
//  format, with sampling, and an image so described is importable. Only
//  DRM_FORMAT_R8 and DRM_FORMAT_GR88 are understood, the planes of NV12.
bool vulkan_compute_can_sample_dmabuf(uint32_t drm_format, uint64_t modifier);

//  True when that device can import a D3D11 texture and the fence its copy
//  signals (Windows), and is the adapter with this DXGI LUID (LowPart in the
//  low 32 bits).
bool vulkan_compute_can_import_d3d11(uint64_t adapter_luid);

//  A dispatch that may still be running, from VkProgram::dispatch_async. It
//  holds everything the dispatch binds; destroying it waits for the GPU first.
class VkPending;

//  The dispatches still reading or writing a buffer. Locked, because readers
//  on several threads (a tee's branches) can finish one buffer's at once.
class VkPendingList
{
  public:
  VkPendingList() = default;
  //  Only while nothing else uses either list, as when a buffer is moved.
  VkPendingList(VkPendingList &&other) noexcept
      : pending(std::move(other.pending))
  {
  }
  VkPendingList &operator=(VkPendingList &&other) noexcept
  {
    pending = std::move(other.pending);
    return *this;
  }

  void add(std::shared_ptr<VkPending> dispatch);
  //  Waits for each dispatch, copies its output back where the device could
  //  not write it in place, and lets go of what it held; then empties the list.
  //  @throw std::runtime_error if the device fails
  void finish();
  //  finish(), for a caller that cannot throw: waits for each dispatch, then
  //  empties the list.
  void clear();
  bool empty();

  private:
  std::mutex mutex;
  std::vector<std::shared_ptr<VkPending>> pending;
};

class VkProgram
{
  public:
  explicit VkProgram(Ax::Logger &logger);
  ~VkProgram();

  VkProgram(const VkProgram &) = delete;
  VkProgram &operator=(const VkProgram &) = delete;

  //  A compiled kernel, owned by the VkProgram that built it.
  class Kernel;

  //  A host allocation to bind to a pointer argument. Named rather than a bare
  //  pointer so that set_kernel_args can tell a buffer from a by-value
  //  argument, the way the OpenCL path tells a cl_mem from an int.
  struct HostBuffer {
    void *data;
    std::size_t size;
    //  An import of this allocation that its owner keeps between dispatches,
    //  from keep_import(); null imports it for the one dispatch.
    std::shared_ptr<void> kept{};
  };

  //  A dma_buf to bind to a pointer argument. The fd stays the caller's.
  struct DmaBuf {
    int fd;
    std::size_t size;
  };

  //  Either kind, for a frame whose memory is only known at run time.
  using Memory = std::variant<HostBuffer, DmaBuf>;

  //  One plane of a dma_buf to bind to a sampler2D argument, in whatever
  //  layout its modifier names -- tiled or compressed as well as linear, which
  //  is the reason to take it as an image rather than as a DmaBuf. The kernel
  //  reads it with texelFetch. The fd stays the caller's.
  struct DmaBufImage {
    int fd;
    uint32_t drm_format; //  DRM_FORMAT_R8 or DRM_FORMAT_GR88
    uint64_t modifier;
    uint32_t offset;
    uint32_t pitch;
    int width;
    int height;
  };

  //  One plane of a shared D3D11 NV12 texture to bind to a sampler2D argument
  //  (Windows). Both planes of a texture are views of one import. The kernel
  //  runs once `fence` reaches `fence_value`, so a copy into the texture that
  //  the producer has only queued is finished first. The NT handles stay the
  //  caller's.
  struct D3d11Image {
    void *texture;
    int texture_width;
    int texture_height;
    void *fence;
    uint64_t fence_value;
    int plane; //  0 luma, 1 chroma
  };

  //  The sixteen floats of a 3x4 matrix, which reach the kernel as four float4
  //  rows to match MAT34_PARAM. This is the same expansion
  //  CLProgram::set_kernel_args performs on a cl_float16; the type is spelled
  //  out here so that this header needs no OpenCL declarations.
  struct Mat34Rows {
    const float *values;
  };

  /// @brief Compile one generated kernel source and prepare it for dispatch.
  /// @param source - the GLSL this tree generates for the kernel
  /// @param kernel_name - which entry point in the module to run
  /// @return a kernel handle owned by this program, never null
  /// @throw std::runtime_error if glslang fails or the module cannot be bound
  ///
  /// Compilation is cached on (source, kernel_name), because the same kernel
  /// is rebuilt on every run and glslang costs tens of milliseconds.
  Kernel &build_kernel_from_source(const std::string &source, const std::string &kernel_name);

  /// @brief Bind a host allocation to a pointer argument, without copying it
  ///        where host memory can be imported and the device can bind its
  ///        offset into its page. Otherwise it is copied in at dispatch, and
  ///        back out afterwards unless the kernel declares it readonly.
  /// @param ordinal - the argument position, as in clSetKernelArg
  /// @param host - start of the allocation
  /// @param size - its length in bytes
  /// @param kept - an import of this allocation from keep_import(), bound in
  ///               place of importing it for this dispatch; null imports it
  void set_buffer_arg(Kernel &kernel, int ordinal, void *host, std::size_t size,
      std::shared_ptr<void> kept = {});

  /// @brief Import a host allocation for its owner to keep between dispatches
  ///        and to release before it frees the allocation. Bound through
  ///        HostBuffer::kept, it costs no import per dispatch.
  /// @return the import, which the device frees if it goes first; null when this device
  ///         copies buffers or cannot import this address, and the allocation
  ///         is then bound per dispatch as set_buffer_arg describes
  std::shared_ptr<void> keep_import(void *host, std::size_t size);

  /// @brief What a kept import belongs to: the same for every program on one
  ///        device, so an owner keying imports on it finds one made through
  ///        any of them.
  const void *device_identity() const;

  /// @brief How many dma_bufs this program has imported. A dma_buf bound
  ///        again is bound through the import kept for it, so this counts
  ///        the dma_bufs bound rather than the dispatches.
  std::size_t dmabuf_imports_made() const;

  /// @brief Bind a dma_buf to a pointer argument, without copying it.
  /// @param fd - the dma_buf; it is duplicated for the import, never taken
  /// @param size - the bytes the kernel may touch, from the start of the dma_buf
  /// @throw std::runtime_error at dispatch if the device cannot import it
  ///
  /// The buffer is read as a flat run of bytes, so it has to be linear: a
  /// tiled one imports without complaint and reads as garbage.
  void set_dmabuf_arg(Kernel &kernel, int ordinal, int fd, std::size_t size);

  /// @brief Bind one dma_buf plane to a sampler2D argument, without copying it.
  /// @throw std::runtime_error at dispatch if the device cannot import it;
  ///        vulkan_compute_can_sample_dmabuf() says beforehand
  void set_dmabuf_image_arg(Kernel &kernel, int ordinal, const DmaBufImage &image);

  /// @brief Bind one plane of a D3D11 texture to a sampler2D argument.
  /// @throw std::runtime_error at dispatch if the device cannot import it;
  ///        vulkan_compute_can_import_d3d11() says beforehand
  void set_d3d11_image_arg(Kernel &kernel, int ordinal, const D3d11Image &image);

  /// @brief Bind a by-value argument.
  /// @param ordinal - the argument position, as in clSetKernelArg
  /// @param data, size - the bytes to pass; size must match the member the
  ///                     module declares for it
  void set_pod_arg(Kernel &kernel, int ordinal, const void *data, std::size_t size);

  /// @brief Set one argument, dispatching on its type the way
  ///        CLProgram::set_kernel_args does, so that an operator can hand both
  ///        backends the same argument list in the same order.
  /// @return the next free argument position
  template <typename T>
  int set_kernel_args(Kernel &kernel, int arg_index, T &&arg)
  {
    using D = std::decay_t<T>;
    if constexpr (std::is_same_v<D, HostBuffer>) {
      set_buffer_arg(kernel, arg_index, arg.data, arg.size, arg.kept);
      return arg_index + 1;
    } else if constexpr (std::is_same_v<D, DmaBuf>) {
      set_dmabuf_arg(kernel, arg_index, arg.fd, arg.size);
      return arg_index + 1;
    } else if constexpr (std::is_same_v<D, DmaBufImage>) {
      set_dmabuf_image_arg(kernel, arg_index, arg);
      return arg_index + 1;
    } else if constexpr (std::is_same_v<D, D3d11Image>) {
      set_d3d11_image_arg(kernel, arg_index, arg);
      return arg_index + 1;
    } else if constexpr (std::is_same_v<D, Memory>) {
      return std::visit(
          [&](const auto &memory) {
            return set_kernel_args(kernel, arg_index, memory);
          },
          arg);
    } else if constexpr (std::is_same_v<D, Mat34Rows>) {
      for (int row = 0; row < 4; ++row) {
        set_pod_arg(kernel, arg_index++, arg.values + row * 4, 4 * sizeof(float));
      }
      return arg_index;
    } else {
      static_assert(std::is_trivially_copyable_v<D>,
          "a by-value kernel argument has to be trivially copyable");
      set_pod_arg(kernel, arg_index, &arg, sizeof(D));
      return arg_index + 1;
    }
  }

  template <typename T, typename... Rest>
  int set_kernel_args(Kernel &kernel, int arg_index, T &&arg, Rest &&...rest)
  {
    arg_index = set_kernel_args(kernel, arg_index, std::forward<T>(arg));
    return set_kernel_args(kernel, arg_index, std::forward<Rest>(rest)...);
  }

  /// What one dispatch cost, filled when dispatch() is given somewhere to put it.
  struct DispatchTiming {
    /// The dispatch itself, between timestamps written before and after it, in
    /// nanoseconds. Valid only when exec_valid: a queue family may write no
    /// timestamps at all.
    uint64_t exec_ns = 0;
    bool exec_valid = false;
    /// The kernel wrote host memory this device could not import, so the
    /// result was copied back into it after the dispatch.
    bool output_copied = false;
    /// What that copy back took, on the host's clock, in nanoseconds. Valid
    /// only when output_copied.
    uint64_t copy_ns = 0;
  };

  /// @brief Run the kernel over a 2D range and wait for it to finish.
  /// @param global_x, global_y - the range, in work items; it is rounded up to
  ///        whole workgroups, which the kernels tolerate because they all
  ///        bounds-check against their own output dimensions
  /// @param timing - when given, filled with what the dispatch cost. Null, the
  ///        default, records no timestamps.
  /// @throw std::runtime_error if any argument was left unset
  void dispatch(Kernel &kernel, int global_x, int global_y, DispatchTiming *timing = nullptr);

  /// @brief The same, returning once the work is submitted. The output may
  ///        not be read, nor the memory under any argument freed, until the
  ///        result is finished (VkPendingList::finish) or destroyed.
  std::shared_ptr<VkPending> dispatch_async(Kernel &kernel, int global_x, int global_y);

  /// @brief The page alignment host allocations are imported on, or zero when
  ///        this device copies them instead. Informational.
  std::size_t import_alignment() const;

  /// @brief The workgroup a kernel declared with local_size_x_id = 0 and
  ///        local_size_y_id = 1 runs in on this device, as {x, y}; zero
  ///        without Vulkan. Informational: the dispatch accounts for it.
  std::pair<uint32_t, uint32_t> workgroup_size() const;

  /// @brief Whether this device can run the kernels in half precision, the
  ///        question CLProgram::has_fp16() answers for the other backend. A
  ///        device without it runs the fp32 prelude instead; it is not a
  ///        reason to refuse the device.
  bool has_fp16() const;

  private:
  //  dispatch_async, writing timestamps around the kernel when `stamped`.
  //  Only dispatch() stamps, as it reads the program's one query pool at once.
  std::shared_ptr<VkPending> submit(Kernel &kernel, int global_x, int global_y, bool stamped);

  struct Impl;
  std::unique_ptr<Impl> impl;
};

} // namespace ax_utils
