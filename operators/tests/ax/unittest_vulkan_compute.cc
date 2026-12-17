// Copyright Axelera AI, 2026
#include "unittest_ax_common.h"

#include "AxMetaKptsDetection.hpp"
#include "AxOpenCl.hpp"
#include "AxStreamerUtils.hpp"
#include "AxVulkanCompute.hpp"
#include "AxVulkanFrame.hpp"
#include "GstAxDataUtils.hpp"

#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

extern bool has_opencl_platform();

namespace
{
Ax::Logger vk_logger(Ax::Severity::warning);

//  Page-aligned, because that is what the OpenCL allocators in this tree do so
//  that CL_MEM_USE_HOST_PTR is a real import, and it is also what the Vulkan
//  host pointer import requires.
struct AlignedBuffer {
  static constexpr std::size_t alignment = 4096;

  explicit AlignedBuffer(std::size_t bytes)
      : size(bytes),
        padded((bytes + alignment - 1) / alignment * alignment),
        ptr(static_cast<uint8_t *>(std::aligned_alloc(alignment, padded)))
  {
    std::fill(ptr, ptr + padded, uint8_t{ 0 });
  }
  ~AlignedBuffer()
  {
    std::free(ptr);
  }
  AlignedBuffer(const AlignedBuffer &) = delete;
  AlignedBuffer &operator=(const AlignedBuffer &) = delete;

  std::size_t size;
  std::size_t padded;
  uint8_t *ptr;
};

//  A linear dma_buf from the system heap, mapped for the test to fill and read.
//  `ptr` is null when this machine has no heap to allocate from.
struct DmaHeapBuffer {
  explicit DmaHeapBuffer(std::size_t bytes)
      : size(bytes)
  {
    const int heap = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
    if (heap < 0) {
      return;
    }
    dma_heap_allocation_data alloc{};
    alloc.len = bytes;
    alloc.fd_flags = O_RDWR | O_CLOEXEC;
    if (ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &alloc) == 0) {
      fd = static_cast<int>(alloc.fd);
      void *mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      ptr = mapped == MAP_FAILED ? nullptr : static_cast<uint8_t *>(mapped);
    }
    close(heap);
  }
  ~DmaHeapBuffer()
  {
    if (ptr) {
      munmap(ptr, size);
    }
    if (fd >= 0) {
      close(fd);
    }
  }
  DmaHeapBuffer(const DmaHeapBuffer &) = delete;
  DmaHeapBuffer &operator=(const DmaHeapBuffer &) = delete;

  //  CPU access has to be bracketed, or on a non-coherent Arm system the GPU
  //  and the CPU each see stale lines.
  void sync(uint64_t flags)
  {
    dma_buf_sync sync{ flags };
    ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
  }

  std::size_t size;
  int fd = -1;
  uint8_t *ptr = nullptr;
};

//  The OpenCL reference, built by the vendor ICD. It is here to be ground
//  truth for the GLSL kernels below, so it is written over the real shared
//  prelude: the fp16 typedefs and colour-matrix arithmetic are the ones the
//  operators actually generate, in half precision only where the device has it
//  natively, as the operators choose.
//
//  'wide' has enough arguments, two input buffers and two matrices to be a
//  different shape of binding from 'narrow', which is the smallest kernel that
//  does anything.
std::string
kernel_source(bool use_fp16)
{
  return ax_utils::get_kernel_utils(0, use_fp16) + R"(
__kernel void wide(__global const uchar *in, __global const uchar *in_u,
    __global uchar4 *out, int4 image_dims, int4 strides, int4 roi, int scale,
    uchar fill, float16 color_matrix, float16 second_matrix)
{
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (row >= image_dims.w || col >= image_dims.z) {
        return;
    }
    uchar y = in[(row * scale) * strides.x + (col * scale)];
    uchar u = in_u[(row * scale / 2) * strides.y + (col * scale / 2)];
    uchar4 pixel = (uchar4)(y, u, (uchar)(roi.z & 0xff), 255);
    float4 converted = color_convert_float(pixel, color_matrix);
    converted += second_matrix.s0123 * (float)fill;
    advance_uchar4_ptr(out, row * strides.w)[col] = convert_uchar4_sat(converted);
}

__kernel void narrow(__global const uchar4 *in, __global uchar4 *out, int4 image_dims,
    int4 strides, float16 color_matrix)
{
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    if (row >= image_dims.w || col >= image_dims.z) {
        return;
    }
    uchar4 pixel = advance_uchar4_ptr(in, row * strides.x)[col];
    advance_uchar4_ptr(out, row * strides.w)[col]
        = convert_uchar4_sat(color_convert_float(pixel, color_matrix));
}
)";
}

//  The GLSL counterparts, which are what the Vulkan path now compiles. One
//  kernel per module and the entry point is always main, so there is no
//  equivalent of picking a kernel out of a multi-kernel module.
//
//  The matrices arrive as four vec4 rows rather than the OpenCL float16,
//  because std140 has no 16-wide vector type. That is the one place the two
//  signatures differ, so each side gets its own argument list below.
const char *glsl_narrow = R"(#version 450
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

layout(local_size_x = 16, local_size_y = 16) in;

layout(std430, binding = 0) readonly buffer In { uint8_t b[]; } src;
layout(std430, binding = 1) writeonly buffer Out { uint8_t b[]; } dst;

layout(std140, binding = 2) uniform Params {
    ivec4 image_dims;
    ivec4 strides;
    vec4  color_matrix_r0;
    vec4  color_matrix_r1;
    vec4  color_matrix_r2;
    vec4  color_matrix_r3;
} p;

vec4 color_convert(vec4 pixel) {
    vec4 c = pixel.x * p.color_matrix_r0
           + (pixel.y * p.color_matrix_r1
           + (pixel.z * p.color_matrix_r2 + p.color_matrix_r3));
    c.w = pixel.w;
    return c;
}

void store(int col, int row, vec4 c) {
    uvec4 o = uvec4(clamp(trunc(c), vec4(0.0), vec4(255.0)));
    int q = row * p.strides.w + col * 4;
    dst.b[q]     = uint8_t(o.x);
    dst.b[q + 1] = uint8_t(o.y);
    dst.b[q + 2] = uint8_t(o.z);
    dst.b[q + 3] = uint8_t(o.w);
}

void main() {
    int col = int(gl_GlobalInvocationID.x);
    int row = int(gl_GlobalInvocationID.y);
    if (row >= p.image_dims.w || col >= p.image_dims.z) {
        return;
    }
    int i = row * p.strides.x + col * 4;
    vec4 pixel = vec4(uint(src.b[i]), uint(src.b[i + 1]),
                      uint(src.b[i + 2]), uint(src.b[i + 3]));
    store(col, row, color_convert(pixel));
}
)";

const char *glsl_wide = R"(#version 450
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

layout(local_size_x = 16, local_size_y = 16) in;

layout(std430, binding = 0) readonly buffer In  { uint8_t b[]; } src;
layout(std430, binding = 1) readonly buffer InU { uint8_t b[]; } srcu;
layout(std430, binding = 2) writeonly buffer Out { uint8_t b[]; } dst;

layout(std140, binding = 3) uniform Params {
    ivec4 image_dims;
    ivec4 strides;
    ivec4 roi;
    int   scale;
    uint  fill;
    vec4  color_matrix_r0;
    vec4  color_matrix_r1;
    vec4  color_matrix_r2;
    vec4  color_matrix_r3;
    vec4  second_matrix_r0;
    vec4  second_matrix_r1;
    vec4  second_matrix_r2;
    vec4  second_matrix_r3;
} p;

void main() {
    int col = int(gl_GlobalInvocationID.x);
    int row = int(gl_GlobalInvocationID.y);
    if (row >= p.image_dims.w || col >= p.image_dims.z) {
        return;
    }
    uint y = uint(src.b[(row * p.scale) * p.strides.x + (col * p.scale)]);
    uint u = uint(srcu.b[(row * p.scale / 2) * p.strides.y + (col * p.scale / 2)]);
    vec4 pixel = vec4(float(y), float(u), float(uint(p.roi.z) & 0xffu), 255.0);
    vec4 c = pixel.x * p.color_matrix_r0
           + (pixel.y * p.color_matrix_r1
           + (pixel.z * p.color_matrix_r2 + p.color_matrix_r3));
    c.w = pixel.w;
    c += p.second_matrix_r0 * float(p.fill);

    uvec4 o = uvec4(clamp(trunc(c), vec4(0.0), vec4(255.0)));
    int q = row * p.strides.w + col * 4;
    dst.b[q]     = uint8_t(o.x);
    dst.b[q + 1] = uint8_t(o.y);
    dst.b[q + 2] = uint8_t(o.z);
    dst.b[q + 3] = uint8_t(o.w);
}
)";

struct Geometry {
  int in_w = 128, in_h = 128, out_w = 64, out_h = 64;
};

//  The by-value arguments, in ordinal order, as the two paths must both see
//  them. Held as raw bytes so one table can drive clSetKernelArg and
//  VkProgram::set_pod_arg identically.
struct PodArg {
  int ordinal;
  std::vector<uint8_t> bytes;
};

template <typename T>
PodArg
pod(int ordinal, const T &value)
{
  const auto *raw = reinterpret_cast<const uint8_t *>(&value);
  return { ordinal, std::vector<uint8_t>(raw, raw + sizeof(T)) };
}

struct Matrix34 {
  cl_float4 row[4];
};

Matrix34
channel_mix()
{
  //  Weights sum below one so the saturating convert does not clip, and the
  //  rows differ so a row delivered out of order changes the result.
  return Matrix34{ { { { 0.70f, 0.11f, 0.09f, 0.0f } }, { { 0.09f, 0.70f, 0.11f, 0.0f } },
      { { 0.11f, 0.09f, 0.70f, 0.0f } }, { { 3.0f, 5.0f, 7.0f, 0.0f } } } };
}

void
fill_pattern(AlignedBuffer &buffer, int stride, int height, int bytes_per_pixel)
{
  for (int r = 0; r < height; ++r) {
    for (int c = 0; c < stride / bytes_per_pixel; ++c) {
      for (int b = 0; b < bytes_per_pixel; ++b) {
        buffer.ptr[r * stride + c * bytes_per_pixel + b]
            = static_cast<uint8_t>((r * 7 + c * 13 + b * 29) % 251);
      }
    }
  }
}

std::size_t
distinct_bytes(const AlignedBuffer &buffer)
{
  std::set<uint8_t> seen(buffer.ptr, buffer.ptr + buffer.size);
  return seen.size();
}

//  Ground truth: the same source, the same buffers, through the vendor OpenCL
//  ICD. Writes into out.
void
run_through_opencl(const std::string &kernel_name,
    const std::vector<std::pair<void *, std::size_t>> &buffers,
    const std::vector<PodArg> &pods, int global_x, int global_y)
{
  cl_platform_id platform{};
  cl_uint platform_count = 0;
  ASSERT_EQ(clGetPlatformIDs(1, &platform, &platform_count), CL_SUCCESS);
  cl_device_id device{};
  cl_uint device_count = 0;
  ASSERT_EQ(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, &device_count), CL_SUCCESS);

  cl_int err = CL_SUCCESS;
  auto context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
  ASSERT_EQ(err, CL_SUCCESS);
  auto queue = clCreateCommandQueueWithProperties(context, device, nullptr, &err);
  ASSERT_EQ(err, CL_SUCCESS);

  cl_device_fp_config half_fp_config{};
  clGetDeviceInfo(device, CL_DEVICE_HALF_FP_CONFIG, sizeof(half_fp_config),
      &half_fp_config, nullptr);
  const auto source
      = kernel_source(half_fp_config != 0 && half_fp_config != CL_FP_SOFT_FLOAT);
  const char *text = source.c_str();
  const std::size_t length = source.size();
  auto program = clCreateProgramWithSource(context, 1, &text, &length, &err);
  ASSERT_EQ(err, CL_SUCCESS);
  if (clBuildProgram(program, 1, &device, "", nullptr, nullptr) != CL_SUCCESS) {
    std::size_t log_size = 0;
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
    std::string log(log_size, '\0');
    clGetProgramBuildInfo(
        program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
    FAIL() << "OpenCL could not build the test kernel:\n" << log;
  }
  auto kernel = clCreateKernel(program, kernel_name.c_str(), &err);
  ASSERT_EQ(err, CL_SUCCESS);

  std::vector<cl_mem> mems;
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    auto mem = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR,
        buffers[i].second, buffers[i].first, &err);
    ASSERT_EQ(err, CL_SUCCESS);
    mems.push_back(mem);
    ASSERT_EQ(clSetKernelArg(kernel, static_cast<cl_uint>(i), sizeof(cl_mem), &mem), CL_SUCCESS);
  }
  for (const auto &p : pods) {
    ASSERT_EQ(clSetKernelArg(kernel, static_cast<cl_uint>(p.ordinal),
                  p.bytes.size(), p.bytes.data()),
        CL_SUCCESS);
  }

  const std::size_t global[2] = { static_cast<std::size_t>((global_x + 15) / 16 * 16),
    static_cast<std::size_t>((global_y + 15) / 16 * 16) };
  const std::size_t local[2] = { 16, 16 };
  ASSERT_EQ(clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, local, 0, nullptr, nullptr),
      CL_SUCCESS);
  ASSERT_EQ(clFinish(queue), CL_SUCCESS);

  //  Map the output so the host view is coherent whatever the driver did.
  auto mapped = clEnqueueMapBuffer(queue, mems.back(), CL_TRUE, CL_MAP_READ, 0,
      buffers.back().second, 0, nullptr, nullptr, &err);
  ASSERT_EQ(err, CL_SUCCESS);
  if (mapped != buffers.back().first) {
    std::memcpy(buffers.back().first, mapped, buffers.back().second);
  }
  clEnqueueUnmapMemObject(queue, mapped ? mems.back() : nullptr, mapped, 0, nullptr, nullptr);
  clFinish(queue);

  for (auto mem : mems) {
    clReleaseMemObject(mem);
  }
  clReleaseKernel(kernel);
  clReleaseProgram(program);
  clReleaseCommandQueue(queue);
  clReleaseContext(context);
}

//  The greatest difference between two output buffers, measured the way an
//  8-bit result wraps: the generated kernels end in either
//  convert_uchar4_sat or convert_uchar4(convert_char4_sat_rte(...)), so
//  whether a byte is signed depends on the kernel, and one rounding step apart
//  reads as 0 against 255 in one convention and 127 against 128 in the other.
int
max_wrapped_difference(const AlignedBuffer &a, const AlignedBuffer &b, std::size_t *differing)
{
  int worst = 0;
  *differing = 0;
  for (std::size_t i = 0; i < a.size; ++i) {
    if (a.ptr[i] == b.ptr[i]) {
      continue;
    }
    ++*differing;
    const int raw = std::abs(int(a.ptr[i]) - int(b.ptr[i]));
    worst = std::max(worst, std::min(raw, 256 - raw));
  }
  return worst;
}

bool
skip_unless_both_backends()
{
  if (!has_opencl_platform()) {
    return true;
  }
  //  The kernels here are written in this file, not prebuilt, so running them
  //  needs glslang as well as a device.
  return !ax_utils::vulkan_compute_available() || !ax_utils::vulkan_compute_can_compile();
}

} // namespace

namespace vulkan_compute_tests
{

//  A GLSL module holds one kernel and names its own entry point, so asking for
//  one it does not have has to be refused rather than silently binding the one
//  it does.
TEST(vulkan_compute, a_kernel_the_module_does_not_have_is_refused)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "these kernels are written here rather than prebuilt, so they need glslang";
  }
  ax_utils::VkProgram program(vk_logger);
  EXPECT_NO_THROW(program.build_kernel_from_source(glsl_narrow, "main"));
  EXPECT_THROW(program.build_kernel_from_source(glsl_narrow, "absent"), std::runtime_error);
}

TEST(vulkan_compute, unaligned_buffer_is_copied)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "these kernels are written here rather than prebuilt, so they need glslang";
  }
  ax_utils::VkProgram program(vk_logger);
  if (program.import_alignment() == 0) {
    GTEST_SKIP() << "this device copies buffers, which works from any address";
  }
  auto &kernel = program.build_kernel_from_source(glsl_narrow, "main");

  const Geometry g;
  const cl_int4 image_dims = { { g.in_w, g.in_h, 64, 64 } };
  const cl_int4 strides = { { 64 * 4, 0, 0, 64 * 4 } };
  const auto matrix = channel_mix();
  auto run = [&](uint8_t *in, uint8_t *out, std::size_t size) {
    program.set_buffer_arg(kernel, 0, in, size);
    program.set_buffer_arg(kernel, 1, out, size);
    program.set_pod_arg(kernel, 2, &image_dims, sizeof(image_dims));
    program.set_pod_arg(kernel, 3, &strides, sizeof(strides));
    for (int row = 0; row < 4; ++row) {
      program.set_pod_arg(kernel, 4 + row, &matrix.row[row], sizeof(cl_float4));
    }
    program.dispatch(kernel, 64, 64);
  };

  //  One byte into the allocation is an offset no descriptor can carry, so
  //  both buffers are copied, the output back out; the result has to match the
  //  same bytes from aligned ones.
  AlignedBuffer unaligned(64 * 64 * 4 + 1), aligned(64 * 64 * 4);
  for (std::size_t i = 0; i < unaligned.size; ++i) {
    unaligned.ptr[i] = static_cast<uint8_t>(i * 7);
  }
  std::memcpy(aligned.ptr, unaligned.ptr + 1, aligned.size);
  AlignedBuffer from_unaligned(aligned.size + 1), from_aligned(aligned.size);
  ASSERT_NO_THROW(run(unaligned.ptr + 1, from_unaligned.ptr + 1, aligned.size));
  run(aligned.ptr, from_aligned.ptr, aligned.size);
  //  Two untouched outputs would match too.
  ASSERT_TRUE(std::any_of(from_aligned.ptr,
      from_aligned.ptr + from_aligned.size, [](uint8_t b) { return b != 0; }));
  EXPECT_EQ(std::memcmp(from_unaligned.ptr + 1, from_aligned.ptr, from_aligned.size), 0);
}

TEST(vulkan_compute, an_unset_argument_is_refused)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "these kernels are written here rather than prebuilt, so they need glslang";
  }
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_narrow, "main");
  AlignedBuffer in(64 * 64 * 4), out(64 * 64 * 4);
  program.set_buffer_arg(kernel, 0, in.ptr, in.size);
  program.set_buffer_arg(kernel, 1, out.ptr, out.size);
  //  The matrix rows are never set.
  EXPECT_THROW(program.dispatch(kernel, 64, 64), std::runtime_error);
}

//  One input plane and a short by-value block.
TEST(vulkan_compute, narrow_kernel_agrees_with_opencl)
{
  if (skip_unless_both_backends()) {
    GTEST_SKIP() << "needs both an OpenCL GPU and Vulkan compute";
  }
  const Geometry g;
  const int out_stride = g.out_w * 4;
  const int in_stride = g.in_w * 4;

  AlignedBuffer in(static_cast<std::size_t>(in_stride) * g.in_h);
  AlignedBuffer out_cl(static_cast<std::size_t>(out_stride) * g.out_h);
  AlignedBuffer out_vk(static_cast<std::size_t>(out_stride) * g.out_h);
  fill_pattern(in, in_stride, g.in_h, 4);

  const cl_int4 image_dims = { { g.in_w, g.in_h, g.out_w, g.out_h } };
  const cl_int4 strides = { { in_stride, 0, 0, out_stride } };
  const auto matrix = channel_mix();

  //  The OpenCL kernel takes the matrix as one float16; the GLSL one takes its
  //  four rows, because std140 has no 16-wide vector type.
  const std::vector<PodArg> cl_pods{ pod(2, image_dims), pod(3, strides), pod(4, matrix) };
  std::vector<PodArg> vk_pods{ pod(2, image_dims), pod(3, strides) };
  for (int row = 0; row < 4; ++row) {
    vk_pods.push_back(pod(4 + row, matrix.row[row]));
  }

  run_through_opencl("narrow", { { in.ptr, in.size }, { out_cl.ptr, out_cl.size } },
      cl_pods, g.out_w, g.out_h);

  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_narrow, "main");
  program.set_buffer_arg(kernel, 0, in.ptr, in.size);
  program.set_buffer_arg(kernel, 1, out_vk.ptr, out_vk.size);
  for (const auto &p : vk_pods) {
    program.set_pod_arg(kernel, p.ordinal, p.bytes.data(), p.bytes.size());
  }
  program.dispatch(kernel, g.out_w, g.out_h);

  //  A comparison against a nearly constant reference would pass for the wrong
  //  reason, so refuse to treat that as evidence.
  ASSERT_GT(distinct_bytes(out_cl), 8u) << "the OpenCL reference is almost constant";

  std::size_t differing = 0;
  const int worst = max_wrapped_difference(out_cl, out_vk, &differing);
  //  One step is allowed: color_convert_float uses mad(), which OpenCL lets an
  //  implementation fuse or not, and the prelude may compute in half precision.
  EXPECT_LE(worst, 1) << differing << " of " << out_cl.size
                      << " bytes differ, by up to " << worst;
}

//  Two input planes, and a by-value block long enough that std140 has to pad
//  the scalars sitting between its vectors.
TEST(vulkan_compute, wide_kernel_agrees_with_opencl)
{
  if (skip_unless_both_backends()) {
    GTEST_SKIP() << "needs both an OpenCL GPU and Vulkan compute";
  }
  const Geometry g;
  const int out_stride = g.out_w * 4;

  AlignedBuffer in(static_cast<std::size_t>(g.in_w) * g.in_h);
  AlignedBuffer in_u(static_cast<std::size_t>(g.in_w / 2) * (g.in_h / 2));
  AlignedBuffer out_cl(static_cast<std::size_t>(out_stride) * g.out_h);
  AlignedBuffer out_vk(static_cast<std::size_t>(out_stride) * g.out_h);
  fill_pattern(in, g.in_w, g.in_h, 1);
  fill_pattern(in_u, g.in_w / 2, g.in_h / 2, 1);

  const cl_int4 image_dims = { { g.in_w, g.in_h, g.out_w, g.out_h } };
  const cl_int4 strides = { { g.in_w, g.in_w / 2, 0, out_stride } };
  const cl_int4 roi = { { 0, 0, 37, g.out_h } };
  const cl_int scale = 2;
  const cl_uchar fill = 3;
  const auto matrix = channel_mix();
  const auto second = channel_mix();

  const std::vector<PodArg> cl_pods{ pod(3, image_dims), pod(4, strides),
    pod(5, roi), pod(6, scale), pod(7, fill), pod(8, matrix), pod(9, second) };
  std::vector<PodArg> vk_pods{ pod(3, image_dims), pod(4, strides), pod(5, roi),
    pod(6, scale), pod(7, fill) };
  for (int row = 0; row < 4; ++row) {
    vk_pods.push_back(pod(8 + row, matrix.row[row]));
  }
  for (int row = 0; row < 4; ++row) {
    vk_pods.push_back(pod(12 + row, second.row[row]));
  }

  run_through_opencl("wide",
      { { in.ptr, in.size }, { in_u.ptr, in_u.size }, { out_cl.ptr, out_cl.size } },
      cl_pods, g.out_w, g.out_h);

  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_wide, "main");
  program.set_buffer_arg(kernel, 0, in.ptr, in.size);
  program.set_buffer_arg(kernel, 1, in_u.ptr, in_u.size);
  program.set_buffer_arg(kernel, 2, out_vk.ptr, out_vk.size);
  for (const auto &p : vk_pods) {
    program.set_pod_arg(kernel, p.ordinal, p.bytes.data(), p.bytes.size());
  }
  program.dispatch(kernel, g.out_w, g.out_h);

  ASSERT_GT(distinct_bytes(out_cl), 8u) << "the OpenCL reference is almost constant";

  std::size_t differing = 0;
  const int worst = max_wrapped_difference(out_cl, out_vk, &differing);
  EXPECT_LE(worst, 1) << differing << " of " << out_cl.size
                      << " bytes differ, by up to " << worst;
}

//  A tolerance of one step is worth nothing unless a genuinely wrong binding
//  exceeds it. Swapping two rows of the colour matrix is the smallest mistake
//  a hand-written descriptor layout could make.
TEST(vulkan_compute, a_swapped_matrix_row_is_caught)
{
  if (skip_unless_both_backends()) {
    GTEST_SKIP() << "needs both an OpenCL GPU and Vulkan compute";
  }
  const Geometry g;
  const int out_stride = g.out_w * 4;
  const int in_stride = g.in_w * 4;

  AlignedBuffer in(static_cast<std::size_t>(in_stride) * g.in_h);
  AlignedBuffer out_cl(static_cast<std::size_t>(out_stride) * g.out_h);
  AlignedBuffer out_vk(static_cast<std::size_t>(out_stride) * g.out_h);
  fill_pattern(in, in_stride, g.in_h, 4);

  const cl_int4 image_dims = { { g.in_w, g.in_h, g.out_w, g.out_h } };
  const cl_int4 strides = { { in_stride, 0, 0, out_stride } };
  const auto matrix = channel_mix();

  run_through_opencl("narrow", { { in.ptr, in.size }, { out_cl.ptr, out_cl.size } },
      { pod(2, image_dims), pod(3, strides), pod(4, matrix) }, g.out_w, g.out_h);

  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_narrow, "main");
  program.set_buffer_arg(kernel, 0, in.ptr, in.size);
  program.set_buffer_arg(kernel, 1, out_vk.ptr, out_vk.size);
  program.set_pod_arg(kernel, 2, &image_dims, sizeof(image_dims));
  program.set_pod_arg(kernel, 3, &strides, sizeof(strides));
  program.set_pod_arg(kernel, 4, &matrix.row[1], sizeof(cl_float4)); // rows 0 and 1
  program.set_pod_arg(kernel, 5, &matrix.row[0], sizeof(cl_float4)); // deliberately swapped
  program.set_pod_arg(kernel, 6, &matrix.row[2], sizeof(cl_float4));
  program.set_pod_arg(kernel, 7, &matrix.row[3], sizeof(cl_float4));
  program.dispatch(kernel, g.out_w, g.out_h);

  std::size_t differing = 0;
  const int worst = max_wrapped_difference(out_cl, out_vk, &differing);
  EXPECT_GT(worst, 1) << "swapping two matrix rows changed nothing, so the comparison in the "
                         "tests above proves nothing either";
}

} // namespace vulkan_compute_tests

//  The GLSL path. Nothing here is hand-laid-out: the
//  host is told where every argument goes by the module itself, so this fails
//  if the parser reads the std140 offsets, the bindings, the entry point or
//  the workgroup size wrongly.
//
//  It is written to the convention the generated GLSL holds to -- buffers take
//  bindings 0..n-1 in kernel-parameter order, and the uniform block declares
//  its members in kernel-parameter order -- because that convention is the
//  only part of the mapping left for the codegen to get right.
const char *glsl_kernel_source = R"(#version 450
layout(local_size_x = 32, local_size_y = 2) in;

layout(std430, binding = 0) readonly buffer In { uint v[]; } src;
layout(std430, binding = 1) writeonly buffer Out { uint v[]; } dst;

layout(std140, binding = 2) uniform Params {
  int count;
  uint fill;    //  one byte of a four byte slot, as a uchar argument is
  ivec4 scale;  //  pushed out to 16 by std140, which is the interesting part
} p;

void main() {
  uint i = gl_GlobalInvocationID.y * 64u + gl_GlobalInvocationID.x;
  if (int(i) >= p.count) {
    return;
  }
  dst.v[i] = src.v[i] * uint(p.scale.x) + p.fill;
}
)";

//  The same shape, but the block ends on a scalar. The last member has no
//  following offset to run up to, so its slot has to come from its type; read
//  as a flat 16 it would let a four byte argument be handed sixteen bytes,
//  which is the one ordinal whose size check would wave a wrong argument
//  through. Several real kernels end this way -- resize on aipu_fill, face
//  align on fill.
const char *glsl_scalar_tail_source = R"(#version 450
layout(local_size_x = 32, local_size_y = 2) in;

layout(std430, binding = 0) readonly buffer In { uint v[]; } src;
layout(std430, binding = 1) writeonly buffer Out { uint v[]; } dst;

layout(std140, binding = 2) uniform Params {
  ivec4 scale;
  int count;
  uint fill;
} p;

void main() {
  uint i = gl_GlobalInvocationID.y * 64u + gl_GlobalInvocationID.x;
  if (int(i) >= p.count) {
    return;
  }
  dst.v[i] = src.v[i] * uint(p.scale.x) + p.fill;
}
)";

TEST(vulkan_compute, the_last_by_value_member_is_sized_by_its_type)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_scalar_tail_source, "main");

  const uint32_t four = 7;
  const cl_int4 sixteen = { { 1, 2, 3, 4 } };
  //  The two buffers take ordinals 0 and 1, so the block's three members are
  //  2, 3 and 4, and the trailing `uint fill` is 4.
  EXPECT_NO_THROW(program.set_pod_arg(kernel, 4, &four, sizeof(four)));
  EXPECT_THROW(program.set_pod_arg(kernel, 4, &sixteen, sizeof(sixteen)), std::runtime_error);
  //  The 16-byte member ahead of it still takes 16.
  EXPECT_NO_THROW(program.set_pod_arg(kernel, 2, &sixteen, sizeof(sixteen)));
}

TEST(vulkan_compute, a_glsl_kernel_runs_with_the_layout_read_from_its_module)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  ax_utils::VkProgram program(vk_logger);
  ax_utils::VkProgram::Kernel *kernel = nullptr;
  try {
    kernel = &program.build_kernel_from_source(glsl_kernel_source, "main");
  } catch (const std::runtime_error &e) {
    //  This kernel is written here rather than prebuilt, so it needs glslang.
    if (std::string(e.what()).find("GLSL compiler") != std::string::npos) {
      GTEST_SKIP() << e.what();
    }
    throw;
  }

  constexpr int count = 256;
  AlignedBuffer in(count * sizeof(uint32_t)), out(count * sizeof(uint32_t));
  auto *input = reinterpret_cast<uint32_t *>(in.ptr);
  std::iota(input, input + count, 1u);

  const int32_t n = count;
  const uint8_t fill = 7;
  const cl_int4 scale = { { 3, 0, 0, 0 } };
  program.set_buffer_arg(*kernel, 0, in.ptr, in.size);
  program.set_buffer_arg(*kernel, 1, out.ptr, out.size);
  program.set_pod_arg(*kernel, 2, &n, sizeof(n));
  program.set_pod_arg(*kernel, 3, &fill, sizeof(fill));
  program.set_pod_arg(*kernel, 4, &scale, sizeof(scale));
  program.dispatch(*kernel, 64, 4);

  const auto *result = reinterpret_cast<const uint32_t *>(out.ptr);
  for (int i = 0; i < count; ++i) {
    ASSERT_EQ(result[i], input[i] * 3u + 7u) << "at " << i;
  }
}

//  Whole pages of their own, so that one can be made read-only.
struct Pages {
  explicit Pages(std::size_t bytes)
      : size((bytes + page() - 1) / page() * page()),
        ptr(static_cast<uint8_t *>(mmap(nullptr, size, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)))
  {
  }
  ~Pages()
  {
    munmap(ptr, size);
  }
  static std::size_t page()
  {
    return static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  }
  std::size_t size;
  uint8_t *ptr;
};

//  A device without VK_EXT_external_memory_host -- Mali, for one -- copies
//  through driver memory instead, forced here with AX_VULKAN_HOST_IMPORT=0.
//  Both buffers sit one byte into their pages, which host import refuses, and
//  the readonly input is write-protected, so copying it back would fault.
TEST(vulkan_compute, without_host_import_buffers_are_copied)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  setenv("AX_VULKAN_HOST_IMPORT", "0", 1);
  struct Restore {
    ~Restore()
    {
      unsetenv("AX_VULKAN_HOST_IMPORT");
    }
  } restore;
  ax_utils::VkProgram program(vk_logger);
  //  The device is shared, so one left alive by another test would still
  //  import; this has to be a fresh one.
  ASSERT_EQ(program.import_alignment(), 0u);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");

  constexpr int count = 256;
  constexpr std::size_t bytes = count * sizeof(uint32_t);
  Pages in(bytes + 1), out(bytes + 1);
  std::vector<uint32_t> input(count);
  std::iota(input.begin(), input.end(), 1u);
  std::memcpy(in.ptr + 1, input.data(), bytes);
  ASSERT_EQ(mprotect(in.ptr, in.size, PROT_READ), 0);

  const int32_t n = count;
  const cl_int4 scale = { { 3, 0, 0, 0 } };
  program.set_buffer_arg(kernel, 0, in.ptr + 1, bytes);
  program.set_buffer_arg(kernel, 1, out.ptr + 1, bytes);
  program.set_pod_arg(kernel, 2, &n, sizeof(n));
  program.set_pod_arg(kernel, 4, &scale, sizeof(scale));
  //  Several dispatches, each checked: the output copy may be cached memory
  //  that is not coherent, and a read that skipped the invalidate would see
  //  what an earlier dispatch left in the cache.
  for (uint8_t fill = 7; fill < 15; ++fill) {
    program.set_pod_arg(kernel, 3, &fill, sizeof(fill));
    program.dispatch(kernel, 64, 4);

    std::vector<uint32_t> result(count);
    std::memcpy(result.data(), out.ptr + 1, bytes);
    for (int i = 0; i < count; ++i) {
      ASSERT_EQ(result[i], input[i] * 3u + fill)
          << "at " << i << " with fill " << int(fill);
    }
  }
}

//  Dispatches of one kernel out together each keep their own arguments: the
//  POD block and descriptor set of one must not be rewritten under another the
//  GPU has yet to run. Large, so the GPU is still on each as the next is recorded.
TEST(vulkan_compute, dispatches_in_flight_keep_their_own_arguments)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");

  constexpr int count = 64 * 32768;
  constexpr std::size_t bytes = count * sizeof(uint32_t);
  AlignedBuffer in(bytes);
  auto *input = reinterpret_cast<uint32_t *>(in.ptr);
  std::iota(input, input + count, 1u);
  std::vector<std::unique_ptr<AlignedBuffer>> outs;
  ax_utils::VkPendingList pending;
  const int32_t n = count;
  const cl_int4 scale = { { 3, 0, 0, 0 } };
  //  One finished first, as in a running pipeline, so the dispatches below
  //  reuse what it gave back as well as making their own.
  {
    AlignedBuffer warm(bytes);
    const uint8_t fill = 0;
    program.set_buffer_arg(kernel, 0, in.ptr, in.size);
    program.set_buffer_arg(kernel, 1, warm.ptr, warm.size);
    program.set_pod_arg(kernel, 2, &n, sizeof(n));
    program.set_pod_arg(kernel, 3, &fill, sizeof(fill));
    program.set_pod_arg(kernel, 4, &scale, sizeof(scale));
    program.dispatch(kernel, 64, count / 64);
  }
  for (uint8_t fill = 7; fill < 11; ++fill) {
    outs.push_back(std::make_unique<AlignedBuffer>(bytes));
    program.set_buffer_arg(kernel, 0, in.ptr, in.size);
    program.set_buffer_arg(kernel, 1, outs.back()->ptr, outs.back()->size);
    program.set_pod_arg(kernel, 2, &n, sizeof(n));
    program.set_pod_arg(kernel, 3, &fill, sizeof(fill));
    program.set_pod_arg(kernel, 4, &scale, sizeof(scale));
    pending.add(program.dispatch_async(kernel, 64, count / 64));
  }
  pending.finish();
  EXPECT_TRUE(pending.empty());

  for (uint32_t k = 0; k < outs.size(); ++k) {
    const auto *result = reinterpret_cast<const uint32_t *>(outs[k]->ptr);
    for (int i = 0; i < count; ++i) {
      ASSERT_EQ(result[i], input[i] * 3u + 7u + k) << "at " << i << " of dispatch " << k;
    }
  }
}

//  An output in an opencl_buffer carries its dispatch on, and the next reader
//  finishes it first. Without host import the output is only copied back when
//  the dispatch is finished, so a reader that skipped that would see the zeros
//  the buffer started with, every time, not only when the GPU is slow.
TEST(vulkan_compute, a_vulkan_output_is_finished_before_it_is_read)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  setenv("AX_VULKAN_HOST_IMPORT", "0", 1);
  struct Restore {
    ~Restore()
    {
      unsetenv("AX_VULKAN_HOST_IMPORT");
    }
  } restore;
  ax_utils::VkProgram program(vk_logger);
  ASSERT_EQ(program.import_alignment(), 0u);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");

  constexpr int count = 256;
  constexpr std::size_t bytes = count * sizeof(uint32_t);
  AlignedBuffer a(bytes), b(bytes), c(bytes);
  auto *input = reinterpret_cast<uint32_t *>(a.ptr);
  std::iota(input, input + count, 1u);
  //  After the memory they describe, so they are gone first, and wait.
  opencl_buffer ocl_b, ocl_c;
  ocl_b.data = std::span<uint8_t>(b.ptr, b.padded);
  ocl_c.data = std::span<uint8_t>(c.ptr, c.padded);
  ax_utils::buffer_details in_a{}, in_b{}, out_c{};
  in_a.data = static_cast<void *>(a.ptr);
  in_b.data = &ocl_b;
  out_c.data = &ocl_c;

  const int32_t n = count;
  const uint8_t fill = 7;
  const cl_int4 scale = { { 3, 0, 0, 0 } };
  program.set_pod_arg(kernel, 2, &n, sizeof(n));
  program.set_pod_arg(kernel, 3, &fill, sizeof(fill));
  program.set_pod_arg(kernel, 4, &scale, sizeof(scale));

  program.set_buffer_arg(kernel, 0, a.ptr, bytes);
  program.set_buffer_arg(kernel, 1, b.ptr, bytes);
  ax_utils::dispatch_vulkan(program, kernel, 64, 4, in_a, in_b);
  ASSERT_FALSE(ocl_b.vk_pending.empty());
  EXPECT_EQ(reinterpret_cast<const uint32_t *>(b.ptr)[0], 0u)
      << "the output was copied back before anything asked for it";

  program.set_buffer_arg(kernel, 0, b.ptr, bytes);
  program.set_buffer_arg(kernel, 1, c.ptr, bytes);
  ax_utils::dispatch_vulkan(program, kernel, 64, 4, in_b, out_c);
  ocl_c.vk_pending.finish();

  const auto *result = reinterpret_cast<const uint32_t *>(c.ptr);
  for (int i = 0; i < count; ++i) {
    ASSERT_EQ(result[i], (input[i] * 3u + 7u) * 3u + 7u) << "at " << i;
  }
}

//  A dispatch is carried by the buffer it reads as well, so the next frame
//  upstream, writing that buffer again, waits for it first. Copied rather
//  than imported, the read's output comes back only when it is finished, so
//  it shows here whether that rewrite waited for the read.
TEST(vulkan_compute, a_rewrite_of_an_input_waits_for_its_reader)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  setenv("AX_VULKAN_HOST_IMPORT", "0", 1);
  struct Restore {
    ~Restore()
    {
      unsetenv("AX_VULKAN_HOST_IMPORT");
    }
  } restore;
  ax_utils::VkProgram program(vk_logger);
  ASSERT_EQ(program.import_alignment(), 0u);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");

  constexpr int count = 256;
  constexpr std::size_t bytes = count * sizeof(uint32_t);
  AlignedBuffer a(bytes), b(bytes), c(bytes);
  auto *input = reinterpret_cast<uint32_t *>(a.ptr);
  std::iota(input, input + count, 1u);
  opencl_buffer ocl_b, ocl_c;
  ocl_b.data = std::span<uint8_t>(b.ptr, b.padded);
  ocl_c.data = std::span<uint8_t>(c.ptr, c.padded);
  ax_utils::buffer_details in_a{}, in_b{}, out_b{}, out_c{};
  in_a.data = static_cast<void *>(a.ptr);
  in_b.data = &ocl_b;
  out_b.data = &ocl_b;
  out_c.data = &ocl_c;

  const int32_t n = count;
  const uint8_t fill = 7;
  const cl_int4 scale = { { 3, 0, 0, 0 } };
  program.set_pod_arg(kernel, 2, &n, sizeof(n));
  program.set_pod_arg(kernel, 3, &fill, sizeof(fill));
  program.set_pod_arg(kernel, 4, &scale, sizeof(scale));

  program.set_buffer_arg(kernel, 0, a.ptr, bytes);
  program.set_buffer_arg(kernel, 1, b.ptr, bytes);
  ax_utils::dispatch_vulkan(program, kernel, 64, 4, in_a, out_b);
  program.set_buffer_arg(kernel, 0, b.ptr, bytes);
  program.set_buffer_arg(kernel, 1, c.ptr, bytes);
  ax_utils::dispatch_vulkan(program, kernel, 64, 4, in_b, out_c);
  EXPECT_EQ(reinterpret_cast<const uint32_t *>(c.ptr)[0], 0u)
      << "the read's output was copied back before anything asked for it";

  program.set_buffer_arg(kernel, 0, a.ptr, bytes);
  program.set_buffer_arg(kernel, 1, b.ptr, bytes);
  ax_utils::dispatch_vulkan(program, kernel, 64, 4, in_a, out_b);
  const auto *result = reinterpret_cast<const uint32_t *>(c.ptr);
  for (int i = 0; i < count; ++i) {
    ASSERT_EQ(result[i], (input[i] * 3u + 7u) * 3u + 7u)
        << "at " << i << ": the rewrite of b did not wait for the read of it";
  }
  ocl_b.vk_pending.finish();
}

TEST(vulkan_compute, a_recycled_output_is_not_written_by_its_old_dispatch)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  setenv("AX_VULKAN_HOST_IMPORT", "0", 1);
  struct Restore {
    ~Restore()
    {
      unsetenv("AX_VULKAN_HOST_IMPORT");
    }
  } restore;
  ax_utils::VkProgram program(vk_logger);
  ASSERT_EQ(program.import_alignment(), 0u);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");

  constexpr int count = 256;
  constexpr std::size_t bytes = count * sizeof(uint32_t);
  AlignedBuffer a(bytes), b(bytes), c(bytes);
  auto *input = reinterpret_cast<uint32_t *>(a.ptr);
  std::iota(input, input + count, 1u);
  opencl_buffer ocl_b, ocl_c;
  ocl_b.data = std::span<uint8_t>(b.ptr, b.padded);
  ocl_c.data = std::span<uint8_t>(c.ptr, c.padded);
  ax_utils::buffer_details in_a{}, in_b{}, out_b{}, out_c{};
  in_a.data = static_cast<void *>(a.ptr);
  in_b.data = &ocl_b;
  out_b.data = &ocl_b;
  out_c.data = &ocl_c;

  const int32_t n = count;
  const uint8_t fill = 7;
  const cl_int4 scale = { { 3, 0, 0, 0 } };
  program.set_pod_arg(kernel, 2, &n, sizeof(n));
  program.set_pod_arg(kernel, 3, &fill, sizeof(fill));
  program.set_pod_arg(kernel, 4, &scale, sizeof(scale));

  program.set_buffer_arg(kernel, 0, a.ptr, bytes);
  program.set_buffer_arg(kernel, 1, b.ptr, bytes);
  ax_utils::dispatch_vulkan(program, kernel, 64, 4, in_a, out_b);
  ocl_b.vk_pending.finish();

  program.set_buffer_arg(kernel, 0, b.ptr, bytes);
  program.set_buffer_arg(kernel, 1, c.ptr, bytes);
  ax_utils::dispatch_vulkan(program, kernel, 64, 4, in_b, out_c);
  //  c goes back to its pool unread, and is written by its next owner.
  ocl_c.vk_pending.clear();
  std::fill(c.ptr, c.ptr + bytes, uint8_t{ 0xab });
  //  The next frame upstream writes b.
  ocl_b.vk_pending.finish();

  const auto *result = reinterpret_cast<const uint32_t *>(c.ptr);
  for (int i = 0; i < count; ++i) {
    ASSERT_EQ(result[i], 0xababababu) << "at " << i << ": the old dispatch wrote c";
  }
}

//  A kernel that leaves its workgroup to the host runs in the one the device
//  was given, and the dispatch still covers the grid exactly once in it --
//  here one that is not a whole number of groups in either direction.
TEST(vulkan_compute, the_host_sizes_the_workgroup_for_the_device)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  ax_utils::VkProgram program(vk_logger);
  const auto [wx, wy] = program.workgroup_size();
  RecordProperty("workgroup", std::to_string(wx) + "x" + std::to_string(wy));
  ASSERT_GE(wx, wy);
  ASSERT_GE(wx * wy, 1u);
  ASSERT_EQ(wx * wy & (wx * wy - 1), 0u) << "a power of two";
  auto &kernel = program.build_kernel_from_source(R"(#version 450
layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z = 1) in;
layout(std430, binding = 0) buffer Out { uint v[]; } dst;
layout(std140, binding = 1) uniform Params { int width; int height; } p;
void main() {
  uvec2 g = gl_GlobalInvocationID.xy;
  if (g.x >= uint(p.width) || g.y >= uint(p.height)) {
    return;
  }
  if (g.x == 0u && g.y == 0u) {
    dst.v[0] = gl_WorkGroupSize.x;
    dst.v[1] = gl_WorkGroupSize.y;
  }
  atomicAdd(dst.v[2 + g.y * uint(p.width) + g.x], 1u);
}
)",
      "main");

  const int32_t width = 3 * static_cast<int32_t>(wx) + 5;
  const int32_t height = 2 * static_cast<int32_t>(wy) + 3;
  std::vector<uint32_t> out(2 + width * height, 0u);
  program.set_buffer_arg(kernel, 0, out.data(), out.size() * sizeof(uint32_t));
  program.set_pod_arg(kernel, 1, &width, sizeof(width));
  program.set_pod_arg(kernel, 2, &height, sizeof(height));
  program.dispatch(kernel, width, height);

  EXPECT_EQ(out[0], wx);
  EXPECT_EQ(out[1], wy);
  for (int i = 0; i < width * height; ++i) {
    ASSERT_EQ(out[2 + i], 1u) << "invocation " << i << " ran " << out[2 + i] << " times";
  }
}

//  A writeonly output is not copied in, but one host buffer can be bound both
//  as that and as an input the kernel reads. The output comes first here, so
//  the copy it makes must still be filled when the input arrives.
TEST(vulkan_compute, a_copy_shared_with_a_writeonly_output_is_still_filled)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  setenv("AX_VULKAN_HOST_IMPORT", "0", 1);
  struct Restore {
    ~Restore()
    {
      unsetenv("AX_VULKAN_HOST_IMPORT");
    }
  } restore;
  ax_utils::VkProgram program(vk_logger);
  ASSERT_EQ(program.import_alignment(), 0u);
  auto &kernel = program.build_kernel_from_source(R"(#version 450
layout(local_size_x = 32, local_size_y = 2) in;
layout(std430, binding = 0) writeonly buffer Out { uint v[]; } dst;
layout(std430, binding = 1) readonly buffer In { uint v[]; } src;
layout(std140, binding = 2) uniform Params { int count; } p;
void main() {
  uint i = gl_GlobalInvocationID.y * 64u + gl_GlobalInvocationID.x;
  if (int(i) >= p.count) {
    return;
  }
  dst.v[i] = src.v[i] * 3u + 7u;
}
)",
      "main");

  constexpr int count = 256;
  std::vector<uint32_t> data(count);
  std::iota(data.begin(), data.end(), 1u);
  const int32_t n = count;
  program.set_buffer_arg(kernel, 0, data.data(), data.size() * sizeof(uint32_t));
  program.set_buffer_arg(kernel, 1, data.data(), data.size() * sizeof(uint32_t));
  program.set_pod_arg(kernel, 2, &n, sizeof(n));
  program.dispatch(kernel, 64, 4);

  for (int i = 0; i < count; ++i) {
    ASSERT_EQ(data[i], (i + 1u) * 3u + 7u) << "at " << i;
  }
}

//  The kernel stores only the first half of the output. Its copy is never
//  filled from the caller, so the caller's sentinel cannot survive in the
//  half the kernel skips; a copy-in would bring it back intact.
TEST(vulkan_compute, a_writeonly_output_is_not_copied_in)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  setenv("AX_VULKAN_HOST_IMPORT", "0", 1);
  struct Restore {
    ~Restore()
    {
      unsetenv("AX_VULKAN_HOST_IMPORT");
    }
  } restore;
  ax_utils::VkProgram program(vk_logger);
  ASSERT_EQ(program.import_alignment(), 0u);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");

  constexpr int count = 256;
  constexpr uint32_t sentinel = 0xa5c3e1f7u;
  std::vector<uint32_t> input(count), output(count, sentinel);
  std::iota(input.begin(), input.end(), 1u);
  const int32_t n = count / 2;
  const uint8_t fill = 7;
  const cl_int4 scale = { { 3, 0, 0, 0 } };
  program.set_buffer_arg(kernel, 0, input.data(), input.size() * sizeof(uint32_t));
  program.set_buffer_arg(kernel, 1, output.data(), output.size() * sizeof(uint32_t));
  program.set_pod_arg(kernel, 2, &n, sizeof(n));
  program.set_pod_arg(kernel, 3, &fill, sizeof(fill));
  program.set_pod_arg(kernel, 4, &scale, sizeof(scale));
  program.dispatch(kernel, 64, 4);

  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(output[i], input[i] * 3u + fill) << "at " << i;
  }
  EXPECT_FALSE(std::all_of(output.begin() + n, output.end(),
      [](uint32_t v) { return v == sentinel; }));
}

//  The other order: one host buffer bound first as a shorter input, then as a
//  longer writeonly output. That replaces the filled copy with an unfilled
//  one, which the input must still fill before the kernel reads it.
TEST(vulkan_compute, a_longer_writeonly_copy_keeps_the_input_it_replaces)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  setenv("AX_VULKAN_HOST_IMPORT", "0", 1);
  struct Restore {
    ~Restore()
    {
      unsetenv("AX_VULKAN_HOST_IMPORT");
    }
  } restore;
  ax_utils::VkProgram program(vk_logger);
  ASSERT_EQ(program.import_alignment(), 0u);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");

  constexpr int count = 256;
  std::vector<uint32_t> data(count);
  std::iota(data.begin(), data.end(), 1u);
  const int32_t n = count / 2;
  const uint8_t fill = 7;
  const cl_int4 scale = { { 3, 0, 0, 0 } };
  program.set_buffer_arg(kernel, 0, data.data(), n * sizeof(uint32_t));
  program.set_buffer_arg(kernel, 1, data.data(), data.size() * sizeof(uint32_t));
  program.set_pod_arg(kernel, 2, &n, sizeof(n));
  program.set_pod_arg(kernel, 3, &fill, sizeof(fill));
  program.set_pod_arg(kernel, 4, &scale, sizeof(scale));
  program.dispatch(kernel, 64, 4);

  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(data[i], (i + 1u) * 3u + fill) << "at " << i;
  }
}

//  Both arguments as dma_bufs, run twice. The second run is the one that
//  matters for the fd: an import that took the caller's fd instead of a
//  duplicate closes it when the first dispatch releases its imports.
TEST(vulkan_compute, a_dma_buf_is_bound_without_taking_its_fd)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  constexpr int count = 256;
  DmaHeapBuffer in(4096), out(4096);
  if (!in.ptr || !out.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");

  auto *input = reinterpret_cast<uint32_t *>(in.ptr);
  const auto *result = reinterpret_cast<const uint32_t *>(out.ptr);
  const int32_t n = count;
  const cl_int4 scale = { { 3, 0, 0, 0 } };
  for (const uint8_t fill : { uint8_t{ 7 }, uint8_t{ 9 } }) {
    in.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    std::iota(input, input + count, 1u);
    in.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

    program.set_kernel_args(kernel, 0, ax_utils::VkProgram::DmaBuf{ in.fd, in.size },
        ax_utils::VkProgram::DmaBuf{ out.fd, count * sizeof(uint32_t) }, n, fill, scale);
    program.dispatch(kernel, 64, 4);

    out.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    for (int i = 0; i < count; ++i) {
      ASSERT_EQ(result[i], input[i] * 3u + fill)
          << "at " << i << " with fill " << int(fill);
    }
    out.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
  }
  EXPECT_NE(fcntl(in.fd, F_GETFD), -1);
  EXPECT_NE(fcntl(out.fd, F_GETFD), -1);
}

//  A dma_buf smaller than the frame claims would let the kernel run off its end.
TEST(vulkan_compute, a_dma_buf_shorter_than_its_frame_is_refused)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  DmaHeapBuffer in(4096);
  if (!in.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  AlignedBuffer out(4096);
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");
  const int32_t n = 256;
  const uint8_t fill = 7;
  const cl_int4 scale = { { 3, 0, 0, 0 } };
  program.set_kernel_args(kernel, 0, ax_utils::VkProgram::DmaBuf{ in.fd, 2 * in.size },
      ax_utils::VkProgram::HostBuffer{ out.ptr, out.size }, n, fill, scale);
  EXPECT_THROW(
      {
        try {
          program.dispatch(kernel, 64, 4);
        } catch (const std::runtime_error &e) {
          EXPECT_NE(std::string(e.what()).find("the dma_buf holds 4096 bytes"),
              std::string::npos)
              << e.what();
          throw;
        }
      },
      std::runtime_error);
}

namespace
{
//  Runs glsl_kernel_source over `in`, which the CPU fills from `first`, into
//  `out`, and checks each word came out as the kernel computes it.
void
run_over(ax_utils::VkProgram &program, ax_utils::VkProgram::Kernel &kernel,
    DmaHeapBuffer &in, DmaHeapBuffer &out, uint32_t first)
{
  constexpr int count = 256;
  const int32_t n = count;
  const uint8_t fill = 7;
  const cl_int4 scale = { { 3, 0, 0, 0 } };
  auto *input = reinterpret_cast<uint32_t *>(in.ptr);
  in.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
  std::iota(input, input + count, first);
  in.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
  program.set_kernel_args(kernel, 0, ax_utils::VkProgram::DmaBuf{ in.fd, in.size },
      ax_utils::VkProgram::DmaBuf{ out.fd, count * sizeof(uint32_t) }, n, fill, scale);
  program.dispatch(kernel, 64, 4);
  const auto *result = reinterpret_cast<const uint32_t *>(out.ptr);
  out.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
  for (int i = 0; i < count; ++i) {
    ASSERT_EQ(result[i], (first + i) * 3u + fill) << "at " << i << " from " << first;
  }
  out.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
}
} // namespace

//  A decoder hands the same few dma_bufs back frame after frame, so each is
//  imported once and kept, and still reads what was written since.
TEST(vulkan_compute, a_dma_buf_is_imported_once_for_every_dispatch_that_binds_it)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  DmaHeapBuffer in(4096), out(4096);
  if (!in.ptr || !out.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");
  run_over(program, kernel, in, out, 1);
  const auto made = program.dmabuf_imports_made();
  for (const uint32_t first : { 1000u, 7u }) {
    run_over(program, kernel, in, out, first);
  }
  EXPECT_EQ(program.dmabuf_imports_made(), made);
}

//  An fd number is handed on once it is closed, so a dma_buf arriving under
//  the number of one already imported must be imported, not read through the
//  other's import.
TEST(vulkan_compute, a_dma_buf_under_a_closed_ones_fd_number_is_imported_afresh)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  DmaHeapBuffer out(4096);
  auto first = std::make_unique<DmaHeapBuffer>(4096);
  if (!out.ptr || !first->ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");
  run_over(program, kernel, *first, out, 1);
  const int number = first->fd;
  first.reset();
  DmaHeapBuffer second(4096);
  ASSERT_NE(second.ptr, nullptr);
  //  A new fd takes the lowest free number, which can be the freed one, and
  //  dup2 onto itself and then close would close the dma_buf under test.
  if (second.fd != number) {
    ASSERT_EQ(dup2(second.fd, number), number);
    close(second.fd);
    second.fd = number;
  }
  const auto made = program.dmabuf_imports_made();
  run_over(program, kernel, second, out, 500);
  EXPECT_EQ(program.dmabuf_imports_made(), made + 1);
}

//  NVIDIA's Tegra driver fails vkGetMemoryFdPropertiesKHR for an fd above 85,
//  where an inference pipeline's dma_bufs usually are, and imports them only
//  with a memory type it did not report.
TEST(vulkan_compute, a_dma_buf_at_a_high_fd_number_is_imported)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  DmaHeapBuffer in(4096), out(4096);
  if (!in.ptr || !out.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  for (auto *buffer : { &in, &out }) {
    const int high = fcntl(buffer->fd, F_DUPFD_CLOEXEC, 300);
    ASSERT_GE(high, 300) << strerror(errno);
    close(buffer->fd);
    buffer->fd = high;
  }
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");
  run_over(program, kernel, in, out, 1);
}

//  Each kept import keeps its dma_buf's memory, so only the most recently
//  bound are kept, and the rest go back to their producer.
TEST(vulkan_compute, only_the_most_recently_bound_dma_bufs_stay_imported)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  DmaHeapBuffer out(4096);
  std::vector<std::unique_ptr<DmaHeapBuffer>> ins;
  for (int i = 0; i < 64; ++i) {
    ins.push_back(std::make_unique<DmaHeapBuffer>(4096));
    if (!ins.back()->ptr) {
      GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
    }
  }
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");
  for (auto &in : ins) {
    run_over(program, kernel, *in, out, 1);
  }
  //  64 inputs and `out` are one more than are kept, and the first input is
  //  bound again at bind 129, one before it would age out: only the bound can
  //  have dropped it.
  const auto made = program.dmabuf_imports_made();
  run_over(program, kernel, *ins.front(), out, 1);
  EXPECT_EQ(program.dmabuf_imports_made(), made + 1);
  run_over(program, kernel, *ins.back(), out, 1);
  EXPECT_EQ(program.dmabuf_imports_made(), made + 1);
}

//  A pool a decoder has replaced, on a resolution change say, is not bound
//  again, so its imports go back without waiting for others to push them out.
TEST(vulkan_compute, a_dma_buf_not_bound_for_a_while_is_no_longer_kept)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  DmaHeapBuffer old_pool(4096), new_pool(4096), out(4096);
  if (!old_pool.ptr || !new_pool.ptr || !out.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");
  run_over(program, kernel, old_pool, out, 1);
  for (int frame = 0; frame < 200; ++frame) {
    run_over(program, kernel, new_pool, out, 1);
  }
  const auto made = program.dmabuf_imports_made();
  run_over(program, kernel, old_pool, out, 1);
  EXPECT_EQ(program.dmabuf_imports_made(), made + 1);
}

//  A dispatch still running holds what it binds, so a dma_buf the program
//  stops keeping meanwhile stays imported until the GPU is done with it.
TEST(vulkan_compute, a_dma_buf_dropped_while_its_dispatch_runs_is_held_for_it)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  constexpr int count = 256;
  DmaHeapBuffer first(4096), first_out(4096), out(4096);
  std::vector<std::unique_ptr<DmaHeapBuffer>> ins;
  for (int i = 0; i < 64; ++i) {
    ins.push_back(std::make_unique<DmaHeapBuffer>(4096));
    if (!ins.back()->ptr || !first.ptr || !first_out.ptr || !out.ptr) {
      GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
    }
  }
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_kernel_source, "main");
  auto *input = reinterpret_cast<uint32_t *>(first.ptr);
  first.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
  std::iota(input, input + count, 1u);
  first.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
  const int32_t n = count;
  const uint8_t fill = 7;
  const cl_int4 scale = { { 3, 0, 0, 0 } };
  program.set_kernel_args(kernel, 0,
      ax_utils::VkProgram::DmaBuf{ first.fd, first.size },
      ax_utils::VkProgram::DmaBuf{ first_out.fd, count * sizeof(uint32_t) }, n,
      fill, scale);
  ax_utils::VkPendingList pending;
  pending.add(program.dispatch_async(kernel, 64, 4));
  //  65 more dma_bufs, bound without waiting, push both of the first
  //  dispatch's out of the program while it may still be queued.
  for (auto &in : ins) {
    program.set_kernel_args(kernel, 0, ax_utils::VkProgram::DmaBuf{ in->fd, in->size },
        ax_utils::VkProgram::DmaBuf{ out.fd, count * sizeof(uint32_t) }, n, fill, scale);
    pending.add(program.dispatch_async(kernel, 64, 4));
  }
  const auto made = program.dmabuf_imports_made();
  pending.finish();
  const auto *result = reinterpret_cast<const uint32_t *>(first_out.ptr);
  first_out.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
  for (int i = 0; i < count; ++i) {
    ASSERT_EQ(result[i], (1u + i) * 3u + fill) << "at " << i;
  }
  first_out.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
  run_over(program, kernel, first, out, 1);
  EXPECT_EQ(program.dmabuf_imports_made(), made + 1);
}

//  Each stream's program keeps its own decoder's dma_bufs, so several streams
//  together do not push each other's out.
TEST(vulkan_compute, each_program_keeps_its_own_dma_bufs)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  constexpr int streams = 3, per_stream = 32;
  DmaHeapBuffer out(4096);
  std::vector<std::unique_ptr<DmaHeapBuffer>> ins;
  for (int i = 0; i < streams * per_stream; ++i) {
    ins.push_back(std::make_unique<DmaHeapBuffer>(4096));
    if (!ins.back()->ptr || !out.ptr) {
      GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
    }
  }
  std::vector<std::unique_ptr<ax_utils::VkProgram>> programs;
  std::vector<ax_utils::VkProgram::Kernel *> kernels;
  for (int s = 0; s < streams; ++s) {
    programs.push_back(std::make_unique<ax_utils::VkProgram>(vk_logger));
    kernels.push_back(
        &programs.back()->build_kernel_from_source(glsl_kernel_source, "main"));
  }
  std::vector<std::size_t> made(streams);
  for (int round = 0; round < 2; ++round) {
    for (int i = 0; i < per_stream; ++i) {
      for (int s = 0; s < streams; ++s) {
        run_over(*programs[s], *kernels[s], *ins[s * per_stream + i], out, 1);
      }
    }
    if (round == 0) {
      for (int s = 0; s < streams; ++s) {
        made[s] = programs[s]->dmabuf_imports_made();
      }
    }
  }
  for (int s = 0; s < streams; ++s) {
    EXPECT_EQ(programs[s]->dmabuf_imports_made(), made[s]) << "stream " << s;
  }
}

//  Copies an NV12 frame bound as two sampler2D planes out to a tightly packed
//  NV12 buffer, so the test can see every byte each plane was read as.
const char *glsl_planes_source = R"(#version 450
#extension GL_EXT_shader_8bit_storage : require
layout(local_size_x = 16, local_size_y = 16) in;
layout(binding = 0) uniform sampler2D luma_tex;
layout(binding = 1) uniform sampler2D chroma_tex;
layout(std430, binding = 2) writeonly buffer Out { uint8_t b[]; } dst;
layout(std140, binding = 3) uniform Params { int width; int height; } p;
void main() {
  int x = int(gl_GlobalInvocationID.x);
  int y = int(gl_GlobalInvocationID.y);
  if (x >= p.width || y >= p.height) {
    return;
  }
  dst.b[y * p.width + x] = uint8_t(uint(round(texelFetch(luma_tex, ivec2(x, y), 0).r * 255.0)));
  if (x < p.width / 2 && y < p.height / 2) {
    vec2 uv = texelFetch(chroma_tex, ivec2(x, y), 0).rg;
    int i = p.width * p.height + (y * (p.width / 2) + x) * 2;
    dst.b[i] = uint8_t(uint(round(uv.r * 255.0)));
    dst.b[i + 1] = uint8_t(uint(round(uv.g * 255.0)));
  }
}
)";

constexpr uint32_t drm_r8 = 0x20203852; //  DRM_FORMAT_R8
constexpr uint32_t drm_gr88 = 0x38385247; //  DRM_FORMAT_GR88
constexpr uint64_t drm_linear = 0;
constexpr int planes_width = 96, planes_height = 40, planes_pitch = 256;

//  The reason to skip a test of sampled linear NV12 planes here, or empty.
std::string
cannot_sample_planes()
{
  if (!ax_utils::vulkan_compute_can_sample_dmabuf(drm_r8, drm_linear)
      || !ax_utils::vulkan_compute_can_sample_dmabuf(drm_gr88, drm_linear)) {
    return "no Vulkan device here samples a linear dma_buf plane";
  }
  if (!ax_utils::vulkan_compute_can_compile()) {
    return "this kernel is written here rather than prebuilt, so it needs glslang";
  }
  return {};
}

//  Writes NV12 luma at the start of `luma` and chroma at chroma_offset in
//  `chroma`, which may be the same buffer, samples them as images and checks
//  every byte comes back.
void
expect_planes_sampled(DmaHeapBuffer &luma, DmaHeapBuffer &chroma, uint32_t chroma_offset)
{
  constexpr int width = planes_width, height = planes_height, pitch = planes_pitch;
  std::vector<DmaHeapBuffer *> buffers{ &luma };
  if (&chroma != &luma) {
    buffers.push_back(&chroma);
  }
  //  Padding that would show up if a pitch or offset were not honoured.
  for (auto *buffer : buffers) {
    buffer->sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    std::fill(buffer->ptr, buffer->ptr + buffer->size, uint8_t{ 0xee });
  }
  std::vector<uint8_t> expected(width * height * 3 / 2);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      expected[y * width + x] = luma.ptr[y * pitch + x] = uint8_t(x * 7 + y * 13);
    }
  }
  for (int y = 0; y < height / 2; ++y) {
    for (int x = 0; x < width / 2; ++x) {
      uint8_t *uv = chroma.ptr + chroma_offset + y * pitch + x * 2;
      uv[0] = uint8_t(x * 3 + y * 5 + 50);
      uv[1] = uint8_t(x * 11 + y * 2 + 100);
      std::copy(uv, uv + 2, expected.begin() + width * height + (y * (width / 2) + x) * 2);
    }
  }
  for (auto *buffer : buffers) {
    buffer->sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
  }

  AlignedBuffer out(expected.size());
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_planes_source, "main");
  const int32_t w = width, h = height;
  program.set_kernel_args(kernel, 0,
      ax_utils::VkProgram::DmaBufImage{ luma.fd, drm_r8, drm_linear, 0, pitch, width, height },
      ax_utils::VkProgram::DmaBufImage{ chroma.fd, drm_gr88, drm_linear,
          chroma_offset, pitch, width / 2, height / 2 },
      ax_utils::VkProgram::HostBuffer{ out.ptr, out.size }, w, h);
  program.dispatch(kernel, width, height);

  for (std::size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(int(out.ptr[i]), int(expected[i])) << "at byte " << i;
  }
  EXPECT_NE(fcntl(luma.fd, F_GETFD), -1);
  EXPECT_NE(fcntl(chroma.fd, F_GETFD), -1);
}

//  The planes of one dma_buf at their own offsets and pitch, the shape a
//  decode surface exports in. Linear, so the expected bytes can be written by
//  the CPU; the modifier is what makes a tiled one work the same way.
TEST(vulkan_compute, dma_buf_planes_are_sampled_at_their_offset_and_pitch)
{
  if (const auto why = cannot_sample_planes(); !why.empty()) {
    GTEST_SKIP() << why;
  }
  constexpr uint32_t chroma_offset = 16384;
  DmaHeapBuffer in(chroma_offset + planes_pitch * planes_height / 2);
  if (!in.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  expect_planes_sampled(in, in, chroma_offset);
}

//  Luma in one dma_buf and chroma in another, as a producer that allocates
//  each plane on its own hands them over.
TEST(vulkan_compute, dma_buf_planes_in_separate_buffers_are_sampled)
{
  if (const auto why = cannot_sample_planes(); !why.empty()) {
    GTEST_SKIP() << why;
  }
  DmaHeapBuffer luma(planes_pitch * planes_height);
  DmaHeapBuffer chroma(planes_pitch * planes_height / 2);
  if (!luma.ptr || !chroma.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  expect_planes_sampled(luma, chroma, 0);
}

//  Samples `height` rows of NV12 from `in`, luma at offset 0 and chroma at
//  chroma_offset, and checks the dispatch is refused with a message holding
//  `expected`.
void
expect_planes_refused(DmaHeapBuffer &in, int height, uint32_t chroma_offset,
    const std::string &expected)
{
  const int width = planes_width;
  AlignedBuffer out(width * height * 3 / 2);
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_planes_source, "main");
  const int32_t w = width, h = height;
  program.set_kernel_args(kernel, 0,
      ax_utils::VkProgram::DmaBufImage{
          in.fd, drm_r8, drm_linear, 0, planes_pitch, width, height },
      ax_utils::VkProgram::DmaBufImage{ in.fd, drm_gr88, drm_linear,
          chroma_offset, planes_pitch, width / 2, height / 2 },
      ax_utils::VkProgram::HostBuffer{ out.ptr, out.size }, w, h);
  EXPECT_THROW(
      {
        try {
          program.dispatch(kernel, width, height);
        } catch (const std::runtime_error &e) {
          EXPECT_NE(std::string(e.what()).find(expected), std::string::npos) << e.what();
          throw;
        }
      },
      std::runtime_error);
}

//  A plane described as running past the end of its dma_buf would have the
//  GPU read memory that is not the frame's; it is refused before the import.
TEST(vulkan_compute, a_dma_buf_plane_past_the_end_of_its_buffer_is_refused)
{
  if (const auto why = cannot_sample_planes(); !why.empty()) {
    GTEST_SKIP() << why;
  }
  DmaHeapBuffer in(4096);
  if (!in.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  //  The heap rounds to its page size; luma is made a few rows taller than that.
  const auto size = lseek(in.fd, 0, SEEK_END);
  ASSERT_GT(size, 0);
  expect_planes_refused(in, int(size / planes_pitch) + 8, 0,
      "from offset 0, past the end of its " + std::to_string(size) + "-byte dma_buf");
}

//  A plane that fits its dma_buf on its own but is described at an offset
//  that puts its end past the buffer is refused the same way.
TEST(vulkan_compute, a_dma_buf_plane_at_an_offset_past_the_end_of_its_buffer_is_refused)
{
  if (const auto why = cannot_sample_planes(); !why.empty()) {
    GTEST_SKIP() << why;
  }
  DmaHeapBuffer in(16384);
  if (!in.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  //  Luma fits below chroma, and chroma needs more than the page it starts in.
  const auto size = lseek(in.fd, 0, SEEK_END);
  ASSERT_GE(size, 16384);
  const auto chroma_offset = uint32_t(size - 4096);
  ASSERT_GT(planes_pitch * planes_height / 2, 4096);
  ASSERT_LE(planes_pitch * planes_height, int(chroma_offset));
  expect_planes_refused(in, planes_height, chroma_offset,
      "from offset " + std::to_string(chroma_offset) + ", past the end of its "
          + std::to_string(size) + "-byte dma_buf");
}

//  An image argument is not a buffer, and binding one as the other would put
//  a descriptor of the wrong type in the set.
TEST(vulkan_compute, a_buffer_given_for_an_image_is_refused)
{
  if (!ax_utils::vulkan_compute_available() || !ax_utils::vulkan_compute_can_compile()) {
    GTEST_SKIP() << "Vulkan compute is unavailable: "
                 << ax_utils::vulkan_compute_unavailable_reason();
  }
  AlignedBuffer in(4096);
  ax_utils::VkProgram program(vk_logger);
  auto &kernel = program.build_kernel_from_source(glsl_planes_source, "main");
  EXPECT_THROW(program.set_kernel_args(kernel, 0,
                   ax_utils::VkProgram::HostBuffer{ in.ptr, in.size }),
      std::runtime_error);
  EXPECT_THROW(program.set_kernel_args(kernel, 2,
                   ax_utils::VkProgram::DmaBufImage{ 0, 0x20203852, 0, 0, 256, 16, 16 }),
      std::runtime_error);
}

//  A pipeline torn down and rebuilt takes the device down with it each time.
//  NVIDIA's Tegra driver could be loaded only about 20 times in a process, so
//  a program made after that found no Vulkan driver at all.
TEST(vulkan_compute, a_device_can_be_made_again_after_many_teardowns)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  for (int i = 0; i < 64; ++i) {
    ASSERT_NO_THROW(ax_utils::VkProgram program(vk_logger)) << "after " << i << " teardowns";
  }
}

//  The `vulkan` property is the only way in. These two cover both answers it
//  can give, because "not requested" and "requested but impossible" are the
//  pair that a silent fall-back would collapse into one.
TEST(vulkan_frames, an_operator_that_was_not_asked_stays_on_opencl)
{
  AlignedBuffer in(64 * 64 * 4), out(32 * 32 * 4);
  ax_utils::buffer_details in_details{ 64, 64, 0, 0, 4, 64 * 4,
    static_cast<void *>(in.ptr), { 0 }, { 64 * 4 }, AxVideoFormat::RGBA, 64 };
  ax_utils::buffer_details out_details{ 32, 32, 0, 0, 4, 32 * 4,
    static_cast<void *>(out.ptr), { 0 }, { 32 * 4 }, AxVideoFormat::RGBA, 32 };

  ax_utils::VulkanFrames frames(vk_logger, "test");
  //  Default is off; a frame it could perfectly well have taken is declined.
  EXPECT_FALSE(frames.frame(in_details, out_details).has_value());

  frames.request(false);
  EXPECT_FALSE(frames.frame(in_details, out_details).has_value());
}

TEST(vulkan_frames, a_request_that_cannot_be_honoured_names_the_reason)
{
  if (!ax_utils::vulkan_compute_available()) {
    GTEST_SKIP() << ax_utils::vulkan_compute_unavailable_reason();
  }
  AlignedBuffer out(32 * 32 * 4);
  //  A VA surface, which this path cannot import.
  VASurfaceID_proxy surface{};
  ax_utils::buffer_details in_details{ 64, 64, 0, 0, 4, 64 * 4, &surface, { 0 },
    { 64 * 4 }, AxVideoFormat::RGBA, 64 };
  ax_utils::buffer_details out_details{ 32, 32, 0, 0, 4, 32 * 4,
    static_cast<void *>(out.ptr), { 0 }, { 32 * 4 }, AxVideoFormat::RGBA, 32 };

  ax_utils::VulkanFrames frames(vk_logger, "test");
  frames.request(true);
  EXPECT_THROW(
      {
        try {
          frames.frame(in_details, out_details);
        } catch (const std::runtime_error &e) {
          EXPECT_NE(std::string(e.what()).find("VA-API"), std::string::npos) << e.what();
          throw;
        }
      },
      std::runtime_error);
}

TEST(vulkan_frames, a_dma_buf_frame_is_taken_where_the_device_can_import_it)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  DmaHeapBuffer in(64 * 64 * 4);
  if (!in.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  AlignedBuffer out(32 * 32 * 4);
  ax_utils::buffer_details in_details{ 64, 64, 0, 0, 4, 64 * 4, in.fd, { 0 },
    { 64 * 4 }, AxVideoFormat::RGBA, 64 };
  ax_utils::buffer_details out_details{ 32, 32, 0, 0, 4, 32 * 4,
    static_cast<void *>(out.ptr), { 0 }, { 32 * 4 }, AxVideoFormat::RGBA, 32 };

  ax_utils::VulkanFrames frames(vk_logger, "test");
  frames.request(true);
  const auto frame = frames.frame(in_details, out_details);
  ASSERT_TRUE(frame.has_value());
  const auto *dmabuf = std::get_if<ax_utils::VkProgram::DmaBuf>(&frame->in);
  ASSERT_NE(dmabuf, nullptr);
  EXPECT_EQ(dmabuf->fd, in.fd);
  EXPECT_TRUE(std::holds_alternative<ax_utils::VkProgram::HostBuffer>(frame->out));
}

//  A pooled opencl_buffer outlives its frames, so it keeps the import over its
//  memory and every frame in it binds that one; a plain pointer has no owner
//  here to keep one, and is imported per dispatch.
TEST(vulkan_frames, an_opencl_buffer_keeps_one_import_for_all_its_frames)
{
  if (!ax_utils::vulkan_compute_can_import_host()) {
    GTEST_SKIP() << "no Vulkan device here imports host memory";
  }
  AlignedBuffer in(64 * 64 * 4), out(32 * 32 * 4);
  opencl_buffer pooled;
  pooled.data = std::span<uint8_t>(out.ptr, out.padded);
  ax_utils::buffer_details in_details{ 64, 64, 0, 0, 4, 64 * 4,
    static_cast<void *>(in.ptr), { 0 }, { 64 * 4 }, AxVideoFormat::RGBA, 64 };
  ax_utils::buffer_details out_details{ 32, 32, 0, 0, 4, 32 * 4, &pooled, { 0 },
    { 32 * 4 }, AxVideoFormat::RGBA, 32 };

  ax_utils::VulkanFrames frames(vk_logger, "test");
  frames.request(true);
  std::shared_ptr<void> first;
  for (int i = 0; i < 3; ++i) {
    const auto frame = frames.frame(in_details, out_details);
    ASSERT_TRUE(frame.has_value());
    EXPECT_EQ(std::get<ax_utils::VkProgram::HostBuffer>(frame->in).kept, nullptr);
    const auto &kept = std::get<ax_utils::VkProgram::HostBuffer>(frame->out).kept;
    ASSERT_NE(kept, nullptr);
    if (i == 0) {
      first = kept;
    }
    EXPECT_EQ(kept, first) << "frame " << i;
  }
  EXPECT_EQ(pooled.gpu_wraps->size(), 1u);
}

//  The buffer is the import's only owner once the frame is gone, so resetting
//  its wraps, as its owner does before freeing the memory, releases it.
TEST(vulkan_frames, an_opencl_buffer_releases_its_import_with_its_wraps)
{
  if (!ax_utils::vulkan_compute_can_import_host()) {
    GTEST_SKIP() << "no Vulkan device here imports host memory";
  }
  AlignedBuffer in(64 * 64 * 4), out(32 * 32 * 4);
  opencl_buffer pooled;
  pooled.data = std::span<uint8_t>(out.ptr, out.padded);
  ax_utils::buffer_details in_details{ 64, 64, 0, 0, 4, 64 * 4,
    static_cast<void *>(in.ptr), { 0 }, { 64 * 4 }, AxVideoFormat::RGBA, 64 };
  ax_utils::buffer_details out_details{ 32, 32, 0, 0, 4, 32 * 4, &pooled, { 0 },
    { 32 * 4 }, AxVideoFormat::RGBA, 32 };

  ax_utils::VulkanFrames frames(vk_logger, "test");
  frames.request(true);
  std::weak_ptr<void> kept;
  {
    const auto frame = frames.frame(in_details, out_details);
    ASSERT_TRUE(frame.has_value());
    kept = std::get<ax_utils::VkProgram::HostBuffer>(frame->out).kept;
  }
  ASSERT_FALSE(kept.expired());
  pooled.gpu_wraps.reset();
  EXPECT_TRUE(kept.expired());
}

namespace
{
//  Over glibc's largest mmap threshold (32 MiB), so the free unmaps the pages
//  and a handle released after it finds them gone.
constexpr std::size_t unmapped_by_its_free = 48 << 20;

//  Keeps a handle in `buffer`'s wraps that records, when its owner releases it,
//  whether the memory it stands for was still mapped.
void
watch_release(opencl_buffer &buffer, bool &released, bool &mapped)
{
  void *data = buffer.data.data();
  buffer.gpu_wraps->get(&released, 0, [&released, &mapped, data] {
    return std::shared_ptr<void>(&released, [&released, &mapped, data](void *) {
      unsigned char resident = 0;
      mapped = mincore(data, 1, &resident) == 0;
      released = true;
    });
  });
}
} // namespace

TEST(vulkan_frames, the_opencl_allocator_releases_imports_before_its_memory)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP() << "no OpenCL platform";
  }
  auto ctx = AxAllocationContextHandle(ax_create_allocation_context("auto", nullptr));
  auto allocator = Ax::create_opencl_allocator(ctx.get(), vk_logger);
  bool released = false, mapped = false;
  {
    const int width = 4096, height = unmapped_by_its_free / (width * 4);
    auto frame = allocator->allocate(AxVideoInterface{
        { width, height, width * 4, 0, AxVideoFormat::RGBA }, nullptr });
    watch_release(*frame.ocl_buffers()[0], released, mapped);
  }
  ASSERT_TRUE(released);
  EXPECT_TRUE(mapped);
}

TEST(vulkan_frames, the_gst_opencl_allocator_releases_imports_before_its_memory)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP() << "no OpenCL platform";
  }
  gst_init(nullptr, nullptr);
  auto *allocator = gst_opencl_allocator_get("auto", &vk_logger);
  auto *memory = gst_allocator_alloc(allocator, unmapped_by_its_free, nullptr);
  bool released = false, mapped = false;
  watch_release(*gst_opencl_mem_get_opencl_buffer(memory), released, mapped);
  gst_memory_unref(memory);
  gst_object_unref(allocator);
  ASSERT_TRUE(released);
  EXPECT_TRUE(mapped);
}

//  ------------------------------------ the operators, compared pixel for pixel
//
//  The AX_TEST_VULKAN sweep runs the CL operator suites on Vulkan, but barrel
//  correct and polar assert only that a frame comes back -- shifting the
//  coordinate they sample at by five pixels leaves both suites green. These
//  run the same operator twice in one process, once on each backend, over an
//  input whose value varies with position, and compare what it wrote.

namespace
{

//  Sets the `vulkan` property directly rather than going through
//  Ax::LoadTransform, whose sweep hook would set it on both halves.
std::unique_ptr<Ax::Transform>
load_transform_on(const std::string &name,
    std::unordered_map<std::string, std::string> options, bool on_vulkan)
{
  options["vulkan"] = on_vulkan ? "1" : "0";
  return Ax::LoadPlugin<Ax::Transform>("transform_" + name, options);
}

//  Ramps, one per channel. Smooth because both operators resample bilinearly
//  at a coordinate they compute, so a hard edge would turn the last bit of
//  that coordinate into a large pixel difference and the tolerance below would
//  have to be loose enough to hide a real error. A ramp moves about one level
//  per pixel, so a coordinate wrong by pixels is a value wrong by levels.
std::vector<uint8_t>
ramp_rgb(int width, int height)
{
  std::vector<uint8_t> out(static_cast<std::size_t>(width) * height * 3);
  for (int row = 0; row < height; ++row) {
    for (int col = 0; col < width; ++col) {
      auto *pixel = &out[(static_cast<std::size_t>(row) * width + col) * 3];
      pixel[0] = static_cast<uint8_t>(col * 255 / (width - 1));
      pixel[1] = static_cast<uint8_t>(row * 255 / (height - 1));
      pixel[2] = static_cast<uint8_t>((col + row) * 255 / (width + height - 2));
    }
  }
  return out;
}

//  How far apart two frames are. Both numbers matter: a scatter of one-level
//  differences is the fp16 colour arithmetic and the fused multiply-add the
//  OpenCL is allowed, while a coordinate that is wrong moves most of a frame.
//
//  Plainly, not by the wrapped distance max_wrapped_difference uses. That
//  wrap exists for the kernels whose output is a char read back as a uchar,
//  where one rounding step apart reads as 0 against 255. These two operators
//  are asked for plain unsigned RGB, so 0 against 255 is the largest error
//  there is -- exactly what a wrong border fill writes -- and scoring it as
//  one level would let it through.
struct Difference {
  int worst = 0;
  std::size_t beyond_one = 0;
};

Difference
compare(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b)
{
  Difference out;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const int difference = std::abs(int(a[i]) - int(b[i]));
    out.worst = std::max(out.worst, difference);
    out.beyond_one += difference > 1;
  }
  return out;
}

//  Two bounds, because two different things go wrong. A handful of bytes a
//  level or two out is arithmetic: half precision, the fused multiply-add the
//  OpenCL is allowed, and -- where only one backend offers fp16 -- the
//  precision difference itself, which runs to about 0.04% of a frame. A
//  coordinate that is wrong moves thousands of bytes, so the count is what
//  separates the two; the bound on the worst byte is what catches a fill or a
//  saturation written the wrong way.
void
expect_same_frame(const std::vector<uint8_t> &cl, const std::vector<uint8_t> &vk)
{
  const auto diff = compare(cl, vk);
  EXPECT_LE(diff.worst, 2) << "worst byte is " << diff.worst << " levels out";
  EXPECT_LT(diff.beyond_one, cl.size() / 500)
      << diff.beyond_one << " of " << cl.size() << " bytes differ by more than one level";
}

std::size_t
distinct(const std::vector<uint8_t> &buffer)
{
  return std::set<uint8_t>(buffer.begin(), buffer.end()).size();
}

AxVideoInterface
rgb_interface(int width, int height, std::vector<uint8_t> &buffer)
{
  return AxVideoInterface{ { width, height, width * 3, 0, AxVideoFormat::RGB },
    buffer.data(), { static_cast<size_t>(width * 3) }, { 0 }, -1 };
}

} // namespace

TEST(vulkan_operators, barrelcorrect_agrees_with_opencl)
{
  if (skip_unless_both_backends()) {
    GTEST_SKIP() << "needs both an OpenCL GPU and Vulkan compute";
  }
  //  Small enough that the distortion keeps the sampled coordinate inside the
  //  frame, so the comparison is over corrected pixels rather than the border
  //  fill. The camera properties are the ones the rest of this operator's
  //  tests use, scaled to that frame.
  constexpr int width = 192, height = 144;
  const std::unordered_map<std::string, std::string> options = {
    { "camera_props", "118.074606734,117.914890352,93.845253964,52.768112542" },
    { "distort_coefs", "-0.37793616,0.11966818,-0.00115868,-0.00067655,0" },
    { "normalized_properties", "0" },
    { "format", "3" },
  };

  auto in_buf = ramp_rgb(width, height);
  std::vector<uint8_t> out_cl(in_buf.size(), 0), out_vk(in_buf.size(), 0);
  Ax::MetaMap metadata;

  auto in = rgb_interface(width, height, in_buf);
  auto cl_out = rgb_interface(width, height, out_cl);
  auto vk_out = rgb_interface(width, height, out_vk);

  load_transform_on("barrelcorrect_cl", options, false)->transform(in, cl_out, 0, 1, metadata);
  load_transform_on("barrelcorrect_cl", options, true)->transform(in, vk_out, 0, 1, metadata);

  //  A comparison against a nearly constant reference would pass for the
  //  wrong reason, so refuse to treat that as evidence.
  ASSERT_GT(distinct(out_cl), 32u) << "the OpenCL reference is almost constant";

  expect_same_frame(out_cl, out_vk);
}

namespace
{

//  The route a GStreamer pipeline takes when upstream fills this element's
//  dma_buf pool: the frame arrives as an fd, not a pointer. Compared against
//  the same operator given the same bytes in host memory, on one backend. `in`
//  and `out` give the layouts; their data pointers are filled in here.
void
expect_operator_reads_dma_buf_as_host(const std::string &name,
    const std::unordered_map<std::string, std::string> &options, bool on_vulkan,
    AxVideoInterface in, const std::vector<uint8_t> &bytes,
    AxVideoInterface out, Ax::MetaMap &metadata)
{
  DmaHeapBuffer in_dmabuf(bytes.size());
  if (!in_dmabuf.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  in_dmabuf.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
  std::copy(bytes.begin(), bytes.end(), in_dmabuf.ptr);
  in_dmabuf.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

  std::vector<uint8_t> from_host(std::size_t(out.info.stride) * out.info.height, 0);
  std::vector<uint8_t> from_dmabuf(from_host.size(), 0);
  auto transform = load_transform_on(name, options, on_vulkan);
  //  The gate GstAxTransform asks before it hands over an fd.
  if (!transform->query_supports(Ax::PluginFeature::dmabuf_buffers)) {
    GTEST_SKIP() << "this backend cannot import a dma_buf here";
  }
  auto in_host = in;
  in_host.data = const_cast<uint8_t *>(bytes.data());
  in_host.fd = -1;
  auto in_fd = in;
  in_fd.data = nullptr;
  in_fd.fd = in_dmabuf.fd;
  auto host_out = out;
  host_out.data = from_host.data();
  auto dmabuf_out = out;
  dmabuf_out.data = from_dmabuf.data();
  transform->transform(in_host, host_out, 0, 1, metadata);
  transform->transform(in_fd, dmabuf_out, 0, 1, metadata);

  ASSERT_GT(distinct(from_host), 32u) << "the host-memory reference is almost constant";
  EXPECT_EQ(from_host, from_dmabuf);
}

AxVideoInterface
rgba_frame(int w, int h)
{
  return AxVideoInterface{ { w, h, w * 4, 0, AxVideoFormat::RGBA }, nullptr,
    { static_cast<size_t>(w * 4) }, { 0 }, -1 };
}

std::vector<uint8_t>
ramp_rgba(int width, int height)
{
  auto rgb = ramp_rgb(width, height);
  std::vector<uint8_t> out(std::size_t(width) * height * 4);
  for (std::size_t i = 0; i < std::size_t(width) * height; ++i) {
    std::copy_n(&rgb[i * 3], 3, &out[i * 4]);
    out[i * 4 + 3] = 255;
  }
  return out;
}

//  One dma_buf holding both planes, the chroma at an offset into it: what a
//  decoder hands over for NV12. Luma ramps across, chroma down and across.
AxVideoInterface
nv12_frame(int w, int h)
{
  return AxVideoInterface{ { w, h, w, 0, AxVideoFormat::NV12 }, nullptr,
    { static_cast<size_t>(w), static_cast<size_t>(w) },
    { 0, static_cast<size_t>(w) * h }, -1 };
}

std::vector<uint8_t>
ramp_nv12(int width, int height)
{
  std::vector<uint8_t> out(std::size_t(width) * height * 3 / 2);
  for (int row = 0; row < height; ++row) {
    for (int col = 0; col < width; ++col) {
      out[std::size_t(row) * width + col]
          = static_cast<uint8_t>(16 + col * 219 / (width - 1));
    }
  }
  auto *uv = &out[std::size_t(width) * height];
  for (int row = 0; row < height / 2; ++row) {
    for (int col = 0; col < width / 2; ++col) {
      uv[std::size_t(row) * width + col * 2]
          = static_cast<uint8_t>(64 + row * 128 / (height / 2 - 1));
      uv[std::size_t(row) * width + col * 2 + 1]
          = static_cast<uint8_t>(64 + col * 128 / (width / 2 - 1));
    }
  }
  return out;
}

void
expect_dmabuf_input_matches_host(bool on_vulkan)
{
  Ax::MetaMap metadata;
  expect_operator_reads_dma_buf_as_host("resize_cl",
      { { "width", "128" }, { "height", "96" } }, on_vulkan,
      rgba_frame(256, 192), ramp_rgba(256, 192), rgba_frame(128, 96), metadata);
}

void
expect_nv12_resize_reads_dma_buf(bool on_vulkan)
{
  Ax::MetaMap metadata;
  expect_operator_reads_dma_buf_as_host("resize_cl",
      { { "width", "128" }, { "height", "96" }, { "format", "rgba" } }, on_vulkan,
      nv12_frame(256, 192), ramp_nv12(256, 192), rgba_frame(128, 96), metadata);
}

void
expect_nv12_colorconvert_reads_dma_buf(bool on_vulkan)
{
  Ax::MetaMap metadata;
  expect_operator_reads_dma_buf_as_host("colorconvert_cl", { { "format", "rgba" } }, on_vulkan,
      nv12_frame(256, 192), ramp_nv12(256, 192), rgba_frame(256, 192), metadata);
}

//  Away from the origin, so the crop's offset into the dma_buf is exercised.
void
expect_roicrop_reads_dma_buf(bool on_vulkan)
{
  Ax::MetaMap metadata;
  expect_operator_reads_dma_buf_as_host("roicrop_cl",
      { { "left", "40" }, { "top", "24" }, { "width", "128" }, { "height", "96" } }, on_vulkan,
      rgba_frame(256, 192), ramp_rgba(256, 192), rgba_frame(128, 96), metadata);
}

//  One face, five landmarks, aligned by the built-in five point template.
void
expect_facealign_reads_dma_buf(bool on_vulkan)
{
  Ax::MetaMap metadata;
  const std::vector<box_xyxy> boxes{ { 60, 40, 180, 170 } };
  const KptXyvVector kpts{ { 95, 85, 1.0f }, { 145, 84, 1.0f },
    { 120, 112, 1.0f }, { 100, 140, 1.0f }, { 140, 139, 1.0f } };
  metadata["faces"] = std::make_unique<AxMetaKptsDetection>(boxes, kpts,
      std::vector<float>{ 0.9f }, std::vector<int>{}, std::vector<int>{ 5, 3 });
  expect_operator_reads_dma_buf_as_host("facealign_cl",
      {
          { "master_meta", "faces" },
          { "width", "112" },
          { "height", "112" },
          { "format", "rgba" },
      },
      on_vulkan, rgba_frame(256, 192), ramp_rgba(256, 192), rgba_frame(112, 112), metadata);
}

} // namespace

TEST(vulkan_operators, resize_reads_a_dma_buf_input_on_vulkan)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  expect_dmabuf_input_matches_host(true);
}

TEST(vulkan_operators, resize_reads_a_dma_buf_input_on_opencl)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP() << "needs an OpenCL GPU";
  }
  expect_dmabuf_input_matches_host(false);
}

TEST(vulkan_operators, resize_reads_an_nv12_dma_buf_on_vulkan)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  expect_nv12_resize_reads_dma_buf(true);
}

TEST(vulkan_operators, resize_reads_an_nv12_dma_buf_on_opencl)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP() << "needs an OpenCL GPU";
  }
  expect_nv12_resize_reads_dma_buf(false);
}

TEST(vulkan_operators, colorconvert_reads_an_nv12_dma_buf_on_vulkan)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  expect_nv12_colorconvert_reads_dma_buf(true);
}

TEST(vulkan_operators, colorconvert_reads_an_nv12_dma_buf_on_opencl)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP() << "needs an OpenCL GPU";
  }
  expect_nv12_colorconvert_reads_dma_buf(false);
}

TEST(vulkan_operators, roicrop_reads_a_dma_buf_input_on_vulkan)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  expect_roicrop_reads_dma_buf(true);
}

TEST(vulkan_operators, roicrop_reads_a_dma_buf_input_on_opencl)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP() << "needs an OpenCL GPU";
  }
  expect_roicrop_reads_dma_buf(false);
}

TEST(vulkan_operators, facealign_reads_a_dma_buf_input_on_vulkan)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  expect_facealign_reads_dma_buf(true);
}

TEST(vulkan_operators, facealign_reads_a_dma_buf_input_on_opencl)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP() << "needs an OpenCL GPU";
  }
  expect_facealign_reads_dma_buf(false);
}

namespace
{
//  A second device standing in for a GPU decoder: it writes `pattern` over a
//  dma_buf, but only once release() is called, and attaches that pending write
//  to the dma_buf as its fence -- what an explicitly synchronised producer does
//  before handing a frame downstream. `ready` is false where this machine
//  cannot do that, and the test skips.
struct FencedProducer {
  FencedProducer(int dmabuf_fd, std::size_t size, uint32_t pattern)
  {
    VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
      return;
    }
    const char *extensions[] = { VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
      VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
      VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME };
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> physicals(count);
    vkEnumeratePhysicalDevices(instance, &count, physicals.data());
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    for (auto candidate : physicals) {
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(candidate, &props);
      if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
        continue;
      }
      uint32_t n = 0;
      vkEnumerateDeviceExtensionProperties(candidate, nullptr, &n, nullptr);
      std::vector<VkExtensionProperties> have(n);
      vkEnumerateDeviceExtensionProperties(candidate, nullptr, &n, have.data());
      const auto has = [&](const char *name) {
        return std::any_of(have.begin(), have.end(), [&](const VkExtensionProperties &e) {
          return strcmp(e.extensionName, name) == 0;
        });
      };
      if (std::all_of(std::begin(extensions), std::end(extensions), has)) {
        phys = candidate;
        break;
      }
    }
    if (phys == VK_NULL_HANDLE) {
      return;
    }
    uint32_t families = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &families, nullptr);
    std::vector<VkQueueFamilyProperties> family_props(families);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &families, family_props.data());
    uint32_t family = 0;
    while (family < families && !(family_props[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
      ++family;
    }
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 3;
    dci.ppEnabledExtensionNames = extensions;
    if (family == families || vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) {
      return;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, family, 0, &queue);
    auto get_memory_fd_properties = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
        vkGetDeviceProcAddr(device, "vkGetMemoryFdPropertiesKHR"));
    auto get_semaphore_fd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
        vkGetDeviceProcAddr(device, "vkGetSemaphoreFdKHR"));

    VkExternalMemoryBufferCreateInfo external{ VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO };
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bci.pNext = &external;
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    vkCreateBuffer(device, &bci, nullptr, &buffer);
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, buffer, &requirements);
    VkMemoryFdPropertiesKHR fd_props{ VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
    get_memory_fd_properties(device,
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dmabuf_fd, &fd_props);
    const uint32_t types = requirements.memoryTypeBits & fd_props.memoryTypeBits;
    VkImportMemoryFdInfoKHR import{ VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR };
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    import.fd = fcntl(dmabuf_fd, F_DUPFD_CLOEXEC, 0);
    VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    mai.pNext = &import;
    mai.allocationSize = requirements.size;
    mai.memoryTypeIndex = types ? __builtin_ctz(types) : 0;
    if (!types || vkAllocateMemory(device, &mai, nullptr, &memory) != VK_SUCCESS) {
      close(import.fd);
      return;
    }
    vkBindBufferMemory(device, buffer, memory, 0);

    VkEventCreateInfo eci{ VK_STRUCTURE_TYPE_EVENT_CREATE_INFO };
    vkCreateEvent(device, &eci, nullptr, &event);
    VkCommandPoolCreateInfo pci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    pci.queueFamilyIndex = family;
    vkCreateCommandPool(device, &pci, nullptr, &pool);
    VkCommandBufferAllocateInfo cbai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cbai, &cmd);
    VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(cmd, &begin);
    vkCmdWaitEvents(cmd, 1, &event, VK_PIPELINE_STAGE_HOST_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, nullptr, 0, nullptr, 0, nullptr);
    vkCmdFillBuffer(cmd, buffer, 0, VK_WHOLE_SIZE, pattern);
    vkEndCommandBuffer(cmd);

    VkExportSemaphoreCreateInfo export_info{ VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO };
    export_info.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkSemaphoreCreateInfo sci{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    sci.pNext = &export_info;
    vkCreateSemaphore(device, &sci, nullptr, &semaphore);
    VkFenceCreateInfo fci{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    vkCreateFence(device, &fci, nullptr, &fence);
    VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &semaphore;
    if (vkQueueSubmit(queue, 1, &submit, fence) != VK_SUCCESS) {
      return;
    }
    submitted = true;

    VkSemaphoreGetFdInfoKHR get{ VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR };
    get.semaphore = semaphore;
    get.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    int sync_file = -1;
    if (get_semaphore_fd(device, &get, &sync_file) != VK_SUCCESS || sync_file < 0) {
      return;
    }
    //  Linux 6.0 uapi; older headers (Ubuntu 22.04's) lack it, and the test skips.
#ifdef DMA_BUF_IOCTL_IMPORT_SYNC_FILE
    dma_buf_import_sync_file attach{ DMA_BUF_SYNC_WRITE, sync_file };
    ready = ioctl(dmabuf_fd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &attach) == 0;
#endif
    close(sync_file);
  }

  //  Lets the write go ahead and waits for it to land.
  void release()
  {
    if (submitted) {
      vkSetEvent(device, event);
      vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
      submitted = false;
    }
  }

  ~FencedProducer()
  {
    release();
    if (device != VK_NULL_HANDLE) {
      vkDestroyFence(device, fence, nullptr);
      vkDestroySemaphore(device, semaphore, nullptr);
      vkDestroyCommandPool(device, pool, nullptr);
      vkDestroyEvent(device, event, nullptr);
      vkDestroyBuffer(device, buffer, nullptr);
      vkFreeMemory(device, memory, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (instance != VK_NULL_HANDLE) {
      vkDestroyInstance(instance, nullptr);
    }
  }
  FencedProducer(const FencedProducer &) = delete;
  FencedProducer &operator=(const FencedProducer &) = delete;

  bool ready = false;
  bool submitted = false;
  VkInstance instance = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkEvent event = VK_NULL_HANDLE;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkSemaphore semaphore = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
};

//  A frame whose producer has not finished writing it yet must be read only
//  once it has: the operator is handed the dma_buf while the producer is held
//  back, so reading early both returns before the release and sees the old
//  contents.
void
expect_transform_waits_for_the_producer(bool on_vulkan)
{
  constexpr int width = 256, height = 192, out_width = 128, out_height = 96;
  constexpr uint32_t pattern = 0x40806020;
  const std::unordered_map<std::string, std::string> options = {
    { "width", std::to_string(out_width) },
    { "height", std::to_string(out_height) },
  };
  const std::size_t bytes = std::size_t(width) * height * 4;
  DmaHeapBuffer in_dmabuf(bytes);
  if (!in_dmabuf.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  //  What an early read would see: a ramp, nothing like the producer's fill.
  auto rgb = ramp_rgb(width, height);
  in_dmabuf.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
  for (std::size_t i = 0; i < std::size_t(width) * height; ++i) {
    std::copy_n(&rgb[i * 3], 3, &in_dmabuf.ptr[i * 4]);
    in_dmabuf.ptr[i * 4 + 3] = 255;
  }
  in_dmabuf.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
  std::vector<uint32_t> in_host(std::size_t(width) * height, pattern);

  const auto rgba = [](int w, int h, void *data, int fd) {
    return AxVideoInterface{ { w, h, w * 4, 0, AxVideoFormat::RGBA }, data,
      { static_cast<size_t>(w * 4) }, { 0 }, fd };
  };
  std::vector<uint8_t> from_host(std::size_t(out_width) * out_height * 4, 0);
  std::vector<uint8_t> from_dmabuf(from_host.size(), 0);
  Ax::MetaMap metadata;
  auto transform = load_transform_on("resize_cl", options, on_vulkan);
  if (!transform->query_supports(Ax::PluginFeature::dmabuf_buffers)) {
    GTEST_SKIP() << "this backend cannot import a dma_buf here";
  }
  auto host_out = rgba(out_width, out_height, from_host.data(), -1);
  auto dmabuf_out = rgba(out_width, out_height, from_dmabuf.data(), -1);
  transform->transform(rgba(width, height, in_host.data(), -1), host_out, 0, 1, metadata);

  FencedProducer producer(in_dmabuf.fd, bytes, pattern);
  if (!producer.ready) {
    GTEST_SKIP() << "no Vulkan device and kernel here can attach a pending write to a dma_buf";
  }
  auto done = std::async(std::launch::async, [&] {
    transform->transform(
        rgba(width, height, nullptr, in_dmabuf.fd), dmabuf_out, 0, 1, metadata);
  });
  const bool returned_early
      = done.wait_for(std::chrono::milliseconds(200)) == std::future_status::ready;
  producer.release();
  done.get();

  EXPECT_FALSE(returned_early) << "the operator returned before the frame's producer finished";
  EXPECT_EQ(from_host, from_dmabuf) << "the operator read the frame before it was written";
}

} // namespace

TEST(vulkan_operators, resize_waits_for_a_dma_buf_producer_on_vulkan)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  expect_transform_waits_for_the_producer(true);
}

TEST(vulkan_operators, resize_waits_for_a_dma_buf_producer_on_opencl)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP() << "needs an OpenCL GPU";
  }
  expect_transform_waits_for_the_producer(false);
}

namespace
{

//  The folded quantizing resize writes the model's input dma_buf in place, so
//  its border and stride have to land in the fd as they do in host memory.
void
expect_folded_resize_writes_dma_buf_as_host(bool on_vulkan)
{
  constexpr int width = 256, height = 192, out_w = 128, out_h = 96;
  constexpr int top = 2, bottom = 6, left = 4, right = 12;
  const std::unordered_map<std::string, std::string> options = {
    { "width", std::to_string(out_w) },
    { "height", std::to_string(out_h) },
    { "to_tensor", "1" },
    { "mean", "0.485,0.456,0.406" },
    { "std", "0.229,0.224,0.225" },
    { "quant_scale", "0.01863" },
    { "quant_zeropoint", "-14" },
    { "aipu_padding", "2,6,4,12" },
    { "aipu_fill", "242" },
  };
  const auto bytes = ramp_rgba(width, height);
  const std::vector<int> sizes{ 1, out_h + top + bottom, out_w + left + right, 4 };
  const std::size_t out_bytes = std::size_t(sizes[1]) * sizes[2] * sizes[3];
  DmaHeapBuffer out_dmabuf(out_bytes);
  if (!out_dmabuf.ptr) {
    GTEST_SKIP() << "cannot allocate from /dev/dma_heap/system";
  }
  Ax::MetaMap metadata;
  auto transform = load_transform_on("resize_cl", options, on_vulkan);
  if (!transform->query_supports(Ax::PluginFeature::dmabuf_buffers)) {
    GTEST_SKIP() << "this backend cannot import a dma_buf here";
  }
  auto in = rgba_frame(width, height);
  in.data = const_cast<uint8_t *>(bytes.data());

  std::vector<uint8_t> from_host(out_bytes, 0x55);
  AxTensorsInterface host_out{ { sizes, 1, from_host.data() } };
  transform->transform(in, host_out, 0, 1, metadata);

  out_dmabuf.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
  std::fill_n(out_dmabuf.ptr, out_bytes, uint8_t{ 0xAA });
  out_dmabuf.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
  AxTensorsInterface dmabuf_out{ { sizes, 1, nullptr, out_dmabuf.fd } };
  transform->transform(in, dmabuf_out, 0, 1, metadata);

  out_dmabuf.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
  const std::vector<uint8_t> from_dmabuf(out_dmabuf.ptr, out_dmabuf.ptr + out_bytes);
  out_dmabuf.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
  ASSERT_GT(distinct(from_host), 32u) << "the host-memory reference is almost constant";
  EXPECT_EQ(from_host[0], 242) << "the border is not the zero point's byte";
  EXPECT_EQ(from_host, from_dmabuf);
}

} // namespace

TEST(vulkan_operators, folded_resize_writes_a_dma_buf_output_on_vulkan)
{
  if (!ax_utils::vulkan_compute_can_import_dmabuf()) {
    GTEST_SKIP() << "no Vulkan device here imports a dma_buf";
  }
  expect_folded_resize_writes_dma_buf_as_host(true);
}

TEST(vulkan_operators, folded_resize_writes_a_dma_buf_output_on_opencl)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP() << "needs an OpenCL GPU";
  }
  expect_folded_resize_writes_dma_buf_as_host(false);
}

TEST(vulkan_operators, polar_agrees_with_opencl)
{
  if (skip_unless_both_backends()) {
    GTEST_SKIP() << "needs both an OpenCL GPU and Vulkan compute";
  }
  constexpr int width = 128, height = 128;
  const std::unordered_map<std::string, std::string> options = {
    { "center_x", "0.5" },
    { "center_y", "0.5" },
    { "inverse", "0" },
    { "linear_polar", "1" },
    { "rotate180", "0" },
    { "start_angle", std::to_string(M_PI / 2.0) },
    { "format", "rgb" },
  };

  auto in_buf = ramp_rgb(width, height);
  auto in = rgb_interface(width, height, in_buf);

  //  The operator chooses its own output size from the input.
  auto cl_xform = load_transform_on("polar_cl", options, false);
  auto vk_xform = load_transform_on("polar_cl", options, true);
  const auto chosen
      = std::get<AxVideoInterface>(cl_xform->set_output_interface(in)).info;

  std::vector<uint8_t> out_cl(
      static_cast<std::size_t>(chosen.width) * chosen.height * 3, 0);
  std::vector<uint8_t> out_vk(out_cl.size(), 0);
  auto cl_out = rgb_interface(chosen.width, chosen.height, out_cl);
  auto vk_out = rgb_interface(chosen.width, chosen.height, out_vk);
  Ax::MetaMap metadata;

  cl_xform->transform(in, cl_out, 0, 1, metadata);
  vk_xform->transform(in, vk_out, 0, 1, metadata);

  ASSERT_GT(distinct(out_cl), 32u) << "the OpenCL reference is almost constant";

  expect_same_frame(out_cl, out_vk);
}
