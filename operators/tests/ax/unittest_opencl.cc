// Copyright Axelera AI, 2025
#include "unittest_ax_common.h"

#include "AxOpenCl.hpp"

#include <vector>

static Ax::Logger defaultLogger(Ax::Severity::warning);

bool
has_opencl_platform()
{
  static bool has_opencl_platform = [] {
    cl_platform_id platformId;
    cl_uint numPlatforms;

    auto error = clGetPlatformIDs(1, &platformId, &numPlatforms);
    if (error == CL_SUCCESS) {
      cl_uint num_devices = 0;
      cl_device_id device_id;
      error = clGetDeviceIDs(platformId, CL_DEVICE_TYPE_GPU, 1, &device_id, &num_devices);
    }
    return error == CL_SUCCESS;
  }();
  return has_opencl_platform;
}

namespace opencl_tests
{


TEST(cl_details, build_details_has_correct_version)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP();
  }
  auto ctx = AxAllocationContextHandle(ax_create_allocation_context("auto", nullptr));
  EXPECT_EQ(ctx->version, AX_ALLOCATION_CONTEXT_VERSION);
}

TEST(cl_details, clone_context_copies_version)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP();
  }
  auto ctx = AxAllocationContextHandle(ax_create_allocation_context("auto", nullptr));
  ctx->version = 999;
  auto cloned_ctx = ax_utils::clone_context(ctx.get());
  EXPECT_EQ(cloned_ctx->version, 999);
}


TEST(cl_details, cl_program_fails_with_incorrect_version)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP();
  }
  auto ctx = AxAllocationContextHandle(ax_create_allocation_context("auto", nullptr));
  EXPECT_EQ(ctx->version, AX_ALLOCATION_CONTEXT_VERSION);
  ctx->version = 999; // Set to incorrect version

  EXPECT_THROW(ax_utils::CLProgram("", ctx.get(), defaultLogger), std::runtime_error);
}

TEST(cl_details, device_supports_dmabuf_import_false_without_extension)
{
  cl_platform_id platformId;
  cl_uint numPlatforms;
  if (clGetPlatformIDs(1, &platformId, &numPlatforms) != CL_SUCCESS) {
    GTEST_SKIP();
  }

  size_t extSize = 0;
  clGetPlatformInfo(platformId, CL_PLATFORM_EXTENSIONS, 0, nullptr, &extSize);
  std::vector<char> extensions(extSize);
  clGetPlatformInfo(platformId, CL_PLATFORM_EXTENSIONS, extSize, extensions.data(), nullptr);
  std::string platform_extensions(extensions.begin(), extensions.end());
  if (platform_extensions.find("cl_khr_external_memory") != std::string::npos) {
    GTEST_SKIP() << "the platform has cl_khr_external_memory, so its absence cannot be tested";
  }

  // Without cl_khr_external_memory, the function must return false without ever
  // querying `device`, so an invalid device_id here must not be dereferenced.
  EXPECT_FALSE(device_supports_dmabuf_import(platformId, nullptr));
}

static cl_device_type
device_type_of(cl_device_id device)
{
  cl_device_type device_type{};
  EXPECT_EQ(clGetDeviceInfo(device, CL_DEVICE_TYPE, sizeof(device_type), &device_type, nullptr),
      CL_SUCCESS);
  return device_type;
}

TEST(cl_details, auto_selects_a_gpu_device)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP();
  }
  // 'auto' takes the first usable GPU whatever its platform is called: a
  // CUDA-backed POCL still reports the name "Portable Computing Language".
  auto ctx = AxAllocationContextHandle(ax_create_allocation_context("auto", nullptr));
  ASSERT_NE(ctx, nullptr) << "'auto' found nothing while a GPU device exists";
  EXPECT_TRUE(device_type_of(ctx->device_id) & CL_DEVICE_TYPE_GPU);
}

TEST(cl_details, gpu_is_a_synonym_for_auto)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP();
  }
  auto by_auto = AxAllocationContextHandle(ax_create_allocation_context("auto", nullptr));
  auto by_gpu = AxAllocationContextHandle(ax_create_allocation_context("gpu", nullptr));
  ASSERT_NE(by_auto, nullptr);
  ASSERT_NE(by_gpu, nullptr) << "'gpu' must keep working as a synonym for 'auto'";
  EXPECT_EQ(by_gpu->device_id, by_auto->device_id);
}

TEST(cl_details, a_platform_name_selects_a_gpu_on_that_platform)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP();
  }
  // Name the platform that 'auto' settled on, in a different case, and require the
  // same device back: matching is a case-insensitive substring of the platform name.
  auto by_auto = AxAllocationContextHandle(ax_create_allocation_context("auto", nullptr));
  ASSERT_NE(by_auto, nullptr);
  cl_platform_id platform{};
  ASSERT_EQ(clGetDeviceInfo(by_auto->device_id, CL_DEVICE_PLATFORM,
                sizeof(platform), &platform, nullptr),
      CL_SUCCESS);
  char platform_name[256]{};
  ASSERT_EQ(clGetPlatformInfo(platform, CL_PLATFORM_NAME, sizeof(platform_name),
                platform_name, nullptr),
      CL_SUCCESS);
  std::string upper(platform_name);
  std::transform(upper.begin(), upper.end(), upper.begin(),
      [](unsigned char c) { return std::toupper(c); });

  auto by_name = AxAllocationContextHandle(
      ax_create_allocation_context(upper.c_str(), nullptr));
  ASSERT_NE(by_name, nullptr) << "platform '" << upper << "' did not match itself";
  EXPECT_EQ(by_name->device_id, by_auto->device_id);
}

TEST(cl_details, an_unmatched_platform_name_is_refused)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP();
  }
  // No platform can contain this, so selection must fail rather than fall back.
  auto ctx = AxAllocationContextHandle(
      ax_create_allocation_context("no-such-opencl-platform", nullptr));
  EXPECT_EQ(ctx, nullptr);
}

// What the ICD loader returns when no vendor driver is installed.
TEST(cl_details, no_installed_driver_is_named)
{
  EXPECT_EQ(ax_utils::cl_error_to_string(-1001), "No OpenCL driver installed");
}

TEST(cl_details, cpu_selects_a_cpu_device)
{
  cl_uint num_platforms{};
  if (clGetPlatformIDs(0, nullptr, &num_platforms) != CL_SUCCESS || num_platforms == 0) {
    GTEST_SKIP();
  }
  std::vector<cl_platform_id> platforms(num_platforms);
  ASSERT_EQ(clGetPlatformIDs(num_platforms, platforms.data(), nullptr), CL_SUCCESS);
  // Any platform will do; the CPU device need not be on the first one.
  bool have_cpu = false;
  for (cl_platform_id platform : platforms) {
    cl_device_id probe{};
    cl_uint count{};
    have_cpu = have_cpu
               || clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 1, &probe, &count) == CL_SUCCESS;
  }
  if (!have_cpu) {
    GTEST_SKIP() << "no OpenCL CPU device";
  }
  auto ctx = AxAllocationContextHandle(ax_create_allocation_context("cpu", nullptr));
  ASSERT_NE(ctx, nullptr) << "'cpu' found nothing while a CPU device exists";
  EXPECT_TRUE(device_type_of(ctx->device_id) & CL_DEVICE_TYPE_CPU);
}

//  The boundary was bisected over Intel compute-runtime releases with a
//  standalone import-and-dispatch repro: 26.09.37435.1 segfaults, 26.14.37833.4
//  and every release after it does not.
TEST(cl_details, dmabuf_import_is_refused_on_intel_drivers_that_crash)
{
  const std::string intel = "Intel(R) OpenCL Graphics";
  EXPECT_TRUE(dmabuf_import_crashes_driver(intel, "23.43.27642.40"));
  EXPECT_TRUE(dmabuf_import_crashes_driver(intel, "25.44.36015.8"));
  EXPECT_TRUE(dmabuf_import_crashes_driver(intel, "26.09.37435.1"));
  EXPECT_FALSE(dmabuf_import_crashes_driver(intel, "26.14.37833.4"));
  EXPECT_FALSE(dmabuf_import_crashes_driver(intel, "26.35.39758.10"));
  EXPECT_FALSE(dmabuf_import_crashes_driver(intel, "27.01.40000.1"));
  //  Only Intel's driver is known to crash, and a version this cannot read is
  //  not known to be one that does.
  EXPECT_FALSE(dmabuf_import_crashes_driver("ARM Platform", "23.43"));
  EXPECT_FALSE(dmabuf_import_crashes_driver(intel, "unknown"));
}

//  CL_DEVICE_HALF_FP_CONFIG is a bitfield, so emulation shows as one bit
//  among the others a device reports, not as the whole value.
TEST(cl_details, fp16_is_used_only_where_it_is_native)
{
  const std::string intel = "Intel(R) OpenCL Graphics";
  const cl_device_fp_config native = CL_FP_INF_NAN | CL_FP_ROUND_TO_NEAREST;
  EXPECT_TRUE(fp16_usable(native, intel));
  EXPECT_FALSE(fp16_usable(0, intel));
  EXPECT_FALSE(fp16_usable(CL_FP_SOFT_FLOAT, intel));
  EXPECT_FALSE(fp16_usable(native | CL_FP_SOFT_FLOAT, intel));
}

//  PoCL reports native fp16, as it does on the Jetson, but cannot link the
//  fp16 kernels' conversions from half to uchar and char.
TEST(cl_details, fp16_is_not_used_on_pocl)
{
  const cl_device_fp_config native = CL_FP_INF_NAN | CL_FP_ROUND_TO_NEAREST;
  EXPECT_FALSE(fp16_usable(native, "Portable Computing Language"));
}

//  The same rule, through the real device selection: a driver that crashes on
//  imported dma_bufs must not be left claiming it can import them.
TEST(cl_details, a_driver_that_crashes_on_dma_buf_does_not_claim_import)
{
  if (!has_opencl_platform()) {
    GTEST_SKIP();
  }
  auto ctx = AxAllocationContextHandle(ax_create_allocation_context("auto", nullptr));
  cl_platform_id platform{};
  char platform_name[256] = {};
  char driver_version[256] = {};
  clGetDeviceInfo(ctx->device_id, CL_DEVICE_PLATFORM, sizeof(platform), &platform, nullptr);
  clGetPlatformInfo(platform, CL_PLATFORM_NAME, sizeof(platform_name) - 1,
      platform_name, nullptr);
  clGetDeviceInfo(ctx->device_id, CL_DRIVER_VERSION, sizeof(driver_version) - 1,
      driver_version, nullptr);
  if (!dmabuf_import_crashes_driver(platform_name, driver_version)) {
    GTEST_SKIP() << platform_name << " " << driver_version << " is not a driver that crashes";
  }
  EXPECT_FALSE(can_import_dmabuf(ctx->extensions)) << platform_name << " " << driver_version;
}
} // namespace opencl_tests
