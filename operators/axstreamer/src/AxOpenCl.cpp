// Copyright Axelera AI, 2024
#include "AxOpenCl.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <functional>
#include <iostream>
#include <string_view>
#include <vector>
#include "AxClKernels.hpp"
#include "AxStreamerUtils.hpp"

namespace ax_utils
{

std::string_view build_options
    = "-cl-mad-enable -cl-no-signed-zeros -cl-denorms-are-zero -cl-fast-relaxed-math -cl-finite-math-only";

struct local_size {
  size_t width;
  size_t height;
};

struct opencl_error {
  cl_int code;
  std::string_view message;
};

constexpr std::array<opencl_error, 60> opencl_error_tab = { {
    { 0, "Success" },
    { -1, "Device not found" },
    { -2, "Device not available" },
    { -3, "Compiler not available" },
    { -4, "Memory object allocation failure" },
    { -5, "Out of resources" },
    { -6, "Out of host memory" },
    { -7, "Profiling information not available" },
    { -8, "Memory copy overlap" },
    { -9, "Image format mismatch" },
    { -10, "Image format not supported" },
    { -11, "Build program failure" },
    { -12, "Map failure" },
    { -13, "Misaligned sub buffer offset" },
    { -14, "Exec status error for events in wait list" },
    { -15, "Compile program failure" },
    { -16, "Linker not available" },
    { -17, "Link program failure" },
    { -18, "Device partition failed" },
    { -19, "Kernel arg info not available" },
    { -30, "Invalid value" },
    { -31, "Invalid device type" },
    { -32, "Invalid platform" },
    { -33, "Invalid device" },
    { -34, "Invalid context" },
    { -35, "Invalid queue properties" },
    { -36, "Invalid command queue" },
    { -37, "Invalid host pointer" },
    { -38, "Invalid memory object" },
    { -39, "Invalid image format descriptor" },
    { -40, "Invalid image size" },
    { -41, "Invalid sampler" },
    { -42, "Invalid binary" },
    { -43, "Invalid build options" },
    { -44, "Invalid program" },
    { -45, "Invalid program executable" },
    { -46, "Invalid kernel name" },
    { -47, "Invalid kernel definition" },
    { -48, "Invalid kernel" },
    { -49, "Invalid arg index" },
    { -50, "Invalid arg value" },
    { -51, "Invalid arg size" },
    { -52, "Invalid kernel args" },
    { -53, "Invalid work dimension" },
    { -54, "Invalid work group size" },
    { -55, "Invalid work item size" },
    { -56, "Invalid global offset" },
    { -57, "Invalid event wait list" },
    { -58, "Invalid event" },
    { -59, "Invalid operation" },
    { -60, "Invalid GL object" },
    { -61, "Invalid buffer size" },
    { -62, "Invalid mip level" },
    { -63, "Invalid global work size" },
    { -64, "Invalid property" },
    { -65, "Invalid image descriptor" },
    { -66, "Invalid compiler options" },
    { -67, "Invalid linker options" },
    { -68, "Invalid device partition count" },
    { -1001, "No OpenCL driver installed" },
} };

std::string
cl_error_to_string(cl_int code)
{
  auto e = std::find_if(opencl_error_tab.begin(), opencl_error_tab.end(),
      [code](const opencl_error &err) { return err.code == code; });
  if (e != opencl_error_tab.end()) {
    return std::string{ e->message };
  }
  return "Unknown OpenCL error";
}

local_size
determine_local_work_size(size_t max_work_size)
{
  //  Powers of two, because execute_kernel rounds the global size up with a
  //  mask, and a kernel's limit need not be one.
  size_t limit = 1;
  while (limit * 2 <= max_work_size)
    limit *= 2;
  auto width = limit;
  auto height = limit;
  while (width * height > max_work_size) {
    if (width > height)
      width /= 2;
    else
      height /= 2;
  }
  return { width, height };
}

std::mutex CLProgram::cl_mutex;

// A device is only usable if a context can be created on it; a platform can
// enumerate devices it cannot actually drive.
bool
device_is_functional(cl_device_id device)
{
  cl_int error{};
  cl_context test_context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &error);
  if (error != CL_SUCCESS) {
    return false;
  }
  clReleaseContext(test_context);
  return true;
}

std::string
to_lower(std::string value)
{
  std::transform(value.begin(), value.end(), value.begin(),
      [](unsigned char c) { return std::tolower(c); });
  return value;
}

std::string
get_platform_name(cl_platform_id platform)
{
  char name[256]{};
  clGetPlatformInfo(platform, CL_PLATFORM_NAME, sizeof(name), name, nullptr);
  return std::string(name);
}

std::string
get_device_name(cl_device_id device)
{
  char name[256]{};
  clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, nullptr);
  return std::string(name);
}

std::vector<cl_device_id>
get_devices(cl_platform_id platform, cl_device_type type)
{
  cl_uint num_devices{};
  if (clGetDeviceIDs(platform, type, 0, nullptr, &num_devices) != CL_SUCCESS
      || num_devices == 0) {
    return {};
  }
  std::vector<cl_device_id> devices(num_devices);
  if (clGetDeviceIDs(platform, type, num_devices, devices.data(), nullptr) != CL_SUCCESS) {
    return {};
  }
  return devices;
}

std::vector<cl_platform_id>
get_platform_ids(Ax::Logger &logger)
{
  cl_uint numPlatforms;
  auto error = clGetPlatformIDs(0, nullptr, &numPlatforms);
  if (error != CL_SUCCESS) {
    logger.throw_error("OpenCL not functional: Failed to get platform count! Error: "
                       + cl_error_to_string(error));
  }

  std::vector<cl_platform_id> platforms(numPlatforms);
  error = clGetPlatformIDs(numPlatforms, platforms.data(), nullptr);
  if (error != CL_SUCCESS) {
    logger.throw_error("OpenCL not functional: Failed to get platform IDs! Error: "
                       + cl_error_to_string(error));
  }
  return platforms;
}

struct selection {
  cl_platform_id platform{};
  cl_device_id device{};
};

std::string_view
device_type_name(cl_device_type type)
{
  if (type & CL_DEVICE_TYPE_GPU) {
    return "GPU";
  } else if (type & CL_DEVICE_TYPE_CPU) {
    return "CPU";
  } else if (type & CL_DEVICE_TYPE_ACCELERATOR) {
    return "ACCELERATOR";
  } else if (type & CL_DEVICE_TYPE_CUSTOM) {
    return "CUSTOM";
  }
  return "unknown";
}

// Every platform with its devices and their types, so a failure says why
// nothing was selected rather than only what was looked at.
std::string
describe_platforms(const std::vector<cl_platform_id> &platforms)
{
  std::vector<std::string> described;
  for (cl_platform_id platform : platforms) {
    std::vector<std::string> devices;
    for (cl_device_id device : get_devices(platform, CL_DEVICE_TYPE_ALL)) {
      cl_device_type type{};
      clGetDeviceInfo(device, CL_DEVICE_TYPE, sizeof(type), &type, nullptr);
      devices.push_back(get_device_name(device) + " ("
                        + std::string(device_type_name(type)) + ")");
    }
    described.push_back(get_platform_name(platform) + ": ["
                        + Ax::Internal::join(devices, ", ") + "]");
  }
  return "Available platforms: " + Ax::Internal::join(described, ", ") + ".";
}

// 'auto' (the default) and 'gpu' take the first usable GPU device; 'cpu' the
// first usable CPU device. Any other value names a platform: the first usable
// GPU device on any platform whose name contains it, ignoring case. A CPU
// device is only ever selected by an explicit 'cpu'. Platforms and devices are
// considered in the order the ICD loader reports them.
selection
select_device(Ax::Logger &logger, const std::vector<cl_platform_id> &platforms,
    const std::string &which_cl)
{
  const bool want_cpu = which_cl == "cpu";
  const bool by_name = !want_cpu && which_cl != "auto" && which_cl != "gpu";
  const cl_device_type wanted = want_cpu ? CL_DEVICE_TYPE_CPU : CL_DEVICE_TYPE_GPU;

  bool matched_a_platform = false;
  for (cl_platform_id platform : platforms) {
    auto name = get_platform_name(platform);
    if (by_name && to_lower(name).find(which_cl) == std::string::npos) {
      continue;
    }
    matched_a_platform = true;
    for (cl_device_id device : get_devices(platform, wanted)) {
      if (device_is_functional(device)) {
        logger(AX_INFO) << "Selected OpenCL device: " << get_device_name(device)
                        << " on platform " << name
                        << " (preference: " << which_cl << ")" << std::endl;
        return { platform, device };
      }
    }
  }

  auto available = describe_platforms(platforms);
  if (by_name && !matched_a_platform) {
    logger.throw_error("No OpenCL platform name contains '" + which_cl + "'. " + available);
  }
  if (by_name) {
    logger.throw_error("No usable OpenCL GPU device on any platform matching '"
                       + which_cl + "'. " + available);
  }
  logger.throw_error(std::string("No usable OpenCL ") + (want_cpu ? "CPU" : "GPU")
                     + " device found. " + available);
  return {};
}

opencl_details
build_cl_details(Ax::Logger &logger, const char *cl_choice, void *display)
{
  opencl_details details{};
  details.version = AX_ALLOCATION_CONTEXT_VERSION;

  std::string which_cl = cl_choice ? cl_choice : "";
  std::transform(which_cl.begin(), which_cl.end(), which_cl.begin(),
      [](unsigned char c) { return std::tolower(c); });

  try {

    // Get all available platforms
    std::vector<cl_platform_id> platforms = get_platform_ids(logger);
    if (platforms.empty()) {
      logger.throw_error("OpenCL not functional: No platforms found!");
    }

    auto selected = select_device(logger, platforms, which_cl.empty() ? "auto" : which_cl);
    cl_platform_id selected_platform = selected.platform;
    details.device_id = selected.device;

    details.extensions = init_extensions(selected_platform, display);

    cl_int error{};
    if (!details.extensions.hasKhrDmaBufImport
        && device_supports_dmabuf_import(selected_platform, details.device_id)) {
      details.extensions.hasKhrDmaBufImport = true;
    }
    if (details.extensions.hasKhrDmaBufImport) {
      char platform_name[256] = {};
      char driver_version[256] = {};
      clGetPlatformInfo(selected_platform, CL_PLATFORM_NAME,
          sizeof(platform_name) - 1, platform_name, nullptr);
      clGetDeviceInfo(details.device_id, CL_DRIVER_VERSION,
          sizeof(driver_version) - 1, driver_version, nullptr);
      if (dmabuf_import_crashes_driver(platform_name, driver_version)) {
        details.extensions.hasKhrDmaBufImport = false;
        logger(AX_WARN) << "OpenCL driver " << driver_version
                        << " crashes on imported dma_bufs, so frames stay in host memory; "
                           "Intel compute-runtime 26.14 or newer fixes this"
                        << std::endl;
      }
    }
    details.context
        = create_context(selected_platform, details.device_id, details.extensions);
    cl_command_queue_properties cq_props{};
    clGetDeviceInfo(details.device_id, CL_DEVICE_QUEUE_PROPERTIES,
        sizeof(cq_props), &cq_props, NULL);
    cl_queue_properties ooo_enable = (cq_props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE) ?
                                         CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE :
                                         0;
    cl_queue_properties props[] = { CL_QUEUE_PROPERTIES, ooo_enable, 0 };
    details.commands = clCreateCommandQueueWithProperties(details.context,
        details.device_id, ooo_enable ? props : nullptr, &error);
    if (error != CL_SUCCESS) {
      clReleaseContext(details.context);
      logger.throw_error("OpenCL not functional: Failed to create OpenCL command queue, error: "
                         + cl_error_to_string(error));
    }
    details.map_commands = clCreateCommandQueueWithProperties(
        details.context, details.device_id, nullptr, &error);
    if (error != CL_SUCCESS) {
      clReleaseContext(details.context);
      logger.throw_error("OpenCL not functional: Failed to create OpenCL command queue, error: "
                         + cl_error_to_string(error));
    }
    cl_bool unified{};
    clGetDeviceInfo(details.device_id, CL_DEVICE_HOST_UNIFIED_MEMORY,
        sizeof(unified), &unified, NULL);
    details.extensions.unified_memory = unified;

    cl_device_fp_config half_fp_config{};
    clGetDeviceInfo(details.device_id, CL_DEVICE_HALF_FP_CONFIG,
        sizeof(half_fp_config), &half_fp_config, nullptr);
    // Only enable fp16 for native hardware support; exclude software-only emulation.
    char platform_name[256] = {};
    clGetPlatformInfo(selected_platform, CL_PLATFORM_NAME,
        sizeof(platform_name) - 1, platform_name, nullptr);
    details.extensions.has_fp16 = fp16_usable(half_fp_config, platform_name);

  } catch (std::exception &e) {
    logger(AX_ERROR) << "OpenCL initialization failed: " << e.what() << std::endl;
    details.device_id = nullptr;
    details.context = nullptr;
    details.commands = nullptr;
    details.map_commands = nullptr;
    details.exception = std::current_exception();
  }
  return details;
}


AxAllocationContextHandle
clone_context(AxAllocationContext *context)
{
  return context ? AxAllocationContextHandle(new AxAllocationContext{ *context }) :
                   AxAllocationContextHandle();
}

opencl_details
copy_context_and_retain(opencl_details *context)
{
  opencl_details details(*context);

  // Retain the context and command queue to avoid premature release
  if (details.context)
    clRetainContext(details.context);
  if (details.commands)
    clRetainCommandQueue(details.commands);
  if (details.map_commands)
    clRetainCommandQueue(details.map_commands);
  return details;
}

CLProgram::CLProgram(const std::string &source, opencl_details *context, Ax::Logger &log)
    : logger(log),
      cl_details(context ? copy_context_and_retain(context) :
                           build_cl_details(logger, nullptr, nullptr))
{
  if (cl_details.version != AX_ALLOCATION_CONTEXT_VERSION) {
    throw std::runtime_error(
        "Incompatible AxAllocationContext version, expected "
        + std::to_string(AX_ALLOCATION_CONTEXT_VERSION) + ", got "
        + std::to_string(cl_details.version)
        + "\nThis is probably due to an incompatible axstreamer and gstaxstreamer version.");
  }
  if (!cl_details.context) {
    std::rethrow_exception(cl_details.exception);
  }
  if (!source.empty()) {
    build_kernel_from_source(source, "");
  }
}

//  Writes the generated kernel source to $AX_CL_DUMP_KERNELS when that names a
//  directory, so the codegen's actual output can be read or fed to another
//  compiler. Named by source hash because the
//  same kernel is rebuilt every run and kernel_name is empty for the
//  whole-program build, so neither makes a stable filename.
static void
dump_kernel_source(const std::string &source)
{
  const auto dir = Ax::get_env("AX_CL_DUMP_KERNELS", "");
  if (dir.empty()) {
    return;
  }
  const auto hash = std::hash<std::string>{}(source);
  std::ofstream(dir + "/cl_" + std::to_string(hash) + ".cl") << source;
}

CLProgram::ax_kernel
CLProgram::build_kernel_from_source(const std::string &source, const std::string &kernel_name)
{
  dump_kernel_source(source);
  const char *sources[] = { source.c_str() };
  cl_int error = CL_SUCCESS;
  {
    std::lock_guard<std::mutex> lock(cl_mutex);
    //  We need to lock here as clCreateProgramWithSource and
    //  clBuildProgram are not thread safe on some platforms
    //  (e.g. Intel)
    //  See https://community.intel.com/t5/Intel-Graphics-Technology/Thread-safety-of-clCreateProgramWithSource/m-p/1247554
    program = clCreateProgramWithSource(cl_details.context, 1, sources, NULL, &error);
    error = error == CL_SUCCESS ? clBuildProgram(program, 0, NULL,
                                      ax_utils::build_options.data(), NULL, NULL) :
                                  error;
  }
  if (error != CL_SUCCESS) {
    size_t param_value_size_ret;
    clGetProgramBuildInfo(program, cl_details.device_id, CL_PROGRAM_BUILD_LOG,
        0, NULL, &param_value_size_ret);
    std::vector<char> build_log(param_value_size_ret + 1);
    clGetProgramBuildInfo(program, cl_details.device_id, CL_PROGRAM_BUILD_LOG,
        param_value_size_ret, build_log.data(), NULL);
    std::cerr << "Build log:\n" << build_log.data() << std::endl;
    throw std::runtime_error("Failed to create OpenCL program");
  }
  return kernel_name.empty() ? ax_kernel{ nullptr } : get_kernel(kernel_name);
}

CLProgram::ax_kernel
CLProgram::get_kernel(const std::string &kernel_name) const
{
  int error = CL_SUCCESS;
  auto kernel = clCreateKernel(program, kernel_name.c_str(), &error);
  if (error != CL_SUCCESS) {
    throw std::runtime_error("Failed to create OpenCL kernel " + kernel_name
                             + ", error: " + cl_error_to_string(error));
  }
  return ax_kernel{ kernel };
}

std::vector<CLProgram::ax_buffer>
CLProgram::create_buffers(int elem_size, int num_elems, int flags,
    const buffer_initializer &ptr, int num_planes) const
{
  cl_int error = CL_SUCCESS;
  if (auto *p = std::get_if<opencl_buffer *>(&ptr); p && *p) {
    auto *p1 = *p;
    //  An operator upstream may have run on Vulkan, which OpenCL cannot wait for.
    p1->vk_pending.finish();
    if (p1->event && p1->mapped) {
      //  If we get here then upstream has begun mappinng the buffer, so we
      //  need to wait for that to complete and then unamp
      clEnqueueUnmapMemObject(
          cl_details.commands, p1->buffer, p1->mapped, 1, &*p1->event, NULL);
      p1->event.reset();
      p1->mapped = nullptr;
    }
  } else if (auto *p = std::get_if<opencl_planes *>(&ptr); p && *p) {
    for (auto *plane : (*p)->planes) {
      plane->vk_pending.finish();
    }
    //  For multi-plane input, flush any pending map on the Y plane
    auto *y = (*p)->planes.empty() ? nullptr : (*p)->planes[0];
    if (y && y->event && y->mapped) {
      clEnqueueUnmapMemObject(cl_details.commands, y->buffer, y->mapped, 1, &*y->event, NULL);
      y->event.reset();
      y->mapped = nullptr;
    }
  }
  auto buffers = create_optimal_buffer(cl_details.context, cl_details.extensions,
      elem_size, num_elems, flags, ptr, num_planes, error);
  auto wrapped_buffers = std::vector<ax_buffer>{};
  std::transform(buffers.begin(), buffers.end(), std::back_inserter(wrapped_buffers),
      [this](cl_mem buffer) { return ax_buffer{ buffer }; });
  return wrapped_buffers;
}

CLProgram::ax_buffer
CLProgram::create_buffer(int elem_size, int num_elems, int flags,
    const buffer_initializer &ptr, int num_planes) const
{
  auto buffers = create_buffers(elem_size, num_elems, flags, ptr, num_planes);
  auto buffer = buffers.empty() ? ax_buffer{ nullptr } : std::move(buffers[0]);
  return buffer;
}

CLProgram::ax_buffer
CLProgram::create_buffer(const buffer_details &details, int flags)
{
  return create_buffer(1, ax_utils::determine_buffer_size(details), flags,
      details.data, details.offsets.size());
}

CLProgram::flush_details
CLProgram::flush_output_buffer_async(const ax_buffer &out, int size, ax_event ev)
{
  int ret = CL_SUCCESS;
  auto event = *ev;
  auto num_events = event ? 1 : 0;
  auto new_event = ax_event{ nullptr };
  auto mapped = clEnqueueMapBuffer(cl_details.commands, *out, CL_FALSE,
      CL_MAP_READ, 0, size, num_events, &event, &*new_event, &ret);
  return { ret, std::move(new_event), mapped };
}

int
CLProgram::unmap_buffer(ax_event event, const ax_buffer &out, void *mapped)
{
  auto num_events = event ? 1 : 0;
  cl_event *events = event ? &*event : nullptr;
  cl_event unmapped{};
  auto ret = clEnqueueUnmapMemObject(
      cl_details.commands, *out, mapped, num_events, events, &unmapped);
  if (ret != CL_SUCCESS) {
    throw std::runtime_error(
        "Failed to unmap output buffer, error: " + cl_error_to_string(ret));
  }
  //  The caller frees the mapped memory once this returns, but a pending unmap
  //  keeps the buffer alive over it, and PoCL's CUDA backend keeps it
  //  registered too, so the next allocation there imports the wrong range.
  clWaitForEvents(1, &unmapped);
  clReleaseEvent(unmapped);
  return ret;
}

CLProgram::flush_details
CLProgram::start_flush_output_buffer(const ax_buffer &out, int size, ax_event ev)
{
  auto details = flush_output_buffer_async(out, size, std::move(ev));
  if (details.result != CL_SUCCESS) {
    throw std::runtime_error("Failed to map output buffer, error: "
                             + cl_error_to_string(details.result));
  }
  return details;
}

int
CLProgram::acquireva(std::span<cl_mem> input_buffers)
{
  return acquire_va(cl_details.commands, cl_details.extensions, input_buffers);
}

int
CLProgram::releaseva(std::span<cl_mem> input_buffers)
{
  return release_va(cl_details.commands, cl_details.extensions, input_buffers);
}

static CLProgram::ax_event
enqueue_dmabuf_khr_op(cl_command_queue commands, clEnqueueAcquireExternalMemObjectsKHR_fn fn,
    std::span<cl_mem> buffers, CLProgram::ax_event wait_event)
{
  if (!fn || buffers.empty())
    return wait_event;
  auto result = CLProgram::ax_event{ nullptr };
  auto num_waits = cl_uint(wait_event ? 1 : 0);
  auto *wait = wait_event ? &*wait_event : nullptr;
  if (auto err = fn(commands, buffers.size(), buffers.data(), num_waits, wait, &*result);
      err != CL_SUCCESS) {
    throw std::runtime_error("clEnqueueExternalMemObjectsKHR failed: "
                             + ax_utils::cl_error_to_string(err));
  }
  return result;
}

CLProgram::ax_event
CLProgram::acquire_dmabuf_khr(std::span<cl_mem> buffers, ax_event wait_event)
{
  return enqueue_dmabuf_khr_op(cl_details.commands,
      cl_details.extensions.clEnqueueAcquireExternalMemObjectsKHR, buffers,
      std::move(wait_event));
}

CLProgram::ax_event
CLProgram::release_dmabuf_khr(std::span<cl_mem> buffers, ax_event wait_event)
{
  return enqueue_dmabuf_khr_op(cl_details.commands,
      cl_details.extensions.clEnqueueReleaseExternalMemObjectsKHR, buffers,
      std::move(wait_event));
}


CLProgram::ax_event
CLProgram::execute_kernel(cl_kernel kernel, int num_dims,
    size_t global_work_size[3], ax_event wait_event)
{
  //  The kernel's own limit, not CL_DEVICE_MAX_WORK_GROUP_SIZE: registers and
  //  local memory can hold a compiled kernel below the device maximum.
  size_t max_work_group_size = 0;
  auto query = clGetKernelWorkGroupInfo(kernel, cl_details.device_id, CL_KERNEL_WORK_GROUP_SIZE,
      sizeof max_work_group_size, &max_work_group_size, nullptr);
  if (query != CL_SUCCESS) {
    throw std::runtime_error("Failed to query kernel work group size, error: "
                             + cl_error_to_string(query));
  }
  auto local_size = determine_local_work_size(max_work_group_size);
  size_t local[3] = { local_size.width, local_size.height, 1 };
  size_t global[3] = { 0 };
  global[0] = (global_work_size[0] + local[0] - 1) & ~(local[0] - 1);
  global[1] = (global_work_size[1] + local[1] - 1) & ~(local[1] - 1);
  global[2] = global_work_size[2];
  auto event = ax_event{ nullptr };
  auto num_wait_events = wait_event ? 1 : 0;
  cl_event *wait_events = wait_event ? &*wait_event : nullptr;
  auto result = clEnqueueNDRangeKernel(cl_details.commands, kernel, num_dims,
      NULL, global, local, num_wait_events, wait_events, &*event);
  if (result != CL_SUCCESS) {
    throw std::runtime_error(
        "Failed to execute kernel, error: " + cl_error_to_string(result));
  }
  return event;
}

CLProgram::~CLProgram()
{
  if (program)
    clReleaseProgram(program);
  if (cl_details.commands)
    clReleaseCommandQueue(cl_details.commands);
  if (cl_details.map_commands)
    clReleaseCommandQueue(cl_details.map_commands);
  if (cl_details.context)
    clReleaseContext(cl_details.context);
}

std::string
get_kernel_utils(int rotate_type, bool use_fp16)
{
  return ax_cl_kernels::kernel_utils(use_fp16);
}

// Returns a float16 encoding a 3x4 matrix for coordinate transformation.
// Follows the same convention as perspective_transform(): pixel centres are at
// (col+0.5, row+0.5), so the matrix is applied to (col+0.5, row+0.5, 1, 0).
//   s[0..3]  = row0: corrected.x = s0*(col+0.5) + s1*(row+0.5) + s2
//   s[4..7]  = row1: corrected.y = s4*(col+0.5) + s5*(row+0.5) + s6
//   s[8..11] = row2: denom       = s8*(col+0.5) + s9*(row+0.5) + sa (1.0 for
//   affine) s[12..15] = unused zeros
// Translation terms use full width/height so that pixel (W-1-col)'s centre
// maps correctly: -1*(col+0.5) + W = W-col-0.5 = (W-1-col)+0.5.
cl_float16
get_transform_matrix(int rotate_type, int width, int height)
{
  const float w = (float) width, h = (float) height;
  // clang-format off
  switch (rotate_type) {
    case 1: return (cl_float16){ 0,  1, 0, 0, -1,  0, w, 0,  0, 0, 1, 0,  0, 0, 0, 0 }; // clockwise
    case 2: return (cl_float16){-1,  0, w, 0,  0, -1, h, 0,  0, 0, 1, 0,  0, 0, 0, 0 }; // rotate180
    case 3: return (cl_float16){ 0, -1, h, 0,  1,  0, 0, 0,  0, 0, 1, 0,  0, 0, 0, 0 }; // counter_clockwise
    case 4: return (cl_float16){-1,  0, w, 0,  0,  1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 0 }; // horizontal
    case 5: return (cl_float16){ 1,  0, 0, 0,  0, -1, h, 0,  0, 0, 1, 0,  0, 0, 0, 0 }; // vertical
    case 6: return (cl_float16){ 0,  1, 0, 0,  1,  0, 0, 0,  0, 0, 1, 0,  0, 0, 0, 0 }; // uld
    case 7: return (cl_float16){ 0, -1, h, 0, -1,  0, w, 0,  0, 0, 1, 0,  0, 0, 0, 0 }; // urd
    default: return (cl_float16){ 1,  0, 0, 0,  0,  1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 0 }; // none
  }
  // clang-format on
}

CLProgram::flush_details
exec_kernel(CLProgram &program, cl_kernel k, const buffer_details &in,
    const buffer_details &out, CLProgram::ax_buffer &inbuf,
    CLProgram::ax_buffer &outbuf, bool start_flush)
{
  auto event = CLProgram::ax_event{ nullptr };
  if (auto *p = std::get_if<opencl_buffer *>(&in.data); p && *p) {
    auto *p1 = *p;
    if (p1->event && !p1->mapped) {
      //  This event synchronizes the kernel with the upstream kernel
      event = std::move(p1->event);
    }
  } else if (auto *p = std::get_if<opencl_planes *>(&in.data); p && *p) {
    //  For multi-plane input, synchronize on the Y plane's upstream event
    auto *y = (*p)->planes.empty() ? nullptr : (*p)->planes[0];
    if (y && y->event && !y->mapped) {
      event = std::move(y->event);
    }
  }

  //  KHR-imported DMA-bufs require explicit acquire/release around kernel use;
  //  ARM-imported ones handle synchronisation internally.
  cl_mem khr_bufs[2] = {};
  size_t khr_count = 0;
  if (program.uses_khr_dmabuf_import()) {
    if (ax_utils::is_dmabuf(in))
      khr_bufs[khr_count++] = *inbuf;
    if (ax_utils::is_dmabuf(out))
      khr_bufs[khr_count++] = *outbuf;
  }

  event = program.acquire_dmabuf_khr({ khr_bufs, khr_count }, std::move(event));

  size_t global_work_size[3] = { 1, 1, 1 };
  global_work_size[0] = out.width;
  global_work_size[1] = out.height;
  auto ev = program.execute_kernel(k, 2, global_work_size, std::move(event));

  ev = program.release_dmabuf_khr({ khr_bufs, khr_count }, std::move(ev));

  //  If the output is a dmabuf the downstream takes the fd directly — no
  //  mapping to host memory is needed or appropriate.
  if (start_flush && !ax_utils::is_dmabuf(out)) {
    return program.start_flush_output_buffer(
        outbuf, out.stride * out.height, std::move(ev));
  }
  return { CL_SUCCESS, std::move(ev), nullptr };
}

int
run_kernel(CLProgram &program, cl_kernel k, const buffer_details &in,
    const buffer_details &out, CLProgram::ax_buffer &inbuf,
    CLProgram::ax_buffer &outbuf, bool start_flush)
{
  auto details = exec_kernel(program, k, in, out, inbuf, outbuf, start_flush);
  if (details.event) {
    // The downstream does not support OpenCL buffers so the buffer has begun
    //  mapping to system memory. The event will be signalled when complete.
    //  Store this away so that when the buffer is mapped we just wait on the
    //  event.
    if (auto *p = std::get_if<opencl_buffer *>(&out.data)) {
      (*p)->event = std::move(details.event);
      (*p)->mapped = details.mapped;
    } else if (ax_utils::is_dmabuf(out)) {
      clWaitForEvents(1, &*details.event);
      details.event.reset();
    } else {
      // Non-dmabuf, non-opencl_buffer output: wait for the host-mapped buffer.
      clWaitForEvents(1, &*details.event);
      if (details.mapped) {
        program.unmap_buffer(CLProgram::ax_event{ {} }, outbuf, details.mapped);
      }
      details.event.reset();
    }
  }
  return 0;
}

void
dispatch_vulkan(VkProgram &program, VkProgram::Kernel &kernel, int global_x,
    int global_y, const buffer_details &in, const buffer_details &out)
{
  //  Unlike OpenCL's in-order queue, separate Vulkan submissions are not
  //  ordered, so each buffer this touches carries the dispatch until its next
  //  reader or writer, here or upstream, finishes it.
  std::vector<opencl_buffer *> ins;
  if (auto *p = std::get_if<opencl_buffer *>(&in.data); p && *p) {
    ins.push_back(*p);
  } else if (auto *p = std::get_if<opencl_planes *>(&in.data); p && *p) {
    ins = (*p)->planes;
  }
  auto *const *outp = std::get_if<opencl_buffer *>(&out.data);
  auto *ocl_out = outp ? *outp : nullptr;
  for (auto *buffer : ins) {
    buffer->vk_pending.finish();
  }
  if (ocl_out) {
    ocl_out->vk_pending.finish();
  }
  auto dispatch = program.dispatch_async(kernel, global_x, global_y);
  for (auto *buffer : ins) {
    buffer->vk_pending.add(dispatch);
  }
  if (ocl_out) {
    ocl_out->vk_pending.add(std::move(dispatch));
  } else {
    VkPendingList now;
    now.add(std::move(dispatch));
    now.finish();
  }
}


bool
is_rgb(AxVideoFormat format)
{
  return format == AxVideoFormat::RGB || format == AxVideoFormat::RGBA;
}

bool
is_rgb_or_gray(AxVideoFormat format)
{
  return is_rgb(format) || format == AxVideoFormat::GRAY8;
}

bool
is_bgr(AxVideoFormat format)
{
  return format == AxVideoFormat::BGR || format == AxVideoFormat::BGRA;
}

bool
output_needs_swizzle(AxVideoFormat in_format, AxVideoFormat out_format)
{
  return is_bgr(in_format) != is_bgr(out_format);
}

// GStreamer Numeric Enum Layouts
typedef enum {
  GST_RANGE_UNKNOWN = 0,
  GST_RANGE_LIMITED = 1,
  GST_RANGE_FULL = 2
} GstRange;
typedef enum {
  GST_MATRIX_UNKNOWN = 0,
  GST_MATRIX_RGB = 1,
  GST_MATRIX_FCC = 2,
  GST_MATRIX_BT601 = 3,
  GST_MATRIX_BT709 = 4,
  GST_MATRIX_SMPTE240M = 5,
  GST_MATRIX_BT2020 = 6
} GstMatrix;

struct luma_weights {
  float Kr;
  float Kb;
};

luma_weights
get_luma_weights(int matrix_idx)
{
  switch (matrix_idx) {
    case GST_MATRIX_FCC:
    case GST_MATRIX_BT601:
      return { 0.2990f, 0.1140f };
    case GST_MATRIX_BT709:
      return { 0.2126f, 0.0722f };
    case GST_MATRIX_SMPTE240M:
      return { 0.2120f, 0.0870f };
    case GST_MATRIX_BT2020:
      return { 0.2627f, 0.0593f };
    default:
      return { 0.2990f, 0.1140f };
  }
}


cl_float16
get_yuv_to_rgb_matrix(int range_idx, int matrix_idx)
{
  float y_scale, cb_cr_scale, y_offset, c_offset;
  if (range_idx == GST_RANGE_FULL) {
    y_scale = 1.0f;
    cb_cr_scale = 1.0f;
    y_offset = 0.0f;
    c_offset = (matrix_idx == GST_MATRIX_RGB) ? 0.0f : 128.0f;
  } else {
    y_scale = 255.0f / (235.0f - 16.0f);
    cb_cr_scale = 255.0f / (240.0f - 16.0f);
    y_offset = 16.0f;
    c_offset = 128.0f;
  }

  if (matrix_idx == GST_MATRIX_RGB) {
    // clang-format off
    return { { y_scale, 0.0f, 0.0f, 0.0f,
             0.0f, y_scale, 0.0f, 0.0f,
             0.0f, 0.0f, y_scale, 0.0f,
             -y_scale * y_offset, -y_scale * y_offset, -y_scale * y_offset, 1.0f } };
    // clang-format on
  }

  auto [Kr, Kb] = get_luma_weights(matrix_idx);
  float Kg = 1.0f - Kr - Kb;
  float r_cr = 2.0f * (1.0f - Kr);
  float b_cb = 2.0f * (1.0f - Kb);
  float g_cb = (2.0f * Kb * (1.0f - Kb)) / Kg;
  float g_cr = (2.0f * Kr * (1.0f - Kr)) / Kg;

  //            R               G                    B               offset
  cl_float16 m{};
  m.s[0] = y_scale;
  m.s[1] = y_scale;
  m.s[2] = y_scale;
  m.s[5] = -cb_cr_scale * g_cb;
  m.s[6] = cb_cr_scale * b_cb;
  m.s[8] = cb_cr_scale * r_cr;
  m.s[9] = -cb_cr_scale * g_cr;
  m.s[12] = (-y_scale * y_offset) - (m.s[8] * c_offset);
  m.s[13] = (-y_scale * y_offset) - (m.s[5] * c_offset) - (m.s[9] * c_offset);
  m.s[14] = (-y_scale * y_offset) - (m.s[6] * c_offset);
  m.s[15] = 1.0f;
  return m;
}

cl_float16
get_yuv_to_gray_matrix(int range_idx, int matrix_idx)
{
  cl_float16 m{};
  if (matrix_idx == GST_MATRIX_RGB) {
    constexpr float Kr = 0.2990f, Kg = 0.5870f, Kb = 0.1140f;
    // clang-format off
    m.s[0] = m.s[1] = m.s[2] = Kr;
    m.s[4] = m.s[5] = m.s[6] = Kg;
    m.s[8] = m.s[9] = m.s[10] = Kb;
    m.s[15] = 1.0f;
    // clang-format on
    return m;
  }
  float y_scale = (range_idx == GST_RANGE_FULL) ? 1.0f : 255.0f / (235.0f - 16.0f);
  float y_offset = (range_idx == GST_RANGE_FULL) ? 0.0f : 16.0f;
  float bias = -y_scale * y_offset;
  // clang-format off
  m.s[0] = m.s[5] = m.s[10] = y_scale;
  m.s[12] = m.s[13] = m.s[14] = bias;
  m.s[15] = 1.0f;
  // clang-format on
  return m;
}

cl_float16
get_color_conversion_matrix(AxVideoFormat in_format, AxVideoFormat out_format)
{
  int range_idx = GST_RANGE_UNKNOWN;
  int color_matrix_idx = GST_MATRIX_UNKNOWN;
  // RGB-type inputs are always full-range; colour matrix/range from the stream are irrelevant.
  if (is_rgb(in_format) || is_bgr(in_format) || in_format == AxVideoFormat::GRAY8) {
    range_idx = GST_RANGE_FULL;
    color_matrix_idx = GST_MATRIX_RGB;
  } else {
    // YUV inputs: treat unknown (0) as the default limited/BT.601 behaviour.
    if (range_idx == GST_RANGE_UNKNOWN)
      range_idx = GST_RANGE_LIMITED;
    if (color_matrix_idx == GST_MATRIX_UNKNOWN)
      color_matrix_idx = GST_MATRIX_BT601;
  }
  if (in_format == AxVideoFormat::GRAY8 && out_format == AxVideoFormat::GRAY8) {
    return get_yuv_to_rgb_matrix(GST_RANGE_FULL, GST_MATRIX_RGB);
  }
  if (out_format == AxVideoFormat::GRAY8) {
    auto result = get_yuv_to_gray_matrix(range_idx, color_matrix_idx);
    if (is_bgr(in_format)) {
      std::swap(result.s[0], result.s[8]);
      std::swap(result.s[1], result.s[9]);
      std::swap(result.s[2], result.s[10]);
      std::swap(result.s[3], result.s[11]);
    }
    return result;
  }
  auto result = get_yuv_to_rgb_matrix(range_idx, color_matrix_idx);
  if (output_needs_swizzle(in_format, out_format)) {
    std::swap(result.s[0], result.s[2]);
    std::swap(result.s[4], result.s[6]);
    std::swap(result.s[8], result.s[10]);
    std::swap(result.s[12], result.s[14]);
  }
  return result;
}

cl_float16
get_color_conversion_matrix_with_norm(AxVideoFormat in_format, AxVideoFormat out_format,
    const std::vector<float> &mul, const std::vector<float> &add)
{
  auto M = get_color_conversion_matrix(in_format, out_format);
  // Fuse per-channel affine norm (out_i = color_i * mul_i + add_i) into the
  // matrix. Rows 0-2 are input channel weights; row 3 is the bias vector.
  for (int i = 0; i < 4; ++i) {
    float m = mul[i];
    float a = add[i];
    M.s[0 * 4 + i] *= m;
    M.s[1 * 4 + i] *= m;
    M.s[2 * 4 + i] *= m;
    M.s[3 * 4 + i] = M.s[3 * 4 + i] * m + a;
  }
  return M;
}

cl_int4
build_strides(const buffer_details &in, const buffer_details &out)
{
  if (in.format == AxVideoFormat::NV12 || in.format == AxVideoFormat::NV16) {
    return {
      static_cast<cl_int>(in.strides[0]),
      static_cast<cl_int>(in.strides[1]),
      0,
      static_cast<cl_int>(out.strides[0]),
    };
  }
  if (in.format == AxVideoFormat::I420 || in.format == AxVideoFormat::Y42B
      || in.format == AxVideoFormat::Y444) {
    return {
      static_cast<cl_int>(in.strides[0]),
      static_cast<cl_int>(in.strides[1]),
      static_cast<cl_int>(in.strides[2]),
      static_cast<cl_int>(out.strides[0]),
    };
  }
  return {
    static_cast<cl_int>(in.strides[0]),
    0,
    0,
    static_cast<cl_int>(out.strides[0]),
  };
}

cl_int4
build_offsets(const buffer_details &in, const buffer_details &out, int num_planes)
{
  if (in.format == AxVideoFormat::NV12 || in.format == AxVideoFormat::NV16) {
    if (num_planes == 2) {
      //  Separate UV buffer: starts at byte 0.
      return { 0, 0, 0, 0 };
    }
    //  Single buffer: UV at in.offsets[1].
    return { 0, static_cast<cl_int>(in.offsets[1]), 0, 0 };
  }
  if (in.format == AxVideoFormat::I420 || in.format == AxVideoFormat::Y42B
      || in.format == AxVideoFormat::Y444) {
    if (num_planes == 2) {
      //  UV combined buffer: U at offset 0, V at (offsets[2] - offsets[1]).
      return { 0, 0,
        static_cast<cl_int>(in.offsets[2]) - static_cast<cl_int>(in.offsets[1]), 0 };
    }
    if (num_planes == 3) {
      //  Each plane is a separate buffer starting at byte 0.
      return { 0, 0, 0, 0 };
    }
    return { 0, static_cast<cl_int>(in.offsets[1]),
      static_cast<cl_int>(in.offsets[2]), 0 };
  }
  return { 0, 0, 0, 0 };
}

run_inputs
prepare_run_inputs(CLProgram &program, const buffer_details &in,
    const buffer_details &out, int num_planes)
{
  return {
    build_strides(in, out),
    build_offsets(in, out, num_planes),
    program.create_buffers(1, determine_buffer_size(in),
        CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, in.data, in.offsets.size()),
    get_color_conversion_matrix(in.format, out.format),
  };
}

run_inputs
prepare_run_inputs(CLProgram &program, const buffer_details &in, const buffer_details &out,
    int num_planes, const std::vector<float> &mul, const std::vector<float> &add)
{
  return {
    build_strides(in, out),
    build_offsets(in, out, num_planes),
    program.create_buffers(1, determine_buffer_size(in),
        CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, in.data, in.offsets.size()),
    get_color_conversion_matrix_with_norm(in.format, out.format, mul, add),
  };
}


std::vector<kernel_arg_details> input_details_tab = {
  { AxVideoFormat::NV12, "uchar",
      { ax_cl_kernels::nv12_sampler, ax_cl_kernels::nv12_sampler_two_plane } },
  { AxVideoFormat::NV16, "uchar",
      { ax_cl_kernels::nv16_sampler, ax_cl_kernels::nv16_sampler_two_plane } },
  { AxVideoFormat::I420, "uchar",
      { ax_cl_kernels::i420_sampler, ax_cl_kernels::i420_sampler_two_plane,
          ax_cl_kernels::i420_sampler_three_plane } },
  { AxVideoFormat::Y42B, "uchar",
      { ax_cl_kernels::y42b_sampler, ax_cl_kernels::y42b_sampler_two_plane,
          ax_cl_kernels::y42b_sampler_three_plane } },
  { AxVideoFormat::Y444, "uchar",
      { ax_cl_kernels::y444_sampler, ax_cl_kernels::y444_sampler_two_plane,
          ax_cl_kernels::y444_sampler_three_plane } },
  { AxVideoFormat::YUY2, "uchar", { ax_cl_kernels::yuyv_sampler } },
  { AxVideoFormat::RGBA, "uchar", { ax_cl_kernels::rgba_sampler } },
  { AxVideoFormat::BGRA, "uchar", { ax_cl_kernels::rgba_sampler } },
  { AxVideoFormat::RGB, "uchar", { ax_cl_kernels::rgb_sampler } },
  { AxVideoFormat::BGR, "uchar", { ax_cl_kernels::rgb_sampler } },
  { AxVideoFormat::GRAY8, "uchar", { ax_cl_kernels::gray8_sampler } },
};

std::vector<kernel_arg_details> nn_input_details_tab = {
  { AxVideoFormat::NV12, "uchar",
      { ax_cl_kernels::nv12_nn_sampler, ax_cl_kernels::nv12_nn_sampler_two_plane } },
  { AxVideoFormat::NV16, "uchar",
      { ax_cl_kernels::nv16_nn_sampler, ax_cl_kernels::nv16_nn_sampler_two_plane } },
  { AxVideoFormat::I420, "uchar",
      { ax_cl_kernels::i420_nn_sampler, ax_cl_kernels::i420_nn_sampler_two_plane,
          ax_cl_kernels::i420_nn_sampler_three_plane } },
  { AxVideoFormat::Y42B, "uchar",
      { ax_cl_kernels::y42b_nn_sampler, ax_cl_kernels::y42b_nn_sampler_two_plane,
          ax_cl_kernels::y42b_nn_sampler_three_plane } },
  { AxVideoFormat::Y444, "uchar",
      { ax_cl_kernels::y444_nn_sampler, ax_cl_kernels::y444_nn_sampler_two_plane,
          ax_cl_kernels::y444_nn_sampler_three_plane } },
  { AxVideoFormat::YUY2, "uchar4", { ax_cl_kernels::yuyv_nn_sampler } },
  { AxVideoFormat::RGBA, "uchar4", { ax_cl_kernels::rgba_nn_sampler } },
  { AxVideoFormat::BGRA, "uchar4", { ax_cl_kernels::rgba_nn_sampler } },
  { AxVideoFormat::RGB, "uchar", { ax_cl_kernels::rgb_nn_sampler } },
  { AxVideoFormat::BGR, "uchar", { ax_cl_kernels::rgb_nn_sampler } },
  { AxVideoFormat::GRAY8, "uchar", { ax_cl_kernels::gray8_nn_sampler } },
};

std::vector<kernel_arg_details> pillow_bilinear_input_details_tab = {
  { AxVideoFormat::NV12, "uchar",
      { ax_cl_kernels::nv12_pb_sampler, ax_cl_kernels::nv12_pb_sampler_two_plane } },
  { AxVideoFormat::NV16, "uchar",
      { ax_cl_kernels::nv16_pb_sampler, ax_cl_kernels::nv16_pb_sampler_two_plane } },
  { AxVideoFormat::I420, "uchar",
      { ax_cl_kernels::i420_pb_sampler, ax_cl_kernels::i420_pb_sampler_two_plane,
          ax_cl_kernels::i420_pb_sampler_three_plane } },
  { AxVideoFormat::Y444, "uchar",
      { ax_cl_kernels::y444_pb_sampler, ax_cl_kernels::y444_pb_sampler_two_plane,
          ax_cl_kernels::y444_pb_sampler_three_plane } },
  { AxVideoFormat::Y42B, "uchar",
      { ax_cl_kernels::y42b_pb_sampler, ax_cl_kernels::y42b_pb_sampler_two_plane,
          ax_cl_kernels::y42b_pb_sampler_three_plane } },
  { AxVideoFormat::YUY2, "uchar", { ax_cl_kernels::yuyv_pb_sampler } },
  { AxVideoFormat::RGBA, "uchar", { ax_cl_kernels::rgba_pb_sampler } },
  { AxVideoFormat::BGRA, "uchar", { ax_cl_kernels::rgba_pb_sampler } },
  { AxVideoFormat::RGB, "uchar", { ax_cl_kernels::rgb_pb_sampler } },
  { AxVideoFormat::BGR, "uchar", { ax_cl_kernels::rgb_pb_sampler } },
  { AxVideoFormat::GRAY8, "uchar", { ax_cl_kernels::gray8_pb_sampler } },
};

kernel_args
get_input_details(AxVideoFormat format, Interpolation interp, int num_planes)
{
  auto &tab = interp == Interpolation::nearest ? nn_input_details_tab :
              interp == Interpolation::pillow_bilinear ? pillow_bilinear_input_details_tab :
                                                         input_details_tab;
  for (const auto &details : tab) {
    if (details.in_format == format) {
      auto idx = num_planes - 1;
      const auto &sampler = (idx > 0 && !details.samplers[idx].empty()) ?
                                details.samplers[idx] :
                                details.samplers[0];
      return { details.out_type, sampler,
        std::string("__global const uchar *in, ") + uv_kernel_params(num_planes) };
    }
  }
  throw std::runtime_error("Unsupported input format");
}

std::vector<kernel_arg_details> out_details_tab = {
  { AxVideoFormat::RGBA, "uchar4", { ax_cl_kernels::rgba_output_cl } },
  { AxVideoFormat::BGRA, "uchar4", { ax_cl_kernels::rgba_output_cl } },
  { AxVideoFormat::RGB, "uchar", { ax_cl_kernels::rgb_output_cl } },
  { AxVideoFormat::BGR, "uchar", { ax_cl_kernels::rgb_output_cl } },
  { AxVideoFormat::GRAY8, "uchar", { ax_cl_kernels::gray_output_cl } },
};

std::vector<kernel_arg_details> out_details_norm_tab = {
  { AxVideoFormat::RGBA, "uchar4", { ax_cl_kernels::rgba_output_norm_cl } },
  { AxVideoFormat::BGRA, "uchar4", { ax_cl_kernels::rgba_output_norm_cl } },
  { AxVideoFormat::RGB, "uchar", { ax_cl_kernels::rgb_output_norm_cl } },
  { AxVideoFormat::BGR, "uchar", { ax_cl_kernels::rgb_output_norm_cl } },
  { AxVideoFormat::GRAY8, "uchar", { ax_cl_kernels::gray_output_norm_cl } },
};


kernel_args
get_output_details(AxVideoFormat in_format, AxVideoFormat out_format)
{
  if (in_format == out_format && in_format == AxVideoFormat::GRAY8) {
    return { "uchar", ax_cl_kernels::gray_in_output_cl };
  }
  for (const auto &details : out_details_tab) {
    if (details.in_format == out_format) {
      return { details.out_type, details.samplers[0] };
    }
  }
  throw std::runtime_error("Unsupported output format");
}

kernel_args
get_output_norm_details(AxVideoFormat in_format, AxVideoFormat out_format)
{
  if (in_format == out_format && in_format == AxVideoFormat::GRAY8) {
    return { "uchar", ax_cl_kernels::gray_in_output_norm_cl };
  }
  for (const auto &details : out_details_norm_tab) {
    if (details.in_format == out_format) {
      return { details.out_type, details.samplers[0] };
    }
  }
  throw std::runtime_error("Unsupported output format");
}


} // namespace ax_utils
