// Copyright Axelera AI, 2026
#include "AxVulkanCompute.hpp"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <string>

namespace ax_utils
{
std::string
kernel_source_key(const std::string &source)
{
  //  FNV-1a, 64 bit. Chosen for being trivially reproducible in any language a
  //  build step might be written in, rather than for collision resistance: a
  //  collision would be a wrong kernel, so if that ever matters this should
  //  become a real digest.
  uint64_t hash = 0xcbf29ce484222325ull;
  for (const unsigned char c : source) {
    hash ^= c;
    hash *= 0x100000001b3ull;
  }
  //  Printed as a 64-bit value, not through unsigned long, which is 32 bits
  //  wide on a 32-bit target -- and a build host and a target that disagree
  //  about the name cannot share a prebuilt module.
  char text[17];
  snprintf(text, sizeof(text), "%016" PRIx64, hash);
  return text;
}

namespace
{
std::atomic<void (*)(const void *)> device_gone_hook{ nullptr };
} // namespace

void
on_vulkan_device_gone(void (*forget)(const void *identity))
{
  device_gone_hook = forget;
}
} // namespace ax_utils

//  Always compiled, so that callers need no conditionals: without the Vulkan
//  headers the whole backend collapses to the stubs at the bottom of this
//  file, vulkan_compute_available() still answers, but no device is ever found.
#ifdef AXSTREAMER_HAS_VULKAN_COMPUTE

#ifdef _WIN32
#include <direct.h>
#include <io.h>
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif
#include <vulkan/vulkan.h>
#ifdef _WIN32
#include <vulkan/vulkan_win32.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "AxGlslang.hpp"
#include "AxLog.hpp"
#include "AxStreamerUtils.hpp"

namespace
{

//  ---------------------------------------------------------------- utilities

void
require(bool ok, const std::string &what)
{
  if (!ok) {
    throw std::runtime_error("Vulkan compute: " + what);
  }
}

void
check(VkResult result, const std::string &what)
{
  require(result == VK_SUCCESS,
      what + " failed with VkResult " + std::to_string(static_cast<int>(result)));
}

//  The few POSIX calls the backend makes, with their Windows forms. Windows
//  has no dma_buf and no driver there offers VK_EXT_external_memory_dma_buf,
//  so the fd ones are never reached on it; they only have to compile.
#ifdef _WIN32
std::size_t
page_size()
{
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  return info.dwPageSize;
}

//  No mkdtemp: create_directory fails on a name that exists, so a name from
//  the process and a counter is tried until one is new. TMPDIR first, as on
//  POSIX, then the system's temp directory.
std::string
make_temp_dir()
{
  static std::atomic<unsigned> serial{ 0 };
  const std::filesystem::path base
      = Ax::get_env("TMPDIR", std::filesystem::temp_directory_path().string());
  for (;;) {
    const auto dir = base
                     / ("ax_kernel_" + std::to_string(GetCurrentProcessId())
                         + "_" + std::to_string(serial++));
    std::error_code error;
    if (std::filesystem::create_directory(dir, error)) {
      return dir.string();
    }
    require(!error,
        "cannot create a directory in " + base.string() + ": " + error.message());
  }
}

int
dup_fd(int fd)
{
  return _dup(fd);
}

//  vulkan-1.dll is delay-loaded, so runtime2 imports where no GPU driver has
//  installed it; but a first Vulkan call without it ends the process rather
//  than throwing. A driver installs the loader in System32, so only there is
//  it looked for; the delay-load helper then finds it among the loaded
//  modules. Needing a 1.1 loader: vkEnumerateInstanceVersion is the newest
//  entry point called directly.
bool
loader_present()
{
  const HMODULE loader
      = LoadLibraryExA("vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  return loader != nullptr && GetProcAddress(loader, "vkEnumerateInstanceVersion") != nullptr;
}

void
wait_for_producer(int, bool)
{
}

std::optional<uint64_t>
dmabuf_identity(int)
{
  return std::nullopt;
}
#else
std::size_t
page_size()
{
  return static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
}

std::string
make_temp_dir()
{
  std::string dir = Ax::get_env("TMPDIR", "/tmp") + "/ax_kernel_XXXXXX";
  require(mkdtemp(dir.data()) != nullptr, "cannot create a directory in " + dir);
  return dir;
}

int
dup_fd(int fd)
{
  return fcntl(fd, F_DUPFD_CLOEXEC, 0);
}

bool
loader_present()
{
  return true;
}

//  What tells one dma_buf from another: an fd number is handed on to the next
//  file opened once it is closed, an inode is not while the file is open. Only
//  from Linux 5.3, though, where each dma_buf gets its own inode on the dmabuf
//  filesystem; before, all share one, so there is no identity and none here.
std::optional<uint64_t>
dmabuf_identity(int fd)
{
  constexpr decltype(statfs::f_type) dmabuf_magic = 0x444d4142;
  struct statfs fs {
  };
  require(fstatfs(fd, &fs) == 0,
      std::string("cannot identify the dma_buf: ") + strerror(errno));
  if (fs.f_type != dmabuf_magic) {
    return std::nullopt;
  }
  struct stat st {
  };
  require(fstat(fd, &st) == 0,
      std::string("cannot identify the dma_buf: ") + strerror(errno));
  return static_cast<uint64_t>(st.st_ino);
}

//  A dma_buf can arrive with its producer's GPU work still in flight: the
//  buffer is passed on, its fence is not. POLLOUT waits for all of it, as an
//  output is written too. An image is only read, so POLLIN, which waits for
//  the writer alone.
void
wait_for_producer(int fd, bool read_only)
{
  pollfd pending{ fd, static_cast<short>(read_only ? POLLIN : POLLOUT), 0 };
  while (pending.fd >= 0 && poll(&pending, 1, -1) < 0) {
    require(errno == EINTR,
        std::string("cannot wait for the dma_buf's producer: ") + strerror(errno));
  }
}
#endif

//  ------------------------------------------------- SPIR-V reflection parsing
//
//  A kernel is bound from what its module says about itself. glslang records
//  the whole argument layout in standard decorations, so nothing has to be
//  restated on the host and a kernel the codegen invents needs no announcing.

//  The kinds the generated kernels produce: a storage buffer for each pointer
//  argument, a sampler2D for each input plane read as an image, and one std140
//  uniform block holding the by-value arguments.
enum ReflKind {
  ReflArgumentStorageBuffer,
  ReflArgumentSampledImage,
  ReflArgumentPodUniform,
};

struct ReflArg {
  uint32_t ordinal = 0;
  ReflKind kind = ReflArgumentStorageBuffer;
  uint32_t binding = 0;
  //  POD only. A std140 block states where the next member starts rather than
  //  how big this one is, so the size is the slot and the value may be smaller
  //  than it: a uchar argument sits in four bytes, and the member after a
  //  scalar is padded out to sixteen.
  uint32_t offset = 0;
  uint32_t size = 0;
  //  Buffers only: false when the GLSL declares it readonly. A copied buffer
  //  is written back only when this is set, so an input the caller mapped for
  //  reading is never stored into.
  bool writable = true;
  //  Buffers only: false when the GLSL declares it writeonly. A copied buffer
  //  is filled from the caller's only when this is set, so an output the
  //  kernel overwrites is not copied in first, and any byte it does not store,
  //  such as row padding, comes back undefined.
  bool readable = true;

  bool is_pod() const
  {
    return kind == ReflArgumentPodUniform;
  }

  bool is_image() const
  {
    return kind == ReflArgumentSampledImage;
  }
};

struct Reflection {
  std::string kernel_name;
  uint32_t num_args = 0;
  std::vector<ReflArg> args;
  //  The workgroup size the module was built for. The host dispatches in whole
  //  groups, so a disagreement runs the kernel over the wrong part of the
  //  image rather than failing.
  uint32_t local_size[3] = { 1, 1, 1 };
  //  True when the workgroup is declared with local_size_x_id = 0 and
  //  local_size_y_id = 1, so the host picks it for the device at pipeline
  //  creation and local_size is only the module's default.
  bool sized_by_host = false;
};

std::string
spirv_string(const uint32_t *words)
{
  return std::string(reinterpret_cast<const char *>(words));
}

//  glslang records everything needed: OpMemberName names each by-value
//  argument, OpMemberDecorate
//  Offset places it in the block, OpDecorate Binding says which descriptor a
//  buffer lands in, and OpEntryPoint names the kernel. Reading the layout back
//  out of the module is what keeps it from having to be restated by hand
//  alongside the generated GLSL, which is the one thing certain to drift.
//
//  The generated GLSL holds to one convention, and it is the only thing left
//  that can be got wrong: buffers and images take bindings 0..n-1 in
//  kernel-parameter order, and the uniform block declares its members in
//  kernel-parameter order, so member index is the argument ordinal.
Reflection
parse_glsl_reflection(const std::vector<uint32_t> &spv)
{
  require(spv.size() >= 5 && spv[0] == 0x07230203, "glslang did not produce a SPIR-V module");

  enum {
    OpName = 5,
    OpMemberName = 6,
    OpEntryPoint = 15,
    OpExecutionMode = 16,
    OpTypeInt = 21,
    OpTypeFloat = 22,
    OpTypeVector = 23,
    OpTypeMatrix = 24,
    OpTypeSampledImage = 27,
    OpTypeStruct = 30,
    OpTypePointer = 32,
    OpVariable = 59,
    OpDecorate = 71,
    OpMemberDecorate = 72,
  };
  enum {
    DecSpecId = 1,
    DecNonWritable = 24,
    DecNonReadable = 25,
    DecBinding = 33,
    DecOffset = 35
  };
  enum {
    StorageUniformConstant = 0,
    StorageUniform = 2,
    StorageStorageBuffer = 12
  };

  std::map<uint32_t, std::map<uint32_t, uint32_t>> member_offset;
  std::map<uint32_t, uint32_t> var_binding;
  //  readonly lands on the block's members, or on the variable itself.
  std::map<uint32_t, std::set<uint32_t>> nonwritable_members;
  std::set<uint32_t> nonwritable_vars;
  //  writeonly, likewise.
  std::map<uint32_t, std::set<uint32_t>> nonreadable_members;
  std::set<uint32_t> nonreadable_vars;
  std::map<uint32_t, std::pair<uint32_t, uint32_t>> pointer; //  id -> {class, pointee}
  std::map<uint32_t, uint32_t> var_type;
  //  Enough of the type table to size the last member of the by-value block,
  //  which has no following offset to run up to. Scalars carry their width,
  //  vectors and matrices their element type and count.
  std::map<uint32_t, uint32_t> scalar_bytes;
  std::map<uint32_t, std::pair<uint32_t, uint32_t>> composite; //  id -> {element, count}
  std::map<uint32_t, std::vector<uint32_t>> struct_members;
  std::set<uint32_t> sampled_images;
  std::string entry_point;
  uint32_t local_size[3] = { 1, 1, 1 };
  std::set<uint32_t> spec_ids;

  for (size_t i = 5; i < spv.size();) {
    const uint32_t len = spv[i] >> 16, op = spv[i] & 0xffff;
    require(len != 0 && i + len <= spv.size(), "SPIR-V module is truncated");
    const uint32_t *w = &spv[i];
    switch (op) {
      case OpEntryPoint:
        require(len > 3, "OpEntryPoint is malformed");
        entry_point = spirv_string(w + 3);
        break;
      case OpExecutionMode:
        //  ExecutionMode LocalSize is 17; its three literals follow.
        if (len > 5 && w[2] == 17) {
          local_size[0] = w[3];
          local_size[1] = w[4];
          local_size[2] = w[5];
        }
        break;
      case OpMemberDecorate:
        if (len > 4 && w[3] == DecOffset) {
          member_offset[w[1]][w[2]] = w[4];
        } else if (len > 3 && w[3] == DecNonWritable) {
          nonwritable_members[w[1]].insert(w[2]);
        } else if (len > 3 && w[3] == DecNonReadable) {
          nonreadable_members[w[1]].insert(w[2]);
        }
        break;
      case OpDecorate:
        if (len > 3 && w[2] == DecBinding) {
          var_binding[w[1]] = w[3];
        } else if (len > 2 && w[2] == DecNonWritable) {
          nonwritable_vars.insert(w[1]);
        } else if (len > 2 && w[2] == DecNonReadable) {
          nonreadable_vars.insert(w[1]);
        } else if (len > 3 && w[2] == DecSpecId) {
          spec_ids.insert(w[3]);
        }
        break;
      case OpTypeInt:
      case OpTypeFloat:
        require(len > 2, "a scalar type is malformed");
        scalar_bytes[w[1]] = w[2] / 8;
        break;
      case OpTypeVector:
      case OpTypeMatrix:
        require(len > 3, "a composite type is malformed");
        composite[w[1]] = { w[2], w[3] };
        break;
      case OpTypeStruct:
        struct_members[w[1]] = std::vector<uint32_t>(w + 2, w + len);
        break;
      case OpTypeSampledImage:
        require(len > 2, "OpTypeSampledImage is malformed");
        sampled_images.insert(w[1]);
        break;
      case OpTypePointer:
        require(len > 3, "OpTypePointer is malformed");
        pointer[w[1]] = { w[2], w[3] };
        break;
      case OpVariable:
        require(len > 2, "OpVariable is malformed");
        var_type[w[2]] = w[1];
        break;
      default:
        break;
    }
    i += len;
  }

  //  A bound variable in StorageBuffer storage is one of the pointer
  //  arguments, and one in UniformConstant storage holding a sampled image is
  //  an image argument; the one in Uniform storage holding a laid-out struct
  //  is the by-value block. The first two share the ordinals in binding order.
  struct Access {
    bool writable, readable;
    ReflKind kind = ReflArgumentStorageBuffer;
  };
  std::map<uint32_t, Access> buffer_bindings;
  uint32_t pod_struct = 0, pod_binding = 0;
  bool have_pod = false;
  for (const auto &[var, binding] : var_binding) {
    const auto type = var_type.find(var);
    if (type == var_type.end() || pointer.count(type->second) == 0) {
      continue;
    }
    const auto [storage, pointee] = pointer[type->second];
    if (storage == StorageStorageBuffer) {
      const auto members = struct_members.find(pointee);
      const auto all_members = [&](std::map<uint32_t, std::set<uint32_t>> &decorated) {
        return members != struct_members.end() && !members->second.empty()
               && decorated[pointee].size() == members->second.size();
      };
      const bool readonly
          = nonwritable_vars.count(var) != 0 || all_members(nonwritable_members);
      const bool writeonly
          = nonreadable_vars.count(var) != 0 || all_members(nonreadable_members);
      buffer_bindings[binding] = { !readonly, !writeonly };
    } else if (storage == StorageUniformConstant && sampled_images.count(pointee) != 0) {
      buffer_bindings[binding] = { false, true, ReflArgumentSampledImage };
    } else if (storage == StorageUniform && member_offset.count(pointee) != 0) {
      pod_struct = pointee;
      pod_binding = binding;
      have_pod = true;
    }
  }
  require(std::any_of(buffer_bindings.begin(), buffer_bindings.end(),
              [](const auto &b) {
                return b.second.kind == ReflArgumentStorageBuffer;
              }),
      "GLSL kernel declares no storage buffer");

  Reflection r;
  r.kernel_name = entry_point;
  //  local_size is baked into the GLSL, so the host has to dispatch in the
  //  groups the shader was built for, not in a size of its own choosing.
  std::copy(std::begin(local_size), std::end(local_size), std::begin(r.local_size));
  r.sized_by_host = spec_ids.count(0) != 0 && spec_ids.count(1) != 0;
  for (const auto &[binding, access] : buffer_bindings) {
    ReflArg a;
    a.kind = access.kind;
    a.ordinal = static_cast<uint32_t>(r.args.size());
    a.binding = binding;
    a.writable = access.writable;
    a.readable = access.readable;
    r.args.push_back(a);
  }
  if (have_pod) {
    //  Sizes are not decorated, so a member's slot runs to the next one. The
    //  slot can be wider than the value that goes in it -- a uchar argument
    //  occupies four bytes -- and the caller writes only as much as it has.
    //
    //  The last member has no next one, and a flat 16 there would let a four
    //  byte member accept sixteen -- the one ordinal whose size check would
    //  wave a wrong argument through. Measured from its type instead, and a
    //  type this does not understand falls back to the old assumption.
    //  Unwound rather than recursed so a malformed module cannot cycle.
    const auto type_bytes = [&](uint32_t type) {
      uint32_t count = 1;
      for (int depth = 0; depth < 4; ++depth) {
        if (const auto scalar = scalar_bytes.find(type); scalar != scalar_bytes.end()) {
          return scalar->second * count;
        }
        const auto part = composite.find(type);
        if (part == composite.end()) {
          return 0u;
        }
        count *= part->second.second;
        type = part->second.first;
      }
      return 0u;
    };
    const auto &members = struct_members[pod_struct];
    const auto &offsets = member_offset[pod_struct];
    for (auto it = offsets.begin(); it != offsets.end(); ++it) {
      const auto next = std::next(it);
      ReflArg a;
      a.kind = ReflArgumentPodUniform;
      a.ordinal = static_cast<uint32_t>(r.args.size());
      a.binding = pod_binding;
      a.offset = it->second;
      if (next != offsets.end()) {
        a.size = next->second - it->second;
      } else {
        const auto measured
            = it->first < members.size() ? type_bytes(members[it->first]) : 0u;
        a.size = measured != 0 ? measured : 16;
      }
      r.args.push_back(a);
    }
  }
  r.num_args = static_cast<uint32_t>(r.args.size());
  return r;
}

//  --------------------------------------------------- the compilers, as tools
//
//  The kernel source is generated at run time, so there is nothing to compile
//  ahead of it. GLSL kernels go through glslang, found by AxGlslang.hpp, as the
//  Vulkan renderer finds it.

//  Compiles one kernel. Called only through spirv_for() below, which keeps the
//  result for the life of the process.
std::vector<uint32_t>
compile_to_spirv(const std::string &source, Ax::Logger &logger)
{
  //  Deliberately two statements: passing the reason into the message in the
  //  same expression that fills it in reads it before the call, and the
  //  argument order is not specified. Asked before anything is written, so a
  //  target with no compiler leaves no files behind.
  std::string why;
  if (!ax_utils::glslang_usable(why)) {
    throw std::runtime_error("Vulkan compute: cannot compile kernel "
                             + ax_utils::kernel_source_key(source) + ": " + why);
  }

  //  glslang reads and writes files, so these exist only for the length of
  //  one compile, in a directory of its own: two streams in one process
  //  compile the same kernel at once on their first frame.
  const std::string dir = make_temp_dir();
  const auto stem = dir + "/kernel";
  const auto src_path = stem + ".comp";
  const auto spv_path = stem + ".spv";

  //  On the way out however this ends. A kernel that fails to build does so
  //  once per variant per stream, and each attempt would otherwise leave its
  //  source, module and log in TMPDIR for the life of the process.
  struct Cleanup {
    const std::string &dir;
    ~Cleanup()
    {
      for (const auto *ext : { ".comp", ".spv", ".log" }) {
        std::remove((dir + "/kernel" + ext).c_str());
      }
      rmdir(dir.c_str());
    }
  } cleanup{ dir };

  {
    std::ofstream out(src_path);
    require(out.good(), "cannot write " + src_path);
    out << source;
  }

  //  vulkan1.1 rather than glslang's 1.0 default, because the kernels read
  //  single bytes out of a storage buffer and 8-bit storage needs SPIR-V 1.3.
  const int status
      = ax_utils::glslang_run("-V --target-env vulkan1.1 -S comp \"" + src_path + "\" -o \""
                              + spv_path + "\" > \"" + stem + ".log\" 2>&1");
  if (status != 0) {
    std::ifstream log(stem + ".log");
    const std::string text{ std::istreambuf_iterator<char>(log),
      std::istreambuf_iterator<char>{} };
    throw std::runtime_error(
        "Vulkan compute: glslang failed on the generated kernel:\n" + text);
  }

  std::ifstream in(spv_path, std::ios::binary | std::ios::ate);
  require(in.good(), "the compiler reported success but wrote no " + spv_path);
  const auto bytes = static_cast<size_t>(in.tellg());
  require(bytes % 4 == 0, "the compiler wrote a truncated SPIR-V module");
  in.seekg(0);
  std::vector<uint32_t> words(bytes / 4);
  in.read(reinterpret_cast<char *>(words.data()), static_cast<std::streamsize>(bytes));

  logger(AX_DEBUG) << "Vulkan compute: glslang produced " << bytes
                   << " bytes of SPIR-V" << std::endl;
  return words;
}

//  The module for a kernel source, compiled once per process however many
//  VkPrograms ask. A program is per thread (the arguments it holds are), so
//  without this every worker would fork glslang for every variant on its
//  first frame. In memory only: a module on disk would outlive the glslang
//  that built it, and could be reused by a newer one that builds differently.
//  A failed compile is dropped, so the next caller retries it: TMPDIR or a fork
//  can fail once and not again. Threads already waiting still get the error.
const std::vector<uint32_t> &
spirv_for(const std::string &source, Ax::Logger &logger)
{
  static std::mutex mutex;
  static std::map<std::string, std::shared_future<std::vector<uint32_t>>> modules;
  std::promise<std::vector<uint32_t>> promise;
  std::shared_future<std::vector<uint32_t>> module;
  bool compile = false;
  {
    std::lock_guard<std::mutex> guard(mutex);
    auto [it, inserted] = modules.try_emplace(source);
    if (inserted) {
      it->second = promise.get_future().share();
      compile = true;
    }
    module = it->second;
  }
  //  Outside the lock, so other variants compile meanwhile; a second thread
  //  asking for this one waits on the future instead of compiling it again.
  if (compile) {
    try {
      promise.set_value(compile_to_spirv(source, logger));
    } catch (...) {
      promise.set_exception(std::current_exception());
      std::lock_guard<std::mutex> guard(mutex);
      modules.erase(source);
    }
  }
  return module.get();
}

//  ----------------------------------------------------------------- the device

//  The imports owners keep (see KeptImport), by import: the buffer and memory
//  of each, which the device frees before it goes. An owner such as an idle
//  pooled block can outlive every operator, and must not keep the device.
struct KeptImports {
  std::mutex mutex;
  std::map<const void *, std::pair<VkBuffer, VkDeviceMemory>> live;
};

//  Shared by every VkProgram in the process; see shared_device() below for
//  why, and for what each program still keeps to itself.
struct Device {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queue_family = 0;
  //  A VkQueue has to be externally synchronised, and the programs sharing
  //  this device run on one thread each. Held for the submit only: waiting on
  //  the program's own fence needs no lock, and holding it there kept every
  //  other thread's dispatch out until this one had finished.
  std::mutex queue_mutex;
  //  Zero when host memory cannot be imported here, and then every buffer is
  //  copied through memory the driver allocates; no_host_import says why.
  size_t import_alignment = 0;
  std::string no_host_import;
  std::once_flag host_import_logged;
  size_t storage_offset_alignment = 0;
  //  Only the extensions this device actually advertises; a promoted one that
  //  is core here is absent from the list and must not be requested.
  std::vector<const char *> extensions;
  uint32_t max_workgroup_invocations = 0;
  //  The workgroup a kernel sized by the host runs in on this device.
  uint32_t workgroup_x = 1, workgroup_y = 1;
  //  Whether the kernels can be generated in half precision here.
  bool fp16 = false;
  //  Whether a dma_buf can be imported here.
  bool dmabuf = false;
  //  The queue family an imported dma_buf is acquired from and released to:
  //  FOREIGN where the device knows it, as the producer is another driver.
  uint32_t dmabuf_owner = VK_QUEUE_FAMILY_EXTERNAL;
  //  Whether a dma_buf plane can be imported as an image in the layout its
  //  modifier names, which is the only way a tiled one can be read at all.
  bool dmabuf_images = false;
  //  Whether a shared D3D11 texture and fence can be imported here (Windows),
  //  and the adapter's LUID, which a D3D11 device has to be on.
  bool d3d11 = false;
  uint64_t luid = 0;
  //  How many low bits of a timestamp the compute queue writes, zero when it
  //  writes none, and how many nanoseconds one tick of it is.
  uint32_t timestamp_valid_bits = 0;
  float timestamp_period = 0.0f;
  //  vulkan_compute_can_sample_dmabuf's answers, per fourcc and modifier.
  std::mutex sample_mutex;
  std::map<std::pair<uint32_t, uint64_t>, bool> can_sample;
  std::string name;
  //  A software rasteriser such as lavapipe, which runs the kernels on the CPU.
  bool software = false;
  //  NVIDIA's own driver, whose dma_buf imports need memory types it did not
  //  report; see import_dmabuf_memory.
  bool nvidia = false;

  PFN_vkGetMemoryHostPointerPropertiesEXT get_host_pointer_properties = nullptr;
  PFN_vkGetMemoryFdPropertiesKHR get_fd_properties = nullptr;
#ifdef _WIN32
  PFN_vkGetMemoryWin32HandlePropertiesKHR get_win32_properties = nullptr;
  PFN_vkImportSemaphoreWin32HandleKHR import_win32_semaphore = nullptr;
#endif

  std::shared_ptr<KeptImports> kept_imports = std::make_shared<KeptImports>();

  ~Device()
  {
    if (device != VK_NULL_HANDLE) {
      {
        std::lock_guard<std::mutex> lock(kept_imports->mutex);
        for (const auto &[import, objects] : kept_imports->live) {
          vkDestroyBuffer(device, objects.first, nullptr);
          vkFreeMemory(device, objects.second, nullptr);
        }
        kept_imports->live.clear();
      }
      vkDestroyDevice(device, nullptr);
    }
    if (auto *forget = ax_utils::device_gone_hook.load()) {
      forget(kept_imports.get());
    }
  }
};

//  Creates the instance and device, or throws saying what was missing.
//  The workgroup for the generated kernels: four subgroups. Neither API names
//  a preferred size, and the largest allowed, which OpenCL takes, measured
//  slower: 32x32 on Intel's iGPU cost up to 28% per call against 16x8, while
//  Mali ran the same from 8x8 to 32x32. Split so that the width is at least
//  the height, as OpenCL's determine_local_work_size does, and held to the
//  device's limits. A device that does not report its subgroup is taken to be
//  32 wide, which asks for the 128 every Vulkan device allows.
std::pair<uint32_t, uint32_t>
choose_workgroup(uint32_t subgroup, uint32_t max_invocations, uint32_t max_x, uint32_t max_y)
{
  const uint32_t wanted = std::min(4 * (subgroup != 0 ? subgroup : 32), max_invocations);
  uint32_t limit = 1;
  while (limit * 2 <= wanted) {
    limit *= 2;
  }
  uint32_t x = limit, y = limit;
  while (uint64_t{ x } * y > limit) {
    if (x > y) {
      x /= 2;
    } else {
      y /= 2;
    }
  }
  while (x > max_x) {
    x /= 2;
  }
  while (y > max_y) {
    y /= 2;
  }
  return { x, y };
}

std::optional<uint32_t>
memory_type_with(VkPhysicalDevice phys, uint32_t allowed, VkMemoryPropertyFlags wanted)
{
  VkPhysicalDeviceMemoryProperties props{};
  vkGetPhysicalDeviceMemoryProperties(phys, &props);
  for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
    if ((allowed & (1u << i)) && (props.memoryTypes[i].propertyFlags & wanted) == wanted) {
      return i;
    }
  }
  return std::nullopt;
}

std::shared_ptr<Device>
create_device()
{
  require(loader_present(),
      "no Vulkan 1.1 loader (vulkan-1.dll); install a GPU driver that supports Vulkan");
  auto d = std::make_shared<Device>();

  //  Ask for the highest version the loader offers, capped at what is needed.
  //  8-bit storage is core in 1.2 and non-semantic info in 1.3, and requesting
  //  only 1.1 would leave them reachable solely under their pre-promotion
  //  extension names -- which a newer driver is not obliged to still list.
  uint32_t loader_version = VK_API_VERSION_1_1;
  if (vkEnumerateInstanceVersion(&loader_version) != VK_SUCCESS) {
    loader_version = VK_API_VERSION_1_1;
  }
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.apiVersion = std::min(loader_version, VK_API_VERSION_1_3);
  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  //  Made once and never destroyed. The loader unloads the driver with the
  //  last instance, and each load of NVIDIA's Tegra driver takes static TLS
  //  that glibc never returns, so after about 20 the driver no longer loaded.
  //  The device still goes with the last program; see shared_device().
  static const VkInstance instance = [&] {
    VkInstance made = VK_NULL_HANDLE;
    const VkResult created = vkCreateInstance(&ici, nullptr, &made);
    require(created == VK_SUCCESS,
        "no Vulkan instance (VkResult " + std::to_string(static_cast<int>(created)) + ")");
    return made;
  }();
  d->instance = instance;

  uint32_t count = 0;
  check(vkEnumeratePhysicalDevices(d->instance, &count, nullptr), "vkEnumeratePhysicalDevices");
  require(count != 0, "the Vulkan loader offers no device");
  std::vector<VkPhysicalDevice> devices(count);
  check(vkEnumeratePhysicalDevices(d->instance, &count, devices.data()),
      "vkEnumeratePhysicalDevices");
  //  A software device such as lavapipe only if no hardware one can run them.
  std::stable_partition(devices.begin(), devices.end(), [](VkPhysicalDevice p) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(p, &props);
    return props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU;
  });

  //  Prefer the first device that can run the kernels over the first device.
  //  Half precision is not part of that: the GLSL has an fp32 prelude and two
  //  operators already use it, so fp16 is a capability to report, the way the
  //  OpenCL path reports cl().has_fp16(), not a reason to refuse a device.
  std::string rejected;
  for (const auto candidate : devices) {
    uint32_t next = 0;
    vkEnumerateDeviceExtensionProperties(candidate, nullptr, &next, nullptr);
    std::vector<VkExtensionProperties> exts(next);
    vkEnumerateDeviceExtensionProperties(candidate, nullptr, &next, exts.data());
    std::set<std::string> have;
    for (const auto &e : exts) {
      have.insert(e.extensionName);
    }

    //  Host import is a capability, not a requirement: Mali, for one, has no
    //  VK_EXT_external_memory_host. Its properties struct may only be chained
    //  when the extension is there.
    const bool offers_host_import
        = have.count(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) != 0;
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props{};
    host_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props.pNext = offers_host_import ? &host_props : nullptr;
    vkGetPhysicalDeviceProperties2(candidate, &props);
    //  The width invocations run in lockstep, which sizes the workgroup; the
    //  query is core from 1.1, and a 1.0 device does not say.
    uint32_t subgroup = 0;
    if (props.properties.apiVersion >= VK_API_VERSION_1_1) {
      VkPhysicalDeviceSubgroupProperties subgroup_props{};
      subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
      VkPhysicalDeviceProperties2 with_subgroup{};
      with_subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      with_subgroup.pNext = &subgroup_props;
      vkGetPhysicalDeviceProperties2(candidate, &with_subgroup);
      subgroup = subgroup_props.subgroupSize;
    }
    bool nvidia = false;
    if (std::min(app.apiVersion, props.properties.apiVersion) >= VK_API_VERSION_1_2) {
      VkPhysicalDeviceDriverProperties driver_props{};
      driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
      VkPhysicalDeviceProperties2 with_driver{};
      with_driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      with_driver.pNext = &driver_props;
      vkGetPhysicalDeviceProperties2(candidate, &with_driver);
      nvidia = driver_props.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY;
    }

    std::string no_host_import;
    //  An import starts at the boundary below the pointer, so an alignment
    //  coarser than a page names memory the process never mapped. The spec
    //  permits such a device; nothing here can honour one, so it copies.
    const auto page = page_size();
    if (!offers_host_import) {
      no_host_import = std::string("no ") + VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    } else if (host_props.minImportedHostPointerAlignment > page) {
      no_host_import = "host pointers import on "
                       + std::to_string(host_props.minImportedHostPointerAlignment)
                       + " byte boundaries, coarser than the "
                       + std::to_string(page) + " byte page";
    } else if (Ax::get_env("AX_VULKAN_HOST_IMPORT", "1") == "0") {
      no_host_import = "disabled by AX_VULKAN_HOST_IMPORT=0";
    }
    //  The kernels read and write uchar data in storage buffers, which needs
    //  8-bit storage and not merely 8-bit arithmetic; running without it is
    //  what faulted the GPU rather than failing honestly. It is core in 1.2
    //  but has to be asked for at 1.1, and a promoted extension need not
    //  still be advertised by name once it is core, so either form counts.
    //  Only the ones actually listed may be passed to vkCreateDevice, hence
    //  collecting them here.
    std::vector<const char *> wanted;
    if (no_host_import.empty()) {
      wanted.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    }
    const auto require_extension_or_core
        = [&](const char *name, uint32_t promoted_in) -> bool {
      if (have.count(name)) {
        wanted.push_back(name);
        return true;
      }
      return props.properties.apiVersion >= promoted_in;
    };
    if (!require_extension_or_core(VK_KHR_8BIT_STORAGE_EXTENSION_NAME, VK_API_VERSION_1_2)) {
      rejected = std::string(props.properties.deviceName) + " has no "
                 + VK_KHR_8BIT_STORAGE_EXTENSION_NAME + " and is not Vulkan 1.2";
      continue;
    }
    //  Half precision, and nothing else, comes from this extension. Optional
    //  in every sense: a device without it gets the fp32 prelude.
    const bool offers_f16_ext
        = have.count(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) != 0;

    VkPhysicalDevice8BitStorageFeatures storage8{};
    storage8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
    f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    f16i8.pNext = &storage8;
    VkPhysicalDeviceFeatures2 features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &f16i8;
    vkGetPhysicalDeviceFeatures2(candidate, &features);

    //  Only what the modules actually declare is asked for. Across all 50
    //  kernel variants the eight operators generate, that is Shader,
    //  StorageBuffer8BitAccess and -- in the fp16 ones -- Float16; never
    //  Int8, Int16 or UniformAndStorageBuffer8BitAccess, because the byte
    //  data lives in storage buffers and is converted on the way in and out
    //  rather than computed on, and the uniform blocks hold no bytes. A
    //  kernel that did compute in uint8_t would declare Int8 and fail to
    //  bind here, which is a loud failure rather than a quiet one.
    if (!storage8.storageBuffer8BitAccess) {
      rejected = std::string(props.properties.deviceName)
                 + " does not offer 8-bit storage buffer access";
      continue;
    }
    if (offers_f16_ext && f16i8.shaderFloat16) {
      d->fp16 = true;
      wanted.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    }
    //  Optional too: without it only host memory can be bound.
    if (have.count(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME)
        && have.count(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME)) {
      d->dmabuf = true;
      wanted.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
      wanted.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
      if (have.count(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME)) {
        d->dmabuf_owner = VK_QUEUE_FAMILY_FOREIGN_EXT;
        wanted.push_back(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
      }
      //  Optional as well: a decoder's surfaces are tiled, or compressed on
      //  Mali, and this is what lets the sampler de-tile them. It needs
      //  image format lists, which are core from 1.2.
      if (have.count(VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME)
          && require_extension_or_core(
              VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME, VK_API_VERSION_1_2)) {
        d->dmabuf_images = true;
        wanted.push_back(VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME);
      }
    }
#ifdef _WIN32
    //  Optional too: a D3D11VA frame arrives as a shared texture whose GPU
    //  copy a shared fence orders, which takes win32 handles, timeline
    //  semaphores (core from 1.2) and the LUID to match the D3D11 adapter by.
    d->d3d11 = false;
    if (have.count(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME)
        && have.count(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME)
        && props.properties.apiVersion >= VK_API_VERSION_1_2) {
      VkPhysicalDeviceTimelineSemaphoreFeatures timeline{};
      timeline.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
      VkPhysicalDeviceFeatures2 with_timeline{};
      with_timeline.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
      with_timeline.pNext = &timeline;
      vkGetPhysicalDeviceFeatures2(candidate, &with_timeline);
      VkPhysicalDeviceIDProperties id{};
      id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
      VkPhysicalDeviceProperties2 with_id{};
      with_id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      with_id.pNext = &id;
      vkGetPhysicalDeviceProperties2(candidate, &with_id);
      //  The extensions do not promise these two imports, so each is asked
      //  exactly as import_d3d11_plane makes it, as device_can_sample does.
      VkPhysicalDeviceExternalImageFormatInfo external_image{};
      external_image.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO;
      external_image.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT;
      VkPhysicalDeviceImageFormatInfo2 image_info{};
      image_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
      image_info.pNext = &external_image;
      image_info.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
      image_info.type = VK_IMAGE_TYPE_2D;
      image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
      image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
      image_info.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
      VkExternalImageFormatProperties external_image_props{};
      external_image_props.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
      VkImageFormatProperties2 image_props{};
      image_props.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
      image_props.pNext = &external_image_props;
      const bool image_importable
          = vkGetPhysicalDeviceImageFormatProperties2(candidate, &image_info, &image_props) == VK_SUCCESS
            && (external_image_props.externalMemoryProperties.externalMemoryFeatures
                & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT);
      VkSemaphoreTypeCreateInfo timeline_type{};
      timeline_type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
      timeline_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
      VkPhysicalDeviceExternalSemaphoreInfo semaphore_info{};
      semaphore_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO;
      semaphore_info.pNext = &timeline_type;
      semaphore_info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
      VkExternalSemaphoreProperties semaphore_props{};
      semaphore_props.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
      vkGetPhysicalDeviceExternalSemaphoreProperties(
          candidate, &semaphore_info, &semaphore_props);
      const bool fence_importable = semaphore_props.externalSemaphoreFeatures
                                    & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT;
      if (timeline.timelineSemaphore && id.deviceLUIDValid && image_importable && fence_importable) {
        d->d3d11 = true;
        std::memcpy(&d->luid, id.deviceLUID, sizeof(d->luid));
        wanted.push_back(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
        wanted.push_back(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
      }
    }
#endif

    uint32_t families = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, nullptr);
    std::vector<VkQueueFamilyProperties> family_props(families);
    vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, family_props.data());
    std::optional<uint32_t> compute;
    for (uint32_t i = 0; i < families; ++i) {
      if (family_props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        compute = i;
        break;
      }
    }
    if (!compute) {
      rejected = std::string(props.properties.deviceName) + " has no compute queue";
      continue;
    }

    d->phys = candidate;
    d->extensions = std::move(wanted);
    d->queue_family = *compute;
    d->timestamp_valid_bits = family_props[*compute].timestampValidBits;
    d->timestamp_period = props.properties.limits.timestampPeriod;
    d->name = props.properties.deviceName;
    d->software = props.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    d->nvidia = nvidia;
    d->no_host_import = no_host_import;
    d->import_alignment
        = no_host_import.empty() ? host_props.minImportedHostPointerAlignment : 0;
    d->max_workgroup_invocations = props.properties.limits.maxComputeWorkGroupInvocations;
    std::tie(d->workgroup_x, d->workgroup_y) = choose_workgroup(subgroup,
        d->max_workgroup_invocations, props.properties.limits.maxComputeWorkGroupSize[0],
        props.properties.limits.maxComputeWorkGroupSize[1]);
    d->storage_offset_alignment = props.properties.limits.minStorageBufferOffsetAlignment;
    break;
  }
  require(d->phys != VK_NULL_HANDLE, "no Vulkan device can run these kernels"
                                         + (rejected.empty() ? "" : " (" + rejected + ")"));

  const float priority = 1.0f;
  VkDeviceQueueCreateInfo qci{};
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = d->queue_family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &priority;

  //  Enabling a feature the device did not offer fails vkCreateDevice, and
  //  the float16 struct may only be chained when its extension is on, so the
  //  chain itself depends on what was found.
  VkPhysicalDevice8BitStorageFeatures storage8{};
  storage8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
  storage8.storageBuffer8BitAccess = VK_TRUE;
  VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
  f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
  f16i8.shaderFloat16 = VK_TRUE;
  f16i8.pNext = &storage8;
  VkPhysicalDeviceFeatures2 features{};
  features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features.pNext = d->fp16 ? static_cast<void *>(&f16i8) : static_cast<void *>(&storage8);
  VkPhysicalDeviceTimelineSemaphoreFeatures timeline{};
  timeline.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
  timeline.timelineSemaphore = VK_TRUE;
  if (d->d3d11) {
    timeline.pNext = features.pNext;
    features.pNext = &timeline;
  }

  VkDeviceCreateInfo dci{};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.pNext = &features;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = static_cast<uint32_t>(d->extensions.size());
  dci.ppEnabledExtensionNames = d->extensions.data();
  check(vkCreateDevice(d->phys, &dci, nullptr, &d->device), "vkCreateDevice");
  vkGetDeviceQueue(d->device, d->queue_family, 0, &d->queue);

  if (d->import_alignment != 0) {
    d->get_host_pointer_properties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        vkGetDeviceProcAddr(d->device, "vkGetMemoryHostPointerPropertiesEXT"));
    require(d->get_host_pointer_properties != nullptr,
        "the host pointer import entry point is missing although the extension is advertised");

    //  import_pages() needs a coherent type that both the host pages and its
    //  storage buffer allow, as nothing flushes the CPU cache around a dispatch.
    //  Mali-G310 (i.MX95) offers none, so such a device copies every buffer instead.
    VkExternalMemoryBufferCreateInfo external{};
    external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &external;
    bci.size = d->import_alignment;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buffer = VK_NULL_HANDLE;
    check(vkCreateBuffer(d->device, &bci, nullptr, &buffer), "vkCreateBuffer");
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(d->device, buffer, &requirements);
    vkDestroyBuffer(d->device, buffer, nullptr);

    std::vector<unsigned char> page(2 * d->import_alignment);
    const auto address = reinterpret_cast<std::uintptr_t>(page.data());
    void *aligned = reinterpret_cast<void *>(
        (address + d->import_alignment - 1) / d->import_alignment * d->import_alignment);
    VkMemoryHostPointerPropertiesEXT host_properties{};
    host_properties.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    check(d->get_host_pointer_properties(d->device,
              VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, aligned, &host_properties),
        "vkGetMemoryHostPointerPropertiesEXT");
    if (!memory_type_with(d->phys, requirements.memoryTypeBits & host_properties.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
      d->import_alignment = 0;
      d->no_host_import = "no host-coherent memory type for imported host memory";
    }
  }
  if (d->dmabuf) {
    d->get_fd_properties = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
        vkGetDeviceProcAddr(d->device, "vkGetMemoryFdPropertiesKHR"));
    d->dmabuf = d->get_fd_properties != nullptr;
  }
  d->dmabuf_images = d->dmabuf_images && d->dmabuf;
#ifdef _WIN32
  if (d->d3d11) {
    d->get_win32_properties = reinterpret_cast<PFN_vkGetMemoryWin32HandlePropertiesKHR>(
        vkGetDeviceProcAddr(d->device, "vkGetMemoryWin32HandlePropertiesKHR"));
    d->import_win32_semaphore = reinterpret_cast<PFN_vkImportSemaphoreWin32HandleKHR>(
        vkGetDeviceProcAddr(d->device, "vkImportSemaphoreWin32HandleKHR"));
    d->d3d11 = d->get_win32_properties && d->import_win32_semaphore;
  }
#endif
  return d;
}

//  The one instance and device the process uses. A VkProgram is a member of
//  every CL operator, and AxInferenceNet builds one operator per element per
//  stream, so a device each meant an eight-stream pipeline of five CL elements
//  standing up forty of them -- forty drivers' worth of state on exactly the
//  small Arm boards this path is for. What stays per program is everything a
//  dispatch touches unsynchronised: the command pool, the fence, and the
//  kernels with their descriptor pools.
//
//  Weak, so that the device still goes away when the last operator does; the
//  pipelines here build and tear down whole graphs between runs.
std::shared_ptr<Device>
shared_device()
{
  static std::mutex mutex;
  static std::weak_ptr<Device> held;
  const std::lock_guard<std::mutex> lock(mutex);
  if (auto existing = held.lock()) {
    return existing;
  }
  auto created = create_device();
  held = created;
  return created;
}

uint32_t
find_memory_type(VkPhysicalDevice phys, uint32_t allowed, VkMemoryPropertyFlags wanted)
{
  const auto found = memory_type_with(phys, allowed, wanted);
  if (!found) {
    throw std::runtime_error("Vulkan compute: no memory type the import can use");
  }
  return *found;
}

//  The DRM fourccs a dma_buf plane can be sampled as, spelled out rather than
//  taken from drm_fourcc.h, which not every build host has. GR88 keeps R in
//  the first byte, so an NV12 chroma plane reads back as (U, V) in .rg.
constexpr uint32_t
drm_fourcc(char a, char b, char c, char d)
{
  return uint32_t(uint8_t(a)) | uint32_t(uint8_t(b)) << 8
         | uint32_t(uint8_t(c)) << 16 | uint32_t(uint8_t(d)) << 24;
}

VkFormat
plane_format(uint32_t drm_format)
{
  if (drm_format == drm_fourcc('R', '8', ' ', ' ')) {
    return VK_FORMAT_R8_UNORM;
  }
  if (drm_format == drm_fourcc('G', 'R', '8', '8')) {
    return VK_FORMAT_R8G8_UNORM;
  }
  return VK_FORMAT_UNDEFINED;
}

//  Whether a plane of this fourcc and modifier can be imported and sampled
//  here. Both questions have to be asked: a modifier can be listed for the
//  format and still not be importable from a dma_buf with that usage.
bool
device_can_sample(Device &d, uint32_t drm_format, uint64_t modifier)
{
  const VkFormat format = plane_format(drm_format);
  if (!d.dmabuf_images || format == VK_FORMAT_UNDEFINED) {
    return false;
  }
  const std::lock_guard<std::mutex> lock(d.sample_mutex);
  const auto key = std::make_pair(drm_format, modifier);
  if (const auto cached = d.can_sample.find(key); cached != d.can_sample.end()) {
    return cached->second;
  }

  VkDrmFormatModifierPropertiesListEXT list{};
  list.sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT;
  VkFormatProperties2 props{};
  props.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
  props.pNext = &list;
  vkGetPhysicalDeviceFormatProperties2(d.phys, format, &props);
  std::vector<VkDrmFormatModifierPropertiesEXT> listed(list.drmFormatModifierCount);
  list.pDrmFormatModifierProperties = listed.data();
  vkGetPhysicalDeviceFormatProperties2(d.phys, format, &props);
  bool ok = std::any_of(listed.begin(), listed.end(), [&](const auto &m) {
    return m.drmFormatModifier == modifier && m.drmFormatModifierPlaneCount == 1
           && (m.drmFormatModifierTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);
  });
  if (ok) {
    VkPhysicalDeviceImageDrmFormatModifierInfoEXT modifier_info{};
    modifier_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT;
    modifier_info.drmFormatModifier = modifier;
    modifier_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkPhysicalDeviceExternalImageFormatInfo external{};
    external.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO;
    external.pNext = &modifier_info;
    external.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkPhysicalDeviceImageFormatInfo2 info{};
    info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
    info.pNext = &external;
    info.format = format;
    info.type = VK_IMAGE_TYPE_2D;
    info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    VkExternalImageFormatProperties external_props{};
    external_props.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
    VkImageFormatProperties2 image_props{};
    image_props.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
    image_props.pNext = &external_props;
    ok = vkGetPhysicalDeviceImageFormatProperties2(d.phys, &info, &image_props) == VK_SUCCESS
         && (external_props.externalMemoryProperties.externalMemoryFeatures
             & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT);
  }
  d.can_sample.emplace(key, ok);
  return ok;
}

struct Buffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  //  Copy path only: where the driver's memory is mapped, and whether the
  //  kernel writes it and so it goes back to the caller after the dispatch.
  void *mapped = nullptr;
  bool writable = false;
  //  Copy path only: whether it holds the caller's bytes yet. A copy only the
  //  kernel's writeonly arguments reach is never filled.
  bool filled = false;
  //  Cached memory that is not coherent is flushed after the copy in and
  //  invalidated before the copy out.
  bool coherent = true;
};

//  Where a host allocation ended up inside an imported buffer. A host pointer
//  that is not page-aligned is imported from the page boundary below it, and
//  the remainder is carried here as a descriptor offset, which is what lets
//  arbitrary decoder buffers be bound without copying.
struct BoundRange {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize offset = 0;
  VkDeviceSize range = 0;
};

//  An import its owner keeps between dispatches; see VkProgram::keep_import.
//  Registered with its device's KeptImports, so whichever goes first, the
//  import or the device, frees the buffer and memory. `host` and `size` are
//  the allocation it was made for, which is the only one `bound` describes.
struct KeptImport {
  std::shared_ptr<KeptImports> registry;
  VkDevice device = VK_NULL_HANDLE;
  void *host = nullptr;
  std::size_t size = 0;
  Buffer pages;
  BoundRange bound;

  ~KeptImport()
  {
    std::lock_guard<std::mutex> lock(registry->mutex);
    if (registry->live.erase(this) != 0) {
      vkDestroyBuffer(device, pages.buffer, nullptr);
      vkFreeMemory(device, pages.memory, nullptr);
    }
  }
};

//  What one dispatch records into and binds. Each dispatch still running holds
//  its own, so the next can be recorded while the GPU works on it. The command
//  pool is per flight too: only whoever holds the flight touches it, and that
//  is a different thread once a dispatch is finished downstream.
struct Flight {
  VkCommandPool pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
  VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
  //  The clustered POD buffer, when the kernel has one.
  Buffer pod;
};

void
destroy_flight(VkDevice device, const Flight &flight)
{
  if (flight.pod.buffer != VK_NULL_HANDLE) {
    vkDestroyBuffer(device, flight.pod.buffer, nullptr);
    vkFreeMemory(device, flight.pod.memory, nullptr);
  }
  vkDestroyDescriptorPool(device, flight.descriptor_pool, nullptr);
  vkDestroyFence(device, flight.fence, nullptr);
  vkDestroyCommandPool(device, flight.pool, nullptr);
}

//  A kernel's idle flights. Shared with the dispatches out, so that one
//  finished after its kernel has gone still has somewhere to go back to.
struct Flights {
  VkDevice device = VK_NULL_HANDLE;
  std::mutex mutex;
  std::vector<Flight> idle;

  ~Flights()
  {
    for (const auto &flight : idle) {
      destroy_flight(device, flight);
    }
  }
};

} // namespace

namespace ax_utils
{

//  A kernel, its pipeline, and the arguments set on it so far. Arguments are
//  held until dispatch because the POD ones have to be gathered into one blob
//  and the descriptor set written in one go.
class VkProgram::Kernel
{
  public:
  explicit Kernel(VkDevice device)
      : device(device)
  {
  }

  //  Also runs when a build fails partway, so it frees whatever was made.
  ~Kernel()
  {
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
    vkDestroyShaderModule(device, module, nullptr);
  }

  VkDevice device;
  Reflection refl;
  VkShaderModule module = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  //  What each flight's descriptor pool holds: one set of this layout.
  std::vector<VkDescriptorPoolSize> pool_sizes;
  std::shared_ptr<Flights> flights = std::make_shared<Flights>();
  uint32_t local_x = 1, local_y = 1;

  //  Per-argument state, indexed by ordinal.
  struct Slot {
    bool set = false;
    void *host = nullptr; //  pointer arguments
    int fd = -1; //  pointer arguments given as a dma_buf
    std::size_t size = 0; //  pointer arguments
    //  Pointer arguments whose owner keeps the import. Weak, so a kernel left
    //  with its arguments set -- a dispatch that never ran -- cannot keep an
    //  import alive past its owner's release; dispatch holds it while it runs.
    std::weak_ptr<void> kept;
    bool keeps = false;
    std::vector<uint8_t> value; //  POD arguments
    std::optional<DmaBufImage> image; //  image arguments
    std::optional<D3d11Image> d3d11; //  image arguments from a D3D11 texture
  };
  std::vector<Slot> slots;

  uint32_t pod_bytes = 0;
  std::optional<uint32_t> pod_binding;
};

namespace
{
//  What one dispatch imports, which it holds until the GPU is done with it:
//  recorded into the program's own, then handed to the VkPending.
struct DispatchImports {
  VkDevice vk = VK_NULL_HANDLE;

  //  Host allocations imported for the dispatch in flight, keyed by the page
  //  they start in so that two arguments sharing a buffer import it once.
  //  Without host import, the copies standing in for them, keyed by pointer.
  //
  //  Deliberately not kept between dispatches. An import pins host pages into
  //  the GPU address space, but the caller owns that memory and frees it when
  //  it likes -- the dataset reader hands over a fresh multi-megabyte array per
  //  frame, and glibc returns allocations that size to the kernel with munmap.
  //  Caching the import then leaves the GPU holding pages the process no
  //  longer owns, and touching one loses the device: vkQueueSubmit returns
  //  VK_ERROR_DEVICE_LOST around a hundred frames in. A pooled source such as
  //  the GStreamer path never shows it, because its buffers outlive the frames.
  //
  //  Caching would need the caller to promise a buffer's lifetime, which
  //  nothing here is in a position to do, so the import is paid per dispatch.
  std::map<void *, Buffer> imports;
  //  The same, for dma_bufs, keyed by the caller's fd: the program's imports,
  //  held for the dispatch. See Impl::kept_dmabuf for why those are kept.
  std::map<int, std::shared_ptr<KeptImport>> dmabuf_imports;
  //  And for dma_buf planes bound as images, one per image argument: two
  //  planes of one frame share an fd but not a layout, so nothing is keyed.
  struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
  };
  std::vector<Image> image_imports;
  //  And for D3D11 textures, one per texture, since both planes are views of
  //  one image; with the fences their copies signal, imported for the one
  //  dispatch as timeline semaphores its submit waits on.
  struct D3d11Import {
    void *texture = nullptr;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView views[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
  };
  std::vector<D3d11Import> d3d11_imports;
  struct D3d11Wait {
    void *fence = nullptr;
    uint64_t value = 0;
    VkSemaphore semaphore = VK_NULL_HANDLE;
  };
  std::vector<D3d11Wait> d3d11_waits;
  void forget_import(std::map<void *, Buffer>::iterator it)
  {
    vkDestroyBuffer(vk, it->second.buffer, nullptr);
    vkFreeMemory(vk, it->second.memory, nullptr);
    imports.erase(it);
  }

  //  Releases everything imported for the dispatch that has just finished.
  void release_imports()
  {
    while (!imports.empty()) {
      forget_import(imports.begin());
    }
    dmabuf_imports.clear();
    for (const auto &image : image_imports) {
      vkDestroyImageView(vk, image.view, nullptr);
      vkDestroyImage(vk, image.image, nullptr);
      vkFreeMemory(vk, image.memory, nullptr);
    }
    image_imports.clear();
    for (const auto &imported : d3d11_imports) {
      for (const auto view : imported.views) {
        vkDestroyImageView(vk, view, nullptr);
      }
      vkDestroyImage(vk, imported.image, nullptr);
      vkFreeMemory(vk, imported.memory, nullptr);
    }
    d3d11_imports.clear();
    for (const auto &wait : d3d11_waits) {
      vkDestroySemaphore(vk, wait.semaphore, nullptr);
    }
    d3d11_waits.clear();
  }

  //  After the dispatch has finished: hand the kernel's output back. True when
  //  there was a copy to hand back.
  bool copy_out()
  {
    bool copied = false;
    for (auto &[host, copy] : imports) {
      if (copy.mapped != nullptr && copy.writable) {
        copied = true;
        if (!copy.coherent) {
          const VkMappedMemoryRange range{ VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            nullptr, copy.memory, 0, VK_WHOLE_SIZE };
          check(vkInvalidateMappedMemoryRanges(vk, 1, &range), "vkInvalidateMappedMemoryRanges");
        }
        std::memcpy(host, copy.mapped, copy.size);
      }
    }
    return copied;
  }
};
} // namespace

struct VkProgram::Impl : DispatchImports {
  Ax::Logger &logger;
  std::shared_ptr<Device> device;
  std::vector<std::unique_ptr<Kernel>> kernels;
  std::map<std::pair<std::string, std::string>, Kernel *> by_source;
  //  The sampler every image argument is bound with. texelFetch ignores its
  //  filtering, but a combined image sampler descriptor still needs one.
  VkSampler sampler = VK_NULL_HANDLE;
  //  The two timestamps around a timed dispatch, made on the first one.
  VkQueryPool timestamps = VK_NULL_HANDLE;
  //  The dma_bufs this program has imported, the most recently bound first;
  //  see kept_dmabuf. `binds` counts every dma_buf bind, to age them by.
  struct KeptDmaBuf {
    uint64_t inode = 0;
    uint64_t last_bound = 0;
    std::shared_ptr<KeptImport> import;
  };
  std::list<KeptDmaBuf> kept_dmabufs;
  uint64_t binds = 0;
  std::size_t dmabuf_imports_made = 0;

  explicit Impl(Ax::Logger &log)
      : logger(log),
        device(shared_device())
  {
    vk = device->device;
    std::call_once(device->host_import_logged, [&] {
      if (!device->no_host_import.empty()) {
        logger(AX_INFO)
            << "Vulkan compute: " << device->name
            << " cannot import host memory (" << device->no_host_import
            << "), so buffers are copied to and from the device" << std::endl;
      }
    });
    logger(AX_INFO)
        << "Vulkan compute: using " << device->name << ", "
        << (device->import_alignment ?
                   "host pointer alignment " + std::to_string(device->import_alignment) :
                   std::string("copying buffers"))
        << ", " << (device->fp16 ? "half precision" : "single precision only")
        << std::endl;
  }

  ~Impl()
  {
    //  A dispatch still out may be running the pipelines and sampler that go
    //  with this program; what it binds is its own and goes when it does.
    {
      const std::lock_guard<std::mutex> lock(device->queue_mutex);
      vkQueueWaitIdle(device->queue);
    }
    release_imports();
    if (sampler != VK_NULL_HANDLE) {
      vkDestroySampler(device->device, sampler, nullptr);
    }
    if (timestamps != VK_NULL_HANDLE) {
      vkDestroyQueryPool(device->device, timestamps, nullptr);
    }
  }

  VkQueryPool timestamp_pool()
  {
    if (timestamps == VK_NULL_HANDLE) {
      VkQueryPoolCreateInfo qci{};
      qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qci.queryCount = 2;
      check(vkCreateQueryPool(device->device, &qci, nullptr, &timestamps), "vkCreateQueryPool");
    }
    return timestamps;
  }

  //  The interval between the two timestamps of the dispatch that has just
  //  finished, or nothing when the device did not write them in order.
  std::optional<uint64_t> read_timestamps()
  {
    uint64_t stamps[2] = {};
    if (vkGetQueryPoolResults(device->device, timestamps, 0, 2, sizeof(stamps),
            stamps, sizeof(stamps[0]), VK_QUERY_RESULT_64_BIT)
        != VK_SUCCESS) {
      return std::nullopt;
    }
    const auto bits = device->timestamp_valid_bits;
    const uint64_t mask = bits >= 64 ? ~uint64_t{ 0 } : (uint64_t{ 1 } << bits) - 1;
    const uint64_t start = stamps[0] & mask, end = stamps[1] & mask;
    if (end < start) {
      return std::nullopt;
    }
    return static_cast<uint64_t>(static_cast<double>(end - start) * device->timestamp_period);
  }

  //  Wraps a host allocation in a VkBuffer with no copy, which is the whole
  //  point of this path: the allocators in this tree already page-align their
  //  buffers so that OpenCL can map them without copying.
  //
  //  Decoder buffers are not page-aligned, though, so the import starts at the
  //  page boundary below the pointer and the remainder becomes a descriptor
  //  offset. That offset still has to satisfy minStorageBufferOffsetAlignment,
  //  which is 4 to 16 bytes on the drivers here against the 64-byte alignment
  //  the decoder actually produces.
  bool can_import(const void *host, std::size_t size) const
  {
    if (host == nullptr || size == 0) {
      return false;
    }
    if (device->import_alignment == 0) {
      return true; //  copied, which works from any address
    }
    const auto address = reinterpret_cast<std::uintptr_t>(host);
    const auto offset = address % device->import_alignment;
    return device->storage_offset_alignment == 0
           || offset % device->storage_offset_alignment == 0;
  }

  //  Whether `host` is bound over its own pages rather than copied: the device
  //  imports host memory, and a descriptor offset can reach the address.
  bool imports_in_place(const void *host, std::size_t size) const
  {
    return device->import_alignment != 0 && can_import(host, size);
  }

  BoundRange import_host(void *host, std::size_t size, bool writable, bool readable)
  {
    //  An address no descriptor offset can reach -- a numpy view cropped
    //  some rows in -- is copied instead, which works from any address.
    if (!imports_in_place(host, size)) {
      return copy_in(host, size, writable, readable);
    }

    const auto run = page_run(host, size);
    const auto found = imports.find(run.base);
    if (found != imports.end() && found->second.size >= run.needed) {
      return { found->second.buffer, run.offset, size };
    }
    if (found != imports.end()) {
      //  The same page, but a longer run than last time: replace it.
      {
        const std::lock_guard<std::mutex> lock(device->queue_mutex);
        check(vkQueueWaitIdle(device->queue), "vkQueueWaitIdle");
      }
      forget_import(found);
    }

    const auto out = import_pages(run);
    imports.emplace(run.base, out);
    return { out.buffer, run.offset, size };
  }

  //  The page-aligned run a host allocation is imported as: the page it starts
  //  in, how far into that page it begins, and the length in whole pages.
  struct PageRun {
    void *base;
    VkDeviceSize offset;
    VkDeviceSize needed;
  };

  PageRun page_run(void *host, std::size_t size) const
  {
    const std::size_t alignment = device->import_alignment;
    const auto address = reinterpret_cast<std::uintptr_t>(host);
    const auto offset = address % alignment;
    return { reinterpret_cast<void *>(address - offset), offset,
      (offset + size + alignment - 1) / alignment * alignment };
  }

  //  A VkBuffer over the host pages of `run`, with no copy.
  Buffer import_pages(const PageRun &run)
  {
    void *base = run.base;
    const VkDeviceSize needed = run.needed;
    Buffer out;
    out.size = needed;

    VkExternalMemoryBufferCreateInfo external{};
    external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &external;
    bci.size = needed;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device->device, &bci, nullptr, &out.buffer), "vkCreateBuffer");
    //  Whatever was made is freed again if a step below throws, so a failed
    //  import leaves nothing behind for a caller that retries every frame.
    struct Undo {
      VkDevice device;
      Buffer &made;
      bool done = false;
      ~Undo()
      {
        if (!done) {
          vkFreeMemory(device, made.memory, nullptr);
          vkDestroyBuffer(device, made.buffer, nullptr);
        }
      }
    } undo{ device->device, out };

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device->device, out.buffer, &requirements);

    VkMemoryHostPointerPropertiesEXT host_properties{};
    host_properties.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    check(device->get_host_pointer_properties(device->device,
              VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, base, &host_properties),
        "vkGetMemoryHostPointerPropertiesEXT");

    VkImportMemoryHostPointerInfoEXT import{};
    import.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import.pHostPointer = base;
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &import;
    mai.allocationSize = needed;
    mai.memoryTypeIndex = find_memory_type(device->phys,
        requirements.memoryTypeBits & host_properties.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    check(vkAllocateMemory(device->device, &mai, nullptr, &out.memory), "vkAllocateMemory");
    check(vkBindBufferMemory(device->device, out.buffer, out.memory, 0), "vkBindBufferMemory");
    undo.done = true;
    return out;
  }

  //  The slower path, for a device that cannot import host memory: the
  //  argument is bound to memory the driver allocates, filled from the caller's
  //  buffer now and, when the kernel writes it, copied back after the dispatch.
  //  Released with the imports, so it is paid per dispatch like them.
  BoundRange copy_in(void *host, std::size_t size, bool writable, bool readable)
  {
    require(host != nullptr && size != 0, "an empty buffer cannot be bound");
    const auto found = imports.find(host);
    if (found != imports.end() && found->second.size >= size) {
      found->second.writable |= writable;
      //  Unfilled when an earlier argument was writeonly or a longer binding
      //  replaced the copy. dispatch() binds every argument again, so this
      //  fills it whichever came first.
      if (readable && !found->second.filled) {
        fill_copy(found->second, host);
      }
      return { found->second.buffer, 0, size };
    }
    if (found != imports.end()) {
      //  The same buffer bound again at a longer run: replace the copy.
      writable |= found->second.writable;
      forget_import(found);
    }

    Buffer out;
    out.size = size;
    out.writable = writable;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device->device, &bci, nullptr, &out.buffer), "vkCreateBuffer");
    //  In the map from here on, so a throw below still frees what was made.
    auto &held = imports.emplace(host, out).first->second;

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device->device, held.buffer, &requirements);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = requirements.size;
    //  A written copy is read back by the CPU, and the coherent memory some
    //  drivers offer is uncached -- on Mali that read was half the dispatch.
    //  So a written copy prefers cached memory where there is some.
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(device->phys, &props);
    mai.memoryTypeIndex = props.memoryTypeCount;
    if (writable) {
      for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        const auto flags = props.memoryTypes[i].propertyFlags;
        if ((requirements.memoryTypeBits & (1u << i)) && (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            && (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
          mai.memoryTypeIndex = i;
          held.coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
          break;
        }
      }
    }
    if (mai.memoryTypeIndex == props.memoryTypeCount) {
      mai.memoryTypeIndex = find_memory_type(device->phys, requirements.memoryTypeBits,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    check(vkAllocateMemory(device->device, &mai, nullptr, &held.memory), "vkAllocateMemory");
    check(vkBindBufferMemory(device->device, held.buffer, held.memory, 0), "vkBindBufferMemory");
    //  Freeing the memory unmaps it, so it stays mapped until then. Mapped whole,
    //  so a flush or invalidate of VK_WHOLE_SIZE is valid on any atom size.
    check(vkMapMemory(device->device, held.memory, 0, VK_WHOLE_SIZE, 0, &held.mapped),
        "vkMapMemory");
    if (readable) {
      fill_copy(held, host);
    }
    return { held.buffer, 0, size };
  }

  //  Copies the caller's bytes into a copy, where the kernel will read them.
  void fill_copy(Buffer &copy, const void *host)
  {
    std::memcpy(copy.mapped, host, copy.size);
    if (!copy.coherent) {
      const VkMappedMemoryRange range{ VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        nullptr, copy.memory, 0, VK_WHOLE_SIZE };
      check(vkFlushMappedMemoryRanges(device->device, 1, &range), "vkFlushMappedMemoryRanges");
    }
    copy.filled = true;
  }

  //  Wraps a whole dma_buf in a VkBuffer with no copy. Unlike host memory it
  //  needs no page arithmetic: a dma_buf is its own allocation, starting at 0.
  BoundRange import_dmabuf(int fd, std::size_t size)
  {
    require(device->dmabuf, "this device cannot import a dma_buf");
    auto found = dmabuf_imports.find(fd);
    if (found == dmabuf_imports.end()) {
      found = dmabuf_imports.emplace(fd, kept_dmabuf(fd)).first;
    }
    const auto &pages = found->second->pages;
    require(size <= pages.size, "the dma_buf holds " + std::to_string(pages.size) + " bytes where the frame needs "
                                    + std::to_string(size));
    return { pages.buffer, 0, size };
  }

  //  Importing a dma_buf costs about as much as the dispatch that reads it on
  //  Mali, and a decoder hands the same few back frame after frame, but in a
  //  new GstMemory each time, so there is no owner to keep the import with. The
  //  program keeps it instead, one bound for every stream that goes through it,
  //  keyed by inode rather than by fd number, which a producer may close
  //  and reuse for another dma_buf. An import holds a reference to its dma_buf,
  //  so the dma_buf, and with it the inode, cannot go while the import is kept.
  //  That also keeps its memory past its producer, so only the most recently
  //  bound are kept: more than a decoder cycles through, as round-robin over
  //  one more than are kept never finds one; mppvideodec runs about 32 ahead of
  //  an inference pipeline. One not bound for a while, such as a pool replaced
  //  on a resolution change, goes back sooner.
  std::shared_ptr<KeptImport> kept_dmabuf(int fd)
  {
    constexpr std::size_t most_kept = 64;
    ++binds;
    const auto inode = dmabuf_identity(fd);
    if (!inode) {
      return import_kept(fd);
    }
    auto hit = std::find_if(kept_dmabufs.begin(), kept_dmabufs.end(),
        [&](const auto &entry) { return entry.inode == *inode; });
    if (hit != kept_dmabufs.end()) {
      kept_dmabufs.splice(kept_dmabufs.begin(), kept_dmabufs, hit);
    } else {
      kept_dmabufs.push_front({ *inode, 0, import_kept(fd) });
    }
    kept_dmabufs.front().last_bound = binds;
    while (kept_dmabufs.size() > most_kept
           || kept_dmabufs.back().last_bound + 2 * most_kept < binds) {
      kept_dmabufs.pop_back();
    }
    return kept_dmabufs.front().import;
  }

  std::shared_ptr<KeptImport> import_kept(int fd)
  {
    auto kept = std::make_shared<KeptImport>();
    kept->registry = device->kept_imports;
    kept->device = device->device;
    kept->pages = import_whole_dmabuf(fd);
    kept->size = kept->pages.size;
    kept->bound = { kept->pages.buffer, 0, kept->pages.size };
    {
      std::lock_guard<std::mutex> registered(kept->registry->mutex);
      kept->registry->live.emplace(
          kept.get(), std::pair{ kept->pages.buffer, kept->pages.memory });
    }
    ++dmabuf_imports_made;
    return kept;
  }

  static VkDeviceSize dmabuf_size(int fd)
  {
    const off_t payload = lseek(fd, 0, SEEK_END);
    require(payload >= 0, std::string("cannot size the dma_buf: ") + strerror(errno));
    return static_cast<VkDeviceSize>(payload);
  }

  //  Imports a duplicate of fd, which a successful import owns. NVIDIA's Tegra
  //  driver (L4T R36.4) fails vkGetMemoryFdPropertiesKHR for an fd above 85 and
  //  can report a type that will not import below it, yet imports the dma_buf
  //  with another type the resource allows. Those are tried after the reported
  //  ones, but only on NVIDIA's driver or when the query failed.
  VkDeviceMemory import_dmabuf_memory(
      int fd, uint32_t allowed, VkDeviceSize size, const void *next)
  {
    VkMemoryFdPropertiesKHR fd_properties{};
    fd_properties.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    const VkResult queried = device->get_fd_properties(device->device,
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fd_properties);
    const uint32_t reported
        = queried == VK_SUCCESS ? allowed & fd_properties.memoryTypeBits : 0;
    const uint32_t unreported
        = queried != VK_SUCCESS || device->nvidia ? allowed & ~reported : 0;
    VkResult allocated = VK_SUCCESS;
    for (const uint32_t types : { reported, unreported }) {
      for (uint32_t type = 0; type < 32; ++type) {
        if (!(types & (1u << type))) {
          continue;
        }
        const int dup = dup_fd(fd);
        require(dup >= 0,
            std::string("cannot duplicate the dma_buf fd: ") + strerror(errno));
        VkImportMemoryFdInfoKHR import{};
        import.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
        import.pNext = next;
        import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        import.fd = dup;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &import;
        mai.allocationSize = size;
        mai.memoryTypeIndex = type;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        allocated = vkAllocateMemory(device->device, &mai, nullptr, &memory);
        if (allocated == VK_SUCCESS) {
          return memory;
        }
        close(dup);
      }
    }
    std::string why = allocated == VK_SUCCESS ?
                          "no memory type the import can use" :
                          "vkAllocateMemory failed with VkResult "
                              + std::to_string(static_cast<int>(allocated));
    if (queried != VK_SUCCESS) {
      why += ", after vkGetMemoryFdPropertiesKHR failed with VkResult "
             + std::to_string(static_cast<int>(queried));
    }
    throw std::runtime_error("Vulkan compute: " + why);
  }

  Buffer import_whole_dmabuf(int fd)
  {
    Buffer out;
    out.size = dmabuf_size(fd);
    VkExternalMemoryBufferCreateInfo external{};
    external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &external;
    bci.size = out.size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device->device, &bci, nullptr, &out.buffer), "vkCreateBuffer");

    try {
      VkMemoryRequirements requirements{};
      vkGetBufferMemoryRequirements(device->device, out.buffer, &requirements);
      require(requirements.size <= out.size,
          "the dma_buf holds " + std::to_string(out.size) + " bytes where this device needs "
              + std::to_string(requirements.size) + " to bind it");
      //  A successful import takes ownership of the fd, but this one belongs
      //  to the caller's GstMemory, so the import is given a duplicate --
      //  dmabuf_import() does the same for OpenCL.
      out.memory = import_dmabuf_memory(
          fd, requirements.memoryTypeBits, requirements.size, nullptr);
      check(vkBindBufferMemory(device->device, out.buffer, out.memory, 0), "vkBindBufferMemory");
    } catch (...) {
      vkDestroyBuffer(device->device, out.buffer, nullptr);
      if (out.memory != VK_NULL_HANDLE) {
        vkFreeMemory(device->device, out.memory, nullptr);
      }
      throw;
    }

    return out;
  }

  //  Wraps one dma_buf plane in a VkImage laid out as its modifier says, with
  //  no copy: the sampler reads through the tiling, which a buffer cannot.
  VkImageView import_image(const VkProgram::DmaBufImage &plane)
  {
    require(device_can_sample(*device, plane.drm_format, plane.modifier),
        "this device cannot sample a dma_buf plane of DRM format "
            + std::to_string(plane.drm_format) + " with modifier "
            + std::to_string(plane.modifier));
    const VkFormat format = plane_format(plane.drm_format);
    //  In the list from here on, so a throw below still frees what was made.
    auto &held = image_imports.emplace_back();

    //  The plane's offset goes to the memory binding instead: Mali refuses
    //  an explicit layout whose offset is not 0.
    VkSubresourceLayout layout{};
    layout.rowPitch = plane.pitch;
    VkImageDrmFormatModifierExplicitCreateInfoEXT explicit_modifier{};
    explicit_modifier.sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT;
    explicit_modifier.drmFormatModifier = plane.modifier;
    explicit_modifier.drmFormatModifierPlaneCount = 1;
    explicit_modifier.pPlaneLayouts = &layout;
    VkExternalMemoryImageCreateInfo external{};
    external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
    external.pNext = &explicit_modifier;
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.pNext = &external;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = { static_cast<uint32_t>(plane.width),
      static_cast<uint32_t>(plane.height), 1 };
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(vkCreateImage(device->device, &ici, nullptr, &held.image), "vkCreateImage");

    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device->device, held.image, &requirements);
    require(plane.offset % requirements.alignment == 0,
        "a dma_buf plane at offset " + std::to_string(plane.offset)
            + " is not aligned to the " + std::to_string(requirements.alignment)
            + " bytes this device binds an image at");
    //  The image is bound at the plane's offset, so its memory, the padded
    //  plane included, must end within the dma_buf.
    const VkDeviceSize size = dmabuf_size(plane.fd);
    require(plane.offset + requirements.size <= size,
        "a " + std::to_string(plane.width) + "x" + std::to_string(plane.height)
            + " dma_buf plane with pitch " + std::to_string(plane.pitch)
            + " and modifier " + std::to_string(plane.modifier) + " needs "
            + std::to_string(requirements.size) + " bytes from offset "
            + std::to_string(plane.offset) + ", past the end of its "
            + std::to_string(size) + "-byte dma_buf");

    //  Given a duplicate, as import_whole_dmabuf is. Dedicated only at offset
    //  0, since a dedicated allocation can only be bound there.
    VkMemoryDedicatedAllocateInfo dedicated{};
    dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    dedicated.image = held.image;
    held.memory = import_dmabuf_memory(plane.fd, requirements.memoryTypeBits,
        plane.offset + requirements.size, plane.offset == 0 ? &dedicated : nullptr);
    check(vkBindImageMemory(device->device, held.image, held.memory, plane.offset),
        "vkBindImageMemory");

    VkImageViewCreateInfo vci{};
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image = held.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    check(vkCreateImageView(device->device, &vci, nullptr, &held.view), "vkCreateImageView");
    return held.view;
  }

  //  One plane of a shared D3D11 NV12 texture, as a view of its import: the
  //  driver refuses a decoder's texture array, so the producer copies each
  //  frame into a texture of its own first, and the fence says when.
  VkImageView import_d3d11_plane(const VkProgram::D3d11Image &plane)
  {
#ifdef _WIN32
    require(device->d3d11, "this device cannot import a D3D11 texture");
    auto found = std::find_if(d3d11_imports.begin(), d3d11_imports.end(),
        [&](const D3d11Import &imported) {
          return imported.texture == plane.texture;
        });
    if (found == d3d11_imports.end()) {
      //  In the list from here on, so a throw below still frees what was made.
      auto &held = d3d11_imports.emplace_back();
      held.texture = plane.texture;
      VkExternalMemoryImageCreateInfo external{};
      external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
      external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT;
      VkImageCreateInfo ici{};
      ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
      ici.pNext = &external;
      //  Mutable, so each plane can be viewed in a format of its own.
      ici.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
      ici.imageType = VK_IMAGE_TYPE_2D;
      ici.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
      ici.extent = { static_cast<uint32_t>(plane.texture_width),
        static_cast<uint32_t>(plane.texture_height), 1 };
      ici.mipLevels = 1;
      ici.arrayLayers = 1;
      ici.samples = VK_SAMPLE_COUNT_1_BIT;
      ici.tiling = VK_IMAGE_TILING_OPTIMAL;
      ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
      ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      check(vkCreateImage(device->device, &ici, nullptr, &held.image), "vkCreateImage");
      VkMemoryWin32HandlePropertiesKHR handle_properties{};
      handle_properties.sType = VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR;
      check(device->get_win32_properties(device->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT,
                plane.texture, &handle_properties),
          "vkGetMemoryWin32HandlePropertiesKHR");
      VkMemoryRequirements requirements{};
      vkGetImageMemoryRequirements(device->device, held.image, &requirements);
      //  Dedicated, as an imported D3D11 texture must be.
      VkMemoryDedicatedAllocateInfo dedicated{};
      dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
      dedicated.image = held.image;
      VkImportMemoryWin32HandleInfoKHR import{};
      import.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR;
      import.pNext = &dedicated;
      import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT;
      import.handle = plane.texture;
      VkMemoryAllocateInfo mai{};
      mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      mai.pNext = &import;
      mai.allocationSize = requirements.size;
      mai.memoryTypeIndex = find_memory_type(device->phys,
          requirements.memoryTypeBits & handle_properties.memoryTypeBits, 0);
      check(vkAllocateMemory(device->device, &mai, nullptr, &held.memory), "vkAllocateMemory");
      check(vkBindImageMemory(device->device, held.image, held.memory, 0), "vkBindImageMemory");
      for (int i = 0; i < 2; ++i) {
        VkImageViewCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = held.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = i == 0 ? VK_FORMAT_R8_UNORM : VK_FORMAT_R8G8_UNORM;
        vci.subresourceRange
            = { static_cast<VkImageAspectFlags>(
                    i == 0 ? VK_IMAGE_ASPECT_PLANE_0_BIT : VK_IMAGE_ASPECT_PLANE_1_BIT),
                0, 1, 0, 1 };
        check(vkCreateImageView(device->device, &vci, nullptr, &held.views[i]),
            "vkCreateImageView");
      }
      found = std::prev(d3d11_imports.end());
    }
    //  Each fence once, at the latest value any plane waits for.
    auto wait = std::find_if(d3d11_waits.begin(), d3d11_waits.end(),
        [&](const D3d11Wait &w) { return w.fence == plane.fence; });
    if (wait != d3d11_waits.end()) {
      wait->value = std::max(wait->value, plane.fence_value);
    } else {
      auto &added = d3d11_waits.emplace_back();
      added.fence = plane.fence;
      added.value = plane.fence_value;
      VkSemaphoreTypeCreateInfo type{};
      type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
      type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
      VkSemaphoreCreateInfo sci{};
      sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      sci.pNext = &type;
      check(vkCreateSemaphore(device->device, &sci, nullptr, &added.semaphore),
          "vkCreateSemaphore");
      VkImportSemaphoreWin32HandleInfoKHR isi{};
      isi.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR;
      isi.semaphore = added.semaphore;
      //  A D3D11 fence is a D3D12 one underneath.
      isi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
      isi.handle = plane.fence;
      check(device->import_win32_semaphore(device->device, &isi),
          "vkImportSemaphoreWin32HandleKHR");
    }
    return found->views[plane.plane];
#else
    (void) plane;
    throw std::runtime_error("a D3D11 texture can only be imported on Windows");
#endif
  }

  VkSampler image_sampler()
  {
    if (sampler == VK_NULL_HANDLE) {
      VkSamplerCreateInfo sci{};
      sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
      sci.magFilter = VK_FILTER_NEAREST;
      sci.minFilter = VK_FILTER_NEAREST;
      sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      check(vkCreateSampler(device->device, &sci, nullptr, &sampler), "vkCreateSampler");
    }
    return sampler;
  }

  //  Imports a pointer argument, whichever kind it was given as. A dma_buf is
  //  bound in place, never copied, so only host memory needs the access flags.
  BoundRange import_slot(const Kernel::Slot &slot, bool writable, bool readable)
  {
    return slot.fd >= 0 ? import_dmabuf(slot.fd, slot.size) :
                          import_host(slot.host, slot.size, writable, readable);
  }

  Buffer create_uniform_buffer(uint32_t bytes)
  {
    Buffer out;
    out.size = bytes;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device->device, &bci, nullptr, &out.buffer), "vkCreateBuffer");

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device->device, out.buffer, &requirements);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = requirements.size;
    mai.memoryTypeIndex = find_memory_type(device->phys, requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    check(vkAllocateMemory(device->device, &mai, nullptr, &out.memory), "vkAllocateMemory");
    check(vkBindBufferMemory(device->device, out.buffer, out.memory, 0), "vkBindBufferMemory");
    return out;
  }

  //  An idle flight of this kernel's, or a new one when every one is out.
  Flight take_flight(Kernel &kernel)
  {
    {
      const std::lock_guard<std::mutex> lock(kernel.flights->mutex);
      if (!kernel.flights->idle.empty()) {
        Flight flight = kernel.flights->idle.back();
        kernel.flights->idle.pop_back();
        return flight;
      }
    }
    Flight flight;
    try {
      VkCommandPoolCreateInfo pci{};
      pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
      pci.queueFamilyIndex = device->queue_family;
      check(vkCreateCommandPool(device->device, &pci, nullptr, &flight.pool),
          "vkCreateCommandPool");

      VkCommandBufferAllocateInfo cbai{};
      cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      cbai.commandPool = flight.pool;
      cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cbai.commandBufferCount = 1;
      check(vkAllocateCommandBuffers(device->device, &cbai, &flight.cmd),
          "vkAllocateCommandBuffers");

      VkFenceCreateInfo fci{};
      fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      check(vkCreateFence(device->device, &fci, nullptr, &flight.fence), "vkCreateFence");

      VkDescriptorPoolCreateInfo dpci{};
      dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      dpci.maxSets = 1;
      dpci.poolSizeCount = static_cast<uint32_t>(kernel.pool_sizes.size());
      dpci.pPoolSizes = kernel.pool_sizes.data();
      check(vkCreateDescriptorPool(device->device, &dpci, nullptr, &flight.descriptor_pool),
          "vkCreateDescriptorPool");

      VkDescriptorSetAllocateInfo dsai{};
      dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      dsai.descriptorPool = flight.descriptor_pool;
      dsai.descriptorSetCount = 1;
      dsai.pSetLayouts = &kernel.set_layout;
      check(vkAllocateDescriptorSets(device->device, &dsai, &flight.descriptor_set),
          "vkAllocateDescriptorSets");

      if (kernel.pod_binding) {
        flight.pod = create_uniform_buffer((kernel.pod_bytes + 15) / 16 * 16);
      }
    } catch (...) {
      destroy_flight(device->device, flight);
      throw;
    }
    return flight;
  }
};

//  Everything one dispatch binds, held from its submit until the GPU is done
//  and its output is back where the caller reads it.
class VkPending
{
  public:
  ~VkPending()
  {
    const std::lock_guard<std::mutex> lock(mutex);
    if (done || flight.cmd == VK_NULL_HANDLE) {
      //  Finished already, or take_flight threw before anything was held.
      return;
    }
    //  A fence wait that threw leaves the submission running, and freeing an
    //  import then hands back memory the device is still reading.
    if (submitted) {
      const std::lock_guard<std::mutex> queue_lock(device->queue_mutex);
      vkQueueWaitIdle(device->queue);
    }
    //  A throw while recording leaves the buffer recording, which the next
    //  begin on this flight would not accept.
    vkResetCommandBuffer(flight.cmd, 0);
    release();
  }

  //  `timing`, when given, gets whether the output was copied back and what
  //  that took.
  void wait(VkProgram::DispatchTiming *timing = nullptr)
  {
    const std::lock_guard<std::mutex> lock(mutex);
    if (done) {
      return;
    }
    check(vkWaitForFences(device->device, 1, &flight.fence, VK_TRUE, UINT64_MAX),
        "vkWaitForFences");
    submitted = false;
    const auto copy_start = timing ? std::chrono::steady_clock::now() :
                                     std::chrono::steady_clock::time_point{};
    const bool copied = imports.copy_out();
    if (timing) {
      timing->output_copied = copied;
      if (copied) {
        timing->copy_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - copy_start)
                              .count();
      }
    }
    release();
  }

  //  Declared first, so it outlives everything below that it frees.
  std::shared_ptr<Device> device;
  std::shared_ptr<Flights> home;
  Flight flight;
  DispatchImports imports;
  std::vector<std::shared_ptr<void>> kept;
  bool submitted = false;

  private:
  void release()
  {
    imports.release_imports();
    kept.clear();
    {
      const std::lock_guard<std::mutex> lock(home->mutex);
      home->idle.push_back(flight);
    }
    done = true;
  }

  std::mutex mutex;
  bool done = false;
};

void
VkPendingList::add(std::shared_ptr<VkPending> dispatch)
{
  const std::lock_guard<std::mutex> lock(mutex);
  pending.push_back(std::move(dispatch));
}

void
VkPendingList::finish()
{
  //  Held across the waits: a second reader must not find the list empty
  //  while the first is still waiting for the output.
  const std::lock_guard<std::mutex> lock(mutex);
  for (const auto &dispatch : pending) {
    dispatch->wait();
  }
  pending.clear();
}

void
VkPendingList::clear()
{
  const std::lock_guard<std::mutex> lock(mutex);
  //  Another buffer's list can hold the same dispatch, so dropping it here
  //  would not wait for it.
  for (const auto &dispatch : pending) {
    try {
      dispatch->wait();
    } catch (const std::exception &) {
      //  The device failed; the last holder's destructor waits for the queue.
    }
  }
  pending.clear();
}

bool
VkPendingList::empty()
{
  const std::lock_guard<std::mutex> lock(mutex);
  return pending.empty();
}

VkProgram::VkProgram(Ax::Logger &logger)
    : impl(std::make_unique<Impl>(logger))
{
}

VkProgram::~VkProgram() = default;

std::size_t
VkProgram::import_alignment() const
{
  return impl->device->import_alignment;
}

std::pair<uint32_t, uint32_t>
VkProgram::workgroup_size() const
{
  return { impl->device->workgroup_x, impl->device->workgroup_y };
}

bool
VkProgram::has_fp16() const
{
  return impl->device->fp16;
}

VkProgram::Kernel &
VkProgram::build_kernel_from_source(const std::string &source, const std::string &kernel_name)
{
  const auto key = std::make_pair(source, kernel_name);
  const auto cached = impl->by_source.find(key);
  if (cached != impl->by_source.end()) {
    return *cached->second;
  }

  const auto &spv = spirv_for(source, impl->logger);
  //  A GLSL module holds one kernel and states its layout in the standard
  //  decorations.
  const auto all = std::vector<Reflection>{ parse_glsl_reflection(spv) };

  auto kernel = std::make_unique<Kernel>(impl->device->device);
  bool found = false;
  for (const auto &candidate : all) {
    if (candidate.kernel_name == kernel_name) {
      kernel->refl = candidate;
      found = true;
      break;
    }
  }
  require(found, "the module has no kernel called " + kernel_name);
  const Reflection &refl = kernel->refl;
  kernel->slots.resize(refl.num_args);

  auto *device = impl->device.get();

  //  One binding per pointer or image argument, plus one for the uniform block
  //  holding the by-value arguments.
  std::map<uint32_t, VkDescriptorType> bindings;
  for (const auto &arg : refl.args) {
    const VkDescriptorType type
        = arg.kind == ReflArgumentStorageBuffer ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER :
          arg.is_image() ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER :
                           VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    const auto existing = bindings.find(arg.binding);
    require(existing == bindings.end() || existing->second == type,
        "binding " + std::to_string(arg.binding) + " is wanted as two descriptor types");
    bindings[arg.binding] = type;
    if (arg.is_pod()) {
      kernel->pod_binding = arg.binding;
      kernel->pod_bytes = std::max(kernel->pod_bytes, arg.offset + arg.size);
    }
  }

  std::vector<VkDescriptorSetLayoutBinding> layout_bindings;
  for (const auto &[binding, type] : bindings) {
    VkDescriptorSetLayoutBinding b{};
    b.binding = binding;
    b.descriptorType = type;
    b.descriptorCount = 1;
    b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    layout_bindings.push_back(b);
  }
  VkDescriptorSetLayoutCreateInfo slci{};
  slci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  slci.bindingCount = static_cast<uint32_t>(layout_bindings.size());
  slci.pBindings = layout_bindings.data();
  check(vkCreateDescriptorSetLayout(device->device, &slci, nullptr, &kernel->set_layout),
      "vkCreateDescriptorSetLayout");

  VkPipelineLayoutCreateInfo plci{};
  plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &kernel->set_layout;
  plci.pushConstantRangeCount = 0;
  check(vkCreatePipelineLayout(device->device, &plci, nullptr, &kernel->pipeline_layout),
      "vkCreatePipelineLayout");

  VkShaderModuleCreateInfo smci{};
  smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smci.codeSize = spv.size() * sizeof(uint32_t);
  smci.pCode = spv.data();
  check(vkCreateShaderModule(device->device, &smci, nullptr, &kernel->module),
      "vkCreateShaderModule");

  //  The dispatch is counted in whole groups, so local_x and local_y must be
  //  what the pipeline runs: the device's workgroup for a kernel that leaves
  //  it to the host, otherwise the size baked into the GLSL. A disagreement
  //  would silently run the kernel over the wrong part of the image.
  kernel->local_x = refl.sized_by_host ? device->workgroup_x : refl.local_size[0];
  kernel->local_y = refl.sized_by_host ? device->workgroup_y : refl.local_size[1];
  require(kernel->local_x >= 1 && kernel->local_y >= 1
              && kernel->local_x * kernel->local_y <= device->max_workgroup_invocations,
      "the kernel asks for a workgroup larger than the device allows");

  VkComputePipelineCreateInfo cpci{};
  cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = kernel->module;
  cpci.stage.pName = refl.kernel_name.c_str();
  const uint32_t workgroup[2] = { kernel->local_x, kernel->local_y };
  const VkSpecializationMapEntry entries[2]
      = { { 0, 0, sizeof(uint32_t) }, { 1, sizeof(uint32_t), sizeof(uint32_t) } };
  const VkSpecializationInfo specialization{ 2, entries, sizeof(workgroup), workgroup };
  if (refl.sized_by_host) {
    cpci.stage.pSpecializationInfo = &specialization;
  }
  cpci.layout = kernel->pipeline_layout;
  check(vkCreateComputePipelines(device->device, VK_NULL_HANDLE, 1, &cpci,
            nullptr, &kernel->pipeline),
      "vkCreateComputePipelines");

  std::map<VkDescriptorType, uint32_t> per_type;
  for (const auto &[binding, type] : bindings) {
    per_type[type]++;
  }
  for (const auto &[type, count] : per_type) {
    kernel->pool_sizes.push_back({ type, count });
  }
  kernel->flights->device = device->device;

  Kernel &out = *kernel;
  impl->kernels.push_back(std::move(kernel));
  impl->by_source[key] = &out;
  impl->logger(AX_DEBUG) << "Vulkan compute: built " << refl.kernel_name << " with "
                         << refl.num_args << " arguments" << std::endl;
  return out;
}

void
VkProgram::set_buffer_arg(Kernel &kernel, int ordinal, void *host,
    std::size_t size, std::shared_ptr<void> kept)
{
  require(ordinal >= 0 && ordinal < static_cast<int>(kernel.slots.size()),
      "argument " + std::to_string(ordinal) + " is out of range for "
          + kernel.refl.kernel_name);
  require(kernel.refl.args[ordinal].kind == ReflArgumentStorageBuffer,
      "argument " + std::to_string(ordinal) + " of " + kernel.refl.kernel_name
          + (kernel.refl.args[ordinal].is_pod() ? " is by value" : " is an image")
          + ", not a buffer");
  if (kept) {
    //  Only keep_import makes these, and `bound` describes the one allocation
    //  it was made for. A buffer reused with another extent would otherwise be
    //  bound over the wrong range without a word.
    const auto &import = *static_cast<const KeptImport *>(kept.get());
    require(import.host == host && import.size == size,
        "argument " + std::to_string(ordinal) + " of " + kernel.refl.kernel_name
            + " was given an import kept for a different allocation");
  }
  auto &slot = kernel.slots[ordinal];
  slot.set = true;
  slot.host = host;
  slot.fd = -1;
  slot.size = size;
  slot.kept = kept;
  slot.keeps = kept != nullptr;
}

void
VkProgram::set_dmabuf_arg(Kernel &kernel, int ordinal, int fd, std::size_t size)
{
  require(ordinal >= 0 && ordinal < static_cast<int>(kernel.slots.size()),
      "argument " + std::to_string(ordinal) + " is out of range for "
          + kernel.refl.kernel_name);
  require(kernel.refl.args[ordinal].kind == ReflArgumentStorageBuffer,
      "argument " + std::to_string(ordinal) + " of " + kernel.refl.kernel_name
          + (kernel.refl.args[ordinal].is_pod() ? " is by value" : " is an image")
          + ", not a buffer");
  require(fd >= 0, "argument " + std::to_string(ordinal) + " of "
                       + kernel.refl.kernel_name + " is not a dma_buf fd");
  auto &slot = kernel.slots[ordinal];
  slot.set = true;
  slot.host = nullptr;
  slot.fd = fd;
  slot.size = size;
  slot.kept.reset();
  slot.keeps = false;
}

std::shared_ptr<void>
VkProgram::keep_import(void *host, std::size_t size)
{
  if (!impl->imports_in_place(host, size)) {
    return nullptr;
  }
  const auto run = impl->page_run(host, size);
  auto kept = std::make_shared<KeptImport>();
  kept->registry = impl->device->kept_imports;
  kept->device = impl->device->device;
  kept->host = host;
  kept->size = size;
  kept->pages = impl->import_pages(run);
  kept->bound = { kept->pages.buffer, run.offset, size };
  std::lock_guard<std::mutex> lock(kept->registry->mutex);
  kept->registry->live.emplace(
      kept.get(), std::pair{ kept->pages.buffer, kept->pages.memory });
  return kept;
}

std::size_t
VkProgram::dmabuf_imports_made() const
{
  return impl->dmabuf_imports_made;
}

//  The device's KeptImports rather than the device: every import keyed on it
//  holds it, so the address cannot be reused by a later device while one does.
const void *
VkProgram::device_identity() const
{
  return impl->device->kept_imports.get();
}

void
VkProgram::set_dmabuf_image_arg(Kernel &kernel, int ordinal, const DmaBufImage &image)
{
  require(ordinal >= 0 && ordinal < static_cast<int>(kernel.slots.size()),
      "argument " + std::to_string(ordinal) + " is out of range for "
          + kernel.refl.kernel_name);
  require(kernel.refl.args[ordinal].is_image(),
      "argument " + std::to_string(ordinal) + " of " + kernel.refl.kernel_name + " is not an image");
  require(image.fd >= 0, "argument " + std::to_string(ordinal) + " of "
                             + kernel.refl.kernel_name + " is not a dma_buf fd");
  auto &slot = kernel.slots[ordinal];
  slot.set = true;
  slot.host = nullptr;
  slot.fd = -1;
  slot.image = image;
  slot.d3d11.reset();
}

void
VkProgram::set_d3d11_image_arg(Kernel &kernel, int ordinal, const D3d11Image &image)
{
  require(ordinal >= 0 && ordinal < static_cast<int>(kernel.slots.size()),
      "argument " + std::to_string(ordinal) + " is out of range for "
          + kernel.refl.kernel_name);
  require(kernel.refl.args[ordinal].is_image(),
      "argument " + std::to_string(ordinal) + " of " + kernel.refl.kernel_name + " is not an image");
  require(image.texture && image.fence && (image.plane == 0 || image.plane == 1),
      "argument " + std::to_string(ordinal) + " of " + kernel.refl.kernel_name
          + " is not a plane of a shared D3D11 texture");
  auto &slot = kernel.slots[ordinal];
  slot.set = true;
  slot.host = nullptr;
  slot.fd = -1;
  slot.image.reset();
  slot.d3d11 = image;
}

void
VkProgram::set_pod_arg(Kernel &kernel, int ordinal, const void *data, std::size_t size)
{
  require(ordinal >= 0 && ordinal < static_cast<int>(kernel.slots.size()),
      "argument " + std::to_string(ordinal) + " is out of range for "
          + kernel.refl.kernel_name);
  const auto &arg = kernel.refl.args[ordinal];
  require(arg.is_pod(), "argument " + std::to_string(ordinal) + " of "
                            + kernel.refl.kernel_name + " is a buffer, not by value");
  //  The blob is zeroed and little-endian, so a value narrower than its std140
  //  slot still lands correctly; only overrunning the slot is an error.
  require(size <= arg.size,
      "argument " + std::to_string(ordinal) + " of " + kernel.refl.kernel_name
          + " has a " + std::to_string(arg.size) + " byte slot but was given "
          + std::to_string(size));
  auto &slot = kernel.slots[ordinal];
  slot.set = true;
  slot.value.assign(static_cast<const uint8_t *>(data),
      static_cast<const uint8_t *>(data) + size);
}

void
VkProgram::dispatch(Kernel &kernel, int global_x, int global_y, DispatchTiming *timing)
{
  if (timing) {
    *timing = {};
  }
  const bool stamped = timing && impl->device->timestamp_valid_bits > 0;
  submit(kernel, global_x, global_y, stamped)->wait(timing);
  if (stamped) {
    if (const auto exec_ns = impl->read_timestamps()) {
      timing->exec_ns = *exec_ns;
      timing->exec_valid = true;
    }
  }
}

std::shared_ptr<VkPending>
VkProgram::dispatch_async(Kernel &kernel, int global_x, int global_y)
{
  return submit(kernel, global_x, global_y, false);
}

std::shared_ptr<VkPending>
VkProgram::submit(Kernel &kernel, int global_x, int global_y, bool stamped)
{
  auto *device = impl->device.get();
  const Reflection &refl = kernel.refl;

  //  On the way out however this ends. An import left behind is keyed by a
  //  page the caller is free to hand back to the allocator, and the next
  //  dispatch would find it, believe it and bind a buffer over memory that
  //  now belongs to something else -- wrong data first, then the lost device
  //  the note on `imports` describes.
  //
  //  Until the submit, the imports are the program's and are released here.
  //  From then on they are the VkPending's, which waits for the GPU before it
  //  lets them go. The kept imports are held there too, which is all the slots
  //  ever ask: the owner releases an import before freeing the memory under it.
  struct Cleanup {
    Impl &impl;
    ~Cleanup()
    {
      impl.release_imports();
    }
  } cleanup{ *impl };

  auto pending = std::make_shared<VkPending>();
  pending->device = impl->device;
  pending->home = kernel.flights;
  pending->flight = impl->take_flight(kernel);

  pending->kept.resize(kernel.slots.size());
  for (uint32_t i = 0; i < kernel.slots.size(); ++i) {
    const auto &slot = kernel.slots[i];
    require(slot.set, "argument " + std::to_string(i) + " of " + refl.kernel_name + " was never set");
    pending->kept[i] = slot.kept.lock();
    require(!slot.keeps || pending->kept[i],
        "argument " + std::to_string(i) + " of " + refl.kernel_name
            + " was given a kept import its owner has since released");
  }

  //  Gather the by-value arguments where the module said each one goes.
  std::vector<uint8_t> pod(kernel.pod_bytes, 0);
  for (uint32_t i = 0; i < refl.args.size(); ++i) {
    const auto &arg = refl.args[i];
    if (!arg.is_pod()) {
      continue;
    }
    const auto &value = kernel.slots[i].value;
    require(arg.offset + arg.size <= pod.size(), "a by-value argument falls outside its block");
    //  Only as much as the caller gave: a value narrower than its std140 slot
    //  leaves the rest of the slot at the zero it was initialised to.
    std::memcpy(pod.data() + arg.offset, value.data(), value.size());
  }

  if (!pod.empty()) {
    void *mapped = nullptr;
    check(vkMapMemory(device->device, pending->flight.pod.memory, 0, pod.size(), 0, &mapped),
        "vkMapMemory");
    std::memcpy(mapped, pod.data(), pod.size());
    vkUnmapMemory(device->device, pending->flight.pod.memory);
  }

  //  Import every buffer argument first. Two arguments can land in one page,
  //  and the second needing a longer run than the first replaces the import
  //  -- which would destroy a VkBuffer already written into `infos` below.
  //  After this pass each page is imported at its longest run, so the calls
  //  in the loop only ever find what is already there.
  for (uint32_t i = 0; i < refl.args.size(); ++i) {
    if (refl.args[i].kind == ReflArgumentStorageBuffer && !pending->kept[i]) {
      impl->import_slot(kernel.slots[i], refl.args[i].writable, refl.args[i].readable);
    }
  }

  //  Rewrite the descriptor set: the pointer arguments may name different
  //  allocations from one frame to the next.
  //  Reserved, so the pointers the writes take into them stay put.
  std::vector<VkDescriptorBufferInfo> infos;
  std::vector<VkDescriptorImageInfo> image_infos;
  std::vector<VkWriteDescriptorSet> writes;
  infos.reserve(refl.args.size());
  image_infos.reserve(refl.args.size());
  std::set<uint32_t> written;
  for (uint32_t i = 0; i < refl.args.size(); ++i) {
    const auto &arg = refl.args[i];
    if (written.count(arg.binding)) {
      continue;
    }
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = pending->flight.descriptor_set;
    write.dstBinding = arg.binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    if (arg.is_pod()) {
      write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      infos.push_back({ pending->flight.pod.buffer, 0, pending->flight.pod.size });
      write.pBufferInfo = &infos.back();
    } else if (arg.is_image()) {
      //  GENERAL, the layout it is acquired in below.
      write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      const auto &slot = kernel.slots[i];
      image_infos.push_back({ impl->image_sampler(),
          slot.d3d11 ? impl->import_d3d11_plane(*slot.d3d11) : impl->import_image(*slot.image),
          VK_IMAGE_LAYOUT_GENERAL });
      write.pImageInfo = &image_infos.back();
    } else if (pending->kept[i]) {
      //  Only keep_import makes these.
      const auto &bound
          = static_cast<const KeptImport *>(pending->kept[i].get())->bound;
      infos.push_back({ bound.buffer, bound.offset, bound.range });
      write.pBufferInfo = &infos.back();
    } else {
      const auto bound = impl->import_slot(kernel.slots[i], arg.writable, arg.readable);
      infos.push_back({ bound.buffer, bound.offset, bound.range });
      write.pBufferInfo = &infos.back();
    }
    writes.push_back(write);
    written.insert(arg.binding);
  }
  vkUpdateDescriptorSets(device->device, static_cast<uint32_t>(writes.size()),
      writes.data(), 0, nullptr);

  //  Recorded afresh each time: the pool resets it on begin.
  VkCommandBuffer cmd = pending->flight.cmd;

  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.pipeline);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
      kernel.pipeline_layout, 0, 1, &pending->flight.descriptor_set, 0, nullptr);
  //  An imported dma_buf belongs to its producer until acquired, and goes back
  //  after -- what OpenCL's acquire/release of an external buffer does.
  std::vector<VkBufferMemoryBarrier> acquire, release;
  for (const auto &[fd, imported] : impl->dmabuf_imports) {
    VkBufferMemoryBarrier handover{};
    handover.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    handover.srcQueueFamilyIndex = device->dmabuf_owner;
    handover.dstQueueFamilyIndex = device->queue_family;
    handover.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    handover.buffer = imported->pages.buffer;
    handover.size = VK_WHOLE_SIZE;
    acquire.push_back(handover);
    std::swap(handover.srcQueueFamilyIndex, handover.dstQueueFamilyIndex);
    handover.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    handover.dstAccessMask = 0;
    release.push_back(handover);
  }
  //  An image the same way, and kept in GENERAL throughout: a transition out
  //  of UNDEFINED, the layout a new VkImage is in, would let the driver
  //  discard the contents the producer left in it.
  std::vector<VkImageMemoryBarrier> image_acquire, image_release;
  for (const auto &imported : impl->image_imports) {
    VkImageMemoryBarrier handover{};
    handover.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    handover.srcQueueFamilyIndex = device->dmabuf_owner;
    handover.dstQueueFamilyIndex = device->queue_family;
    handover.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    handover.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    handover.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    handover.image = imported.image;
    handover.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    image_acquire.push_back(handover);
    std::swap(handover.srcQueueFamilyIndex, handover.dstQueueFamilyIndex);
    handover.dstAccessMask = 0;
    image_release.push_back(handover);
  }
  //  A D3D11 texture likewise, from D3D11, which is no queue family Vulkan
  //  knows. The colour aspect is both planes of an image that is not disjoint.
  for (const auto &imported : impl->d3d11_imports) {
    VkImageMemoryBarrier handover{};
    handover.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    handover.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    handover.dstQueueFamilyIndex = device->queue_family;
    handover.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    handover.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    handover.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    handover.image = imported.image;
    handover.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    image_acquire.push_back(handover);
    std::swap(handover.srcQueueFamilyIndex, handover.dstQueueFamilyIndex);
    handover.dstAccessMask = 0;
    image_release.push_back(handover);
  }
  //  From the stage the submit waits on the D3D11 fences at, so the
  //  acquires come after the copies they hand over; without one, at once.
  if (!acquire.empty() || !image_acquire.empty()) {
    vkCmdPipelineBarrier(cmd,
        impl->d3d11_waits.empty() ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
        static_cast<uint32_t>(acquire.size()), acquire.data(),
        static_cast<uint32_t>(image_acquire.size()), image_acquire.data());
  }
  //  After the acquire barrier, so the interval is the dispatch alone.
  if (stamped) {
    vkCmdResetQueryPool(cmd, impl->timestamp_pool(), 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, impl->timestamps, 0);
  }
  //  Rounded up to whole workgroups. Every generated kernel bounds-checks
  //  against its own output dimensions first, so the overshoot returns early.
  vkCmdDispatch(cmd, (global_x + kernel.local_x - 1) / kernel.local_x,
      (global_y + kernel.local_y - 1) / kernel.local_y, 1);
  if (stamped) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, impl->timestamps, 1);
  }

  //  The output is host memory the caller reads once the dispatch is finished.
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
  //  Apart, since a queue family transfer may not name the host stage.
  if (!release.empty() || !image_release.empty()) {
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr,
        static_cast<uint32_t>(release.size()), release.data(),
        static_cast<uint32_t>(image_release.size()), image_release.data());
  }
  check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

  //  Waits for each dma_buf's producer.
  for (const auto &slot : kernel.slots) {
    wait_for_producer(slot.image ? slot.image->fd : slot.fd, slot.image.has_value());
  }

  check(vkResetFences(device->device, 1, &pending->flight.fence), "vkResetFences");
  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  //  The kernel waits on the GPU for each D3D11 copy it reads.
  std::vector<VkSemaphore> wait_semaphores;
  std::vector<uint64_t> wait_values;
  std::vector<VkPipelineStageFlags> wait_stages;
  for (const auto &wait : impl->d3d11_waits) {
    wait_semaphores.push_back(wait.semaphore);
    wait_values.push_back(wait.value);
    wait_stages.push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  }
  VkTimelineSemaphoreSubmitInfo timeline{};
  timeline.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
  timeline.waitSemaphoreValueCount = static_cast<uint32_t>(wait_values.size());
  timeline.pWaitSemaphoreValues = wait_values.data();
  if (!wait_semaphores.empty()) {
    submit.pNext = &timeline;
    submit.waitSemaphoreCount = static_cast<uint32_t>(wait_semaphores.size());
    submit.pWaitSemaphores = wait_semaphores.data();
    submit.pWaitDstStageMask = wait_stages.data();
  }
  auto &recorded = static_cast<DispatchImports &>(*impl);
  pending->imports = std::exchange(recorded, DispatchImports{});
  recorded.vk = pending->imports.vk;
  {
    const std::lock_guard<std::mutex> lock(device->queue_mutex);
    check(vkQueueSubmit(device->queue, 1, &submit, pending->flight.fence), "vkQueueSubmit");
  }
  pending->submitted = true;
  return pending;
}

//  ------------------------------------------------------------- availability

namespace
{
std::once_flag probe_once;
bool probe_result = false;
bool probe_dmabuf = false;
bool probe_host = false;
uint64_t probe_d3d11_luid = 0;
bool probe_software = false;
std::string probe_reason;
std::string probe_name;
VkPhysicalDeviceIDProperties probe_id{};

//  Device and driver UUIDs: a name alone does not tell two drivers for the
//  same GPU apart, nor identical cards.
VkPhysicalDeviceIDProperties
device_id(VkPhysicalDevice device)
{
  VkPhysicalDeviceIDProperties id{};
  id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
  VkPhysicalDeviceProperties2 props{};
  props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  props.pNext = &id;
  vkGetPhysicalDeviceProperties2(device, &props);
  return id;
}

} // namespace

bool
vulkan_compute_available()
{
  std::call_once(probe_once, [] {
    std::string compiler_reason;
    if (!glslang_usable(compiler_reason)) {
      probe_reason = compiler_reason;
      return;
    }
    try {
      //  Held once: shared_device() keeps only a weak reference, so each
      //  separate call would create and destroy a whole device.
      const auto device = shared_device();
      probe_dmabuf = device->dmabuf;
      probe_host = device->import_alignment != 0;
      probe_d3d11_luid = device->d3d11 ? device->luid : 0;
      probe_software = device->software;
      probe_name = device->name;
      probe_id = device_id(device->phys);
      probe_result = true;
    } catch (const std::exception &e) {
      probe_reason = e.what();
    }
  });
  return probe_result;
}

std::string
vulkan_compute_unavailable_reason()
{
  vulkan_compute_available();
  return probe_result ? std::string() : probe_reason;
}

std::vector<vulkan_device_report>
vulkan_compute_devices()
{
  vulkan_compute_available();
  if (!loader_present()) {
    return {};
  }
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  VkInstance instance{};
  //  Without a driver the probe failed the same way and already says why.
  const VkResult created = vkCreateInstance(&ici, nullptr, &instance);
  if (created != VK_SUCCESS && !probe_result) {
    return {};
  }
  check(created, "vkCreateInstance");
  //  A device can come or go between the two calls.
  std::vector<VkPhysicalDevice> devices;
  VkResult enumerated;
  do {
    uint32_t count = 0;
    enumerated = vkEnumeratePhysicalDevices(instance, &count, nullptr);
    if (enumerated == VK_SUCCESS) {
      devices.resize(count);
      enumerated = vkEnumeratePhysicalDevices(instance, &count, devices.data());
      devices.resize(count);
    }
  } while (enumerated == VK_INCOMPLETE);
  if (enumerated != VK_SUCCESS) {
    vkDestroyInstance(instance, nullptr);
  }
  check(enumerated, "vkEnumeratePhysicalDevices");

  //  The probe's device came from the shared instance, not this one, so it is
  //  matched by name and UUIDs; the first match, as both walk the loader's order.
  std::vector<vulkan_device_report> reports;
  bool marked = false;
  for (const auto device : devices) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(device, &props);
    const char *type = "other";
    switch (props.deviceType) {
      case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        type = "integrated GPU";
        break;
      case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        type = "discrete GPU";
        break;
      case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        type = "virtual GPU";
        break;
      case VK_PHYSICAL_DEVICE_TYPE_CPU:
        type = "CPU";
        break;
      default:
        break;
    }
    const auto id = device_id(device);
    const bool selected
        = !marked && probe_result && props.deviceName == probe_name
          && !std::memcmp(id.deviceUUID, probe_id.deviceUUID, VK_UUID_SIZE)
          && !std::memcmp(id.driverUUID, probe_id.driverUUID, VK_UUID_SIZE);
    marked = marked || selected;
    reports.push_back({ props.deviceName, type,
        std::to_string(VK_API_VERSION_MAJOR(props.apiVersion)) + "."
            + std::to_string(VK_API_VERSION_MINOR(props.apiVersion)) + "."
            + std::to_string(VK_API_VERSION_PATCH(props.apiVersion)),
        selected });
  }
  vkDestroyInstance(instance, nullptr);
  return reports;
}

bool
vulkan_compute_can_compile()
{
  std::string reason;
  return glslang_usable(reason);
}

bool
vulkan_compute_on_hardware()
{
  return vulkan_compute_available() && !probe_software;
}

bool
vulkan_compute_can_import_dmabuf()
{
  return vulkan_compute_available() && probe_dmabuf;
}

bool
vulkan_compute_can_import_host()
{
  return vulkan_compute_available() && probe_host;
}

bool
vulkan_compute_can_sample_dmabuf(uint32_t drm_format, uint64_t modifier)
{
  return vulkan_compute_available()
         && device_can_sample(*shared_device(), drm_format, modifier);
}

bool
vulkan_compute_can_import_d3d11(uint64_t adapter_luid)
{
  //  Answered from the probe: the device is weak, so asking it here would
  //  make and drop one each time a decoder opens.
  return vulkan_compute_available() && adapter_luid != 0 && probe_d3d11_luid == adapter_luid;
}

} // namespace ax_utils

#else // AXSTREAMER_HAS_VULKAN_COMPUTE

#include <stdexcept>

namespace ax_utils
{

bool
vulkan_compute_available()
{
  return false;
}

std::string
vulkan_compute_unavailable_reason()
{
  return "this build has no Vulkan headers, so the compute backend was omitted";
}

std::vector<vulkan_device_report>
vulkan_compute_devices()
{
  return {};
}

bool
vulkan_compute_can_compile()
{
  return false;
}

bool
vulkan_compute_on_hardware()
{
  return false;
}

bool
vulkan_compute_can_import_dmabuf()
{
  return false;
}

bool
vulkan_compute_can_import_host()
{
  return false;
}

bool
vulkan_compute_can_sample_dmabuf(uint32_t, uint64_t)
{
  return false;
}

bool
vulkan_compute_can_import_d3d11(uint64_t)
{
  return false;
}

//  Declared so the header stays the same shape either way. Nothing can reach
//  these: without the headers there is no device to reach them with.
struct VkProgram::Impl {
};

VkProgram::VkProgram(Ax::Logger &)
{
  throw std::runtime_error(vulkan_compute_unavailable_reason());
}

VkProgram::~VkProgram() = default;

std::size_t
VkProgram::import_alignment() const
{
  return 0;
}

std::pair<uint32_t, uint32_t>
VkProgram::workgroup_size() const
{
  return { 0, 0 };
}

bool
VkProgram::has_fp16() const
{
  return false;
}

VkProgram::Kernel &
VkProgram::build_kernel_from_source(const std::string &, const std::string &)
{
  throw std::runtime_error(vulkan_compute_unavailable_reason());
}

void
VkProgram::set_buffer_arg(Kernel &, int, void *, std::size_t, std::shared_ptr<void>)
{
  throw std::runtime_error(vulkan_compute_unavailable_reason());
}

std::shared_ptr<void>
VkProgram::keep_import(void *, std::size_t)
{
  throw std::runtime_error(vulkan_compute_unavailable_reason());
}

const void *
VkProgram::device_identity() const
{
  return nullptr;
}

std::size_t
VkProgram::dmabuf_imports_made() const
{
  return 0;
}

void
VkProgram::set_dmabuf_arg(Kernel &, int, int, std::size_t)
{
  throw std::runtime_error(vulkan_compute_unavailable_reason());
}

void
VkProgram::set_dmabuf_image_arg(Kernel &, int, const DmaBufImage &)
{
  throw std::runtime_error(vulkan_compute_unavailable_reason());
}

void
VkProgram::set_d3d11_image_arg(Kernel &, int, const D3d11Image &)
{
  throw std::runtime_error(vulkan_compute_unavailable_reason());
}

void
VkProgram::set_pod_arg(Kernel &, int, const void *, std::size_t)
{
  throw std::runtime_error(vulkan_compute_unavailable_reason());
}

void
VkProgram::dispatch(Kernel &, int, int, DispatchTiming *)
{
  throw std::runtime_error(vulkan_compute_unavailable_reason());
}

std::shared_ptr<VkPending>
VkProgram::dispatch_async(Kernel &, int, int)
{
  throw std::runtime_error(vulkan_compute_unavailable_reason());
}

void
VkPendingList::add(std::shared_ptr<VkPending> dispatch)
{
  pending.push_back(std::move(dispatch));
}

void
VkPendingList::finish()
{
  pending.clear();
}

void
VkPendingList::clear()
{
  pending.clear();
}

bool
VkPendingList::empty()
{
  return pending.empty();
}

} // namespace ax_utils

#endif // AXSTREAMER_HAS_VULKAN_COMPUTE

//  For Python, which loads this library through ctypes to decide whether the
//  CL operators can be pointed at Vulkan.
extern "C" bool
ax_vulkan_compute_available()
{
  return ax_utils::vulkan_compute_available();
}

//  The same, for when nobody asked for a backend: a software device such as
//  lavapipe is no faster than the CPU path, so it is not picked unasked.
extern "C" bool
ax_vulkan_compute_on_hardware()
{
  return ax_utils::vulkan_compute_on_hardware();
}
