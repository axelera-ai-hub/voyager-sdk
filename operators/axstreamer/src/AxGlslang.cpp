// Copyright Axelera AI, 2026
#include "AxGlslang.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <system_error>

#include "AxStreamerUtils.hpp"

namespace ax_utils
{
namespace
{

//  'glslang' is the current name of the Khronos reference compiler and
//  'glslangValidator' the legacy alias; they take the same arguments, and
//  neither name is present everywhere: the official Windows release ships only
//  glslang.exe, while Debian/Ubuntu's glslang-tools still ships both.
constexpr const char *compiler_names[] = { "glslang", "glslangValidator" };

#ifdef _WIN32
constexpr bool on_windows = true;
constexpr const char *null_device = "NUL";
constexpr const char *sdk_bin = "%VULKAN_SDK%\\Bin";

//  cmd.exe drops the first and last quote of a command that starts with one,
//  so the command is quoted once more, for it to drop.
int
run_shell(const std::string &command)
{
  return std::system(("\"" + command + "\"").c_str());
}
#else
constexpr bool on_windows = false;
constexpr const char *null_device = "/dev/null";
constexpr const char *sdk_bin = "$VULKAN_SDK/bin";

int
run_shell(const std::string &command)
{
  return std::system(command.c_str());
}
#endif

bool
is_separator(const std::string &path, std::size_t i)
{
  return i < path.size() && (path[i] == '\\' || path[i] == '/');
}

//  Never resolved against the current directory: two separators (a UNC or
//  device path), or a drive letter, a colon and a separator.
bool
windows_absolute(const std::string &dir)
{
  return (is_separator(dir, 0) && is_separator(dir, 1))
         || (dir.size() > 2 && dir[1] == ':' && is_separator(dir, 2));
}

std::string
windows_join(const std::string &dir, const std::string &name)
{
  return is_separator(dir, dir.size() - 1) ? dir + name : dir + "\\" + name;
}

bool
tool_runs(const std::string &path)
{
  return run_shell("\"" + path + "\" --version >" + null_device + " 2>&1") == 0;
}

//  Read once, with the lookup, so that the reason a lookup failed names the
//  override that lookup tried.
const std::string &
override_path()
{
  static const std::string path = Ax::get_env("AX_GLSLANG", "");
  return path;
}

} // namespace

std::vector<std::string>
glslang_candidates(const std::string &path_list, const std::string &sdk,
    bool windows, const std::function<bool(const std::string &)> &is_file)
{
  std::vector<std::string> found;
  for (const std::string name : compiler_names) {
    if (!windows) {
      found.push_back(name);
      continue;
    }
    for (std::size_t start = 0, end; start <= path_list.size(); start = end + 1) {
      end = std::min(path_list.find(';', start), path_list.size());
      const auto entry = path_list.substr(start, end - start);
      if (const auto program = windows_join(entry, name + ".exe");
          windows_absolute(entry) && is_file(program)) {
        found.push_back(program);
        break;
      }
    }
  }
  if (sdk.empty() || (windows && !windows_absolute(sdk))) {
    return found;
  }
  for (const std::string name : compiler_names) {
    if (const auto program = windows ? windows_join(windows_join(sdk, "Bin"), name + ".exe") :
                                       sdk + "/bin/" + name;
        is_file(program)) {
      found.push_back(program);
    }
  }
  return found;
}

//  Answered once. Each candidate costs a shell, the answer cannot change
//  within a process, and compute asks twice per compile and once per probe.
const std::string &
glslang_path()
{
  static const std::string found = [] {
    //  Checked like any other candidate. An override that does not run is a
    //  misconfiguration to report, not a compiler to hand to every caller: left
    //  unchecked it claims the compiler is present and then fails every build.
    if (!override_path().empty()) {
      return tool_runs(override_path()) ? override_path() : std::string();
    }
    const auto is_file = [](const std::string &path) {
      std::error_code error;
      return std::filesystem::is_regular_file(path, error);
    };
    for (const auto &path : glslang_candidates(Ax::get_env("PATH", ""),
             Ax::get_env("VULKAN_SDK", ""), on_windows, is_file)) {
      if (tool_runs(path)) {
        return path;
      }
    }
    return std::string();
  }();
  return found;
}

bool
glslang_usable(std::string &reason)
{
  if (!glslang_path().empty()) {
    return true;
  }
  if (!override_path().empty()) {
    reason = "AX_GLSLANG is set to '" + override_path() + "', which does not run";
  } else {
    reason = std::string("no GLSL compiler (glslang or glslangValidator) was "
                         "found on PATH or under ")
             + sdk_bin + ". " + glslang_install_hint();
  }
  return false;
}

std::string
glslang_install_hint()
{
#if defined(_WIN32)
  return "Install the Vulkan SDK with 'winget install KhronosGroup.VulkanSDK': it sets "
         "VULKAN_SDK, which is searched directly, so no PATH change is needed. Or download "
         "the Windows release from https://github.com/KhronosGroup/glslang/releases and add "
         "its bin directory to PATH. Either way, open a new Command Prompt so the change is "
         "picked up. Or set AX_GLSLANG to the compiler's location.";
#elif defined(__APPLE__)
  return "Install it with 'brew install glslang', or set AX_GLSLANG to its location.";
#else
  return "Install it with 'sudo apt install glslang-tools', or set AX_GLSLANG to its "
         "location.";
#endif
}

int
glslang_run(const std::string &arguments)
{
  return run_shell("\"" + glslang_path() + "\" " + arguments);
}

} // namespace ax_utils
