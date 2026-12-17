// Copyright Axelera AI, 2026
#pragma once

#include <functional>
#include <string>
#include <vector>

//  The GLSL compiler that Vulkan compute and runtime2's Vulkan renderer run.
//  Both generate or carry GLSL and compile it at run time, so both find
//  glslang here, by the same rules, and give the same advice when it is
//  missing.
namespace ax_utils
{

//  What to try, in order, when AX_GLSLANG is not set: glslang, then its legacy
//  alias glslangValidator, on `path_list` (a PATH value), then the same two
//  under the Vulkan SDK at `sdk`, where `is_file` says they are. With `windows`
//  set, only `<name>.exe` is taken, and only from an absolute directory (a UNC
//  or device path, or a drive letter with a root), because cmd.exe would
//  otherwise take the current directory or a .bat of that name first.
//  Otherwise a PATH candidate is the bare name, for the shell to find.
std::vector<std::string> glslang_candidates(const std::string &path_list,
    const std::string &sdk, bool windows,
    const std::function<bool(const std::string &)> &is_file);

//  The compiler to run: AX_GLSLANG when set, else the first of
//  glslang_candidates() for this process's PATH and VULKAN_SDK that runs; off
//  Windows a candidate from PATH is a bare name. Empty when none runs.
//  Answered once per process.
const std::string &glslang_path();

//  True when glslang_path() found a compiler. Otherwise false, with `reason`
//  saying what was looked for and how to install one.
bool glslang_usable(std::string &reason);

//  How to install a GLSL compiler on this platform, or point AX_GLSLANG at one.
std::string glslang_install_hint();

//  Runs glslang_path() with `arguments`, which may redirect its output, through
//  the shell; returns the shell's exit status.
int glslang_run(const std::string &arguments);

} // namespace ax_utils
