---
title: "Environment Variables"
---
# Environment Variables

The SDK tools locate their libraries, firmware and model files relative to the installed packages. A quick-start environment (`venv_<version>`) or a pip environment (`axelera-env`) sets none of the variables below, and none of them is needed. Each one is an override for a non-standard location, such as a runtime built from source or firmware kept outside the installed package.

## Variables the tools read

| Variable | Read by | Purpose |
|----------|---------|---------|
| `AXELERA_FRAMEWORK` | `inference.py`, `deploy.py`, model YAML files | Root of the SDK checkout. `build/`, `data/` and `exported/` are resolved under it, and model YAML files refer to it in `class_path` and `template_path` entries. Unset, it is the parent directory of the `axelera` package the tools import, which is the checkout root when you run them from the checkout. |
| `AXELERA_RUNTIME_DIR` | `axelera.runtime` | Directory whose `lib/` holds `libaxruntime`. Unset, the library bundled in the `axelera-rt` wheel is used. |
| `AXELERA_DEVICE_DIR` | the device tools (firmware loading) and the compiler | Device firmware directory for one hardware generation, e.g., `/opt/axelera/device-<version>/omega`. Unset, it is discovered from the installed runtime library. |
| `LD_LIBRARY_PATH` | the dynamic linker | Searched for `libaxruntime` after `AXELERA_RUNTIME_DIR` and the wheel. Only needed for a runtime library that lives in neither. |

## What each variable does

### AXELERA_FRAMEWORK

Points to the SDK checkout root, where `ax_models/`, `ax_datasets/` and the `build/` directory live. Set it when you run the tools from another directory or keep the build tree elsewhere.

```bash
echo $AXELERA_FRAMEWORK
# empty in a quick-start or pip environment: the tools use the checkout they run from
```

### AXELERA_RUNTIME_DIR

Points at a host runtime installed outside the wheel, such as `/opt/axelera/runtime-<version>` from a runtime package; `axelera.runtime` loads `libaxruntime` from its `lib/` subdirectory before looking in the wheel. Leave it unset to use the bundled runtime.

```bash
echo $AXELERA_RUNTIME_DIR
# /opt/axelera/runtime-1.8.0-1   (only when set by hand)
```

### AXELERA_DEVICE_DIR

Points at the firmware and low-level binaries that are loaded onto the [AIPU](../../glossary.md#aipu), for one hardware generation. Leave it unset to use the firmware that ships with the runtime.

```bash
echo $AXELERA_DEVICE_DIR
# /opt/axelera/device-1.8.0-1/omega   (only when set by hand)
```

### LD_LIBRARY_PATH

Standard Linux variable that tells the dynamic linker where to find shared libraries. `axelera.runtime` searches it for `libaxruntime` after `AXELERA_RUNTIME_DIR` and the wheel's own `lib/`, so a runtime placed on it is found without further configuration.

## Useful for troubleshooting

If a tool reports a missing library or module, first check that the environment is active and that the packages are installed in it:

```bash
which python                         # Should point into venv_<version>/ or axelera-env/
pip show axelera-rt                  # The runtime wheel
python -c "import axelera.runtime"   # Loads libaxruntime, or lists the locations it searched
```

If any of the variables above is set, make sure it points at a directory that exists: a stale value left over from an earlier installation takes precedence over the bundled files.

## Optional variables

| Variable | Purpose |
|----------|---------|
| `AXELERA_CONFIGURE_BOARD` | Device clock and MVM settings for YAML pipelines and the Pipeline Builder (Metis only; a Europa device manages these itself). `0` leaves the board alone and drops what a model asks for. `1` (the default) applies the model's own settings. `[clock],[mvm]` sets your own values, either part may be empty: `,90` limits MVM to 90% whatever the model asks for, and `400` sets the clock and leaves MVM to the model. In the Pipeline Builder it overrides both `op.load(device_config=...)` and `scheduler.create(device_config=...)`, and a value it cannot read raises `ValueError` |
| `AXELERA_METIS_DEVICE=<name>` | Pin the AxScript tools and the prebuilt LLM/VLM demos to one device on a host with several. Despite its name it accepts any Axelera AI device, e.g., `europa-0-2-0` |
| `AXELERA_SLOG_LEVEL=<level>` | Verbosity of the device sysctrl log that `inference.py --show-device-log` reports (default `err`; `wrn` includes warnings) |
| `AXELERA_VAAPI=0` or `1` | Force VA-API video decoding off or on (no effect on Windows); unset, the SDK auto-detects it |
| `AX_GLSLANG=<path>` | The GLSL compiler that the Vulkan renderer and Vulkan compute run, in place of the lookup. See [AX_GLSLANG](#ax_glslang) below |
| `AXELERA_VULKAN_DEBUG` | Vulkan renderer diagnostics: `1` collects the Vulkan validation messages, `2` also times each frame and logs one metrics line per frame at debug level. `0` (the default) turns both off. See [Driving the Vulkan Renderer](../../tutorials/driving-the-vulkan-renderer.md#instrumentation) |
| `AXELERA_VAAPI`, `AXELERA_RKMPP`, `AXELERA_VAAPI_DEVICE`, `AXELERA_VAAPI_SURFACE`, `AXELERA_VAAPI_VPP_DEPTH`, `AXELERA_VAAPI_VPP_BUDGET_MB`, `AXELERA_HOST_BUFFER_POOL_MB` | Pipeline Builder hardware video decode: which decoder runs, on which device, and how many decoded frames it keeps. See [Hardware Decode](../pipeline-builder/hardware-decode.md#the-environment-variable) |

### AX_GLSLANG

The Vulkan renderer compiles its shaders at run time, and Vulkan compute compiles the
kernels it generates, so both need a GLSL compiler. They find it with the same lookup, once
per process, and take the first compiler that runs (`--version` succeeds):

1. `AX_GLSLANG`, when it is set.
2. `glslang`, then `glslangValidator`, on `PATH`.
3. `glslang`, then `glslangValidator`, in the `bin` directory of `VULKAN_SDK` (`Bin` on
   Windows).

Set `AX_GLSLANG` to the full path of the compiler when it is installed where the lookup
does not search, or to choose one of several:

```bash
export AX_GLSLANG=/opt/glslang/bin/glslang
```

When `AX_GLSLANG` is set, nothing else is tried. If the compiler it names does not run, no
compiler is found: `--display vulkan` fails with `Vulkan renderer requested but its shader
compiler was not found`, and `--display auto` falls back to another renderer with a
warning. The lookup itself names the cause; run it to see it:

```bash
python -c "from axelera.runtime2 import display_vk_shaders as s; print(s.compiler())"
# RuntimeError: The Vulkan renderer compiles its shaders at runtime, but AX_GLSLANG is set to '/opt/glslang/bin/glslang', which does not run
```

Correct the path, or unset the variable to use the lookup. On Windows only an `.exe` is taken, and only from an
absolute `PATH` entry or an absolute `VULKAN_SDK`; [Install a GLSL compiler](../../user-guides/windows-setup.md#4c-install-a-glsl-compiler-for-the-vulkan-renderer)
in Windows setup has the install steps and the full rules.

## See also

- [Virtual Environments](virtual-environments.md): why activation is required
- [axdevice](../tools/axdevice.md): the device tool whose firmware lookup `AXELERA_DEVICE_DIR` overrides
- [SDK Install](../../user-guides/sdk-install.md): how the SDK and its environment are installed
