# Voyager SDK release notes v1.10.0

- [Voyager SDK release notes v1.10.0](#voyager-sdk-release-notes-v1100)
  - [Voyager SDK release notes v1.10.0](#voyager-sdk-release-notes-v1100-1)
    - [Release Support](#release-support)
    - [Deprecation Notice](#deprecation-notice)
    - [Release Qualification](#release-qualification)
  - [Installation and Compatibility](#installation-and-compatibility)
    - [IMPORTANT - Driver upgrade is mandatory (and the driver is renamed)](#important---driver-upgrade-is-mandatory-and-the-driver-is-renamed)
    - [Firmware](#firmware)
    - [AxModel format](#axmodel-format)
    - [Installation](#installation)
    - [Release Compatibility Matrix](#release-compatibility-matrix)
  - [New Features / Support](#new-features--support)
    - [Europa](#europa)
      - [Hardware comparison](#hardware-comparison)
      - [Models and generative AI on Europa](#models-and-generative-ai-on-europa)
      - [Device runtime, boot and firmware update on Europa](#device-runtime-boot-and-firmware-update-on-europa)
      - [Power, thermal and monitoring](#power-thermal-and-monitoring)
      - [Runtime and compute](#runtime-and-compute)
      - [Compiler](#compiler)
    - [New Axelera AI Cards and Systems](#new-axelera-ai-cards-and-systems)
    - [Host Platform Support](#host-platform-support)
      - [Operating systems, kernels and CPUs](#operating-systems-kernels-and-cpus)
    - [Model Zoo, `axzoo` and model recipes](#model-zoo-axzoo-and-model-recipes)
      - [\[Beta\] `axzoo`](#beta-axzoo)
      - [AxGraph \[Beta\] models](#axgraph-beta-models)
      - [Licences and weights](#licences-and-weights)
      - [New Models Supported](#new-models-supported)
    - [Model Compiler](#model-compiler)
      - [\[Beta\] AxGraph Compiler](#beta-axgraph-compiler)
      - [\[Alpha\] AxScript Compiler](#alpha-axscript-compiler)
      - [AxRelay](#axrelay)
    - [Pipeline Builder](#pipeline-builder)
      - [New Pipeline Builder features](#new-pipeline-builder-features)
      - [Faster pipelines with `.optimized()`](#faster-pipelines-with-optimized)
      - [GPU pre-processing with Vulkan](#gpu-pre-processing-with-vulkan)
      - [Video sources](#video-sources)
      - [Display and rendering](#display-and-rendering)
      - [Tracking](#tracking)
      - [Sharing the card and using several cores](#sharing-the-card-and-using-several-cores)
      - [Find your bottleneck](#find-your-bottleneck)
      - [Saved pipelines and other changes](#saved-pipelines-and-other-changes)
      - [YAML pipelines (additions)](#yaml-pipelines-additions)
    - [Generative AI](#generative-ai)
      - [AxScript LLM/VLM toolkit](#axscript-llmvlm-toolkit)
    - [Runtime](#runtime)
    - [CLI and tools](#cli-and-tools)
  - [Breaking Changes](#breaking-changes)
  - [Fixed Issues Since v1.9.0](#fixed-issues-since-v190)
  - [Known Issues and Limitations](#known-issues-and-limitations)
    - [IMPORTANT - Memory leak in GStreamer software video decode (`gst-libav` 1.24.2)](#important---memory-leak-in-gstreamer-software-video-decode-gst-libav-1242)
    - [Europa](#europa-1)
    - [Model Zoo](#model-zoo)
    - [Pipeline Builder](#pipeline-builder-1)
    - [Compiler](#compiler-1)
    - [Runtime, driver & firmware](#runtime-driver--firmware)
    - [Other](#other)
  - [System Requirements](#system-requirements)
    - [Development Environment](#development-environment)
    - [Runtime Environment](#runtime-environment)
  - [Further Support](#further-support)


## Voyager SDK release notes v1.10.0

Voyager SDK v1.10.0 is the first release to support both generations of the Axelera AI Processing Unit: **Metis** (production) and **Europa** (for pre-production use only). The main new features in this release are as follows:

- **Europa support across the stack, for pre-production use.** Covered:
  - Support for the **Axelera Edge 232p PCIe card**, the first card with Axelera's new Europa AIPU
  - All Model Zoo models run on Europa: Computer Vision, LLMs and VLMs.
  - **Qwen3.8-27B available [Alpha]** on the 64GB Axelera Edge 232p PCIe card.
  - Firmware, driver, runtime, tools and documentation for Europa.
- **A single host driver for Metis and Europa.** The driver is renamed `axelera-driver-dkms` on Linux, and `AxeleraDriver` on Windows. A driver upgrade is mandatory.
- **Pipeline Builder** reaches General Availability (GA) and is fit for production use.
- **Model Zoo:**
  - All computer vision models now have a single-file model recipe in model_recipes/, showing how it can be compiled and run.
  - New generative AI models **[Alpha]** from the **LFM3**, **Domyn** and **Ministral 3** families, as well as **Qwen 3.8-27B** (multi-modal part of Qwen 3.8 is not enabled yet) on Europa.
- **AxGraph [Beta]**, the first public release of our new graph compiler stack with a PyTorch-standard **torchao** quantizer.
- **Firmware upgrades** are faster and easier; no power cycle needed.
- **AxMonitor** runs standalone (without root privileges) and has a web UI.
- **Improved container support**: Voyager SDK runtime can run in unprivileged Docker containers.
- **Platform support**
  - Support for Python 3.14.
  - Support for PyTorch 2.15.
  - Support for Ubuntu 26.04 as a host operating system.

### Release Support

Axelera AI will provide bug fixes for the Voyager SDK v1.10 release branch for 12 months from its release date, until December 21st, 2027, and security fixes for 24 months, until December 21st, 2028 for production use cases. Fixes will be delivered as patch releases (v1.10.x) and cover stability issues, accuracy regressions, and security vulnerabilities in the SDK and its bundled dependencies. New features, models, and host platforms will not be added to this release.

Extended support beyond 24 months is available as an optional paid service, on a per-contract basis; contact your Axelera AI representative for details. This support commitment applies only to v1.10.

### Deprecation Notice

As the Voyager SDK evolves towards the future, we will retire legacy components and APIs in favor of new ones which can support new Axelera AI platforms, a wider range of state-of-the-art models and use cases, offering higher accuracy, performance and efficiency. In particular:

- The **YAML pipeline flow** (including `deploy.py` for model deployment, `inference.py` and `InferenceStream` for running inference, YAML files for models and pipelines) is **deprecated** and will be removed in an upcoming release in Q1'27. It is succeeded by **Pipeline Builder** which is ready for production use, with same-or-better support vs the legacy YAML-based pipelines. You are encouraged to start migrating your applications to Pipeline Builder today.
- **AxRelay**, the legacy compiler will in the future be fully replaced by the **AxGraph** graph compiler. AxGraph brings significantly higher model & operator coverage, as well as better performance and accuracy. AxGraph will be production-ready in an upcoming release in Q1'27. Accordingly, AxRelay will be deprecated in Q1'27 and removed from the SDK in Q2'27.

### Release Qualification

This is a production-ready release of Voyager SDK for **Metis**. For **Europa** it is a **pre-production** release: suitable for evaluation, development and pre-production deployments, but not for production deployments.

Software components and features that are in development are marked with one of the following maturity labels:

- **Experimental:** May change or be removed without notice; no support guarantees.
- **Alpha:** Usable but incomplete; breaking changes possible.
- **Beta:** Feature-complete but not fully stable; committed to developing this further in future releases.

## Installation and Compatibility

### IMPORTANT - Driver upgrade is mandatory (and the driver is renamed)

The minimum supported PCIe driver is raised on both platforms, and older drivers are rejected by the runtime. One driver package now supports both Metis and Europa.

- **Linux**: install `axelera-driver-dkms` **1.8.6**. Use `axdevice driver --install` to install the pinned version.
  - The kernel module is renamed `metis` to `axelera_aipu`, and the sysfs class `/sys/class/metis` to `/sys/class/axelera_aipu`. `/sys/class/metis` remains as a symlink, but it appears only after the first device has probed.
  - The package is renamed `metis-dkms` to `axelera-driver-dkms`. An empty transitional `metis-dkms` package performs the switch.
    - On Debian based systems `apt upgrade` switches automatically; `apt-get upgrade` **holds the switch back**; use `apt install axelera-driver-dkms` or `axdevice driver --install` instead. Afterwards, `sudo apt remove metis-dkms` drops the transitional package.
    - On Red Hat based systems `dnf upgrade` switches automatically.
  - Going back to a driver older than 1.8.1 requires `sudo apt purge axelera-driver-dkms metis-dkms` first. SDK 1.9 and earlier run on any 1.8.x driver when installed with `--no-driver`.
- **Windows**: install **AxeleraDriver 1.5.0**. The driver, INF, service and `.sys` file are renamed from `MetisOmega`. Devices appear as "Axelera AI Metis AIPU" / "Axelera AI Europa AIPU", and the device interface GUID is unchanged. The new `install-windows.ps1` removes old drivers and installs the new one (see Installation).

### Firmware

- On Metis, a firmware update is not required. See [Compatibility Matrix](https://github.com/axelera-ai-hub/voyager-sdk/blob/release/v1.10/RELEASE_COMPATIBILITY_MATRIX.md).
- On Europa, a firmware update is mandatory.

> **IMPORTANT: Special Firmware update procedure for Europa EAP (Early Access Program) boards.**
>
> If you have a Europa **232p EAP version, recognizable by its AUX power connector** (later versions no longer need it), please follow this [special firmware update procedure](https://github.com/axelera-ai-hub/voyager-sdk/blob/release/v1.10/RELEASE_COMPATIBILITY_MATRIX.md#special-firmware-update-procedure-for-europa-eap-early-access-program-boards). The regular updater (`axdevice --flash-update`) will work for future updates after this.

- **Regular Firmware update command**: for both Metis and Europa boards, the firmware can be upgraded using `axdevice --flash-update`, which will update both the device firmware and board controller to the versions recommended by the release, in one pass and with no power cycle, on both Linux and Windows.
  - `interactive_flash_update` still works but is deprecated; it will be completely removed in upcoming releases.

### AxModel format

- **AxModel moves from 5.0 to 6.0**: every model declares at least one graph, and inputs/outputs move under `graphs/<name>`.
- The v1.10 runtime converts AxModel 5.x (flat and v5 graph documents) on load, so **models deployed with v1.9.0 still load**.
- Models compiled with v1.10.0 **cannot be loaded by a v1.9 runtime**.
- Re-deploying with the v1.10.0 toolchain is recommended, to pick up the compiler and fused-postamble improvements described below.
- The graph compiler (AxGraph) now writes an Execution Plan (`execution_plan.json`, plan version 1.3) instead of `manifest.json`. The runtime reads plan versions 1.x up to 1.3.

### Installation

- `install.sh` (a.k.a. "classic installer") is deprecated and no longer shipped or documented as an installation method. See `docs/user-guides/sdk-install.md` for the recommended installation method.
- **[Beta] Python 3.14** is supported: SDK environments and release wheels cover **Python 3.10 to 3.14**
  - **Python 3.10 end of life:** Python 3.10 reached the end of life on 2026-10-01. While we support it for this release, we advise against using it in production.
  - **[Deprecation warning]** Support for Python 3.10 will be dropped in a future release.
- **Torch support:** Support for PyTorch extended up to PyTorch version 2.15.0
- **Ubuntu 26.04**: Supported, with no changes in the installation flow. The officially validated distributions remain Ubuntu 22.04 and 24.04.
- **Windows**:
  - The `axelera-runtime` **wheel is now built natively with MSVC** as a single self-contained `win_amd64` wheel.
  - **[Deprecation warning]** `axelera-win-device-installer.exe` and `axelera-win-runtime-installer.exe` are deprecated and will be removed in a future version.
    - `axelera-rt` now ships all the required dependencies and the Python wheels are built natively for Windows. Installation instructions in `docs/user-guides/windows-setup.md` have been updated.
  - **New** `install-windows.ps1` (quick-start style): abstracts away the installation instructions
    - Grants the Lock-pages-in-memory privilege.
    - Removes old drivers and installs AxeleraDriver with pnputil (`-Switchtec` for the 150p).
    - Installs Python 3.13 via winget, creates `venv-win` and installs the 1.10.0 wheels.
    - Optionally installs the Vulkan SDK.
- **NVIDIA Jetson**: new `docs/user-guides/jetson-setup.md` and `tools/jetson/axl-jetson-kernel.sh`, which builds an L4T kernel with DMABUF heaps (tested on R39.2 / JetPack 7.2 and R36.4.3).
- **[Alpha] RiscV64 hosts support**:
  - Almost the complete VoyagerSDK inference feature set available on RiscV hosts. For more details see the complete notes in RISC-V User Guide.

### Release Compatibility Matrix

The following document describes the recommended and supported versions of firmware and driver per Voyager SDK release. Consult it before installing or upgrading a card or Voyager SDK release:  
[RELEASE_COMPATIBILITY_MATRIX](https://github.com/axelera-ai-hub/voyager-sdk/blob/release/v1.10/RELEASE_COMPATIBILITY_MATRIX.md)

> **Tip!** `axversion` outputs the SDK version and `axversion --driver` outputs the driver version. `axdevice` outputs the firmware and board controller firmware version, and now also the loaded driver version.

## New Features / Support

### Europa

Europa is Axelera's new AIPU (AI Processing Unit).

v1.10.0 supports Europa silicon for **pre-production** use; production deployments are not yet supported. Metis and Europa are documented together: unless a page says otherwise, everything in the customer documentation applies to both generations.

#### Hardware comparison

|  | Metis | **Europa** |
| --- | --- | --- |
| AI cores | 4 | **8** |
| Default clock | 800 MHz | **1200 MHz** |
| Peak INT8 | \~214 TOPS | **\~629 TOPS** |
| DDR | Up to 16 GB | **Up to 64 GB** |
| Products | Axelera Embedded 110m, 113m, 111c; Axelera Edge 130p; Axelera Server 150p | **Axelera Edge 232p** |

- See also `hardware-install.md` regarding hardware installation instructions.
- Europa devices (as reported by axdevice) are named `europa-0-<bus>-0` (e.g. `europa-0-2-0`).

#### Models and generative AI on Europa

A model compiled for Metis needs to be recompiled to run on Europa.

- AxGraph can compile models for both Europa and Metis.
- the `axzoo` tool and build scripts for AxScript models take `--generation EUROPA`.
- YAML pipelines: `deploy.py` / `inference.py` detect the device and compile for it (override with `--board`)

**Chat with an LLM or VLM on Europa** using prebuilt models, see the new guide `docs/user-guides/llm-vlm-europa.md`.

LLM and VLM performance on Europa is reported in section [New Models Supported: LLMs](#llms-and-vlms).

#### Device runtime, boot and firmware update on Europa

**IMPORTANT**: special firmware update instructions for customers who have a Europa 232p EAP (Early Access Program) card, recognizable by its AUX power connector: see [Special Firmware update procedure for Europa EAP (Early Access Program) boards](https://github.com/axelera-ai-hub/voyager-sdk/blob/release/v1.10/RELEASE_COMPATIBILITY_MATRIX.md#special-firmware-update-procedure-for-europa-eap-early-access-program-boards).

- **Cold boot and reboot**:
  - `axdevice --reboot` cold-boots a Europa card through its board controller. This is a new addition if you received an Europa EAP board and release. If you are new to Europa, please refer to the help menu to learn more on this command

#### Power, thermal and monitoring

- **Active power control (APC) on Europa**:
  - A closed loop measures the 12 V and 3V3 rails at 500 Hz and adjusts hardware operation to stay within a power limit.
  - `axdevice --set-power-limit` can be used to set a custom power limit on Europa. Setpoint range is 25 W to 75 W (default).
- **Auxiliary power detection** by strap test at boot. With aux power connected (on 232p cards that have one), power control is off and getting or setting the power limit will report "external power".
- On Europa cards, it is no longer necessary to manually set MVM limits to throttle HW operations. Users can set a power limit directly. The manual MVM limit is rejected on Axelera Edge 232p.
- **Thermal**:
  - Throttling thresholds: AI cores and SoC throttling on at 80 °C / off at 77 °C; PVE throttling on at 85 °C / off at 82 °C.
  - The Linux driver exposes the Europa temperature through hwmon (Linux kernel's hardware monitoring subsystem), so it shows in `sensors`.
- `axmonitor` monitors Europa: power on the Axelera Edge 232p, per-core `thermal_warning` / `thermal_throttling` events, and a thermal events report.
- `axddr` tests Europa DDR banks (DDR0 & DDR1):
  - `fastcheck` (about 15 s) is the default on Europa and prints a seed; replay a run with `--seed`.
  - `fullcheck` is new.
  - `--chunk-size` defaults to 64 MiB on Europa.

#### Runtime and compute

- The `axrunmodel` benchmarking tool uses all AI cores by default, `clock_profile` defaults to 1200 MHz, and `clock_profile_core_N` / `mvm_utilisation_core_N` take N up to 7.

#### Compiler

- The AxScript and AxGraph paths compile natively for Europa. AxRelay can compile for Europa too (`generation=europa`)

### New Axelera AI Cards and Systems

- **Axelera Edge 232p** (1-chip Europa PCIe card, see the Europa section above).
- **Axelera Embedded AI-SBC MP 2 GB and 8 GB** memory variants.

### Host Platform Support

#### Operating systems, kernels and CPUs

- Officially supported distributions remain **Ubuntu 22.04 LTS and 24.04 LTS**; Ubuntu 26.04 is supported by the installer and build scripts but has not received the same level of testing as 22.04 and 24.04.
- Linux kernel support remains **5.4 up to mainline**. The driver now builds on **kernel 7.2**.
- **Python** support from **3.10** to **3.14**.
- **PyTorch** support up to **2.15**.
- **NVIDIA Jetson** setup guide and kernel build script (see `docs/user-guides/jetson-setup.md` for more information).
- **Windows**:
  - Self-contained MSVC runtime wheel (see also Installation section).
  - AxeleraDriver 1.5.0 is now certified for both Metis and Europa.
  - New `axdevice` subcommands on Windows: `cmd`, `mem`, `dma`, `trace`, `dma-regs`, `fwtrace` and `grant-large-pages`.
- Embedded GPUs:
  - Jetson Orin, i.MX95 Mali-G310 and Mali-G610 Vulkan/OpenCL fixes.
  - OpenCL works on Rusticl / Raspberry Pi.

The full list of Validated Host Systems for Axelera Metis Cards is available [here](https://docs.axelera.ai/docs/hardware/metis/common/validated-host-systems).

### Model Zoo, `axzoo` and model recipes

**Model recipes.** Every zoo model comes with a recipe: one standalone Python file in `model_recipes/` that shows the whole path of that model on Metis or Europa. It quantizes and compiles the model, runs it end to end with Pipeline Builder, and measures its accuracy with that same pipeline. You no longer need to read the `axelera.app` code to find out how a model is built. Model recipes are good starting points for your own projects.

New in this release:

- **Choose a pipeline variant.** A recipe from `axzoo fork <model> --script` can now offer several pipeline variants (`VARIANTS`); pick one with `--variant`.
- **Works from a wheel install.** The zoo wheel now carries `model_axscript/` and `model_recipes/shared/`, so demos and recipes can run without cloning the SDK release repository.

#### [Beta] `axzoo`

`axzoo` [Beta] is the command-line tool that organizes the Model zoo. It finds, builds, runs and evaluates Model Zoo models. Apart from Zoo management, It can be used to quickly benchmark models, recreate model recipes with different pipeline options, or to keep your own models in the zoo config format. `axzoo build` needs only the compiler; `run`, `benchmark` and `eval` use Pipeline Builder. Reference: `docs/reference/tools/axzoo.md`.

- **New build flags:** `axzoo build <model> --generation {OMEGA,EUROPA}` (OMEGA is Metis) and `--num-cores N` now work for vision models. LLM builds also take `--prefill-batch-size`, `--decode-batch-size` and `--cal-threads`.
- **Faster iteration.** `run`, `benchmark` and `eval` reuse your last build instead of rebuilding.
- **Chat with any LLM** in the browser or the terminal with `axzoo demo <model> [--ui web|terminal]` (install `axelera-zoo[demo]` for the browser; no `torch` needed), or ask one question with `axzoo run <model> "your prompt"` (`--stream`, `--interactive`). The browser page also runs Qwen3-VL on images and video. `axzoo demo` replaces `axllm`.
- **Evaluate on part of a dataset.** `axzoo eval` now takes `--samples`, `--sample-range` and `--variant`.
- **Evaluate vision-language models** on DocVQA, ChartQA, OCRBench and MMStar (install `axelera-zoo[vlm-eval]`).
- **Choose what `axzoo report` measures.** Pick it with `--measure {all,perf,accuracy}`, and set `--context-size` (for example `--ctx 64k`), or `--no-fp32` to skip the FP32 reference.
- **Hardware video decode on or off** for recipes, `axzoo run` and `axzoo benchmark`: `--enable-hardware-decoder` / `--disable-hardware-decoder`.

#### AxGraph [Beta] models

AxGraph, the new graph compiler, moves to Beta in v1.10 and 54 computer vision models are ready on it. You can build any of them with `axzoo build --backend axgraph`, and `axzoo list` shows the backends of each model. AxGraph will replace AxRelay when it reaches performance parity.

- **Vision transformers (ViT, DINOv2): use AxGraph.** Build them with `--backend axgraph`. AxGraph models run in Pipeline Builder and give the best performance. And AxGraph keeps improving. AxScript vision models published in the Zoo in 1.9 are all moving to Axgraph going forward.
- **54 models are ready on AxGraph:** 19 image classifiers (ResNet-18 to ResNet-152, MobileNetV2, MobileNetV4, EfficientNet-B1 to B4, ResNet-10t, SqueezeNet, ViT-S/B/L), YOLO26 object detection, oriented-box detection, pose, instance segmentation, semantic segmentation and depth models, YOLO11x, and DINOv2 segmentation and depth., including 16 ImageNet classifiers and 28 YOLO26 models.
- **Multi-core sharding**: models can be compiled to use several cores (`--num-cores`) for lower latency. Pipeline Builder also supports this. Below is an example showing the performance impact of this setting. Using 4 cores, you get \~3x better latency, with a -20% throughput (FPS) drop as a tradeoff.

**dinov2_seg_vitb14_ade20k_linear (Metis)**

| `--backend axgraph` `--num-cores N` | Input resolution | End-to-end latency (ms) | End-to-end FPS |
| --- | --- | --- | --- |
| 1-core\* | 518 × 518 | 127.8 | 28.4 |
| 4-core (sharded) | 518 × 518 | 44.1 (2.9× better) | 22.7 (−20.1%) |

\*video frames dispatched to all cores, round-robin. Each core runs a single-core model

**Performance today.** Through Pipeline Builder on the same host and card, AxGraph reaches a median 63% of AxRelay throughput over 44 CNN models, at the same accuracy (within 1.5 points).

- YOLO26x depth estimation is 24% faster than AxRelay
- ResNet-18 to ResNet-152 run at 91 to 94% of AxRelay. YOLO26 semantic segmentation is at parity.
- YOLO26 instance segmentation (13 to 30%) and most YOLO26 object detection, pose and oriented-box models (21 to 70%) lag the most; for those, AxRelay gives the highest throughput in this release.
- **Vision transformers are faster on AxGraph than on AxScript in v1.9.**
  - DINOv2 segmentation L/14 (518x518px): 10.8 fps, up from 6.1 fps
  - DINOv2 depth S/14 (518x518px): 79.6 fps up from 20.7 fps at 224x224 previously.
  - ViT-L/16 (224x224px): 21.3 fps, up from 8.85 fps.
  - Detailed performance numbers in [Model Zoo Explorer](https://docs.axelera.ai/model-zoo-explorer/).

**Move your AxScript vision models to AxGraph.** If you use a ViT or DINOv2 model from the v1.9 AxScript Model Zoo, build its AxGraph version with `--backend axgraph`. AxGraph compiles ONNX and `torch.export` models with generic operator support, and its performance will keep improving in the coming releases.

#### Licences and weights

- **Licences come with the weights.** Each downloaded weight comes with its licence file. Models whose weights we cannot redistribute ship with instructions to fetch them yourself: RetinaFace, YOLO-NAS, YOLOv4, OSNet, SBS50, FaceNet, UNet-FCN, YOLOX-X CrowdHuman and the YOLO26 Cityscapes models.

#### New Models Supported

##### LLMs and VLMs

New generative AI models **[Alpha]**: Qwen3.8-27B; LFM3-1.7B and LFM3-VL-2B; Ministral 3 3B and 8B (VLM); Domyn Edge 4B.

- **Qwen3.8-27B supports speculative decoding** with Multi-Token Prediction (MTP) and reaches 16 tok/s with speculative decoding on a single Europa chip. It requires a 64GB Europa card.
- **Qwen3.8-27B:** the multi-modal part of Qwen 3.8 is not enabled yet. Text only for now.

##### ViTs (Vision Transformers)

ViT models (vanilla ViT, dinov2 semantic segmentation and depth estimation, Small/Base/Large) now run with improved performance using AxGraph. There is no more reason to use the AxScript versions from 1.9.

##### Performance

Performance on Europa and Metis: see [Model Zoo Explorer](https://docs.axelera.ai/model-zoo-explorer/)

##### YAML zoo models now in `axzoo`

59 models from the YAML zoo now come with an `axzoo` recipe, built with AxRelay, so you can build, run, evaluate and measure them with `axzoo`. `axzoo list` then filter for backend AxRelay to see the list.

### Model Compiler

#### [Beta] AxGraph Compiler

AxGraph, our MLIR-based graph compiler, moves to Beta. It takes a PyTorch model, a `torch.export` program (`.pt2`) or an ONNX file, quantizes it with a torchao PT2E quantizer, compiles the graph to AxeleraScript and produces a `.axm` that Pipeline Builder can load.

**Input and build**

- **Compile your own model.** Quantize with `axelera.graph_compiler.quantize`, compile with `axelera.graph_compiler.api.compile_single_graph(model, CompilerConfig(...), input_types)`.  
See:
  - `docs/user-guides/axgraph-quantization.md`
  - `docs/tutorials/pipeline-builder/model-compilation.md`
- **ONNX input.** An `.onnx` file is converted to a `torch.export` program by the graph compiler's ONNX importer (`axelera.graph_compiler.onnx_to_torch.convert_to_exported_program`). `.pt2` remains the preferred native format as it keeps more of the model structure. See `model_recipes/README.md#pytorch-model-onnx-or-pt2`
- **Start from a ready recipe.** More than 50 vision models have a standalone AxGraph recipe in `model_recipes/` that quantizes the model, compiles it and runs it in Pipeline Builder.
- **Europa builds.** The same recipe builds for Metis or Europa. Set `AXZOO_GENERATION=europa` when you run it; the recipe's `TARGETS` table passes the relevant compiler settings to `CompilerConfig`.  
See `model_recipes/README.md#metis-and-europa`
- **Quantize once, compile many times.** The quantized model is a standard `torch.export` program. You can save it with `torch.export.save` and re-compile without re-calibrating.  
See `docs/user-guides/axgraph-quantization.md#save-the-quantized-model-and-compile-later`.

**Quantization**

- **torchao PT2E quantizer.** One call with `quantize_pt2e`, or the standard torchao calls `prepare_pt2e`, calibrate, `convert_pt2e`, then `finalize`.  
See `docs/user-guides/axgraph-quantization.md`
- **Your own quantization algorithm.** You can add code before `prepare_pt2e`, in calibration, or after `convert_pt2e` (for example bias correction or AdaRound-style rounding); `finalize` then fits the chip's lookup tables on your result. You can also choose the activation range estimator with `AxeleraQuantizerConfig(activation_observer=...)` (`minmax`, `percentile:P`, `mse`, `ema`).  
See:
  - `docs/tutorials/examples/axgraph-custom-quantization.md`
  - `examples/axgraph_custom_quantization.py`.
- **Quantization-aware training.** Fine-tune with fake-quantizers using torchao's `prepare_qat_pt2e` and `AxeleraQuantizer(config, is_qat=True)`. Training can run on a GPU.  
See:
  - `docs/tutorials/examples/axgraph-qat.md`
  - `examples/axgraph_qat.py`.
- **SmoothQuant** for activation outliers is off by default. To add it: `quantize_pt2e(..., smoothquant=SmoothQuantConfig(alpha=0.5))`.  
See `docs/user-guides/axgraph-quantization.md`.
- **GPU calibration.** `quantize_pt2e(..., device='cuda')` runs calibration on the GPU. Model recipes use the GPU when one is present and check final accuracy on CPU, which is the reference.  
See `docs/user-guides/axgraph-quantization.md`.

**Performance**

- **[Experimental] Multi-core sharding.** AxGraph can compile a model for execution on multiple AI cores to reduce latency, at some cost to frame throughput. Set `num_cores` and `resources` on `CompilerConfig`. Pipeline Builder runs sharded models with no extra steps.

  If running with the AxRuntime low-level API, read the model's core count with `axr_num_model_cores()` (Python: `Model.num_cores()`) and connect with at least that many sub-devices.

  See `docs/tutorials/pipeline-builder/multi-core-sharding.md`.

**Run and measure**

- **Run in Pipeline Builder.** Load the `.axm` with `op.load`, like any compiled model, sharded or not. The compiler writes the execution plan Pipeline Builder needs by default (`emit_execution_plan=True`); set it explicitly in your build so it doesn't depend on that default. See `docs/user-guides/axgraph-quantization.md` (section "Run it with Pipeline Builder") and `docs/reference/pipeline-builder/model-formats.md`.

**Documentation and tutorials**

- New user guide: `docs/user-guides/axgraph-quantization.md`.
- New tutorials:
  - `docs/tutorials/examples/axgraph-custom-quantization.md`,
  - `docs/tutorials/examples/axgraph-qat.md`
  - `docs/tutorials/pipeline-builder/multi-core-sharding.md`.
- New examples:
  - `examples/axgraph_custom_quantization.py`
  - `examples/axgraph_qat.py`.

#### [Alpha] AxScript Compiler

- **Change in tiled core operations**:
  - Automatic tiling injection is deprecated and emits a `FutureWarning`.
  - Library kernels tile explicitly.
  - Affected ops: pool, prelu, softmax, dpu_cast, upsample_nearest2d, slice, expand, repeat and binary ops, with tiling in convolution, rope, split and PLA.
  - This can be controlled with `--no-tiling-injection` / `AXELERA_NO_TILING_INJECTION`.
- **Normalization kernels**: N-dim DPU-reduce RMSNorm/LayerNorm with Kahan summation, multi-core and fused int8 quantization.
- **AxeleraScript validation is on by default**: a unified `ValidateScript` pass checks DMA, MatMul, DPU, ODR, DWPU, IAU, datapath, IMC, register writes and constant scopes. Argument types and register lifetimes are enforced.
- **Error reporting**
  - Original exceptions cross the FFI boundary (`TVM_BACKTRACE=1`).
  - Memory overflows are reported at the source line, in MiB/KiB.
  - DPU allocation errors name the bank or block.
  - Large-input compiles no longer crash (512 MB compiler stack, adjustable with `AXELERA_COMPILER_STACK_SIZE_MB`, `AXELERA_COMPILER_RECURSION_LIMIT`).
- **Compilation time**: the TVM wheel now ships its Cython FFI extension reducing compilation times.
- **Execution Plan schema** (`axelera.compiler.execution_plan`, plan version 1.3), with the validator `python -m axelera.compiler.utils.validate_execution_plan`.
- LLM-related:
  - Continuous batching with per-row `seq_pos`.
  - Per-cache-slot arguments.
  - Batched SDPA mask.

#### AxRelay

**AxRelay**, the legacy compiler, will in the future be fully replaced by **AxGraph**, bringing significantly higher model & operator coverage, performance and accuracy. AxGraph will be production-ready in an upcoming release in Q1'27. Accordingly, AxRelay will be deprecated in Q1'27 and removed from the SDK in Q2'27.

In this release:

- `axelera-qtoolsv2` supports `torch` 2.14 and 2.15 and no longer depends on `torchvision` at runtime.
- A Resize at the model output stays on the host.
- 3-D MaxPool from dynamo export (LPRNet) and staged GlobalAvgPool for large inputs.
- `axelera-onnx2torch` supports `onnx` up to 1.20.

### Pipeline Builder

Pipeline Builder is ready for production use. It loads a compiled model (`.axm`), from a zoo recipe or from your own compilation, and runs an entire application around it: video decode, pre-processing, the model on the AI cores, post-processing, tracking and display. C/C++ APIs will follow in the next release.

The **YAML pipeline flow** (including `deploy.py` for model deployment, `inference.py` and `InferenceStream` for running inference, YAML files for models and pipelines) is **deprecated** and will be removed in an upcoming release in Q1'27. It is succeeded by **Pipeline Builder** which is ready for production use, with same-or-better support vs the legacy YAML-based pipelines. You are encouraged to start migrating your applications to Pipeline Builder today.

Pipeline Builder fits into a modular workflow, along with the other tools in the SDK:

- **Compiler**: turns your PyTorch or ONNX model into an `.axm`. It needs neither Pipeline Builder nor `axzoo`.
- **Pipeline Builder**: runs the `.axm` inside your application. This is the recommended way to run a model.
- **AxRuntime** (`axelera.runtime`): the low-level API under Pipeline Builder. It loads and runs an `.axm`, but you pad, quantize and dequantize the tensors and run the host steps yourself. Use it only when you need that control.
- **Model recipes and `axzoo`**: worked examples and the zoo tool (see the Model Zoo section).

The documentation maps each YAML step to its Pipeline Builder equivalent (`docs/reference/pipeline-builder/README.md`).

**Why move to Pipeline Builder:**

- **No GStreamer to install or debug.** Pipeline Builder does not depend on GStreamer and still streams video at full speed.
- **Pythonic operators that run natively.** You compose a pipeline from operators that each do one named job (resize, run a model, decode boxes, track, tile) and connect them in Python, so cascades, tracking and custom steps are easy to add. The work runs in native kernels on the CPU, GPU and AI cores, and `.optimized()` fuses neighboring steps.
- **The host steps around the model are done for you.** `op.load()` runs the plan the compiler stored in the `.axm`: quantize, pad, layout changes and the parts of the model that run on the host. You give it a frame and get results.
- **Model performance at parity or better.** A model runs at the same end-to-end speed as in the now deprecated YAML flow, or faster.

#### New Pipeline Builder features

- **Find small objects in large images with tiling.** `op.tiled(body, size=, overlap=, merge=)` cuts each frame into overlapping tiles, runs the model on every tile and on the whole frame, and merges the results (`merge='suppress'`, `'adjacent'` or `'none'`). It works for detection, segmentation, pose, NMS-free models and oriented boxes, spreads the tiles over the AI cores, and runs under `stream()`. Tutorial: `docs/tutorials/pipeline-builder/tiling.md`.
- **Run a heavy model on fewer frames.** `op.inference_rate(pipeline=, every=N)` or `target_fps=F` runs a model on a subset of frames and keeps its last result in between, for example a slow classifier behind a fast detector.
- **Cascade over any detector output.** `op.to_boxes(columns=, format=)` turns a raw detection array into boxes, so a second model can run on the crops even when the first model has no built-in decoder.
- **New building blocks**: read text and licence plates (`op.ctc_decode`), decode depth maps (`op.decode_depth_bins`), unwarp polar and fisheye images (`op.polar`), and turn segmentation output into a mask at frame size (`op.argmax`, `op.interpolate`, `op.warp_to_image_space`).
- **Your own operators map results back correctly.** An operator that resizes or crops declares it with `op.FrameGeometry`, so boxes from later steps land in the right place on the frame.
- **Replace the host steps in front of a model.** `op.load(file, using_preamble=Preamble(...))` runs your own kernel, a fused kernel or your own onnxruntime session options instead of the model's host pre-processing. `op.region_graph()` shows that host graph. Guide: `docs/reference/pipeline-builder/preamble.md`.
- **Load any compiled model as it is.** `op.load` runs the plan the compiler stores in the `.axm` (quantize, dequantize, layout changes, padding and host programs). Models that return the same tensor at several outputs now load too.

#### Faster pipelines with `.optimized()`

- **Faster post-processing with no code change.** `.optimized()` folds a model's output stage, decoding and NMS into one native step for YOLO, NMS-free pose, oriented-box and segmentation models, SSD, YOLACT, classifiers (softmax and top-k) and semantic segmentation.
- **Faster segmentation masks.** Upsampling and argmax now run in one pass.
- **See what was optimized.** `fusion_report()` returns what `.optimized()` changed, as data you can check in a test. Guide: `docs/reference/pipeline-builder/optimization.md`.

#### GPU pre-processing with Vulkan

- **Pre-processing on any Vulkan GPU**, including GPUs with no OpenCL driver. Resize, letterbox, colour conversion, perspective, lens (barrel) correction and polar unwarp run on Vulkan with `vulkan=True`, or for a whole pipeline with `optimized(policy='vulkan')` or `--optimize vulkan`.
- **The right device, picked automatically.** The default `auto` policy uses an OpenCL GPU when there is one, then a hardware Vulkan GPU, then the CPU. Software Vulkan (`lavapipe`) is used only when you ask for it.
- **Nothing extra to install.** The wheels include the Vulkan back end, and `libvulkan.so.1` is bundled on Linux. The shader compiler glslang is not bundled: point `AX_GLSLANG`, `PATH` or `VULKAN_SDK` at it.
- **Same accuracy on either GPU API.** Across 58 zoo models, Vulkan and OpenCL give identical accuracy.
- **Fewer copies.** Decoded frames in `dma_buf` memory go to Vulkan without a copy, and the model's input buffer is written in place on Vulkan and OpenCL.
- **See and choose the GPU.** The new `axclvkinfo` tool lists OpenCL platforms and Vulkan devices and shows which one the SDK will pick. `--cl-platform` picks an OpenCL platform by name: `cpu`, `auto`, `gpu`, or part of a name such as `rusticl`.

#### Video sources

- **Hardware video decode**: VA-API on Intel GPUs (with GPU de-tiling), Rockchip MPP, and Windows D3D11VA (when you ask for it). Turn it on with `hardware_decoder=True` in `create_source`, `stream`, `iter_results` and `benchmark_pipeline`, or with `AXELERA_VAAPI`. `cv.decode_path()` tells you which decoder runs. On Linux it needs a source build (see Known Issues). Guide: `docs/reference/pipeline-builder/hardware-decode.md`.
- **Steady playback of recorded video.** `@auto` pacing now releases each frame at its own timestamp, so long files no longer drift.

#### Display and rendering

- **Draw with your own Vulkan code.** `VKContext` is now a supported API for applications that own their render loop. Import dma-bufs, IOSurfaces and D3D11 textures without a copy, and use your own SPIR-V pipelines, offscreen targets and command buffers. Runs on X11, Wayland and Windows, and on macOS from a source checkout (there is no macOS wheel). Tutorial: `docs/tutorials/driving-the-vulkan-renderer.md`.
- **Build your application inside the SDK's windows.** Add your own drawables, layers and GLSL or SPIR-V pipelines to the renderer's frame. Lay out panes, resize and go full screen at runtime, follow display scaling, and handle pointer, scroll and key input with hit-testing. A window redraws only when something shown changes. The Vulkan renderer now does everything the OpenGL renderer does. Tutorial: `docs/tutorials/custom-vulkan-rendering.md`.
- **Show results over video** with `axelera.runtime.display`. Tutorial: `docs/tutorials/pipeline-builder/display.md`.

#### Tracking

OC-SORT improves in `op.Tracker` and in the YAML tracker:

- **Keep the same id after an object is hidden.** A track can carry an appearance embedding, so an object that comes back is matched by what it looks like. `emb_maturity_hits` and `alpha_young_emb` set how fast a new track's appearance settles.
- **Keep object classes apart.** With `class_aware`, a car is never matched to a person. `class_groups` lets related classes share an identity, for example car, motorcycle, bus and truck.
- **Know when two tracks were the same object.** When ID recovery finds that a new track is an old one, the result lists the ids it replaced (`merged_from`), so anything you stored under the old id can move to the new one.
- **Stop short fragments from renaming long tracks.** `rec_track_min_hits` sets how often a track must be seen before it can be recovered; `rec_merge_keep_most_hits_id` keeps the id of the track seen more often.
- `available_algorithms()` now also lists TrackTrack.

#### Sharing the card and using several cores

- **Share the card with other applications.** A pipeline now starts when another process already uses some AI cores, and closing a pipeline gives its cores to the next one. A device call that does not answer within 10 s raises an error instead of hanging your application.
- **[Experimental] Multi-core sharding:** for lower latency (AxGraph models). A model compiled for N cores runs on N free cores on the same chip. Tutorial: `docs/tutorials/pipeline-builder/multi-core-sharding.md`.
- **See how busy each core is.** `Scheduler.load()` returns the load of every core.
- **Batch from inside a pipeline.** `batch()` now works from a step that runs on a scheduler worker.
- How the scheduler picks devices and shares cores, with `stream()`, `batch()` and several streams: `docs/reference/pipeline-builder/running-pipelines.md`.

#### Find your bottleneck

- **See what crosses between host and device.** The benchmark report has a new Boundary section: the bytes that cross per frame, and the build setting that causes padded or float32 transfers.
- **More from the operator profiler.** `OperatorProfiler(gil=True)` also shows time spent waiting for the Python lock, results come over rolling windows, and `Scheduler.attach_profiler()` attaches it to a running scheduler.
- **See a whole run on a timeline** with Tracy, across Pipeline Builder and the YAML GStreamer path (source build, `AX_ENABLE_TRACY=ON`).  
Tutorials:
  - `docs/tutorials/tracy-profiling.md`
  - `docs/tutorials/pipeline-builder/tracy-timeline.md`.

#### Saved pipelines and other changes

- **Saved pipelines (`.axe`) state what they need.** Format 2.0 writes every parameter, what the pipeline requires, where it came from and which kernels it uses, so a mismatch gives a clear error. Your own operators are recorded by `module:QualName`.
- Host-only pipelines run on a machine with no Axelera driver.

#### YAML pipelines (additions)

- **Pre-processing on Vulkan GPUs.** All eight OpenCL pre-processing steps also run on Vulkan. `--enable-vulkan` / `--disable-vulkan` now fall back in order: OpenCL, then hardware Vulkan, then the CPU.
- `--cl-platform` picks the OpenCL platform by name: `cpu`, `auto`, `gpu`, or part of a name such as `rusticl`.
- **Less CPU work before the model.** The quantizing `resize_cl` also adds the AIPU padding, and AxInferenceNet `dmabuf_passthrough` writes the model input buffer in place.
- **Device warnings on screen.** `--show-device-log` (on by default) shows unusual device log lines as warnings.
- **Batched models run asynchronously.** The async executor batches frames of batched models. The async AxRuntime API (`axr_run_async_model_instance`, `ModelInstance.run_async`, `max_inflight`, `max_pending`) is now public; see `examples/axruntime/python/axruntime_async.py`.
- Metis chip-down boards are supported.
- `--multi-res-layout`, with click-to-select and click-to-swap, works on the Vulkan and OpenCV renderers as well as OpenGL.

##### New demo scripts and examples

| Example | Description |
| --- | --- |
| `examples/pipeline_builder/tiled_detection.py`, `tiled_detection_raw.py`, `tiled_pose_raw.py`, `tiled_segmentation.py`, `tiled_cascade.py` | Find small objects in large frames with tiling |
| `examples/pipeline_builder/cascade_raw_tensors.py` | Run a second model on boxes from a raw detection array (`op.to_boxes`) |
| `examples/pipeline_builder/detection_inference_rate.py` | Run a model on a subset of frames (`op.inference_rate`) |
| `examples/axruntime/python/axruntime_async.py` | Run a model asynchronously with AxRuntime |
| `examples/axgraph_custom_quantization.py`, `examples/axgraph_qat.py` | Quantize your own model for AxGraph, and fine-tune it with QAT |

##### New tutorials

| **Page** | **Topic** | **Location in release repo** |
| --- | --- | --- |
| Tiling Large Frames | Find small objects by running a detector on overlapping tiles | `docs/tutorials/pipeline-builder/tiling.md` |
| Multi-Core Sharding (experimental) | Split one model over several AI cores to cut latency (AxGraph models) | `docs/tutorials/pipeline-builder/multi-core-sharding.md` |
| Displaying Results | Draw pipeline results over video | `docs/tutorials/pipeline-builder/display.md` |
| Profile a Pipeline with Tracy | Build with Tracy, capture a run and read the profile | `docs/tutorials/tracy-profiling.md` |
| Read a pipeline on a Tracy timeline | Compare one pipeline run four ways on a timeline | `docs/tutorials/pipeline-builder/tracy-timeline.md` |
| Pipeline optimization | What `.optimized()` fuses and how to check it | `docs/reference/pipeline-builder/optimization.md` |
| Running Pipelines | Device choice, core sharing, `stream()`, `batch()` and several streams | `docs/reference/pipeline-builder/running-pipelines.md` |
| Preambles | Run or replace the host steps in front of a model | `docs/reference/pipeline-builder/preamble.md` |
| Hardware decode | Decode video on the GPU instead of the CPU | `docs/reference/pipeline-builder/hardware-decode.md` |
| Driving the Vulkan renderer | Use the SDK's Vulkan context from your own render loop | `docs/tutorials/driving-the-vulkan-renderer.md` |
| Custom Vulkan rendering | Draw your own content inside the SDK's windows | `docs/tutorials/custom-vulkan-rendering.md` |
| NVIDIA Jetson Setup | Build a Jetson kernel the SDK can run on | `docs/user-guides/jetson-setup.md` |
| Quantizing a model for AxGraph | Quantize a PyTorch model, with custom algorithms and quantization-aware training | `docs/user-guides/axgraph-quantization.md` |

### Generative AI

#### AxScript LLM/VLM toolkit

- **New torch-free LLM API.** `CompiledCausalLM.from_pretrained(artifact).generate(...)` runs a compiled LLM without PyTorch. Only the Transformers tokenizer is needed. `generate(...)` accepts transformers-style arguments (max_new_tokens, temperature, top_p, top_k), and samples on numpy with no torch installed. This is useful for edge deployments.  
Tutorial: `docs/tutorials/axscript/llm-huggingface.md`.
- **Serve several requests at once.** A model can be built with a batch dimension. Continuous batching gives each request its own row slot and sequence position, and the output layer (`lm_head`) runs batched on the device. Batched decode is available for LFM2, LFM2.5, LFM3, Domyn Edge, Qwen3.8-27B, SmolVLM2, Qwen3-VL, LFM2.5-VL, LFM3-VL and Ministral 3.
- **Faster generation with speculative decoding**, first on Qwen3.8-27B. Qwen3.8-27B drafts several tokens at a time with its own multi-token prediction (MTP) layer, and checks them in one pass. It is the first model in the SDK to do this. The output is identical to plain decoding. Speculative decoding runs at batch 1. A batched build (`--decode-batch-size` 4) decodes without it.
- **Shorter time to first token with multi-core chunked prefill**. The prompt is split into chunks and processed on several cores. Qwen3-VL now prefills this way. The new LFM3 model prefills on 4 cores, and the new Qwen3.8-27B and Domyn Edge 4B models use all 8 cores of a Europa card.
- **One command per model type.** VLMs have their own command, `python -m model_axscript.vlm`.
- **New options**: set the batch sizes (`--batch-size`, `--prefill-batch-size`, `--decode-batch-size`), the prefill chunk length (`--chunk-len`), run the output layer on the device (`--device-lm-head`), set calibration threads (`--cal-threads`), and pass a prompt, stream the answer or turn on thinking mode (`--prompt`, `--stream`, `--think`).
- **One chat tool.** `axzoo demo` replaces the `axllm` / `axelera-llm` chat, and `python -m axelera.zoo.demo.qwen3vl` replaces the Qwen3-VL page.
- **LLMs now compile only through the AxScript path** (`model_axscript.llm`, `axzoo build --backend axscript`). LLM compilation via AxGraph and the `model_recipes/llm` scripts have been removed.

### Runtime

- **Executor v2 is the default** for every model. The previous version of the executor remains available with `AXR_TARGET=v1` or connection property `target=v1`. Executor v2 includes the following changes:
  - Blocks instead of spinning in the synchronous path.
  - Merges and batches device-to-host and host-to-device transfers.
  - No staging buffers for dmabuf IO.
  - Evicts job-descriptor memory when it runs out.
- `AXR_API_VERSION` **3.3** to **3.7**:
  - Execution Plan: `axr_model_execution_plan()`, header `axruntime/execution_plan.h`, Python `Model.execution_plan()`.
  - Multi-graph models: `axr_get_model_graphs`, `axr_get_graph_tensors`, `axr_run_graph_model_instance`; Python `Model.graphs()`, `graph_inputs()`, `graph_outputs()`, `ModelInstance.run_graph()`.
  - Board capabilities: `axr_device_board_capabilities()`, Python `BoardCapability`, `DeviceInfo.board_capabilities`; board type `AXR_BOARD_METIS_CHIPDOWN`.
  - Miscellaneous:
    - `axr_reset_model_instance()` / `ModelInstance.reset_state()`.
    - `axr_list_devices_ex()` with `device_firmware_check` / `Context.list_devices(load_firmware=)`.
    - `axr_driver_version()` / `axr_driver_name()`.
    - `axr_num_model_cores()` / `Model.num_cores()`.

### CLI and tools

- `axdevice`:
  - `--flash-update` can be used to update the flashed firmware (see also [Firmware](#firmware)):
    - `--flash-force` rewrites even if already at the target version.
    - `--flash-two-stage` (Metis) stops so you can power-cycle by hand. This can be used to update only the Metis firmware without updating the board controller firmware; use with caution.
    - `-y`, `--target {europa,metis}` and `-d` are supported.
  - Prints the loaded driver version and warns when the driver is older than the minimum or a PCIe link is narrower or slower than the device can use.
  - MVM limit is hidden from the default listing; `--get-mvm-limitation` is new (1xx product line only). A `power-limit=` field is shown on the 113m and 232p.
  - Firmware is loaded only on the devices selected with `-d`.
  - `axdevice driver` handles the module rename and prints a switch hint.
- `axmonitor`:
  - Standalone by default (`--source local`); `axsystemserver` is legacy (`--source zmq`).
  - Web UI (`--ui web`, `--web-port`, default 8080); `--ui auto|gui|console|web`.
  - Monitors every device by default.
  - Thermal events, also recorded in `--export jsonl`.
- `axdownloadmodel`:
  - `--all` continues past failures and exits 1 with a summary.
  - On a checksum mismatch, the manifest is re-read once before failing.
- `axdownloadmedia`: new `@perf` category.
- `axddr`: added Europa support (see [Europa section](#power-thermal-and-monitoring)).
- `axcompile` is the compiler CLI (Command Line Interface) for AxRelay. There is no equivalent CLI tool for AxGraph. Please use AxGraph in Python. See `model_recipes/`.

## Breaking Changes

1. **The Driver package has been renamed.** Linux `metis-dkms` became `axelera-driver-dkms`, the module `metis` became `axelera_aipu`, and the sysfs class `/sys/class/axelera_aipu`. Windows `MetisOmega` became `AxeleraDriver`. While the change is backwards compatible (SDK v1.9 or earlier will work with the new driver), changes may be needed in your scripts for installation and module loading due to the different package name.
2. **Europa firmware update is mandatory** on Axelera Edge 232p boards. Without it, runtime reload and `axdevice --reboot` fail. See [Firmware](#firmware).
3. **AxModel 6.0.** Models compiled with v1.10 do not load on a v1.9 runtime. Model-level inputs/outputs on a multi-graph model raise `ValueError` (C API: `AXR_ERROR_INVALID_ARGUMENT`). AxGraph `.axm` archives carry `execution_plan.json` instead of `manifest.json`.
4. **Device naming.** libaxldev and the docs use the dash form (`metis-0-2c-0`). The colon-delimited form copied from previous releases no longer selects a device.
5. **`axdevice` output has changed.** The per-core clock and `mvm=` fields are gone, `power-limit=` is new, `bcver` is omitted without a board controller, and the driver version is printed. Scripts that parse `axdevice` output must be reviewed.
6. **`axmonitor` defaults to `--source local`.** Users of `axsystemserver` must pass `--source zmq`.
7. `axdevice interactive_flash_update` / `interactive_flash_upgrade` are deprecated; use `axdevice --flash-update` instead. See [Firmware](#firmware).
8. **Pipeline Builder**
    - **Cascade results are in frame coordinates.** Results from a second model inside `op.for_each` now use the coordinates of the original frame, and the `BBox._frame*` attributes are removed. Remove any `in_frame_of()` call on those results, or the boxes move twice. Size filters inside a cascade now measure in the frame.
    - **Saved pipelines** (`.axe` 2.0) from v1.10 do not load on v1.9 or earlier. Re-save a pipeline that contains your own operators. `IncompatibleAxeError` drops `file_version`, `supported_version` and `message`; read `written_by` and `installed` instead. `op.load('x.axe', ...)` refuses `core_allocation`, `device_config`, `using_preamble` and `using_postamble`, and `using_postamble=` accepts only a `Postamble`.
    - **Licence plate decoding**: `DecodeLPRNet` / `decode_lprnet` are removed; use `op.ctc_decode(blank_index=, class_axis=)`. `op.gather` is no longer public. `op.decode_semantic_segmentation` is deprecated: use `op.argmax(axis=1)` with `op.warp_to_image_space`.
    - **NMS**: `op.nms` has no `backend` option; the OpenCV and torch paths and the exact rotated IoU are gone. Oriented boxes (`box_format='xywhr'`) need `iou_metric='probiou'`.
    - **Missing geometry is an error.** `op.crop_roi(indices=)` and `op.to_image_space` raise when no resize or letterbox was recorded.
    - **Small output differences from v1.9**: quantization rounds half to even; YUV colour conversion follows OpenCV (up to 93 levels at sharp colour edges); CPU `pillow_bilinear` uses Pillow; GRAY to RGBA writes alpha 255. Crops of decoded video frames are planar, so boxes widen to even edges by at most 1 pixel, and `center_crop` refuses an odd size on subsampled frames.
    - **Buffers**: inputs must be contiguous arrays in native byte order, and outputs cannot be strided or read-only.
9. **YAML pipelines**
    - `inference.py --disable-opencl` alone now falls back to Vulkan; add `--disable-vulkan` for a CPU run. `--enable-opencl` / `--enable-vulkan` fail if that back end cannot run.
    - `--show-device-log` is on by default.
    - `half_pixel_centers` is now kept through pre-processing fusion, which changes the output of ten pipelines (TF SSD, TF2 ResNet-50 and some cascades).
    - Bicubic calibration is removed from 11 `timm` models, so deploying them again changes the quantized model.
10. **Model Zoo**
    - **LLMs build *only* with `axzoo build --backend axscript` (`model_axscript.llm`).** Removed: the AxGraph LLM backend, `LlmBuildConfig`, `LlmCalibrationConfig`, the `model_recipes/llm` scripts, and `axzoo benchmark --workload` / `--seq-len`.
    - **AxScript vision models (ViT, DINOv2) are deprecated.** Build them with `--backend axgraph`. The AxGraph versions have better performance both single-core and with 4-core sharding.
    - **Evaluation extras changed**: install `axelera-zoo[llm]` for LLM and `axelera-zoo[vlm-eval]` for VLM evaluation. `[eval]`, `[lm-eval]`, `[llm-eval]`, `[evalsuite]` and `[no-evalsuite]` are removed. A recipe's `--eval` needs `axelera-evalsuite` and now defaults to `--optimize auto`.
    - **AxGraph CNN builds use the new quantizer**: `model.ptgraph` is now `model.quantized.pt2`, override keys for the old quantizer are refused, and the calibration batch must be 1.
    - **VLMs** moved to `python -m model_axscript.vlm`; `python -m model_axscript` alone exits with an error.
    - **Custom weights**: a model built with `--weights` goes to a directory keyed by the checkpoint, so run and evaluate it with the same `--weights`.
    - **Rebuilt models can score differently from v1.9**: LLMs no longer calibrate on Alpaca, AxGraph CNNs use a new quantizer, and some reference numbers have changed.
    - **YOLO26 Cityscapes models** no longer download their weights: Cityscapes is for non-commercial use only. Follow the model's instructions to fetch them.
11. **`axelera-llm` and `axllm` are removed**: use `axzoo demo`. `python -m axelera.llm.demo_qwen3vl` is now `python -m axelera.zoo.demo.qwen3vl`. The YAML small-language-model cards that `axllm` ran are removed; Phi-3-mini and Velvet-2B have no replacement in this release.
12. **libaxruntime**
    - Only `axr_*` symbols are exported.
    - `AXR_BOARD_MAX` went from 8 to 9 (Python `BoardType.unknown` from 8 to 9).
    - `axr_read_device_configuration` omits keys the device does not support.
    - The `IAX_AXELERA_RUNTIME_SKIP_SO` escape hatch is removed.

## Fixed Issues Since v1.9.0

- Fixed a dmabuf leak of tens of GB when loading large models.
- Fused OpenCL/Vulkan resize wrote a wrong AIPU input border (zero point quantized twice) in v1.9.0.
- A channel-uniform normalize fold left channels 1 and 2 un-normalized on fused paths.
- D-FINE-N / DEIM scored about 0 mAP on the chip (strided NCHW view sent as NHWC). An onnxruntime Pad_Fusion bug in their preambles is also worked around.
- Ultralytics postamble on non-square inputs scaled y and height wrongly (e.g. yolox_x_crowdhuman 800x1440).
- `crop_rotated_roi` rotated by twice the angle.
- Postamble bindings did not validate tensors (SSD with more than 6 anchors wrote past arrays).
- `decode_scores` gave wrong class ids for classes 128 and above.
- `save=` silently did nothing on 14 operator classes.
- Fixed Metis probe hang after a warm reboot: the link came up but the chip behind BAR2 was not running; probe now resets and retries.
- Fixed a kernel panic on 150p hosts with an upstream PCIe switch on reboot or `axdevice --refresh`.
- Fixed stale job-ring completions on context reuse, which could return an output buffer before it was written.
- Fixed the v2 executor sharing one IO pool across lanes in double-buffer and async mode, so frames overwrote each other.
- Fixed `axrunmodel` allocating non-int8 inputs as int8, and hard-coding 4 cores.
- Fixed the power limit being re-applied on every configure call on Axelera Embedded 113m.
- Fixed a busy device being indistinguishable from a broken one, and a leaked per-process sub-device cursor refusing valid requests.
- Fixed crashes when `libaxruntime` shared a process with OpenVINO / upstream Level Zero.
- Fixed `--pcie-rescan` failing in containers because of a udev race.
- Windows:
  - MSI subscriptions were dropped across processes.
  - DMA was stuck on channel 0.
  - Large transfers completed early under DMA remapping.
  - The driver failed to start on a headless Windows Server 2025.
  - HLK failure.
  - Environment variables were ignored by libaxldev.
  - `axlogdevice` did not exit on Ctrl-C.
  - `axcmd --hwgen` index was wrong.
  - PNG decode in runtime2 failed.
- Pipeline Builder:
  - `batch()` inside a running pipeline hung.
  - `stream()` held finished frames up to 3 s.
  - A cascade's second model was stuck on 1 core.
  - `@auto` pacing drifted.
  - A source left open at exit aborted Python.
  - OpenCL kernels fell back to the CPU on the Intel CPU runtime.
  - Devices without image support could not build kernels.
  - OpenCL context use-after-free.
  - Work-group sizing broke on Rusticl / Raspberry Pi.
  - A SIMD channel-pad bug made device input depend on the host CPU.
  - Optimizing the head of a cascade and then the whole pipeline could give the second model's crops the unconverted frame.
  - `op.letterbox` failed on single-channel (GRAY) images.
  - At some sizes letterboxed content sat one pixel off its recorded position on the OpenCL and Vulkan kernels, so boxes mapped back landed about one model pixel off.
  - The `axelera-runtime2` wheel put a second copy of its library and headers at the top of `site-packages` (`lib64/` and `include/`; `bin/`, `lib/` and `include/` on Windows).
- Display:
  - `Surface.render()` could wait forever for a closed source, a failed draw or the `none` renderer, and on OpenCV and console could return an earlier frame.
  - `App.run()` returned at once when a `start_thread` worker had not yet created its first window or surface, so that surface never drew.
  - In multi-stream windows, labels ran over neighboring panes, and OpenCV left black columns between panes.
  - A Vulkan window stalled while it built text at a new size.
  - On Windows, the renderer could run a `glslang` script from the application's working directory.
  - The Run Inference in Python tutorial (step 5) and `examples/render_to_video.py` failed on the Vulkan and OpenCV renderers.
- YAML pipelines / AxInferenceNet:
  - `inference.py` hung on Ctrl-C, and the window closed at once on a single image.
  - Segfaults on batched multi-stream models at end of input, at exit, and at end of stream on slow models.
  - `loop=true` deadlock and rewind stalls.
  - Events lost for in-flight frames.
  - The ImageNet path re-downloaded the train split every run, and a stray `.ipynb_checkpoints` directory shifted every label by one.
- OC-SORT: the process exited after about `max_id` tracks for classes other than 0 or with ID recovery; a merge lost maturity; the `ocsort` alias failed.
- Embedded GPUs:
  - Jetson Orin lost Vulkan after about 20 teardowns.
  - Every Vulkan pipeline failed on the first frame on i.MX95 Mali-G310.
  - Mali-G610 renderer and NV12 plane issues.
- Model Zoo:
  - The fp32 reference was scored in bf16 under transformers 5.
  - SmolVLM2 evaluation failures.
  - Llama host RoPE.
  - Classifiers now resize with Pillow bilinear.
  - Padded-row KV cache and Qwen3.8 DeltaNet state.
- Compiler:
  - Large-input SIGSEGV / RecursionError.
  - IFD right-edge padding read 0.
  - Fused mul-add used two bank-B registers.
  - Multi-core matmul race.
  - Token-injection races.
  - `RemoveRedundantMvmPrgSyncs` assertion.
  - Several L1 overflows.
  - Quadratic compile times.

## Known Issues and Limitations

### IMPORTANT - Memory leak in GStreamer software video decode (`gst-libav` 1.24.2)

Unchanged from v1.9.0:

- Pipelines that decode H.264 in software through GStreamer's `avdec_h264` leak about 104 bytes per decoded frame per decoder (`gst-libav` 1.24.2 on Ubuntu 24.04).
- Mitigation: upgrade `gst-libav` to 1.28.3 or later, prefer hardware decode, or restart long-running pipelines periodically.

### Europa

- **Europa is supported for pre-production use only**; production deployments are not supported in v1.10.0.
- Only one process can use a card at a time for LLM workloads.
- The low-level axruntime Python examples in `examples/axruntime/python/` default to `--aipu-cores 4`, the size of a Metis chip. On Europa, pass `--aipu-cores 8` to use the whole chip.

### Model Zoo

- All LLMs and VLMs in the model Zoo are **Alpha**. LLM and VLM full accuracy testing is in progress. The numbers will be published and models qualified for production when it is done.

### Pipeline Builder

- **Batched builds are not available in Pipeline Builder.** Models that the YAML flow runs as batch-2 or batch-4 builds (for example ResNet-50) are faster there today. A few small models limited by the host (for example LPRNet and MobileNets) are also slower in Pipeline Builder. You can still use YAML pipelines to run them.
- **Hardware video decode is not in the Linux wheel.** The wheel's FFmpeg has no VA-API, so the wheel decodes video on the CPU whatever you choose. Build from source for VA-API or MPP. D3D11VA on the Windows wheel is not verified.
- VA-API is tested only on Intel integrated GPUs with the iHD driver. A 1080p stream holds about 130 file handles, so the 8th stream fails with the default `ulimit -n 1024`.
- Zero-copy into OpenCL is off with Intel GPU drivers older than 26.14; stock Ubuntu 24.04 ships 23.43.
- Asking for Vulkan where it cannot run raises an error instead of falling back. The Vulkan shader compiler (glslang) is not bundled. On Mali-G610 every Vulkan output is copied.
- Tiling: `merge='adjacent'` is experimental, small tiles with `merge='suppress'` can count an object twice, and tracking inside a tile is not supported.
- A model spread over several cores skips a device where another process holds a core.
- In `batch()`, a finished model keeps its cores until you close its pipeline.
- Tracy needs a source build (v0.14.0), and `gpu_timing=True` adds about 0.39 ms per OpenCL call.
- OpenCL pre-processing does not speed up with more host threads (carried over from v1.9).
- Optimize the complete pipeline once. Optimizing it in parts can run some steps on a slower path, or use a different color conversion kernel whose pixel values can differ by one level. `collect_declines()` reports it; see `docs/reference/pipeline-builder/optimization.md`.

### Compiler

- Automatic tiling injection will be removed in a future release.
- AVERAGE/SUM pooling with `ceil_mode` and non-integer upsampling are refused.

### Runtime, driver & firmware

- `--flash-two-stage` is Metis-only, and `--flash-force` does not cover the board controller. The only downgrade path is the Linux-only `interactive_flash_downgrade` and Linux-only `axdevice --flash-downgrade`.
- `Fail to dma alloc 400000`: the driver needs a 4 MiB contiguous host buffer per device (carried over).
  - Workaround: `echo 1 > /proc/sys/vm/compact_memory` and reload the module, or reboot.

### Other

- Performance variability on certain hosts: inference-only fps drops of up to 5 to 10 % on `yolox-x-crowdhuman-onnx` and `yolo11l-obb-dotav1-onnx` compared to v1.5 (carried over from v1.9).

## System Requirements

### Development Environment

For model compiling purposes, these are the host requirements:

| Requirement | Detail |
| --- | --- |
| OS | Linux Ubuntu 22.04, Ubuntu 24.04, Docker (on Windows or Linux), Windows + WSL/Ubuntu |
| CPU architecture | ARM64, x86_64 |
| Recommended CPU | Intel Core-i5 or equivalent |
| Minimum System Memory | 16 GB (large models may require swap partition) |
| Recommended System Memory | 32 GB (64 GB or more and a CUDA GPU recommended for LLM calibration) |
| Python | 3.10 to 3.14 |

### Runtime Environment

The runtime environment is expected to work on the following platforms:

- x86 hosts (Intel and AMD platforms) running Linux or Windows 11.
- Arm64 hosts running Linux.
- Riscv64 hosts running Linux.

See [validated host systems](https://docs.axelera.ai/docs/hardware/metis/common/validated-host-systems) for the list of validated hosts.

## Further Support

- For blog posts, projects and technical support please visit the [Axelera AI Community](https://community.axelera.ai/).
- For technical documents and guides please visit [docs.axelera.ai](https://docs.axelera.ai/).
