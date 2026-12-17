---
title: "Windows Setup"
---
# Windows Setup

This guide covers installing the Axelera software on **Windows 11**. The main path is native Windows: you install the driver and Axelera components directly on Windows without WSL.

> [!IMPORTANT]
> **What works where**
>
> | Feature | Ubuntu (Linux) | Windows (Native) | Windows (WSL2) |
> |---------|---------------|------------------|----------------|
> | Network deployment | Yes | No | Yes |
> | Inference | Yes | Pipeline Builder + AxRuntime APIs, Europa LLM chat and Qwen3-VL demo | No |
>
> Native Windows limitations: no camera capture (file and network stream inputs
> work). Both the Vulkan and OpenCV renderers are available; Vulkan additionally
> needs a GLSL compiler - see
> [Step 4c](#4c-install-a-glsl-compiler-for-the-vulkan-renderer).
>
> For model deployment, you need Linux or WSL2; see [Step 2](#step-2-optional-install-wsl2-for-model-deployment) below.

> [!WARNING]
> **Deprecation notice: two of the Windows installers**
>
> From SDK 1.10, the Axelera software for Windows is installed with `pip`. The
> `axelera-rt` package puts the runtime, the device firmware and the Pipeline
> Builder API into your Python virtual environment; see
> [Step 4](#step-4-install-windows-axelera-components).
>
> Two of the three Windows installers, **Axelera Device Package** and
> **Axelera Runtime**, are **deprecated**. They are still published for 1.10
> and will be removed in a later release. The third one, **Axelera Services**,
> is not deprecated: no Python package provides what it does yet, and the
> Axelera Server 150p card needs it. In 1.10 the installers are used in two
> cases only: by the `install-windows.ps1` script, and for the 150p card; see
> [The Windows installers](#the-windows-installers).

---

## Quick setup: run the install script

The SDK ships `install-windows.ps1`, which performs Steps 1 and 3 of this guide
for you and installs the Axelera software. It checks each step first and skips
what is already done, so you can run it again after fixing a problem. WSL2 ([Step 2](#step-2-optional-install-wsl2-for-model-deployment))
is not part of the script; set it up by hand if you need model deployment.

> [!NOTE]
> In 1.10 the script still sets up the Axelera software with the three
> [Windows installers](#the-windows-installers), two of which are deprecated.
> The result works; the runtime only prints a warning that it ignores the
> **Axelera Runtime** installation (see [Troubleshooting](#troubleshooting)).
> To set up without the installers, follow the [manual setup](#manual-setup)
> instead.

1. Get the SDK into `C:\Axelera\voyager-sdk`, either with
   [Git for Windows](https://git-scm.com/download/win) (`winget install Git.Git`):

   ```cmd
   git clone https://github.com/axelera-ai-hub/voyager-sdk.git C:\Axelera\voyager-sdk
   ```

   or from WSL as described in [2b](#2b-clone-the-sdk-in-a-windows-accessible-folder).

2. Open **PowerShell** and run the script:

   ```powershell
   cd C:\Axelera\voyager-sdk
   powershell -ExecutionPolicy Bypass -File .\install-windows.ps1
   ```

   The script asks for Administrator rights. Approve the prompt with the
   account you will use the SDK from, since the memory privilege and the runtime
   environment variables are set for that account. The Axelera installers open
   their own windows; click through them.

   If Axelera packages or drivers from an older release are installed, the
   script lists them and asks before removing them. To answer in advance, pass
   `-RemoveOld` or `-KeepOld`. Older packages must be removed before the new
   ones can be installed, so with `-KeepOld` the script stops until you remove
   them yourself.

   | Option | Use it to |
   |--------|-----------|
   | `-Switchtec` | Also install the Switchtec driver, required for the [Axelera Server 150p card](#1e-install-the-switchtec-driver-150p-card-only) |
   | `-RemoveOld` | Remove Axelera packages and drivers from an older release without asking |
   | `-KeepOld` | Never remove anything; stop if older Axelera packages are installed |
   | `-SkipVulkan` | Skip the GLSL compiler if you only use `--display opencv`, `console` or `none` |
   | `-SkipDriver` | Skip the driver check |
   | `-PythonExe <path>` | Use an existing Python interpreter instead of installing Python 3.13 |

3. When the script finishes, it prints a summary. Do what it lists, usually
   **reboot**, then open a new Command Prompt in `C:\Axelera\voyager-sdk`,
   activate the environment with `venv-win\Scripts\activate.bat`, and continue
   with [Step 5: Run examples](#step-5-run-examples).

The script does the following:

| Step | What the script does |
|------|----------------------|
| [1a](#1a-grant-lock-pages-in-memory-privilege) | Grants your account **Lock pages in memory** |
| [1c](#1c-remove-any-previous-driver-version), [4a](#4a-remove-axelera-packages-from-an-older-release) | Finds Axelera packages and drivers from an older release and, with your consent, removes them |
| [1](#step-1-install-the-windows-driver) | Checks the Axelera driver version. If Windows Update has not installed it, the script downloads and installs it |
| [3](#step-3-install-python-windows-native) | Installs Python 3.13 with winget if needed, enables long paths, and creates `venv-win` |
| [Windows installers](#the-windows-installers) | Downloads the Axelera Device, Runtime and Services installers to `windows-packages` and runs them |
| [4b](#4b-install-python-packages) | Installs the `axelera-runtime`, `axelera-types` and `axelera-runtime2` Python packages into `venv-win` |
| [4c](#4c-install-a-glsl-compiler-for-the-vulkan-renderer) | Installs the Vulkan SDK with winget |

> [!TIP]
> **If the script fails**, read the error and the summary at the end. The full
> output is saved in `windows-packages\install-windows.log`. Fix the reported
> problem and run the script again. If it still fails, follow the manual steps
> below from the step that failed.

---

## Manual setup

Follow the steps below to set up without the deprecated installers, if the
script cannot run on your machine, or to set up one part by hand. Steps 1 and 3
are what the script automates. Step 4 installs the Axelera software with `pip`
only.

## Step 1: Install the Windows driver

The Windows driver is **AxeleraDriver** (`AxeleraDriver.inf`, `AxeleraDriver.sys`), version **1.5.0** for this SDK release. It supports both Metis and Europa devices, which appear in Device Manager under **System devices** as **Axelera AI Metis AIPU** or **Axelera AI Europa AIPU**. Driver versions before 1.5.0 were packaged under a different INF, service and binary name and listed the device as **Metis Device**.

Windows Update installs the Axelera driver automatically once the card is
detected. If Windows Update is disabled or managed by your organization, or it
has not installed the driver yet, install it manually as described below.

To check which driver is installed, open a **Command Prompt** or **PowerShell** and run:

```cmd
pnputil /enum-devices /deviceid "PCI\VEN_1F9D" /drivers | findstr /c:"Device Description" /c:"Driver Version"
```

The output lists each Axelera device and its driver:

<!-- release-version: driver -->

```text
Device Description:         Axelera AI Metis AIPU
    Driver Version:         11/02/2026 1.5.0.0
Device Description:         Axelera AI Europa AIPU
    Driver Version:         11/02/2026 1.5.0.0
```

<!-- release-version: driver -->

If every Axelera device reports a **Driver Version** of 1.5.0 or later, complete [1a](#1a-grant-lock-pages-in-memory-privilege) and continue with [Step 2](#step-2-optional-install-wsl2-for-model-deployment). If no driver is listed, or the version is older, follow steps 1b to 1d to install it manually.

With a 150p card, install the Switchtec driver manually in any case, as described in [1e](#1e-install-the-switchtec-driver-150p-card-only).

### 1a. Grant "Lock pages in memory" privilege

This step is required once per machine. The Axelera runtime needs the **Lock pages in memory** privilege to operate correctly.

1. Press **Win + S**, type `secpol.msc`, and press **Enter** to open the Local Security Policy editor
2. In the left pane, navigate to **Local Policies > User Rights Assignment**
3. In the right pane, double-click **Lock pages in memory**
4. Click **Add User or Group**, enter your Windows username, and confirm

![Lock Pages in Memory](../images/windows/enable_lock_memory.png)

Log out and back in (or reboot) for the privilege to take effect.

### 1b. Download the drivers

Download the driver archives from the Axelera software portal:

- **Axelera driver** (required for all hardware): [Axelera-1.5.0.zip](https://software.axelera.ai/artifactory/axelera-win/driver/1.5.x/Axelera-1.5.0.zip)
- **Switchtec PCIe switch driver** (required only for the [Axelera Server 150p card](https://store.axelera.ai/collections/ai-acceleration-cards/products/pcie-ai-accelerator-card-powered-by-4-metis-aipu)): [switchtec-kmdf-0.7_2019.zip](https://software.axelera.ai/artifactory/axelera-win/driver/1.3.x/switchtec-kmdf-0.7_2019.zip)

Extract each archive locally. Each extracted folder contains three files: `.cat`, `.inf`, and `.sys` (for the AIPU driver: `AxeleraDriver.cat`, `AxeleraDriver.inf` and `AxeleraDriver.sys`).

### 1c. Remove any previous driver version

> [!TIP]
> **First-time install?** Skip this step and go straight to [1d](#1d-install-via-device-manager).

If you already have an older Axelera driver installed, remove it completely before installing the new one. Windows can keep multiple drivers for the same device.

In Device Manager, locate the Axelera device(s) under **System devices**, right-click each one and select **Uninstall device**:

> [!NOTE]
> With a driver older than 1.5.0, the device is listed as **Metis Device**.

![Uninstall Device](../images/windows/uninstall_device.png)

In the confirmation dialog, check **"Attempt to remove the driver for this device"**, then click **Uninstall**:

![Remove Driver Checkbox](../images/windows/uninstall_remove_driver.png)

Verify the device now appears under **Other devices** as a generic **PCI Device**. This confirms the driver is fully removed:

![PCI Device](../images/windows/pci_device_other_devices.png)

### 1d. Install via Device Manager

Open **Device Manager** (right-click the Windows Start button > Device Manager).

From the menu, open **Action > Add Drivers**:

![Add Driver](../images/windows/add_driver.png)

Set the path to the folder where you extracted the Axelera driver files:

![Set Path](../images/windows/set_path.png)

Confirm that the Axelera device(s) now appear under **System devices**:

![Axelera Device](../images/windows/axelera_device.png)

### 1e. Install the Switchtec driver (150p card only)

Repeat the steps in [1d](#1d-install-via-device-manager), this time setting the path to the folder where you extracted the Switchtec driver files. Confirm that the Switchtec device appears:

![Switchtec Device](../images/windows/switchtec_device.png)

---

## Step 2 (Optional): Install WSL2 for model deployment

> [!NOTE]
> **Skip this step if you only need inference.** If you want to deploy your own models or use the full SDK tooling, install WSL2 and follow the Linux setup inside it.

Network deployment is supported exclusively in Linux. WSL2 is the recommended approach for deploying models for Windows use.

### 2a. Install WSL2

Open **PowerShell as Administrator** and run:

```powershell
wsl --install -d Ubuntu-22.04
```

Restart your computer when prompted. After restart, Ubuntu opens and asks you to create a username and password.

> [!TIP]
> **Already have WSL?** Check your version: `wsl --list --verbose`. You need WSL **2** (not 1). Upgrade with `wsl --set-version Ubuntu-22.04 2`.

### 2b. Clone the SDK in a Windows-accessible folder

After the restart, open a regular **Command Prompt** (not PowerShell, not Administrator) and enter WSL:

```cmd
wsl
```

Inside WSL, clone to a path under `/mnt/c/` so both Windows and WSL can reach it:

```bash
# /mnt/c/ maps to C:\ on Windows
cd /mnt/c/Axelera
git clone https://github.com/axelera-ai-hub/voyager-sdk.git
cd voyager-sdk
```

This means:
- From **WSL**: `/mnt/c/Axelera/voyager-sdk`
- From **Windows**: `C:\Axelera\voyager-sdk`

### 2c. Follow the Linux setup inside WSL

Install the SDK inside WSL, then use it for model deployment:

1. [Install the Voyager SDK](sdk-install.md): clone, install, and activate
2. [axzoo build](../reference/tools/axzoo.md) or [Model Compilation](../tutorials/pipeline-builder/model-compilation.md): compile models for use on Windows

> [!WARNING]
> Inside WSL, **do not** install the AIPU kernel driver: the driver was installed on the Windows side in Step 1, not inside WSL. Follow the [Python pip installation](sdk-install.md#python-pip-installation) steps and skip Step 3. Do not use `quick-start.sh` here, because it always installs the driver.

> [!NOTE]
> The Axelera device(s) are not accessible from inside WSL. Hardware verification and inference run on the Windows side (Steps 3 to 6 below).

---

## Step 3: Install Python (Windows native)

> [!NOTE]
> Perform this step in Windows natively, **not in WSL**.

1. Download [Python for Windows](https://www.python.org/downloads/windows/) from the official website. The latest stable release tested by Axelera is 3.13.5.

> [!IMPORTANT]
> Install Python from the official website link above, **not** from the Microsoft Store.

2. During installation:
   - Enable **"Add Python to PATH"**
   - Select **"Disable path length limit"** when prompted

3. Add the Python installation path and the `Python\Scripts` path to the Windows **Path** environment variable:

   ![Python Environment Variables](../images/windows/system_variable_python.png)

4. Create a virtual environment:

   ```cmd
   python -m venv venv-win
   ```

---

## Step 4: Install Windows Axelera components

> [!NOTE]
> Perform this step in Windows natively, **not in WSL**.

From SDK 1.10, the Axelera software is installed with `pip` into the virtual
environment from [Step 3](#step-3-install-python-windows-native). You do not
run an installer, and you do not set an environment variable or a **Path**
entry. The Windows driver from [Step 1](#step-1-install-the-windows-driver) is
still required, because the Python packages do not contain the driver.

Open a regular **Command Prompt** (not PowerShell, not Administrator) and navigate to your SDK directory:

```cmd
cd C:\Axelera\voyager-sdk
```

### 4a. Remove Axelera packages from an older release

> [!TIP]
> **First-time install?** Skip this step and go straight to [4b](#4b-install-python-packages).

SDK releases up to 1.9 were installed with three Windows installers. Their
packages set environment variables that point at the old release. Left in
place, they make the runtime load the firmware of the old release, so remove
them before you install the Python packages:

1. Open **Settings > Apps > Installed apps** (or **Add or remove programs**).
2. Uninstall each of **Axelera Device Package**, **Axelera Runtime** and
   **Axelera Services** that is listed.
3. Sign out and back in, so that no program still sees the environment
   variables of the removed packages.

### 4b. Install Python packages

> [!NOTE]
> With an Axelera Server 150p card, run the installers of this release first,
> as described in [The Windows installers](#the-windows-installers). The card
> needs **Axelera Services**, which no Python package replaces yet.

Activate the virtual environment and install the `axelera-rt` package:

```cmd
venv-win\Scripts\activate.bat

pip install --extra-index-url https://software.axelera.ai/artifactory/api/pypi/axelera-pypi/simple axelera-rt==1.10.0
```

`axelera-rt` installs everything needed to run models, each package at the
version that belongs to this SDK release:

| Package | What it provides |
|---------|------------------|
| `axelera-runtime` | The AxRuntime API and the command-line tools, such as `axdevice`, `axrunmodel` and `axdownloadmodel` |
| `axelera-firmware` | The firmware that the runtime loads onto the device |
| `axelera-runtime2` | The Pipeline Builder API |
| `axelera-zoo` | The `axzoo` tool |
| `axelera-evalsuite` | The Evaluation Suite, which measures the accuracy of models |
| `axelera-types` | The types that the other packages share |

On Windows, `axelera-runtime` and `axelera-runtime2` are self-contained: the
runtime libraries and the device tools are inside the Python packages, and the
runtime loads only those copies. `axelera-runtime` replaces the
**Axelera Runtime** installer.

`axelera-firmware` replaces the **Axelera Device Package** installer and
contains the required firmware artifacts.

> [!IMPORTANT]
> `axelera-runtime` and `axelera-runtime2` require the **Microsoft Visual C++
> Redistributable for Visual Studio 2015-2022 (x64)**. Most systems already
> have it. If it is missing, download and install
> [vc_redist.x64.exe](https://aka.ms/vs/17/release/vc_redist.x64.exe).

If your account does not have the **Lock pages in memory** privilege from
[Step 1a](#1a-grant-lock-pages-in-memory-privilege) yet, you can now grant it
from the command line. Open a Command Prompt with **Run as administrator**,
activate the virtual environment and run:

```cmd
axdevice grant-large-pages
```

Then log out and back in.

> [!TIP]
> **Re-activating the environment:** Remember to activate the virtual environment each time you open a new Command Prompt. From your SDK directory:
> ```cmd
> venv-win\Scripts\activate.bat
> ```
> You'll know it's active when `(venv-win)` appears at the start of your prompt.

### 4c. Install a GLSL compiler (for the Vulkan renderer)

The Vulkan renderer compiles its shaders at runtime and needs a GLSL compiler.
Skip this step if you only use `--display opencv`, `console` or `none`; on Linux
the equivalent is the `glslang-tools` package.

**Recommended - the Vulkan SDK via winget:**

```cmd
winget install KhronosGroup.VulkanSDK
```

The SDK sets `VULKAN_SDK`, which the renderer searches directly, so no **Path**
change is needed. winget tracks upstream releases, so there is no version to
keep up to date here.

**Alternative - glslang on its own.** The SDK is a large install for a single
executable. To fetch just the compiler, in PowerShell:

```powershell
$asset = (Invoke-RestMethod https://api.github.com/repos/KhronosGroup/glslang/releases/latest).assets |
    Where-Object name -like '*windows-x86_64-release.zip'
Invoke-WebRequest $asset.browser_download_url -OutFile "$env:TEMP\glslang.zip"
Expand-Archive "$env:TEMP\glslang.zip" -DestinationPath C:\glslang -Force
```

Then add `C:\glslang\bin` to the Windows **Path** environment variable.

**Verify.** Open a new Command Prompt so the environment change is picked up,
activate the virtual environment, and run:

```cmd
python -c "from axelera.runtime2 import display_vk_shaders as s; print(s.compiler())"
```

This performs the same lookup as the renderer and prints the compiler it found.

**How the compiler is found.** The Vulkan renderer and Vulkan compute use the same lookup,
once per process, and take the first compiler that runs (`--version` succeeds):

1. `AX_GLSLANG`, when it is set. It names the compiler, for example
   `set AX_GLSLANG=C:\glslang\bin\glslang.exe`. If it does not run, the lookup stops and
   reports `AX_GLSLANG is set to '...', which does not run`; nothing else is tried.
2. `glslang`, then `glslangValidator`, on **Path**.
3. `glslang`, then `glslangValidator`, in `%VULKAN_SDK%\Bin`.

On Windows only an `.exe` is taken, and only from an absolute **Path** entry or an absolute
`VULKAN_SDK`, so a `glslang.bat` or a compiler in the current directory is never run. The
same order applies on Linux and macOS, where the directory is `$VULKAN_SDK/bin` and a
compiler on `PATH` is run by its bare name. Set `AX_GLSLANG` when the compiler is installed
where the lookup does not search, or to choose one of several.

---

## Step 5: Run examples

First, obtain a deployed model. If you completed the WSL2 setup in Step 2 and deployed a model there, it is accessible from Windows at `C:\Axelera\voyager-sdk\build\`. Otherwise, download a pre-built model:

```cmd
axdownloadmodel resnet50-imagenet-onnx
```

The model downloads to `C:\Axelera\voyager-sdk\build\`.

**Run inference using the `axrunmodel` utility** (measures performance):

```cmd
axrunmodel C:\Axelera\voyager-sdk\build\resnet50-imagenet-onnx\resnet50-imagenet-onnx\1\model.json
```

**Run inference using the Python API:**

Download an image to `C:\Axelera\voyager-sdk\examples\axruntime\images`, then:

```cmd
cd examples\axruntime
python python\axruntime_quickstart.py --cores 1 --labels imagenet-labels.txt ..\..\build\resnet50-imagenet-onnx\resnet50-imagenet-onnx\1\model.json images
```

`--cores` sets how many AI cores the model runs on (default 4); add `--save-visualizations` to write annotated copies of the images.

### Run a model recipe with the Pipeline Builder API

Model recipes under `model_recipes/` run natively on Windows against a
pre-deployed model. Deployment itself stays in Linux/WSL2: from WSL (Step 2),
build the model once:

```bash
python model_recipes/pose/yolo11n_pose_coco_axrelay.py --build
```

This writes `build/yolo11n-pose-coco.axm` into the shared checkout.

Then, back in native Windows with the virtual environment active, run the same
recipe against that artifact:

```cmd
python model_recipes\pose\yolo11n_pose_coco_axrelay.py --axm build\yolo11n-pose-coco.axm --run image.jpg --display none
```

Detections are printed to the console. To render them in a window instead, use
`--display vulkan` (the preferred renderer, requiring the GLSL compiler from
[Step 4c](#4c-install-a-glsl-compiler-for-the-vulkan-renderer)), `--display opencv`, or
`--display auto` to pick the best available. Inputs can be image files, video
files, or network streams (RTSP/HTTP) - cameras are not supported on Windows.

### Run an LLM or the Qwen3-VL demo on Europa

The text LLM chat and the Qwen3-VL web demo from
[LLM and VLM Inference on Europa](llm-vlm-europa.md) also run natively on Windows, with the
same prebuilt artifacts, both through `axzoo demo`. Install it into the virtual environment
from Step 4b:

```cmd
pip install --extra-index-url https://software.axelera.ai/artifactory/api/pypi/axelera-pypi/simple "axelera-zoo[demo]"
```

`[demo]` brings gradio, transformers, torch, torchvision and PyAV, and the wheel carries the
model code itself (`model_axscript`), so nothing else needs to be copied. Run the demos
outside the `voyager-sdk` clone: inside it, `axzoo` uses the clone's `model_axscript`
instead of the one the wheel installed. On a host with more than one device, add
`--device <name>` with the card name `axdevice` lists.

**Text LLM.** Download and unpack a prebuilt artifact (Qwen3-0.6B, context 256, 1.5 GiB), then
start the chat:

```cmd
mkdir C:\Axelera\llm-artifacts
cd C:\Axelera\llm-artifacts
curl -# -O https://media.axelera.ai/artifacts/prebuilt/europa-eap/precompiled_europa/fast_llm_multicore/qwen3-0.6b-256.tar.gz
tar xf qwen3-0.6b-256.tar.gz

axzoo demo qwen3-0.6b --ui terminal --output-dir qwen3-0.6b-256 --temperature 0
```

Leave out `--ui terminal` to chat in the browser instead, on port 7860. Use `tar xf`, not
`tar xzf`; Windows ships `tar` and `curl`.

**Qwen3-VL.** Download and unpack the prebuilt Europa Qwen3-VL-8B artifact (13.9 GiB, not
resumable), then serve its page on port 7860:

```cmd
cd C:\Axelera\llm-artifacts
curl -# -O https://media.axelera.ai/artifacts/prebuilt/europa-eap/precompiled_europa/vlm_axscript/qwen3-vl-8b-instruct-ctx-len-4096-8-cores-europa.tar.gz
tar xf qwen3-vl-8b-instruct-ctx-len-4096-8-cores-europa.tar.gz

axzoo demo qwen3-vl-8b-instruct --output-dir qwen3-vl-8b-instruct-ctx-len-4096-8-cores-europa
```

Only one process can hold the card at a time, so stop the chat before starting the VLM demo.
Other models, contexts and flags are listed in
[LLM and VLM Inference on Europa](llm-vlm-europa.md#available-models).

---

## Using PowerShell

After completing installation, you can use PowerShell instead of Command Prompt. The only difference is how you activate the virtual environment:

```powershell
.\venv-win\Scripts\Activate.ps1
```

Once activated, all the same commands work as in Command Prompt.

> [!NOTE]
> **PowerShell execution policy**
> If you get an error activating the environment in PowerShell, your execution policy may be blocking unsigned scripts. Check your current policy:
> ```powershell
> Get-ExecutionPolicy
> ```
> If needed, set a more permissive policy (run PowerShell as Administrator):
> ```powershell
> Set-ExecutionPolicy RemoteSigned
> ```
>
> For the manual installation steps, use **Command Prompt** (not PowerShell), particularly for the downloads in [The Windows installers](#the-windows-installers). The exception is `install-windows.ps1`, which is a PowerShell script. PowerShell is fine for running examples and day-to-day use after setup is complete.

---

## The Windows installers

> [!WARNING]
> The **Axelera Device Package** and **Axelera Runtime** installers are
> deprecated and will be removed in a later release. **Axelera Services** is
> not deprecated. Use the installers only in the two cases listed below.

Up to SDK 1.9, the Axelera software was installed with three Windows
installers. From 1.10, the Python packages from
[Step 4b](#4b-install-python-packages) replace two of them:

| Installer | Listed in Windows as | Status in 1.10 |
|-----------|----------------------|----------------|
| `axelera-win-device-installer.exe` | **Axelera Device Package** | Deprecated. Replaced by the `axelera-firmware` Python package |
| `axelera-win-runtime-installer.exe` | **Axelera Runtime** | Deprecated. Replaced by the `axelera-runtime` Python package |
| `axelera-win-services-installer.exe` | **Axelera Services** | Not deprecated. No Python package provides what it does yet. It is needed only for the Axelera Server 150p card |

In 1.10 the installers are used in two cases only:

- **You have an [Axelera Server 150p card](#1e-install-the-switchtec-driver-150p-card-only).**
  **Axelera Services** sets up a task that prepares the devices behind the
  PCIe switch of the card each time Windows starts. In 1.10 its installer
  still needs tools from **Axelera Runtime**, so install all three packages as
  described below.
- **You ran `install-windows.ps1`.** In 1.10 the script still runs the three
  installers.

The installers do not replace the Python packages. The script installs the
Python packages itself; with a 150p card, install them as described in
[Step 4b](#4b-install-python-packages). With the installers in place, two
things differ from a setup without them:

- The runtime still loads only the libraries inside the `axelera-runtime`
  Python package. It ignores the **Axelera Runtime** installation and says so
  in a warning that starts with
  `Ignoring a leftover Axelera runtime installer environment`. The warning is
  harmless.
- The firmware is read from the **Axelera Device Package** instead of the
  `axelera-firmware` Python package. Keep the installers at the same SDK
  version as the Python packages.

### Download the installers

Open a regular **Command Prompt** (not PowerShell, not Administrator), navigate
to your SDK directory, create a local download directory and download all
packages:

```cmd
cd C:\Axelera\voyager-sdk

rmdir /s /q windows-packages 2>nul
mkdir windows-packages
cd windows-packages

curl -L -O https://software.axelera.ai/artifactory/axelera-win/packages/1.10.x/axelera-win-device-installer.exe
curl -L -O https://software.axelera.ai/artifactory/axelera-win/packages/1.10.x/axelera-win-runtime-installer.exe
curl -L -O https://software.axelera.ai/artifactory/axelera-win/packages/1.10.x/axelera-win-services-installer.exe

cd ..
```

### Run the installers

> [!IMPORTANT]
> If any previous Axelera packages are installed, uninstall them first, as
> described in [4a](#4a-remove-axelera-packages-from-an-older-release).

Using **Windows Explorer**, navigate to `C:\Axelera\voyager-sdk\windows-packages`
and run the `.exe` installers in this order: device, runtime, services.

After installation, verify via **Settings > Apps & features** (or **Add or remove programs**):

![Add Remove Programs](../images/windows/add_remove_choice.png)

All three packages must be listed:

![Axelera Packages](../images/windows/add_remove_axelera_packages.png)

You must see: **Axelera Device Package**, **Axelera Runtime**, and **Axelera Services**. Exact version numbers will vary.

**Close all Command Prompt and PowerShell windows** after the installers complete, then open a new Command Prompt and install the Python packages as described in [Step 4b](#4b-install-python-packages).

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `install-windows.ps1 cannot be loaded because running scripts is disabled` | Start it with `powershell -ExecutionPolicy Bypass -File .\install-windows.ps1` as shown in [Quick setup](#quick-setup-run-the-install-script) |
| `install-windows.ps1` stops and lists installed Axelera packages | Packages from another release are installed and you chose not to remove them. Rerun with `-RemoveOld`, or uninstall each one listed via **Settings > Apps > Installed apps** and rerun |
| `install-windows.ps1` reports that no Axelera PCIe device was found | The card is not visible to Windows. Check that it is seated and powered, and that it shows up in Device Manager, then rerun |
| `install-windows.ps1` warns that a device still reports an old driver | Rerun with `-RemoveOld`, or remove the old driver as described in [1c](#1c-remove-any-previous-driver-version) and rerun |
| Axelera device(s) not detected in Device Manager, or listed under **Other devices** as **PCI Device** | Confirm the driver installed correctly; see [Step 1d](#1d-install-via-device-manager) |
| `wsl --install` fails | Enable "Virtual Machine Platform" in Windows Features |
| WSL shows version 1 | `wsl --set-version Ubuntu-22.04 2` |
| PowerShell can't activate venv | Run `Set-ExecutionPolicy RemoteSigned` as Administrator, then retry |
| A [Windows installer](#the-windows-installers) fails silently | Uninstall all previous Axelera packages first, as described in [4a](#4a-remove-axelera-packages-from-an-older-release) |
| A warning that starts with `Ignoring a leftover Axelera runtime installer environment` | An **Axelera Runtime** installation is present. The warning is harmless: the runtime uses the libraries inside the `axelera-runtime` Python package. To stop the warning, uninstall **Axelera Runtime** via **Settings > Apps > Installed apps**, then sign out and back in. Keep it installed if you have an Axelera Server 150p card |
| `WinError 126` loading `libaxruntime.dll` | `libaxruntime.dll` is inside the `axelera-runtime` Python package. The error means that a library it depends on is missing: install the Microsoft Visual C++ Redistributable (x64) from [Step 4b](#4b-install-python-packages). If the error remains, install the Python packages again into the active virtual environment |
| `axdevice cmd` or another device tool exits with `-1073741515` | The Microsoft Visual C++ Redistributable (x64) is missing. Install it as described in [Step 4b](#4b-install-python-packages) |
| `no AIPU cores available to run on: none were detected` | The firmware cannot be read. With an **Axelera Device Package** installed, `AIPU_FIRMWARE_OMEGA` and `AIPU_RUNTIME_STAGE0_OMEGA` point at an SDK version that is not installed: uninstall the package ([4a](#4a-remove-axelera-packages-from-an-older-release)) and sign out and back in, or, if you have just run the installers, open a new terminal. Without that package, check that `pip show axelera-firmware` finds the firmware package in the active virtual environment |
| Environment still stale in a newly opened terminal | Reconnecting a *disconnected* Remote Desktop session restores that session's original process tree, so even a shell launched from the Start menu inherits the environment captured at the original logon. Sign out and back in - reconnecting is not enough |
| `axdevice` works but inference fails with `zeInit` `UNINITIALIZED` at device connect | Reboot. This has been seen right after running the [Windows installers](#the-windows-installers) |
| `--display vulkan` reports that the shader compiler was not found | Install a GLSL compiler ([Step 4c](#4c-install-a-glsl-compiler-for-the-vulkan-renderer)), then open a new Command Prompt so the environment change is picked up |
| The verify command in Step 4c reports `AX_GLSLANG is set to '...', which does not run` | Point `AX_GLSLANG` at the full path of a `glslang.exe` that runs, or unset it to use the lookup in [Step 4c](#4c-install-a-glsl-compiler-for-the-vulkan-renderer) |
| `--display vulkan` opens a window that stays blank | The session has no physical monitor. A headless session reports a synthesized 640x480 display rather than none, so the renderer cannot tell it apart from a real one. Attach a monitor, or connect over Remote Desktop, which supplies a display adapter |
| The renderer falls back to the console, reporting that no monitor is attached | The session has no presentation target - a disconnected console session with no monitor and no indirect-display driver. Attach a monitor, or connect over Remote Desktop, which supplies a display adapter |
| `--display vulkan` renders nothing over Remote Desktop | Enable the "Use hardware graphics adapters for all Remote Desktop Services sessions" group policy, or run at the physical console |

---

## See also

- [Install the Voyager SDK](sdk-install.md): the main Linux/WSL installation guide
- [Verify Setup](../getting-started/verify-setup.md): confirm hardware and SDK are working
- [LLM Inference Guide](llm.md): build and chat with a language model (Linux)
- [LLM and VLM Inference on Europa](llm-vlm-europa.md): prebuilt Europa LLMs and Qwen3-VL
