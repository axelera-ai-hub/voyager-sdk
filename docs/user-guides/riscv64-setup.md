---
title: "RISC-V User Guide"
---
# RISC-V User Guide

---

> [!IMPORTANT]
> **What works where**
>
> | Feature | x86_64 and arm64 Linux | riscv64 Linux |
> |---------|------------------------|---------------|
> | `axdevice`, `axrunmodel`, `axdownloadmodel` | Yes | Yes |
> | Python API (`create_inference_stream`), with pre- and post-processing | Yes | Yes |
> | C++ API (`AxInferenceNet`) and GStreamer pipelines | Yes | Yes |
> | `inference.py`, also with `--no-display` | Yes | No, it needs `axelera-runtime2`. Use the Python API (Step 5) |
> | Display window and annotated output video | Yes | No, they need `axelera-runtime2`. Draw the results with OpenCV (Step 5) |
> | USB camera source | Yes | Yes, with the device node (e.g., `usb:/dev/videoN`) |
> | Hardware video decode | Yes | Yes, but highly dependent on the HW/SW setup |
> | Model deployment (compilation) | Yes | No. Deploy on an x86_64 Linux host and copy the build |
> | Cascade and parallel networks (several models) | Yes | Yes, through the Python API, with a build from an x86_64 host or with downloaded models (see Advanced) |
> | LLM inference | Yes | Build on an x86_64 Linux host, run on the riscv64 host |
>
> `inference.py` and the display renderers come from `axelera-runtime2`, which has no riscv64 package. The Python API and the C++ API do not need it. Step 5 and Step 6 show both on riscv64. See [What needs axelera-runtime2](#what-needs-axelera-runtime2) for the full list.


> [!NOTE]
> The riscv64 support is highly experimental, thus it is possible that some elements and outputs change from setup to setup.
---

## Prerequisites

- A riscv64 Linux distribution based on Ubuntu 24.04 or later, with glibc 2.39 or later
- Python 3.12, 3.13 or 3.14
- The kernel headers of the running kernel
- Git, an Internet connection and sudo privileges
- A Metis/Europa card, installed and powered on (see [Hardware Installation](../getting-started/hardware-install.md)  and the Troubleshooting section.)

This guide was tested on a SpacemiT K3 host with Bianbu 4.0.8 (Ubuntu 26.04 base), Python 3.14 and a Metis card.


Some Python packages have no riscv64 wheel on PyPI. This guide takes them from the [RISE index](https://pypi.riseproject.dev/simple/), which publishes riscv64 wheels, so that pip does not build them from source. Other riscv64 setups can need different steps or package versions.


## Step 1: Clone the repository and install system dependencies

```bash
git clone https://github.com/axelera-ai-hub/voyager-sdk.git
cd voyager-sdk
./install-dependencies.sh
sudo apt-get install -y python3-opencv python3-gi opencl-headers ocl-icd-opencl-dev
```

`python3-opencv` and `python3-gi` replace the pip packages `opencv-python` and `pygobject`, which have no riscv64 wheel, so this is the fastest way to get them if available. Otherwise, the pip installation will build it from source. If your distribution does not have them, see the table in Step 2 for other sources.

> [!WARNING]
> The SDK installs NumPy 2 in the virtual environment. A `python3-opencv` that your distribution built for NumPy 1, for example the one of Ubuntu 24.04, does not load with NumPy 2. On such a distribution, leave out `python3-opencv` here and install `opencv-python` with pip in Step 2. Check the import at the end of Step 2 in every case.

`opencl-headers` and `ocl-icd-opencl-dev` are necessary also on a host that does not use OpenCL. The operators compile against the OpenCL types, so without these packages the build stops at `CL/cl.h`. The script installs them too. The line above makes sure that they are present.

If apt reports that it removes a package, read the list before you confirm. The SDK uses the OpenCV and GStreamer of your distribution, so keep them if you prefer the system versions.

## Step 2: Create a virtual environment and install main dependencies

Create the virtual environment with access to the system packages. The SDK then uses OpenCV and
PyGObject from your distribution.

```bash
python3 -m venv --system-site-packages axelera-env
echo "export AXELERA_FRAMEWORK=$PWD" >> axelera-env/bin/activate
echo 'export LD_LIBRARY_PATH=$AXELERA_FRAMEWORK/operators/lib:$LD_LIBRARY_PATH' >> axelera-env/bin/activate
source axelera-env/bin/activate
pip install --upgrade pip
pip install --prefer-binary \
  --extra-index-url https://software.axelera.ai/artifactory/api/pypi/axelera-pypi/simple \
  --extra-index-url https://pypi.riseproject.dev/simple/ \
  axelera-rt
```

The two `echo` lines add two settings to the activation script of the environment. `AXELERA_FRAMEWORK` points to the clone, and `LD_LIBRARY_PATH` lets the C++ examples find the operator libraries of Step 2b.

The application needs the packages of `requirements.application.txt`. Four of them have no
riscv64 wheel on PyPI in the version range that the SDK pins. Get these four
from another source:

| Package | Needed for | Sources on riscv64 |
|---------|------------|--------------------|
| `onnxruntime` | Python post-processing, and the C++ library of the operators | your distribution, or the RISE index (1.29.0 to 1.31.0, newer than the pinned range). See [ONNX Runtime for the operators](#2a-onnx-runtime-package-requirement-for-the-operators) |
| `opencv-python` | `cv2` in Python | `python3-opencv` from Step 1, if your distribution built it for NumPy 2. Otherwise (for example Ubuntu 24.04), `pip install "opencv-python>=4,<5"`, which builds OpenCV from source and takes a long time |
| `pygobject` | GStreamer in Python | `python3-gi` from Step 1, or a source build of the pinned version by pip |
| `pyopencl`[^1] | OpenCL detection only | Install it only if your host has a working OpenCL driver |

[^1]: Without `pyopencl` the framework does not detect OpenCL and uses Vulkan compute for the GPU operators. On some GPUs the OpenCL dmabuf import fails with Invalid host pointer.

For the language models of the zoo (see Advanced), choose one of these installations:

- Minimal: `axzoo demo` in the terminal needs no other package. `axzoo benchmark` needs PyTorch:

  ```bash
  pip install --prefer-binary --only-binary=:all: --extra-index-url https://pypi.riseproject.dev/simple/ torch
  ```

- Complete: the extra `demo` of `axelera-zoo`, as [LLM Inference](llm.md) shows. It adds PyTorch, the browser demo and the packages of the vision-language demo:

  ```bash
  pip install --prefer-binary --only-binary=:all: --extra-index-url https://pypi.riseproject.dev/simple/ "axelera-zoo[demo]"
  ```

> [!IMPORTANT]
> The PyTorch package of the RISE index contains its own copy of `libopenblas.so.0`. On some distributions, for example Ubuntu 24.04, the system LAPACK library needs functions that this copy does not have. After you install PyTorch, run this check:
>
> ```bash
> python -c "import torch, cv2"
> ```
>
> If the check stops with `undefined symbol`, for example `zsymv_U`, select the reference BLAS and LAPACK libraries of the distribution:
>
> ```bash
> sudo apt-get install -y libblas3 liblapack3
> sudo update-alternatives --set libblas.so.3-riscv64-linux-gnu /usr/lib/riscv64-linux-gnu/blas/libblas.so.3
> sudo update-alternatives --set liblapack.so.3-riscv64-linux-gnu /usr/lib/riscv64-linux-gnu/lapack/liblapack.so.3
> ```
>
> The reference libraries do not load `libopenblas.so.0`, so the two copies no longer conflict. The change applies to all programs on the system. To undo it, run `sudo update-alternatives --auto libblas.so.3-riscv64-linux-gnu` and `sudo update-alternatives --auto liblapack.so.3-riscv64-linux-gnu`.

> [!TIP]
> The packages from PyPI, the RISE index and most distributions are generic riscv64 builds. For better performance, use builds of OpenCV, ONNX Runtime and PyTorch that your platform vendor optimizes for its CPU, or your own builds from source for your target. The SDK uses the versions that Python imports and that `pkg-config` finds. A PyTorch build from source links the OpenBLAS of the system, so it does not have the conflict above. PyTorch has no RVV kernels at this time. The speed of its matrix operations comes from the BLAS library, so for RVV use an OpenBLAS build for an RVV target.


Install all other packages of the file:

```bash
pip install --prefer-binary --only-binary=:all: \
  --extra-index-url https://pypi.riseproject.dev/simple/ \
  -r <(grep -v -E '^(onnxruntime|opencv-python|pygobject|pyopencl)' requirements.application.txt)
pip check
```

Example output of these two commands, shortened, where no package is built from source:

```text
Successfully installed cffi-2.1.1 climage-0.2.2 cmake-3.31.6 cython-3.3.1 ... onnx-1.20.1 ...
No broken requirements found.
```

Check that Python finds the packages from the other sources:

```bash
python -c "import cv2, gi, onnxruntime, numpy; print(cv2.__version__, gi.__version__, onnxruntime.__version__, numpy.__version__)"
```

> [!IMPORTANT]
> Run this check after every change to the packages. `ImportError: numpy.core.multiarray failed to import` means that the OpenCV of your distribution was built for NumPy 1. Install `opencv-python` with pip as the table shows, and check again.

> [!NOTE]
> Do not install `axelera-devkit`. The compiler is not available for riscv64.

### 2a. ONNX Runtime package requirement for the operators

The operators link the C++ library of ONNX Runtime. There is no prebuilt ONNX Runtime release for
riscv64, so the build uses an ONNX Runtime that you provide. It looks in two places:

- The `pkg-config` module `libonnxruntime`. Add its folder to `PKG_CONFIG_PATH` when ONNX Runtime
  is outside the system folders.
- The default search paths of the compiler, for example `/usr/include` and `/usr/lib`.



Get an ONNX Runtime that provides the C++ headers and the shared library. The options, in order of preference:

<details>

<summary>Distribution/OS package </summary>

  Ubuntu 25.10 and later and Debian 13 and later have riscv64 packages of ONNX Runtime. To see the version, run `apt-cache policy libonnxruntime-dev`. Use it if it is inside the range that the SDK pins:

  ```bash
  sudo apt-get install -y libonnxruntime-dev python3-onnxruntime
  ```

  This route was not tested for this guide. Run the check at the end of this section. If it fails, use the Python package of the RISE index. The `-dev` package installs the `pkg-config` module `libonnxruntime`, so the build can find ONNX Runtime without another step. Ubuntu 24.04 has no ONNX Runtime package, so use the Python package of the RISE index. Some RISC-V distributions ship their own ONNX Runtime build. If it includes the C++ development files (`onnxruntime_cxx_api.h` and `libonnxruntime.so` in the system folders), nothing else is necessary.

</details>

<details>
<summary>The Python package from the RISE index </summary>

  The RISE index has riscv64 packages of ONNX Runtime 1.29.0 to 1.31.0. The commands use 1.29.0, the closest version to the range that the SDK pins (`onnxruntime>=1.18.0,<1.25`). The wheel holds the library but no headers. The headers do not depend on the architecture, so take them from the official NuGet package of the same version, `Microsoft.ML.OnnxRuntime`, as the operators build does on x86_64 and arm64. Then write the `pkg-config` module:

  ```bash
  V=1.29.0
  pip install --prefer-binary --only-binary=:all: --extra-index-url https://pypi.riseproject.dev/simple/ onnxruntime==$V
  ORT=$HOME/onnxruntime-$V
  mkdir -p $ORT/include/onnxruntime $ORT/lib/pkgconfig
  curl -fL -o /tmp/onnxruntime.$V.nupkg \
    https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$V/microsoft.ml.onnxruntime.$V.nupkg
  unzip -j /tmp/onnxruntime.$V.nupkg 'build/native/include/*' -d $ORT/include/onnxruntime
  rm /tmp/onnxruntime.$V.nupkg
  CAPI=$(python -c "import onnxruntime, os; print(os.path.dirname(onnxruntime.__file__))")/capi
  ln -sf $CAPI/libonnxruntime.so.$V $ORT/lib/libonnxruntime.so.1
  ln -sf libonnxruntime.so.1 $ORT/lib/libonnxruntime.so
  printf 'prefix=%s\nincludedir=${prefix}/include\nlibdir=${prefix}/lib\n\nName: onnxruntime\nDescription: ONNX Runtime\nVersion: %s\nLibs: -L${libdir} -lonnxruntime\nCflags: -I${includedir}/onnxruntime\n' \
    $ORT $V > $ORT/lib/pkgconfig/libonnxruntime.pc
  export PKG_CONFIG_PATH=$ORT/lib/pkgconfig:$PKG_CONFIG_PATH
  ```

  The NuGet package holds the libraries of all platforms, so the download is about 160 MB. Only the header folder is extracted, and the package is removed after.
  The library link points into the virtual environment, so Python and the operators load the
  same file. This version is newer than the range that the SDK pins, so some results can differ from the tested versions.
</details>

> [!NOTE]
> A build from source, at a version inside the pinned range, is the best way to match the versions that the SDK tests. The source repository of ONNX Runtime on GitHub is not available at this time, so the guide does not describe a source build. A distribution package inside the range is the next best option.

If you followed any of the guides you can test that your setup was successful as follows:
- For the Python package and for a distribution package with a `pkg-config` module, check the module: The commands print the version and the include folder, for example `-I<prefix>/include/onnxruntime` for the Python package of the RISE index. The operators then find the library at run time without `LD_LIBRARY_PATH`. If `PKG_CONFIG_PATH` holds several ONNX Runtime folders, `pkg-config` takes the first one.
```bash
pkg-config --modversion libonnxruntime
pkg-config --cflags libonnxruntime
```
- For a distribution package without a `pkg-config` module, check the header instead:
```bash
ls /usr/include/onnxruntime_cxx_api.h
```

### 2b. Build the operators
The riscv64 `axelera-runtime` package ships GoogleTest, so `make operators` builds the operator unit tests and runs them, and a failed test stops the installation. These tests depend on the GPU, the hardware acceleration and the third-party libraries of the host, so they can fail for reasons outside this installation. `-DBUILD_TESTING=OFF` stops the tests from running, but the build still compiles them (`unittest_ax`). A compile error in `unittest_ax` is a build failure, not a failed test.

```bash
make operators CMAKE_EXTRA_ARGS=-DBUILD_TESTING=OFF
```

If you use the Python package of the RISE index (2a) and opened a new terminal, run the `export PKG_CONFIG_PATH` line of 2a again before `make operators`.

When the build ends, check that GStreamer loads the plugin:

```bash
ls operators/lib/lib*.so | wc -l
GST_PLUGIN_PATH=$PWD/operators/lib gst-inspect-1.0 axinferencenet | grep Long-name
ldd operators/lib/libdecode_yolo.so | grep onnxruntime
```

Example output with the ONNX Runtime of the distribution:

```text
67
  Long-name                axinferencenet
	libonnxruntime.so.1 => /lib/libonnxruntime.so.1 (0x0000003fa0e00000)
```

With the Python package of the RISE index, the `ldd` line shows the path of the `pkg-config` module, for example `$HOME/onnxruntime-1.29.0/lib/libonnxruntime.so.1`.
The number of libraries changes with the SDK version. The `ldd` line shows which ONNX Runtime the
operators use.

If a test fails or the build stops in `unittest_ax`, you can leave the operator unit tests out of the build. The
x86_64 and arm64 `axelera-runtime` packages do not ship GoogleTest, so their builds skip these
tests. Move the GoogleTest `pkg-config` files of the riscv64 package aside, clear the CMake cache
and build again:

```bash
RT=$(python -c "from axelera.runtime.configs import runtime_dir; print(runtime_dir)")
mkdir -p $RT/lib/pkgconfig/disabled
mv $RT/lib/pkgconfig/{gtest,gtest_main,gmock,gmock_main}.pc $RT/lib/pkgconfig/disabled/
make -C operators clear-cmake-cache
make operators
```

This is a workaround. It works only if GoogleTest is not also installed as a system package (`libgtest-dev`, `libgmock-dev`), because `pkg-config` then finds that copy. To undo it, move the four files back.

## Step 3: Install the AIPU kernel driver

### 3a. Install the driver package

The Linux driver is the `axelera-driver-dkms` package. It holds the source of the `axelera_aipu`
module, and DKMS builds the module for the running kernel, also on riscv64. Install it with
`axdevice`, as in [Install the Voyager SDK](sdk-install.md):

```bash
axdevice driver --install
cat /sys/class/axelera_aipu/version
```

`axdevice` installs the driver version that this SDK release recommends. The `apt` option of
[Install the Voyager SDK](sdk-install.md) installs the same package. Example output, end:

```text
Building initial module axelera_aipu/1.8.6 for 6.18.3-generic
Building module(s)...... done.
Installing /lib/modules/6.18.3-generic/updates/dkms/axelera_aipu.ko.zst
Running depmod... done.
1.8.6
```

If a driver is already loaded, the new module is used after `sudo modprobe -r axelera_aipu && sudo modprobe axelera_aipu`, or after a reboot.

<details>
<summary>Build the driver from source</summary>

  If the package does not install on your host, build the driver from the public repository. Check out the release of the driver version that the package would install. The commands start in the parent folder of `voyager-sdk`:

  ```bash
  cd ..
  git clone https://github.com/axelera-ai-hub/axelera-driver.git
  cd axelera-driver
  make
  sudo sh -c 'cp udev/72-axelera.rules /etc/udev/rules.d/ && udevadm control --reload-rules && udevadm trigger'
  sudo make modules_install
  sudo depmod -a
  sudo modprobe axelera_aipu
  cat /sys/class/axelera_aipu/version
  ```

  If `modinfo axelera_aipu` finds no module after `make modules_install`, run `sudo depmod -a`.

</details>

### 3b. Check the kernel log and the PCIe link

```bash
sudo modinfo axelera_aipu
sudo dmesg | grep -E 'axl|axelera_aipu'
sudo lspci -vv -d 1f9d: | grep -E 'Control:|MSI:|Kernel driver'
```

- `vmsi configured` and `Register directory metis-<bus address>` show that the driver found the card.
- `lspci` names the driver `axl`. That is the PCI driver name of the module `axelera_aipu`.
- `MSI registered 32 (32)` shows the interrupt vectors that the platform granted. Some platforms grant one vector only, and the driver supports that. If dmesg shows DMA timeouts during inference, load the driver with one vector:
  `sudo modprobe -r axelera_aipu && sudo modprobe axelera_aipu single_msi=1`

## Step 4: Verify the installation and basic usage

### 4a. Device tool and initial check

Go back to the `voyager-sdk` folder, activate the environment and check the device:

```bash
cd ../voyager-sdk
source axelera-env/bin/activate
axdevice
```

Example output:

```text
driver: v1.8.6
Device 0: metis-0-1-0 110m 1GiB flver=1.6.0 bcver=7.4 clock=800MHz
```

If no device is listed, run `axdevice --refresh` and check that the driver is loaded (Step 3b). Axdevice packs other tools that may help in other situations, check `axdevice --help`.

### 4b. First inference

If all the steps until this point were successful, run a first inference with a prebuilt model. Download it with `axdownloadmodel`, then run it with `axrunmodel`:
```bash
   axdownloadmodel yolov5s-v7-coco
   axrunmodel yolov5s-v7-coco
```

```text
yolov5s-v7-coco,batch-1: |█████████████████████▌                  | ▅▃▁ 54% in 5s (~5s, 0.1%/s)
.....
yolov5s-v7-coco,batch-1: dev:677.8 host:487.7 system:474.1 latency:25.2ms frames:4670 temp:61C
  validation: ok validated 17.3% of 4670 frames (checked=810 not_validated=3860); use --verify every to validate every frame
yolov5s-v7-coco,batch-2: dev:696.8 host:614.4 system:587.7 latency:20.2ms frames:5828 temp:68C
  validation: ok validated 15.3% of 2914 frames (checked=446 not_validated=2468); use --verify every to validate every frame
yolov5s-v7-coco,batch-3: dev:610.9 host:503.2 system:482.7 latency:19.0ms frames:4761 temp:69C
  validation: ok validated 20.8% of 1587 frames (checked=330 not_validated=1257); use --verify every to validate every frame
yolov5s-v7-coco,batch-4: dev:924.7 host:613.9 system:589.4 latency:20.2ms frames:5728 temp:73C
  validation: ok validated 18.2% of 1432 frames (checked=260 not_validated=1172); use --verify every to validate every frame
```
The tool `axrunmodel` allows for different setups and configurations to run the same model, so feel free to explore them (e.g., --aipu-cores x ).

---

## Step 5: Run inference with the Python API
Download the sample video:

```bash
axdownloadmedia h265/traffic1_1080p.mp4
```

Save this script as `first_inference.py` in the `voyager-sdk` folder:

```python
"""Run a model with the Axelera Python API, and print its results and frame rate."""
import argparse
import time

from axelera.app import config, create_inference_stream

parser = argparse.ArgumentParser(description="Run a model, print its results and frame rate.")
parser.add_argument("--network", default="yolov5s-v7-coco",
                    help="network name, as for axdownloadmodel")
parser.add_argument("--source", default="media/h265/traffic1_1080p.mp4",
                    help="video file, image, usb:/dev/videoN or rtsp:// URL")
parser.add_argument("--aipu-cores", type=int, default=4,
                    help="AIPU cores of a single-model network (a Metis device has 4)")
parser.add_argument("--cpu-preprocessing", action="store_true",
                    help="run the image operators on the CPU instead of the GPU")
parser.add_argument("--frames", type=int, default=400, help="stop after this many frames")
parser.add_argument("--task", default="detections",
                    help="task of the network whose results are printed")
args = parser.parse_args()

# The image operators use OpenCL or Vulkan when the host has a driver for them.
# Disable both to run the operators on the CPU.
caps = config.HardwareCaps()
if args.cpu_preprocessing:
    disable = config.HardwareEnable.disable
    caps = config.HardwareCaps(opencl=disable, vulkan=disable)

# Build the pipeline: decode, preprocessing, inference on the AIPU and postprocessing.
stream = create_inference_stream(
    network=args.network,
    sources=[args.source],
    aipu_cores=args.aipu_cores,
    hardware_caps=caps,
)

warmup = 30  # frames left out of the frame rate while the pipeline fills
start = end = None
n = 0
try:
    # Each iteration gives the results of one frame, in frame order.
    for n, frame_result in enumerate(stream, start=1):
        if n == warmup:
            start = time.time()
        if n % 100 == 0:
            # Each task of the network is an attribute of the frame result.
            results = getattr(frame_result, args.task)
            found = ", ".join(f"{r.label.name} {r.score:.2f}" for r in results[:3])
            print(f"frame {n}: {len(results)} detections: {found}")
        if n == args.frames:
            break
    end = time.time()
finally:
    # Stop the pipeline and release the device, also after an error or Ctrl+C.
    stream.stop()

if start is not None and n > warmup:
    print(f"{(n - warmup) / (end - start):.1f} fps with {args.aipu_cores} AIPU cores")
```

Run it:

```bash
python first_inference.py
```

Example output:

```text
frame 100: 10 detections: bus 0.78, car 0.73, car 0.73
frame 200: 10 detections: bus 0.89, car 0.83, car 0.63
frame 300: 11 detections: bus 0.92, car 0.83, person 0.56
frame 400: 10 detections: car 0.87, car 0.68, car 0.68
110.2 fps with 4 AIPU cores
```

- `frame_result.detections` holds the result of the `detections` task of the model: for each
  object, `box`, `score`, `class_id` and `label`. A network with several models has one task for
  each model. Select one with `--task`, for example `--task master_detections`.
- The first run also writes the pipeline file `build/yolov5s-v7-coco/yolov5s-v7-coco.axnet`, which
  the C++ example of Step 6 reads.
- The Python API uses one AIPU core by default. The script sets 4, the number of cores of a Metis
  device. A network with several models takes the cores that its network file sets for each model. Run `python first_inference.py --aipu-cores 1` to see the difference in the frame rate.
- The image operators run on the GPU through OpenCL or Vulkan when the host has one, and on the
  CPU otherwise. To compare, run `python first_inference.py --cpu-preprocessing`.
- To draw the results, use the boxes with OpenCV (`cv2.rectangle`) on `frame_result.image.asarray('BGR').copy()`. `frame_result.image` is an `axelera.types.Image`, not a NumPy array (see [InferenceStream](../reference/apis/inference-stream.md)).

---


## Step 6: Run inference with the C++ API

The C++ examples use `AxInferenceNet` directly. Build them:

```bash
make examples
```

The example reads the pipeline from an `.axnet` file. The Python API wrote this file for the model in Step 5, into `build/yolov5s-v7-coco/`. Run the example with the same model and video:

```bash
examples/bin/axinferencenet_example build/yolov5s-v7-coco/yolov5s-v7-coco.axnet media/h265/traffic1_1080p.mp4
```

The example shows the video with the detections in an OpenCV window, so run it in a terminal of the desktop session. Example output, end:

```text
Executed 6679 frames in 167.08s : 40.69fps
```

If the example stops with `libaxstreamer.so: cannot open shared object file`, the environment of Step 2 is not active. Run `source axelera-env/bin/activate` and run the example again.

---

## What needs axelera-runtime2

`axelera-runtime2` provides the display renderers, the drawing of results and the Pipeline Builder. It has no riscv64 package, so these parts of the SDK do not run on a riscv64 host:

| Part of the SDK | Without `axelera-runtime2` | Instead |
|-----------------|----------------------------|---------|
| `create_inference_stream`, also with cascade, parallel and tracker networks | Runs | |
| C++ `AxInferenceNet` and the GStreamer plugins | Runs | |
| `inference.py`, also with `--no-display` | Stops with `NullApp is unavailable`. The process can stay open after the error. Stop it with Ctrl+C | The Python API (Step 5) |
| Display window and annotated output video | Not available | Draw `frame_result` with OpenCV, for example `cv2.rectangle` on `frame_result.image.asarray('BGR').copy()` |
| Pipeline Builder examples (`examples/pipeline_builder/`) and `examples/render_to_video.py` | Not available | |
| Python examples that open a window, for example `examples/application.py` | Stop when they create `display.App` | `examples/application_tensor.py`, or the script of Step 5 |
| `axzoo` with a zoo model of the classification, detection, instance segmentation or pose families, and some semantic segmentation models | Not available. Their model cards define the pre- and post-processing with `axelera-runtime2` | The prebuilt models of `axdownloadmodel` with the Python API (Step 5) |
| `axzoo evaluate` | Not available | `axrunmodel` for the device frame rate |

---

## Advanced: Models without a prebuilt download

### Run Axzoo models (Language Models, Liquid Models, Visual Transformers,... )

Language models have no prebuilt download. The compiler is not available for riscv64, so build the model on an x86_64 Linux host with the full SDK, as [LLM Inference](llm.md) describes, and copy the build to the riscv64 host. On the x86_64 host, build the model and pack the build folder:

```bash
axzoo build lfm2.5-350m --backend axscript
tar cf lfm2.5-350m.tar build/lfm2.5-350m
```
Copy the tar file to the `voyager-sdk` folder of the riscv64 host and extract it there:

```bash
tar xf lfm2.5-350m.tar
find build/lfm2.5-350m -type f | wc -l
```

Make sure that the file count is the same as on the build host (467 for this model). An incomplete copy causes the error `has no pre-compiled module` when the model loads.

Chat with the model in the terminal:

```bash
axzoo demo lfm2.5-350m --ui terminal
```

Example output:

```text
INFO: [axscript] device=metis-0-1-0 cores=4 context_len=2048
Chatting with lfm2.5-350m. Type `clear` to start over, `exit` to leave.
You: Tell me a short funny joke
Assistant: Why did the scarecrow win an award?
Because he was outstanding in his field!
[TTFT: 1.02s | Tokens/sec: 17.13 | Tokens: 18]
```
Or benchmark it, to see the interaction with the time distribution. The host part of the model (the embedding and the `lm_head`) runs on the CPU. It uses PyTorch when it is installed, and NumPy otherwise. `axzoo benchmark` requires PyTorch, so install it as [Step 2](#step-2-create-a-virtual-environment-and-install-main-dependencies) shows. The performance can vary with the PyTorch build of your setup.

```bash
axzoo benchmark lfm2.5-350m --prompt "Explain how a neural network learns." --max-new-tokens 100
```

`axzoo benchmark` prints its results when all iterations end, which can take several minutes.
`axzoo run` continues the prompt as plain text and does not answer it as a chat. Use `axzoo demo` for questions.


### Vision models in cascade or parallel mode.

A cascade or parallel network, for example `yolov8n-yolov8s` in `ax_models/reference/cascade/`, uses its own build folder, `build/<network>/`. This folder has one subfolder for each entry under `models:` in the network file. Each model of the network runs on a part of the AIPU cores, so it usually needs a build for one core. The riscv64 host has no compiler, so it cannot make this build. Use one of the two methods that follow.

#### Method A: Deploy the network on an x86_64 host

This method works for all networks. On an x86_64 Linux host with the SDK and the compiler
installed, use the same SDK release as on the riscv64 host:

```bash
./deploy.py yolov8n-yolov8s
```

Copy the build folder (e.g., build/yolov8n-yolov8s) to the clone on the riscv64 host, then run the network there as if you compiled it locally.


#### Method B: Link the downloaded models

This method needs no x86_64 host. Use it only when both conditions are true:

- Each model of the network has a prebuilt model for your SDK version (`axdownloadmodel --list`).
- The network has no CPU-only entry. A CPU-only entry has `model_type: CLASSICAL_CV`, for example
  a tracker.

A downloaded model contains a build for each AIPU core count and its `model_info.json`.
`axdownloadmodel` puts it in `build/<model>/<model>/`. Make a link to it from the network folder:

```bash
axdownloadmodel yolov8n-coco-onnx yolov8s-coco-onnx
mkdir -p build/yolov8n-yolov8s
ln -s ../yolov8n-coco-onnx/yolov8n-coco-onnx build/yolov8n-yolov8s/yolov8n-coco-onnx
ln -s ../yolov8s-coco-onnx/yolov8s-coco-onnx build/yolov8n-yolov8s/yolov8s-coco-onnx
ls build/yolov8n-yolov8s/*/
python first_inference.py --network yolov8n-yolov8s --task master_detections --frames 1000
```

The `ls` command shows the folders `1` to `4` and `model_info.json` for each model. The script
of Step 5 shows no `Deploying model` line. Example output on a SpacemiT K3 host, end:

```text
frame 900: 3 detections: car 0.68, car 0.61, car 0.53
frame 1000: 2 detections: car 0.68, truck 0.54
12.2 fps with 4 AIPU cores
```

The name of the link must be the name of the entry in the network file. The `name` in the
`model_info.json` of the model must also be that name. If the script shows
`Deploying model <entry>`, the link for that entry is missing or broken. If it shows
`Model <entry> not found in models`, the downloaded model has a different name. In both cases, use
Method A.

----

## Model families on riscv64

| Model family | Source | On riscv64 |
|--------------|--------|------------|
| Detection, classification, segmentation and pose networks of `axdownloadmodel --list` | Prebuilt download | Yes, with the Python API (Step 5) and the C++ API (Step 6) |
| Networks of several of these models (cascade, parallel) | Prebuilt downloads, or a deploy on an x86_64 host | Yes, with the Python API (see Advanced) |
| Language models of the zoo (`axzoo`) | Build on an x86_64 host | Yes, with `axzoo demo` and `axzoo benchmark` |
| Classification (also ViT), detection, instance segmentation and pose models of the zoo, and some semantic segmentation models | Build on an x86_64 host | No, their model cards need `axelera-runtime2` |
| Other families of the zoo: vision-language, depth (DINOv2), feature extraction, face recognition, person re-identification, text recognition | Build on an x86_64 host | Not tested |

## See also

- [Install the Voyager SDK](sdk-install.md): the main Linux installation guide
- [Windows Setup](windows-setup.md): a host without the compiler, with deployment on Linux
- [Verify Your Setup](../getting-started/verify-setup.md): confirm that the hardware and the SDK work
- [LLM Inference](llm.md): build and chat with a language model
- [Host Hardware Acceleration with OpenCL and VA-API](hw-acceleration.md): GPU operators, video decoders and device groups

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `lspci` shows `Synopsys ... PCIe bridge` (`16c3`) at the card position instead of `1f9d:1100`, and `axdevice` lists no device | The host read the card before its firmware was ready. Remove the bridge above the card and rescan: `axdevice --force-pcie-remove-bridge '0000:00:00.0' --refresh`. Use the bridge address that `lspci -t` shows above the card |
| No device after a reboot, or the card stays dark after you installed it | A reboot does not always reset the card. Power the host off, wait about one minute, and power it on |
| `[W:onnxruntime:Default, cpuid_info.cc:116 LogEarlyWarning] Unknown CPU vendor` at start | Expected on riscv64. ONNX Runtime has no vendor table for RISC-V |
| `make operators` stops at `CL/cl.h` | Install `opencl-headers` and `ocl-icd-opencl-dev` (Step 1) |
| `fatal error: onnxruntime_cxx_api.h: No such file or directory` | The build cannot find ONNX Runtime. See the ONNX Runtime section of Step 2 |
| `NullApp is unavailable: the display renderers require axelera.runtime2` | `inference.py` needs `axelera-runtime2`, which has no riscv64 package. Use the Python API (Step 5) |
| A USB camera source fails with `failed to set state of pipeline0 to 2` | `usb:0` is `/dev/video0`, which can be a codec device. Find the camera node in `/sys/class/video4linux/*/name` and use `usb:/dev/videoN` |
| The hardware decoder fails with `Permission denied` on `/dev/video*` | Add the user to the groups `video` and `render`, then log in again |
| DMA timeouts in `dmesg`, inference stops | Load the driver with one MSI vector: `sudo modprobe -r axelera_aipu && sudo modprobe axelera_aipu single_msi=1` |
| `modinfo axelera_aipu` finds no module after `make modules_install` | Run `sudo depmod -a` |
| pip reports `ResolutionImpossible` for `onnxruntime`, `opencv-python`, `pygobject` or `pyopencl` | Use the sources in the table of Step 2 |
| `axzoo demo` stops with `apply_chat_template requires jinja2>=3.1.6` | The virtual environment uses an older `jinja2` of the system. Run `pip install -U jinja2` |
| After you install PyTorch, the Python API stops with `undefined symbol: zsymv_U`, or reports `axinplace` as missing | The PyTorch copy of `libopenblas.so.0` replaces the system copy. Select the reference BLAS and LAPACK libraries, as the note in [Step 2](#step-2-create-a-virtual-environment-and-install-main-dependencies) shows |
| A cascade or parallel network (several models) starts `deploy.py` and fails with `No module named 'axelera.compiler'` | The network needs builds that the riscv64 host cannot compile. See [Advanced: Models without a prebuilt download](#advanced-models-without-a-prebuilt-download) |
