---
title: "axclvkinfo"
---
# axclvkinfo

Lists the OpenCL platforms and Vulkan devices on this host, with each device's type, and marks the device the SDK uses for each by default. It comes with the runtime2 wheel.

```bash
axclvkinfo
```

**Example:**
```
OpenCL
  Platform 0: Intel(R) OpenCL Graphics (integrated)
    Device 0: Intel(R) UHD Graphics 770 (GPU)  <- default
  Platform 1: Intel(R) OpenCL
    Device 0: 13th Gen Intel(R) Core(TM) i9-13900 (CPU)
  Default: Intel(R) UHD Graphics 770 on Intel(R) OpenCL Graphics (integrated)

Vulkan
  Device 0: Intel(R) Graphics (RPL-S) (integrated GPU, Vulkan 1.4.318)  <- default
  Device 1: llvmpipe (LLVM 20.1.2, 256 bits) (CPU, Vulkan 1.4.318)
  Default: Intel(R) Graphics (RPL-S)
```

The default is chosen by the same code a Pipeline Builder pipeline uses. Classic `inference.py` pipelines apply the same rules with `--cl-platform auto` (see [OpenCL platform conflicts](../../user-guides/hw-acceleration.md#123-opencl-platform-conflicts-multi-gpu--mixed-vendor-systems)). When no device is chosen, `Default: none` gives the reason, such as no OpenCL driver installed or no Vulkan device that can run the SDK's kernels.

On Linux with `AXELERA_VAAPI` on, a Pipeline Builder pipeline's OpenCL context takes the device behind the VA-API display instead, which can differ on a host with more than one GPU. When it differs, the OpenCL section ends with a line naming it, such as `Under AXELERA_VAAPI: Intel(R) Arc(TM) A380 Graphics on Intel(R) OpenCL Graphics`.
