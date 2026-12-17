---
title: "User Guides"
---
# User Guides

Practical guides for installing, configuring, and operating the Voyager SDK and Axelera AI hardware.

| Guide | What it covers |
|-------|---------------|
| [Install the Voyager SDK](sdk-install.md) | Clone the repository, run the installer, activate the environment. |
| [Secure Boot](secure-boot.md) | Enroll the driver's signing key so the kernel loads it with UEFI Secure Boot on. |
| [First Inference](first-inference.md) | Run a model on your hardware for the first time with `inference.py`. \[deprecated\] For the Pipeline Builder, see the [Pipeline Builder Quickstart](../tutorials/pipeline-builder/quickstart.md). |
| [Windows Setup](windows-setup.md) | WSL2 setup, Windows driver installation (including Axelera Server 150p / Switchtec), and native Windows inference. |
| [NVIDIA Jetson Setup](jetson-setup.md) | Build and install a Jetson kernel with DMABUF heaps before installing the SDK. |
| [RISC-V User Guide](riscv64-setup.md) | Install the SDK on a riscv64 Linux host, build the parts that have no riscv64 package, and run a first inference. |
| [Firmware Update](firmware-update.md) | Update device firmware on Metis and Europa boards, or downgrade it on Metis. |
| [Host Hardware Acceleration with OpenCL and VA-API](hw-acceleration.md) | Configuring host hardware acceleration for preprocessing. |
| [AxMonitor](axmonitor.md) | Monitor device temperatures, utilization, power, and FPS in real time. |
| [LLM Inference](llm.md) | Build a language model from the zoo and chat with it in the terminal or a browser, with `axzoo`. |
| [LLM and VLM Inference on Europa](llm-vlm-europa.md) | Chat with a prebuilt text LLM or run the Qwen3-VL web demo on a Europa card, without compiling anything. |
| [Thermal & Power Management](thermal.md) | Temperature monitoring, throttling thresholds, and safety limits. |
| [Quantizing for the axgraph Backend](axgraph-quantization.md) | Quantize a PyTorch model with the one-call helper, the standard torchao PT2E calls, your own algorithm or quantization-aware training, then compile and save it. |
