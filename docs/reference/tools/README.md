---
title: "Tools"
---

# Tools

Command-line tools included with the Voyager SDK. Use these to run inference, compile and deploy models, benchmark hardware, and manage devices.

| Tool | What it does |
|------|-------------|
| [axdevice](axdevice.md) | List connected Axelera AI devices, show firmware versions, and manage device configuration. |
| [axzoo](axzoo.md) | Find, build, run, evaluate and measure the models of the Axelera AI model zoo, from the `axelera-zoo` package. |
| [axrunmodel](axrunmodel.md) | Run a compiled model directly against the AIPU to measure peak hardware throughput. Advanced benchmarking. |
| [inference.py](inference-py.md) | \[deprecated\] Run a YAML pipeline model on an Axelera AI device, for inference, display, and benchmarking. Use `axzoo run`, `axzoo eval` and `axzoo benchmark` instead. |
| [deploy.py](deploy-py.md) | \[deprecated\] Compile and deploy a model from a YAML definition. Use `axzoo build` instead. |
| [axclvkinfo](axclvkinfo.md) | List the OpenCL and Vulkan devices on this host and mark the one the SDK uses by default for each. |
