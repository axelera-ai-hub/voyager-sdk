---
title: "Reference"
---
# Reference

Technical reference for all Voyager SDK components, organized by layer, from the tools you run, through the pipeline internals, to the compiler and system configuration.

| Section | What it covers |
|---------|---------------|
| [Tools](tools/README.md) | CLI tools: `axdevice`, `axzoo`, `axrunmodel`, `axclvkinfo`, and the deprecated `inference.py` and `deploy.py` |
| [Pipeline](pipeline/README.md) | YAML pipeline structure, model file formats, and the full GStreamer operator reference \[deprecated\] |
| [APIs](apis/README.md) | Python APIs: Pipeline Builder, axelera.runtime (low-level), and the deprecated InferenceStream. C/C++ APIs: AxInferenceNet (pipeline) and AxRuntime (low-level) |
| [Pipeline Builder](pipeline-builder/README.md) | Pythonic API for composable ML pipelines using `axelera.runtime.op`: pipeline overview, running pipelines, optimization, model formats, postambles, hardware decode, and the operator API reference |
| [Models](models/README.md) | Model Zoo, dataset adapters, and additional models |
| [Compiler](compiler/README.md) | Compiler CLI, Python API, multi-core configuration, and ONNX operator support |
| [AxScript](axscript/axelerascript_guide.md) | AxeleraScript language guide for writing custom kernels and models: programming model and language reference |
| [Measurement](measurement/README.md) | Performance metrics, bottleneck analysis, and accuracy measurement |
| [System](system/README.md) | Hardware architecture, virtual environments, environment variables, and thermal management |
