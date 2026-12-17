---
title: "Code Examples"
---
# Code Examples

Complete, runnable examples from the Voyager SDK. Each example is a standalone script you can use as a starting point for your own applications.

## Python Examples

For a new application, start from the [Pipeline Builder examples](../../../examples/pipeline_builder/README.md). Examples marked \[deprecated\] use `InferenceStream`; [Moving from YAML pipelines](../../reference/pipeline-builder/README.md#moving-from-yaml-pipelines) gives the replacement for each step.

| Example | Description |
|---------|-------------|
| [Basic Application](application.md) | Minimal detection loop with display \[deprecated\] |
| [Extended Application](application-extended.md) | Hardware caps, frame rate control, temperature monitoring \[deprecated\] |
| [Tensor Access](application-tensor.md) | Direct tensor output for custom postprocessing \[deprecated\] |
| [Classification](classification.md) | Image classification with generator-based input \[deprecated\] |
| [Multiple Pipelines](multiple-pipelines.md) | Running several models concurrently \[deprecated\] |
| [Cross-Line Counter](cross-line-count.md) | Vehicle counting using tracker metadata \[deprecated\] |
| [Remote Monitor](remote-monitor.md) | TCP broadcast server for remote cross-line monitoring \[deprecated\] |
| [Your Own Quantization Algorithm](axgraph-custom-quantization.md) | Quantize for axgraph with the standard torchao calls plus a custom algorithm, then compile |
| [Quantization-Aware Training](axgraph-qat.md) | Fine-tune a model with fake-quantizers for axgraph, then compile |

## C++ Examples (AxInferenceNet)

| Example | Description |
|---------|-------------|
| [Basic Inference](axinferencenet-basic.md) | C++ detection loop using AxInferenceNet API |
| [Cascaded Pipeline](axinferencenet-cascaded.md) | Multi-model C++ pipeline (detect → classify) |
| [Tensor Access](axinferencenet-tensor.md) | Raw tensor output in C++ for custom processing |

## Running the examples

All examples are included in the SDK under `examples/`. Run these commands from the SDK root. To run a Python example:

```bash
python examples/application.py
```

To build and run the C++ examples:

```bash
make examples
examples/bin/axinferencenet_example
```

## See also

- [First Inference](../../user-guides/first-inference.md) — guided walkthrough of your first model run
- [Run Inference in Python](../run-inference-in-python.md) — deeper dive into the Python API
- [Video Sources](../video-sources.md) — configuring cameras, RTSP streams, and files

---
