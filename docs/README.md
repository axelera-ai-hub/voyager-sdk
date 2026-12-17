---
title: "Voyager SDK"
---
# Voyager SDK

The Voyager SDK makes it easy to build high-performance inferencing applications with Axelera AI devices. This release supports both generations of the Axelera AI Processing Unit (AIPU), **Metis** and **Europa**. Unless a page says otherwise, everything documented here applies to both; see [Hardware Overview](reference/system/hardware.md) for what differs between them.

> [!IMPORTANT]
> This is a production-ready release of Voyager SDK. Software components and features that are in development are marked **\[Beta\]** indicating tested functionality that will continue to grow in future releases or **\[Experimental\]** indicating early-stage feature with limited testing.


## Finding your way around

**[Getting Started](getting-started/hardware-install.md)** walks you through hardware installation and verifying your setup. Start here if this is your first time with an Axelera AI device.

**[User Guides](user-guides/README.md)** cover day-to-day tasks: installing the SDK, running your first inference, updating firmware, working with LLMs, and monitoring your device. These are step-by-step and assume no prior experience with the SDK.

**[Tutorials](tutorials/README.md)** go deeper: video sources, custom weights, cascaded pipelines, Python API usage, and code examples you can run and modify. Come here once you're up and running and want to build something.

**[Model Zoo](https://docs.axelera.ai/sdk/reference/models/model-zoo/)** lists every pre-trained model in this release with performance data, supported tasks, and licensing. Use it to find the right model for your application.

**[Reference](reference/README.md)** is the technical detail: CLI tools, pipeline configuration, compiler options, API specifications, and system internals. Look things up here when you need exact flags, parameters, or architecture details.

**[Glossary](glossary.md)** defines the terms used throughout: AIPU, pipeline, mAP, and other SDK-specific vocabulary.

---

## Install SDK and get started

| Document | Description |
| :--- | :--- |
| [Hardware installation](getting-started/hardware-install.md) | Install your Axelera Embedded (110m/113m/111c), Edge (130p/232p) or Server (150p) board |
| [Install the Voyager SDK](user-guides/sdk-install.md) | Clone the repo, run the installer, activate your environment |
| [Verify setup](getting-started/verify-setup.md) | Confirm the device is detected and the stack is working |
| [Windows setup](user-guides/windows-setup.md) | Install Voyager SDK and run a model in Windows 11 (WSL2 + native) |
| [AxDevice manual](reference/tools/axdevice.md) | Lists all Axelera AI devices connected to your system and configures their settings |
| [Firmware update](user-guides/firmware-update.md) | Update your board firmware |

## Deploy models on Axelera AI devices

| Document | Description |
| :--- | :--- |
| [Model zoo](https://docs.axelera.ai/sdk/reference/models/model-zoo/) | All models supported by this release of the Voyager SDK |
| [Deployment manual (`deploy.py`)](reference/tools/deploy-py.md) | All options provided by the command-line deployment tool \[deprecated\] |
| [axzoo](reference/tools/axzoo.md) | Find, build, run and evaluate Model Zoo models |
| [Model recipes](../model_recipes/README.md) | Adapt standalone Python recipes for selected Model Zoo models |
| [Quantizing for axgraph](user-guides/axgraph-quantization.md) | Quantize a PyTorch model for the axgraph backend with the one-call helper, the standard torchao PT2E calls, your own algorithm, or quantization-aware training |
| [Custom weights](tutorials/custom-weights.md) | Deploy a model using your own weights \[deprecated\] |
| [Custom model](tutorials/custom-model.md) | Deploy a custom model architecture \[deprecated\] |
| [Compiler CLI](reference/compiler/compiler-cli.md) | Compiler Command Line Interface \[beta\] |
| [Compiler API](reference/compiler/compiler-api.md) | Python Compiler API \[experimental\] |
| [Compiler configuration](reference/compiler/compiler-configs.md) | TOML and Python configuration options |

## Run models on Axelera AI devices

| Document | Description |
| :--- | :--- |
| [Pipeline Builder quickstart](tutorials/pipeline-builder/quickstart.md) | Your first pipeline in Python |
| [First inference](user-guides/first-inference.md) | Run object detection on a camera or video file \[deprecated\] |
| [Run inference in Python](tutorials/run-inference-in-python.md) | InferenceStream API with worked examples \[deprecated\] |
| [Video sources](tutorials/video-sources.md) | Cameras, RTSP streams, video files, and multiple inputs |
| [Measure accuracy](tutorials/measure-accuracy.md) | Benchmark a model against a validation dataset \[deprecated\] |
| [Inferencing manual (`inference.py`)](reference/tools/inference-py.md) | All options provided by the command-line inferencing tool \[deprecated\] |
| [Cascaded pipelines (YAML pipeline)](tutorials/cascaded-pipelines.md) | Chain models together (e.g., detect then classify) \[deprecated\] |
| [Cascade tutorial (Pipeline Builder)](tutorials/pipeline-builder/cascade-tutorial.md) | The same thing in Python operators, with runnable demos |
| [Running pipelines (Pipeline Builder)](reference/pipeline-builder/running-pipelines.md) | Choose devices, stream, batch, and run several streams at once |
| [Displaying results (Pipeline Builder)](tutorials/pipeline-builder/display.md) | Draw a pipeline's results in a window and choose a renderer |
| [LLM inference](user-guides/llm.md) | Build a language model from the zoo and chat with it on an Axelera AI device \[experimental\] |
| [LLM and VLM inference on Europa](user-guides/llm-vlm-europa.md) | Chat with a prebuilt text LLM or run the Qwen3-VL web demo on a Europa card \[early access\] |

## How the SDK fits together

The SDK splits model building and application building into separate pieces. Use only the ones your product needs.

```text
  Model Zoo and axzoo [beta]
  find, build, run and measure zoo models
          |
          | writes
          v
  Recipe: one Python file per model
  shows how to compile it, run it, and measure accuracy and speed
          |                                     |
          | compiles with                       | runs with
          v                                     v
  Compiler  ------------ .axm ------------>  Pipeline Builder  ---->  your application
  .pt / .onnx -> .axm                        decode, pre-process, model,
          ^                                  decode output, track, draw
          |                                     |
  your own model                             AxRuntime (low level)
                                                |
                                             Metis / Europa
```

| Piece | What it does | In your product |
| :--- | :--- | :--- |
| [Compiler](tutorials/pipeline-builder/model-compilation.md) | Compiles your model into an `.axm` for Metis or Europa | Needed to build the model. It does not need the Pipeline Builder or `axzoo`. |
| [Pipeline Builder](reference/pipeline-builder/README.md) | Loads the `.axm` and runs your application pipeline | The recommended way to run models |
| [Model recipes](../model_recipes/README.md) | One standalone Python file per zoo model that shows how to compile it, run it and measure its accuracy and speed | Copy the parts you need. A recipe does not need `axzoo`. |
| [`axzoo`](reference/tools/axzoo.md) and the [Model Zoo](https://docs.axelera.ai/sdk/reference/models/model-zoo/) \[beta\] | Finds, builds, runs and measures zoo models, and writes their recipes | Useful for evaluation and proofs of concept, and to keep your own models in the zoo's config format. Not needed in production. |
| [AxRuntime](reference/apis/axruntime-py.md) | Loads an `.axm` at low level. You pad, quantize and dequantize the tensors yourself. | Only when you need that control. The Pipeline Builder runs these steps for you. |

In the YAML flow, one network YAML described the model, how it was deployed and how it was measured, so changing one step meant tracing through `axelera.app` code. Now each piece stands alone: you can compile without the Pipeline Builder, run an `.axm` without `axzoo`, and read a recipe to see every step of a model in one place.

## Building applications with the Pipeline Builder

Build your application with the [Pipeline Builder](reference/pipeline-builder/README.md). The YAML pipeline flow (`deploy.py`, `inference.py`, YAML network files and `InferenceStream`) is deprecated. To get a model and a working pipeline to start from, take the model's recipe from [`model_recipes/`](../model_recipes/README.md), or write one with `axzoo fork <model> --script`. To compile your own model, see [Model Compilation](tutorials/pipeline-builder/model-compilation.md).

What the Pipeline Builder gives you:

- **No GStreamer to install or debug.** The Pipeline Builder decodes video with the FFmpeg that ships in its wheel.
- **Pythonic operators that run natively.** You compose a pipeline from operators that each do one named job (resize, run a model, decode boxes, track, tile) and connect them like ordinary Python, so cascades, tracking and custom steps are easy to add. The work runs in native kernels on the CPU, GPU and AI cores, and `.optimized()` fuses neighboring steps.
- **The model's host steps are handled for you.** `op.load()` runs the compiler's execution plan for the `.axm` (quantize, pad, dequantize and the model's host stages), which you would write yourself on AxRuntime.

[Moving from YAML pipelines](reference/pipeline-builder/README.md#moving-from-yaml-pipelines) gives the replacement for each YAML step.

## Application integration APIs

The Voyager SDK allows you to develop inferencing pipelines and end-user applications at different levels of abstraction.

| API | Description |
| :--- | :--- |
| [Pipeline Builder](reference/pipeline-builder/README.md) | Pythonic API for composable ML pipelines using `axelera.runtime.op` operators |
| [InferenceStream](reference/apis/inference-stream.md) (high level) | Python library for reading pipeline image and inference metadata from within your application \[deprecated\] |
| [AxInferenceNet](reference/apis/axinferencenet.md) (middle level) | C++ API for integrating model inferencing and pipeline construction directly within an application |
| [AxRuntime Python](reference/apis/axruntime-py.md) (low level) | Python API (`axelera.runtime`) for manually constructing, configuring and executing pipelines |
| [AxRuntime C/C++](reference/apis/axruntime-cpp.md) (low level) | C API for direct AIPU access, callable from C or C++ |
| [GStreamer plugins](reference/pipeline/gst-operators.md) | Plugins for integrating AIPU inferencing within a GStreamer pipeline |
| [Custom Vulkan rendering](tutorials/custom-vulkan-rendering.md) | Put your own content in the Vulkan renderer's frame: drawables, layers, and your own graphics pipelines |
| [Driving the Vulkan renderer](tutorials/driving-the-vulkan-renderer.md) | Drive the Vulkan renderer from a render loop your application owns |

## Code examples

Complete, runnable examples demonstrating different integration patterns. Examples marked \[deprecated\] use the deprecated `InferenceStream`.

| Example | What it shows |
| :--- | :--- |
| [Pipeline Builder examples](../examples/pipeline_builder/README.md) | Standalone Pipeline Builder demos: detection, classification, pose, segmentation, streaming and batching |
| [Application (basic)](tutorials/examples/application.md) | Simplest InferenceStream integration \[deprecated\] |
| [Application (extended)](tutorials/examples/application-extended.md) | Runtime telemetry, hardware decoding, dynamic render settings \[deprecated\] |
| [Application (tensor)](tutorials/examples/application-tensor.md) | Direct tensor access for custom post-processing \[deprecated\] |
| [AxInferenceNet (basic)](tutorials/examples/axinferencenet-basic.md) | C++ low-level model integration |
| [AxInferenceNet (cascaded)](tutorials/examples/axinferencenet-cascaded.md) | C++ cascaded model pipeline |
| [AxInferenceNet (tensor)](tutorials/examples/axinferencenet-tensor.md) | C++ direct tensor access |
| [Classification](tutorials/examples/classification.md) | Image classification with generator-based input \[deprecated\] |
| [Cross-line counting](tutorials/examples/cross-line-count.md) | Vehicle counting across a virtual line \[deprecated\] |
| [Multiple pipelines](tutorials/examples/multiple-pipelines.md) | Dynamic pipeline management and hot-swapping \[deprecated\] |
| [Remote monitor](tutorials/examples/remote-monitor.md) | TCP broadcast of real-time JSON telemetry \[deprecated\] |

## Reference

| Document | Description |
| :--- | :--- |
| [Pipeline basics](reference/pipeline/pipeline-basics.md) | How inference pipelines work |
| [Model formats (YAML pipeline)](reference/pipeline/model-formats.md) | The `model.json` file and compiled output structure. For `.axm` and `.axe`, see [Model Formats](reference/pipeline-builder/model-formats.md) |
| [YAML operators](reference/pipeline/yaml-operators.md) | Pipeline operators for YAML configuration |
| [GStreamer operators](reference/pipeline/gst-operators.md) | GStreamer pipeline plugins reference |
| [Inference configuration](reference/pipeline/inference-configuration.md) | Advanced inference settings |
| [Compiler configuration reference](reference/compiler/compiler-config-ref.md) | Full compiler config field reference |
| [ONNX operator support](reference/compiler/onnx-support.md) | ONNX operators supported by the Axelera AI compiler |
| [Model adapters](reference/models/adapters.md) | Custom dataset adapters and evaluators |
| [Additional models](reference/models/additional-models.md) | Models beyond the standard zoo |
| [AxRunmodel](reference/tools/axrunmodel.md) | Run deployed models with DMA buffers, double buffering, multiple cores |
| [axzoo](reference/tools/axzoo.md) | Find, build, run, evaluate and measure the models of the Axelera AI model zoo |
| [axclvkinfo](reference/tools/axclvkinfo.md) | OpenCL and Vulkan devices on this host, and the default for each |
| [Hardware](reference/system/hardware.md) | Metis and Europa AIPU specifications and capabilities |
| [Environment variables](reference/system/environment-variables.md) | SDK environment variables reference |
| [Virtual environments](reference/system/virtual-environments.md) | Why activation is required and how it works |
| [Thermal & Power Management](user-guides/thermal.md) | Thermal behavior, power management, and monitoring |
| [AxMonitor](user-guides/axmonitor.md) | Real-time device monitoring tool |
| [Performance](reference/measurement/performance.md) | Performance benchmarking methodology |
| [Accuracy metrics](reference/measurement/accuracy-metrics.md) | Understanding mAP, precision, recall |
| [Glossary](glossary.md) | Definitions for terms used throughout the SDK docs |

## Support

- [Axelera AI Community](https://community.axelera.ai/): forums, projects, technical support
- [Customer Portal](https://support.axelera.ai/): technical documents and support tickets
- [GitHub Issues](https://github.com/axelera-ai-hub/voyager-sdk/issues): SDK bugs and feature requests
