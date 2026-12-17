![image](docs/images/Ax_Voyager_SDK_Repo_Banner_1600x457_01.png)

> [!IMPORTANT]
> **End User License Agreement**
>
> Use of this software is governed by the Axelera AI End User License Agreement (EULA) set out in [LICENSE.txt](LICENSE.txt). Before downloading, installing or using the software, please read the EULA carefully. By downloading, installing or using the software, you acknowledge that you have read, understood and agree to be bound by its terms. If you do not agree to the terms of the EULA, do not download, install or use the software.

# Voyager SDK repository
v1.10: [Release notes](RELEASE_NOTES.md) | [Release compatibility matrix](RELEASE_COMPATIBILITY_MATRIX.md)

- [Voyager SDK repository](#voyager-sdk-repository)
  - [Release Qualification](#release-qualification)
  - [Install SDK and get started](#install-sdk-and-get-started)
  - [Deploy models on Axelera AI devices](#deploy-models-on-axelera-ai-devices)
  - [Run models on Axelera AI devices](#run-models-on-axelera-ai-devices)
  - [Application integration APIs](#application-integration-apis)
  - [Reference pipelines](#reference-pipelines)
  - [Pipeline Builder API](#pipeline-builder-api)
  - [Additional documentation](#additional-documentation)
  - [Further support](#further-support)

The Voyager SDK makes it easy to build high-performance inferencing applications with Axelera AI devices. This release supports both generations of the Axelera AI Processing Unit (AIPU), Metis and Europa; see the [Hardware overview](docs/reference/system/hardware.md) for more information. The sections below provide links to code examples, tutorials and reference documentation.

## Release Qualification

This is a production-ready release of Voyager SDK. Software components and features that are in development are marked with one of the following maturity labels:

- **Experimental:** May change or be removed without notice; no support guarantees.
- **Alpha:** Usable but incomplete; breaking changes possible.
- **Beta:** Feature-complete but not fully stable; committed to developing this further in future releases.


## Install SDK and get started

| Document | Description |
| :--------------------- | :---------- |
| [Installation guide](docs/user-guides/sdk-install.md) | Explains how to set up the Voyager SDK using `quick-start.sh` or Python wheels with `pip`. Note: `install.sh` has been removed. |
| [Pipeline Builder quickstart](docs/tutorials/pipeline-builder/quickstart.md) | Explains how to compile a model and run your first pipeline |
| [Quick start guide](docs/user-guides/first-inference.md) | Explains how to deploy and run your first model with `inference.py` \[deprecated\] |
| [Windows setup guide](docs/user-guides/windows-setup.md) | Explains how to install Voyager SDK and run a model in Windows 11|
| [AxDevice manual](docs/reference/tools/axdevice.md) | `axdevice` lists all Axelera AI devices connected to your system and can configure their settings |
| [Hardware overview](docs/reference/system/hardware.md) | Metis and Europa AIPU specifications, boards and form factors |
| [Board firmware update guide](docs/user-guides/firmware-update.md) | Explains how to update your board firmware (for customers with older boards who have received instructions) |

## Deploy models on Axelera AI devices

| Document | Description |
| :--------------------- | :---------- |
| [Model zoo](https://docs.axelera.ai/sdk/reference/models/model-zoo/) | Lists all models supported by this release of the Voyager SDK |
| [axzoo](docs/reference/tools/axzoo.md) | Explains how to find, build, run and evaluate Model Zoo models |
| [Deployment manual (`deploy.py`)](docs/reference/tools/deploy-py.md) | Explains all options provided by the command-line deployment tool \[deprecated\] |
| [Model recipes](model_recipes/README.md) | Shows how to adapt standalone Python recipes for selected Model Zoo models |
| [Model compilation](docs/tutorials/pipeline-builder/model-compilation.md) | Explains how to compile your own model for the Pipeline Builder |
| [Custom weights tutorial](docs/tutorials/custom-weights.md) | Explains how to deploy a model using your own weights \[deprecated\] |
| [Custom model tutorial](docs/tutorials/custom-model.md) | Explains how to deploy a custom model \[deprecated\] |

## Run models on Axelera AI devices

| Document | Description |
| :--------------------- | :---------- |
| [Running pipelines (Pipeline Builder)](docs/reference/pipeline-builder/running-pipelines.md) | Explains how to choose devices, stream, batch, and run several streams at once |
| [Benchmarking guide](docs/tutorials/measure-accuracy.md) | Explains how to measure end-to-end performance and accuracy \[deprecated\] |
| [Inferencing manual (`inference.py`)](docs/reference/tools/inference-py.md) | Explains all options provided by command-line inferencing tool \[deprecated\] |
| [Application integration tutorial (high level)](docs/tutorials/examples/application.md) | Explains how to integrate a YAML pipeline within your application \[deprecated\] |
| [Application integration tutorial (low level)](docs/tutorials/examples/axinferencenet-basic.md) | Explains how to integrate an AxInferenceNet model within your application |

## Application integration APIs

The Voyager SDK allows you to develop inferencing pipelines and end-user applications
at different levels of abstraction.

| API | Description |
| :--------------------- | :---------- |
| Pipeline Builder | [Python](docs/reference/pipeline-builder/README.md) API for composing pipelines from operators and running compiled models |
| InferenceStream (high level) | [Library](docs/tutorials/examples/application.md) for directly reading pipeline image and inference metadata from within your application \[deprecated\] |
| AxInferenceNet (middle level) | [C/C++](docs/reference/apis/axinferencenet.md) API reference for integrating model inferencing and pipeline construction directly within an application |
| AxRuntime (low level) | [Python](docs/reference/apis/axruntime-py.md) and [C/C++](docs/reference/apis/axruntime-cpp.md) APIs for manually constructing, configuring and executing pipelines |
| GStreamer | [Plugins](docs/reference/pipeline/pipeline-basics.md) for integrating Axelera AI inferencing within a GStreamer pipeline

Build Python applications with the Pipeline Builder. The YAML pipeline flow (`deploy.py`, `inference.py`, YAML network files and
InferenceStream) is deprecated. The lower-level APIs enable expert users
to integrate Axelera AI devices within existing video streaming frameworks.

## Reference pipelines

The Voyager SDK makes it easy to construct pipelines that combine multiple models in different ways. A number of
end-to-end reference pipelines are provided as YAML pipelines, which are deprecated. For new projects, start from the
[Pipeline Builder examples](examples/pipeline_builder/README.md) and the
[Cascade tutorial](docs/tutorials/pipeline-builder/cascade-tutorial.md).

| Directory | Description |
| :--------------------- | :---------- |
| [`/ax_models/reference/parallel`](ax_models/reference/parallel) | Multiple pipelines running in parallel |
| [`/ax_models/reference/cascade`](ax_models/reference/cascade) | Cascaded pipelines in which the output of one model is input to a secondary model |
| [`/ax_models/reference/cascade/with_tracker`](ax_models/reference/cascade) | Cascaded pipelines in which the output of the first model is tracked prior to being input to a secondary model |
| [`/ax_models/reference/image_preprocess`](ax_models/reference/image_preprocess) | Pipelines in which the camera input is first preprocessed prior to being used for inferencing |

## Pipeline Builder API

A Python-native API for building, running, and packaging ML inference pipelines. The entire pipeline, from model loading through post-processing and tracking, can be expressed as a composable Python expression. Build new applications with it, starting from a Model Zoo recipe. The YAML pipeline flow is deprecated: [Moving from YAML pipelines](docs/reference/pipeline-builder/README.md#moving-from-yaml-pipelines) gives the replacement for each step.

- **Composable operators**: `op.seq()` for sequential, `op.par()` for parallel, `op.for_each()` for cascade (per-object) processing.
- **Data routing**: `op.itemgetter(i)` to extract from tuples, `op.pack()` / `op.unpack()` for explicit tuple conversion.
- **50+ operators** across preprocessing, inference, postprocessing, filtering, tracking, and result types.
- **Model loading**:
    - `op.load('model.axm')` - hardware inference on AIPU.
    - `op.onnx_model('model.onnx')` - CPU inference, no AIPU required.
    - `op.load('pipeline.axe')` - portable pipeline package (.axe format).
- **Tracker integration**: `op.tracker(algo='bytetrack')` - supports ByteTrack, OC-SORT, SORT, TrackTrack. Full lifecycle states via `return_all_states=True` (new, tracked, lost, removed).
- **Pipeline optimizer**: `pipeline.optimized()` fuses operator chains into native kernels chosen for the host (e.g., NchwToNhwc + Quant + Pad into a single QuantizeTransposePad, and resize + to-tensor + normalize into one resize kernel).
- **Typed result objects**: `DetectedObject`, `PoseObject`, `SegmentedObject`, `TrackedObject`, `Classification` with protocol-based interfaces and `.draw()` visualization.

For more information, see [Pipeline Builder documentation](docs/reference/pipeline-builder/README.md).

## Additional documentation

This section provides links to additional documentation available in the Voyager SDK repository.

| Document                                                                   | Description                                                                                                                                                                            |
|:---------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [Advanced deployment tutorials](ax_models/tutorials/general/tutorials.md) | Advanced deployment options for YAML pipelines [deprecated]                                                                                                                                              |
| [AxRunmodel manual](docs/reference/tools/axrunmodel.md)                    | `axrunmodel` runs deployed models on Axelera AI devices using different features available in the AxRuntime API (such as DMA buffers, double buffering and multiple cores) |
| [Compiler CLI](docs/reference/compiler/compiler-cli.md)                    | Compiler Command Line Interface [beta]                                                                                                                                                 |
| [Compiler API](docs/reference/compiler/compiler-api.md)                    | Python Compiler API [experimental]                                                                                                                                                     |
| [ONNX operator support](docs/reference/compiler/onnx-support.md)           | List of ONNX operators supported by the Axelera AI compiler                                                                                                                            |
| [Thermal & Power Management](docs/user-guides/thermal.md)          | Document detailing the thermal behavior and power management for Axelera AI devices and instructions to make changes                                                                                |
| [SLM/LLM inference tutorial](docs/user-guides/llm.md)                      | Explains how to run Language Models on Axelera AI devices [experimental]                                                                                                                    |

## Further support

For blog posts, projects and technical support please visit [Axelera AI Community](https://community.axelera.ai/).

For technical documents and guides please visit [Customer Portal](https://support.axelera.ai/).
