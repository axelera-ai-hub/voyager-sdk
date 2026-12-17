---
title: "APIs"
---

# APIs

Python and C/C++ interfaces for building applications that run inference on Axelera AI devices.

## Python

| API | What it covers |
|-----|---------------|
| [Pipeline Builder API](../pipeline-builder/README.md) | The recommended Python API for inference applications, using `axelera.runtime.op`. Build pipelines with operators for transforms, inference, postprocessing, tracking, and more. Includes quickstart, model compilation guide, and full operator reference. |
| [axelera.runtime API](axruntime-py.md) | The low-level Python API for direct AIPU access. `Context`, `Connection`, `Model`, tensor management. Use this when you need fine-grained control over device selection, buffer management, or multi-instance execution. |
| [InferenceStream API](inference-stream.md) | \[deprecated\] The Python API of the deprecated YAML pipeline flow. `create_inference_stream`, `FrameResult`, metadata types (detection, tracking, classification, etc.), display, and tracers. |

## C/C++

| API | What it covers |
|-----|---------------|
| [AxInferenceNet C++ Reference](axinferencenet.md) | The recommended C++ API for inference applications. An asynchronous pipeline handling multiple streams and models, with preprocessing, dequantization and decoding plugins. Usable standalone or through the `axinferencenet` GStreamer element. |
| [AxRuntime C/C++ API](axruntime-cpp.md) | The low-level C API for direct AIPU access, callable from C or C++. The same object model as `axelera.runtime`: context, connection, model, model instance, tensor and device management. |

> [!NOTE]
> The C/C++ APIs are currently a hybrid: parts are written in a C style, parts are C++. We are moving them
> step by step towards modern C++ (C++20 and later), because its language features give us better
> performance optimizations. As a result, upcoming API versions will add constructs that cannot be compiled as
> C or with older C++ standards. Breaking changes are announced through the API major version.

For Python applications, start with the [Pipeline Builder quickstart](../../tutorials/pipeline-builder/quickstart.md) and a Model Zoo recipe. To move an existing `InferenceStream` application, see [Moving from YAML pipelines](../pipeline-builder/README.md#moving-from-yaml-pipelines). For C++ applications, start with [AxInferenceNet](axinferencenet.md) and the [AxInferenceNet Basic Object Detection](../../tutorials/examples/axinferencenet-basic.md) example. AxInferenceNet reads its model and pipeline settings from a `.axnet` file that `inference.py` writes (see [AxInferenceNet](axinferencenet.md)), so this C++ path still uses the YAML flow to build its model; "Moving from YAML pipelines" has no C++ replacement yet.
