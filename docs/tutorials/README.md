---
title: "Tutorials"
---
# Tutorials

In-depth guides for advanced SDK workflows.

Start with the Pipeline Builder tutorials, step 1 to step 6: they build an application the recommended way, from a Model Zoo recipe or your own compiled model. Tutorials marked \[deprecated\] use the YAML pipeline flow (`deploy.py`, `inference.py`, YAML network files and `InferenceStream`). [Moving from YAML pipelines](../reference/pipeline-builder/README.md#moving-from-yaml-pipelines) gives the replacement for each step.

| Tutorial | What you'll do |
|----------|---------------|
| **Pipeline Builder, step 1** [Pipeline Builder Quickstart](pipeline-builder/quickstart.md) | Compile a YOLO model and run your first Python pipeline on an Axelera AI device. |
| **Pipeline Builder, step 2** [Model Compilation](pipeline-builder/model-compilation.md) | Compile an Ultralytics, ONNX or PyTorch model to an `.axm` for the Pipeline Builder. |
| **Pipeline Builder, step 3** [Cascade Tutorial](pipeline-builder/cascade-tutorial.md) | Run a second model on each detection of the first, then trim, track and nest cascades. |
| **Pipeline Builder, step 4** [Coordinate System Tutorial](pipeline-builder/coordinate-system-tutorial.md) | Map boxes, keypoints and rotated boxes from any cascade level back to the original frame. |
| **Pipeline Builder, step 5** [Profiling](pipeline-builder/profiling.md) | Read a pipeline's per-operator report and find what limits throughput. |
| **Pipeline Builder, step 6** [Tracy Timeline](pipeline-builder/tracy-timeline.md) | Record a pipeline with Tracy and see on a timeline what streaming and `optimized()` change. |
| **Pipeline Builder** [Displaying Results](pipeline-builder/display.md) | Draw a pipeline's results in a window, choose a renderer, show several streams, and show each frame before its results. |
| **Pipeline Builder** [Tiling Large Frames](pipeline-builder/tiling.md) | Find small objects in a large frame by running the pipeline over overlapping crops. |
| **Pipeline Builder** [Multi-Core Sharding](pipeline-builder/multi-core-sharding.md) | Experimental: run an axgraph model compiled for several AI cores. |
| [Video Sources](video-sources.md) | Connect USB cameras, RTSP streams, and video files as pipeline inputs. |
| **axelera.runtime, step 1** [Quick Start: Integrating Axelera Inference](axruntime-python/axruntime-python-quickstart.md) | Build a Python application that uses the low-level `axelera.runtime` API to read inference results frame by frame. |
| **axelera.runtime, step 2** [Basic Usage Tutorial: axelera.runtime Low-Level API](axruntime-python/basic-usage-tutorial.md) | Understand Context, Model, Connection and ModelInstance, worker threads, and the padding and quantization the low-level API leaves to you. |
| **axelera.runtime, step 3** [Double Buffering for Performance (Advanced)](axruntime-python/double-buffering.md) | Overlap data transfer with inference for higher throughput, and track the results it delays. |
| **axelera.runtime, step 4** [Cascaded Inference Pipelines](axruntime-python/cascaded-pipelines.md) | Run two models in sequence on the low-level API, splitting the AI cores between them and rescaling the second stage's coordinates. |
| **axelera.runtime, step 5** [Multiple Device Support](axruntime-python/multiple-devices.md) | Spread connections across several Axelera AI devices from one Context. |
| **axelera.runtime, step 6** [Post-Processing with ONNX Postamble Graphs](axruntime-python/postamble-processing.md) | Run the post-processing graph the compiler split off your model, with ONNX Runtime or by hand. |
| [Run Inference in Python (High Level API)](run-inference-in-python.md) | Build a Python application that reads inference results frame by frame using a high performance gstreamer optimized pipeline. \[deprecated\] |
| [Measure Accuracy](measure-accuracy.md) | Run a model against a validation dataset and get mAP or top-1 accuracy scores. \[deprecated\] |
| [Deploy Custom Weights](custom-weights.md) | Use your own trained weights with a Model Zoo architecture, through a YAML pipeline and `deploy.py`. \[deprecated\] |
| [Cascaded Pipelines](cascaded-pipelines.md) | Chain two models together: run a classifier on regions detected by a detector, through a YAML pipeline. For the Pipeline Builder Python API, see the [Cascade Tutorial](pipeline-builder/cascade-tutorial.md). \[deprecated\] |
| [Custom Model Architecture](custom-model.md) | Deploy a completely new model architecture with a custom decoder and dataset adapter. \[deprecated\] |
| [Profile a Pipeline with Tracy](tracy-profiling.md) | Build the GStreamer operators and the Pipeline Builder runtime with Tracy, capture a run, and read each stage's time per frame and per thread. |
| **AxScript, step 1** [Compile and Run an AxScript Model](axscript/quickstart.md) | Build one of the AxScript cards this SDK ships, run it on an Axelera AI device, and read what it prints, before changing anything. |
| **AxScript, step 2** [Serve an AxScript LLM through Hugging Face, or Your Own Front End](axscript/llm-huggingface.md) | Load a built text or vision-language artifact with the Auto classes and your own sampling parameters, or drive the same engine from a front end of your own. |
| **AxScript, step 3** [Build an AxScript Model from Your Own Weights](axscript/custom-weights.md) | Point a vision, text or vision-language card at your fine-tune, your output head, and your calibration data. |
| [Custom Vulkan Rendering](custom-vulkan-rendering.md) | Put your own content in the Vulkan renderer's frame: drawables, layers, your own graphics pipelines, and the Vulkan device features they need. |
| [Driving the Vulkan Renderer](driving-the-vulkan-renderer.md) | Drive the Vulkan renderer from a render loop you own: your window, your threads and your layout, with frames uploaded from a thread of your own. |

The Pipeline Builder reference (pipeline overview, running pipelines, optimization, model formats, postambles, hardware decode, API) is at [Pipeline Builder](../reference/pipeline-builder/README.md).
