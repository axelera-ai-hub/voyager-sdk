---
title: Pipeline Builder API
---
# Pipeline Builder API

The Pipeline Builder API is the Pythonic interface for building ML inference pipelines on Axelera AI devices. It builds a pipeline from composable Python operators, in place of a YAML pipeline configuration.

The pages below are generated from the source docstrings.

**Note:**

The `Operator` classes each have a snake_case alias. e.g.:
- `op.Seq` can also be used as `op.seq`
- `op.CenterCrop` can also be used as `op.center_crop`
- etc.

## Getting started

- [Quickstart](../../../tutorials/pipeline-builder/quickstart.md): overview and quick start
- [Model Compilation](../../../tutorials/pipeline-builder/model-compilation.md): compile your model to `.axm`
- [Model Formats](../model-formats.md): `.axm` and `.axe`, what each holds and when to use which
- [Pipeline Overview](../pipeline-overview.md): build pipelines with full examples for every task type
- [Running Pipelines](../running-pipelines.md): choose devices, share cores between models, stream, batch, and run several streams at once
- [Pipeline Optimization](../optimization.md): what `optimized()` can fuse, how to choose its kernels, and how to see what it did (`fusion_report()`)
- [Cascade Tutorial](../../../tutorials/pipeline-builder/cascade-tutorial.md): run a second model on each detection of the first
- [Coordinate System Tutorial](../../../tutorials/pipeline-builder/coordinate-system-tutorial.md): where a box's coordinates live, and how a cascade composes them
- [Tiling Large Frames](../../../tutorials/pipeline-builder/tiling.md): find small objects in a large frame by running the pipeline over overlapping crops (`op.tiled`)
- [Displaying Results](../../../tutorials/pipeline-builder/display.md): draw results in a window, choose a renderer, show several streams
- [Multi-Core Sharding](../../../tutorials/pipeline-builder/multi-core-sharding.md): experimental, run an axgraph model across several AI cores

## Operator Reference

- [op](axelera.runtime.op.md): the `op` namespace helpers (`op.operator`, `op.frame_context`, `op.load_classes`, the class enums, `InterpolationMode`, `TensorLayout`)
- [Transforms](axelera.runtime.op.transforms.md): image preprocessing (resize, letterbox, normalize, color convert)
- [Frame geometry](axelera.runtime.op.geometry.md): what each operator declares it does to the frame's geometry (`FrameGeometry`, `FrameEffect`, `Fit`)
- [Image Preprocessing](axelera.runtime.op.img_preprocess.md): geometric correction (`op.perspective`, `op.barrel_correct`)
- [Postprocess](axelera.runtime.op.postprocess.md): decode raw model output, NMS, coordinate transform, filter, top-k, softmax
- [Results](axelera.runtime.op.results.md): convert arrays to typed objects (DetectedObject, PoseObject, etc.)
- [Inference](axelera.runtime.op.inference.md): model loading (`op.load`, `op.onnx_model`, `op.pt2_model`)
- [AXE packages](axelera.runtime.op.axe.md): load a saved `.axe` pipeline package (`op.load_axe`, `AxeOperator`, `IncompatibleAxeError`)
- [Tracker](axelera.runtime.op.tracker.md): multi-object tracking (ByteTrack, OC-SORT, SORT, TrackTrack)
- [Tiling](axelera.runtime.op.tiling.md): run a pipeline over a grid of crops (`op.tiled`, `op.tiles`)
- [Combinators](axelera.runtime.op.combinators.md): pipeline composition (`op.seq`, `op.par`, `op.for_each`, `op.pack`, `op.unpack`, `op.itemgetter`, `op.inference_rate`, `op.observer`)
- [Optimizer](axelera.runtime.op.optimizer.md): the policies `.optimized()` takes (`policies`, `optimize_policy`, `optimization_disabled`; see also [Pipeline Optimization](../optimization.md))
- [Fusion report](axelera.runtime.op.fusion.report.md): what `.optimized()` did, as a value (`fusion_report`, `FusionReport`, `Fusion`, `Kept`)

## Model and Device Settings

- [Postamble](axelera.runtime.postamble.md): name a kernel for the model's postamble, in place of the onnxruntime tail (see also the [Postamble guide](../postamble.md))
- [Postamble kernel](axelera.runtime.postamble_kernel.md): what a tail kernel is, and the fused kernels the optimizer builds from one with the operators after it (`PostambleKernel`, `FusedTailKernel`, `Absorbed`, `OutputSpec`)
- [Preamble](axelera.runtime.preamble.md): name a kernel for the model's preamble, or the onnxruntime settings of its graph (see also the [Preamble guide](../preamble.md))
- [Preamble kernel](axelera.runtime.preamble_kernel.md): what a preamble kernel is (`PreambleKernel`)
- [Device config](axelera.runtime.device_config.md): board settings a model needs before it runs, such as the 110m MVM limiter

## Running Pipelines

- [Sources](axelera.runtime.cv.source.md): video, camera and image input (`cv.create_source`, `VideoSource`, `Image`)
- [Scheduler](axelera.runtime.scheduler.md): device selection and execution behind `pipeline.stream` and `pipeline.batch` (see also [Running Pipelines](../running-pipelines.md))
- [Hardware Decode](../hardware-decode.md): decode video on the GPU, choose the decoder, and confirm which path ran
- [Display](axelera.runtime.display.md): show results in a window (`App`, `Window`, `capabilities`; see also [Displaying Results](../../../tutorials/pipeline-builder/display.md))

## Measuring

- [Benchmark](axelera.runtime.bench.md): latency, throughput and device throughput (`bench.benchmark_pipeline`, behind a recipe's `--benchmark`)
- [Profiler](axelera.runtime.profiler.md): per-operator and per-stage timing behind that report (`OperatorProfiler`, `ResourceMonitor`)
- [Profiling](../../../tutorials/pipeline-builder/profiling.md): how to read the report those fields produce
- [Tracy Timeline](../../../tutorials/pipeline-builder/tracy-timeline.md): record a pipeline with Tracy and see what streaming and `optimized()` change

## Type Reference

- [Types](axelera.runtime.op.types.md): data types such as BBox, DetectedObject, PoseObject, Keypoint, SegmentedObject, TrackedObject, Classification
