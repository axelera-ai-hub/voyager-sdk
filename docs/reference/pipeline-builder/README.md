---
title: Pipeline Builder
---

# Pipeline Builder

The Pipeline Builder is the Python API for building inference applications on Axelera AI devices. It loads a compiled model (`.axm`) and runs your whole application around it: you compose a pipeline from operators (decode, pre-process, run a model, decode its output, track, draw) and mix them with your own Python code. It needs only the `.axm`, whether it comes from a zoo recipe or from compiling your own model. The YAML pipeline flow is deprecated. [How the SDK fits together](../../README.md#how-the-sdk-fits-together) shows where the Pipeline Builder sits next to the compiler, the recipes and `axzoo`.

## Moving from YAML pipelines

For a zoo model, start from its recipe: a standalone Python file in [`model_recipes/`](../../../model_recipes/README.md), or one that `axzoo fork <model> --script` writes. The recipe compiles the model, runs it in a Pipeline Builder pipeline, and measures its accuracy through that pipeline. Copy its pipeline into your application and change it there; your application does not need `axzoo`. To compile your own model, see [Model Compilation](../../tutorials/pipeline-builder/model-compilation.md).

A zoo name can differ from the YAML network name (`yolov5s-v7-coco` is `yolov5s_coco`); `axzoo list` prints every zoo name. Some YAML models have no zoo config yet (for example the ConvNeXt classifiers), so they have no recipe. Compile such a model yourself as [Model Compilation](../../tutorials/pipeline-builder/model-compilation.md) describes, and take the pipeline from a recipe for the same task.

Batched builds are not available in the Pipeline Builder yet, so a model that the YAML flow runs as a batch-2 or batch-4 build runs slower here. Many classifiers and some detectors are built that way: their network YAML sets `max_compiler_cores` above 1.

| YAML flow | Pipeline Builder flow |
|---|---|
| `./deploy.py <network>` | `axzoo build <model>`, or `python <recipe>.py --build` |
| `./inference.py <network> <source>` | `axzoo run <model> <source>`, or `python <recipe>.py --run <source>` |
| `./inference.py <network> dataset` | `axzoo eval <model>`, or `python <recipe>.py --eval` |
| Custom weights in a network YAML | `axzoo fork <model>`, point the config at your weights, then `axzoo build ./<model>.py` |
| `pipeline:` section of a network YAML | Python operators, see [Pipeline Overview](pipeline-overview.md) |
| `InferenceStream` in your application | `pipeline.stream()`, see [Running Pipelines](running-pipelines.md) |

The `axzoo` commands are described in [axzoo](../tools/axzoo.md).

## Start here

Tutorials:

- [Quickstart](../../tutorials/pipeline-builder/quickstart.md): your first pipeline in under a minute
- [Model Compilation](../../tutorials/pipeline-builder/model-compilation.md): compile your model to `.axm` (Ultralytics, ONNX, or PyTorch)
- [Cascade Tutorial](../../tutorials/pipeline-builder/cascade-tutorial.md): run a second model on each detection of the first
- [Coordinate System Tutorial](../../tutorials/pipeline-builder/coordinate-system-tutorial.md): where a box's coordinates live, and how a cascade composes them
- [Profiling](../../tutorials/pipeline-builder/profiling.md): read a pipeline's per-operator report and find the bottleneck
- [Tracy Timeline](../../tutorials/pipeline-builder/tracy-timeline.md): record a pipeline with Tracy and see what streaming and `optimized()` change
- [Displaying Results](../../tutorials/pipeline-builder/display.md): draw results in a window, choose a renderer, show several streams
- [Tiling Large Frames](../../tutorials/pipeline-builder/tiling.md): find small objects in a large frame by running the pipeline over overlapping crops (`op.tiled`)
- [Multi-Core Sharding](../../tutorials/pipeline-builder/multi-core-sharding.md): experimental, run an axgraph model across several AI cores

Reference guides:

- [Pipeline Overview](pipeline-overview.md): full reference with examples for every task type
- [Running Pipelines](running-pipelines.md): choose devices, share cores between models, stream, batch, and run several streams at once
- [Pipeline Optimization](optimization.md): what `optimized()` can fuse, how to choose its kernels, and how to see what it did (`fusion_report()`)
- [Model Formats](model-formats.md): `.axm` and `.axe`, what each holds, when to use which, and the limits
- [Postamble](postamble.md): run the model's postamble with a built-in kernel in place of onnxruntime
- [Preamble](preamble.md): run your own kernel in place of the model's preamble graph, or set how that graph runs
- [Hardware Decode](hardware-decode.md): decode video on the GPU, choose the decoder, and confirm which path ran

## API reference

The [API reference](api/README.md) is generated from the source docstrings.

### Operators

- [Transforms](api/axelera.runtime.op.transforms.md): image preprocessing (resize, letterbox, normalize, color convert)
- [Frame geometry](api/axelera.runtime.op.geometry.md): what each operator declares it does to the frame's geometry (`FrameGeometry`, `FrameEffect`, `Fit`)
- [Image Preprocessing](api/axelera.runtime.op.img_preprocess.md): geometric correction (`op.perspective`, `op.barrel_correct`)
- [Postprocess](api/axelera.runtime.op.postprocess.md): decode raw model output, NMS, coordinate transform, filter, top-k, softmax
- [Results](api/axelera.runtime.op.results.md): convert arrays to typed objects (`op.ax_detection`, `op.ax_pose`, `op.ax_segmentation`, `op.ax_classification`, and more)
- [Inference](api/axelera.runtime.op.inference.md): model loading (`op.load`, `op.onnx_model`, `op.pt2_model`)
- [AXE packages](api/axelera.runtime.op.axe.md): load a saved `.axe` pipeline package (`op.load_axe`, `AxeOperator`, `IncompatibleAxeError`)
- [Tracker](api/axelera.runtime.op.tracker.md): multi-object tracking (ByteTrack, OC-SORT, SORT, TrackTrack)
- [Tiling](api/axelera.runtime.op.tiling.md): run a pipeline over a grid of crops (`op.tiled`, `op.tiles`)
- [Combinators](api/axelera.runtime.op.combinators.md): pipeline composition (`op.seq`, `op.par`, `op.for_each`, `op.pack`, `op.unpack`, `op.itemgetter`)

### Model and device settings

- [Postamble](api/axelera.runtime.postamble.md): name a kernel for the model's postamble, in place of the onnxruntime tail (see also the [Postamble guide](postamble.md))
- [Preamble](api/axelera.runtime.preamble.md): name a kernel for the model's preamble, or the onnxruntime settings of its graph (see also the [Preamble guide](preamble.md))
- [Postamble kernel](api/axelera.runtime.postamble_kernel.md): what a tail kernel is, and the fused kernels the optimizer builds from one with the operators after it (`PostambleKernel`, `FusedTailKernel`, `Absorbed`, `OutputSpec`)
- [Device config](api/axelera.runtime.device_config.md): board settings a model needs before it runs, such as the 110m MVM limiter

### Running and measuring pipelines

- [Sources](api/axelera.runtime.cv.source.md): video, camera and image input (`cv.create_source`)
- [Scheduler](api/axelera.runtime.scheduler.md): device selection and execution behind `pipeline.stream` and `pipeline.batch` (see also [Running Pipelines](running-pipelines.md))
- [Benchmark](api/axelera.runtime.bench.md): latency, throughput and device throughput (`bench.benchmark_pipeline`)
- [Profiler](api/axelera.runtime.profiler.md): per-operator and per-stage timing (`OperatorProfiler`, `ResourceMonitor`)

### Types

- [Types](api/axelera.runtime.op.types.md): BBox, DetectedObject, PoseObject, Keypoint, SegmentedObject, TrackedObject, Classification, and more
