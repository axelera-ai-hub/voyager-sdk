---
title: "Multi-Core Sharding"
---
# Multi-Core Sharding

> [!WARNING]
> **Experimental.** Multi-core sharding is experimental in this release, and only models
> built with the axgraph backend are supported.

## What sharding is

A Metis device has 4 AI cores and a Europa device has 8. A model compiled for one core runs
as one copy per core, each copy on its own frame. More cores give more frames per second,
but each frame takes as long as it does on one core.

A sharded model is compiled for N cores. The compiler splits the work of each frame across
the N cores, so the N cores run every frame together and one frame can finish sooner.

How much sooner depends on the model, and it can change from one SDK release to the next.
As a rough idea, a small CNN such as ResNet-18 gains little from more cores per frame, so 4
one-core copies give close to 4 times the frames per second of one 4-core copy. A large
vision transformer such as DINOv2 ViT-B/14 at 518 x 518 pixels can finish a frame several
times sooner on 4 cores, while 4 one-core copies can still give more frames per second in
total.

Measure your model compiled for one core and for N cores, on the SDK version you use, before
you choose. When frames per second matter more than the latency of one frame, a copy per core
usually serves you better. [Build and measure with the zoo](#build-and-measure-with-the-zoo)
shows how to build and time both.

## Compile a sharded model

Quantize the model as described in
[Quantizing for the axgraph Backend](../../user-guides/axgraph-quantization.md), then set
`num_cores` and `resources` on the compiler config. `resources` is the share of the
device's on-chip memory the model may use: `num_cores` times 0.25 on Metis, or times 0.125
on Europa. A larger value takes memory that belongs to the other cores. Keep
`enable_buffer_promotion=True`, or the model keeps its buffers in DDR and runs no faster on
more cores. Keep the batch size at 1.

This is the compile step of the zoo's ViT-S recipe
(`model_recipes/classification/vit_small_patch16_224_imagenet_axgraph_pt2.py`), built for
4 cores:

```python
import pathlib

from axelera.graph_compiler.api import compile_single_graph
from axelera.graph_compiler.config import CompilerConfig
from axelera.graph_compiler.types import DType, Pipeline, TensorType

compiler_config = CompilerConfig(
    output_dir=pathlib.Path('build/vit-small-4core'),
    pipeline=Pipeline.GENERIC,
    enable_fold_constant_ops=False,
    enable_datapath_fusion=True,
    enable_buffer_promotion=True,
    emit_alto_config=True,
    emit_execution_plan=True,
    graph_partition={'host_sidecar_format': 'onnx'},
    num_cores=4,
    resources=1.0,  # 4 of the 4 Metis cores
)
input_types = (TensorType(shape=(1, 3, 224, 224), dtype=DType.FLOAT32),)
axm_path = compile_single_graph(quantized, compiler_config, input_types)
```

Keep `emit_execution_plan=True` too: it writes the execution plan that `op.load` reads
(see [If `op.load()` Refuses the `.axm`](model-compilation.md#if-opload-refuses-the-axm)).

## Run it

Load the `.axm` with `op.load` in the pipeline you use for the one-core build. Nothing else
changes:

```python
from axelera.runtime import op

model = op.load(str(axm_path))
```

The Pipeline Builder reads the core count from the model and runs each copy on that many
adjacent cores. Two copies of a 2-core model fill a 4-core Metis device.

## Allocate cores

`core_allocation` on `op.load` counts cores. For a model compiled for N cores, an integer
must be a multiple of N (`core_allocation=4` for two copies of a 2-core model), and a
percentage is rounded down to a multiple of N, never below N. See `op.load` in the
[API reference](../../reference/pipeline-builder/api/axelera.runtime.op.inference.md).

## Build and measure with the zoo

A model in the zoo builds for N cores with `--num-cores`. The zoo sets `num_cores` and
`resources` on the compiler config for you, and writes the build into its own `c<N>/`
directory beside the one-core build, so neither replaces the other:

```bash
axzoo build dinov2_seg_vitb14_ade20k_linear --backend axgraph --num-cores 4
```

This writes `build/semantic_segmentation/c4/dinov2_seg_vitb14_ade20k_linear.axm`. Give
`axzoo report` the same width to measure that build:

```bash
axzoo report dinov2_seg_vitb14_ade20k_linear --backend axgraph --num-cores 4 --measure perf
```

The report reads the core count from the build and refuses a build compiled for another
width. Without `--num-cores`, both commands use the model's default build. `--num-cores`
takes 1 to 4 and applies to the axgraph backend only.

## Limitations

- A model built with the classic compiler for several cores is a batch model, and the
  Pipeline Builder refuses it.
- A sharded model does not run on a device that another process is also using.
- A sharded model and one-core models on the same device take turns: each change of model
  releases the cores, reconnects them at the other width and loads the model again.
- Tested on Metis.
