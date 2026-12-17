---
title: "Model Compilation"
---
# Model Compilation

The Voyager SDK compiler quantizes your model to mixed-precision and compiles it for the Axelera
AIPU, producing an `.axm` file. This page covers two paths: through a supported third-party integration (e.g.,
Ultralytics, where compilation is handled for you) or directly via the compiler
API for any ONNX or PyTorch model.

## Two Compilers

The SDK has two compilers. Both write an `.axm` that `op.load()` reads, so the
pipeline around the model is the same whichever one built it.

| Compiler | Python package | Zoo backend | Use it for |
|---|---|---|---|
| Classic compiler | `axelera.compiler` | `axrelay` | ONNX and PyTorch models, one AIPU core per model copy |
| Graph compiler | `axelera.graph_compiler` | `axgraph` | PyTorch models quantized with torchao, and models sharded over several cores |

For production in this release, prefer the classic compiler (`axrelay`) for any model it
supports: it is qualified for performance and accuracy. The graph compiler (`axgraph`) is
where the SDK is heading, and it supports more models and operators. Use it today for a model
the classic compiler cannot build, or to shard one frame over several cores.

This page shows the classic compiler, which the Ultralytics exporter also uses. For
the graph compiler, see
[Quantizing for the axgraph Backend](../../user-guides/axgraph-quantization.md), and
[Multi-Core Sharding](multi-core-sharding.md) to split one frame across cores.

## Ultralytics Integration

If your model is trained with [Ultralytics](https://docs.ultralytics.com/), a single
call handles quantization and compilation:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.export(format="axelera")
# Output: yolo11n_axelera_model/yolo11n.axm
```

The output directory `yolo11n_axelera_model/` contains the `.axm` file ready for
`op.load()`.

To validate accuracy on the AIPU vs the original model, use `yolo val`:

```bash
yolo val model=yolo11n_axelera_model format=axelera
```

For full details, see the
[Ultralytics Axelera integration guide](https://docs.ultralytics.com/integrations/axelera/).

### What Happens Under the Hood

This shows what the Ultralytics integration does internally. It is useful if you're
curious how the exporter works, or if you want to build a similar integration
for another framework.

The Ultralytics exporter calls the same compiler API you can use directly:

```python
from axelera import compiler
from axelera.compiler import CompilerConfig
from axelera.compiler.config.model_specific import extract_ultralytics_metadata

# 1. Extract Ultralytics-specific metadata (task type, class names, keypoint shape, etc.)
#    Generic models: skip this step and omit model_metadata from CompilerConfig.
metadata = extract_ultralytics_metadata(model)

# 2. Configure the compiler
config = CompilerConfig(
    model_metadata=metadata,
    aipu_cores_used=1,
    output_axm_format=True,
    model_name=model_name,
)

# 3. Quantize and compile
qmodel = compiler.quantize(
    model="yolo11n.onnx",
    calibration_dataset=calibration_images(),
    config=config,
    transform_fn=transform_fn,
)
compiler.compile(model=qmodel, config=config, output_dir=export_path)
```

The exporter does two things your own code needs to handle manually:

1. **`model_metadata`**: Ultralytics-specific. The exporter extracts task type,
   class names, and keypoint shape and embeds them in the `.axm`; at runtime,
   `pipeline.optimized()` reads this to pick a native postamble kernel (see
   [Postambles](../../reference/pipeline-builder/postamble.md)). **For generic models, omit `model_metadata`** and
   wire up your own postprocessing pipeline instead.

2. **Auto-tuned CompilerConfig**: the exporter picks the right `resources_used`,
   `quantization_scheme`, `tiling_depth`, etc. for each model architecture. When you
   compile your own model, you set these yourself (sensible defaults work for most
   models).

## Generic Path: From ONNX or PyTorch

For models not trained with Ultralytics, use the compiler API directly.

> **Required settings for the Pipeline Builder:**
> `output_axm_format=True` must be set so the compiler produces an `.axm` file
> that `op.load()` can consume. With this compiler, set `aipu_cores_used=1`: the
> Pipeline Builder runs one copy of the model per core and spreads frames across
> them (see `core_allocation` in the
> [Pipeline Overview](../../reference/pipeline-builder/pipeline-overview.md#loading-options)).
> A model this compiler builds for several cores is a batch model, which the
> Pipeline Builder refuses. To run one frame on several cores at once, build the
> model with the graph compiler as described in
> [Multi-Core Sharding](multi-core-sharding.md).

### From an ONNX Model

```python
from pathlib import Path
from axelera import compiler
from axelera.compiler import CompilerConfig
from axelera.compiler.config import HardwareGeneration

config = CompilerConfig(
    model_name="my_detector",
    generation=HardwareGeneration.OMEGA,  # OMEGA (Metis) or EUROPA: the .axm runs only on this generation
    aipu_cores_used=1,
    resources_used=0.25,        # fraction of device memory to use: one core's share is 0.25 on Metis, 0.125 on Europa
    output_axm_format=True,     # required for op.load()
)

# Provide a calibration dataset: an iterator yielding numpy arrays
# matching the model's input shape and dtype (typically float32 NCHW)
def calibration_data():
    for path in Path("calibration_images/").glob("*.jpg"):
        img = preprocess(path)  # your preprocessing: resize, normalize, etc.
        yield img

qmodel = compiler.quantize(
    model="model.onnx",
    calibration_dataset=calibration_data(),
    config=config,
)

compiler.compile(
    model=qmodel,
    config=config,
    output_dir=Path("compiled_output/"),
)
```

For model-specific tuning (e.g., `quantization_scheme`, `tiling_depth`), see the
[Full Compiler Config Reference](../../reference/compiler/compiler-config-ref.md).

### From a PyTorch Model with DataLoader

```python
from pathlib import Path
from torch.utils.data import DataLoader
from axelera import compiler
from axelera.compiler import CompilerConfig
from axelera.compiler.config import HardwareGeneration

config = CompilerConfig(
    model_name="my_classifier",
    generation=HardwareGeneration.OMEGA,  # or EUROPA
    aipu_cores_used=1,
    resources_used=0.25,        # 0.125 on Europa
    output_axm_format=True,     # required for op.load()
)
loader = DataLoader(my_dataset, batch_size=1)

def extract_images(batch):
    images, labels = batch
    return images

qmodel = compiler.quantize(
    model=torch_model,
    calibration_dataset=loader,
    config=config,
    transform_fn=extract_images,
)

compiler.compile(
    model=qmodel,
    config=config,
    output_dir=Path("compiled_output/"),
)
```

## Finding Your .axm

After compilation, the `.axm` file is named after `model_name` in your
`CompilerConfig`. The `output_dir` you pass to `compiler.compile()` receives
intermediate build artifacts (manifests, quantized graphs, etc.), and the
`.axm` is written next to it, in its parent directory.

For example, with `model_name="my_detector"` and
`output_dir=Path("compiled_output/")`:

```
$ ls
compiled_output/  my_detector.axm
```

The Ultralytics exporter automatically organizes output into
`<model_name>_axelera_model/`. When using the API directly, you handle
file placement yourself.

Once you have the `.axm`, see the [Pipeline Overview](../../reference/pipeline-builder/pipeline-overview.md)
for how to build inference pipelines around it.

## If `op.load()` Refuses the `.axm`

When `op.load()` opens an `.axm`, it reads the model's execution plan: the
description of the model's inputs and outputs and of the steps the host runs before
and after the device (quantize, pad, layout changes, and the preamble and postamble
graphs). For a model from the classic compiler, `op.load()` builds that plan from the
archive's `manifest.json`, so there is nothing to set. The graph compiler writes the
plan into the archive as `execution_plan.json` when `emit_execution_plan=True`.
The graph compiler in this release turns it on by default, but set it explicitly, as
the examples in these guides do, so that your build does not depend on that default.

A graph compiler model built with `emit_execution_plan=False` (the setting for the
older `axelera.app` YAML pipelines, which read `manifest.json`) still loads, with
this warning:

```
'model.axm' predates execution_plan.json, so its boundary was recovered from manifest.json. Rebuild with the compiler's emit_execution_plan enabled.
```

A model whose archive carries no plan this runtime can read does not load:

```
RuntimeError: 'model.axm' carries no host boundary description that this runtime can read. Rebuild the model with the compiler's emit_execution_plan enabled.
```

In both cases the fix is the same: compile the model again with the graph compiler
and `emit_execution_plan=True`, as in the
[compile step of the axgraph guide](../../user-guides/axgraph-quantization.md#compile).

## Validate Before Deploying

After quantization, you can run the quantized model on CPU to check accuracy
before compiling for hardware:

```python
import torch

# Run a sample through the quantized model on CPU
sample = torch.randn(1, 3, 640, 640)
output = qmodel(sample)
# Compare output against the original model to verify quantization quality
```

## Next Steps

- [Pipeline Overview](../../reference/pipeline-builder/pipeline-overview.md): build pipelines around your `.axm`,
  with examples for detection, classification, pose, segmentation, and tracking
- [Compiler API Reference](../../reference/compiler/compiler-api.md): full API details for
  `compiler.quantize()` and `compiler.compile()`
- [Compiler Configuration Reference](../../reference/compiler/compiler-configs.md): all
  `CompilerConfig` options
