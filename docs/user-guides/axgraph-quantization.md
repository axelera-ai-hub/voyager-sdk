---
title: "Quantizing a model for the axgraph backend"
---
# Quantizing a model for the axgraph backend

The axgraph backend quantizes with the graph compiler's torchao quantizer,
`axelera.graph_compiler.quantize`. It plugs into torchao's PT2E flow, so you can
reach the compiler in two ways:

| | Calls | Use it when |
|---|---|---|
| Helper | `quantize_pt2e(model, example, calibration_inputs=calls)` | You want one call. The generated `axgraph` recipes use it. |
| Standard torchao calls | `prepare_pt2e(model, AxeleraQuantizer(config))`, your calibration loop, `convert_pt2e`, then `finalize` | You already run torchao PT2E for another target and want to switch the quantizer only. |

Both end in the same `compile_single_graph` call.

## Prerequisites

- The model as a `torch.nn.Module`, or a `.pt2` file from `torch.export.save`. ONNX
  sources are not supported on this backend.
- `torchao` and `axelera-graph-compiler` installed in the same environment.
- Calibration data as a list of argument tuples, one tuple per forward call, at the
  batch size the model is exported with. It is read twice, so pass a list, not a
  one-shot iterator.

## Calibration inputs

Each entry is the positional arguments of one forward call. For a classifier that
takes one image at batch 1:

```python
import torch

# preprocessed: CHW float tensors, already normalized for the model
calls = [(torch.as_tensor(image).unsqueeze(0),) for image in preprocessed]
example = calls[0]
```

A model loaded from a `.pt2` that was exported at batch 1 refuses any other batch
size (`Guard failed: x.size()[0] == 1`), so keep the calibration batch equal to the
export batch.

## Way 1: the helper

```python
import torch
from axelera.graph_compiler.quantize import AxeleraQuantizerConfig, quantize_pt2e

model = torch.export.load('resnet18.pt2').module()
quantized = quantize_pt2e(
    model,
    example,
    calibration_inputs=calls,
    config=AxeleraQuantizerConfig(),
)
```

`quantize_pt2e` exports the model, prepares it with `AxeleraQuantizer`, runs
`calls` through it, converts it, and finishes it. The finish step runs the
converted graph on `calls` again to fit the lookup tables that the chip uses for
GELU, softmax and layer norm, so it needs the calibration data a second time.

SmoothQuant is off unless you pass it:

```python
from axelera.graph_compiler.quantize import SmoothQuantConfig

quantized = quantize_pt2e(
    model,
    example,
    calibration_inputs=calls,
    config=AxeleraQuantizerConfig(),
    smoothquant=SmoothQuantConfig(alpha=0.5),
)
```

## Way 2: the standard torchao calls

```python
import torch
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from axelera.graph_compiler.quantize import AxeleraQuantizer, AxeleraQuantizerConfig, finalize

config = AxeleraQuantizerConfig()
model = torch.export.load('resnet18.pt2').module()
graph = torch.export.export(model, example, strict=False).module()

prepared = prepare_pt2e(graph, AxeleraQuantizer(config))
with torch.no_grad():
    for call in calls:
        prepared(*call)
converted = convert_pt2e(prepared)

quantized = finalize(converted, calls, config=config)
```

`prepare_pt2e`, the calibration loop and `convert_pt2e` are torchao's own calls;
only the quantizer is Axelera's. `finalize` is the step after `convert_pt2e`: it
replaces the operators the chip computes differently and fits the lookup tables
on the converted graph, which is why it takes the calibration inputs again. Pass
the same `config` you gave the quantizer.

This is not the helper's graph. The helper also runs the quantization algorithms
before the observers: SmoothQuant when you set it, and the equalizations
`AxeleraQuantizerConfig` turns on (`equalize_squared_reductions` is on by
default). With every algorithm off, the two graphs match, with one exception:
where a legalization rewrites a convolution that a batch norm follows,
`prepare_pt2e` folds that batch norm and the helper keeps it.

## Use your own quantization algorithm

Way 2 leaves the quantization steps in your code, so you can add your own
algorithm at three points. The helper runs only Axelera's steps and has no
plug-in point: use Way 2 for your own algorithm. The compiler accepts the result
as long as the graph keeps the int8 form `AxeleraQuantizer` annotated and goes
through `finalize`.

The example below adds a bias correction after `convert_pt2e`: layer by layer,
it moves each convolution and linear bias by the mean error of that layer's
quantized output against the calibrated float graph.

```python
import copy
import functools

import torch
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from axelera.graph_compiler.quantize import AxeleraQuantizer, AxeleraQuantizerConfig, finalize

LAYERS = {torch.ops.aten.conv2d.default, torch.ops.aten.linear.default}


def channel_means(graph, calls, names):
    """Mean output of each named node per channel, over the calibration calls."""
    sums = {}

    class Record(torch.fx.Interpreter):
        def run_node(self, node):
            out = super().run_node(node)
            if node.name in names:
                channel = 1 if node.target == torch.ops.aten.conv2d.default else out.dim() - 1
                dims = [d for d in range(out.dim()) if d != channel]
                sums[node.name] = sums.get(node.name, 0) + out.mean(dim=dims)
            return out

    with torch.no_grad():
        for call in calls:
            Record(graph).run(*call)
    return {name: total / len(calls) for name, total in sums.items()}


def bias_correction(converted, reference, calls):
    """Remove each conv/linear layer's mean quantization error through its bias."""
    layers = [
        n for n in converted.graph.nodes
        if n.target in LAYERS and len(n.args) > 2 and getattr(n.args[2], 'op', None) == 'get_attr'
    ]
    floating = channel_means(reference, calls, {n.name for n in layers})
    for node in layers:  # in graph order, re-measuring after each correction
        quantized = channel_means(converted, calls, {node.name})[node.name]
        *path, leaf = node.args[2].target.split('.')
        owner = functools.reduce(getattr, path, converted)
        bias = getattr(owner, leaf)
        new = (bias - (quantized - floating[node.name])).detach()
        if isinstance(bias, torch.nn.Parameter):
            new = torch.nn.Parameter(new, requires_grad=False)
        setattr(owner, leaf, new)  # a new tensor: the graph shares parameters with `model`
    return converted


config = AxeleraQuantizerConfig()
graph = torch.export.export(model, example, strict=False).module()
prepared = prepare_pt2e(graph, AxeleraQuantizer(config))
with torch.no_grad():
    for call in calls:
        prepared(*call)
reference = copy.deepcopy(prepared)  # the calibrated float graph
converted = bias_correction(convert_pt2e(prepared), reference, calls)
quantized = finalize(converted, calls, config=config)
```

Two details matter in code like this. Correct the layers one at a time in graph
order: correcting all of them from one measurement over-corrects, because each
layer's error already includes the error of the layers before it. And replace a
tensor rather than editing it in place: the exported graph shares its parameters
with `model`, so an in-place edit changes your float model too.

A runnable version that also compiles the model is
[`examples/axgraph_custom_quantization.py`](../../examples/axgraph_custom_quantization.py)
([walkthrough](../tutorials/examples/axgraph-custom-quantization.md)).

Your code can go at three points:

| Point | What your code may do | Examples |
|---|---|---|
| 1. Before `prepare_pt2e` | Any change to the float graph that keeps it a float model of the same function | SmoothQuant variants, cross-layer equalization, outlier migration |
| 2. Calibration | Choose the data and the loop; choose the range estimator through `activation_observer` (`minmax`, `percentile:P`, `mse`, `ema`) | Your own calibration set or sampling |
| 3. After `convert_pt2e` | Change weight and bias values, and the scale and zero point of existing quantize/dequantize nodes; do not add or remove those nodes | Bias correction, AdaRound-style weight rounding |

`finalize` then fits the lookup tables on your converted graph, so the tables
see the values your algorithm produces.

Third-party PT2E tools that accept any torchao `Quantizer` can drive
`AxeleraQuantizer` the same way. Check the result compiles: a tool that builds
its own quantization setup from the annotations can leave an operator in float
that the chip needs in int8, such as the attention probabilities of a
transformer.

What does not work is replacing `AxeleraQuantizer` with another `Quantizer`:
the compiler lowers the int8 form this quantizer annotates (int8 inputs and
weights, a float32 result, the bias added after the dequantize), and `finalize`
fits lookup tables at the sites it marks.

## Quantization-aware training

torchao's PT2E QAT flow works with `AxeleraQuantizer` too: prepare the graph with
fake-quantizers, fine-tune it, convert it, and `finalize` it as in Way 2.

```python
import copy

import torch
from torchao.quantization.pt2e import move_exported_model_to_eval
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_qat_pt2e

from axelera.graph_compiler.quantize import AxeleraQuantizer, AxeleraQuantizerConfig, finalize

config = AxeleraQuantizerConfig()
graph = torch.export.export(model, example, strict=False).module()
prepared = prepare_qat_pt2e(graph, AxeleraQuantizer(config, is_qat=True))
move_exported_model_to_eval(prepared)  # batch norm frozen; fake-quantizers stay active
with torch.no_grad():
    for call in calls:  # calibrate first, so training starts from ranges seen on real data
        prepared(*call)

teacher = copy.deepcopy(model).eval()
optimizer = torch.optim.Adam([p for p in prepared.parameters() if p.requires_grad], lr=1e-5)
for step in range(200):
    (x,) = calls[step % len(calls)]
    with torch.no_grad():
        target = teacher(x)
    loss = torch.nn.functional.mse_loss(prepared(x), target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

quantized = finalize(convert_pt2e(prepared), calls, config=config)
```

Three things to get right:

- Pass `is_qat=True` to `AxeleraQuantizer`. `prepare_qat_pt2e` does not tell the
  quantizer it is training; without the flag it inserts no fake-quantizers,
  and the fine-tuning never sees int8 rounding.
- Run the calibration inputs through the prepared model before training, and
  before `convert_pt2e` in any case: a fake-quantizer that saw no data converts
  to meaningless scales.
- Keep batch norm in eval mode for a short fine-tune at small batches, as above:
  its running statistics drift otherwise. Train it only with batches large
  enough for stable statistics.

Some layers are rewritten for the device before the fake-quantizers go in, for
example a transposed convolution becomes several convolutions. The weights of a
rewritten layer are not trained, and `prepare_qat_pt2e` warns with their names.

Training can run on a GPU: move the prepared model there with
`prepared.to('cuda')` (and each batch with it), then back with
`prepared.to('cpu')` before `convert_pt2e`. `convert_pt2e` and `finalize` run on
the CPU.

The example fine-tunes against the float model's outputs, so it needs no labels;
your own loss and labeled data work the same way. A runnable version is
[`examples/axgraph_qat.py`](../../examples/axgraph_qat.py)
([walkthrough](../tutorials/examples/axgraph-qat.md)).

## Compile

```python
import pathlib

from axelera.graph_compiler.api import compile_single_graph
from axelera.graph_compiler.config import CompilerConfig
from axelera.graph_compiler.types import DType, Pipeline, TensorType

compiler_config = CompilerConfig(
    output_dir=pathlib.Path('build/resnet18'),
    pipeline=Pipeline.GENERIC,
    emit_execution_plan=True,
    resources=0.25,
)
input_types = (TensorType(shape=(1, 3, 224, 224), dtype=DType.FLOAT32),)
axm_path = compile_single_graph(quantized, compiler_config, input_types)
```

`compile_single_graph` takes no calibration data. Give it a graph from the
helper or from `finalize`.

`emit_execution_plan=True` writes the execution plan into the `.axm`: the
description of the model's inputs, outputs and host-side steps that pipeline
builder reads when it loads the model. Such an `.axm` is for Pipeline Builder;
leave the setting off for a model you deploy with `axelera.app`.

`resources=0.25` compiles the model for the L2 memory of one AI core, which is
what Pipeline Builder gives a model it loads: one core, and a quarter of the
chip's L2 on Metis. At the default of 1.0 the compiler moves weights and
activations into the whole chip's L2, and loading the model then fails with
`failed to allocate pool 'l2_constant' in the L2 arena`.

Another model may need more settings. The zoo config of a model that builds on
axgraph names each one it sets, with the failure it avoids.

## Run it with Pipeline Builder

Load the `.axm` with `op.load` inside a pipeline, the same way as any other
compiled model. The preprocess must be the one the calibration inputs went
through. For torchvision's ResNet-18 `IMAGENET1K_V1` weights, whose
`weights.transforms()` resizes to 256, crops 224 and normalizes with the
ImageNet mean and standard deviation:

```python
from axelera.runtime import op

pipeline = op.seq(
    op.color_convert(dst='RGB'),
    op.resize(size=256, interpolation=op.InterpolationMode.pillow_bilinear),
    op.center_crop(size=(224, 224)),
    op.to_tensor(),
    op.normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    op.load(str(axm_path)),
    op.softmax(),
    op.top_k(k=5),
    op.unpack(),
    op.ax_classification(class_id_type=op.ImagenetClasses),
)
classifications = pipeline(image)
```

See the [pipeline overview](../reference/pipeline-builder/pipeline-overview.md)
for how to feed images and video. A zoo recipe generated for the axgraph backend
builds exactly this pipeline from its config.

## Save the quantized model and compile later

A quantized graph saves and loads with `torch.export`. The reloaded graph needs
no calibration data and compiles to the same result:

```python
torch.export.save(torch.export.export(quantized, example, strict=False), 'resnet18.quantized.pt2')

import axelera.graph_compiler.quantize  # registers the ops the saved graph uses

quantized = torch.export.load('resnet18.quantized.pt2').module()
```

Import `axelera.graph_compiler.quantize` before `torch.export.load` in a new
process: the saved graph is made of torchao's quantize/dequantize ops and Axelera
ops, which that import registers.

`axzoo build --mode quantize` writes this file (`<output>.quantized.pt2`, where
`<output>` is the build's `.axm` path without its suffix), and
`axzoo build --mode compile` or `--quantized-model PATH` reads it back.

Check the quantized graph's accuracy on the host on the CPU. Its results on a GPU
can differ from the CPU's on some inputs, and the CPU is the reference.

## Recipe settings

In a zoo config, `BackendVariant(quantizer_overrides=...)` sets the quantizer for
the generated recipe. Every key is an `AxeleraQuantizerConfig` field, except
`smoothquant`, which takes the `SmoothQuantConfig` fields as a dict, and
`fused_patterns`, which goes to `quantize_pt2e(fused_patterns=...)` (`True`,
`False`, or a non-empty list of pattern keys). A key is the dotted module path the
pattern is registered under, such as `layers.block.NestedTensorBlock`, not the bare
class name; `axelera.axol.patterns.registered()` lists them:

```python
BackendVariant(
    compiler_config='vit_axgraph.toml',
    quantizer_overrides={'smoothquant': {'alpha': 0.5}},
)
```
