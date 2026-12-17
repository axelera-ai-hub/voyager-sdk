---
title: "Preambles: running a model's front natively"
---
# Preambles: running a model's front natively

When you compile a model, the compiler can leave host work in front of the network in
two forms:

- the **input program**: steps from a closed set (permute, quantize, pad, reshape,
  im2col) that `op.load` runs on every input. The optimizer can fold these with the
  preprocessing you write, for example into the resize kernel.
- the **preamble**: anything else, such as a patch embedding with its own weights,
  left as a small graph inside the `.axm`. `op.load` runs it on onnxruntime (or
  PyTorch, for a `.pt2` graph), then the input program.

The preamble is the mirror of the [postamble](postamble.md) after the network, and it is
part of the model, not the preprocessing you write. [Model Formats](model-formats.md)
explains the difference. A `Preamble`, passed to `op.load`, tells it how to run the
preamble:

| you pass | what runs in front of the network |
|---|---|
| nothing | the graph, then the input program |
| `Preamble()` | the same, stated: no automatic choice of a kernel replaces the graph |
| `Preamble(session_options={...})` | the graph on an onnxruntime session with these options, then the input program |
| `Preamble(kernel=K, **kwargs)` | your kernel `K` in the graph's place, then the input program |
| `Preamble(fused_kernel=K, **kwargs)` | your kernel `K` in place of the graph **and** the input program |

The class reference is [`axelera.runtime.preamble`](api/axelera.runtime.preamble.md), and
the `using_preamble` argument is documented on [`op.load`](api/axelera.runtime.op.inference.md).
There is no built-in preamble kernel in this release: you name a kernel of your own as a
class or a `"module:ClassName"` string.

## Replace the graph with your kernel

A kernel is a class. `op.load` builds it once and calls it on every frame:

```python
# my_kernels.py
import numpy as np
from axelera.runtime import op
from axelera.runtime2.preamble_kernel import PreambleKernel


class PatchEmbed(PreambleKernel, op.Operator):
    """Patch embedding, CLS token and position embedding, as the preamble graph computes them."""

    preamble_slot = 'kernel'

    def __init__(self, boundary_infos, model_width, model_height, *, weights, patch=14):
        (self.out,) = boundary_infos  # float32, shape (1, 1 + tokens, dim)
        with np.load(weights) as w:
            self.conv_w, self.bias, self.cls, self.pos = w['conv_w'], w['conv_b'], w['cls'], w['pos']
        dim = self.bias.shape[0]
        self.proj = self.conv_w.reshape(dim, -1).T  # (C*p*p, dim)
        self.patch = patch
        super().__init__()

    def __call__(self, image):  # (1, 3, H, W) float32, what the caller passed op.load
        n, c, h, w = image.shape
        p = self.patch
        rows = image.reshape(n, c, h // p, p, w // p, p).transpose(0, 2, 4, 1, 3, 5)
        tokens = rows.reshape(n, -1, c * p * p) @ self.proj + self.bias
        cls = np.broadcast_to(self.cls, (n, 1, tokens.shape[-1]))
        return np.concatenate([cls, tokens], axis=1) + self.pos
```

```python
from axelera.runtime import Preamble, op

model = op.load(
    'dinov2_seg_vits14_ade20k_linear.axm',
    using_preamble=Preamble(kernel='my_kernels:PatchEmbed', weights='patch_embed.npz'),
)
```

The contract:

- **Built** as `K(boundary_infos, model_width, model_height, **kwargs)`.
  `boundary_infos` holds one `TensorInfo` per tensor the input program takes, in the
  program's order. For `kernel=` each states what the graph returned: its shape, float32
  where the program quantizes, no padding. `model_width` and `model_height` are the image
  size in front of the preamble, read off the graph's own first input, by the same rule
  whether `op.load` runs the graph or your kernel stands in for it (it reads an `.onnx` or
  `.pt2` file without opening it): a 4-D input gives its height and width; an input that
  is not 4-D is no image, and they are the input boundary's own size; a 4-D input whose
  height or width is symbolic or unknown is refused, naming the graph and its shape.
  `**kwargs` are the parameters you gave the `Preamble`.
- **Called** with exactly what the caller handed `op.load`: one array per model input,
  in the source model's order. A stereo model is `def __call__(self, left, right)`.
- **Returns** one array for a one-tensor boundary, else a tuple in the boundary's order.
  `op.load` then runs the input program on it, as it would after the graph.

`op.load` checks, on every call, the number of inputs given, the number of values your
kernel returned, and the exact shape of each (no missing batch axis is filled in) and its
dtype; a wrong one is refused naming the tensor, because the device would read it as other
bytes. For the same reason a `fused_kernel=` must return each array C-contiguous and in
native byte order: a strided view (a transpose at the end of the kernel, say) is refused
naming the kernel, and `np.ascontiguousarray` on the result is the fix. The dtype is the one stated, except where the program quantizes: there any float
(float16, float32, float64) is taken and cast to float32 before the program, so the program
and its fold by `.optimized()` round the same values. Your kernel's argument count is never read from its signature.

`op.load` never opens the graph your kernel replaces: it builds no onnxruntime session for
it and loads no torch program, so a graph this host cannot run, or one whose output count
differs from the boundary's, still loads under a kernel.

`kernel=` is refused for a model with no preamble graph: run that step before `op.load`
instead, where the optimizer can still fold it with your preprocessing.

Mixing in `PreambleKernel` and declaring `preamble_slot` is optional. A plain class with
the same constructor and `__call__` works; the slot lets `op.load` refuse the class in the
wrong slot, and the mixin with `op.Operator` is what lets a kernel name fused kernels
([below](#fold-your-preprocessing-into-the-kernel)).

## Where a kernel gets the graph's weights

A kernel that replaces a graph computes what the graph computes, so it needs the graph's
constants: for `PatchEmbed`, the patch convolution's weight and bias, the CLS token and
the position table. They are in the `.axm`. `op.region_graph(file, 'preamble')` returns
the graph the model's execution plan runs in that region, as a `RegionGraph` with the
archive `member`, its `format` (`'onnx'` or `'pt2'`), its bytes in `data`, and the model
input names it `reads` and output names it `writes`. It reads the archive without opening
the graph or loading the model: it builds no onnxruntime session and does not import
torch. You name a region by its role, `'preamble'` or `'postamble'`, or by a model input
name (the preamble that reads it) or output name (the postamble that writes it), as the
plan names the model's inputs and outputs; `reads` and `writes` show the names a result
answers to. A model with two preamble graphs, one per input, is read one input name at a
time. A model with no such graph is refused, and the message lists the roles and names it
has. The plan's own entry names (`'preamble_0'`) are counters the compiler chose; they are
refused, and the refusal names the model names to give instead.

Read the constants once, pick them by the part they play in the graph rather than by
name (the names are the compiler's), and save them where your kernel reads them:

```python
# save_weights.py
import numpy as np
import onnx
from axelera.runtime import op
from onnx import numpy_helper

graph = op.region_graph('dinov2_seg_vits14_ade20k_linear.axm', 'preamble')
print(graph)  # RegionGraph(member='host_pre.onnx', format='onnx', reads=('input_0',), ...)
model = onnx.load_from_string(graph.data)
constants = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
computed = {o for n in model.graph.node for o in n.output}


def inputs(op_type, keep):
    """The inputs of every op_type node that keep() accepts."""
    return [i for n in model.graph.node if n.op_type == op_type for i in n.input if keep(i)]


convs = [n for n in model.graph.node if n.op_type == 'Conv']
if len(convs) != 1:
    raise ValueError(f'expected one patch convolution, found {len(convs)}')
(conv,) = convs
weight = constants[conv.input[1]]
has_bias = len(conv.input) > 2 and conv.input[2]
bias = constants[conv.input[2]] if has_bias else np.zeros(weight.shape[0], weight.dtype)
(cls,) = inputs('Concat', lambda i: i in constants)  # the CLS token put before the patches
(pos,) = inputs('Add', lambda i: i not in computed)  # the position table added to every token
weights = {'conv_w': weight, 'conv_b': bias, 'cls': constants[cls], 'pos': constants[pos]}
np.savez('patch_embed.npz', **weights)
print({k: v.shape for k, v in weights.items()})
```

On the DINOv2-S segmentation model this prints:

```text
RegionGraph(member='host_pre.onnx', format='onnx', reads=('input_0',), writes=())
{'conv_w': (384, 3, 14, 14), 'conv_b': (384,), 'cls': (1, 1, 384), 'pos': (1, 1370, 384)}
```

Each pick is an unpacking that fails unless exactly one input plays the part, so a graph
of another shape is refused rather than read wrong. Measured on the six DINOv2
depth and segmentation models with eight random images of values in [-2.2, 2.6] (the range
after ImageNet normalization), `PatchEmbed` built with these weights differed from
`host_pre.onnx` by at most 1.3e-6, because the two sum the products in another order.

For a `.pt2` graph (`graph.format == 'pt2'`), load the program with torch and map each
input the graph's nodes read to its value. A parameter or a persistent buffer is kept in
`program.state_dict`; a buffer registered with `persistent=False` and a plain tensor
attribute, which torch lifts to a constant, are kept in `program.constants`:

```python
# pt2_constants.py
import io

import torch

program = torch.export.load(io.BytesIO(graph.data))
signature = program.graph_signature
keys = {
    **signature.inputs_to_parameters,
    **signature.inputs_to_buffers,
    **signature.inputs_to_lifted_tensor_constants,
}
stored = {**program.state_dict, **program.constants}
constants = {placeholder: stored[key] for placeholder, key in keys.items()}
```

`constants` is keyed by the placeholder names that `program.graph.nodes` read, so you pick
by role from the nodes as for an `.onnx` graph.

Then hand the file to the kernel as a parameter, as an absolute path:

```python
from pathlib import Path

from axelera.runtime import Preamble

pre = Preamble(kernel='my_kernels:PatchEmbed', weights=str(Path('patch_embed.npz').resolve()))
```

A package records a file parameter's path as given, and a relative path resolves against
the working directory of whoever loads it, so an absolute path keeps a package loading
from any directory on this machine; give a path that exists where the package loads. A
kernel parameter can be any value a package can state (a path, a number, a string, a
tuple, an enum, a dtype), but not an array: a generated recipe shows the `Preamble` as a
literal, which numpy shortens for an array, so `Preamble(...)` refuses a numpy array, at
any depth, naming the parameter. Save the array to a file, as above, and pass its path.
`op.load` refuses a kernel whose required parameters the `Preamble` does not
give, or that is given one it does not take, naming each one.

## Write the device input yourself: `fused_kernel=`

A `fused_kernel=` replaces the graph and the input program. It is handed the device
tensors in `boundary_infos`: the device shape and dtype, the `pad` step's pairs, the
`quantize` step's scale and zero point (arrays when the model quantizes per channel), and
`program`, the tensor's whole program as `ProgramStep(kind, params)` values (permute axes,
reshape target, im2col patch size, quantize, pad), so the kernel reads every value it
writes instead of assuming it. It returns the device input itself: quantized, padded and in
device layout. It states the program it writes, which `op.load` compares with the
model's:

```python
class SpaceToDepthQuant(PreambleKernel, op.Operator):
    writes_program = ('permute', 'quantize', 'pad')  # must equal the model's, per tensor

    def __init__(self, boundary_infos, model_width, model_height):
        (self.dev,) = boundary_infos
        if np.ndim(self.dev.scale):
            raise ValueError('SpaceToDepthQuant takes a per-tensor quantization only')
        super().__init__()

    def __call__(self, image):  # (1, 3, 640, 640) float32
        x = space_to_depth(image, 2).transpose(0, 2, 3, 1)  # (1, 320, 320, 12)
        s, zp = self.dev.scale, self.dev.zero_point
        out = np.full(self.dev.shape, zp, dtype=np.int8)  # the pad fill is the zero point
        out[..., :12] = np.clip(np.rint(x / s + zp), -128, 127)
        return out
```

`writes_program` is one program for every input tensor, where a tensor that states no pad
may leave it out, or, for a model whose inputs have different programs, one tuple per
input tensor in the boundary's order:
`writes_program = (('quantize', 'pad'), ('pad',))`. `writes_program = ()` is the empty
program: the kernel writes no step, for a model whose input program has none. `op.load` refuses a fused kernel that
states no `writes_program` or another program than the model's, and a model whose pad
fill differs from its quantize zero point (use `kernel=` with such a model). Each value
returned must have the device shape and dtype exactly.

A `fused_kernel=` on a model with no preamble graph takes the input program from the
optimizer: the to-tensor, normalize and quantize steps before `op.load` can no longer fold
into the resize kernel, nor, for a patch (`im2col`) program, into `PixelTableIm2col`.
`.optimized()` reports that in its declines, naming your kernel.

## Fold your preprocessing into the kernel

The steps you write directly before `op.load` compute what your kernel reads. When one
pass can do their work and the kernel's together, write that pass as a class of its own,
a **fused head kernel**, and name it from your preamble kernel. `.optimized()` builds it
where the pipeline holds the run it declares, and leaves the pipeline as written
everywhere else. For `PatchEmbed` above, the caller's `Normalize` folds into the patch
weights: `(x - mean) / std @ W + b` is `x @ (W / std) + (b - (mean / std) @ W)`, so the
full-size normalized image is never built.

```python
from axelera.runtime2.op.transforms import Normalize
from axelera.runtime2.preamble_kernel import FusedHeadKernel


class PatchEmbed(PreambleKernel, op.Operator):
    ...  # as above

    def fused_kernels(self):
        return (NormalizedPatchEmbed,)


class NormalizedPatchEmbed(FusedHeadKernel, op.Operator):
    @classmethod
    def absorbable(cls, source):  # the runs it takes, ending directly before op.load
        return ((Normalize,),) if isinstance(source, PatchEmbed) else ()

    @classmethod
    def honours(cls, operator):  # the fields it computes, for every value
        return frozenset({'mean', 'std'}) if operator is Normalize else frozenset()

    @classmethod
    def can_absorb(cls, source, run):  # None, or (reason, hint) to decline
        (norm,) = run
        if np.size(norm.mean) not in (1, source.conv_w.shape[1]):
            return 'Normalize states another channel count', 'One mean per input channel'
        return None

    def __call__(self, image):
        (norm,) = self.absorbed_operators  # read on every call: tuning it still works
        ...
```

```python
pipeline = op.seq(
    op.normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    op.load('dinov2_seg_vits14_ade20k_linear.axm',
            using_preamble=Preamble(kernel='my_kernels:PatchEmbed', weights='patch_embed.npz')),
).optimized()
# [type(o).__name__ for o in pipeline.operators] -> ['NormalizedPatchEmbed', 'LoadedSeq', ...]
```

The rules are those of a fused tail kernel ([Write your own kernel](postamble.md#write-your-own-kernel)),
and the optimizer enforces them:

- **It computes what the pipeline did.** A fold changes speed only. A public field of an
  absorbed operator that `honours` does not name must be at its default, or the fold
  declines and names the field (`Normalize.layout`, for example).
- **The operators you wrote stay the owners of their settings.** The fused kernel holds
  them and reads them on every call, so `pipeline.node(cls=Normalize).mean = ...` still
  works after `.optimized()`. A value set afterwards that the kernel refuses raises
  `ValueError` telling you to call `.optimized()` again. `copy()` gives each copy its own.
- **It declines rather than guess**, and `.optimized()` reports why: a step that writes a
  frame-context record (a letterbox, a resize, a crop) or sets the frame's format, since
  your kernel would drop what a later geometry step reads back; a `save=` on an absorbed
  step; an observer or any other step between the run and `op.load`; a model with more
  than one input; a subclass of a declared operator class; a `can_absorb` refusal; a
  constructor that raises; two fused classes offering one run.
- **It is never declared.** A fused kernel is the optimizer's: `Preamble(kernel=...)` or
  `Postamble(...)` naming one, or a factory returning one, is refused, and a package
  never carries a fold (`save_axe` refuses an optimized pipeline).

The fused kernel takes the place of your steps, directly before the model, so the profiler
times it as one step in your pipeline's scope; the model keeps the check of what the
kernel returns, the input program and the device call. A run is read one step after
another: per-input preprocessing routed through `op.par` is left as written, and
`.optimized()` says so.

## Configure the onnxruntime graph

When the preamble runs as its graph, set its onnxruntime session as you set a
postamble's, in onnxruntime's own `SessionOptions` attribute names:

```python
model = op.load(
    'rf-detr-nano-coco.axm',
    using_preamble=Preamble(session_options={'intra_op_num_threads': 4}),
    using_postamble=Postamble(session_options={'intra_op_num_threads': 16}),
)
```

The rules are the postamble's ([Configure the onnxruntime tail](postamble.md#configure-the-onnxruntime-tail)):
unset keeps onnxruntime's defaults, measure before you set a thread count, and a package
carries only the settings that shape how a session runs. A setting nothing would use is
refused: `session_options` with a kernel, on a model with no preamble graph, or on a
`.pt2` preamble (call `torch.set_num_threads()` in your application instead).

Some values, such as `log_severity_level=99`, are accepted by `SessionOptions`
and refused only when the session opens. When an open with your settings fails,
`op.load` tries the graph once more on onnxruntime's defaults; if that open
succeeds, it stops with a `ValueError` that names the graph, its `.axm` and your
settings. Any other failure is raised as onnxruntime reported it. onnxruntime
prints its own "EP Error" banner for each open that fails.

## In a recipe or a package

A `Preamble` holds no array. Its `repr` is a literal a generated recipe shows
(`PREAMBLE = Preamble(kernel='my_kernels:PatchEmbed', weights='patch_embed.npz')`), and
`save_axe` writes it into the package beside the postamble, which a load hands back to
`op.load`. A package refuses a `using_preamble=` given at load, since it carries its own.

## Check what ran

```python
>>> [type(o).__name__ for o in model.operators]
['_PreambleInputs', 'PatchEmbed', '_PreambleOutputs', 'Reshape', 'AxRuntimeModel', ...]
```

`_PreambleInputs` and `_PreambleOutputs` are the per-call checks around your kernel; the
steps after them are the model's input program.

## When it goes wrong

| message contains | meaning |
|---|---|
| `runs in place of the model's preamble graph, and this model has none` | `kernel=` on a model with no graph; run the step before `op.load`, or use `fused_kernel=` |
| `takes 2 input(s), the source model's (...), given 1` | the pipeline hands `op.load` another number of inputs than the model has |
| `returned 1 value(s), and the input boundary of ... takes 2` | your kernel returned too few or too many tensors |
| `returned (1, 8, 1) float32 for input 0, which takes (1, 1, 8) float32` | a value has the wrong shape, or for `fused_kernel=` the wrong dtype |
| `states no writes_program` / `writes (...), and input 0 ... states (...)` | a `fused_kernel=` does not state the model's input program |
| `pads with 0 and quantizes with zero point -3` | the model pads with another value than its zero point; use `kernel=` |
| `There is no built-in preamble kernel in this release` | a bare name was given; give a `"module:ClassName"` string |
| `is a postamble kernel (it declares postamble_slot)` | a postamble kernel was given to a `Preamble`, or a factory there returned one |
| `using_preamble= takes a Preamble, got Postamble` | the two region objects were swapped |
| `needs weights=, which this Preamble does not give` / `takes no patches=` | the `Preamble` leaves out a parameter your kernel requires, or gives one it does not take |
| `has no preamble graph; give a role or a model name: ...` / `is the name of a plan entry` | `op.region_graph` was asked for a region the model does not have, or given a plan entry's name; give the role or a model input or output name listed |
| `is built by the optimizer from the steps in front of op.load` | a resize kernel, `QuantizeTransposePad` or `PixelTableIm2col` was declared; keep those steps before `op.load` and call `.optimized()` |
| `opens it without these session_options but not with them` | onnxruntime refused one of your preamble `session_options` when the session opened |
| `is a fused kernel, which the optimizer builds from a preamble kernel` | a fused head kernel was declared; declare its preamble kernel, keep the steps before `op.load` and call `.optimized()` |
| `fusion head_absorb did not fire` | `.optimized()` could not fold the steps before `op.load` into your fused kernel; the line says why |
