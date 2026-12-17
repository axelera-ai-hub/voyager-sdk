---
title: "Pipeline Optimization"
---

# Pipeline optimization

`pipeline.optimized()` returns a new pipeline in which runs of operators are
replaced by fused kernels: one operator that does the work of several in fewer
passes over the data, often on the GPU. The pipeline you call it on is not
changed, and the optimized one takes the same input and returns the same kind of
output. This page lists what the optimizer can fuse, when each fusion applies,
how to choose the kernels it uses, and how to see what it did.

```python
from axelera.runtime import Postamble, op

pipeline = op.seq(
    op.color_convert('rgb', src='bgr'),
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load(
        'yolov8n-coco.axm',
        using_postamble=Postamble(fused_kernel='UltralyticsYoloPostamble', num_classes=80),
    ),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)
optimized = pipeline.optimized()
print(optimized.fusion_report())
```

A pipeline works without `.optimized()`, and the optimizer never changes which
model runs. Call it once, after you build the pipeline and before you run it. A
pipeline loaded from an `.axe` file is stored unoptimized, so call `.optimized()`
on it after `op.load()`; see [Model Formats](model-formats.md).

You can call `.optimized()` on an `op.seq`, on the operator `op.load()` returns,
and on an `op.inference_rate()` gate. The result does not depend on how you
grouped the operators: nesting part of the pipeline in its own `op.seq` gives the
same fused kernels as writing it flat.

## What a fusion may change

A fusion changes speed, not results, with three exceptions where the fused kernel
can differ from the operators it replaces by a small, stated amount:

- **Resize.** Without OpenCL or Vulkan, the separate operators resize with
  OpenCV. Against that, a fused resize is within one level of an 8-bit channel
  for an RGB or BGR frame, and within three for a YUV frame from a decoder,
  except beside sharp color edges, where it can differ by more on a small
  fraction of pixels. After normalize and quantize, one level of the image
  becomes `1 / (255 * std * scale)` quantization steps of the model input, plus
  one for rounding. With OpenCL or Vulkan, an RGB or BGR resize runs the same
  kernel fused or not.
- **Upsample and argmax.** A pixel of the class map can take another class only
  where the two classes' scores are within float rounding of each other.
- **Box format.** A `DecodeDetections` left at `input_format='auto'` guesses the
  box format from each frame, while a fused tail kernel decodes in the format the
  model's postamble states. On a frame the guess misreads, the fused rows are the
  correct ones and the two differ.

A model's scores can move a little as a result. If you set a per-class confidence
threshold, tune it on the pipeline you deploy, optimized or not.

## Choose a policy

The `policy` argument chooses which kernels the resize fusions use:

```python
optimized = pipeline.optimized(policy='cl')
```

| Policy | Effect |
|---|---|
| `'auto'` | The default. Uses the OpenCL kernel, which resizes with OpenCV where OpenCL is not available. On a host without an OpenCL GPU but with a hardware Vulkan device, uses the Vulkan kernel instead. |
| `'none'` | No fusion. Returns the pipeline as you wrote it. |
| `'cl'` | Forces the OpenCL resize kernel. |
| `'vulkan'` | Forces the Vulkan compute resize kernel, and moves every other operator that has a Vulkan path onto Vulkan. |
| `'simd'` | Forces the CPU resize kernel, and moves every operator that has a CPU path onto the CPU. This kernel has no native CPU code yet: it resizes with OpenCV. |
| `'inherit'` | The default value of the argument. Keeps the policy already in force, which is `'auto'` unless an enclosing call set another. |

`op.optimizer.policies()` returns the valid policies on your installation,
`('auto', 'none', 'cl', 'simd', 'vulkan')`. Any other policy raises `ValueError`:

```
ValueError: optimize policy must be one of ('auto', 'none', 'cl', 'simd', 'vulkan'), got 'bogus'
```

A forced kernel that no fusion in the pipeline could use, for example `'cl'` on a
pipeline fed tensors that are already resized, runs on the default path and logs a
warning that names the rules that offer the kernel. A forced kernel still runs
correctly on a host that cannot run it natively: it falls back to its software
path, and the fusion report shows where it ran.

To measure what the fusions are worth, time the pipeline optimized with
`policy='none'` beside the default. The model recipes take the same choice on
the command line as `--optimize`; see
[Model recipes](../../../model_recipes/README.md).

## The fusion rules

The optimizer applies these rules in this order, and repeats until none
applies. The rule name is the one a decline message names (see
[When a fusion does not apply](#when-a-fusion-does-not-apply)).

| Rule | Replaces | With |
|---|---|---|
| `pixel_table` | `ToImageTensor`, the per-channel steps after it and a model input program that starts with `Im2col` | `PixelTableIm2col` |
| `quantize_transpose_pad` | the model input's NCHW-to-NHWC transpose, `Quant` and `Pad` | `QuantizeTransposePad` |
| `postamble` | the model's depad, dequantize and postamble graph | the postamble kernel the model's metadata names |
| `resize_preprocess` | `ColorConvert` and `Letterbox` or `Resize`, and a `CenterCrop` where the kernel can crop | a resize kernel |
| `resize_chain` | a resize kernel, the tensor conversion, normalize and the model's input quantize after it | the same resize kernel, writing the model input |
| `tail_absorb` | a model's tail kernel and the decode and suppression operators after it | a fused tail kernel |
| `upsample_argmax` | `op.interpolate(mode='bilinear')` followed by `op.argmax(axis=1)` | `UpsampleArgmax` |

The resize kernels are `ResizeClOperator` (OpenCL), `ResizeVulkanOperator`
(Vulkan compute) and `ResizeSIMDOperator` (CPU); the policy chooses among them.

### `pixel_table`

For a model whose input program starts with `Im2col`, which is how the compiler
runs a patch embedding (a vision transformer, for example). Each channel of a
uint8 image can take only 256 values, so the per-channel steps from
`ToImageTensor` to the model's `Quant` become a 256-entry byte table per channel.
The fused operator copies the pixels into the model's patch rows and looks every
byte up in place. The table is built by running the replaced operators over every
byte value, so the result is identical to theirs.

It applies when the steps between `ToImageTensor` and the model are `ToDtype`,
`Normalize` and `LinearScaling` (in CHW layout), and the model takes one input,
quantized per tensor to int8 or uint8. It does not apply, and says why, when:

- a step between them is any other operator, or writes a side output (`save=`);
- a `Normalize` or `LinearScaling` runs before `ToImageTensor`, making the
  pixels float (move it after `ToImageTensor`), or has a layout other than CHW;
- no `ToImageTensor` (or `op.to_tensor()`) feeds the model;
- the model input is quantized per channel, is not int8 or uint8, or the model
  takes more than one input through this program.

At run time, an input the table does not cover (not uint8, or a size the patch
does not divide) runs the replaced operators instead.

### `quantize_transpose_pad`

An `.axm` usually takes its input through a quantize, a reorder to NHWC and a
pad to the device's layout. This rule turns the three into one native pass. It
applies to a model whose input is quantized per tensor and needs no change to
your pipeline. A `Quant` with no such transpose before it, no `Pad` after it, or one
quantized per channel is left alone.

### `postamble`

For an `.axm` exported by Ultralytics, which carries its task in its metadata, the
rule replaces the generic depad, dequantize and postamble graph with the matching
built-in postamble kernel. A model without that metadata keeps the generic tail
and the optimizer reports it. A model whose `op.load()` names a `Postamble` is
left alone, since you chose its tail. See
[Postambles](postamble.md#selected-for-you-models-exported-by-ultralytics).

### `resize_preprocess` and `resize_chain`

These two rules move the preprocess into one resize kernel. `resize_preprocess`
folds a `ColorConvert` and the `Letterbox` or `Resize` into the kernel, and a
`CenterCrop` on a kernel that can crop. `resize_chain` then folds the
`op.to_tensor()` conversion, any `Normalize` and `LinearScaling` (composed into
one mean and standard deviation) and the model's `QuantizeTransposePad` into the
same kernel, so the kernel writes the model's input tensor directly. The
operators may be written in any equivalent order, and inside or outside a nested
`op.seq`.

`resize_chain` does not apply, and says why, when:

- the frame is not converted to a packed RGB or BGR format before the resize. A
  pipeline fed BGR frames without an `op.color_convert` reports:
  `the resize kernel emits the input format, which has no fused tensor path.
  Author op.color_convert to a packed rgb or bgr format before the resize.`;
- an operator between the resize and the model is not one the kernel can take,
  or the normalize steps do not compose into one fixed scale and offset;
- the model takes float input, so there is no quantize to fold;
- one preprocess feeds more than one model;
- the resize sits inside a container that writes a side output (`save=`).

### `tail_absorb`

After the model, the operators you wrote that decode and suppress its output can
fold into the model's tail kernel. The fused kernel scores every cell first and
decodes only the cells that pass, so a rejected cell costs a comparison instead
of a box. The tail kernel is either the `Postamble` kernel you named (or the
`postamble` rule chose), or, for a model with no postamble graph, the model's own
output dequantize.

| Tail | Run after it | Fused kernel |
|---|---|---|
| `UltralyticsYoloPostamble` | `op.decode_detections`, `op.decode_pose` or `op.decode_obb` | `UltralyticsYoloDecode` |
| `UltralyticsYoloPostamble` | `op.decode_segmentation`, `op.nms`, `op.proto_to_mask` | `UltralyticsYoloInstances` |
| `YoloNmsFreePostamble` | `op.decode_detections`, `op.decode_pose` or `op.decode_obb` | `YoloNmsFreeDecode` |
| `YoloNmsFreePostamble` | its segmentation decode, with the same three operators | `YoloNmsFreeInstances` |
| `YolactPostamble` | `op.decode_yolact`, `op.nms`, `op.proto_to_mask` | `YolactInstances` |
| `SsdPostamble` | `op.decode_ssd`, `op.nms` | `SsdDetections` |
| `ClassificationPostamble`, or no postamble | `op.softmax` (no postamble only), `op.top_k` | `ClassificationTopK` |
| no postamble | the transpose to NCHW planes and `op.argmax(axis=1)` | `SemanticSegmentationDecode` |

`UltralyticsYoloPostamble` with `boxes_and_scores=True` offers no fused kernel.

The decode operators stay in the optimized pipeline, where you can still tune
them: `optimized.node(cls=op.DecodeDetections).confidence_threshold = 0.5`
changes what the fused kernel keeps. A fold does not apply, and the optimizer
says why, when an operator of the run writes a side output (`save=`), an observer
or any other step stands between the model and the run, an operator subclasses
the class the fused kernel expects, or a parameter of the run is one the fused
kernel does not compute. If you change such a parameter after `.optimized()`, the
next call raises `ValueError` and tells you to call `.optimized()` again.
[Postambles](postamble.md#check-what-ran) describes the fused tail kernels in
full, including how to write one for your own postamble kernel.

### `upsample_argmax`

A semantic segmentation model that returns class logits on a coarse grid is
scored by upsampling the logits and taking the argmax over the classes. Written
as two steps, that writes every class plane at the output size and reads it back
(150 classes at 518 x 518 is 161 MB per frame). The fused operator computes the
class map without writing the planes, upsampling only the classes that can still
win in each cell.

```python
pipeline = op.seq(op.interpolate(size=(512, 512), mode='bilinear'), op.argmax(axis=1))
```

It applies when `op.interpolate` with `mode='bilinear'` comes directly before
`op.argmax(axis=1)`. An argmax over another axis is a different computation and
is left alone. It does not apply, and says why, when either operator writes a
side output (`save=`), or when the model before it declares logits the fused pass
cannot take: not a 4-D `(N, C, H, W)` float32 or float64 array, or a downscale.
At run time, an input it cannot take (another dtype, a downscale, a NaN or an
infinity) runs the two operators instead, and the fusion report then shows
`software`. An `op.argmax(axis=1)` directly after a model with no upsample
between is taken by the `tail_absorb` rule (`SemanticSegmentationDecode`)
instead.

## Where fusion stops

A fusion does not reach across these, so the operators on the two sides of one
stay separate:

- An observer (`op.observer`, `op.dumper`) or an operator with `save=`: it sees
  the values the pipeline as written computes.
- A custom operator: the optimizer cannot know what it computes. Prefer a
  built-in operator where one exists.
- An `op.inference_rate()` gate and an `op.tiled()` block: the pipeline inside
  each is optimized on its own, and nothing outside folds into it. Put the
  preprocess of a tiled body, `op.color_convert` included, inside the body.
- An `op.par()`: the operators inside each branch are optimized as a block of
  their own, so a preprocess written before the `op.par` does not fold into a
  model inside a branch.

Optimizing part of a pipeline, appending operators and optimizing again gives the
same result as optimizing the whole pipeline once, with the same policy, except in
three cases:

- A conversion appended after a kernel that already converts stays a separate
  operator.
- A conversion appended after a kernel and next to a later resize folds into that
  resize's kernel instead of the first.
- A preprocess that converts after its resize, optimized before the model it feeds
  is appended, folds the conversion into the resize's kernel, and the model's
  preamble kernel then does not fold the steps in front of it.

Optimizing the complete pipeline once avoids all three.

## When a fusion does not apply

When a rule finds the pattern it exists for but cannot fold it, `.optimized()`
logs a warning that names the rule, the model or operators, the reason, and what
to change:

```
fusion resize_chain did not fire for model 'yolov8n-coco.axm': the resize kernel emits the input format, which has no fused tensor path. Author op.color_convert to a packed rgb or bgr format before the resize. The pipeline still runs, on a slower path.
```

The pipeline still runs, correctly, on the unfused operators. A pattern that is
not there (no resize in a pipeline fed tensors, for example) is not reported.

## Read what it did: `fusion_report()`

`pipeline.fusion_report()` returns a `FusionReport`: one step per operator the
profiler times, in the order they run. A step is a `Fusion`, an operator a rule
built, or a `Kept`, an operator that runs as you wrote it. On a pipeline that was
not optimized, every step is a `Kept`.

The pipeline at the top of this page, optimized on a host with an OpenCL GPU,
reports this (parameter lists shortened to `...`):

```
ResizeClOperator: ResizeClOperator [cl] on opencl, replacing
    ColorConvert(dst=..., src=..., vulkan=False, cpu=False)
    Letterbox(width=640, height=640, vulkan=False, cpu=False, fill_color={'tuple': [114, 114, 114]})
    ToTensor()
    Transpose(axes=...)
    Quant(scales=[[0.003921568859368563]], zero_points=[[-128.0]], dtypes=['int8'])
    Pad(infos=[...])
yolov8n-coco/AxRuntimeModel: AxRuntimeModel, as written
UltralyticsYoloDecode: UltralyticsYoloDecode on cpu, replacing
    UltralyticsYoloPostamble(infos=[...], model_width=640, model_height=640, backend='auto', ..., num_classes=80, dfl_bins=16, ...)
    DecodeDetections(algo='yolov8', num_classes=80, confidence_threshold=0.25, max_boxes_pre_nms=30000, use_multi_label=False, input_format='auto')
Nms: Nms, as written
ToImageSpace: ToImageSpace, as written
AxDetection: AxDetection, as written
```

The whole preprocess and the model's input program became one OpenCL kernel, and
the postamble and the decode became one fused tail kernel. `Nms` stays separate
because `UltralyticsYoloDecode` takes the decode only; the
`UltralyticsYoloInstances` kernel of a segmentation model takes its `op.nms` too.
The same pipeline without `op.color_convert` reports the resize fused alone and
logs the `resize_chain` warning shown above.

The report is plain data:

| Attribute | Meaning |
|---|---|
| `report.steps` | every step, in run order |
| `report.fusions` | the `Fusion` steps |
| `report.kept` | the `Kept` steps |
| `report.as_record()` | the report as a dict of plain values, which `json.dumps` writes |
| `Fusion.kernel` | the class of the operator the rule built |
| `Fusion.selected_as` | the policy name of the kernel (`'cl'`, `'simd'`, `'vulkan'`), or `None` for a rule that builds one kind |
| `Fusion.replaced` | the operators it replaced, each with `op_class` and `params` |
| `Fusion.placed_on` | where the kernel was built to run: `opencl`, `vulkan`, `cpu` or `software` |
| `Fusion.runs_on` | where it runs now; it differs from `placed_on` once a kernel has fallen back to its software path |
| `Kept.op_class` | the class of the operator |
| `qualified_name` | the name of the step's row in the profiler |

A built-in operator class is named by its class name; a class of your own by its
full address, `module:QualName`. Two reports compare equal when the two pipelines
run the same kernels with the same parameters, however they were grouped, so a
test can assert the fusions it expects on its host. On a host with an OpenCL
GPU:

```python
report = pipeline.optimized().fusion_report()
assert [f.kernel for f in report.fusions] == ['ResizeClOperator', 'UltralyticsYoloDecode']
```

`runs_on` is read when you call `fusion_report()`. Call it after the pipeline has
run to see whether a kernel fell back. Each `qualified_name` matches the row name
of the same step in the profiler's summary, so you can join the two; see
[Profiling](../../tutorials/pipeline-builder/profiling.md).

## Saving an optimized pipeline

The kernels the optimizer picks depend on the host: whether it has OpenCL or
Vulkan, and which policy you passed. So `save_axe()` refuses an optimized
pipeline. Save the pipeline before `.optimized()`, and call `.optimized()` after
`op.load()` on the machine that runs it; see
[Model Formats](model-formats.md#rules-the-axe-format-follows).

## See also

- [Pipeline Overview](pipeline-overview.md): building and running a pipeline.
- [Postambles](postamble.md): the tail kernels the `postamble` and `tail_absorb`
  rules use.
- [Profiling](../../tutorials/pipeline-builder/profiling.md): measuring the effect
  of `.optimized()`.
