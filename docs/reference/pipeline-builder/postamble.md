---
title: "Postambles: running a model's tail natively"
---
# Postambles: running a model's tail natively

When you compile a model, almost all of it runs on the AIPU. The model-specific
arithmetic at the very end, which turns the device's raw numbers into the tensors
the source model declares, stays on the host: box decoding for a detector, a
softmax for a classifier. The compiler leaves that piece as a small graph inside
the `.axm`, and `op.load` runs it on onnxruntime (or PyTorch, for a `.pt2`
sidecar). That graph is the model's **postamble**, the mirror of the
[preamble](preamble.md) in front of the network. [Model Formats](model-formats.md) explains how the two
differ from the preprocessing and postprocessing you write yourself.

The onnxruntime tail is always correct, and it is often the slowest part of an
otherwise native pipeline: it needs an onnxruntime session per model, a call into
it on every frame, and full float tensors materialized to feed it. A **postamble
kernel** is a native implementation of that tail, and you name one when you load
the model.

This page covers Pipeline Builder. If you drive the low-level AxRuntime
(`axelera.runtime` C/C++/Python) API yourself, running the postamble graph by hand is covered in
[Post-Processing with ONNX Postamble Graphs](../../tutorials/axruntime-python/postamble-processing.md).

## Use a built-in kernel

Pass a `Postamble` to `op.load`:

```python
from axelera.runtime import Postamble, op

pipeline = op.seq(
    preprocess,
    op.load(
        'yolov8n-coco.axm',
        using_postamble=Postamble(
            fused_kernel='UltralyticsYoloPostamble', num_classes=80, dfl_bins=16
        ),
    ),
    op.decode_detections(...),
)
```

Everything besides the slot and the kernel name is the kernel's own parameter,
passed to its constructor. Every built-in kernel except `RetinaFacePostamble` and
`YolactPostamble` requires `num_classes`, because a wrong class count mis-decodes
every frame without an error.

`op.load` refuses a kernel whose required parameters the `Postamble` does not give, or
that is given one it does not take, naming each one. A kernel of your own that needs the
tail graph's constants reads them as a preamble kernel does: `op.region_graph(file,
'postamble')` returns the graph without opening it, and
[Where a kernel gets the graph's weights](preamble.md#where-a-kernel-gets-the-graphs-weights)
shows how to pick the constants by role, save them, and hand the file to the kernel as a
parameter.

A postamble is a runtime choice: the same `.axm` works with or without one, and
you can add, change or remove it without recompiling. Leave it out while you
bring a model up, and keep the onnxruntime tail as the reference you check a
kernel against.

The class reference, including how a kernel is named and what an empty
`Postamble()` means, is [`axelera.runtime.postamble`](api/axelera.runtime.postamble.md).
The `using_postamble` argument is documented on
[`op.load`](api/axelera.runtime.op.inference.md).

## `kernel=` or `fused_kernel=`

The slot decides what your kernel is handed:

| slot | the kernel receives | it replaces |
|---|---|---|
| `fused_kernel=` | the AIPU's own outputs: padded, quantized, NHWC, exactly as the device wrote them | the postamble graph **and** the depad, dequantize and align steps in front of it |
| `kernel=` | float32 tensors, already unpadded, dequantized and reshaped to the source model's output shapes | the postamble graph only |

`fused_kernel=` is faster, because no full float tensor is built first: the
kernel does the depad and dequantize itself, in the same pass as the decode.
`kernel=` is easier, because you work on ordinary float tensors in the shapes the
original model declared. Filling both slots raises `ValueError`.

A kernel is written against one slot. Every built-in kernel is a
`fused_kernel=`, and naming one in the other slot is refused:

```
ValueError: UltralyticsYoloPostamble must be declared as fused_kernel=, not kernel=.
```

`kernel=` is refused for a model with no postamble graph, because there is no graph for
it to replace: run that step after `op.load` instead. A `fused_kernel=` also replaces the
output program, so it is taken on a model with no postamble graph.

## What a postamble may do

A postamble restores the tensors the source model declares. The compiler cuts the
graph where the device stops, which leaves depad, dequantize, transpose,
concatenate and whatever activation a head ends in (YOLACT's mask `tanh`, a
classifier's softmax) to run on the host. Replacing that with a kernel changes how
those tensors are computed, never what they are.

It is not a place for postprocessing. `op.load` carries the source model's
signature, so a compiled model stays substitutable for the ONNX or PyTorch model it
was exported from, and a numerics check, an accuracy run or a golden output keeps
comparing like with like. A kernel that also decodes changes the tensors `op.load`
emits, and those comparisons stop holding. Decode, suppression and mask assembly
stay in the operator chain after `op.load`.

When you time a kernel, compare it with the whole path it replaces, not with the
graph alone. For a `fused_kernel=` that includes the depad, dequantize and align
steps: on YOLACT at 550x550 the graph took 0.98 ms and the steps in front of it
7.71 ms, so a kernel timed against the graph alone is judged on an eighth of its
job.

## The built-in kernels

All are `fused_kernel=`. `op.load` always supplies the output descriptors and the
model's input size; the parameters below are the ones you write.

| kernel | for | required | optional |
|---|---|---|---|
| `UltralyticsYoloPostamble` | split-head YOLO: YOLOv8/v11 detect, pose, segment, OBB; YOLOv9/GELAN; YOLO-NAS (`boxes_and_scores=True`); anchor-free YOLOv5u/v7u re-exports; YOLOX (`has_objectness=True`) | `num_classes` | `dfl_bins`, `num_keypoints`, `num_mask_coeffs`, `has_obb`, `has_objectness`, `tensor_roles`, `boxes_and_scores`, `backend` |
| `AnchoredYoloPostamble` | anchor-based YOLOv5/v7 (upstream exports, three anchors per level) | `num_classes`, `anchors` | `backend` |
| `YoloNmsFreePostamble` | NMS-free YOLO (YOLO26, YOLOv10) | `num_classes` | `dfl_bins`, `num_keypoints`, `num_mask_coeffs`, `has_obb`, `max_detections`, `tensor_roles`, `backend` |
| `SsdPostamble` | SSD-MobileNet-style heads: a loc/cls tensor pair per FPN level, priors generated from the tensor shapes | `num_classes` | `min_scale`, `max_scale`, `aspect_ratios`, `reduce_lowest_layer`, `interpolated_scale_aspect_ratio`, `variance_xy`, `variance_wh` |
| `RetinaFacePostamble` | RetinaFace: a box, class and landmark head per FPN level, concatenated across levels with the class pair softmaxed; the deltas stay undecoded for `op.decode_retina_face` | | `backend` |
| `SemanticSegmentationPostamble` | semantic segmentation: one dense output resized to the model resolution, emitted as per-class logits or as the uint8 class map an in-graph `ArgMax` leaves | `num_classes` | `output`, `backend` |
| `ClassificationPostamble` | classifiers whose tail is a softmax | `num_classes` | |
| `YolactPostamble` | YOLACT and its descendants | | `num_classes`, `num_mask_coeffs`, `num_anchors`, `backend` |

Choosing between the YOLO kernels:

- **Split head or packed head.** `UltralyticsYoloPostamble` needs a split head:
  per FPN level, a box tensor of `4 * dfl_bins` channels and a separate
  class-score tensor of `num_classes` channels, found by channel count. That is
  why it also covers YOLOv9/GELAN (`dfl_bins=16`) and YOLO-NAS (`dfl_bins=17`);
  any bin count from 2 to 32 decodes. A YOLOv6 export is the exception: its head
  decodes at 17 bins, but the export synthesizes a constant objectness column the
  kernel cannot reproduce, so a YOLOv6 config declares no kernel. An
  upstream YOLOv5 or YOLOv7 export packs `num_anchors * (5 + num_classes)`
  channels into one tensor per level, so it needs `AnchoredYoloPostamble` and the
  pixel `(w, h)` anchor pairs from the model's own configuration. Naming the wrong
  kernel fails in the constructor, because the channel counts contradict the
  parameters.
- **`boxes_and_scores`**: set it when the export's own output is two tensors,
  xyxy boxes `[1, N, 4]` and class scores `[1, N, num_classes]` (YOLO-NAS), rather
  than one `[1, 4 + num_classes, N]` tensor. The kernel then returns that pair,
  boxes first, so the decode reads the same thing on every leg. Detection only.
- **`tensor_roles`**: one role per output, in output order (`'box'`, `'class'`,
  `'keypoint'`, `'mask'`, `'proto'`, `'angle'`, `'objectness'`). You need it only
  when two outputs have the same width and the kernel says it cannot tell them
  apart.
- **`backend`**: leave it at `'auto'`. `AnchoredYoloPostamble` and
  `YoloNmsFreePostamble` accept it but decode scalar whichever you name, and log a
  warning for a vector backend.

Notes on the others:

- `SsdPostamble` takes the prior-generation *rule* rather than the priors: the
  TF `MultiscaleGridAnchorGenerator` parameters above, with the TF Object
  Detection API defaults. It emits a pair, boxes as normalized unclamped
  `y1, x1, y2, x2` and per-class sigmoid scores without the background class,
  exactly as the model's own postprocess graph does. `op.decode_ssd` turns the
  pair into detections.
- `ClassificationPostamble` emits probabilities, so the pipeline after it must
  not softmax again. Softmax twice flattens the distribution: top-1 survives, the
  confidences are wrong, and nothing is logged.

Every recipe in [`model_recipes/`](../../../model_recipes/README.md) that has a
kernel declares it as `POSTAMBLE`, so the recipes are the worked examples:
[`detection/yolov8n_coco_axrelay.py`](../../../model_recipes/detection/yolov8n_coco_axrelay.py),
[`detection/yolov5s_coco_axrelay.py`](../../../model_recipes/detection/yolov5s_coco_axrelay.py) (`anchors`),
[`detection/yolox_s_coco_axrelay.py`](../../../model_recipes/detection/yolox_s_coco_axrelay.py) (`has_objectness=True`),
[`pose/yolo11n_pose_coco_axrelay.py`](../../../model_recipes/pose/yolo11n_pose_coco_axrelay.py),
[`instance_segmentation/yolo11n_seg_coco_axrelay.py`](../../../model_recipes/instance_segmentation/yolo11n_seg_coco_axrelay.py),
[`classification/yolo11n_cls_imagenet_axrelay.py`](../../../model_recipes/classification/yolo11n_cls_imagenet_axrelay.py).

### Selected for you: models exported by Ultralytics

An `.axm` exported by the Ultralytics frontend (`yolo export format=axelera`)
carries its task metadata, and `.optimized()` picks the matching kernel from it
when you passed no `Postamble`. Models built by the Model Zoo carry no such
metadata, so nothing is picked for them. To keep the onnxruntime tail on an
Ultralytics export, pass an empty `Postamble()`.

## Configure the onnxruntime tail

When the postamble runs as its graph (no kernel named), you can configure the
onnxruntime session that runs it, using onnxruntime's own
[`SessionOptions`](https://onnxruntime.ai/docs/api/python/api_summary.html#sessionoptions)
attribute names:

```python
from axelera.runtime import Postamble, op

model = op.load(
    'rtdetr.axm',
    using_postamble=Postamble(session_options={'intra_op_num_threads': 16}),
)
```

`op.load` sets each key on a fresh `onnxruntime.SessionOptions` when it opens
the postamble's session, so any attribute your installed onnxruntime has works,
including ones added in later releases. An attribute that takes an onnxruntime
enum takes the member's name, for example
`{'graph_optimization_level': 'ORT_ENABLE_BASIC'}`. Settings that onnxruntime
makes through methods, such as `add_session_config_entry`, cannot be given here.
Some values, such as `log_severity_level=99`, are accepted by `SessionOptions`
and refused only when the session opens. When an open with your settings fails,
`op.load` tries the graph once more on onnxruntime's defaults; if that open
succeeds, it stops with a `ValueError` that names the graph, its `.axm` and your
settings. Any other failure is raised as onnxruntime reported it. onnxruntime
prints its own "EP Error" banner for each open that fails.
The preamble graph, if the model has one, is set the same way on its own
`Preamble` (see [Preambles](preamble.md)).

The usual reason to set them is the intra-op thread count. One postamble
session serves every copy of the model the scheduler runs, so a graph of many
small ops, a DETR decoder for example, can run faster on a few threads than on
onnxruntime's default of one thread per physical core, most of all on a busy
host. These settings are optional: without them the session runs on
onnxruntime's defaults, and many models need nothing else. A thread count is not
a gain you can count on. The best count depends on the model, your host, and how
many copies and streams run at once, and a count chosen on one machine can be
slower than the default on another. Measure it on your host before you set one:
time your pipeline with and without the setting, at the streams and frames in
flight you run, and keep it only if it is faster.

A setting that nothing would use is refused, not ignored:

- `Postamble(kernel=..., session_options=...)`: a kernel runs in the graph's
  place and opens no session. Give a kernel's own settings as its parameters.
- A model with no postamble graph.
- A `.pt2` postamble: it runs on PyTorch, whose thread count is process-wide. Call
  `torch.set_num_threads()` in your application before any model loads; the
  Pipeline Builder never sets it.
- A `.axe` package: it carries the settings each of its models was loaded with.

A `.axe` package carries only the settings that shape how a session runs:
thread counts, execution mode and order, optimization level, the memory and
determinism flags, and log levels. Anything else, such as `enable_profiling`
or `optimized_model_filepath`, which make onnxruntime write a file, is refused by
`save_axe` and by a load, since a package's sessions open on the host of whoever
loads it. Set those only on a pipeline you build in code.
On a host that sets `ORT_LOAD_CONFIG_FROM_MODEL=1`, onnxruntime also reads
settings stored in the `.onnx` file itself; the Pipeline Builder does not check those, so
leave that variable unset when you load a package someone else made.

A `Postamble` with `session_options` is still a `Postamble` you passed, so, like
an empty `Postamble()`, it keeps the onnxruntime tail and stops `.optimized()`
from picking a kernel for an Ultralytics export.

## Check what ran

List the operators of the loaded model:

```python
>>> [type(o).__name__ for o in op.load('yolov8n-coco.axm').operators]
['Transpose', 'Quant', 'Pad', 'AxRuntimeModel', 'Depad', 'Dequant',
 'Transpose', '_ListUnpack', 'OnnxModel']

>>> p = Postamble(fused_kernel='UltralyticsYoloPostamble', num_classes=80)
>>> [type(o).__name__ for o in op.load('yolov8n-coco.axm', using_postamble=p).operators]
['Transpose', 'Quant', 'Pad', 'AxRuntimeModel', '_ListUnpack', 'UltralyticsYoloPostamble']
```

The first is the default: depad, dequantize, the reorder back to the source
model's layout, then the graph. In the second, the fused kernel has replaced all
four. The steps come from the model's execution plan (see
[Model Formats](model-formats.md#the-execution-plan)), so another model can
list other steps. `op.load` places a declared kernel before
any optimization.

`.optimized()` never changes *which* kernel runs a declared tail, and the tail kernel
computes what the graph it replaces computes, nothing more. What `.optimized()` can do is
fold that tail together with the operators you wrote after the model, into one *fused
kernel*: it then scores every cell first and decodes only the ones that pass, so a
rejected cell costs a comparison instead of a box. A fused kernel is its own class, which
the tail kernel names and the optimizer builds; you never declare one. Both are described
by [`postamble_kernel`](api/axelera.runtime.postamble_kernel.md):

- the tail kernel (`PostambleKernel`) names its fused kernels in `fused_kernels()`, for
  example `UltralyticsYoloPostamble` names `UltralyticsYoloDecode` (the tail and
  `op.decode_detections`, `op.decode_pose` or `op.decode_obb`) and
  `UltralyticsYoloInstances` (the tail and `op.decode_segmentation`, `op.nms` and
  `op.proto_to_mask`), and names none with `boxes_and_scores=True`, whose pair of
  outputs the steps after it read as written. `YoloNmsFreePostamble` names
  `YoloNmsFreeDecode` (the tail and `op.decode_detections`, `op.decode_pose` or
  `op.decode_obb`) and `YoloNmsFreeInstances` (its segmentation head, with the same
  three operators), `YolactPostamble` names `YolactInstances` (`op.decode_yolact`,
  `op.nms` and `op.proto_to_mask`), `SsdPostamble` names `SsdDetections`
  (`op.decode_ssd` and `op.nms`), `AnchoredYoloPostamble` names `AnchoredYoloDecode`
  (the tail and `op.decode_detections`), and `RetinaFacePostamble` names
  `RetinaFaceDecode` (the tail and `op.decode_retina_face`);
- a model with no postamble (no subgraph was cut from it) still has a tail the fold can
  start from: the optimizer takes its dequantize, and the depad before it where the
  output is padded, as an `OutputProgram`, a
  `ModelTail` that is not a postamble kernel, which names
  `ClassificationTopK` (the tail, `op.softmax` and `op.top_k`) and
  `SemanticSegmentationDecode` (the tail, its transpose to NCHW planes, a bilinear
  `op.warp_to_image_space`, and `op.argmax(axis=1)`).
  It is never placed in the pipeline, so a model whose steps do not fold keeps them as written, as an eval chain
  that ends at `op.softmax` does.
  `ClassificationPostamble` names `ClassificationTopK` too, for the `op.top_k` after it;
- each fused kernel (`FusedTailKernel`) states the runs of operators it can take over
  (`absorbable`), which values each operator of a run reads where the pipeline routes them
  through `op.par` branches (`data_flow`), a reason to decline a run whose parameters it
  cannot honor (`can_absorb`), the parameters of each operator it reproduces
  (`honours`), and what a row it emits means (`output_spec`). What it returns is fixed by
  its class. Its constructor is the mixin's, `(source, absorbed=(), name='')`. Its
  `output_spec` must agree with what the decode it absorbs records, or it does not fold.

`honours` is checked, not trusted. Every other public parameter of an operator in the run
(`operator_fields(cls)` lists them) must be at its default, or the optimizer declines and
names the parameter, because nothing in the fused kernel would read it. A parameter with
no default, such as a class count, has nothing to compare with, so `can_absorb` must
refuse every value the kernel does not compute.

The optimizer picks the fused kernel by which run the pipeline holds, and puts it where
your operators were, after the model: the container `op.load` returned keeps the
operators it built that the fold did not take. So the profiler reports the fused kernel
as a step of your pipeline under its own name, and the model's rows stay the device call
and the glue around it. Every built-in tail kernel is described this way, and a kernel of
your own folds the same way, with nothing to register. `--optimize none` leaves the
pipeline as authored, and both paths compute the same rows and write the same frame
context. Where a run cannot fold (it saves a side output with `save=`, an observer or
another step stands between it and the model or inside its branches, a step after it
reads a value the fused kernel does not return, or the fused kernel declines its
parameters), the optimizer reports why and runs it as written.

To see what folded, call `fusion_report()` on the optimized pipeline: it lists each
fused kernel with the operators it replaced (see
[Pipeline Optimization](optimization.md#read-what-it-did-fusion_report)). `dump()`
shows the same from inside: the fused kernel names the tail kernel it replaced and carries an `absorbed` record of each operator it took
over, with that operator's parameters as they are now. The operator itself stays where
you can tune it: `optimized.node(cls=op.DecodeDetections).confidence_threshold = 0.5`
changes what the fused kernel keeps, exactly as it does on the pipeline before
`.optimized()`. A fused kernel is the optimizer's, so `save_axe()` refuses an optimized
pipeline that holds one, as it refuses any kernel the optimizer chose: save the pipeline
before `.optimized()`, and the process that loads the `.axe` folds it again.
`copy()` of an optimized pipeline gives each copy its own operators to tune, as it does
before `.optimized()`.

The tuned operators can ask for something the fused kernel does not compute: a class
count, a box format or a parameter it does not honor, set after the fold. Then the next
call raises `ValueError` with the reason and says to call `.optimized()` again, where the
pipeline before `.optimized()` would run it. One parameter is the exception the other
way: a decode left at `input_format='auto'` guesses the box format from each frame, while
the fused kernel decodes in the format the tail kernel states, so on a frame the guess
misreads, the fused rows are the right ones and the two differ.

```
  UltralyticsYoloDecode(from ultralytics_yolo_postamble_opt(classes=80, dfl_bins=16, model_size=640x640), absorbed DecodeDetections(algo='yolov8', num_classes=80, confidence_threshold=0.5, max_boxes_pre_nms=30000, use_multi_label=False, input_format='auto')),
```

## In a recipe or a Model Zoo config

A recipe declares its kernel once, as a module-level `POSTAMBLE`, and passes it to
`op.load` in both its demo and its accuracy pipeline; see
[Model recipes](../../../model_recipes/README.md#postamble). An `axzoo` config
declares the same object as a module-level `postamble = Postamble(...)` next to
`preprocess`, and the build writes it into the generated recipe as `POSTAMBLE`.
A config that sets `session_options` quotes the measurement that chose them
beside the object.

## Where the built-in kernels live

The built-in kernels are ordinary `Operator` classes in the installed package. The
module is `mega`, reached through `axelera.runtime`:

```bash
python -c "from axelera.runtime import mega; print(mega.__file__)"
```

The file it prints is readable Python. For a Model Zoo model, `axzoo info <model>`
prints the model's `Postamble` and the file that defines its kernel in one step.
Each kernel class there shows its constructor contract, the parameter validation,
and the refusals: what it checks against the tensors it is given, and the errors it
raises. The kernels call into compiled extension modules for their per-frame loop,
and the C++ source of those modules is not distributed. `ClassificationPostamble` is
the shortest complete example: its contract and refusals around one such call.

## Write your own kernel

### The contract

`op.load` builds every kernel the same way:

```python
kernel_cls(output_infos, model_width, model_height, **kwargs)
```

- `output_infos`: one `axelera.runtime.TensorInfo` per model output, describing
  what your slot receives. Each has `shape`, `dtype`, `padding` (a
  `(before, after)` pair per axis), `scale` and `zero_point`. Read the geometry
  from here instead of hard-coding it.
  - For `fused_kernel=`: the device tensors. `scale` and `zero_point` are arrays
    when the output is quantized per channel.
  - For `kernel=`: the source model's output shapes, float32, no padding.
- `model_width`, `model_height`: the model's **input** size. For a model with a
  preamble this is the size in front of the preamble, not the AIPU's input (YOLOX
  reports 640, not 320), which is what coordinate decoding needs.
- `**kwargs`: the parameters on the `Postamble`. Take the ones you need
  explicitly, and do not infer them from channel counts: `num_classes=64` and a
  64-channel DFL box tensor look the same.

`__call__` receives one positional NumPy array per model output, in output order:
`def __call__(self, x)` for a single-output model, `def __call__(self, *tensors)`
for several. It returns what the postamble graph returns, meaning the source
model's output tensors, with the same shapes and dtypes. For one output, return
the array. For several, the built-in kernels return them as separate positional
values for the next operator, which a custom kernel cannot do through a public
type; return a tuple instead, and put `op.unpack()` right after `op.load(...)` in
your pipeline.

### A NumPy kernel

A `kernel=` kernel that applies a softmax to a single-output classifier:

```python
# my_kernels.py
import numpy as np
from axelera.runtime import TensorInfo, op


class SoftmaxTail(op.Operator):
    postamble_slot = 'kernel'

    infos: list[TensorInfo]
    model_width: int
    model_height: int
    axis: int

    def __init__(self, infos, model_width, model_height, *, axis=-1, name=''):
        if len(infos) != 1:
            raise ValueError(f"SoftmaxTail reads one output, this model has {len(infos)}")
        self.infos = infos
        self.model_width = model_width
        self.model_height = model_height
        self.axis = axis
        super().__init__(name=name)

    def __call__(self, x):
        e = np.exp(x - x.max(axis=self.axis, keepdims=True))
        return e / e.sum(axis=self.axis, keepdims=True)
```

```python
from axelera.runtime import Postamble, op

model = op.load('my-model.axm', using_postamble=Postamble(kernel='my_kernels:SoftmaxTail'))
```

What each part is for:

- `postamble_slot` names the slot the kernel is written for, so `op.load` refuses
  the other slot by name. Leave it out and the kernel is not checked.
- The class-level annotations are the kernel's fields. They are what the printed
  pipeline shows. Keep the constructor keyword-only after the three positional
  arguments, and call `super().__init__(name=name)`.
- Every `Operator` subclass is registered by its snake_case class name when the
  class is defined, so the name must not collide with an existing operator.

### A C++ kernel

To run the per-frame loop in C++, build your own Python extension module (for
example with pybind11 or nanobind) and call it from the kernel's `__call__`. The
`Operator` class stays in Python: it holds the parameters, validates them against
`output_infos` in its constructor, and passes the arrays to your extension.

```python
import numpy as np
from axelera.runtime import TensorInfo, op

import my_decode_ext  # your compiled module


class MyFusedKernel(op.Operator):
    postamble_slot = 'fused_kernel'

    infos: list[TensorInfo]
    model_width: int
    model_height: int
    num_classes: int

    def __init__(self, infos, model_width, model_height, *, num_classes, name=''):
        # validate num_classes against infos here, then precompute what the loop needs
        self.infos = infos
        self.model_width = model_width
        self.model_height = model_height
        self.num_classes = num_classes
        super().__init__(name=name)

    def __call__(self, *tensors):
        return my_decode_ext.decode(
            [np.ascontiguousarray(t) for t in tensors],
            [(i.shape, i.padding, float(i.scale), int(i.zero_point)) for i in self.infos],
            self.num_classes,
        )
```

The constraints that matter:

- Your extension receives NumPy arrays: for `fused_kernel=`, the padded quantized
  NHWC buffers that `output_infos` describes; for `kernel=`, float32 in the source
  model's shapes. Pass a contiguous array if your code assumes one.
- It must return NumPy arrays in the shapes and dtypes the postamble graph would
  have produced, following the return rule above.
- The `"module:ClassName"` string is imported when `op.load` runs, so the module
  and your extension must be importable in that process (installed, or on
  `sys.path`).
- A pipeline saved with `save_axe()` stores the `Postamble` itself, the kernel
  name and its parameters, and `op.load` builds the kernel again when the `.axe`
  is loaded. So keep the parameters to plain values (numbers, strings, booleans,
  lists, dicts), and make the kernel module available wherever the `.axe` runs.
- A class passed to `Postamble` directly must be defined at module scope in an
  importable module: it is stored as its import path, so one defined in `__main__`
  or inside a function is refused.

### Refuse what you cannot do

Check the tensors you are given against what the kernel supports, in the
constructor, and raise with a message that says what to do instead. For example, a
kernel that dequantizes with one scale per tensor must refuse a per-channel output
rather than use the first element of the scale array:

```python
for info in infos:
    if np.size(info.scale) != 1 or np.size(info.zero_point) != 1:
        raise ValueError(
            "needs a per-tensor output quantization; drop the Postamble to run the onnx tail"
        )
```

Per-channel output quantization occurs in real models (a ViT classifier head can
carry 1000 scales). Refusing costs the user only the speed-up, because the default
tail dequantizes per channel correctly.

## Verify a kernel

Write the unfused arithmetic in plain NumPy and compare both on the same buffer.
This needs no device:

```python
import numpy as np
from axelera.runtime import TensorInfo, mega

# 1000 classes padded out to 1024, as the device writes them.
info = TensorInfo(
    (1, 1, 1, 1024),
    np.int8,
    padding=[(0, 0), (0, 0), (0, 0), (0, 24)],
    scale=0.125,
    zero_point=-37,
)


def reference(raw, info, num_classes):
    """depad, dequantize, reshape, softmax"""
    x = raw[tuple(slice(b, -e if e else None) for b, e in info.padding)]
    x = (x.astype(np.float32) - info.zero_point) * info.scale
    x = x.reshape(1, num_classes)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


raw = np.random.default_rng(0).integers(-128, 128, size=info.shape, dtype=np.int8)
got = mega.ClassificationPostamble([info], 224, 224, num_classes=1000)(raw)

np.testing.assert_allclose(got, reference(raw, info, 1000), rtol=1e-5, atol=1e-6)
```

On hardware, run the same input through `op.load(AXM)`, which uses the
onnxruntime tail, and through `op.load(AXM, using_postamble=...)`, and compare the
outputs. Test the refusals as well, since those are what users will hit.

## When it goes wrong

| symptom | cause |
|---|---|
| `Postamble takes kernel= or fused_kernel=, not both` | fill exactly one slot |
| `must be declared as fused_kernel=, not kernel=` | the kernel is written for the other slot |
| `runs in place of the model's postamble graph, and this model has none` | `kernel=` on a model with no graph; run the step after `op.load`, or use `fused_kernel=` |
| `is not a built-in kernel` | the bare name is misspelled; the message lists the valid ones |
| `did not resolve to a class` | the `"module:ClassName"` string is wrong, or the module is not importable when `op.load` runs |
| `cannot be named importably` | the class passed to `Postamble` is defined in `__main__` or inside a function |
| `Type name '...' is already registered` | your kernel class has the same name as an existing operator; rename it |
| `missing 1 required keyword-only argument: 'num_classes'` | the kernel requires a declared class count |
| `num_classes=... contradicts the model` | the declared count disagrees with the output tensor's unpadded channels |
| `No output tensor carries ... channels` | the declared `num_classes` or `dfl_bins` matches no output tensor's channel count |
| `cannot be told apart by width` | two outputs have the same width; declare `tensor_roles` |
| `needs a per-tensor output quantization` | the output is quantized per channel; drop the `Postamble` to run the onnxruntime tail |
| `TypeError: __call__() takes 2 positional arguments but 10 were given` | a multi-output model and a single-argument `__call__`; take `*tensors` |
| `... is a fused kernel, ... it cannot be declared` | the slot names a fused kernel, or a factory that builds one; declare its tail kernel and call `.optimized()` |
| a decline `... does not honour DecodeDetections.max_boxes_pre_nms ...` | the fused kernel does not read that parameter; leave it at its default, or let the pipeline run unfused |
| `... no longer computes what the pipeline it was folded from does` | a parameter changed after `.optimized()` to a value the fused kernel refuses; call `.optimized()` again |
| the next operator receives a tuple | a multi-output custom kernel returned a tuple; add `op.unpack()` after `op.load(...)` |
| confidences look flat, but the ranking is right | softmax applied both in the kernel and in the pipeline |
| accuracy a few points low, no error | a step that is not order-preserving is applied twice, most often a normalization or a color conversion in both the preprocessing and the pipeline |
