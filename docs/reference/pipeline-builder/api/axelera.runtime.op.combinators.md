---
title: "axelera.runtime.op.combinators"
---
# `axelera.runtime.op.combinators`


Pipeline combinators for composing operators.

Building blocks for constructing inference pipelines:

- Seq: Sequential composition - execute operators in order, piping output to next input
- Par: Parallel execution - run multiple operators on same input, return tuple of results
- ForEach: Collection iteration - apply operators to each element in a list
- Pack: Collect positional arguments into a single tuple
- Unpack: Mark a tuple for argument unpacking to the next operator
- Itemgetter: Extract an element from a tuple by index (like operator.itemgetter)
- InferenceRate: Run a pipeline on one frame in N, or at most F times a second, and
  return the last result on the frames in between
- Observer: Call a function on the values passing through, and pass them on unchanged
- identity: Pass input through unchanged
- constant: Always return a fixed value regardless of input

## Summary

| Name | Description |
|------|-------------|
| [Seq](#seq) | Sequential operator that executes operators in order, piping output to next input. |
| [Par](#par) | Parallel operator that executes multiple operators with same input, returns tuple. |
| [ForEach](#foreach) | Apply operators to each element in a collection, preserving the original collection. |
| [Pack](#pack) | Collect positional arguments into a plain tuple. |
| [Unpack](#unpack) | Mark a tuple or list for argument unpacking to the next operator. |
| [Itemgetter](#itemgetter) | Extract element by index from a tuple value (like `operator.itemgetter`). |
| [InferenceRate](#inferencerate) | Run `pipeline` on one frame in `every`, and return the last result in between. |
| [Observer](#observer) | Run a side-effect callback on inputs and pass them through unchanged. |
| [identity](#identity) | Return the input unchanged. |
| [constant](#constant) | Return the given constant value. |

---

### Seq

**Alias:** `seq`

Sequential operator that executes operators in order, piping output to next input.

**Input:** Any - accepts whatever the first operator in the sequence accepts.

**Output:** Any - returns whatever the last operator in the sequence returns.

**Examples:**

```python
# Image preprocessing pipeline
op.seq(
    op.letterbox(640, 640),
    op.totensor(),
    op.normalize(mean=[...], std=[...]),
)
# Input: np.ndarray (H, W, C) -> Output: np.ndarray (C, H, W) normalized

# Full detection pipeline
op.seq(
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco'),
    op.decode_detections(...),
    op.nms(),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)
# Input: np.ndarray (H, W, C) image -> Output: list[DetectedObject]
```

**Methods:**

#### copy

```python
copy() -> Seq
```

Return an independent copy of this pipeline with its own DMA buffer pools.

Every operator is copied so per-run buffer wiring (which sets each op's
`output_pool`) never collides between copies. Stateless operators
(color_convert, letterbox, decode_detections, and so on) and containers
are shallow-copied, which preserves their concrete type and read-only
config verbatim: a `LoadedSeq` keeps its file/model_width/model_height/
output_shapes_original, a Par/ForEach keeps its tuple builder, and any
applied preprocess fusion is carried over unchanged. Only the inference
operator (`AxRuntimeModel`, the sole owner of DmaBufPool/allocator state)
is rebuilt, so each copy gets its own buffer pools and can run concurrently
without shared state. The model itself is cached by path, so the AIPU cores
are still shared between copies.

Use this when running the same pipeline topology on multiple sources in
parallel via `scheduler.current().as_available(streamables)` or
`scheduler.current().round_robin(streamables)`.

Example:

    pipeline = op.seq(op.letterbox(640, 640), op.load('model.axm'), ...)
    pipelines = [pipeline.copy() for _ in sources]

#### optimized

```python
optimized(policy: str | None = 'inherit') -> Seq
```

Return a new Seq with the registered fusions applied.

The pipeline is lowered to flat blocks first, so the result does not depend
on how it was grouped. Children are deliberately not optimized ahead of the
parent: that would settle a preprocess before the parent had seen the model
it feeds, and the driver reaches the same result on a later pass anyway. This
Seq is never modified; with fusion off, it is itself the result, since nothing
was rewritten.
Optimizing part of a pipeline, appending more operators and optimizing again
gives the same operators and declined fusions as optimizing the whole pipeline
in one go, as long as both runs use the same policy, with three exceptions: a
conversion appended after a kernel that already converts stays a separate
operator, even where optimizing in one go would fold it into the kernel; a
conversion appended after a kernel and next to a later resize folds into the
resize's kernel, where optimizing in one go folds it into the first; and a part
that converts after its resize, optimized before the model it feeds is
appended, folds the conversion into the resize's kernel, where optimizing in one
go folds it with the steps in front of the model into the model's preamble
kernel, so that fold declines. A part optimized under another policy keeps the
kernel it was lowered to, and the mismatch is reported.
`policy` selects the preprocess fusion kernel: a mode ('auto' picks per
target capability, 'none' returns the raw op sequence) or a kernel name
to force it (see `optimizer.policies()` for the live vocabulary).
'inherit' (default) keeps the policy already in effect (default 'auto');
None is v1.8's deprecated spelling of it.

#### save_axe

```python
save_axe(path: str, *, name: str = '', description: str = '', task: str = '', provenance: dict[str, Any] | None = None) -> None
```

Save this pipeline as an .axe file.

An observer is left out of the package, with a warning naming it, only when a
real step follows it in the same sequence, for_each or tiled body; anywhere
else the save refuses it, naming it.

The archive is written to a staging file beside `path`, flushed to disk
and then renamed over it, so a failed save leaves a package already there
as it was. The directory must therefore be writable and the name about 42
characters shorter than the file system allows. A package at `path` keeps
its permissions, but not its owner or extended attributes, and a hard link
to it keeps the old content.

**Args:**

- **path**: Output path (must end in .axe)
- **name**: Human-readable pipeline name
- **description**: Pipeline description
- **task**: Task type ('detection', 'classification', etc.). Taken from the pipeline's own `ax_<task>` result operator when not given.
- **provenance**: What built the model, for a store or a reporting tool that has to identify this package without opening the model embedded in it. Requires `model_tag`, `compiler_backend`, `build_key`, `tools` and `created`; `content_hash`, `compiler_config` and `bake_api_version` are optional and an absent one means unknown. Only the pipeline knows its own operators, and only the caller knows what compiled the model, so this cannot be derived here.

**Raises:**

- **ValueError**: If path doesn't end in .axe
- **ValueError**: If the pipeline has been optimized, or holds two models whose file names collide
- **ValueError**: If `provenance` lacks a required field, carries a field that is not one of the known ones, or holds a value TOML cannot hold
- **ValueError**: If a step holds a parameter the package could not give back as it is, naming the step and the parameter. Each step is rebuilt from what the package would hold and compared with itself, so a constructor that stores, reads or transforms a value differently is refused too.
- **FileNotFoundError**: If a referenced model file doesn't exist

**Example:**

pipeline = op.seq(
    op.letterbox(640, 640),
    op.totensor(),
    op.load('yolov8n.axm'),
    op.decode_detections(algo='yolov8', num_classes=80, name='decode'),
    op.nms(iou_threshold=0.45, name='nms'),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)
pipeline.save_axe('yolov8n-coco.axe', name='YOLOv8n COCO', task='detection')

#### close

```python
close() -> None
```

Give back the AI cores this pipeline's models hold, for the next model.

A model keeps its share of the cores until a pipeline that runs it is
closed, so a second model run later in the process gets only its own share
unless the first pipeline was closed (or run in `with pipeline:`). A
pipeline dropped without closing keeps its share for good. No core is
switched by closing. Any operator run on its own, such as a `Par` or a
bare model, closes the same way.

Closing releases the models this pipeline runs, wherever else they are
used. A pipeline running one of them, this one again included, takes its
share back: `stream()` on its next frame and `batch()` on its next call.
A direct call does not; once its model holds no core, it runs unregistered.

Closing walks the pipeline's operators and every attribute of each, through
lists, tuples, sets and dicts, so a stage an operator keeps for itself is
released too; so is a pipeline handed to one, until it next runs. The walk
cannot reach a stage held only in a closure, a global or module-level cache,
or an object that is not an operator; one built inside `__call__` and not
kept; or one built after the close. Keep such a stage on an attribute of
the operator, or close it yourself.

#### batch

```python
batch(*inputs: tuple[list[Tensor] | Tensor, ...]) -> list[Any]
```

Process a batch of inputs through the sequential operators.

**Args:**

- ***inputs**: Multiple input items to process as a batch.

**Returns:** `list[Any]`: A list of results corresponding to each input item.

#### stream

```python
stream(source, *, frame_callback=None, split_at: str | None = None, max_in_flight: int | None = None, queue_depths: list[int] | None = None, hardware_decoder: bool | None = None)
```

Run this pipeline over the frames of `source`, yielding `(input, result)`.

Forwards to the current scheduler (see `scheduler.current`); frames are
pipelined across the available AIPU cores. `max_in_flight` bounds how many
frames may be in flight at once (`None` -> four per AIPU core, deeper than
the core count); results are yielded in source order.

**Args:**

- **source**: a path/URL string, or a `cv` reader yielding frames.
- **split_at**: optional `name` of the operator at which to split this pipeline into a preprocessing prefix (that operator and everything before it) and a main tail (everything after it). Name the split operator explicitly, e.g., `op.perspective(..., name='undistort')` then `stream(..., split_at='undistort')`. The prefix runs in the thread driving the stream and its output feeds the main tail, so the preprocess runs exactly once per frame. The split point must be before the first `op.load` (inference) operator. `ValueError` is raised if no operator has that name, if it is the last operator (empty main tail), or if it is at or after the first `op.load`.
- **frame_callback**: optional `frame_callback(frame)` callback fired after each frame has been run through the preprocessing prefix (when `split_at` is given) and before inference is submitted. `frame` is the preprocessed, display-ready image (or the raw decoded frame when `split_at` is `None`). Useful for forking a low-latency display path without waiting for inference results. The callback runs synchronously on the thread driving the stream, in the frame's critical path: no further frame is preprocessed or submitted to inference until it returns, so a slow callback throttles the whole pipeline. Keep it light and fast: a handful of cheap operations such as handing the frame to a display, or pushing it onto a queue. Do not do heavy work (large copies, encoding, resizing) or block (locks held under contention, synchronous disk/network I/O, `time.sleep`); offload any such work to your own thread and return immediately. Treat `frame` as read-only and short-lived: on the threaded path it is the same object handed to inference, and a raw decoded frame may be a view into a recycled decoder buffer. Copy it if you need to keep it beyond the call.
- **max_in_flight**: in-flight window; `None` uses four per AIPU core, `1` runs inline in the calling thread (handy for debugging).
- **queue_depths**: if given, appended with the source's decode queue depth right after each pull, when the source exposes `queue_depth()`.
- **hardware_decoder**: when `source` is a path, passed to `cv.create_source` (`None` lets the runtime decide, `True` / `False` force it). Refused for a source that is already open, whose decoder is chosen.

**Returns:** A generator of `(input, result)` pairs.

---

### Par

**Alias:** `par`

Parallel operator that executes multiple operators with same input, returns tuple.

**Input:** Any - the same input is passed to all parallel operators.

**Output:**

tuple or NamedTuple - if all operators have names, returns NamedTuple
with named fields; otherwise returns regular tuple.

**Examples:**

```python
# Run two classifiers on same image
op.par(
    op.seq(op.load('age-model', name='age'), op.ax_classification(...), op.top_k(k=1)),
    op.seq(
        op.load('gender-model', name='gender'),
        op.ax_classification(...), op.top_k(k=1)
    )
)
# Input: np.ndarray
#   -> Output: NamedTuple(age=list[Classification], gender=list[Classification])

# Parallel processing in cascade
op.for_each(
    'results',
    op.crop_roi(property='bbox'),
    op.par(
        op.seq(..., name='classifier1'),
        op.seq(..., name='classifier2'),
    ),
)
```

---

### ForEach

**Alias:** `for_each`

Apply operators to each element in a collection, preserving the original collection.

**Data-flow:**

1. Receives a collection (list) from the previous operator
2. Applies the contained operators to EACH element
3. Returns NamedTuple(original_collection, processed_results)

The original collection is passed through unchanged, allowing you to align
results with their inputs (e.g., match classifications back to detections).

**Args:**

- ***operators**: First positional string (optional) names the OUTPUT collection. Remaining items are the operators to apply to each element.
- **iter**: Name for the INPUT collection in the result tuple. Default: 'input' Auto-inference: When used in op.seq(), automatically inherits the name from the previous operator if it has one.
- **name**: Alternative way to specify output name (keyword-only).
- **save**: Frame-context key the result is stored under, read back from `fc.saved`. 'letterbox', 'resize' and 'decoder_output' are refused: the runtime writes and reads those records itself.

**Returns:**

NamedTuple with two fields:
- Field 1 (input): The original collection (named by iter parameter)
- Field 2 (output): List of processed results (named by first positional arg or name)

**Examples:**

```python
# Basic usage - input collection named 'input' by default
op.seq(
    op.ax_detection(...),  # Outputs list of DetectedObject
    op.for_each(
        'classifications',  # Output field name
        op.crop_roi(),
        op.color_convert('RGB'),
        op.resize(size=256),
        op.center_crop(224),
        op.to_tensor(),
        op.normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        op.load('resnet50-imagenet.axm'),
        op.softmax(),
        op.ax_classification(class_id_type=op.ImagenetClasses),
    ),
)
# Result: NamedTuple(input=[DetectedObject, ...], classifications=[Classification, ...])

# Custom input field name - explicitly specify iter parameter
op.seq(
    op.filter(class_ids=[op.CocoClasses.person]),  # Outputs filtered persons
    op.for_each(
        'ages',             # Output field name
        op.crop_roi(),
        op.resize(width=224, height=224),
        op.to_tensor(),
        op.load('age-classifier.axm'),
        op.ax_classification(class_id_type=AgeClasses),
        iter='persons',     # Input field name (must be explicit!)
    ),
)
# Result: NamedTuple(persons=[DetectedObject, ...], ages=[Classification, ...])

# Access results
result = pipeline(img)
for detection, classification in zip(result.input, result.classifications):
    print(f"{detection} classified as {classification}")
```

**Constructor:**

```python
__init__(*operators, iter: str | None = None, name: str = '', save: str = '')
```

---

### Pack

**Alias:** `pack`

Collect positional arguments into a plain tuple.

Opposite of `unpack()`. Takes `*args` and returns them as a regular tuple
(not marked for unpacking), so the next operator receives one single value.

**Examples:**

```python
# An unnamed Par's results are unpacked; pack collects them back into a tuple
op.seq(
    op.par(op.process_a(), op.process_b()),  # -> result_a, result_b (unpacked)
    op.pack(),                                # -> (result_a, result_b) plain tuple
    op.final_combiner(),                      # receives one tuple
)

# Common pattern: pack + itemgetter to extract from unpacked args
op.seq(op.pack(), op.itemgetter(0))   # accepts arbitrary number of args,
                                      # returns the first one
```

---

### Unpack

**Alias:** `unpack`

Mark a tuple or list for argument unpacking to the next operator.

Takes a single value. If it is a tuple or list, marks it so that the
pipeline passes its elements as separate positional arguments
to the next operator. Non-sequence values pass through unchanged.

This is a pure type-cast (like `std::move` in C++): it does not call
or wrap another operator.

**Examples:**

```python
# decode_segmentation returns (detections, protos) as a plain tuple.
# unpack() marks it so the next operator receives two separate args.
op.seq(
    op.decode_segmentation(algo='yolov8', num_classes=80),
    op.unpack(),
    op.par(
        op.seq(op.pack(), op.itemgetter(0), op.nms()),
        op.seq(op.pack(), op.itemgetter(1)),
    ),
)
```

**Note:**

Only needed when an operator returns a plain tuple that should be
unpacked. An unnamed `Par` already unpacks its results automatically.

---

### Itemgetter

**Alias:** `itemgetter`

Extract element by index from a tuple value (like `operator.itemgetter`).

**Examples:**

```python
op.itemgetter(0)                                    # (a, b) -> a
op.seq(op.itemgetter(0), op.nms())                  # (det, protos) -> nms(det)
op.par(op.itemgetter(1), op.itemgetter(0))          # (a, b) -> (b, a)

# To extract from positional args, compose with pack:
op.seq(op.pack(), op.itemgetter(0))                 # a, b -> (a, b) -> a
```

**Constructor:**

```python
__init__(index: int | slice)
```

---

### InferenceRate

**Alias:** `inference_rate`

Run `pipeline` on one frame in `every`, and return the last result in between.

The caller always gets something to draw, so a frame that misses inference is
still a frame that can be presented.  That is the whole difference from
dropping: the rate the model runs at changes, the rate the video plays at does
not.  A gate here decides only whether the model runs; it never decides whether
a frame is shown.

Rate is set one of two ways, and passing both is an error:

* `every=N` runs the pipeline on one frame in N.  Deterministic, and the
  delivered rate is exactly the source rate over N because no clock is read.
* `target_fps=F` runs the pipeline at most F times a second, for a caller that
  must track wall time rather than frame count (an unpaced or variable-rate
  source).  The deadline advances by one period per inference rather than
  restarting from the current time, so the delivered rate does not drift below
  the target by a whole inter-frame gap.

`inferred` and `held` count the two outcomes, so the achieved rate is
attributable the way `VideoSource.dropped` is for the source.

Drives one stream from one thread.  The decision needs frames in source order
and a single writer, and neither holds inside `Scheduler.stream`'s worker pool,
so a second caller raises rather than quietly returning a result from the wrong
frame.  Under `stream` use `max_in_flight=1`, or give each stream its own
instance.

**Args:**

- **pipeline**: The pipeline to rate-limit. `None` gates nothing and returns the frame itself, which is useful to count without running a model.
- **every**: Run the pipeline on one frame in `every`. 1 (the default) runs it on every frame.
- **target_fps**: Run the pipeline at most this many times a second, instead of counting frames.

**Examples:**

```python
Detection every frame, segmentation every sixth, both drawable on every
frame, with no change to `Par`::

    pipeline = op.par(
        op.inference_rate(pipeline=detections, every=1),
        op.inference_rate(pipeline=segments, every=6),
    )
    for img in source:
        dets, segs = pipeline(img)
        vis(img, dets, segs)  # never empty, so every frame is drawable

A manual loop that draws every frame with boxes at most 6 frames old::

    gate = op.inference_rate(pipeline=detections, every=6)
    for img in source:
        vis(img, gate(img))
    print(f'inferred on {gate.inferred}, held {gate.held}')
```

**Constructor:**

```python
__init__(pipeline: Seq | Par | None = None, every: int = 1, target_fps: float | int | None = None)
```

**Properties:**

- **`children`** (`list[Operator]`): The nested pipeline, so `_reduce_ops` times its operators and not this one.

**Methods:**

#### optimized

```python
optimized(policy: str | None = 'inherit') -> InferenceRate
```

Return a gate over the optimized nested pipeline.

A gate on its own is one operator, so this is what `.optimized()` on it means;
inside a pipeline the optimizer reaches the nested pipeline itself, through
`with_pipeline`.

#### with_pipeline

```python
with_pipeline(pipeline: Seq | Par | None) -> InferenceRate
```

Return a new gate with the same rate and name over `pipeline`.

The optimizer rebuilds the gate through this rather than mutating it, because
the authored gate may be shared with another pipeline.  The new gate starts
with fresh counters and no held result.

#### serialize

```python
serialize() -> dict[str, Any]
```

Serialize the nested pipeline as a spec, the way a container does.

The generic field walk would put the live `Seq` in `params`, which no writer
can encode.

---

### Observer

**Alias:** `observer`

Run a side-effect callback on inputs and pass them through unchanged.

The callback gets the step's inputs as positional arguments, and what it returns
is ignored. An observer is left out of a saved package, with a warning, since its
callback belongs to the process that runs it.

**Args:**

- **observer**: The callback. Its name, when it has one, names the step.

**Examples:**

```python
shapes = []
op.seq(
    op.letterbox(640, 640),
    op.observer(observer=lambda x: shapes.append(x.shape)),
    op.to_tensor(),
)
```

**Constructor:**

```python
__init__(observer: Callable[..., Any])
```

---

### identity

```python
identity(x)
```

Return the input unchanged.

---

### constant

```python
constant(*args, value) -> Operator
```

Return the given constant value.
