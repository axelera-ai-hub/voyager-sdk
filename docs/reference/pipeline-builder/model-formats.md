---
title: Model Formats
---

# Model Formats: `.axm` and `.axe`

Two file formats carry a model to the AIPU. An `.axm` is the compiled model on
its own. An `.axe` is a whole pipeline, the model included, in one file.

| | `.axm` | `.axe` |
|---|---|---|
| Holds | one compiled model | preprocessing, model, postprocessing, metadata |
| Produced by | the compiler (see [Model Compilation](../../tutorials/pipeline-builder/model-compilation.md)) | `pipeline.save_axe(...)` |
| Loaded by | `op.load('model.axm')` | `op.load('pipeline.axe')` |
| You still write | the pre and postprocessing around it | nothing, it is ready to call |
| Runs on | the AIPU | the AIPU |

Both go through the same `op.load()`, which picks the format from the file. It
takes these two and nothing else: for an ONNX model use `op.onnx_model()`, and
for a `.pt2` sidecar use `op.pt2_model()`.

> [!NOTE]
> Older documentation calls the compiled model an `.axmodel`. The compiler
> writes `.axm`, and that is the name used throughout the Pipeline Builder.

## `.axm`, the compiled model

**An `.axm` takes and returns what the source model did.** That is the property
the rest of this page rests on: the pipeline you write around an `.axm` is the
pipeline you would write around the ONNX or PyTorch model it was compiled from,
so a pipeline that was correct before compilation stays correct after it.

Holding that costs the runtime real work, all of it inside `op.load()`. The
chip is fed padded int8 in its own layout and answers in kind, so the loader
quantizes and pads on the way in, then depads, dequantizes, and restores each
output to the model's logical shape on the way out. It also runs the parts of
the network the compiler could not put on the AIPU. What reaches you is
unpadded float32 in the source model's shapes.

> [!NOTE]
> One case breaks the guarantee. An `.axm` compiled before the manifest
> recorded the original output shapes cannot be realigned, and `op.load()` warns:
> `Model <file>'s manifest states no original shape for <output>, so every output
> keeps the device's shape and may not match ONNX.` Recompile rather than
> reshaping by hand downstream.

What comes out is the model's output, not decoded results, so you supply the
stages around it:

```python
pipeline = op.seq(
    op.color_convert('RGB'),
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80),
    op.nms(iou_threshold=0.45, max_boxes=300, name='nms'),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)
```

An `.axm` is also accepted as a directory of the same content, which is the only
form the native runtime loads on Windows.

### The execution plan

The work `op.load()` does at the device boundary (quantize, reorder, pad on the
way in; depad, dequantize, reshape on the way out) is not guessed by the runtime.
The compiler decides it and states it in the `.axm` as an **execution plan**: the
host-side steps for each input and output, in the order they run, and the
preamble and postamble graphs, if any. `op.load()` builds its operators from that
plan, which is why the operators it returns differ from model to model.

Two compilers produce an `.axm`, and both work with `op.load()`:

| Compiler | Where the plan comes from |
|---|---|
| `axelera.compiler` (the axrelay backend), shown in [Model Compilation](../../tutorials/pipeline-builder/model-compilation.md) | The archive carries no plan; the runtime recovers one from the archive's manifest. Nothing to set. |
| `axelera.graph_compiler` (the axgraph backend), shown in [Quantizing for the axgraph Backend](../../user-guides/axgraph-quantization.md) | The compiler writes the plan when you compile with `emit_execution_plan=True`. |

A model with no plan the runtime can read is refused at load:

```
RuntimeError: '<file>' carries no host boundary description that this runtime can read. Rebuild the model with the compiler's emit_execution_plan enabled.
```

For an axgraph model, compile it again with `emit_execution_plan=True`. An axgraph
`.axm` built without the plan, whose boundary the runtime could still recover from
its manifest, loads with a warning that it `predates execution_plan.json` and should
be rebuilt the same way.

### Preamble and postamble: the parts that stayed on the host

Two words appear in the runtime's messages that are easy to read as something
they are not.

> A **preamble** and a **postamble** are pieces of *the model itself* that the
> compiler could not place on the AIPU, so it left them as small graphs inside
> the `.axm` to run on the host: the preamble in front of the network, the
> postamble after it. A typical postamble is the model's own decode or final
> activation.

They are not your preprocessing and postprocessing. Those are operators **you**
write around the model, in your pipeline; the preamble and postamble are inside
the `.axm`, put there by the compiler, and run whether you asked for them or
not. Which is why the shape guarantee above holds: between them and the
depad/dequantize step, an `.axm` still answers like the model it came from.

**What runs them.** By default the postamble graph runs on **onnxruntime**, or
on PyTorch when the compiler left a `.pt2` sidecar. You can name a native kernel
to run in its place when you load the model, without recompiling:
[Postambles](postamble.md) is the guide, and
[`Postamble`](api/axelera.runtime.postamble.md) the class reference. A preamble
graph can be replaced the same way: [Preambles](preamble.md) shows how to name
your own kernel for it or set its onnxruntime session.

**Or leave them out entirely.** If you cut the graph yourself before compiling,
so the trailing decode is not part of the model you hand the compiler, the
`.axm` has no postamble at all and that work becomes ordinary operators in your
own postprocessing. That is a legitimate design, and sometimes the faster one.
Which split wins depends on the model and the host, so it is worth measuring
rather than assuming.

## `.axe`, the whole pipeline

`save_axe()` writes that pipeline, the `.axm` inside it, and the metadata into
one file:

```python
pipeline.save_axe('yolov8n-coco.axe', name='YOLOv8n COCO', description='...')
detector = op.load('yolov8n-coco.axe')
detections = detector(image)
```

It is a ZIP holding a `pipeline.toml` manifest plus every model file the
manifest names:

```
yolov8n-coco.axe
|-- pipeline.toml      metadata, model files, the operator sequence
`-- yolov8n-coco.axm   every model the pipeline loads, embedded
```

`op.load()` returns the pipeline ready to call. It is still a pipeline, so a
named operator can be retuned after loading:

```python
detector = op.load('yolov8n-coco.axe')
detector.node(name='nms').max_boxes = 100
```

`info()` reads the metadata back: the name, description, task, schema version,
the input shape and layout the model declares, and the provenance if the package
records any.

### Recording what built the model

A tool that catalogs packages needs to identify one without opening the model
inside it. Pass `provenance=` and those fields go into the manifest, where a
single read reaches them:

```python
pipeline.save_axe(
    'yolov8n-coco.axe',
    name='YOLOv8n COCO',
    provenance={
        'model_tag': 'yolov8n-coco',
        'compiler_backend': 'axrelay',
        'build_key': 'sha256:...',
        'tools': {'axelera-compiler': '1.9.0'},
        'created': '2026-09-10T00:00:00+00:00',
    },
)
```

Those five fields are required. `content_hash`, `compiler_config` and
`bake_api_version` are accepted as well, and any other field is refused: a
consumer reading the table has to know what it is entitled to find there. An
optional field that is absent means unknown, never a default. Omit `provenance`
entirely and the manifest carries no such table, which `info()` reports as an
empty dict.

### What kernel ABI the models were built for

`save_axe()` also copies the kernel-info fields out of each embedded `.axm`, so a
tool can predict whether a machine will be able to load the package without first
fetching it, and `info()` can show the package's values beside the machine's.
Without this both would have to open a zip inside a zip.

```python
op.load('yolov8n-coco.axe').info()['kernel_info']
# {'revision': ['v1.8.0-rc3'], 'hw_gen': ['omega'],
#  'if_kernsup': ['1.2.0'], 'if_rtarg': ['1.0.0'], 'fw_rev': ['v1.8.0-rc3']}
```

Every field holds the distinct values found across every kernel of every model, so
you read a one-element list in the normal case, and more than one element is itself
a disagreement worth looking at: one compiler built them all. `kernels_unread`
counts any kernel whose section could not be read, and `models_unread` any model
that could not be opened at all (every model, when this install cannot read kernel
info). Neither contributes values, so an absent field means unknown.

**These are recorded, not enforced.** The loader is what refuses a package this
machine cannot run, and it does so against the kernel ABI rather than against
version equality. `fw_rev` in particular is a git-describe string rather than a
comparable version, so nothing should compare it. Firmware is a property of the
machine, not of the artifact: a package can only state which kernel ABI it was
compiled against.

A runnable end to end example of the whole round trip is
[`examples/pipeline_builder/axe.py`](../../../examples/pipeline_builder/axe.py): it saves a detection pipeline, loads it
back, reads the metadata, retunes a named operator and runs it.

## Which one to use

Use an `.axm` while you are building the pipeline, and whenever the pipeline
code lives with the application that runs it.

Use an `.axe` to hand a finished pipeline to someone else, or to another
machine, without also handing over the code that built it. Three things follow
from the whole pipeline being in the file rather than only the model:

- **It runs the pipeline you tested**, not one reconstructed from a README. The
  operator sequence and every parameter travel with it.
- **It can be optimized as a whole.** Fusion is not confined to the model: the
  preprocessing chain folds into the model's own quantize and pad step, and the
  model's output tail folds into the decode (see
  [Pipeline Optimization](optimization.md)). A receiver holding only an `.axm`
  gets whatever fusion the code they wrote around it happens to allow.
- **It says what it needs.** The manifest records the model files, the input
  shape, the task, and every operator the pipeline uses. The options given
  to `op.load` (`using_postamble`, `core_allocation`, `device_config`) are
  recorded too, and apply again when the package is loaded.

Because the second point is done on load, not on save, an `.axe` is stored
unoptimized on purpose. The next section says why, and what to call.

## Rules the `.axe` format follows

**It holds the pipeline as it was built.** `pipeline.optimized()` picks fused
kernels for the machine it runs on. An OpenCL kernel chosen on one host falls
back to software on a host with no OpenCL device, rather than the kernel that
host would have picked for itself, and `.optimized()` cannot be undone. So
`save_axe()` refuses an optimized pipeline, and the machine that will run it
optimizes it on load. **This call is not optional:** without it the pipeline
runs the unfused operator sequence the file stores.

```python
detector = op.load('yolov8n-coco.axe').optimized()
```

Retuning a named operator still works afterwards, so the order is yours.

**A field is written only when it was read.** The input shape and layout come
from the model in the package; a pipeline with no model states no shape, rather
than a default. The task comes from the pipeline's own `ax_<task>` operator, and
is empty when the pipeline does not say. The same holds for `provenance`: no
table at all rather than an invented one.

**Every operator parameter is written, default or not**, except in the three cases
under [Limitations](#limitations). A package that omitted a
parameter equal to the current default would be restored from whatever default
the *reading* release holds, so a default changed in a later release would
silently retune every package saved before it. `op.nms()` therefore writes
`iou_threshold` and `max_boxes` even though it was called with neither. TOML has
no null, so a parameter whose value is `None` is named in `params_unset` instead
of being left out. A container's parameters are written the same way:
`for_each` writes its `iter` name and `tiled` its grid. So are a postamble
kernel's: `op.load(..., using_postamble=Postamble(fused_kernel=..., num_classes=80))`
writes `num_classes` and every other parameter the kernel takes by keyword, with a
`None` named in `kwargs_unset`.

The same holds for a step you write. For a class derived from `op.Operator`, its
fields are its parameters. For a function decorated with `op.operator`, they are the
keyword arguments you construct it with, plus the default of every keyword-only
parameter you did not pass. `keep_best(k=2)` is saved with `k = 2` and loads as
`keep_best(k=2)`.

`save_axe()` fails, naming the step and the parameter, rather than write a package
that would load as something else:

- a value a `pipeline.toml` cannot hold, such as a function or a NumPy array;
- a class, enum or namedtuple defined in a script (`__main__`) or inside a
  function, one that does not resolve back to itself (a namedtuple bound under
  another name than it was given), or a step defined in a script, which no other
  process can import;
- a tuple subclass that is not a namedtuple, which a load could only return as a
  plain tuple, unless the field declares a plain tuple;
- a class step whose constructor takes a parameter that no written field of the
  same name holds (one stored under another name, in a private or `init=False`
  field, or taken as an `InitVar`), takes one by position only, or takes values
  as `*args`, because a load passes parameters back by keyword, `**kwargs` or not;
- a container whose constructor takes a parameter the container does not write;
- a `save` name on a step whose constructor cannot take it back: a function step,
  a fused operator, or a model from `op.load()`;
- any other step that, rebuilt from what the package holds, is not the same step:
  a constructor that stores a value under another name or transforms it
  (`self.a = a * 2`), or a reader of its own that ignores part of what was
  written. `save_axe()` rebuilds each step this way, a container around
  placeholder steps, and names the first parameter that differs. A model step is
  rebuilt by its own reader on load instead;
- an observer that no real step follows in the same sequence, `op.for_each()` or
  `op.tiled()` body: the last step of a body (an observer passes its input on as
  a tuple, which only the next step of that body unpacks), the whole of a body or
  of the pipeline an `op.inference_rate()` holds, or a branch of an `op.par()`;
  and an observer with a `save` name. Move it before a real step, or remove it;
- a pipeline that `.optimized()` rewrote, which holds this host's choices; save
  the pipeline as it was built;
- a package already at the path that is not writable.

These checks run only when a package is written. Fusing a pipeline's steps, or
calling `serialize()` yourself, serializes it in memory and refuses none of them,
in any thread. An observer such as `op.dumper()` is a side effect of the process
running it, so a package leaves it out only when a real step follows it in the
same sequence, `op.for_each()` or `op.tiled()` body. The save logs a warning
naming it, and the loaded pipeline returns what the saved one did, through a
direct call or a stream split at any named step.

**Every value says what it is.** A string, number, boolean, list or table is
written as itself, so a string is always loaded as the string it was saved as,
`'numpy:float32'` and `'12:30'` included. A value TOML has no type for is written
as a table that names it, so a reader in any language can parse every value from
the TOML alone:

```toml
[[operators]]
type = "my_app.steps:label"
params = { dtype = { class = "numpy:float32" }, label = { enum = "my_app.labels:Animal", member = "cat" } }

[[operators]]
type = "my_app.steps:crop"
params = { box = { tuple = [0, 1, 2, 3] }, size = { tuple = [3, 4], type = "my_app.sizes:Size" } }
```

TOML has no tuple either, so a tuple is a table too, and a namedtuple names its
type. A tuple comes back a tuple, a namedtuple its own type, and a list a list,
wherever it sits. A mapping whose keys are exactly those of a tag is written
escaped, as `{ mapping = { class = "..." } }`, so it comes back the mapping it was.

The name is the Python import path, `module:Qualified.Name`. A tag must name what
it says: a `class` tag that names a function, or an `enum` tag that names anything
but an enum, refuses the load. A built-in postamble kernel is written by
the name it is looked up by (`fused_kernel = "UltralyticsYoloPostamble"`), which
outlives the module that defines it; any other kernel is written as a tagged class,
so a package names a kernel class (one whose instances are called) and cannot name
a factory function. A `2.x` package that names its kernel by a `"module:Name"`
string, or states a field in its postamble table that this release does not read,
is refused. A model inside an `.axm` is not put in the package, so a model step that
states an `axm_path` is refused on load (a `1.x` package's is ignored, with a
warning, as its reader did). A package at schema `1.x` wrote these values and
kernels as bare `"module:Name"` strings, and those packages still load; there a
bare string loads only as a class or an enum member, the only things such a
package wrote, and a kernel is resolved when the model loads, as before, so a
factory function still works.

**Loading a package runs code it names.** Step types, tags and postamble kernels
are Python import paths: a load imports those modules, then constructs and calls
what they name. Load an `.axe` only from a source you would run code from.

**Every operator is listed with where it comes from.** `[requires]` names each
operator type the pipeline uses, once, including those in a pipeline held by a
parameter (`op.inference_rate(pipeline=...)`), as `provider = "runtime2"` for a built-in or
`provider = "python"` with the `module` that defines your own step. A reader checks
the list before it builds anything: a built-in this release does not have fails
naming it and the release to install, and a step whose module is not imported fails
naming the module. A pipeline that names an operator the list does not is not a
valid package.

**A package that cannot be rebuilt here names the release that wrote it.** The
manifest records the `axelera-rt` version of the SDK that saved the package.
Before it rebuilds anything, `op.load()` checks only what the file itself states:
that its tables have the right shape, that its schema major version is one this
release reads, and that this release has every operator `[requires]` lists. It
compares no release, provenance or kernel ABI; it tries the rebuild. A damaged
table, or a step the `[requires]` list does not name, is a damaged file and fails
as such. When the rebuild fails, the schema major is newer, or this release lacks
a built-in operator the list names, the error names the release that wrote the
package. Where a release difference explains the failure
(a `TypeError`, `ValueError`, `KeyError`, `AttributeError`, `ImportError` or
`NotImplementedError` from the rebuild), it says what to install, unless there is
nothing to name: a package written by the release that is running, or one that
records no release or an empty one, says so instead. Any other failure names both
releases and no remedy, and an `OSError` or `MemoryError`, which no release
changes, is raised as it is. For example, if a later release
1.11.0 added a parameter `merge_overlapping` to `op.nms()`, a package it saved
fails on 1.10.0 with:

```
detector.axe could not be rebuilt here: TypeError: Nms.__init__() got an
unexpected keyword argument 'merge_overlapping'. The package was written by
axelera-rt 1.11.0 and this process runs 1.10.0; install 1.11.0 to load it.
```

A value of the wrong type for its field's declared type (an `int`, `float`, `str`,
`bool`, tuple, enum or class) fails the same way. `save_axe()` refuses such a value
first, naming the step and the parameter, so a package that saves also loads; a
`1.x` package is not checked, and loads as it did. A package from another release
that does rebuild loads, and logs a warning naming both releases, because a
parameter whose meaning changed between them would not show otherwise.

That is deliberately the whole compatibility story. An operator gaining a
parameter, losing one, or being renamed is an ordinary code change, and no version
number in the manifest could usefully describe it; the question anyone who hits it
asks is what to install, and the release answers that because it pins every
component exactly. Only releases are supported pairs: where either side is an
internal build off a branch, the message says so rather than naming a version that
was never published.

The `schema_version` is a separate and much slower-moving thing: it describes the
*shape* of `pipeline.toml`, the tables it has and how they nest. It reads `2.0`
because this release adds `params_unset`, `[provenance]`, `[kernel_info]`,
`axelera_rt_version`, the tagged values and the full `[requires]` list. Packages
written at `1.0` still load. A `2.0` package does not load on a release that reads
only `1.0`.

**A minor version only adds what an older reader may ignore.** A reader decides
from the file alone:

- A newer major version is refused, naming the release to install.
- A newer minor version is read. It may add an optional top-level table or key,
  which an older reader ignores without changing any result.
- A field on an operator is never ignorable. A reader refuses a package that
  states an operator field it does not read, naming the operator and the field and
  the release to install, rather than rebuild the step without it. The fields every
  step has (`type`, `name`, `save`, `params`, `params_unset`) are read by the
  shared reader; the rule covers what a step's own writer adds. Anything that
  changes what an existing operator does is a new parameter, which an older reader
  refuses the same way, or a new major version. A `1.x` package predates the rule:
  such a field is logged as a warning and the step is rebuilt without it, as before.

## Limitations

- **A custom operator needs its module on the far side.** Your own operator is
  saved like any other, and the manifest records which module defines it, but
  the operator registry is per process: the process that loads the file must
  import that module first. `save_axe()` warns and names them at save time, and
  the load fails with the module name rather than an unknown operator type. An
  anonymous operator (`op.operator(lambda x: x)`) cannot be saved at all.
- **Your operator is saved under its full address.** An operator you define is
  named `module:Name` in the file (`my_app.steps:keep_best`), so it cannot clash
  with another module's or with a built-in operator. One defined
  inside a function is named by that path too, so the loading process must call
  the same function first; a load without it names the function to call. A package saved by an older release named it by its
  short name only; loading one says what the operator is called now, and saving
  the pipeline again fixes it.
- **One name per model file.** Two models whose paths differ but whose file
  names match cannot be packaged together, because a pipeline refers to a model
  by that name. `save_axe()` refuses and names both paths.
- **A `.pt2` sidecar is not embedded.** A pipeline holding an `op.pt2_model`
  saves without complaint and the manifest describes it, but the file itself is
  not put in the archive, so the package only loads where that file already is.
- **Not byte-reproducible.** The manifest records when it was written, so saving
  the same pipeline twice produces different bytes. Identify a package by the
  model inside it, not by a hash of the file.
- **Every load extracts.** Loading writes the embedded models to a temporary
  directory, which lives as long as the loaded pipeline. Loading one package N
  times costs N copies on disk.
- **Schema versions.** The `.axe` schema is at version 2.0. A file whose major
  version is newer than the runtime refuses to load; a newer minor version warns
  and is read under the rule above. So a package saved by this release does not
  load on a release that reads only 1.0 (axelera-rt 1.9 and earlier). To use the
  pipeline there, build and save it with that release.
- **Three kinds of parameter are not written.** A function step's
  positional-or-keyword default is written only when you pass it, because the
  pipeline may feed it by position. A default with no TOML form, such as a function
  or a NumPy value, is not written; the step or kernel supplies it on load. And
  what a class step takes through `**kwargs` and keeps outside its fields is not a
  field, so it is not written. A default of the first two kinds that changes in a
  later release changes what such a package runs.

## See also

- [Model Compilation](../../tutorials/pipeline-builder/model-compilation.md) for producing an `.axm`.
- [Pipeline Optimization](optimization.md) for what `.optimized()` does after a load.
- [Pipeline Overview](pipeline-overview.md) for building the pipeline you save.
- [Inference operators](api/axelera.runtime.op.inference.md) for `op.load`,
  `op.onnx_model` and `op.pt2_model`.
