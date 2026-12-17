# Model recipes

Model recipes are standalone Python scripts for selected Model Zoo models. They
show how to compile a model with either backend (the established `axrelay`
path, or the newer torchao + graph-compiler `axgraph` path), and how to wire the
compiled artifact into a high-efficiency end-to-end pipeline in just a few
lines with Pipeline Builder.

> **Beta.** `axelera-zoo` 0.9.0 is a beta release. The `axzoo` commands, the model
> configs and the generated recipes can still change in a later release.

A recipe never needs `axelera-zoo`. Everything the catalog knew about the
model, the compiler configuration, the weight URL and checksum, and the
calibration source, is baked into the file as a literal, so the recipe *is*
the resolved catalog entry. Once you have it, the catalog is out of the
picture:

| Command | Requires |
|---|---|
| `python yolov8n_coco_axrelay.py --build` | `axelera-compiler` |
| `python yolov8n_coco_axrelay.py --run <input>` | `axelera-runtime` |
| `python yolov8n_coco_axrelay.py --benchmark <input>` | `axelera-runtime` |
| `python yolov8n_coco_axrelay.py --eval` | `axelera-evalsuite`, `axelera-runtime` |

`--run`, `--benchmark` and `--eval` load the `.axm` the last build wrote. The
build leaves `<model>.axm.stamp.json` beside it, stating what it was built from:
the recipe file, `shared/assets.py` and `shared/passes/`, the `AXZOO_*` build
settings, the content of the source weight `load_source()` returns (and of each
external data file an ONNX source names, beside the path the compile reads), the
content of any quantized model an axgraph
build resumes from, the versions of `axelera-compiler`, `axelera-graph-compiler`,
`axelera-axol`, `axelera-codegen`, `torch` and `torchao`, and the content of the
`.axm` itself. A file is stamped only when the build reads it: an axgraph build
that resumes from a quantized model (`--mode compile`, or `AXZOO_QUANTIZED_MODEL`)
never reads the source weight, so it is neither fetched nor checked then. While
all of these match, the verb reuses the build and says so. When one differs, or
there is no build yet, it compiles first, which needs the compiler this recipe
builds with (`axelera-compiler` for axrelay, `axelera-graph-compiler` for
axgraph), and prints what changed. `--build` always compiles, and `--axm <path>`
runs a file as it is. A verb of an axgraph recipe refuses
`AXZOO_BUILD_MODE=quantize`, which writes a quantized model where the `.axm` goes.

The stamp also keeps each file's size and modification time, so a check reads
only a file whose size or time changed: a run with nothing changed reads no weight
and no archive, and does not call `load_source()` (whose fetch checks the md5 of
the whole cached weight) while the recipe and the `AXZOO_*` settings are as
stamped. A copy to another machine gets new times, so it is read once and still
matches by content.

The stamp does not see these, so pass `--build` after changing one:

- an editable compiler checkout, which keeps one version string across commits;
- onnxruntime;
- the axelera-rt preprocess that calibration runs through;
- the calibration device (CUDA or CPU, and CUDA_VISIBLE_DEVICES);
- the images inside a CALIBRATION_DIR (only its path is part of the recipe);
- external data on ONNX Constant-node or subgraph tensors (only main-graph
  initializers are stamped);
- the unpinned packages a compile pulls in (axelera-tvm, axelera-qtoolsv2, onnx,
  onnxscript and the like);
- compiler environment variables (AXELERA_*), which can change the compiled
  output;
- two builds of one recipe at once into one output path, which race on the
  archive and its stamp;
- a recipe with no source and no eval leg, which rebuilds on every run;
- the AXZOO_* settings, stamped for every backend, so one the backend ignores
  can cost a rebuild;
- a file whose mtime is in the future, which is hashed on every run;
- axzoo build, which writes no stamp, so the first verb on its .axm builds
  again.

An `.axm` made by `axzoo build` runs as it is with `--axm <path>`. The stamp
records the inputs as they were when the build started, so an input saved while
a build runs makes the next run rebuild. On a machine where the compiler this
recipe builds with cannot be imported, which cannot rebuild, only the `.axm` is
checked against the stamp: no input is read, and the verb says the build was not
checked against its inputs and that `--build` needs that compiler. An `.axm`
with no stamp, or one its stamp does not describe, is refused there with a
message naming `--axm <path>`.

Only `--eval` needs more, and what it needs is the evaluation suite, not the
zoo: the evaluators, the datasets and the ground truth live in
`axelera-evalsuite`. Without it installed, `--eval` stops and names the
package rather than failing on an import; every other command is unaffected.
If you score the pipeline in your own eval harness, you never install it.
Downloading the weights the recipe names is a cached fetch with a checksum,
not a catalog lookup.

What a vision recipe does NOT repeat is the part that is the same in all of
them. The command line, the weight download and the accuracy legs live in
[`shared/`](shared/), which ships beside the recipes and travels with a fork.
So a recipe reads as this model: its preprocess, its pipelines, and the
compiler call that builds it.

## Measure accuracy

`--eval` scores one leg and prints its metrics:

```
$ python detection/yolov8n_coco_axrelay.py --eval
Evaluating COCO (aipu): 5000 samples
yolov8n-coco COCO/val on aipu (preprocess: auto): mAP_box=<value>, mAP50_box=<value>, ...
key metric: mAP_box
```

That is the compiled model on the device. On its own it cannot tell you whether
a low number came from the model, the dataset, the pipeline, or from
quantization and compilation. `--engine host` answers that: it runs the fp32
weight the build consumes, on this machine, through the same preprocess,
decode tail, dataset and evaluator.

```
$ python detection/yolov8n_coco_axrelay.py --eval --engine host
Evaluating COCO (host): 5000 samples
yolov8n-coco COCO/val on host (preprocess: auto): mAP_box=<value>, ...
```

The difference between the two is what deployment cost, and nothing else. Each
run reports one engine, so run the verb twice for the pair; `--engine host`
needs no `.axm` and so no compile, which means you can take the reference
before you build. Add `--frames N` for a quick check, remembering that a split
stored in class order is truncated rather than sampled, and `--data-root DIR`
to point at your own copy of the dataset.

`preprocess:` on those lines is the second axis of the number. `--run`,
`--benchmark` and `--eval` all fuse the preprocess by default (`--optimize auto`),
which replaces the declared resize with an OpenCL or SIMD kernel, so the reported
figure is what you deploy. That kernel moves pixels and can move the metric. To
score the op sequence this file declares instead, name the policy:

```
$ python detection/yolov8n_coco_axrelay.py --eval --optimize none
yolov8n-coco COCO/val on aipu (preprocess: none): mAP_box=<value>, ...
```

Both figures are valid and they are not the same measurement, which is why the
line says which one it is.

If you would rather not run the recipe at all, `axzoo eval` takes the same two
legs from the packaged config and reports them in the same shape:

```
$ axzoo eval yolov8n-coco --engine host
$ axzoo eval yolov8n-coco --engine aipu
```

Both front doors call the same evaluator on the same dataset through the same
pipeline, so their numbers are comparable with each other. The Model Zoo's
published accuracy data was taken with `--optimize none`; pass it to compare
against those numbers.

The Model Zoo remains the source of truth for supported models, benchmark
numbers and accuracy data. The YAML pipeline flow (`deploy.py`, `inference.py`,
YAML network files and `InferenceStream`) is deprecated. Build new
applications with a recipe and the Pipeline Builder, and move an existing YAML
pipeline to them: see
[Moving from YAML pipelines](../docs/reference/pipeline-builder/README.md#moving-from-yaml-pipelines).
Batched builds are not available in the Pipeline Builder yet, so a model that
the YAML flow runs as a batch-2 or batch-4 build runs slower on it. Many
classifiers and some detectors are built that way: their network YAML sets
`max_compiler_cores` above 1.
Models that are only available through `axgraph` (ViT classifiers, DINOv2
segmentation) run only on the Pipeline Builder.

Recipe coverage is expanding: every model currently released only as a YAML
definition is on track to get a recipe here too, so "selected" above will
eventually mean the full Model Zoo catalog.

## Choose a workflow

Most application developers can work directly from a recipe. Model Zoo partners,
distributors, FAEs, and support teams may also want to learn the `axzoo` config
system because it helps manage model catalogs, regenerate recipes, reproduce
customer builds, and maintain long-lived model variants.

### Copy and adapt a recipe

Use this path when an existing recipe is close to your model architecture or
pipeline.

1. Copy a vision recipe anywhere, for example
   [`detection/yolov8n_coco_axrelay.py`](detection/yolov8n_coco_axrelay.py),
   together with [`shared/`](shared/). The destination doesn't matter, but the
   two travel together: the recipe declares the model, and `shared/` holds what
   every recipe does the same way (the command line, the asset fetch, the
   accuracy legs). The few recipes that declare `PRE_COMPILE_PASSES` also read
   those rewrites from [`shared/passes/`](shared/passes/), so copy
   that directory alongside too. `axzoo fork --script` does all of it for you,
   and a recipe copied without `shared/` says so and names the directory.
2. Point `load_source()` at your exported `.onnx` or `.pt2` file.
3. Replace `CALIBRATION_DIR` with 100 to 400 images representative of your
   deployment scene, drawn from your training set or a held-out calibration/
   validation split.
4. Update `preprocess` so calibration and runtime inference use the same image
   transforms.
5. Adjust the compiler configuration and, when useful for checks, update
   `build_pipeline(axm_path)` for your model's post-processing and task type.
6. Run the recipe directly:

   ```bash
   python my_model_axrelay.py --build
   python my_model_axrelay.py --benchmark input.mp4
   ```

The `--run`/`--benchmark` path uses the recipe's Pipeline Builder graph, the
pipeline you build your application on. The published Model Zoo performance
numbers were measured with the YAML pipeline flow, so `--benchmark` does not
reproduce them exactly.

A semantic-segmentation recipe ends its Pipeline Builder graph at the class
map, as every other task ends at its result, so `--run` shows the segmentation
and `--eval` scores that same class map.

### Generate an editable recipe with `axzoo fork`

Use this path when you want a clean standalone script generated from the packaged
zoo configuration installed with `axelera-devkit`.

```bash
axzoo fork detection/yolov8n_coco --script
```

`axzoo fork --script` regenerates the recipe from the installed `axelera-zoo`
package and writes an editable copy into your current directory. This is useful
when you want the current template for your installed SDK version, need to choose
a backend or weight format, or do not want to copy from the source tree by hand.

### Use recipes as AI reference material

You can also ask an AI coding assistant to build a script for your model using
the released recipes as reference material. Point it at the closest recipe and
ask it to adapt the source loading, calibration, preprocessing, compiler config,
and optional `build_pipeline(axm_path)` check path for your model.

Review the generated script before running it. In particular, check that
calibration uses representative data, preprocessing matches runtime inference,
and the pipeline post-processing matches the model outputs.

## How to read a recipe

Each recipe follows the same broad structure:

| Section | What to look for |
| --- | --- |
| Provenance block | The packaged model, upstream framework, weight source, and license. |
| `preprocess` | The runtime image transforms; calibration uses this same sequence. |
| `build_pipeline(axm_path)` | The readable Pipeline Builder graph used for run/benchmark checks: preprocess, `op.load()`, post-processing, and result conversion. This is the recipe's standard chain, the one `--benchmark` and `axzoo benchmark` time. |
| `CALIBRATION_DIR` | The representative data used for quantization. Replace this for your deployment scene (`CALIBRATION_URL` is the packaged set it falls back to). |
| `load_source()` | Where the `.onnx` or `.pt2` source artifact comes from. |
| `POSTAMBLE` | The native kernel that runs the model's postamble, when one covers the model. See [Postamble](#postamble). |
| `VARIANTS` | Chains the recipe offers beside the standard pipeline, each with its fidelity and a note on what it computes and costs. See [Approximate variants](#approximate-variants). Most recipes have none. |
| `DEVICE_CONFIG` | Board settings this model needs before it runs, when it needs any. See [Pipeline runtime settings](#pipeline-runtime-settings). Most recipes have no such section. |
| `PRE_COMPILE_PASSES` | Graph rewrites applied before compiling, when the model needs any: each name is a file in [`shared/passes/`](shared/passes/) working around a pattern the compiler does not yet read. Most recipes have no such section. [`shared/passes/README.md`](shared/passes/README.md) says how to tell whether your model needs one, and how to write your own. |
| `DEFAULT_GENERATION`, `TARGETS` | The hardware generations the recipe builds for and the compiler settings that differ on each. See [Metis and Europa](#metis-and-europa). |
| Compiler calls | The `CompilerConfig` (or `AxeleraQuantizerConfig`, for `axgraph`) and the quantize/compile calls that build the `.axm`: exactly what `axzoo` runs for this model. |
| `build_eval_pipeline(model_op)` | The pipeline `--eval` scores. Same preprocess, model and post-processing as `build_pipeline`; it may differ only by an evaluation convention, such as a lower confidence threshold, integer class ids, or every class instead of the top k. Anything else would make the benchmark time a chain the accuracy never scored. |
| `EVAL_TARGET` | The task, dataset and split this model's accuracy is measured against. |
| `main()` | Hands the above to [`shared/cli.py`](shared/cli.py), which is where each verb is carried out. |
| `--run` / `--benchmark` | Optional development checks for the recipe's Pipeline Builder path. |
| `--eval` | Accuracy, on the device (`aipu`) or against the fp32 source (`host`). See **Measure accuracy** above. |
| `--variant NAME` | Run, benchmark or score a declared variant instead of the standard pipeline. With `--eval` it scores the compiled model only (`--engine aipu`). |

YAML models also carry per-model settings, but `deploy.py` auto-picks how to
apply them behind the scenes depending on the case. A recipe has no such
auto-picking: it's what `axzoo` actually runs to build that model, written
out as a plain script, so the `CompilerConfig` and quantize/compile calls you
see are exactly what executes, not a resolved-at-runtime abstraction.

`preprocess` is a plain Python callable: it receives one HWC uint8 image and
returns a tensor. Recipes default to `op.seq(...)` (Pipeline Builder) because
it lets one definition serve both calibration and the `--run`/`--benchmark`
pipeline, not because it's required. If you already have a preprocessing
function from your training code (for example a
`torchvision.transforms.Compose`), assign it to `preprocess` directly;
anything that isn't already a Pipeline Builder operator is auto-wrapped when
it's composed inside `build_pipeline`.

## Metis and Europa

One recipe builds a model for every hardware generation it supports. These names near the top
of the recipe decide which:

- `TARGETS` maps each generation to the compiler settings that differ on that part. The recipe
  passes the shared settings and then `**TARGETS[GENERATION]` to its `CompilerConfig`.
  `'omega'` is Metis (4 AI cores) and `'europa'` is Europa (8 AI cores). The comment above
  `TARGETS` says what its numbers mean: `resources` (`axgraph`) or `resources_used`
  (`axrelay`) is one core's share of the part's L2, 0.25 on Metis and 0.125 on Europa, times
  the cores the build uses.
- `DEFAULT_GENERATION` is the part a run builds for when you name none: `'omega'`, unless the
  model's compiler settings pin another.
- `WITHHELD`, only in a recipe that does not build a generation, maps that generation to the
  reason. `BUILT_BY` lists the commands that build it instead: through `axzoo`, or with the
  model's recipe for another backend.
- `AXZOO_GENERATION` names the part for one run. It is case-insensitive. A withheld generation
  is refused with its `WITHHELD` reason and the `BUILT_BY` commands. Any other name that is not
  in `TARGETS` is refused with the names that are.

To build for Europa without `axzoo`:

```bash
AXZOO_GENERATION=europa python resnet18_imagenet_axrelay.py --build
```

This writes `build/resnet18-imagenet-europa.axm`, beside the Metis build
`build/resnet18-imagenet.axm`. `axzoo build resnet18_imagenet --generation EUROPA` builds the
same target through the zoo.

## Postamble

The compiler leaves the last host-side piece of a model, its postamble (for
example a detector's box decoding or a classifier's softmax), as a small graph
inside the `.axm`. By default `op.load` runs that graph on onnxruntime. A recipe
whose model is covered by a built-in native kernel names it once, as
`POSTAMBLE`, and passes it to `op.load` in both `build_pipeline` and the
accuracy leg, so the demo, the benchmark and `--eval` run the same tail. A
variant names its own postamble, which replaces this one for that variant's
chain:

```python
POSTAMBLE = Postamble(fused_kernel='UltralyticsYoloPostamble', num_classes=80, dfl_bins=16)
```

A kernel named in `POSTAMBLE` changes how the model's output tensors are
computed, not what they are, and it changes nothing about the build: delete
`POSTAMBLE` and its `using_postamble=` argument and the same `.axm` runs the
onnxruntime tail. When you adapt a recipe to a model with a different class
count or head, update the kernel's parameters to match, or remove it while you
bring the model up.
[Postambles](../docs/reference/pipeline-builder/postamble.md) lists the built-in
kernels and their parameters, and shows how to write your own. The kernels in
[`shared/tails.py`](shared/tails.py) are the exception: they skip part of the
postamble on purpose, and only an approximate variant names one.

## Approximate variants

A recipe's standard pipeline computes what the model's exported graph computes,
then the task's decode. Some recipes also declare `VARIANTS`: other chains
around the same `.axm`, each marked `exact` or `approximate`.

An approximate variant computes less than the model's own graph, on purpose.
It gives up some accuracy to spend less host time per frame, for example by
taking the argmax before the upsample instead of after it. The device work and
the `.axm` are the same, so where the device sets the frame rate the variant
runs no faster; it frees host cores.

Its note in `VARIANTS` says what it computes, what it costs and what it saves, and
how to measure both chains on your host; the packaged model card records its
measured accuracy beside the standard chain's. A variant is named by its fidelity, never by its benefit, so a
speed row labeled `approximate` is not read as the standard chain's.

```bash
python semantic_segmentation/yolo26n_sem_cityscapes_axrelay.py --axm <model.axm> --benchmark input.mp4 --variant approximate
python semantic_segmentation/yolo26n_sem_cityscapes_axrelay.py --axm <model.axm> --eval --variant approximate
axzoo eval yolo26n_sem_cityscapes --axm <model.axm> --variant approximate
```

`--variant` prints the note before it runs. A variant is scored only on the
compiled model, so `--engine host` refuses it. `axzoo benchmark` times the
standard chain and every variant, one row each.

## Postamble session settings

Some models keep part of their graph on the CPU after the chip: the postamble.
Unless `POSTAMBLE` names a kernel, `op.load` runs it on onnxruntime, which by
default uses one thread per physical CPU core. For a graph of many small operations, such
as a transformer detector's decoder, most of that time goes to keeping the
threads in step, and fewer threads are faster, most of all on a busy host.

The zoo's configs leave this session on onnxruntime's defaults, because the
value that is fastest on one host can be slower on another. To tune it for your
host, state the settings on `POSTAMBLE`, in onnxruntime's own `SessionOptions`
names:

```python
POSTAMBLE = Postamble(session_options={'intra_op_num_threads': 16})


def build_pipeline(axm_path):
    return op.seq(
        preprocess,
        op.load(str(axm_path), using_postamble=POSTAMBLE),
        ...
    )
```

Any `SessionOptions` attribute of your installed onnxruntime works; see
[Configure the onnxruntime tail](../docs/reference/pipeline-builder/postamble.md#configure-the-onnxruntime-tail).

The settings are optional: without them onnxruntime's defaults apply. The best
thread count depends on the model, on your host, and on how many streams and
frames you keep in flight, and a count that helps on one machine can be slower
than the default on another. Measure before you set one: in a copy from
`axzoo fork` (see [Generate an editable recipe](#generate-an-editable-recipe-with-axzoo-fork)),
edit `POSTAMBLE`, run it on your own input, at the streams and in-flight window you run,
and compare with the defaults:

```bash
python my_model_axgraph.py --benchmark input.mp4
```

Values that differ by a few percent are within the spread of one run, so repeat
the close ones before you pick. Remove `session_options` to go back to the
defaults.

The settings apply only to a postamble that runs its graph on onnxruntime:
- A postamble that names a kernel (`Postamble(kernel=...)`) runs no graph, so
  `session_options` beside it is refused.
- A postamble compiled as a `.pt2` program runs on PyTorch, whose thread count
  belongs to the whole process: set it with `torch.set_num_threads()` before you
  load any model (`op.load` refuses `session_options` for such a postamble).

## Pipeline runtime settings

A few settings are neither part of the build nor part of the pipeline graph:
they are device settings the card has to be holding while the model runs.
A recipe that needs one declares it as `DEVICE_CONFIG` and hands it to
`op.load`, and Pipeline Builder writes it to the device before the first frame.

```python
DEVICE_CONFIG = DeviceConfig({'110m': BoardConfig(mvm_limitation=57)})


def build_pipeline(axm_path):
    return op.seq(
        preprocess,
        op.load(str(axm_path), using_postamble=POSTAMBLE, device_config=DEVICE_CONFIG),
        ...
    )
```

The key is the **board model**, the name `axdevice` prints for your card
(`110m`, `113m`, `111c`, `130p`, `150p`, `232p`, or `pcie` for the legacy
single-chip card), and not the form factor. That is the point rather than a
detail: an Axelera Embedded 110m and a 113m are both M.2 cards, and a setting
meant for one of them must not reach the other. A board the config does not
name is left exactly as it is, so one recipe runs unchanged everywhere, and a
name that is not a board model is rejected where you wrote it.

| Setting | Declared for | What it does |
| --- | --- | --- |
| `mvm_limitation` | `110m` | Caps MVM utilization at that percentage (1 to 100). Some models draw more power at full utilization than a 110m can dissipate. The compiled artifact is the same either way, so the limit belongs to the run and not to the build. |

**Declared for** is where a packaged model asks for the setting, not a claim
about which boards support it. The setting exists on other boards too, and
what a given board can sustain depends on your own enclosure, airflow and power
budget. If you want to cap a board the recipe says nothing about, or run a
different cap on the one it does, set `AXELERA_CONFIGURE_BOARD` (below) rather
than editing the recipe: it applies to whatever board is present.

A recipe that declares `DEVICE_CONFIG` explains, in the comment above it, what
each setting does and why the board is listed for it.

A setting applies to the AI cores running that model, not to the whole card, so
two models in one pipeline each keep their own and a model that declares
nothing runs at full utilization beside one that does. This is the same rule
the YAML/GStreamer flow uses for its static core ranges.

It is not applied the same way, though, and the difference costs a little.
The YAML flow binds a core to one model for the whole run, so it writes each
setting once at startup and never again. Pipeline Builder shares cores between
models, so when a model moves to a core last used by a model wanting a
different value, the setting is written again: a few milliseconds, on the
frame that causes the move. A pipeline whose models all want the same value, or
none, pays that at most once per core. If you need the switching cost gone
entirely, give each model its own cores with `op.load(core_allocation=...)`.

Values are not written to the card's configuration file, and every core this
pipeline changed is put back when it finishes, so whatever you run next sees
the card as it was. A board whose firmware owns these settings is left alone
and says so.

### Overriding from the command line

`AXELERA_CONFIGURE_BOARD` decides this for the whole process, and what you set
there beats what the recipe asks for. It reads the same way it does on the
YAML/GStreamer path:

| Value | Effect |
| --- | --- |
| unset, or `1` | Apply what the model asked for. The default. |
| `0` | Leave the device alone. The model's request is dropped. |
| `[clock],[mvm]` | Apply your values instead, on whatever board is present. Either part may be empty: `,90` caps MVM at 90% and leaves the clock, `400` sets the core clock to 400 MHz and leaves MVM to the model. |

```bash
AXELERA_CONFIGURE_BOARD=,90 python detection/yolov8l_coco_axrelay.py --benchmark input.mp4
```

## Hardware decode

The current runtime wheel decodes in software whatever you choose, and the
decode line below says `software`.

`--run` and `--benchmark` decode their input on the GPU when that pays off: by
default the runtime takes the hardware decoder only when frames can reach the
pipeline without being downloaded, and decodes in software otherwise. Two flags
override it:

| Flag | Effect |
| --- | --- |
| `--enable-hardware-decoder` | Use the hardware decoder even when every frame has to be downloaded. When none is usable, decode in software and say why. |
| `--disable-hardware-decoder` | Decode in software. |

Passing both is an error, and `--eval` refuses them: its datasets are read as
images, so no video is decoded. With neither flag, `AXELERA_VAAPI=1` or `=0`
in the environment decides; a flag beats the variable.

`--run` ends with the decode path that ran, on standard error, and the
benchmark report carries the same line:

```
$ python detection/yolov8n_coco_axrelay.py --run traffic.mp4 --display none
...
Decode: hardware, zero-copy
```

`hardware, frames downloaded` means the GPU decoded but every frame came back
through the host, which is usually the media driver. The host requirements,
the Python API and how to read each path are in
[Hardware Decode](../docs/reference/pipeline-builder/hardware-decode.md).

## Backend names

Recipes include their backend in the file name, for example `_axrelay.py`; an
axgraph recipe also names its source format, `_axgraph_pt2.py` or
`_axgraph_onnx.py`. Start from the backend used by the recipe you are adapting
unless you have a specific reason to move the model to another compiler
path.

### `axrelay`

The quantize/compile path behind `deploy.py` and the existing YAML model
flow. `load_source()` accepts either `.onnx` or `.pt2`, and a single `main()` takes the source
through calibration, quantize, and compile in one pass via
`axelera.compiler.quantize`/`compile`, for example
[`detection/yolov8n_coco_axrelay.py`](detection/yolov8n_coco_axrelay.py).

### `axgraph`

The `axelera-graph-compiler` path: the newer compiler stack currently used for
ViT-family compilation (classifiers, and DINOv2 backbones) and for ResNet18, quantized with the
compiler's torchao quantizer. It takes a `.pt2` or an `.onnx` (converted with the
graph compiler's ONNX importer), with one recipe per source format,
`<stem>_axgraph_<fmt>.py`, so each shows its own load step, for example
[`classification/resnet18_imagenet_axgraph_pt2.py`](classification/resnet18_imagenet_axgraph_pt2.py)
and [`classification/resnet18_imagenet_axgraph_onnx.py`](classification/resnet18_imagenet_axgraph_onnx.py).
`axzoo fork <model> --script` regenerates them as it does `axrelay` recipes.

Compiler calls split into two functions instead of `axrelay`'s single
`main()`: `quantize()` (`axelera.graph_compiler.quantize.quantize_pt2e`) and
`compile_to_axm()` (`axelera.graph_compiler.api.compile_single_graph`), so a build
can stop after quantization, save the quantized graph with `torch.export.save`,
and resume into compile later. The shape below, as in the committed axgraph
recipes:

```python
def quantize():
    import torch
    from axelera.graph_compiler.quantize import AxeleraQuantizerConfig, quantize_pt2e

    model = torch.export.load(str(load_source())).module()
    images = calibration_files()
    samples = shared.assets.preprocessed_samples(images, preprocess)
    calls = [(torch.as_tensor(sample).unsqueeze(0),) for sample in samples]
    return quantize_pt2e(
        model, calls[0], calibration_inputs=calls, config=AxeleraQuantizerConfig()
    )


def compile_to_axm(model):
    from axelera.graph_compiler.api import compile_single_graph
    from axelera.graph_compiler.config import CompilerConfig
    from axelera.graph_compiler.types import DType, Pipeline, TensorType

    input_types = (TensorType(shape=tuple(INPUT_SIZE), dtype=DType.FLOAT32),)
    compile_single_graph(model, CompilerConfig(pipeline=Pipeline.GENERIC, ...), input_types)
```

The standard torchao calls (`prepare_pt2e` with `AxeleraQuantizer`, calibrate,
`convert_pt2e`, then `finalize`) also work. They skip the quantization algorithms
the helper runs, so the graphs differ unless those algorithms are off, and then
in at most one batch-norm fold:
[Quantizing for the axgraph backend](../docs/user-guides/axgraph-quantization.md).

## PyTorch model, ONNX, or `.pt2`?

Prefer the PyTorch/`.pt2` path over ONNX even on `axrelay`, where both are
accepted: it carries more of the original model structure through to the
compiler and reaches a higher optimization level than an ONNX-converted
model. On `axgraph` an `.onnx` is first converted by the graph compiler's ONNX
importer, so `.pt2` is its native format.

`.pt2` itself isn't really the point: it's a serialized
`torch.export.ExportedProgram`, the file form of "instantiate your model and
feed it in." If your model is already loaded in your SDK working venv, skip
the file entirely: call `torch.export.export(model, args=(...))` and pass the
resulting module straight into the compiler call, the same way a recipe's
`.pt2` branch does.

Where `.pt2` earns its keep is moving a model between environments: export it
under your training framework's own dependencies, then quantize/compile it in
the SDK venv, without either environment needing the other's packages.
`axzoo export <model> --format pt2` automates that hop: it runs the model's
exporter in its own throwaway venv (cached under `_export_venvs/`, one per
exporter/framework version), so your SDK venv never needs your training
framework's dependencies installed. Once you have the `.pt2` file, that
export venv has done its job; `rm -rf` it and go back to your SDK venv to
quantize and compile. There is no need to resolve the source framework's
dependencies in your working venv just to get one file out of it.

## Where `axzoo` fits

The `axzoo` command is installed with `axelera-devkit` through the
`axelera-zoo` package. You can work from recipes without it. It is useful to
find a model, see where it came from, and reproduce or adapt how its source
artifact was exported. `axzoo <command> --help` documents every option.

`axzoo` resolves a model by name; a recipe has already been resolved. That is
the whole difference, and it is why the recipe carries no zoo dependency:

- `axzoo build yolov8n-coco` looks the model up in the catalog, fetches the
  published weights and the calibration images, then compiles.
- `python yolov8n_coco_axrelay.py --build` compiles the same model from the URL
  and checksum already written into the script.

Accuracy evaluation needs one more package on both paths, `axelera-evalsuite`,
because the evaluators and datasets belong to no one model.

| Command | What it gives you |
| --- | --- |
| `axzoo list [GROUP]` | The packaged models grouped by task (`detection`, `classification`, ...), each with the compiler backends it is released on. `--backend` filters by backend, `--status` by release status. |
| `axzoo info <model>` | The model card: display name, task, license, upstream (framework, model and version, or source repository and pinned ref), the recipe it generates, default backend, calibration source, and the upstream and expected accuracy. For a model that compiles from a hub checkpoint (the AxScript models) it names the checkpoint, for example `Source: huggingface Qwen/Qwen3-0.6B`. It also prints the model's `Postamble` exactly as its recipe declares it, with the file that defines the kernel (`none` when the onnxruntime tail runs). For a model whose source artifact is exported, it prints the `axzoo export` command and the absolute path of the export script in your install (a torchvision model has no export script; `info` gives the `torchvision.models` call that loads the same weights instead), and, when the model is built from an upstream repository, the build hook and the `axzoo fork --export` command. |
| `axzoo info --axm <path>` | The build snapshot recorded in a `.axm` that `axzoo` built: weight format, compiler backend and version, compiler configuration, content hash, pre-compile passes applied, and upstream provenance. It prints only what the build recorded. |
| `axzoo build <model>` | Fetches the published weights and calibration images, quantizes and compiles to a `.axm` (a directory for an LLM). `--backend` picks the compile path, `--output` the destination. |
| `axzoo run <model> <input>` | Runs a built model over an image, video, stream or camera and renders the results. `--display none` prints one line per result instead. |
| `axzoo demo <model>` | Opens a built model's interactive demo, in the browser (`--ui web`, the default) or in this shell (`--ui terminal`). |
| `axzoo export <model> --format pt2` | Produces the model's source artifact (`pt2` or `onnx`, as `axzoo info` lists) the same way the packaged weight was produced, in an isolated venv. `--to PATH` chooses the destination. See [PyTorch model, ONNX, or `.pt2`?](#pytorch-model-onnx-or-pt2). |
| `axzoo fork <model> --export` | An editable copy of the script that builds the source artifact from an upstream repository, with a header that records the repository, the pinned ref, the formats and the build parameters. Edit its build function to point at your own checkpoint or variant. Only for models built from an upstream repository; for the others the command says so. |
| `axzoo benchmark <model> --video PATH` | Times the recipe's standard chain, then each variant it declares, one row each. Each row names the chain and its fidelity, so an approximate speed is never read as the standard one. `--variant NAME` times one chain only (`standard` or a variant). |
| `axzoo eval <model> --engine host\|aipu` | The two accuracy legs, as in [Measure accuracy](#measure-accuracy). `--variant NAME` scores a declared variant, on `aipu` only. |
| `axzoo fork <model> --script` | The standalone recipe for the model, regenerated from the installed package (see [Generate an editable recipe](#generate-an-editable-recipe-with-axzoo-fork)). |
| `axzoo report <model>` | Measures a model's speed and accuracy in one run and writes both to a YAML report. It covers AxScript models, which it builds first where a declared size is missing, and `axrelay` or `axgraph` builds that `axzoo build <model>` already made (`--backend` names which). `--measure perf` or `--measure accuracy` runs one half only. |

The table lists the commands a recipe user reaches for first; the
[axzoo reference](../docs/reference/tools/axzoo.md) has the rest and every option.

To export your own weights for a packaged architecture, start from
`axzoo info <model>`: it prints the path of the export script that produced the
packaged weight, so you can open it. For a model built from an upstream
repository, `axzoo fork <model> --export` gives you an editable copy of the
build. Point the recipe's `load_source()` at the file your export produces.
