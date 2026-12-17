---
title: "axzoo"
---
# axzoo: Model Zoo Command Line

`axzoo` finds, builds, runs, evaluates and measures the models of the Axelera AI model zoo. It comes with the `axelera-zoo` package. Each model is a Python config; `axzoo build` compiles a config to a deployable artifact, and the Run commands use that artifact on an Axelera AI device.

> **Beta.** `axelera-zoo` 0.9.0 is a beta release. The `axzoo` commands, the model
> configs and the generated recipes can still change in a later release.

## Quick reference

```bash
axzoo list                                   # every packaged config and its backends
axzoo info detection/yolov8n_coco            # the model card
axzoo build detection/yolov8n_coco           # compile: build/detection/yolov8n-coco.axm
axzoo benchmark detection/yolov8n_coco --video clip.mp4
axzoo run detection/yolov8n_coco clip.mp4    # render results in a window
axzoo eval detection/yolov8n_coco            # score accuracy on the model's dataset
axzoo fork detection/yolov8n_coco --script   # write the standalone build recipe
```

Run `axzoo --help` for the command list and `axzoo <command> --help` for the options of one command.

## Concepts

A config names a model. Pass it by its packaged name, with or without the task directory (`yolov8n_coco` or `detection/yolov8n_coco`), by its hyphenated model id (`yolov8n-coco`), or by the path to a config file of your own (`./yolov8n_coco.py`). An unknown name is refused with the closest matches:

```
$ axzoo info classification/vit_small_patch16_224
Error: unknown cfg 'classification/vit_small_patch16_224': Config "classification/vit_small_patch16_224" not found. Did you mean: vit_small_patch16_224_imagenet, vit_base_patch16_224_imagenet, vit_large_patch16_224_imagenet, domyn_small_v1_0, mobilenetv4_small_imagenet?
```

A backend is the compile path a model is built with: `axrelay`, `axgraph` or `axscript`. A config can declare more than one. Commands that act on a built model take `--backend NAME`; without it they use the config's default backend, or `axscript` when that is the only one it declares.

Build outputs go under `build/` in the build root: the nearest parent of the working directory that is the root of a git repository or of a Voyager SDK checkout, else the working directory. A packaged config builds to `build/<task>/<model-id>.axm`. A config of your own that is outside the build root builds into a `build/` directory beside its `.py` file. An `axscript` LLM or VLM builds to a directory, `build/<tag>/axscript`.

## Global options

These options go before or after the command name and apply to every command.

| Option | Effect |
|---|---|
| `-v`, `--verbose` | More output; `-v` enables debug logging. Mutually exclusive with `-q`. |
| `-q`, `--quiet` | Less output; repeat for less (`-q` shows warnings and errors, `-qq` errors only). |

## Environment variables

| Variable | Effect |
|---|---|
| `AXZOO_HOME` | Cache root for downloaded and exported weights. Default: `$XDG_CACHE_HOME/axelera/zoo`, else `~/.cache/axelera/zoo`. Datasets are not kept in it: with no `AXZOO_EVAL_DATA_ROOT` and no `data/` in the nearest directory at or above the working directory that holds `.git` or `axelera_zoo/` (the working directory itself when none does), `axzoo eval` uses the `data` directory beside it. Default: `$XDG_CACHE_HOME/axelera/data`, else `~/.cache/axelera/data`. |
| `AXZOO_ENDPOINT` | Base URL that model artifacts are downloaded from. Default: `https://media.axelera.ai/artifacts/model_cards`. |
| `AXZOO_OFFLINE` | Set to `1` to disable network access. |
| `AXZOO_MODEL_TREE` | A Voyager SDK checkout that holds `model_axscript/`, for running an AxScript model from outside it. Same as `axzoo demo --model-tree`. |
| `AXZOO_EVAL_DATA_ROOT` | Directory with one subdirectory per dataset, for `axzoo eval`. Same as `--data-root`. |
| `AXELERA_METIS_DEVICE` | Default device for `axzoo report`. |

## Discovery

### axzoo list

```bash
axzoo list [GROUP] [--backend {axgraph,axrelay,axscript}] [--status {experimental,pending,ready,validated}]
```

Lists the packaged configs, grouped by task, with the backends each declares and the release status of each backend. A group is a task, except that LLMs (`llm`) and vision-language models (`vlm`) are listed apart. An installed package ships only released backends, so every status reads `ready` and `--status` with any other value matches nothing.

| Option | Effect |
|---|---|
| `GROUP` | Show one group only, as the headings of a bare `axzoo list` name them. An unknown name is refused with the list of groups. |
| `--backend NAME` | Only models that declare this backend. |
| `--status NAME` | Only models with a backend at this status. With `--backend`, only that backend is checked. |

```
$ axzoo list --backend axgraph detection

detection:
  yolo11x_coco  axgraph:ready axrelay:ready
  yolo26n_coco  axgraph:ready axrelay:ready
  yolo26x_coco  axgraph:ready axrelay:ready
```

### axzoo check

```bash
axzoo check [config] [--all] [--jobs N]
```

Validates that a config loads and resolves. Use it on a config you wrote or edited.

| Option | Effect |
|---|---|
| `config` | Config to check. |
| `--all` | Check every packaged config. |
| `--jobs N`, `-j N` | Worker threads for `--all`. Default: `min(16, number of configs)`. |

```
$ axzoo check yolov8n_coco
  [PASS] yolov8n_coco: OK (task=detection)
```

### axzoo show-config

```bash
axzoo show-config <config> [--model NAME] [--backend NAME]
```

Prints the resolved build plan of a config: the backend, the compiler configuration, the pre-compile passes, the upstream source, the calibration source, the input size, and a hash of the plan.

| Option | Effect |
|---|---|
| `--model NAME` | Model to show, for a config that declares several (`builds`). |
| `--backend NAME` | Backend to resolve. Default: the config's default backend. |

```
$ axzoo show-config yolov8n_coco
# BuildPlan for yolov8n_coco (detection/yolov8n_coco.py)
# Format: zoo-show-config v2

config_path: detection/yolov8n_coco.py
model_stem: yolov8n_coco
supported_backends: axrelay
default_backend: axrelay
chosen_backend: axrelay
compiler_config: (none)
compiler_overrides_keys: (none)
pre_compile_passes: (none)
upstream_export: framework[ultralytics]:yolov8n.pt@8.1.0
cal_source_key: repr
input_size: [1, 3, 640, 640]
plan_hash: sha256:4b2548b520a7a4b6e5b14f097896320fea5c259a038082687bbd38fad761c422
```

### axzoo info

```bash
axzoo info <config>
axzoo info --axm <path>
```

`axzoo info <config>` prints the model card: display name, task, license, upstream source, the export command, the default backend, and the source and expected metrics. `axzoo info --axm <path>` prints the build snapshot of a built `.axm` instead: the compiler, the content hash and the applied passes.

```
$ axzoo info detection/yolov8n_coco
=== yolov8n-coco ===
Display name: YOLOv8n
Task: detection
Config path: detection/yolov8n_coco.py
Model: yolov8n-coco
License: AGPL-3.0
Framework: ultralytics
Model: yolov8n.pt
Version: 8.1.0
Repository: https://github.com/ultralytics/ultralytics
Export: axzoo export yolov8n_coco --format <onnx|pt2>
Export script: <site-packages>/axelera/zoo/export_scripts/ultralytics_export.py
Postamble: Postamble(fused_kernel='UltralyticsYoloPostamble', num_classes=80, dfl_bins=16)
Kernel source: <site-packages>/axelera/runtime2/mega.py (class UltralyticsYoloPostamble)
Default backend: axrelay
Calibration source: repr
Source metric: mAP50-95=37.3 on COCO-val2017
Expected metric (axrelay): mAP50-95=35.82 on COCO-val2017
```

`<site-packages>` stands for the directory the packages are installed in.

## Build

### axzoo build

```bash
axzoo build <config> [options]
```

Quantizes and compiles a config. A vision build writes a `.axm`; an LLM build writes a directory. The source weight and the calibration data are downloaded on first use. A build of the same output by a second process fails at once unless `--lock-timeout` is given.

| Option | Effect |
|---|---|
| `--output PATH` | Output path: a `.axm` for a vision build, a directory for an LLM build. |
| `--backend NAME` | Backend to build with. Default: the config's default backend. |
| `--model NAME` | Model to build, for a config that declares several (`builds`). |
| `--weight-format KEY` | Source format (for example `onnx`, `pt2`) for a config with several sources. A non-default format adds `-<KEY>` to the output name (`yolov8n-coco-pt2.axm`). |
| `--cal-source KEY` | Calibration source to use. Default: the config's default calibration source. |
| `--num-cal N` | Number of calibration samples, for this build only. |
| `--mode {all,quantize,compile}` | `all` (default) quantizes and compiles. `quantize` stops after quantization and writes `model.quantized.pt2`; `compile` compiles a prior `model.quantized.pt2` without calibrating again. `axgraph` backend only. |
| `--quantized-model PATH` | Reuse a quantized model from a prior build instead of calibrating: a `quantized_model/` directory for `axscript`, a `model.quantized.pt2` file for vision `axgraph`. Not for `axrelay`. |
| `--no-save-quantized-model` | `axscript`: do not keep the calibrated `quantized_model/` beside the artifact. |
| `--num-cores N` | AI cores the build spans. `axscript`: default is the whole part for `--generation` (Omega 4, Europa 8). `axgraph`: one image over N cores of the part `--generation` names (Metis 1 to 4, Europa 1 to 8), built into a `c<N>` directory beside the default build (below `europa/` for `EUROPA`); see [multi-core sharding](../../tutorials/pipeline-builder/multi-core-sharding.md). |
| `--generation NAME` | Hardware generation, `OMEGA` (Metis) or `EUROPA`, any case. `axscript`: a vision build for a generation other than `OMEGA` goes to `build/<tag>/axscript-<generation>`; pass that directory as `--output-dir` to `axzoo eval` and `axzoo benchmark`. `axgraph` and `axrelay`: default `OMEGA` unless the card's compiler settings pin a generation; a `EUROPA` build goes to `build/<task>/europa/`, from the one recipe that holds every generation the card supports; pass its `.axm` as `--axm` to `axzoo eval` and `axzoo benchmark`. |
| `--cal-threads N` | Torch threads for calibration. `axscript` only. Default 8. The count changes the calibrated weights, so keep it fixed to build the same artifact on two hosts. |
| `--seq-len N` | LLM compile sequence length, for this build only. |
| `--batch-size N` | LLM: sequences per call for both the prefill and the decode graph. |
| `--prefill-batch-size N`, `--decode-batch-size N` | LLM: sequences per call for one graph; overrides `--batch-size` for that graph. |
| `--chunk-len N` | LLM: prefill chunk width in tokens, for this build only. |
| `--device-lm-head`, `--no-device-lm-head` | LLM: run the `lm_head` on the device, or on the host. Default: on the device where the model provides it. |
| `--lock-timeout SECONDS` | Wait up to this long for another build of the same output. Default 0. |

```bash
axzoo build detection/yolov8n_coco
axzoo build resnet50_imagenet --backend axgraph --num-cores 4
axzoo build qwen3-0.6b
```

The log of a build is written beside the artifact with a `.log` suffix (`build/detection/yolov8n-coco.axm.log`).

### axzoo export

```bash
axzoo export <config> [--format NAME] [--to PATH] [--backend NAME] [--no-md5-check]
```

Produces a config's source-weight artifact from its upstream, for example to check it or to build it from your own checkpoint. The export runs in its own virtual environment per framework and version under `$AXZOO_HOME/_export_venvs/`, so your environment is not changed. `axzoo info <config>` prints the export command for a config.

| Option | Effect |
|---|---|
| `--format NAME` | Format to export (for example `pt2`, `onnx`). Required for a config with several formats. |
| `--to PATH` | Destination. Default: `$AXZOO_HOME/<weight_path>`. |
| `--backend NAME` | For a config that declares both a codegen backend and `axscript`: which one to export for. |
| `--no-md5-check` | Turn a mismatch between the declared and the produced md5 into a warning, for weights you trained yourself. |

```bash
axzoo export yolov8n_coco --format onnx
```

## Run

All Run commands use a model that `axzoo build` made. `--device` takes a device name or index, as [axdevice](axdevice.md) lists it.

### axzoo benchmark

```bash
axzoo benchmark <config> [options]
```

Measures a built vision model's latency (ms) and throughput (fps) over a video or image, or an LLM's token generation. By default the standard pipeline is timed, then each variant the recipe declares, one row each. See [profiling](../../tutorials/pipeline-builder/profiling.md) for how to read the numbers.

| Option | Effect |
|---|---|
| `--backend NAME` | Backend of the build to time. |
| `--axm PATH` | Time this `.axm` instead of the one in the build directory. |
| `--video PATH` | Video or image to time over. |
| `--device NAME` | Vision and VLM: device to measure on. Default: every device `axelera.runtime` finds. |
| `--frames N` | Stop the throughput measurement after N frames. |
| `--seconds N` | Stop the throughput measurement after N seconds; with `--frames`, whichever comes first. Prefer this when comparing models of different speeds. |
| `--warmup N` | Runs before timing. Default: 10 for an image model, 1 for an LLM. |
| `--iterations N` | Measured iterations. Default: 1000 for an image model, 10 for an LLM. p99 needs at least 100, p99.9 at least 1000. |
| `--in-flight N` | Frames the stream keeps outstanding (not a core count). Default: what `stream()` picks, which is what an application gets. 1 is the serial floor. |
| `--optimize {auto,cl,simd,vulkan,none}` | Preprocess fusion kernel. Default `auto`: OpenCL where an ICD is present, else cv2. `none` runs the raw operator sequence. |
| `--enable-hardware-decoder`, `--disable-hardware-decoder` | Force hardware or software video decode; see [hardware decode](../pipeline-builder/hardware-decode.md). |
| `--variant NAME` | Time one chain only: `standard`, or a variant the recipe declares. |
| `--json` | Print one JSON object per chain timed, one per line, and no human report. |
| `--output-dir PATH` | `axscript`: time the build in this directory instead of `build/<tag>/axscript`. |
| `--prompt PROMPT` | LLM: the prompt. |
| `--max-new-tokens N` | LLM: tokens to generate. Default 50. An upper limit: the answer stops when the model ends it, unless `--ignore-eos` is given. |
| `--prompt-tokens N` | LLM: time a prompt of exactly `N` tokens, the model's own prompt repeated and cut to `N`. Read as the model command reads it; this benchmark takes one size, so a list such as `1024,2048` is refused. Refused with `--prompt`, and when the prompt leaves no room for one new token in the compiled context (with `--ignore-eos`: for all `--max-new-tokens`). A vision-language model takes the flag at `python -m model_axscript.vlm benchmark` instead, where what `N` counts depends on the model and only Qwen3-VL takes a list; see the LLM user guide. |
| `--ignore-eos` | LLM: generate exactly `--max-new-tokens` tokens, past any end-of-sequence token. Needs `--max-new-tokens`. |
| `--device-ids N [N ...]` | LLM: devices used at the same time. Default 0. |
| `--output-csv PATH` | LLM: write the results to a CSV file. |

```bash
axzoo benchmark detection/yolov8n_coco --video clip.mp4 --seconds 10
```

### axzoo run

```bash
axzoo run <config> [INPUT] [WORD ...] [options]
```

Runs a built model over an image, a video, a stream or a camera and renders the results. For a model that takes a prompt (a VLM or an LLM), the words after `INPUT` are the question.

| Option | Effect |
|---|---|
| `INPUT` | A file path, an `rtsp://`, `rtmp://`, `udp://` or `http(s)://` URL, or a `/dev/videoN` camera. Append `@fps` or `@auto` to pace a file in real time. Not used with `--interactive`. |
| `--backend NAME` | Backend of the build to run. |
| `--axm PATH` | Run this `.axm` instead of the one in the build directory. |
| `--variant NAME` | Run a variant the recipe declares instead of the standard chain. |
| `--display {auto,vulkan,opencv,console,iterm2,none}` | Renderer. Default `auto`: Vulkan where it can, else OpenCV or the console. `none` prints one line per result. |
| `--window-size WxH \| W \| fullscreen` | Window size. Default: the display's own. A bare width uses a 16:10 height. |
| `--fullscreen` | Same as `--window-size fullscreen`. |
| `--frames N` | Stop after N frames. |
| `-w`, `--wait`, `--no-wait` | Keep the window open after the input ends. Default: wait for a still image, close after a video. |
| `--enable-hardware-decoder`, `--disable-hardware-decoder` | Force hardware or software video decode. |
| `--interactive` | Text models: hold a multi-turn session. Takes no `INPUT`. |
| `--stream` | Text models: print each token as it is produced. |

```bash
axzoo run detection/yolov8n_coco clip.mp4
axzoo run qwen3-vl-2b-instruct photo.jpg What is in this picture?
axzoo run qwen3-0.6b --interactive
```

### axzoo demo

```bash
axzoo demo <config> [options]
```

Opens the interactive demo of a built model, in the browser or in the terminal. See [LLMs](../../user-guides/llm.md) for a walkthrough.

| Option | Effect |
|---|---|
| `--ui {web,terminal}` | `web` (default) serves a page in the browser and needs `pip install axelera-zoo[demo]`; `terminal` chats in this shell. |
| `--model-tree DIR` | Voyager SDK checkout that holds `model_axscript/`. Same as `AXZOO_MODEL_TREE`. |
| `--output-dir PATH` | Build directory to run, when `axzoo build --output` put it elsewhere. |
| `--device NAME` | Device to run on. |
| `--host HOST` | Interface the page binds. The default lets the local network reach it; `127.0.0.1` keeps it on this machine. |
| `--port PORT` | Port the page binds. |
| `--max-new-tokens N` | Longest reply in tokens. |
| `--system-prompt TEXT` | System prompt for a chat. |
| `--temperature T` | Sampling temperature; 0 is greedy. Default: the model's own, else 0.7. |

```bash
axzoo demo qwen3-0.6b --ui terminal
```

### axzoo eval

```bash
axzoo eval <config> [options]
```

Scores a built model on the dataset its config declares and prints the metric. A vision model scores one metric on its dataset; an LLM scores lm-eval tasks.

| Option | Effect |
|---|---|
| `--backend NAME` | Backend of the build to score. |
| `--engine {host,aipu}` | Which leg to score: `aipu` (the compiled artifact) or `host` (the fp32 reference). Default: `aipu` for a vision model, the config's engines for an LLM. |
| `--device NAME` | Device to score on. Default: the first device. |
| `--json` | Print the metrics as JSON. |
| `--axm PATH` | Codegen vision: score this `.axm` instead of the default build. |
| `--data-root DIR` | Vision: directory with one subdirectory per dataset. Default: `$AXZOO_EVAL_DATA_ROOT`, else `data/` in the nearest directory at or above the working directory that holds `.git` or `axelera_zoo/` (the working directory itself when none does) when it exists, else the `data` directory beside `$AXZOO_HOME` (default `$XDG_CACHE_HOME/axelera/data`, else `~/.cache/axelera/data`). A dataset that may be redistributed is downloaded into it once. |
| `--frames N` | Vision: stop after N frames. Default 0, the whole dataset. |
| `--optimize {auto,cl,simd,vulkan,none}` | Codegen vision: preprocess fusion kernel, as for `axzoo benchmark`. It selects the resize kernel, so it can move the metric. |
| `--variant NAME` | Vision: score a variant the recipe declares. |
| `--custom-pipeline MODULE:CALLABLE` | Vision: replace the eval pipeline with `factory(model, cfg)`, for example to run the source framework's own pre- and postprocessing around the same artifact. |
| `--weight-format KEY` | Vision: the source format the model was built with. |
| `--output-dir PATH` | `axscript`: score the build in this directory instead of `build/<tag>/axscript`. |
| `--tasks TASK [TASK ...]` | LLM: lm-eval tasks to score. Default: the config's tasks. |
| `--num-eval-samples N` | LLM: documents per task. 0 is the whole task. |
| `--sample-range START:STOP` | LLM: score documents `[START, STOP)` of each task, to split a task across workers. |
| `--samples IDS` | LLM: score exactly these comma-separated document ids. |
| `--num-fewshot K` | LLM: few-shot examples per task. |
| `--apply-chat-template` | LLM: render each prompt through the tokenizer's chat template. Off by default. |
| `--concurrency N` | LLM, builds with `--prefill-batch-size 1 --decode-batch-size N` only: requests generated at once. |

```bash
axzoo eval detection/yolov8n_coco --frames 500
axzoo eval qwen3-0.6b --tasks gsm8k --num-eval-samples 100
```

### axzoo report

```bash
axzoo report <config> [options]
```

Measures a model's accuracy and speed in one run and writes the result to `<task>/<stem>.yaml`. It builds any declared run size that is missing, times the artifact, then scores it, and merges the result into an existing report, keeping every row it does not measure. It measures `axscript` models (LLMs, VLMs, vision and decision models) and `axgraph` vision configs; build an `axgraph` config first with `axzoo build <config> --backend axgraph`. A run includes a compile that can take several minutes; its progress lines carry the elapsed time.

The report is written under `--output DIR` when given, else under `reports/` in the build root.

| Option | Effect |
|---|---|
| `--backend NAME` | `axscript`, or `axgraph` for a vision config. Required for a config that declares both. |
| `--measure {all,perf,accuracy}` | `all` (default) times and scores. `perf` only times; `accuracy` only scores an artifact that an earlier run already built and timed. `perf` times an LLM at the model's default prompt, so its rows stay comparable from release to release, and it does not take `--prompt-tokens` or `--ignore-eos`. For a fixed prompt and answer length, use `axzoo benchmark`. |
| `--check` | Measure and compare with the existing report without writing it; exit non-zero and print the differences when they disagree. |
| `--output DIR` | Directory the report is read from and written to. |
| `--device NAME` | Device to measure on. Default: `$AXELERA_METIS_DEVICE`, else the first device of the generation the model compiles for. |
| `--num-cores N` | `axgraph`: measure the `axzoo build --backend axgraph --num-cores N` build. |
| `--context-size N`, `--ctx N` | LLM and decision models: measure this declared context length only, as a token count (`65536`) or in 1024-token blocks (`64k`). |
| `--samples N` | Vision: images to score over. |
| `--no-fp32` | Skip the fp32 reference leg (the slowest part of an LLM report). The entry then says `fp32: SKIPPED`. |
| `--refresh-reference` | Measure the fp32 reference leg again even where the report already holds one from the same setup. |
| `--fallback-device NAME` | LLM: a second device; a failure is run again there once before it is recorded. |

```bash
axzoo report qwen3-0.6b --context-size 2048
axzoo report dinov2_seg_vitb14_ade20k_linear --backend axgraph --measure perf
```

## Tools

### axzoo fork

```bash
axzoo fork <name> [dest] [--script] [--export] [--backend NAME] [--weight-format KEY] [--force]
```

Copies a packaged model into your project. Without a flag it writes the editable config (`./<name>.py` by default), which `axzoo build ./<name>.py` then builds. `--script` writes the standalone build recipe and its `shared/` directory instead; see [model recipes](../../../model_recipes/README.md).

| Option | Effect |
|---|---|
| `dest` | Destination path or directory. Default: `./<name>.py`. |
| `--script` | Write the standalone build recipe instead of the config. |
| `--export` | Write an editable copy of the script that produces the model's source artifact from its upstream repository. Running it needs `uv` and clones the upstream; prefer `axzoo export` unless you change the export itself. |
| `--backend NAME` | With `--script`: backend to write the recipe for. |
| `--weight-format KEY` | With `--script`: source format for a config with several sources. |
| `--force` | Overwrite the destination. With `--script` it also replaces the `shared/` directory beside it, and edits there are lost. |

```
$ axzoo fork yolov8n_coco --script
wrote /home/user/myproj/shared/
wrote /home/user/myproj/yolov8n_coco_axrelay.py
$ axzoo fork yolov8n_coco
wrote /home/user/myproj/yolov8n_coco.py
```

### axzoo completion

```bash
axzoo completion [show|install] [--shell {bash,zsh,fish,powershell,cmd,tcsh}]
```

Sets up shell tab completion. `show` prints the line to add to your shell startup file; `install` appends it. Only bash, zsh and fish are supported.

```
$ axzoo completion show
eval "$(register-python-argcomplete axzoo)"
```
