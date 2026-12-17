# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The command line every family door shares: one flag surface, one family per door.

    python -m model_axscript.vision build     dinov2-vits14
    python -m model_axscript.vision run       dinov2-vits14 cat.jpg
    python -m model_axscript.llm    run       qwen3-0.6b "The capital of France is"
    python -m model_axscript.llm    eval      qwen3-0.6b --tasks wikitext
    python -m model_axscript.llm    list

A door per family, because one verb set spanning every family says less than it looks like
it says. `build` reaches a different compiler for a picture model than for a decoder, and
`run <tag> cat.jpg` binds a photograph for one family and a sentence for the other. At a
door, `--help` offers the flags that apply to the models behind it and no others.

The MACHINERY stays here, in one file, for the property the doors exist to keep. Every flag
in the tree is declared once, in `_FLAGS`, and a family opts in by naming dests in its
driver's OPTIONS, so a flag cannot exist on six models and be missing from the seventh. The
rules that cross flags live here for the same reason: `--frames` needs `--video`, a sampler
flag shapes one answer so it is `run` only, and `--generation` / `--num-cores` are compiled
in so `eval`, which never builds, refuses them. Copied into each door those rules would
drift, and a rule that holds at one door and not the other is the failure a user cannot see.

A model package declares its configuration and the seams a driver calls, never a parser of
its own. Each family's driver (`<family>/shared/entry.py`) names the verbs, the options and
the INPUT SHAPE that family honours, and anything else is refused BY NAME rather than
accepted and ignored. The input shape is what lets the families disagree about their
positionals without a driver guessing: vision names one or more images, an LLM names an
optional prompt, and a vision-language model names a prompt and the media it is about.

`--help` narrows a second time as soon as the tag is typed, from the family's whole surface
to that one model's, so a card's own flags and its own input shape are what a user reads.
"""

from __future__ import annotations

import argparse
import importlib
import logging
from pathlib import Path
import signal
import sys

from model_axscript import registry
from model_axscript.shared.artifact_contract import AxScriptArtifactError
from model_axscript.shared.hardware import DEFAULT_CAL_THREADS, RUNTIME_GENERATION

logger = logging.getLogger(__name__)

#: The tree root, which is also the directory a family sits directly below.
_ROOT = Path(__file__).resolve().parents[1]

#: Every verb any family in the tree answers to. A door offers the subset its own drivers
#: declare; this is the vocabulary, so a verb one family lacks can be refused by name while
#: a word no family knows is still reported as the unknown token it is.
_VERBS = ("build", "run", "benchmark", "eval")


def _context_buckets(text: str) -> tuple[int, ...]:
    try:
        buckets = tuple(int(n) for n in text.split(",") if n.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected comma-separated integers") from None
    if not buckets:
        raise argparse.ArgumentTypeError("names no bucket")
    return buckets


def prompt_token_sizes(text: str) -> tuple[int, ...]:
    """`--prompt-tokens`: one positive size (`1024`) or a comma list (`1024,2048`).

    The one parser of the flag, at every door and in `axzoo benchmark`, so it reads the same
    wherever it is typed."""
    parts = [part.strip() for part in text.split(",")]
    # ASCII digits only: str.isdigit() also accepts a superscript that int() then refuses.
    if not all(part.isascii() and part.isdigit() and int(part) > 0 for part in parts):
        raise argparse.ArgumentTypeError(
            f"{text!r}: give positive token counts, one (1024) or a comma list (1024,2048)"
        )
    return tuple(int(part) for part in parts)


def clip_down_proj_request(args) -> bool | None:
    """GenerationConfig.clip_down_proj as typed: True (--clip-down-proj), False
    (--no-clip-down-proj) or None (the architecture's default). Both typed is refused."""
    on, off = getattr(args, "clip_down_proj", False), getattr(args, "no_clip_down_proj", False)
    if on and off:
        raise SystemExit("--clip-down-proj and --no-clip-down-proj exclude each other")
    return True if on else False if off else None


def two_plane_softmax_request(args) -> bool | None:
    """GenerationConfig.two_plane_softmax as typed: True (--two-plane-softmax), False
    (--no-two-plane-softmax) or None (the checkpoint's default). Both typed is refused."""
    on, off = getattr(args, "two_plane_softmax", False), getattr(
        args, "no_two_plane_softmax", False
    )
    if on and off:
        raise SystemExit("--two-plane-softmax and --no-two-plane-softmax exclude each other")
    return True if on else False if off else None


def per_token_down_proj_request(args) -> bool | None:
    """GenerationConfig.per_token_down_proj as typed: True (--per-token-down-proj), False
    (--no-per-token-down-proj) or None (the checkpoint's default). Both typed is refused."""
    on = getattr(args, "per_token_down_proj", False)
    off = getattr(args, "no_per_token_down_proj", False)
    if on and off:
        raise SystemExit("--per-token-down-proj and --no-per-token-down-proj exclude each other")
    return True if on else False if off else None


# Every flag in the tree, declared once: dest -> (the flag a user types, its parser options).
# A family opts in by naming the dest in its driver's OPTIONS.
_FLAGS: dict[str, tuple[str, dict]] = {
    "output_dir": (
        "--output-dir",
        dict(
            type=Path,
            default=None,
            help="artifact directory (default build/<tag>/axscript, the layout axzoo resolves)",
        ),
    ),
    "device": (
        "--device",
        dict(
            default=None,
            help="Metis device to run on: name (e.g. metis-0:2d:0) or index; default is the first",
        ),
    ),
    "cal_device": (
        "--cal-device",
        dict(
            default="",
            help="torch device for build-time calibration: 'cpu' / 'cuda' (default auto-detects a GPU)",
        ),
    ),
    "cal_threads": (
        "--cal-threads",
        dict(
            type=int,
            default=None,
            metavar="N",
            help=f"torch threads for build-time calibration (default {DEFAULT_CAL_THREADS}). Fixed "
            "so two hosts build the same artifact: the thread count changes the calibrated weights",
        ),
    ),
    # `--num-cal` and `--seq-len` are spelled as `axzoo build` spells them, and mean the same
    # thing, because a customer reads a generated recipe and a hand-authored one side by side.
    "num_cal": (
        "--num-cal",
        dict(
            type=int,
            default=None,
            metavar="N",
            help="calibration sample count for this build only (default: the model's own)",
        ),
    ),
    "seq_len": (
        "--seq-len",
        dict(
            type=int,
            default=None,
            metavar="N",
            help="compile sequence length for this build only, where the family has one",
        ),
    ),
    # Text models only: the prefill graph's query width. `run` / `benchmark` follow the
    # artifact's own value (pipeline.json), so this shapes a build and nothing else.
    "chunk_len": (
        "--chunk-len",
        dict(
            type=int,
            default=None,
            metavar="N",
            help="`build`: prefill chunk width in tokens for this build only, where the family "
            "has one; the prompt is ingested chunk by chunk against the full context. Smaller "
            "chunks shrink the prefill graph's per-sequence working set (what a batched build "
            "is bounded by) at the cost of more prefill calls",
        ),
    ),
    # The LLM build's down_proj input clip (GenerationConfig.clip_down_proj): off everywhere, or
    # forced on for an architecture that does not clip by default. The llm door only.
    "no_clip_down_proj": (
        "--no-clip-down-proj",
        dict(
            action="store_true",
            help="`build`: keep every text-decoder down_proj input range at its calibrated "
            "min/max, even where the architecture clips it by default "
            "(GenerationConfig.clip_down_proj=False). Excludes --clip-down-proj",
        ),
    ),
    "clip_down_proj": (
        "--clip-down-proj",
        dict(
            action="store_true",
            help="`build`: clip the text-decoder down_proj input ranges (searched per layer) "
            "even where the architecture does not by default "
            "(GenerationConfig.clip_down_proj=True). Excludes --no-clip-down-proj",
        ),
    ),
    # The LLM build's two-plane softmax weights (GenerationConfig.two_plane_softmax).
    "two_plane_softmax": (
        "--two-plane-softmax",
        dict(
            action="store_true",
            help="`build`: softmax weights as two int8 planes, each multiplied by V in its own "
            "accumulation, even where the checkpoint does not by default "
            "(GenerationConfig.two_plane_softmax=True; Metis qwen3 only). The default follows "
            "the hub checkpoint id and core count, so a --weights build asks for it here. "
            "Excludes --no-two-plane-softmax",
        ),
    ),
    "no_two_plane_softmax": (
        "--no-two-plane-softmax",
        dict(
            action="store_true",
            help="`build`: keep the int8 softmax weights, even where the checkpoint runs two "
            "planes by default (GenerationConfig.two_plane_softmax=False). Excludes "
            "--two-plane-softmax",
        ),
    ),
    # The LLM build's per-token down_proj input (GenerationConfig.per_token_down_proj).
    "per_token_down_proj": (
        "--per-token-down-proj",
        dict(
            action="store_true",
            help="`build`: quantize the text decoder's down_proj input per token (absmax / 127 "
            "per row) instead of with the static scale, even where the checkpoint does not by "
            "default (GenerationConfig.per_token_down_proj=True; Metis qwen3 only). The default "
            "follows the hub checkpoint id and core count, so a --weights build asks for it "
            "here. Excludes --no-per-token-down-proj",
        ),
    ),
    "no_per_token_down_proj": (
        "--no-per-token-down-proj",
        dict(
            action="store_true",
            help="`build`: keep the static down_proj input scale, even where the checkpoint "
            "quantizes it per token by default (GenerationConfig.per_token_down_proj=False). "
            "Excludes --per-token-down-proj",
        ),
    ),
    # Build from your OWN weights. Each names a file or a directory you trained. A build from
    # other weights lands in a directory keyed to them at every door, so `run`, `benchmark`
    # and `eval` take the same `--weights` to find it.
    # `--weights` rather than `--repo-id` because the value is a directory as often as it is
    # a hub id, and rather than `--backbone` because for a classification fine-tune the head
    # is in the same checkpoint: it names what is being replaced, not what is inside it.
    "weights": (
        "--weights",
        dict(
            default=None,
            metavar="ID_OR_DIR",
            help="weights to build from: a Hugging Face repo id, or a local directory in "
            "checkpoint layout, a config file beside the weights. A bare state dict is not "
            "one, and is refused naming the config file it could not find "
            "(default: the weights the model ships). A build from other weights lands in "
            "its own directory: pass the same --weights to run, benchmark and eval to use it",
        ),
    ),
    "head": (
        "--head",
        dict(
            default=None,
            metavar="PATH",
            help="your own output head weights, where the model has a head of its own. This "
            "one IS a bare state dict of the head's layers, in the published UNFOLDED form, "
            "not a head already collapsed into a single matrix. The class count is read from "
            "it, so a head predicting a different number of classes needs nothing else "
            "(default: the head the model ships)",
        ),
    ),
    "calibration": (
        "--calibration",
        dict(
            default=None,
            metavar="DIR_OR_ID",
            help="calibration data to fit the int8 scales and the activation ranges on: a "
            "local directory or a Hugging Face dataset id. Match it to the data you will "
            "deploy on, because out-of-domain calibration does not error, it quietly costs "
            "accuracy (default: the model's own calibration set)",
        ),
    ),
    "interactive": (
        "--interactive",
        dict(
            action="store_true",
            help="`run` only: a multi-turn session, where the family has one",
        ),
    ),
    "think": (
        "--think",
        dict(
            nargs="?",
            const=True,
            default=False,
            choices=("low", "medium", "xhigh"),
            help="`run --interactive` only: turn on the model's thinking mode, optionally at a "
            "reasoning effort (bare: the template's default, xhigh on Qwen3.8)",
        ),
    ),
    "quantized_model": (
        "--quantized-model",
        dict(
            type=Path,
            default=None,
            metavar="DIR",
            help="`build` only: reuse a calibrated `quantized_model/` dir from a prior build "
            "instead of recalibrating; a build that does not save its bundle uses it in "
            "place rather than copying it beside the artifact",
        ),
    ),
    "save_quantized_model": (
        "--no-save-quantized-model",
        dict(
            action="store_false",
            dest="save_quantized_model",
            default=True,
            help="`build` only: skip persisting the calibrated `quantized_model/` bundle "
            "beside the artifact. A build saves it by default, so a later build can point "
            "--quantized-model at it without recalibrating; pass this flag to skip "
            "that disk cost for a build you know you will not reuse",
        ),
    ),
    # How the answer is DELIVERED, not what it is: the same tokens either way. A generation
    # driver already yields per token, so the whole answer arriving at once is a property of
    # the printer and not of the device, and a long answer is worth watching arrive.
    "stream": (
        "--stream",
        dict(
            action="store_true",
            help="`run` only: print each token as it is generated, instead of the whole "
            "answer once generation ends. A single answer only: several --prompt lanes "
            "still print together once they end",
        ),
    ),
    # Opt-in because the reference is a second model load and an fp32 prefill per question.
    "fp32": (
        "--fp32",
        dict(
            action="store_true",
            help="`run` only: also print the fp32 reference's probability per option",
        ),
    ),
    # Where the lm_head runs. Spelled and defaulted as `python -m model_axscript.llm.build`
    # spells it, so the two build commands agree on the artifact they make for one model: the
    # implementation's device head where it has one, the host gemv otherwise or on request.
    "device_lm_head": (
        "--device-lm-head",
        dict(
            action=argparse.BooleanOptionalAction,
            default=None,
            help="`build` / `run` / `benchmark`: run the lm_head on device as an int8 vocab "
            "projection instead of the host fp16 gemv, as `python -m model_axscript.llm.build` "
            "does. Default: on where the implementation provides one; pass "
            "--no-device-lm-head to force the host gemv",
        ),
    ),
    "tasks": (
        "--tasks",
        dict(nargs="+", default=None, help="`eval` only: the accuracy tasks to score"),
    ),
    "num_eval_samples": (
        "--num-eval-samples",
        dict(type=int, default=None, help="`eval` only: per-task sample cap"),
    ),
    "engine": (
        "--engine",
        dict(
            default=None,
            help="`eval` only: score one leg instead of both; the driver names the legs it has",
        ),
    ),
    # Which part the artifact targets, and how much of it. Declared without `choices` for the
    # same reason `--engine` is: the driver names the values it has, and the config refuses an
    # unknown generation by name. Left unset, the core count follows the generation (a whole
    # Omega part is 4 cores, a whole Europa 8), so the pair cannot be set half-way.
    "generation": (
        "--generation",
        dict(
            default=None,
            metavar="NAME",
            help="`build` / `run` / `benchmark`: hardware generation the artifact targets, e.g. OMEGA / EUROPA; applies to the build, and a `run` or `benchmark` without it loads an existing build as the generation it was built for. A vision card keys its default output directory by it, so its `run` and `benchmark` name the same --generation as its `build`, and it refuses, rather than rebuilds, a directory holding a build for another generation",
        ),
    ),
    "num_cores": (
        "--num-cores",
        dict(
            type=int,
            default=None,
            metavar="N",
            help="`build` / `run` / `benchmark`: AI cores the build spans; default is the whole part for the "
            "chosen generation",
        ),
    ),
    "target_control_ir": (
        "--target-ctrl",
        dict(
            dest="target_control_ir",
            action="store_true",
            help="target ControlIR instead of ATEX",
        ),
    ),
    "batch_size": (
        "--batch-size",
        dict(
            type=int,
            default=None,
            metavar="N",
            help="`build` / `run` / `benchmark`: sequences the compiled graphs process per call. "
            ">1 amortizes the decode weight load across the batch, raising total throughput at "
            "the cost of per-sequence latency; it needs an implementation whose kernels carry a "
            "batch axis, and is refused by name otherwise. Prefill and decode both take N "
            "sequences: a symmetric (non-split) build",
        ),
    ),
    "prefill_batch_size": (
        "--prefill-batch-size",
        dict(
            type=int,
            default=None,
            metavar="N",
            help="`build` only: sequences the compiled prefill graph processes per call. See "
            "--batch-size",
        ),
    ),
    "decode_batch_size": (
        "--decode-batch-size",
        dict(
            type=int,
            default=None,
            metavar="N",
            help="`build` / `run` / `benchmark`: sequences the compiled decode graph processes "
            "per call, which is also the row count every persistent state tensor (the KV "
            "cache) is allocated at. See --batch-size",
        ),
    ),
    # Text models only: a ladder of attention spans compiled into one artifact, so a decode
    # step or a prefill only attends over the shortest bucket that covers the longest live
    # sequence.
    "context_buckets": (
        "--context-buckets",
        dict(
            type=_context_buckets,
            default=None,
            metavar="N,N,...",
            help="`build` only: comma-separated attention spans to compile into this artifact, "
            "e.g. 128,256,512,1024,2048,4096 (must end at the compiled context length). Each "
            "bucket still allocates the full KV cache; only the attended span shrinks. Default: "
            "one bucket, the full context length",
        ),
    ),
    "no_bucket_prefill": (
        "--no-bucket-prefill",
        dict(
            action="store_true",
            help="`build` only: only compile context length buckets for decode, and compile prefill at the full context. "
            "Set to true in order to reduce the graph count and avoid running out of program memory.",
        ),
    ),
    # The batched spelling of the prompt, which only the text driver declares. The positional
    # prompt is joined into ONE string, so `run <tag> Hello World` is one prompt and there is
    # no way to fill a second lane of a batched artifact from it. Repeating this flag names
    # one prompt per lane; the driver refuses more prompts than the artifact has lanes.
    "prompt": (
        "--prompt",
        dict(
            action="append",
            default=None,
            metavar="TEXT",
            help="`run` only: a prompt to answer; repeat it to answer several at once on an "
            "artifact built with --batch-size N, one prompt per lane, e.g. "
            "`run <tag> --batch-size 2 --prompt 'Hi' --prompt 'Bye'`. Use it instead of the "
            "positional prompt, which is always a single prompt",
        ),
    ),
    # Media for `run` / `benchmark`, which only a vision-language driver declares. Flags
    # rather than positionals because the prompt is already positional: `run <tag> what is
    # this` would otherwise bind `what` as the picture. Spelled as the model's own run CLI
    # spells them, so nothing has to be translated or sniffed on the way down.
    "image": (
        "--image",
        dict(
            action="append",
            default=None,
            metavar="PATH_OR_URL",
            help="`run` only: picture to ask about; repeat the flag for more than one",
        ),
    ),
    "video": (
        "--video",
        dict(
            default=None,
            metavar="PATH_OR_URL",
            help="`run` only: clip to ask about, instead of --image",
        ),
    ),
    "frames": (
        "--frames",
        dict(
            type=int,
            default=None,
            help="frames to sample from --video, spread over the clip; the context caps the "
            "count and a refusal names the largest that fits (LFM2.5-VL: at most 6 at 2048)",
        ),
    ),
    # Answer length and sampling, spelled identically by all three vision-language drivers.
    # Every default is None so an untyped knob is not forwarded and the driver's own default
    # stands: they disagree, and an unset sampler flag never reaches `generate()` at all.
    "max_new_tokens": (
        "--max-new-tokens",
        dict(
            type=int,
            default=None,
            metavar="N",
            help="`run` / `benchmark`: answer length cap (default: the driver's own)",
        ),
    ),
    # A benchmark at an exact size, the way a device-only simulation is run: a prompt of N
    # positions and, with --ignore-eos, an answer of M. `benchmark` only: a text prompt is as
    # long as the tokenizer makes it. One meaning at every door; a driver gets the sizes.
    "prompt_tokens": (
        "--prompt-tokens",
        dict(
            type=prompt_token_sizes,
            default=None,
            metavar="N",
            help="`benchmark` only: time a prompt of exactly N tokens (not about N), the "
            "model's default prompt repeated, instead of a text prompt",
        ),
    ),
    "ignore_eos": (
        "--ignore-eos",
        dict(
            action="store_true",
            help="`benchmark` only: generate exactly --max-new-tokens tokens, without stopping "
            "at an end of sequence",
        ),
    ),
    "greedy": (
        "--greedy",
        dict(
            action="store_true",
            help="`run` only: turn sampling off, for a reproducible answer",
        ),
    ),
    "temperature": (
        "--temperature",
        dict(type=float, default=None, help="`run` only: sampling temperature"),
    ),
    "top_p": (
        "--top-p",
        dict(type=float, default=None, help="`run` only: nucleus sampling threshold"),
    ),
    "top_k": (
        "--top-k",
        dict(type=int, default=None, metavar="N", help="`run` only: top-k sampling cutoff"),
    ),
    "min_p": (
        "--min-p",
        dict(type=float, default=None, help="`run` only: minimum-probability sampling floor"),
    ),
    "repetition_penalty": (
        "--repetition-penalty",
        dict(type=float, default=None, help="`run` only: penalty applied to repeated tokens"),
    ),
}

# One flag, one meaning, but what a flag's size counts is said where it differs: the help a
# family's door shows in place of the shared one.
_FAMILY_HELP = {
    ("vlm", "prompt_tokens"): dict(
        metavar="N[,N...]",
        help="`benchmark` only: time a prompt of exactly N decoder positions (not about N). "
        "LFM2.5-VL and Ministral 3 time a picture and a question, and N counts the picture's "
        "rows too; the Qwen3-VL sweep and SmolVLM2 time the decoder on text alone. Only "
        "Qwen3-VL takes a list (1024,2048), timing each size. A size below the request is "
        "refused, naming the smallest",
    ),
}

# dest -> the flag a user typed, for a refusal that names what they wrote.
_FLAG_FOR_DEST = {dest: flag for dest, (flag, _) in _FLAGS.items()}

# An input-shape token is a name, optionally suffixed: `name` is exactly one, `name?` at most
# one, `name+` one or more, `name*` any number. Only the last token may repeat, which is what
# keeps the split positional and unambiguous.
_REPEATS = "+*"


def door(family: str) -> str:
    """The command a user types to reach one family."""
    return f"python -m model_axscript.{family}"


def _family_of(directory: Path) -> str:
    """The family a model DIRECTORY sits in, which is the door that answers for it.

    The same rule `registry.family` applies to a tag, read straight off a path the caller
    already holds. Both bulk helpers below use it rather than the registry call, because
    that call re-reads the whole tree per tag and a list of thirty models would pay for
    thirty walks to answer one question.
    """
    return directory.relative_to(_ROOT).parts[0]


def tags(family: str) -> dict[str, Path]:
    """Every tag one door answers for, mapped to its model directory, sorted by tag."""
    return {
        tag: directory
        for tag, directory in registry.models().items()
        if _family_of(directory) == family
    }


def doors() -> list[str]:
    """Every family with a command line of its own, sorted."""
    return sorted({_family_of(directory) for directory in registry.models().values()})


def tag_in(argv: list[str]) -> str | None:
    """The registered tag among what was typed, for a `--help` narrowed to one model.

    Reads the registry, which parses declarations rather than importing packages, so naming a
    tag never costs a torch import. Every tag in the tree is a candidate, not only this
    door's, so a tag typed at the wrong door is answered with the right door rather than with
    "unknown model".
    """
    registered = registry.models()
    return next((token for token in argv if token in registered), None)


def _placeholder(token: str) -> str:
    name = token.rstrip("?+*")
    if token.endswith("+"):
        return f"<{name}> [{name} ...]"
    if token.endswith("*"):
        return f"[{name} ...]"
    if token.endswith("?"):
        return f"[{name}]"
    return f"<{name}>"


def _given(count: int) -> str:
    return f"{count} was given" if count == 1 else f"{count} were given"


def _shape(spec: tuple[str, ...]) -> str:
    """The declared input shape, spelled the way a usage line spells it."""
    return " ".join(_placeholder(token) for token in spec)


def _input_names(driver) -> str:
    """What this family calls its positional input, off its driver.

    The untargeted help has no tag and so no shape, but it does know the family, which is
    enough to stop a vision door offering a prompt and a language door offering an image.
    """
    names = sorted({token.rstrip("?+*") for spec in driver.INPUTS.values() for token in spec})
    return " or ".join(names) or "nothing"


def _input_help(inputs: dict[str, tuple[str, ...]] | None, family_input: str = "input") -> str:
    if not inputs:
        return f"{family_input} for `run` / `benchmark`; the family's default when omitted"
    shapes = "; ".join(f"{verb} {_shape(spec)}" for verb, spec in inputs.items() if spec)
    return f"this model's input: {shapes}" if shapes else "this model takes no input"


def _parser(
    family: str,
    options: set[str] | frozenset[str] | None = None,
    verbs: tuple[str, ...] | None = None,
    inputs: dict[str, tuple[str, ...]] | None = None,
    declared: str | None = None,
    usage: str | None = None,
    family_input: str = "input",
) -> argparse.ArgumentParser:
    """The command line at one door. The arguments narrow it further, for a model's help.

    Narrowing is for `--help` only. A real parse uses the whole surface, so a flag that
    belongs to another family is refused by name rather than reported as an unrecognized
    argument, which does not say which family has it. `declared` is what the driver says
    about the ONE model being asked about, which no shared flag list can carry.

    `usage` is how the parse that accepts everything still PRINTS one family's line: the
    union is the surface a refusal has to reach, and it is also the wall of flags the doors
    exist to stop a user reading.
    """
    parser = argparse.ArgumentParser(
        prog=door(family),
        usage=usage,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=f"Build, run and measure the {family} models in this tree, by tag.",
        epilog="\n\n".join(
            filter(
                None,
                (
                    declared,
                    f"`list` prints every {family} tag with the directory that declares it.",
                ),
            )
        ),
    )
    parser.add_argument("verb", choices=(*(verbs or _VERBS), "list"))
    # The example comes from this family, because a vision user shown an LLM tag reads it as
    # a tag they could type here, and the door would refuse it.
    example = next(iter(tags(family)), "<tag>")
    parser.add_argument("tag", nargs="?", help=f"model tag, e.g. {example} (see `list`)")
    parser.add_argument("input", nargs="*", help=_input_help(inputs, family_input))
    for dest, (flag, kwargs) in _FLAGS.items():
        if options is None or dest in options:
            parser.add_argument(flag, **{**kwargs, **_FAMILY_HELP.get((family, dest), {})})
    return parser


def _split_forwarded(argv, args, extra) -> tuple[list[str], list[str]] | None:
    """Take a forwarding driver's flags out of `argv` before argparse sees them again.

    argparse cannot know the arity of a flag it was never told about, and CPython changed
    its guess: up to 3.12.3 the word after an unknown option went with the option, from
    3.12.x on it goes to the `input*` positional. So `--iters 256` reached the driver as a
    bare `--iters` and a prompt of "256". The driver says which of its flags take a value;
    those are glued as `--flag=value`, a switch keeps the words after it, and what is left
    is parsed again. None when there is nothing to forward to.
    """
    if not extra or args.tag is None or args.verb == "list":
        return None
    try:
        driver = _driver_for(args.tag)
    except KeyError:
        return None  # an unknown tag is refused by name further down
    valued_options = getattr(driver, "valued_options", None)
    if not getattr(driver, "FORWARDS_UNKNOWN", False) or valued_options is None:
        return None
    valued, declared = valued_options(args.tag, args.verb)
    # Only what the driver declares: a flag it cannot vouch for keeps argparse's own parse,
    # so taking flags out never reads one worse than the door did before.
    unknown = {token.split("=")[0] for token in extra if token.startswith("-")} & declared
    if not unknown:
        return None
    forwarded, rest, index = [], [], 0
    while index < len(argv):
        token = argv[index]
        if token.startswith("-") and token.split("=")[0] in unknown:
            follower = argv[index + 1] if index + 1 < len(argv) else None
            if "=" not in token and token in valued and follower is not None:
                forwarded.append(f"{token}={follower}")
                index += 2
                continue
            forwarded.append(token)
        else:
            rest.append(token)
        index += 1
    return forwarded, rest


def _declared_by(driver, tag: str) -> str | None:
    """What this model declares about itself, for its own `--help`.

    Optional: a driver with nothing model-specific to add declares no `describe`.
    """
    describe = getattr(driver, "describe", None)
    return describe(tag) if describe else None


def _driver(family: str):
    """The family's driver: what a verb does for every model in that family.

    Imported by family name rather than selected from a table, so adding a family is adding
    a directory. A driver names its own verbs, options and input shapes, which is what lets
    this module own the whole flag surface without knowing what any family can do.
    """
    name = f"model_axscript.{family}.shared.entry"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as missing:
        if missing.name != name:  # a real import error inside the driver, not a missing driver
            raise
        raise SystemExit(
            f"family {family!r} has no driver: expected {name.replace('.', '/')}.py"
        ) from missing


def surface(family: str) -> tuple[tuple[str, ...], frozenset[str], str]:
    """The verbs, the options and the input name one door offers: its family driver's.

    Ordered by `_VERBS` so the usage line is stable whatever order the driver declares.
    """
    driver = _driver(family)
    verbs = tuple(verb for verb in _VERBS if verb in driver.VERBS)
    return verbs, driver.OPTIONS, _input_names(driver)


def _driver_for(tag: str):
    """The driver that answers for one MODEL, which is its family's.

    Read HERE rather than inside the driver, because the narrowed `--help`, the verb refusal
    and the input shape are all taken off the driver before anything runs. A model whose
    surface differs from another's differs by FAMILY: a vision-language model takes a picture
    and a clip, and the text model it shares a decoder with takes neither, which is why the
    two sit at doors of their own.
    """
    return _driver(registry.family(tag))


def _wrong_door(family: str, tag: str) -> str | None:
    """Why this tag belongs at another door, or None when it belongs at this one.

    A tag is unique across the tree, so the door it was typed at is enough to know which one
    it should have been. Naming that door beats refusing the tag as unknown, which is what a
    per-family registry lookup would have said and is false.
    """
    home = registry.family(tag)
    if home == family:
        return None
    return (
        f"{tag} belongs to the {home} family, and this is the {family} command line; "
        f"build and run it with `{door(home)}`"
    )


def _unsupported_generation(tag: str, generation) -> str | None:
    """Why `tag` cannot be built for the typed `--generation`, or None when it can.

    Refused here, before the driver: the build would otherwise download and calibrate the
    checkpoint for hours and only then fail in codegen on a kernel the part does not have.
    A model that declares no SUPPORTED_GENERATIONS builds for every generation, and for it a
    name that is no generation at all is left to the driver, which lists the known ones; a
    model that declares the list refuses such a name here, with that list.
    """
    if generation is None:
        return None
    supported = registry.supported_generations(tag)
    if supported is None or str(generation).upper() in supported:
        return None
    repo = Path(registry.__file__).resolve().parent.parent
    declared_in = registry.model_dir(tag).relative_to(repo) / "__init__.py"
    return (
        f"--generation {generation}: {tag} supports only {', '.join(supported)} "
        f"(SUPPORTED_GENERATIONS in {declared_in.as_posix()})"
    )


def _run_generation(args) -> str | None:
    """The generation a load of `args.tag` narrows its default card to, as `RuntimeModel` does.

    `--generation` when typed; else the one the artifact in the output directory was built
    for (its `pipeline.json`); else the model's only supported generation; else None.
    """
    if args.generation is not None:
        return str(args.generation).upper()
    from model_axscript.shared.artifact_contract import built_generation

    output_dir = getattr(args, "output_dir", None) or Path("build") / args.tag / "axscript"
    try:
        return built_generation(output_dir)
    except (OSError, ValueError):  # no build there yet, or an unreadable manifest
        pass
    supported = registry.supported_generations(args.tag) or ()
    return supported[0] if len(supported) == 1 else None


def _device_memory_shortfall(args) -> str | None:
    """Why the selected card has too little DDR for `args.tag`, or None when it has enough.

    Checked before the driver loads anything, for the verbs that load a device (`run`,
    `benchmark`, and `eval` unless it scores the host leg alone): a card smaller than the
    model's REQUIRED_DEVICE_MEMORY_GIB otherwise gets as far as the load and fails there
    (`Out of DDR0 device memory`). The size is the one `axdevice` prints beside the card,
    read without connecting. A model that declares no floor is not checked; a card that
    reports no size is warned about and run; no attached device is left to the driver, whose
    own message says so.
    """
    if args.verb not in ("run", "benchmark", "eval"):
        return None
    # The leg as the driver resolves it: --engine, else the card's EVAL_ENGINE.
    engine = getattr(args, "engine", None) or registry.declared(args.tag, "EVAL_ENGINE")
    if args.verb == "eval" and engine == "host":
        return None
    required = registry.required_device_memory_gib(args.tag)
    if required is None:
        return None
    from model_axscript.shared import runtime

    generation = _run_generation(args)
    # The chat REPL takes no --device (the driver refuses one): it runs on the default pick,
    # which only $AXELERA_METIS_DEVICE steers, so that is the card read and the route named.
    interactive = bool(getattr(args, "interactive", False))
    selector = None if interactive else getattr(args, "device", None)
    try:
        selection = runtime.selected_devices([selector], generation)
    except (ImportError, OSError, RuntimeError, ValueError):  # NoDeviceError: RuntimeError
        # No runtime, no AIPU driver (ConnectionError), no device, a selector matching nothing
        # or two generations: the driver's load refuses each in its own words, where a
        # traceback here would not.
        return None
    if generation is not None and selection.hardware != RUNTIME_GENERATION.get(generation):
        # A --device of the wrong part: the load refuses it as such, which says more than
        # "too little DDR" would.
        return None
    repo = Path(registry.__file__).resolve().parent.parent
    declared_in = (registry.model_dir(args.tag).relative_to(repo) / "__init__.py").as_posix()
    for name, have in selection.board_ddr_gib.items():
        if have is None:
            logger.warning(
                "%s reports no DDR size, so this cannot check that it has the %s GiB of DDR "
                "%s needs; running anyway",
                name,
                f"{required:g}",
                args.tag,
            )
        elif have < required:
            return (
                f"{args.tag} needs a device with at least {required:g} GiB of DDR; {name} has "
                f"{have:g} GiB (REQUIRED_DEVICE_MEMORY_GIB in {declared_in}). Pick a larger "
                + (
                    "card with $AXELERA_METIS_DEVICE: a chat session runs on the default card."
                    if interactive
                    else "card with --device, or $AXELERA_METIS_DEVICE under `axzoo run`."
                )
            )
    return None


def _typed(args, parser, dests) -> str:
    """The flags among `dests` the caller actually typed, comma-joined, or "" for none.

    Compared against the parser's OWN default rather than against None, so a store_true flag
    answers the same question the others do and a default that moves keeps the check honest.
    """
    return ", ".join(
        _FLAG_FOR_DEST[dest] for dest in dests if getattr(args, dest) != parser.get_default(dest)
    )


def _unsupported(driver, args, parser) -> list[str]:
    """The flags the caller typed that this family does not honour."""
    return [
        flag
        for dest, flag in _FLAG_FOR_DEST.items()
        if dest not in driver.OPTIONS and getattr(args, dest) != parser.get_default(dest)
    ]


def _bind_inputs(spec: tuple[str, ...], values: list[str], parser, verb: str, tag: str) -> dict:
    """Bind the positionals to the names the family's driver declared for this verb.

    A bag of strings left every driver to guess which token was which, and gave a family that
    needs two kinds of input no way to say so. The names come from the driver, so the guess is
    a declaration and the arity is refused here, before a driver imports torch to complain.
    """
    if not spec:
        if values:
            parser.error(f"`{verb} {tag}` takes no input, and {_given(len(values))}")
        return {}
    usage = f"`{verb} {tag} {_shape(spec)}`"
    bound: dict[str, str | list[str] | None] = {}
    rest = list(values)
    for token in spec:
        name = token.rstrip("?+*")
        if token[-1] in _REPEATS:
            if token.endswith("+") and not rest:
                parser.error(f"{usage} needs {name}; there is no default")
            bound[name], rest = rest, []
        elif rest:
            bound[name] = rest.pop(0)
        elif token.endswith("?"):
            bound[name] = None
        else:
            parser.error(f"{usage} needs {name}; there is no default")
    if rest:
        parser.error(f"{usage} takes {len(spec)}, and {_given(len(values))}")
    return bound


def _refuse_unsupported_verb(argv: list[str], tag: str, driver) -> None:
    """Refuse a verb this family lacks, in this module's words rather than argparse's.

    The narrowed `--help` parser is built from the family's own VERBS, so an unsupported verb
    reaches it as an invalid-choice error naming the ones it does accept. That is the same
    refusal the full parse makes below, minus the reason, so it is made here first: asking for
    help must not replace an explanation with a shorter one.

    A verb no family has is left alone, so argparse still reports it as the unknown token it is.
    """
    verb = next((token for token in argv if not token.startswith("-")), None)
    if verb is None or verb in driver.VERBS or verb not in _VERBS:
        return
    raise SystemExit(
        f"`{verb}` is not available for {tag}: the {registry.family(tag)} family supports "
        f"{', '.join(driver.VERBS)}"
    )


def main(family: str, argv=None) -> int:
    """Carry out one command at the `family` door. Returns a process exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)

    # Narrowed help, before the full parse: once the tag is typed there is one model, and its
    # own flags and input shape are what a user needs rather than the union over its family.
    #
    # The narrowed parser knows only that family's VERBS, so an unsupported verb reaches it as
    # an argparse invalid-choice. That is a worse message than this module's own refusal, and
    # asking for --help must not downgrade the explanation, so the verb is checked first.
    if "-h" in argv or "--help" in argv:
        tag = tag_in(argv)
        if tag is not None:
            elsewhere = _wrong_door(family, tag)
            if elsewhere:
                raise SystemExit(elsewhere)
            driver = _driver_for(tag)
            _refuse_unsupported_verb(argv, tag, driver)
            _parser(
                family, driver.OPTIONS, driver.VERBS, driver.INPUTS, _declared_by(driver, tag)
            ).parse_args(argv)
        family_verbs, family_options, family_input = surface(family)
        _parser(family, family_options, family_verbs, family_input=family_input).parse_args(argv)

    # The full surface, so a flag another family owns is refused by name below rather than
    # reported as an unrecognized argument, which does not say which door has it. The usage
    # line stays this family's: a user who mistyped a vision command must not be shown the
    # whole tree's flags, which is what the doors were split up to stop.
    verbs, options, family_input = surface(family)
    parser = _parser(
        family,
        usage=_parser(family, options, verbs).format_usage().removeprefix("usage: "),
        family_input=family_input,
    )
    # Collected, not refused, so a FORWARDS_UNKNOWN driver can be handed them; everyone else
    # gets the same usage error a few lines down.
    args, extra = parser.parse_known_args(argv)
    split = _split_forwarded(argv, args, extra)
    if split is not None:
        forwarded, rest = split
        args, leftover = parser.parse_known_args(rest)
        extra = forwarded + leftover

    if args.verb == "list":
        # No tag, so no driver, so nothing to forward an unknown flag to: it can only be a
        # typo here, and the refusal below is never reached for this verb.
        if extra:
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        for tag, directory in tags(family).items():
            print(f"{tag:<16} {directory}")
        return 0
    if args.tag is None:
        parser.error(f"`{args.verb}` needs a model tag; `list` prints them")
    for dest in (
        "num_cal",
        "cal_threads",
        "seq_len",
        "num_cores",
        "chunk_len",
        "batch_size",
        "prefill_batch_size",
        "decode_batch_size",
        "max_new_tokens",
    ):
        value = getattr(args, dest)
        # A VLM card spells "one whole-context prefill" as --chunk-len 0, to override a
        # chunked default; the text families have no such spelling.
        if dest == "chunk_len" and family == "vlm" and value == 0:
            continue
        if value is not None and value <= 0:
            parser.error(f"{_FLAG_FOR_DEST[dest]} must be positive")

    try:
        registry.model_dir(args.tag)
    except KeyError as unknown_tag:
        parser.error(str(unknown_tag).strip('"'))
    elsewhere = _wrong_door(family, args.tag)
    if elsewhere:
        parser.error(elsewhere)

    driver = _driver_for(args.tag)
    if args.verb not in driver.VERBS:
        parser.error(
            f"`{args.verb}` is not available for {args.tag}: the {family} family supports "
            f"{', '.join(driver.VERBS)}"
        )
    unsupported = _unsupported(driver, args, parser)
    if unsupported:
        parser.error(
            f"{', '.join(unsupported)}: not available for {args.tag}; the {family} family "
            f"honours {', '.join(sorted(_FLAG_FOR_DEST[d] for d in driver.OPTIONS))}"
        )
    # Opt-in, because the other reading of an unknown flag is a typo: a driver wrapping its
    # own CLI receives them, and a family that forwards nothing must still fail here.
    if extra and not getattr(driver, "FORWARDS_UNKNOWN", False):
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    args.extra = extra
    # Build parameters. `eval` only scores an artifact, so there they could only be dropped.
    # `--weights` is not one of them: it also names the directory a build from it lands in.
    baked = _typed(
        args,
        parser,
        (
            "generation",
            "num_cores",
            "target_control_ir",
            "calibration",
            "cal_threads",
            "quantized_model",
            "save_quantized_model",
            "batch_size",
            "prefill_batch_size",
            "decode_batch_size",
            "chunk_len",
            "device_lm_head",
            "context_buckets",
            "no_bucket_prefill",
            "clip_down_proj",
            "no_clip_down_proj",
            "two_plane_softmax",
            "no_two_plane_softmax",
            "per_token_down_proj",
            "no_per_token_down_proj",
        ),
    )
    if baked and args.verb == "eval":
        parser.error(
            f"{baked}: `eval` never builds, so it "
            "cannot choose the part an artifact is compiled for; build it first"
        )
    refused = _unsupported_generation(args.tag, args.generation)
    if refused:
        parser.error(refused)
    # A clip and --interactive are `run`-only; `benchmark` also takes one picture, which every
    # VLM benchmark CLI declares as --image. Both are checked after the
    # not-available refusal above, so a family that honours neither is told that rather than
    # being told which verb a flag it cannot use belongs to.
    if args.interactive and args.verb != "run":
        parser.error("--interactive applies to `run`")
    # `run` alone, for the same reason the sampler flags are: it shapes ONE answer as it is
    # produced. `benchmark` prints timings and `eval` prints scores, so there is no answer
    # there to stream, and `build` produces none at all.
    if args.stream and args.verb != "run":
        parser.error("--stream applies to `run`")
    if args.fp32 and args.verb != "run":
        parser.error("--fp32 applies to `run`")
    if args.think and not args.interactive:
        parser.error("--think applies to `run --interactive`")
    # A picture is the one exception: `benchmark` times one picture through the tower, and
    # a positional one already reaches it as `--image`, so the flag spelling of that same
    # request is honoured there too. A clip stays `run`-only.
    media = _typed(
        args,
        parser,
        ("video", "frames") if args.verb == "benchmark" else ("image", "video", "frames"),
    )
    if media and args.verb != "run":
        parser.error(f"{media}: only `run` takes media")
    # --frames is a property OF a video (how much of the clip to sample), so on its own it
    # describes nothing. Silently ignoring it is how a run gets timed at a frame count nobody
    # asked for.
    if args.frames is not None and args.video is None:
        parser.error("--frames samples from --video; name a video to sample, or drop --frames")
    # `--prompt` is the batched spelling of the positional prompt, so the two together would
    # leave the driver to guess which lane the positional words belong to. Refused rather than
    # merged, the same way --frames without --video is. `run`-only for the same reason media
    # is: `benchmark` times one prompt, and the REPL takes its prompts from the terminal.
    if args.prompt is not None:
        if args.verb != "run":
            parser.error(
                "--prompt: only `run` takes it; `benchmark` times its one positional prompt"
            )
        if args.interactive:
            parser.error(
                "--prompt and --interactive: the REPL takes its prompts from the terminal"
            )
        if args.input:
            parser.error(
                "--prompt and a positional prompt: name every prompt with --prompt, or none of "
                "them"
            )
    # Sampling shapes ONE answer, so `run` alone, like media: no benchmark CLI declares a
    # sampler flag. --max-new-tokens is absent here because both CLIs take it.
    sampling = _typed(
        args, parser, ("greedy", "temperature", "top_p", "top_k", "min_p", "repetition_penalty")
    )
    if sampling and args.verb != "run":
        parser.error(f"{sampling}: only `run` samples")
    # Neither `build` nor `eval` generates a free answer, so a length cap names nothing.
    if args.max_new_tokens is not None and args.verb not in ("run", "benchmark"):
        parser.error("--max-new-tokens applies to `run` and `benchmark`")
    # An exact size is a measurement, so `benchmark` alone. A prompt of N tokens replaces the
    # text prompt, so the two together would leave the driver to choose which one to time.
    exact = _typed(args, parser, ("prompt_tokens", "ignore_eos"))
    if exact and args.verb != "benchmark":
        parser.error(f"{exact}: only `benchmark` takes an exact size")
    # Text's rule only. At the vlm door a positional may be a picture, and whether a question
    # may come with a size is each card's: Ministral 3 pads it and SmolVLM2 tiles it, and the
    # vlm driver refuses one for a card that declares no `PROMPT_TOKENS_PADS_QUESTION`.
    if args.prompt_tokens is not None and args.input and family != "vlm":
        parser.error(
            "--prompt-tokens and a prompt: --prompt-tokens builds the prompt itself; drop one"
        )
    if args.ignore_eos and args.max_new_tokens is None:
        parser.error("--ignore-eos needs --max-new-tokens: the answer length to generate")
    args.inputs = _bind_inputs(
        driver.INPUTS.get(args.verb, ()), args.input, parser, args.verb, args.tag
    )
    shortfall = _device_memory_shortfall(args)
    if shortfall:
        raise SystemExit(f"error: {shortfall}")
    try:
        return driver.run(args.tag, args.verb, args)
    except KeyboardInterrupt:
        # Ctrl-C is how a build or a long answer is STOPPED, so it is an outcome and not a
        # fault: the driver has already closed off whatever it had produced, and what is left
        # for this module to decide is the status. A traceback instead would bury the driver's
        # own last line under a stack naming a wait loop no caller can act on. 128 + the
        # signal is what every caller of a command line already reads.
        print("interrupted", file=sys.stderr)
        return 128 + signal.SIGINT
    except AxScriptArtifactError as refused:
        raise SystemExit(f"error: {refused}") from None
