# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""What each verb DOES for the decision family, once its door has parsed the command line.

A decision model's device graph is its backbone's, prefill only, so `build` is the backbone
family's build: the same calibration, generation overrides and run-size checks, by delegation
rather than a second copy. What belongs to this family is what the model returns. A card
declares these seams:

* `load_head(config)`: the host head of the checkpoint the artifact was built from, refusing
  a checkpoint that has none, before anything loads;
* `parse_request(prompt)`: a `run` input as a request, refused by name if malformed;
* `load_device(artifact_dir, device)`: the compiled backbone, with a `release()`;
* `decide(model, requests, config, fp32)`: the text `run` prints, the probability per option
  of each question, with the fp32 reference's beside it when `fp32`;
* `benchmark(model, config)`: one decision timed on the device, as a report row
  (`seq_len`, `ttft_ms`), which `axzoo report` files as it is;
* `decision_call(model, config)`: one untimed decision and its token count, which each copy
  of a report's copies row times.

A card whose backbone is a two-tower VLM also declares `compile_towers(repo_id, out_dir,
**kwargs)`, its `build`, and may declare `DEFAULT_PROMPT`, the request `run` takes when given
none.

There is no `eval` verb: a decision model's accuracy is a task score over a labelled suite,
which the zoo owns (`axzoo eval`), as it does for vision models.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
from pathlib import Path

from model_axscript import registry
from model_axscript.llm.shared.entry import (  # noqa: F401 (the zoo reads default_output_dir)
    default_output_dir,
    weights_dir,
)
from model_axscript.shared.artifact_contract import (
    artifact_checkpoint,
    artifact_metadata,
    checkpoint_conflict,
    not_built,
)

VERBS = ("build", "run", "benchmark")
# The backbone's build flags. No decode or sampler flags: nothing is generated. `--batch-size`
# builds the prefill for that many question rows per call. The request is the positional input.
OPTIONS = frozenset(
    {
        "output_dir",
        "device",
        "cal_device",
        "cal_threads",
        "fp32",
        "num_cal",
        "weights",
        "calibration",
        "seq_len",
        "chunk_len",
        "generation",
        "num_cores",
        "batch_size",
        "quantized_model",
        "save_quantized_model",
    }
)

# A request is optional on `run`: every card declares a default one in its config.
INPUTS = {"run": ("prompt*",)}

# What only `build` reads: `run` and `benchmark` load what was built, so these would be dropped.
BUILD_ONLY = (
    "num_cal",
    "cal_threads",
    "calibration",
    "seq_len",
    "chunk_len",
    "generation",
    "num_cores",
    "batch_size",
    "quantized_model",
    "save_quantized_model",
)


def is_built(artifact_dir) -> bool:
    """Whether a backbone build finished here: it writes `metadata.json` after the compile."""
    return (Path(artifact_dir) / "metadata.json").is_file()


def built_config(package, artifact_dir, cal_device: str = ""):
    """The card's config for the artifact in `artifact_dir`, at the checkpoint and context it
    was built at: both are compiled in, so the head, the tokenizer, the fp32 reference and the
    rows either leg may read must be that build's, not what the card would build today.
    `cal_device` is where the fp32 reference loads (default: a GPU when there is one)."""
    config = package.make_config(artifact_dir, cal_device=cal_device)
    built = {}
    checkpoint = artifact_checkpoint(artifact_dir)
    if checkpoint:
        built["repo_id"] = checkpoint
    compiled = artifact_metadata(artifact_dir).get("compiled_seq_lens")
    if compiled:
        built["context_len"] = int(compiled[0])
    return dataclasses.replace(config, **built)


def refuse_another_cards_artifact(tag: str, artifact_dir, config) -> None:
    """Refuse an artifact built from another decision card's checkpoint, by that card's tag.

    Every Kev card compiles the same kernel, so only the recorded checkpoint tells them apart.
    A checkpoint no card ships (your own fine-tune) is not refused here: `load_head` checks
    that it is a decision model at all.
    """
    from model_axscript.shared.cli import tags

    for other in tags("decision"):
        if other == tag:
            continue
        theirs = importlib.import_module(registry.package(other)).make_config(artifact_dir)
        if config.repo_id == theirs.repo_id:
            raise SystemExit(
                f"{artifact_dir} holds a {other} artifact ({config.repo_id}), not {tag}: "
                "pass that model's tag, or another --output-dir"
            )


def refuse_a_batched_artifact(artifact_dir) -> None:
    """Refuse a batched decision artifact to a caller that scores it (the eval's adapter).

    A decision is scored at batch 1, against the fp32 leg: a batched call left-pads its rows,
    and a padded row near a tie can flip, so a batch row carries no accuracy. The batched build
    is measured for speed instead (`axzoo report <card> --batch-size N --measure perf`).
    """
    from model_axscript.shared.artifact_contract import decoder_batches, refuse_batched_artifact

    try:
        refuse_batched_artifact(artifact_dir)
    except ValueError:
        prefill, decode = decoder_batches(artifact_dir)
        raise SystemExit(
            f"{artifact_dir} holds a batched decoder (prefill {prefill}, decode {decode}); a "
            "decision is scored at batch 1. Score a batch-1 build, and time this one with "
            f"`axzoo report <card> --backend axscript --batch-size {decode} --measure perf`."
        ) from None


def _refuse_a_batch_the_decoder_cannot_take(tag: str, package, args) -> None:
    """Refuse `--batch-size` above 1 for a card whose decoder carries no batch axis (Kev's)
    before the build: the compile would refuse it too, but only after the calibration."""
    batch_size = getattr(args, "batch_size", None) or 1
    if batch_size <= 1:
        return
    from model_axscript.llm.implementation import get_implementation

    output_dir = args.output_dir or weights_dir(tag, package, args.weights)
    implementation = package.make_config(output_dir).implementation
    if not get_implementation(implementation).supports_batching:
        raise SystemExit(
            f"{tag}: implementation {implementation!r} cannot carry a batch axis "
            f"(supports_batching is off), so --batch-size {batch_size} cannot be built"
        )


def _build_towers(tag: str, package, args) -> int:
    """`build` for a card whose backbone is a two-tower VLM (it declares `compile_towers`):
    the VLM door's own build, with its run-size, weights and rebuild checks. What only a text
    backbone takes is refused by name rather than dropped."""
    from model_axscript.vlm.shared import entry as vlm

    refused = [
        "--" + name.replace("_", "-")
        for name in ("calibration", "chunk_len", "quantized_model")
        if getattr(args, name, None) is not None
    ]
    if getattr(args, "save_quantized_model", True) is False:
        refused.append("--no-save-quantized-model (a two-tower build always writes its bundle)")
    if refused:
        raise SystemExit(f"{', '.join(refused)}: not taken by {tag}'s two-tower build")
    argv = vlm._argv("build", args)
    if args.output_dir is None:
        argv += ["--output-dir", str(weights_dir(tag, package, args.weights))]
    return vlm.main(
        tag,
        package.make_config,
        package.DISPLAY_NAME,
        compile_towers=package.compile_towers,
        run=None,
        benchmark=None,
        argv=argv,
    )


def run(tag: str, verb: str, args) -> int:
    if verb == "build":
        package = importlib.import_module(registry.package(tag))
        if hasattr(package, "compile_towers"):
            return _build_towers(tag, package, args)
        _refuse_a_batch_the_decoder_cannot_take(tag, package, args)
        from model_axscript.llm.shared import entry as decoder

        return decoder.run(tag, verb, args)
    # `save_quantized_model` defaults to True (`--no-save-quantized-model` sets False), so only
    # False was typed; every other flag defaults to None.
    typed = [
        n
        for n in BUILD_ONLY
        if n != "save_quantized_model" and getattr(args, n, None) not in (None, False)
    ]
    if getattr(args, "save_quantized_model", True) is False:
        typed.append("no_save_quantized_model")
    if typed:
        flags = ", ".join("--" + n.replace("_", "-") for n in typed)
        raise SystemExit(f"{flags}: build flags; `{verb}` loads the artifact `build` compiled")
    # The fp32 reference is the only thing `--cal-device` places, and only `run --fp32` loads it.
    fp32 = getattr(args, "fp32", False)
    if verb == "benchmark" and fp32:
        raise SystemExit("--fp32: `benchmark` times the device leg alone; use `run --fp32`")
    if getattr(args, "cal_device", "") and not fp32:
        raise SystemExit("--cal-device places the fp32 reference, which only `run --fp32` loads")
    package = importlib.import_module(registry.package(tag))
    output_dir = args.output_dir or weights_dir(tag, package, args.weights)
    if not is_built(output_dir):
        raise SystemExit(not_built(tag, output_dir))
    conflict = checkpoint_conflict(output_dir, args.weights)
    if conflict:
        raise SystemExit(conflict)
    config = built_config(package, output_dir, args.cal_device)
    refuse_another_cards_artifact(tag, output_dir, config)
    if verb == "run":
        prompt = " ".join(args.inputs["prompt"]) or getattr(package, "DEFAULT_PROMPT", None)
        prompt = prompt or config.prompt
        requests = [package.parse_request(prompt)]
    package.load_head(config)
    model = package.load_device(output_dir, args.device)
    try:
        if verb == "run":
            print(package.decide(model, requests, config, fp32=args.fp32))
        else:
            print(json.dumps(package.benchmark(model, config)))
    finally:
        model.release()
    return 0
