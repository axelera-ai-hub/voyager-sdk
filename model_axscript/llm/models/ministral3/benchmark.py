# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""What a compiled Ministral 3 artifact costs: vision, prefill, decode, end to end.

Three figures, each measured where the work happens and each runnable on its own::

    python -m model_axscript.llm.models.ministral3.benchmark --artifact-dir build/ministral-3-3b-instruct-2512 --image photo.jpg
    python -m model_axscript.llm.models.ministral3.benchmark --artifact-dir build/ministral-3-3b-instruct-2512 --vision-only
    python -m model_axscript.llm.models.ministral3.benchmark --artifact-dir build/ministral-3-3b-instruct-2512 --text-only --json
    python -m model_axscript.vlm benchmark ministral-3-3b-instruct-2512 --image photo.jpg \\
        --prompt-tokens 1024     # one picture in a prompt of exactly 1024 positions

* **vision**: one dispatch per picture at the compiled grid, timed over ``--iters`` runs
  after a warm one.
* **prefill**: the decoder ingesting the whole prompt in one call. The graph is compiled
  for the artifact's context, so this is a constant, not a function of the prompt.
* **decode**: device dispatch plus the host lm_head, per generated token, reported
  separately because the host share is not noise: the lm_head is a [vocab x hidden] fp16
  gemv on the host.

Everything is timed through the HuggingFace shim's ``RunStats``, so a figure here and a
report row are the same quantity.

Medians, not means: a single slow first run (page faults, clock ramp) would otherwise
dominate, and the median is what a steady stream of prompts sees.

One device setting dominates every figure below and is not this code's to set:
``axtrace --slog-level err``, worth ~15x on every stage. The benchmark cannot detect it.
"""

from __future__ import annotations

import argparse
import json as jsonlib
import logging

from ...shared import vl_benchmark as bench
from ...shared.vl_benchmark import PROMPT as _PROMPT

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    from .pipeline import add_artifact_args

    parser = argparse.ArgumentParser(
        prog="ministral3 benchmark", description=__doc__.splitlines()[0]
    )
    add_artifact_args(parser)
    parser.add_argument("--image", default=None, metavar="PATH_OR_URL")
    # The front door hands a positional question over as `--prompt <text>`.
    parser.add_argument("--prompt", default=_PROMPT, help="The question every timed run asks.")
    bench.add_run_args(parser, max_new_tokens=32)
    parser.add_argument("--json", action="store_true", help="Emit the numbers as JSON.")
    return parser


def load(args):
    """The artifact, as a transformers model."""
    from . import hf_model

    hf_model.register_auto()
    return hf_model.AxMinistral3ForConditionalGeneration.from_artifact(
        args.artifact_dir, args.repo_id, generation=args.generation
    )


def _synthetic_image(model):
    return bench.noise_picture(*model.image_shape)


def _inputs(model, text: str, images=None):
    """One user turn through the artifact's processor, as `generate` takes it."""
    # Deferred: the run module imports this package's pipeline, and the zoo imports this
    # module without the run CLI.
    from .ministral3_run import build_inputs

    return build_inputs(model, text, images=images or None)


def exact_inputs(
    model, n_tokens: int, max_new_tokens: int, images, prompt: str = _PROMPT, *, default=False
):
    """One turn of exactly ``n_tokens`` decoder positions, the [IMG] rows included."""
    try:
        return bench.exact_inputs(
            lambda text: _inputs(model, text, images),
            n_tokens,
            prompt,
            context_len=model.context_len,
            max_new_tokens=max_new_tokens,
            default_answer=default,
        )
    except ValueError as refused:
        raise SystemExit(f"error: {refused}") from None


def vision_benchmark(model, image, iters: int) -> dict:
    """Median seconds per dispatch and per picture, plus the token count."""
    from .pipeline import render

    pipeline = model.pipeline
    messages = [{"role": "user", "content": [{"type": "image"}]}]
    inputs = render(pipeline.processor, pipeline.config, messages, [image])
    return bench.time_vision(
        pipeline.vision.encode,
        inputs.patches,
        dispatches=inputs.patches.shape[0] // pipeline.config.vision.num_patches,
        iters=iters,
    )


def measure_for_report(
    model, *, max_new_tokens: int, vision_iters: int, prompt: str = _PROMPT, image=None
) -> dict:
    """Both towers timed for `axzoo report`, in the shape `bench.report_measurement` sets."""
    # The report passes a real picture because its row records the answer; None falls back
    # to the synthetic frame. Fitted to the compiled geometry either way.
    image = model.fit_images([image])[0] if image is not None else _synthetic_image(model)
    vision = vision_benchmark(model, image, vision_iters)
    inputs = _inputs(model, prompt, [image])
    generated = bench.timed_request(model, inputs, max_new_tokens)
    pipeline = model.pipeline
    return bench.report_measurement(
        model.stats,
        prompt=prompt,
        response=bench.answer_text(model.processor, inputs, generated),
        repo_id=pipeline.repo_id,
        context_len=model.context_len,
        generation=pipeline.generation,
        cores=model.num_cores,
        image_size=list(model.image_shape),
        load_s=model.load_s,
        # `latency_ms` is the report's name for `picture_ms`.
        vision={**vision, "latency_ms": vision["picture_ms"]},
    )


def prepare_row(model, prompt: str, image):
    """One request (a picture and a question) ready for a batched decoder, `vlm_batch`'s seam.

    Rendered and encoded exactly as a batch-1 run does it (`build_inputs`, then the shim's
    `_vision_inputs` and the pipeline's `prepare_inputs`), with the picture fitted to the
    compiled grid as `measure_for_report` fits it; the tower runs at batch 1. The context is
    the row's `Ministral3Prompt`, which the text implementation splices per lane.
    """
    from time import perf_counter

    from ...vlm_batch import PreparedRow

    image = model.fit_images([image])[0] if image is not None else _synthetic_image(model)
    inputs = _inputs(model, prompt, [image])
    vision = model._vision_inputs(
        inputs["input_ids"], inputs["pixel_values"], inputs.get("image_sizes")
    )
    # What the batch-1 shim's `stats.vision_s` brackets: `prepare_inputs` alone (the tower
    # runs inside it), so a batch row's TTFT and its batch-1 row's count the same work.
    started = perf_counter()
    context = model.pipeline.prepare_inputs(vision)
    vision_s = perf_counter() - started
    ids = [int(t) for t in context.input_ids]
    return PreparedRow(ids=ids, context=context, vision_s=vision_s)


def batch_handles(model) -> dict:
    """The decoder pieces `vlm_batch.drive_rows` drives, off a loaded artifact."""
    pipeline = model.pipeline
    return {
        "impl": pipeline.impl,
        "runtime": pipeline.text_runtime,
        "tokenizer": pipeline.tokenizer,
        "host_params": pipeline.host_params,
        "context_len": model.context_len,
    }


def main(argv=None, *, prompt_tokens: tuple[int, ...] | None = None) -> int:
    """`prompt_tokens`: the size the door parsed from `--prompt-tokens`; one size here."""
    args = _parser().parse_args(argv)
    size = bench.one_size(prompt_tokens)
    default = not bench.typed(argv, "--max-new-tokens")
    bench.refuse_an_untimed_size(size, "--vision-only", args.vision_only)
    context_len = bench.compiled_context(args.artifact_dir) if size else None
    if context_len is not None:  # before the load and the vision timing; `exact_inputs` again
        bench.refuse_sizes((size,), args.max_new_tokens, context_len, default_answer=default)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")

    from .pipeline import load_image

    model = load(args)
    image = model.fit_images(load_image(args.image)) if args.image else _synthetic_image(model)
    # Rendered before anything is timed, so a size below the request is refused at once. The
    # text-only figure is timed at the same size as the end-to-end one: the decoder prefills
    # the same number of positions either way, [IMG] rows or filler.
    text_inputs = end_to_end_inputs = None
    if not args.vision_only:
        text_inputs = (
            exact_inputs(model, size, args.max_new_tokens, None, args.prompt, default=default)
            if size
            else _inputs(model, args.prompt)
        )
    if not (args.vision_only or args.text_only):
        end_to_end_inputs = (
            exact_inputs(model, size, args.max_new_tokens, [image], args.prompt, default=default)
            if size
            else _inputs(model, args.prompt, [image])
        )
    pipeline = model.pipeline
    results = {
        "artifact": str(args.artifact_dir),
        "repo_id": pipeline.repo_id,
        "geometry": model.image_geometry,
        "image_tokens": pipeline.config.vision.num_merged,
        "cores": model.num_cores,
        "generation": pipeline.generation,
        "context_len": model.context_len,
        "load_s": model.load_s,
    }
    if not args.text_only:
        results["vision"] = vision_benchmark(model, image, args.iters)
    if text_inputs is not None:
        results["text"] = bench.time_text(
            model, text_inputs, iters=args.iters, max_new_tokens=args.max_new_tokens
        )
    if end_to_end_inputs is not None:
        results["end_to_end"] = bench.end_to_end(model, end_to_end_inputs, args.max_new_tokens)

    if args.json:
        print(jsonlib.dumps(results, indent=2))
        return 0
    print(
        f"\n{results['repo_id']}: {results['geometry']}px vision ({results['image_tokens']} "
        f"image tokens), {results['context_len']}-token context, {results['cores']} core(s), "
        f"{results['generation']}, loaded in {results['load_s']:.1f}s"
    )
    bench.print_sections(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
