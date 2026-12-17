# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""What a compiled LFM2.5-VL artifact costs: vision, prefill, decode, end to end.

Three figures, each measured where the work happens and each runnable on its own::

    python -m model_axscript.llm.models.lfm2vl.benchmark --artifact-dir build/lfm2.5-vl-450m --image photo.jpg
    python -m model_axscript.llm.models.lfm2vl.benchmark --artifact-dir build/lfm2.5-vl-450m --vision-only
    python -m model_axscript.llm.models.lfm2vl.benchmark --artifact-dir build/lfm2.5-vl-450m --text-only --json
    python -m model_axscript.vlm benchmark lfm2.5-vl-450m --image photo.jpg \
        --prompt-tokens 1024     # one picture in a prompt of exactly 1024 positions

* **vision** -- one dispatch per compiled grid, timed over ``--iters`` runs after a warm
  one. A split picture is several dispatches, so ``--tiles`` measures what a
  high-resolution prompt actually pays.
* **prefill** -- the decoder ingesting the whole prompt in one call. The graph is compiled
  for the artifact's context, so this is a constant, not a function of the prompt.
* **decode** -- device dispatch plus the host lm_head, per generated token, reported
  separately because the host share is not noise: the lm_head is a [vocab x hidden] fp16
  gemv on the host, and it grows with the model like everything else.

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
from ...shared.run_stats import TTFT_PROMPT_LENGTHS
from ...shared.vl_benchmark import PROMPT as _PROMPT

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    from .pipeline import add_artifact_args

    parser = argparse.ArgumentParser(prog="lfm2vl benchmark", description=__doc__.splitlines()[0])
    add_artifact_args(parser)
    parser.add_argument("--image", default=None, metavar="PATH_OR_URL")
    bench.add_run_args(parser, max_new_tokens=32)
    parser.add_argument(
        "--tiles",
        dest="tiles",
        action="store_true",
        default=None,
        help="Time a SPLIT picture: several dispatches and a much longer prompt.",
    )
    parser.add_argument("--json", action="store_true", help="Emit the numbers as JSON.")
    return parser


def _synthetic_image(model):
    return bench.noise_picture(*model.image_shape)


def _inputs(model, text: str, images=None, tiles=None):
    """One user turn through the artifact's processor, as `generate` takes it."""
    messages = [
        {
            "role": "user",
            "content": [
                *({"type": "image"} for _ in images or []),
                {"type": "text", "text": text},
            ],
        }
    ]
    return model.process(messages, images=images or None, split=tiles)


def prepare_row(model, prompt: str, image):
    """One request (a picture and a question) ready for a batched decoder, `vlm_batch`'s seam.

    The request `measure_for_report` times (unsplit), through the processor and the batch-1
    tower exactly as `forward` takes it; `vision_s` is what `forward` bills as vision (the
    tower and its host prep). The batch is the decoder's alone.
    """
    from time import perf_counter

    from ...vlm_batch import PreparedRow

    inputs = _inputs(model, prompt, [image], tiles=None)
    vision_inputs = model._vision_inputs(
        inputs["input_ids"],
        inputs.get("pixel_values"),
        inputs.get("spatial_shapes"),
        inputs.get("pixel_attention_mask"),
    )
    started = perf_counter()
    context = model.pipeline.prepare_inputs(vision_inputs)
    vision_s = perf_counter() - started
    ids = [int(t) for t in context.input_ids]
    return PreparedRow(ids=ids, context=context, vision_s=vision_s)


def batch_handles(model) -> dict:
    """The decoder pieces `vlm_batch.drive_rows` drives, off a loaded artifact."""
    pipeline = model.pipeline
    return {
        "impl": pipeline.impl,
        "runtime": pipeline.text_runtime,
        "tokenizer": model.tokenizer,
        "host_params": pipeline.host_params,
        "context_len": model.context_len,
    }


def synthetic_prompt(model, target: int, images, *, tiles=None) -> str:
    """The question padded so the rendered prompt, image rows included, is at most ``target``.

    `axzoo report`'s TTFT sweep (`measure_for_report`), which keys each row by the length it
    got; `--prompt-tokens` builds an exact prompt instead (`exact_inputs`). How many image
    rows there are depends on the geometry and on ``tiles``, so the length is rendered.
    """
    return bench.padded_prompt(
        lambda text: int(_inputs(model, text, images, tiles)["input_ids"].shape[-1]), target
    )


def vision_benchmark(model, image, iters: int, tiles=None) -> dict:
    """Median seconds per dispatch and per picture, plus the token count."""
    from .pipeline import render

    pipeline = model.pipeline
    messages = [{"role": "user", "content": [{"type": "image"}]}]
    inputs = render(pipeline.processor, pipeline.config, messages, [image], split=tiles)
    return bench.time_vision(
        pipeline.vision.encode,
        inputs.patches,
        dispatches=inputs.patches.shape[0] // pipeline.config.vision.num_patches,
        iters=iters,
    )


def measure_for_report(
    model,
    *,
    max_new_tokens: int,
    vision_iters: int,
    prompt: str = _PROMPT,
    image=None,
    time_vision=None,
) -> dict:
    """Both towers timed for `axzoo report`, in the shape `bench.report_measurement` sets."""
    # None keeps the synthetic frame this module's CLI times on; the report passes a real
    # picture, because its row records the ANSWER and noise cannot produce one that shows a
    # tower regression. `process` fits whatever comes in to the compiled geometry, so the
    # dispatch being timed is the same either way.
    image = image if image is not None else _synthetic_image(model)
    # `time_vision(model, image, iters)` is the family's tower timer; another family that
    # shares this decoder loop (LFM3-VL) passes its own, since its tower takes other inputs.
    vision = (time_vision or vision_benchmark)(model, image, vision_iters)
    # UNSPLIT, deliberately: a tile is one dispatch of the same graph, so a split picture
    # times the same tower several times over and carries a much longer prompt with it. One
    # dispatch is the comparable number; `--tiles` on this module's CLI measures the split.
    inputs = _inputs(model, prompt, [image], tiles=None)
    generated = bench.timed_request(model, inputs, max_new_tokens)
    measured = bench.report_measurement(
        model.stats,
        prompt=prompt,
        response=bench.answer_text(model.processor, inputs, generated),
        repo_id=model.pipeline.repo_id,
        context_len=model.context_len,
        generation=model.pipeline.generation,
        cores=model.num_cores,
        image_size=list(model.image_shape),
        load_s=model.load_s,
        # `latency_ms` is the report's name for `picture_ms`.
        vision={**vision, "latency_ms": vision["picture_ms"]},
    )
    # After the request is filed: the sweep's generations replace `model.stats`.
    measured["ttft_ms_by_prompt"] = bench.ttft_by_prompt(
        model,
        lambda target: _inputs(model, synthetic_prompt(model, target, [image]), [image], None),
        TTFT_PROMPT_LENGTHS,
    )
    return measured


def exact_inputs(
    model, n_tokens: int, max_new_tokens: int, images=None, *, tiles=None, default_answer=False
):
    """One turn of exactly ``n_tokens`` decoder positions, the picture's rows included."""
    try:
        return bench.exact_inputs(
            lambda text: _inputs(model, text, images, tiles),
            n_tokens,
            context_len=model.context_len,
            max_new_tokens=max_new_tokens,
            default_answer=default_answer,
        )
    except ValueError as refused:
        raise SystemExit(f"error: {refused}") from None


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

    from .lfm2vl_run import load
    from .pipeline import load_image

    model = load(args)
    image = load_image(args.image) if args.image else _synthetic_image(model)
    # Rendered before anything is timed, so a size below the request is refused at once. The
    # text-only figure is timed at the same size as the end-to-end one: the decoder prefills
    # the same number of positions either way, picture rows or filler.
    text_inputs = end_to_end_inputs = None
    if not args.vision_only:
        text_inputs = (
            exact_inputs(model, size, args.max_new_tokens, default_answer=default)
            if size
            else _inputs(model, _PROMPT)
        )
    if not (args.vision_only or args.text_only):
        end_to_end_inputs = (
            exact_inputs(
                model,
                size,
                args.max_new_tokens,
                [image],
                tiles=args.tiles,
                default_answer=default,
            )
            if size
            else _inputs(model, _PROMPT, [image], args.tiles)
        )
    results = {
        "artifact": str(args.artifact_dir),
        "geometry": model.image_geometry,
        "cores": model.num_cores,
        "generation": model.pipeline.generation,
        "image_tokens": model.pipeline.config.vision.num_merged,
    }
    if not args.text_only:
        results["vision"] = vision_benchmark(model, image, args.iters, args.tiles)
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
        f"\n{results['geometry']} geometry, {results['image_tokens']} image tokens, "
        f"{results['cores']} core(s), {results['generation']}"
    )
    bench.print_sections(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
