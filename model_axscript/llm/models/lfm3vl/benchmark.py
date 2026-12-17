# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Time a built LFM3-VL artifact: the vision tower alone, then prompt-to-answer end to end.

The request half and the report row are lfm2vl's (``lfm2vl.benchmark.measure_for_report``,
driving the ``hf_model`` shim's ``process`` / ``generate`` / ``stats``); this module adds
the tower timer for this family's inputs. Wall-clock on the host, so every number includes
the host work around its device calls.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

from ..lfm2vl.benchmark import _PROMPT, batch_handles  # noqa: F401 - `vlm_batch`'s seam


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--prompt", default=_PROMPT)
    parser.add_argument("--image", help="default: a synthetic picture at the compiled size")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    return parser


def vision_benchmark(model, image, iters: int) -> dict:
    """Median seconds per picture through the tower (one dispatch), plus the token count."""
    from .lfm3vl import preprocess

    pipeline = model.pipeline
    patches = preprocess(image, pipeline.config.vision)
    pipeline.vision.encode(patches)  # warm
    times = []
    for _ in range(iters):
        started = time.perf_counter()
        embeds = pipeline.vision.encode(patches)
        times.append(time.perf_counter() - started)
    per_picture = statistics.median(times)
    return {
        "dispatches": 1,
        "tokens": int(embeds.shape[0]),
        "picture_ms": per_picture * 1e3,
        "dispatch_ms": per_picture * 1e3,
        "pictures_per_s": 1.0 / per_picture,
    }


def measure_for_report(
    model, *, max_new_tokens: int, vision_iters: int, prompt: str = _PROMPT, image=None
) -> dict:
    """Both towers timed for `axzoo report`: lfm2vl's measurement with this tower's timer.

    The report's picture (a DocVQA page) is stretched to the compiled grid explicitly, the
    opt-in the run path takes; None keeps lfm2vl's synthetic frame, already at that size.
    """
    from ..lfm2vl.benchmark import measure_for_report as measure

    return measure(
        model,
        max_new_tokens=max_new_tokens,
        vision_iters=vision_iters,
        prompt=prompt,
        image=None if image is None else model.fit_images(image),
        time_vision=vision_benchmark,
    )


def report_frame(model, image):
    """The report's picture as `measure_for_report` times it: stretched to the compiled grid,
    so `vlm_batch.measure_batch` times the batch-1 row's request."""
    return model.fit_images(image)


def prepare_row(model, prompt: str, image):
    """One request (a picture and a question) ready for a batched decoder, `vlm_batch`'s seam.

    lfm2vl's `prepare_row` with this family's processor output (``image_grid_thw``, no
    attention mask): through the processor and the batch-1 tower exactly as `forward` takes
    it, ``vision_s`` being the tower and its host prep.
    """
    from ...vlm_batch import PreparedRow
    from ..lfm2vl.benchmark import _inputs

    inputs = _inputs(model, prompt, [image])
    vision_inputs = model._vision_inputs(
        inputs["input_ids"], inputs.get("pixel_values"), inputs.get("image_grid_thw")
    )
    started = time.perf_counter()
    context = model.pipeline.prepare_inputs(vision_inputs)
    vision_s = time.perf_counter() - started
    return PreparedRow(ids=[int(t) for t in context.input_ids], context=context, vision_s=vision_s)


def main(argv=None) -> int:
    from .hf_model import AxLfm3VlForConditionalGeneration

    args = _parser().parse_args(argv)
    model = AxLfm3VlForConditionalGeneration.from_artifact(args.artifact_dir)
    try:
        measured = measure_for_report(
            model,
            max_new_tokens=args.max_new_tokens,
            vision_iters=args.iters,
            prompt=args.prompt,
            image=args.image,
        )
    finally:
        model.release()
    measured.pop("stats", None)
    print(json.dumps(measured, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
