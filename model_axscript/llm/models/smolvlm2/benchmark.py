# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""On-device SmolVLM2 performance, vision and text measured separately.

Two numbers, from one compiled artifact (built by ``llm compile
--implementation smolvlm2-metis-multicore``), on one device connection:

  * VISION -- frames/s. Times ``SiglipVisionDevice.encode`` on one untiled frame,
    which is exactly what a video frame costs: HF's video scaffold gives each frame
    a single image block, so frames/s == 1/encode_latency. Reported alongside the
    encoder-only latency (``encode_vision``), so a low fps can be attributed to the
    SigLIP graph rather than to the host pixel-shuffle + connector dispatch that
    ``encode`` adds on top.
  * TEXT -- decode tokens/s (steady state, prefill excluded) + TTFT, from a
    text-only prompt through the text decoder artifact. No image embeds are
    spliced, so nothing of the vision path is in this number. `--prompt-tokens N` at the
    vlm door makes that prompt exactly N tokens, every position the decoder prefills; one
    size, not a list.

Deliberately NOT one end-to-end figure: the two stages have different units and
scale with different things (frames vs prompt length), so a combined tok/s would
hide both. A real image/video turn costs
``n_frames / vision_fps + ttft(prompt + n_frames*image_seq_len) + n_new/tok_per_s``.

Run it (needs a device):

    python -m model_axscript.llm.models.smolvlm2.benchmark --artifact-dir ~/smolvlm-artifact
    python -m model_axscript.llm.models.smolvlm2.benchmark --artifact-dir ~/smolvlm-artifact \
        --iters 32 --max-new-tokens 128 --json

Through the family door, which forwards both flags:

    python -m model_axscript.vlm benchmark <tag> --iters 256 --warmup 32

Frames are synthetic noise at the checkpoint's own tile geometry: latency is
data-independent, and this keeps the measurement free of image fetching and frame
decoding (host costs that are not the device's throughput). Run a real clip through
``smolvlm2_run`` when you want the host preprocessing in the total.
"""

from __future__ import annotations

import argparse
import json
from math import isqrt
from pathlib import Path
from statistics import median
from time import perf_counter

from ...shared import vl_benchmark as bench
from ...shared.config import GenerationConfig

#: The text seed for a direct caller of `measure_for_report`. Taken from the one place a
#: default prompt is declared rather than spelled again here; `axzoo report` passes the VLM
#: question of its own, so this is only what a bare call gets.
_DEFAULT_PROMPT = GenerationConfig.prompt


def measure_vision(vision, *, frames: int, warmup: int, pixels=None) -> dict:
    """Time the vision path per frame: full ``encode`` and encoder-only
    ``encode_vision``, both on one untiled frame. Returns medians + fps.

    ``pixels`` is one preprocessed picture (``picture_pixels``), timed instead of noise."""
    import torch

    if pixels is None:
        # One frame at the tile geometry the graphs were compiled for. seq_real patches of
        # patch_size => a (patch_size*sqrt(seq_real))^2 tile; that is the checkpoint's tile
        # size up to the trailing partial patch the conv crops anyway (2.2B: 378 vs 384), so
        # the patch count -- and therefore the latency -- is the compiled one.
        side = vision.patch_size * isqrt(vision.seq_real)
        pixels = torch.randn(1, 3, side, side)
    side = int(pixels.shape[-1])

    for _ in range(warmup):  # prime the graphs (first dispatch pays kernel setup)
        vision.encode(pixels)

    def _times(fn):
        out = []
        for _ in range(frames):
            t = perf_counter()
            fn(pixels)
            out.append(perf_counter() - t)
        return median(out)

    encode_s = _times(vision.encode)
    encoder_s = _times(vision.encode_vision)
    return {
        "tile_px": side,
        "patches": vision.seq_real,
        "tokens_per_frame": vision.num_tokens,
        "frames": frames,
        "encode_ms": encode_s * 1e3,
        "encoder_only_ms": encoder_s * 1e3,
        "connector_ms": (encode_s - encoder_s) * 1e3,
        "fps": 1.0 / encode_s,
    }


def picture_pixels(src: str, repo_id: str):
    """One picture as the tower receives it in a real run: the checkpoint's own processor,
    no splitting (one block at the checkpoint tile), shaped ``(1, 3, tile, tile)``."""
    from .processor import load_image, make_processor

    processor = make_processor(repo_id, do_image_splitting=False).image_processor
    pixels = processor(load_image(src), return_tensors="pt")["pixel_values"]
    return pixels.reshape(-1, *pixels.shape[-3:])[:1]


def _synthetic_tile(side: int):
    """One noise picture at the compiled tile geometry, as PIL RGB.

    Noise rather than a photograph for the reason the module header gives: latency is
    data-independent, and a fetched picture would put image download and decode in a number
    that is meant to be the device's. RGB because the tower is 3-channel by construction.
    """
    import numpy as np
    from PIL import Image

    pixels = np.random.default_rng(0).integers(0, 256, (side, side, 3), dtype=np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def _checkpoint_tile(model) -> int:
    """The tile side the checkpoint states, off the loaded artifact's own config.

    This is the geometry the card declares and therefore the one a report row is filed under.
    Refused rather than defaulted: the compiled patch grid is a plausible-looking alternative
    that is a few pixels smaller on the 2.2B, and a row filed under it would read as an
    undeclared run size in a file whose whole job is to be comparable.
    """
    vision = getattr(model.config, "vision_config", None)
    side = (
        vision.get("image_size")
        if isinstance(vision, dict)
        else getattr(vision, "image_size", None)
    )
    if not side:
        raise RuntimeError(
            "this artifact's config states no `vision_config.image_size`, so the tile the "
            "checkpoint was built for -- what the card declares and what a row is filed "
            "under -- cannot be read; the compiled patch grid is NOT a substitute for it."
        )
    return int(side)


def measure_for_report(
    model, *, max_new_tokens: int, vision_iters: int, prompt: str = _DEFAULT_PROMPT, image=None
) -> dict:
    """Both towers timed for `axzoo report`, in the shape its perf writer files a row from.

    The report needs ONE shape from every VLM family, and each family times itself through
    its own API: this family's vision number comes from `measure_vision` (the median of
    `vision_iters` encodes of one frame) and its request numbers from the `RunStats` the
    shim's own `forward` fills in, because nothing else here knows where a dispatch ends and
    the host's lm_head begins.

    `latency_ms` is the report's name for one picture through the tower; this family calls
    the same median `encode_ms`, and it is the FULL encode -- SigLIP plus the host
    pixel-shuffle and the connector dispatch -- because that is what a picture costs a
    caller. `encoder_only_ms` rides along in the same block, so a tower regression and a
    connector regression are still separable by a reader of the measurement.

    `prompt` is passed in rather than defaulted per family: two families answering different
    questions are not comparable rows.
    """
    # Deferred: the run module imports this one for its own benchmark verb, so a module-scope
    # import back into it is a cycle.
    from .smolvlm2_run import build_inputs

    tower = model.pipeline.vision
    vision = measure_vision(tower, frames=vision_iters, warmup=1)
    # The CHECKPOINT's tile, not the compiled patch grid. They differ on the 2.2B: its tower
    # spans 27 patches of 14 px = 378, because the patch conv crops the trailing partial
    # patch of a 384 px tile (`measure_vision` says so where it makes its frame). 378 is the
    # right number to time a graph with and the WRONG number to file a row under -- the card
    # declares 384 (`TILE_SIZE`), so a row carrying 378 states an identity nobody declared
    # and can never pair with a committed one.
    side = _checkpoint_tile(model)
    # None keeps the synthetic tile this module's CLI times on; the report passes a real
    # picture, because its row records the ANSWER and noise cannot produce one that shows a
    # tower regression. Resized to the CHECKPOINT tile for the reason the side is computed
    # that way -- the tower spans that many pixels -- so the dispatch is unchanged.
    frame = _synthetic_tile(side) if image is None else image.convert("RGB").resize((side, side))
    inputs = build_inputs(model, prompt, images=[frame])
    generated = bench.timed_request(model, inputs, max_new_tokens)
    return bench.report_measurement(
        model.stats,
        prompt=prompt,
        response=bench.answer_text(model.processor, inputs, generated),
        repo_id=model.repo_id,
        context_len=model.context_len,
        generation=model.generation,
        cores=model.num_cores,
        image_size=[side, side],
        load_s=model.load_s,
        vision={**vision, "latency_ms": vision["encode_ms"]},
    )


def report_frame(model, image):
    """The report's picture as `measure_for_report` times it: RGB at the checkpoint tile.

    `vlm_batch.measure_batch` applies it before the batch row's requests, so a batch row and
    its batch-1 row tile the same picture the same way.
    """
    side = _checkpoint_tile(model)
    return image.convert("RGB").resize((side, side))


def prepare_row(model, prompt: str, image):
    """One request (a picture and a question) ready for a batched decoder, `vlm_batch`'s seam.

    The processor renders and tiles it exactly as `build_inputs` does for a single request,
    and every tile goes through the batch-1 tower; the batch is the decoder's alone.
    """
    from ...vlm_batch import PreparedRow
    from .smolvlm2_run import build_inputs

    inputs = build_inputs(model, prompt, images=[image])
    started = perf_counter()
    embeds = model.runner._image_embeds(model._tiles(inputs["pixel_values"]))
    vision_s = perf_counter() - started
    ids = [int(t) for t in inputs["input_ids"][0].tolist()]
    return PreparedRow(ids=ids, context=embeds, vision_s=vision_s)


def batch_handles(model) -> dict:
    """The decoder pieces `vlm_batch.drive_rows` drives, off a loaded artifact."""
    runner = model.runner
    return {
        "impl": runner.text_impl,
        "runtime": runner.text_runtime,
        "tokenizer": model.tokenizer,
        "host_params": runner.host_params,
        "context_len": model.context_len,
    }


def measure_text(
    runner,
    artifact_dir: Path,
    manifest: dict,
    *,
    prompt: str,
    max_new_tokens: int,
    prompt_tokens: int | None = None,
):
    """Time text-only generation on the decoder artifact: TTFT + steady-state tok/s.

    ``prompt_tokens`` benchmarks a synthetic prompt of exactly that many tokens (the seed
    text tiled, via ``EvalContext.perf_prompt``) instead of the seed itself: TTFT scales with
    prompt length, so a number is only comparable at a stated length (e.g. 1k of a 4k
    context). The prompt holds no picture, so it is every position the decoder prefills. A
    size that leaves no position for an answer is refused, not shortened.
    """
    from ...generate import GenerationConfig, benchmark_generation
    from ...evaluation.metrics import EvalContext

    if runner.tokenizer is None:
        raise SystemExit(
            "no tokenizer for this artifact (offline HF cache?); the text measurement "
            "needs one to tokenize the prompt"
        )
    context_len = int(manifest["context_len"])
    if prompt_tokens is not None:  # the answer needs its positions too, as in every VL bench
        bench.refuse_sizes((prompt_tokens,), max_new_tokens, context_len)
    config = GenerationConfig(
        implementation=manifest["implementation"],
        repo_id=manifest["repo_id"],
        context_len=context_len,
        chunk_len=manifest.get("chunk_len"),
        max_new_tokens=max_new_tokens,
    )
    resolved = EvalContext(
        config, prompt=prompt, prompt_tokens=prompt_tokens, tokenizer=runner.tokenizer
    ).perf_prompt()
    result = benchmark_generation(
        runner.text_runtime,
        runner.tokenizer,
        artifact_dir / manifest["text_dir"],
        resolved,
        config,
    )
    result["prompt_tokens"] = (
        len(resolved)
        if not isinstance(resolved, str)
        else len(runner.tokenizer(resolved).input_ids)
    )
    return result


def format_report(vision: dict, text: dict, manifest: dict) -> str:
    # encode and encode_vision are timed in separate loops, so a run too short to settle can
    # put the full path UNDER the encoder alone. Say so rather than print a negative split.
    split = (
        f"{vision['encoder_only_ms']:.1f} encoder + {vision['connector_ms']:.1f} shuffle+connector"
        if vision["connector_ms"] >= 0
        else f"encoder alone read {vision['encoder_only_ms']:.1f}, ABOVE the full path"
        f" -- run has not settled, raise --iters/--warmup"
    )
    return "\n".join(
        [
            f"smolvlm2 on-device performance -- {manifest['repo_id']}"
            f" (cores={manifest.get('num_cores', 1)}, context_len={manifest['context_len']})",
            "",
            f"  vision  {vision['fps']:.3g} fps   ({vision['encode_ms']:.1f} ms/frame: {split})",
            f"          {vision['tile_px']}px tile, {vision['patches']} patches ->"
            f" {vision['tokens_per_frame']} prompt tokens/frame,"
            f" median of {vision['frames']}",
            "",
            f"  text    {text['decode_tok_per_s']:.3g} tok/s decode"
            f"   (ttft {text['ttft_s'] * 1e3:.0f} ms at a {text['prompt_tokens']}-token"
            f" prompt of {manifest['context_len']} ctx, {text['tokens']} generated)",
        ]
    )


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m model_axscript.llm.models.smolvlm2.benchmark",
        description="Measure SmolVLM2 vision fps and text tok/s on device, separately.",
    )
    p.add_argument("--artifact-dir", required=True, help="compiled SmolVLM2 artifact dir")
    # `--iters`, as the other VLM benchmarks spell it, because the family door owns
    # `--frames` (frames sampled from `--video`) and refuses it outside `run`: the report's
    # "raise --iters/--warmup" advice must reach this parser through
    # `python -m model_axscript.vlm benchmark <tag>`. `--frames` stays for direct callers.
    p.add_argument(
        "--iters",
        "--frames",
        dest="frames",
        metavar="N",
        type=int,
        default=64,
        help="frames to time (median is reported). Below ~32 the median is still riding the "
        "first dispatches and reads fast enough to invert the encoder/connector split.",
    )
    p.add_argument("--warmup", type=int, default=8, help="untimed warmup frames")
    p.add_argument(
        "--image",
        default=None,
        metavar="PATH_OR_URL",
        help="picture to time through the vision tower, a path or an http(s) URL "
        "(default: noise at the compiled tile; latency is data-independent)",
    )
    # None, so `EvalContext.perf_prompt` falls through to the config's declared prompt
    # instead of this parser restating it. Today's string is unchanged either way.
    p.add_argument(
        "--prompt",
        default=None,
        help="text-only prompt for the tok/s run (default: the declared seed prompt)",
    )
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--skip-vision", action="store_true")
    p.add_argument("--skip-text", action="store_true")
    p.add_argument("--json", action="store_true", help="emit JSON instead of a text report")
    return p


def measure(argv=None, *, prompt_tokens: tuple[int, ...] | None = None) -> dict:
    """`prompt_tokens`: the size the door parsed from `--prompt-tokens`; one size here."""
    args = _parser().parse_args(argv)
    size = bench.one_size(prompt_tokens)
    bench.refuse_an_untimed_size(size, "--skip-text", args.skip_text)
    from .multicore_impl import VLM_MANIFEST, load_runner

    artifact_dir = Path(args.artifact_dir).expanduser()
    manifest = json.loads((artifact_dir / VLM_MANIFEST).read_text())
    if size is not None:  # before the load: the context is the manifest's
        bench.refuse_sizes(
            (size,),
            args.max_new_tokens,
            int(manifest["context_len"]),
            default_answer=not bench.typed(argv, "--max-new-tokens"),
        )
    runner = load_runner(artifact_dir)  # one connection: text + vision + connector

    vision = (
        {}
        if args.skip_vision
        else measure_vision(
            runner.vision,
            frames=args.frames,
            warmup=args.warmup,
            pixels=picture_pixels(args.image, manifest["repo_id"]) if args.image else None,
        )
    )
    text = (
        {}
        if args.skip_text
        else measure_text(
            runner,
            artifact_dir,
            manifest,
            prompt=args.prompt,
            prompt_tokens=size,
            max_new_tokens=args.max_new_tokens,
        )
    )
    results = {"repo_id": manifest["repo_id"], "vision": vision, "text": text}
    # The text table wants both halves; a --skip-* run just prints what it measured.
    if args.json or not (vision and text):
        print(json.dumps(results, indent=2))
    else:
        print(format_report(vision, text, manifest))
    return results


def main(argv=None, *, prompt_tokens: tuple[int, ...] | None = None) -> int:
    """CLI entry: measure, print, and report a STATUS -- not the measurements.

    The family entry does ``return action_main(argv) or 0`` and the model's ``__main__``
    passes that to ``sys.exit``, so returning the results dict here would exit 1 with the
    dict dumped to stderr. Callers that want the numbers call ``measure`` directly.
    """
    measure(argv, prompt_tokens=prompt_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
