# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Performance benchmark for a compiled Qwen3-VL: the two towers, separately and together.

Two things get measured, because they are different questions:

  * **vision, repeated** -- the same frame encoded `--iters` times: median and best
    latency, and the token cost of a frame. That decides how many camera frames per second
    the tower can absorb, and a repeated dispatch is the only way to see it without the
    rest of a generation in the way.
  * **one whole generation** -- vision, prefill and decode as they actually happen, read
    off `model.stats` (`hf_model.RunStats`). That is the same object the CLI's report and
    the UI's panels print, so a benchmark number and a demo number can be compared.

    A two-token generation primes the decoder first: the first prefill and decode dispatch
    of an instance's life carry one-time kernel setup that no later prompt pays.
    `--no-warmup` reports that cold first run instead.

    python -m model_axscript.llm.models.qwen3vl.benchmark --artifact-dir build/qwen3vl-2b \\
        --image photo.jpg --max-new-tokens 64

    python -m model_axscript.llm.models.qwen3vl.benchmark --artifact-dir ... --vision-only --iters 20

  * **the synthetic sweep** (`--prompt-tokens` at the vlm door): a text prompt of exactly
    N filler tokens into the compiled context, with the answer length pinned, plus the
    repeated vision dispatch. The prompt holds no picture, so N is every position the
    decoder prefills. A comma list times each size; no other vision-language benchmark
    takes a list. That is the one path that answers all four spec-sheet figures in a
    single load of the artifact, and it prints them as a `headline` block:

        ViT latency at batch 1 | ViT FPS | LLM TTFT @Nk of Mk | LLM decode tok/s @Nk of Mk

    python -m model_axscript.vlm benchmark qwen3-vl-2b-instruct \\
        --prompt-tokens 1024,2048 --max-new-tokens 64

With no --image a synthetic grey frame is used, so the vision numbers are available
without a dataset. Generation is greedy, so a repeat run is comparable.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import statistics
from time import perf_counter

import numpy as np

from ...shared import vl_benchmark as bench
from ...shared.benchmark_size import size_refusal
from ...shared.vl_benchmark import PROMPT as _DEFAULT_PROMPT
from .pipeline import Qwen3VLPipeline, add_artifact_args, load_image

logger = logging.getLogger(__name__)


def synthetic_image(config):
    """A mid-grey frame at the compiled geometry: the tower's timing input.

    Public because the zoo's perf writer times the same tower and must time it on the SAME
    frame. A vision dispatch is data-independent -- the patch count and the graph are baked
    at build time -- so any frame of the right geometry gives the same latency; what a
    second frame construction would cost is the guarantee that the card's number and the
    report's number are the same measurement.
    """
    from PIL import Image

    height, width = config.vision.image_shape
    return Image.fromarray(np.full((height, width, 3), 128, dtype=np.uint8))


def benchmark_vision(pipeline: Qwen3VLPipeline, image, iters: int, warmup: int = 3) -> dict:
    """Time the vision tower alone: patches in -> image embeddings out.

    `RunStats` reports the single dispatch a generation made; this repeats it, so the
    median is not one sample.
    """
    from .pipeline import render

    inputs = render(
        pipeline.processor,
        pipeline.config,
        [{"role": "user", "content": [{"type": "image"}]}],
        [image],
    )
    for _ in range(warmup):
        pipeline.vision.encode(inputs.patches)
    times = []
    for _ in range(iters):
        start = perf_counter()
        embeds, deepstack = pipeline.vision.encode(inputs.patches)
        times.append(perf_counter() - start)
    vision = pipeline.config.vision
    return {
        "iters": iters,
        "latency_ms": 1e3 * statistics.median(times),
        "latency_ms_min": 1e3 * min(times),
        "fps": 1.0 / statistics.median(times),
        "patches_per_frame": vision.num_patches,
        "image_tokens_per_frame": int(len(embeds)),
        # The DeepStack mergers are taps on the same dispatch, so they are already in
        # the latency above; count them so a frame's real output size is visible.
        "deepstack_maps": len(deepstack),
        "grid": f"{vision.grid_h}x{vision.grid_w}",
    }


#: Ordinary prose, tiled to whatever length is asked for. Real tokens rather than random
#: ids: a random id can be a special token (an early EOS, an image placeholder with no
#: picture behind it), and then the timed run is not the run that was asked for.
_FILLER = (
    "The harbour wakes slowly in the winter, and the boats come back one at a time. "
    "A list of names is read out on the quay, and somebody writes the weather down. "
)


def measure_for_report(
    model, *, max_new_tokens: int, vision_iters: int, prompt: str = _DEFAULT_PROMPT, image=None
) -> dict:
    """Both towers timed for `axzoo report`, in the shape `bench.report_measurement` sets."""
    # Deferred like `main`'s: the run CLI imports this module, so a module-scope import back
    # into it is a cycle.
    from .qwen3vl_run import build_inputs

    # `image` of None keeps the synthetic frame this module's own CLI times on; the report
    # passes a real one, because its row records the ANSWER and a flat grey rectangle cannot
    # produce one that shows a tower regression. Fitted either way, so the patch grid -- and
    # therefore the dispatch this times -- is the compiled one whatever came in.
    image = model.fit_images(
        image if image is not None else synthetic_image(model.pipeline.config)
    )
    vision = benchmark_vision(model.pipeline, image, vision_iters)
    inputs = build_inputs(model, prompt, images=[image]).to(model.device)
    generated = bench.timed_request(model, inputs, max_new_tokens)
    return bench.report_measurement(
        model.stats,
        prompt=prompt,
        response=bench.answer_text(model.pipeline.processor, inputs, generated),
        repo_id=model.pipeline.repo_id,
        context_len=model.context_len,
        generation=model.pipeline.generation,
        cores=model.num_cores,
        image_size=list(model.pipeline.config.vision.image_shape),
        load_s=model.load_s,
        vision=vision,
    )


def prepare_row(model, prompt: str, image):
    """One request (a picture and a question) ready for a batched decoder, `vlm_batch`'s seam.

    The request `measure_for_report` times at batch 1, prepared the way the HF shim's prefill
    prepares it: the picture fitted to the compiled geometry, the processor's ids, patches and
    grids, then the pipeline's own `prepare_inputs` (the batch-1 tower, the MRoPE tables, the
    DeepStack maps), timed as the shim times its vision. The batch is the decoder's alone.
    """
    from ...vlm_batch import PreparedRow
    from .qwen3vl_run import build_inputs

    inputs = build_inputs(model, prompt, images=[model.fit_images(image)])
    vision_inputs = model._vision_inputs(inputs["input_ids"][0], dict(inputs))
    started = perf_counter()
    context = model.pipeline.prepare_inputs(vision_inputs)
    vision_s = perf_counter() - started
    ids = [int(t) for t in np.asarray(context.input_ids).reshape(-1)]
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


def synthetic_ids(model, prompt_tokens: int):
    """Exactly `prompt_tokens` token ids of filler text, as a [1, n] tensor.

    Ids rather than a chat template because the point is an exact length: a template's
    preamble moves with the checkpoint, and 1024 tokens on one model against 1039 on
    another cannot be compared.
    """
    import torch

    tokenizer = model.tokenizer
    ids: list[int] = []
    while len(ids) < prompt_tokens:  # tile until long enough, then cut to length
        ids += tokenizer(_FILLER, add_special_tokens=False)["input_ids"]
    return torch.tensor([ids[:prompt_tokens]], dtype=torch.long)


def benchmark_prompt_length(model, prompt_tokens: int, max_new_tokens: int) -> dict:
    """One greedy generation from a synthetic prompt of exactly `prompt_tokens`.

    `min_new_tokens` pins the decode step count: the filler is not a question, so an
    unpinned run stops wherever it likes and the per-token figures lose their sample size.
    """
    refused = size_refusal(prompt_tokens, max_new_tokens, model.context_len, ignore_eos=True)
    if refused:
        raise ValueError(refused)
    import torch

    ids = synthetic_ids(model, prompt_tokens)
    model.generate(
        input_ids=ids.to(model.device),
        attention_mask=torch.ones_like(ids).to(model.device),
        max_new_tokens=max_new_tokens,
        min_new_tokens=max_new_tokens,
        do_sample=False,
    )
    stats = model.stats
    return {
        "prompt_tokens": stats.prompt_tokens,
        "prefill_ms": stats.prefill_s * 1e3,
        "prefill_device_ms": stats.prefill_device_s * 1e3,
        "prefill_host_ms": stats.prefill_host_total_s * 1e3,
        "ttft_ms": stats.ttft_s * 1e3,
        "generated": stats.generated_tokens,
        "decode_tok_s": stats.decode_tok_s,
        "decode_wall_tok_s": stats.decode_wall_tok_s,
        "ms_per_token": stats.ms_per_token,
        "framework_ms_per_token": stats.other_s * 1e3 / max(stats.decode_tokens, 1),
        "end_to_end_tok_s": stats.end_to_end_tok_s,
        "wall_s": stats.total_s,
    }


def benchmark_lengths(model, lengths, max_new_tokens: int, warmup: bool = True) -> list[dict]:
    """`benchmark_prompt_length` over several prompt lengths, warmed up once.

    One warmup for the whole sweep: the decoder's graphs are compiled for the whole context
    and do not vary with the prompt, so the one-time setup is paid once.
    """
    if warmup:
        import torch

        ids = synthetic_ids(model, min(lengths))
        model.generate(
            input_ids=ids.to(model.device),
            # Passed for the same reason the timed runs pass it: without a mask
            # transformers infers one from a pad token that equals EOS, and warns.
            attention_mask=torch.ones_like(ids).to(model.device),
            max_new_tokens=2,
            min_new_tokens=2,
            do_sample=False,
        )
        model.history.clear()  # the warmup is not a run; keep it out of the averages
    return [benchmark_prompt_length(model, length, max_new_tokens) for length in lengths]


def _report_lengths(rows: list[dict], context_len: int, chunk_len: int | None = None) -> None:
    """The sweep as a table, one line per prompt length.

    `prefill` sits next to `prompt` on purpose. An unchunked prefill graph ingests the whole
    compiled context whatever the prompt's length, so that column stays flat while the
    prompt grows tenfold; a chunked one ingests whole chunks, so it steps up one chunk at a
    time.
    """
    print(f"\nsynthetic prompts, greedy, into a {context_len}-token context")
    print(
        f"  {'prompt':>8}  {'prefill':>9}  {'TTFT':>8}  {'decode':>10}  "
        f"{'wall':>10}  {'per token':>10}  {'end to end':>11}"
    )
    for row in rows:
        print(
            f"  {row['prompt_tokens']:>8}  {row['prefill_ms']:>7.0f} ms  "
            f"{row['ttft_ms']:>6.0f} ms  {row['decode_tok_s']:>6.2f} tok/s  "
            f"{row['decode_wall_tok_s']:>6.2f} tok/s  {row['ms_per_token']:>7.1f} ms  "
            f"{row['end_to_end_tok_s']:>6.2f} tok/s"
        )
    if len(rows) > 1:
        first, last = rows[0], rows[-1]
        growth = last["prompt_tokens"] / max(first["prompt_tokens"], 1)
        change = last["prefill_ms"] / max(first["prefill_ms"], 1e-9)
        if chunk_len:
            why = (
                f"the prompt is ingested in {chunk_len}-token chunks, the last one padded, so "
                "TTFT grows a chunk at a time with the prompt."
            )
        else:
            why = (
                f"the graph is compiled for {context_len} positions and the prompt is padded "
                "up to it, so TTFT is a property of the artifact, not of the prompt."
            )
        print(f"\n  {growth:.0f}x the prompt cost {change:.2f}x the prefill: {why}")
    if chunk_len:
        # Every chunk attends the full cache, so one costs about as much as a sixth of the
        # whole-context prefill (measured on the 2B at 2048: ~207 ms against ~1320 ms). Past
        # about three quarters of the context in chunks, the chunked build is the SLOWER one.
        crossover = context_len // chunk_len * 3 // 4
        long_rows = [r for r in rows if -(-r["prompt_tokens"] // chunk_len) > crossover]
        if long_rows:
            print(
                f"\n  note: {len(long_rows)} prompt(s) needed more than {crossover} "
                f"{chunk_len}-token chunks; past that a chunked prefill is expected to be "
                "slower than one whole-context prefill (rebuild with --chunk-len 0 to compare)."
            )


def _kilo(tokens: int) -> str:
    """``1024`` -> "1k", ``4096`` -> "4k", ``1500`` -> "1500": how a spec sheet says it."""
    return f"{tokens // 1024}k" if tokens and tokens % 1024 == 0 else str(tokens)


def _report_headline(results: dict, context_len: int) -> None:
    """The four figures a spec sheet quotes, in the units it quotes them in.

    Both towers in one block because a card is chosen on both: the tower's batch-1 latency
    and the frame rate that follows from it, and the decoder's TTFT and decode rate at a
    stated occupancy of a stated context ("@1k of 4k"). Nothing is recomputed here -- these
    are the same numbers the tables above print, said once and named the way they are asked
    for.
    """
    vision = results.get("vision")
    print("\nheadline")
    if vision:
        print(
            f"  ViT  latency (batch 1)   {vision['latency_ms']:>8.1f} ms   "
            f"(best {vision['latency_ms_min']:.1f} ms of {vision['iters']} runs, "
            f"{vision['grid']} grid)"
        )
        print(f"  ViT  throughput          {vision['fps']:>8.1f} FPS")
    for row in results.get("lengths") or []:
        at = f"@{_kilo(row['prompt_tokens'])} of {_kilo(context_len)}"
        print(f"  LLM  TTFT {at:<14} {row['ttft_ms']:>8.0f} ms")
        print(
            f"  LLM  decode {at:<12} {row['decode_tok_s']:>8.2f} tok/s "
            f"(wall {row['decode_wall_tok_s']:.2f} tok/s)"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qwen3vl benchmark", description=__doc__)
    add_artifact_args(parser)
    parser.add_argument(
        "--image",
        default=None,
        help="frame to encode -- a path or an http(s) URL (default: synthetic grey)",
    )
    parser.add_argument("--prompt", default=_DEFAULT_PROMPT)
    bench.add_run_args(parser, max_new_tokens=64)
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="time the first generation cold, one-time kernel setup included",
    )
    parser.add_argument("--json", action="store_true", help="emit the raw results as JSON")
    return parser


def main(argv=None, *, prompt_tokens: tuple[int, ...] | None = None) -> int:
    """`prompt_tokens`: the sizes the door parsed from `--prompt-tokens`, swept in one run."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")
    bench.refuse_an_untimed_size(prompt_tokens, "--vision-only", args.vision_only)
    default = not bench.typed(argv, "--max-new-tokens")
    context_len = bench.compiled_context(args.artifact_dir) if prompt_tokens else None
    if context_len is not None:  # every size, before the load and the vision timing
        bench.refuse_sizes(prompt_tokens, args.max_new_tokens, context_len, default_answer=default)

    from .hf_model import AxQwen3VLForConditionalGeneration
    from .qwen3vl_run import build_inputs, print_performance

    # The HF model rather than the bare pipeline: `generate()` is what fills in
    # `model.stats`, and the tower is still reachable through `model.pipeline`.
    model = AxQwen3VLForConditionalGeneration.from_artifact(
        args.artifact_dir, args.repo_id, generation=args.generation
    )

    # A synthetic sweep is a decoder measurement: no picture, exact prompt lengths, a
    # pinned answer length. It answers "tok/s at N of the compiled context", which the
    # single-prompt path below cannot, its length being whatever the question tokenizes to.
    if prompt_tokens:
        bench.refuse_sizes(
            prompt_tokens, args.max_new_tokens, model.context_len, default_answer=default
        )
        lengths = list(prompt_tokens)
        results = {
            "repo_id": model.pipeline.repo_id,
            "context_len": model.context_len,
            "generation": model.pipeline.generation,
            "cores": model.num_cores,
            "max_new_tokens": args.max_new_tokens,
        }
        # The tower is timed in the same run: a card is quoted on both its frame rate and
        # its decode rate, and reading them off two invocations of this script means two
        # loads of the same artifact. --text-only skips it.
        if not args.text_only:
            image = (
                model.fit_images(load_image(args.image))
                if args.image
                else synthetic_image(model.pipeline.config)
            )
            results["vision"] = benchmark_vision(model.pipeline, image, args.iters)
        results["lengths"] = benchmark_lengths(
            model, lengths, args.max_new_tokens, warmup=not args.no_warmup
        )
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            print(
                f"model: {results['repo_id']}  ({results['generation']}, "
                f"context_len {results['context_len']}, {results['cores']} core(s))"
            )
            _report_lengths(
                results["lengths"], model.context_len, getattr(model.pipeline, "chunk_len", None)
            )
            _report_headline(results, model.context_len)
        return 0

    image = None
    if not args.text_only:
        image = (
            model.fit_images(load_image(args.image))
            if args.image
            else synthetic_image(model.pipeline.config)
        )

    results: dict = {
        "repo_id": model.pipeline.repo_id,
        "context_len": model.context_len,
        "generation": model.pipeline.generation,
        "cores": model.num_cores,
    }
    if image is not None:
        results["vision"] = benchmark_vision(model.pipeline, image, args.iters)
    if not args.vision_only:
        inputs = build_inputs(
            model, args.prompt, images=[image] if image is not None else None
        ).to(model.device)
        if args.no_warmup:
            model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        else:
            bench.timed_request(model, inputs, args.max_new_tokens)
        results["stats"] = dataclasses.asdict(model.stats)
        results["derived"] = {f"{s}.{m}": v for s, m, v in model.stats.rows()}

    if args.json:
        print(json.dumps(results, indent=2))
        return 0
    _report(results)
    if "stats" in results:
        print_performance(model)
    return 0


def _report(results: dict) -> None:
    print(
        f"model: {results['repo_id']}  ({results['generation']}, "
        f"context_len {results['context_len']}, {results['cores']} core(s))"
    )
    vision = results.get("vision")
    if vision:
        print("\nvision tower, repeated dispatch")
        print(f"  grid                 {vision['grid']} ({vision['patches_per_frame']} patches)")
        print(f"  image tokens/frame   {vision['image_tokens_per_frame']}")
        print(
            f"  latency              {vision['latency_ms']:.1f} ms "
            f"(best {vision['latency_ms_min']:.1f} ms, {vision['iters']} runs)"
        )
        print(f"  throughput           {vision['fps']:.1f} img/s")


if __name__ == "__main__":
    raise SystemExit(main())
