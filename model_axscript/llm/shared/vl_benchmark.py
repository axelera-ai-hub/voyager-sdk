# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The measuring the vision-language benchmarks share.

What a family keeps is how it shows its tower a picture (``render``, tiles, a video frame)
and how it builds a prompt; how a request is timed, what a report row holds, and how the
CLI's timings are taken and printed is the same for every family and lives here.

`measure_for_report` in each family ends in `report_measurement`, so the one row shape
`axzoo report` reads (`axelera.zoo.bench.axscript_vlm.perf_row`) is written once, and with
it the choice of `stats.prefill_s` (the WHOLE prefill) as `prefill_ms`.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import logging
import statistics
import sys
import time

import numpy as np

from .benchmark_size import size_refusal

logger = logging.getLogger(__name__)

#: The question every family's benchmark asks unless told otherwise.
PROMPT = "Describe this image in detail."


def at_least(minimum: int):
    """An argparse ``type`` refusing a count below ``minimum`` before anything is loaded."""

    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {value}")
        return value

    return parse


def add_run_args(parser: argparse.ArgumentParser, *, max_new_tokens: int) -> None:
    """``--iters``, ``--max-new-tokens`` and the two exclusive ``--*-only`` flags.

    Guarded here: no timed run leaves a median of nothing, and an answer of one token has
    no decode step to time.
    """
    parser.add_argument(
        "--iters", type=at_least(1), default=10, help="Timed runs after the warm one."
    )
    parser.add_argument(
        "--max-new-tokens",
        type=at_least(2),
        default=max_new_tokens,
        help="At least 2: the first token comes from the prefill, so 1 times no decode step.",
    )
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--vision-only", action="store_true")
    only.add_argument("--text-only", action="store_true", help="The decoder without a picture.")


def noise_picture(height: int, width: int):
    """A picture at the compiled geometry, so no download is needed to time the tower."""
    from PIL import Image

    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8))


def time_vision(encode, patches, *, dispatches: int, iters: int) -> dict:
    """Median seconds per dispatch and per picture of ``encode(patches)``, plus its tokens."""
    encode(patches)  # warm
    times = []
    for _ in range(iters):
        started = time.perf_counter()
        embeds = encode(patches)
        times.append(time.perf_counter() - started)
    per_picture = statistics.median(times)
    return {
        "dispatches": dispatches,
        "tokens": int(embeds.shape[0]),
        "picture_ms": per_picture * 1e3,
        "dispatch_ms": per_picture / dispatches * 1e3,
        "pictures_per_s": 1.0 / per_picture,
    }


def time_text(model, inputs, *, iters: int, max_new_tokens: int) -> dict:
    """Prefill latency and decode tok/s of ``inputs``, device and host apart.

    The first run warms the decoder and is not counted.
    """
    prefill, decode = [], []
    for run in range(iters + 1):
        model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        stats = model.stats
        if run:
            prefill.append(stats.prefill_device_s)
            decode.extend(stats.step_device_s)
    host = statistics.median(stats.step_host_s) if stats.step_host_s else float("nan")
    return {
        "prompt_tokens": int(inputs["input_ids"].shape[-1]),
        "context_len": model.context_len,
        "prefill_device_ms": statistics.median(prefill) * 1e3,
        "decode_device_ms": statistics.median(decode) * 1e3,
        "decode_host_ms": host * 1e3,
        "decode_tok_s": 1.0 / (statistics.median(decode) + host),
    }


#: Real words, so a padded prompt drives activations in the range real text does.
_FILLER = " lorem ipsum dolor sit amet"


def padded_prompt(length, target: int, prompt: str = PROMPT) -> str:
    """``prompt`` padded with filler so that ``length(text)`` is at most ``target`` tokens.

    The report's TTFT sweep keys each row by the length it got; `--prompt-tokens` needs an
    exact length and uses `exact_inputs` instead.

    ``length`` renders the whole turn (chat template and image rows included), so the
    count is the real one. Filler is monotone in the repeat count, so this bisects for the
    largest count that still fits; the benchmark reports the length it got.
    """
    filler = _FILLER
    if length(prompt) >= target:  # the image rows alone are already longer than asked for
        return prompt
    low, high = 0, 1
    while length(prompt + filler * high) <= target:  # bracket the target from below
        low, high = high, high * 2
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if length(prompt + filler * mid) <= target else (low, mid)
    return prompt + filler * low


def one_size(prompt_tokens) -> int | None:
    """The one `--prompt-tokens` size a benchmark that times one prompt length takes, or None."""
    if not prompt_tokens:
        return None
    if len(prompt_tokens) > 1:
        sizes = ",".join(str(n) for n in prompt_tokens)
        raise SystemExit(
            f"error: --prompt-tokens {sizes}: this benchmark times one prompt length, so it "
            f"takes one size"
        )
    return int(prompt_tokens[0])


#: The per-token keys a processor returns beside the pixels, spliced with ``input_ids``.
_PER_TOKEN_KEYS = ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids")


def compiled_context(artifact_dir) -> int | None:
    """The decoder's compiled context (``text/pipeline.json``), read without loading anything."""
    import json
    from pathlib import Path

    try:
        pipeline = json.loads((Path(artifact_dir) / "text" / "pipeline.json").read_text())
        return int(pipeline["context_len"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def typed(argv, flag: str) -> bool:
    """Whether `flag` was typed in `argv` (the process's own when None), in either spelling."""
    words = sys.argv[1:] if argv is None else argv
    return any(word == flag or word.startswith(f"{flag}=") for word in words)


def _default_answer_hint(max_new_tokens: int, default_answer: bool) -> str:
    """Name the answer length the user never typed, so a refusal does not read as theirs."""
    if not default_answer:
        return ""
    return (
        f"; {max_new_tokens} is this benchmark's default --max-new-tokens, and a smaller "
        f"--max-new-tokens lowers it"
    )


def refuse_sizes(sizes, max_new_tokens: int, context_len: int, *, default_answer=False) -> None:
    """Refuse before the run if any `--prompt-tokens` size leaves no room for the answer.

    `default_answer`: `max_new_tokens` is the benchmark's default, not a typed value."""
    for n in sizes:
        refused = size_refusal(n, max_new_tokens, context_len, ignore_eos=True)
        if refused:
            hint = _default_answer_hint(max_new_tokens, default_answer)
            raise SystemExit(f"error: --prompt-tokens {n}: {refused}{hint}")


def refuse_an_untimed_size(size, flag: str, set_: bool) -> None:
    """Refuse `--prompt-tokens` beside a flag that keeps the run from timing a prompt."""
    if size and set_:
        raise SystemExit(
            f"error: --prompt-tokens with {flag}: that run times no prompt, so the size would "
            f"go unused"
        )


def exact_inputs(
    render,
    n_tokens: int,
    prompt: str = PROMPT,
    *,
    context_len: int,
    max_new_tokens: int,
    default_answer: bool = False,
):
    """``render(prompt)`` grown to exactly ``n_tokens`` decoder positions, picture rows included.

    ``render(text)`` is the family's processor over one user turn. Filler is appended to the
    question and the token ids it adds, found by comparing the two renderings, are tiled or cut
    so the count is exact, which tokenizing more text cannot promise. The per-token keys
    (`_PER_TOKEN_KEYS`) are spliced the same way; any other key whose length follows the
    prompt's is refused rather than guessed at. Refused before anything renders: a prompt
    that leaves no room for ``max_new_tokens``. After one render: a size below the turn itself.
    """
    refused = size_refusal(n_tokens, max_new_tokens, context_len, ignore_eos=True)
    if refused:
        hint = _default_answer_hint(max_new_tokens, default_answer)
        raise ValueError(f"--prompt-tokens {n_tokens}: {refused}{hint}")
    base = render(prompt)
    shortest = int(base["input_ids"].shape[-1])
    if n_tokens < shortest:
        raise ValueError(
            f"--prompt-tokens {n_tokens}: this request alone (chat template, picture rows and "
            f"question) is {shortest} positions; ask for at least {shortest}"
        )
    if n_tokens == shortest:
        return base
    grown = render(prompt + _FILLER * 4)
    grows = {
        key
        for key, value in grown.items()
        if getattr(value, "shape", None)
        and getattr(base.get(key), "shape", None)
        and value.shape[-1] == grown["input_ids"].shape[-1]
        and base[key].shape[-1] == shortest
    }
    unknown = sorted(grows - set(_PER_TOKEN_KEYS))
    if unknown:
        raise ValueError(f"{unknown} follow the prompt's length, and only ids and masks splice")
    old = [int(t) for t in base["input_ids"].reshape(-1)]
    new = [int(t) for t in grown["input_ids"].reshape(-1)]
    head = 0
    while head < len(old) and old[head] == new[head]:
        head += 1
    tail = 0
    while tail < len(old) - head and old[-1 - tail] == new[-1 - tail]:
        tail += 1
    start, end = head, len(new) - tail
    middle = [start + i % (end - start) for i in range(n_tokens - head - tail)]
    index = [*range(head), *middle, *range(end, len(new))]
    out = copy.copy(grown)
    for key in grows:
        out[key] = grown[key][..., index]
    return out


def answer_text(processor, inputs, generated) -> str | None:
    """The generated text alone, with the prompt's own tokens sliced off the front.

    Best-effort: this is evidence a reader compares between reports, and a decoder that
    cannot be read back is not a reason to lose a whole perf row, so a failure returns
    nothing and the writer then records no request at all rather than a partial one.
    """
    try:
        prompt_len = inputs["input_ids"].shape[1]
        return processor.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)[0]
    except Exception:  # noqa: BLE001 - see the docstring
        logger.warning("could not decode the benchmark answer", exc_info=True)
        return None


def ttft_by_prompt(model, inputs_for, lengths, *, repeats: int = 3) -> dict[int, float]:
    """Time to first token (ms) per prompt length, keyed by the tokens the decoder saw.

    ``inputs_for(target)`` renders a request of about ``target`` tokens, picture rows
    included. A target the rendered request overshoots (the picture alone is longer) is
    dropped, and so is one that leaves the context no slot for its first token. Each is the
    median of ``repeats`` after a warm-up; ``stats.ttft_s`` is vision plus prefill, as in
    ``ttft_ms``. A length that fails is left out with a warning: the request is already filed.
    """
    out = {}
    for target in lengths:
        try:
            inputs = inputs_for(target)
            seen = int(inputs["input_ids"].shape[-1])
            if seen > target or seen >= model.context_len:
                continue
            times = []
            for run in range(repeats + 1):
                model.generate(**inputs, max_new_tokens=1, do_sample=False)
                if run:
                    times.append(model.stats.ttft_s)
        except Exception:  # noqa: BLE001 - one length is not the row
            logger.warning("no TTFT for a prompt of about %d tokens", target, exc_info=True)
            continue
        out[seen] = round(statistics.median(times) * 1e3, 1)
    model.history.clear()  # a sweep is not a run of the session either
    return out


def timed_request(model, inputs, max_new_tokens: int):
    """One greedy generation of ``inputs`` after one warmup; returns the generated ids.

    A fresh instance pays kernel setup on its first prefill and first decode step that no
    second request sees, so a two-token run primes both graphs first. The timed run
    prefills from position 0 again, so priming cannot change what it answers. Greedy: a
    benchmark that samples is not comparable with itself.
    """
    model.generate(**inputs, max_new_tokens=2, do_sample=False)
    model.history.clear()  # a warmup is not a run; keep it out of the session averages
    return model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)


def end_to_end(model, inputs, max_new_tokens: int) -> dict:
    """One real prompt, timed by the run's own stats, with the answer it timed."""
    generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    stats = model.stats
    return {
        "answer": answer_text(model.processor, inputs, generated),
        "prompt_tokens": stats.prompt_tokens,
        "vision_ms": stats.vision_s * 1e3,
        "prefill_device_ms": stats.prefill_device_s * 1e3,
        "ttft_s": stats.ttft_s,
        "generated": stats.generated_tokens,
        "decode_tok_s": stats.decode_tok_s,
        "wall_s": stats.total_s,
    }


def report_measurement(
    stats,
    *,
    prompt: str,
    response: str | None,
    repo_id: str,
    context_len: int,
    generation: str,
    cores: int,
    image_size: list[int],
    load_s: float,
    vision: dict,
) -> dict:
    """What a family's `measure_for_report` returns, in the shape `perf_row` files.

    ``vision`` carries the family's own tower timings and must name ``latency_ms``, one
    picture through the tower. ``prefill_ms`` is `stats.prefill_s`, the whole prefill
    (device dispatch plus host input prep and lm_head), because ``ttft_ms`` is
    `stats.ttft_s`, vision plus that same prefill: ``ttft_ms - vision_ms`` must equal it,
    and every family must file the same quantity under the one label `axzoo benchmark`
    prints.
    """
    return {
        "prompt": prompt,
        "response": response,
        "repo_id": repo_id,
        "context_len": context_len,
        "generation": generation,
        "cores": cores,
        "image_size": list(image_size),
        "load_s": load_s,
        "vision": vision,
        "request": {
            "prompt_tokens": stats.prompt_tokens,
            "prefill_ms": stats.prefill_s * 1e3,
            "ttft_ms": stats.ttft_s * 1e3,
            "generated": stats.generated_tokens,
            "decode_tok_s": stats.decode_tok_s,
            "ms_per_token": stats.ms_per_token,
            "end_to_end_tok_s": stats.end_to_end_tok_s,
        },
        "stats": dataclasses.asdict(stats),
    }


def print_sections(results: dict, sections=("vision", "text", "end_to_end")) -> None:
    """Each measured section of ``results`` as an aligned block."""
    for section in sections:
        if section not in results:
            continue
        print(f"  {section}")
        width = max(len(k) for k in results[section])
        for name, value in results[section].items():
            shown = f"{value:.2f}" if isinstance(value, float) else str(value)
            print(f"    {name:<{width}} {shown}")
