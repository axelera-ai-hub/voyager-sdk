# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Batched VLM requests through one batched text artifact.

A VLM request is a picture and a question. Its vision tower is compiled at batch 1, so each
request's picture is encoded on its own; what batches is the TEXT decoder, which then carries
one request per row. Each family prepares a request into a `PreparedRow` (its token ids, the
prompt context its text implementation splices from, and what the tower took), and
`drive_rows` drives the prepared rows through the decoder the way the artifact was built:

* a uniform build (`--batch-size N`): one lockstep prefill over the LEFT-padded rows and one
  lockstep decode, through the implementation's own `generate_batch_token_ids`;
* a split build (`--prefill-batch-size 1 --decode-batch-size N`): each row prefilled alone
  through its `prefill_slot{r}` graph, then one decode call per step for every row, through
  `SplitBatchDriver`.

It also times the run the way a caller waits for it. A request's time to first token
(`ttft_s`) is its own picture plus what its first token waited for: on a split build that is
its own prefill, as it is when the request is admitted to a running batch on its own; on a
uniform build it is every picture and the one lockstep prefill, since the batch starts
together. `batch_ttft_s` is when every row has its first token. The decode rates exclude the
first step, as `generate.benchmark_generation` does: `decode_tok_per_s` is lane 0's (what one
request sees), on lane 0's own clock, which stops at the step reporting it finished, and
`aggregate_decode_tok_per_s` everything the batch emitted per second of the batch's decode.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable, Sequence


@dataclass
class PreparedRow:
    """One request, ready for the decoder: its token ids, its prompt context, its vision time."""

    ids: list[int]
    context: Any
    vision_s: float


def _batches(pipeline: dict) -> tuple[int, int]:
    built = int(pipeline.get("batch_size", 1) or 1)
    prefill = int(pipeline.get("prefill_batch_size", built) or built)
    decode = int(pipeline.get("decode_batch_size", built) or built)
    return prefill, decode


def drive_rows(
    impl,
    runtime,
    tokenizer,
    host_params: dict,
    pipeline: dict,
    rows: Sequence[PreparedRow],
    *,
    context_len: int,
    chunk_len: int | None,
    max_new_tokens: int | None,
    stop_token_ids: Sequence[int] = (),
    clock: Callable[[], float] = perf_counter,
) -> dict:
    """Generate greedily for every prepared row on the artifact `pipeline` describes.

    `pipeline` is the text artifact's `pipeline.json`, which says how it was built. Fewer rows
    than the build's batch leave the other lanes idle; more are refused. Returns each row's
    tokens and the times described in the module docstring.
    """
    from .shared.config import GenerationConfig

    prefill_batch, decode_batch = _batches(pipeline)
    if len(rows) > decode_batch:
        raise ValueError(f"{len(rows)} requests for a {decode_batch}-row batched artifact")
    split = prefill_batch != decode_batch
    eos_ids = {tokenizer.eos_token_id, *stop_token_ids}
    eos_ids.discard(None)
    vision_total = sum(r.vision_s for r in rows)
    first_token = [None] * len(rows)  # clock time of each row's first token
    started = clock()

    impl.set_row_prompts([r.context for r in rows] + [None] * (decode_batch - len(rows)))
    try:
        if split:
            from .split_batch_driver import SplitBatchDriver

            driver = SplitBatchDriver(
                impl,
                runtime,
                host_params,
                rows=decode_batch,
                context_len=context_len,
                chunk_len=chunk_len,
            )
            prefill_start = [started]

            def admitted(row):
                now = clock()
                first_token[row] = rows[row].vision_s + (now - prefill_start[0])
                prefill_start[0] = now

            steps = driver.generate_token_ids(
                [list(r.ids) for r in rows],
                eos_ids=eos_ids,
                max_new_tokens=max_new_tokens,
                on_prefill=admitted,
            )
        else:
            config = GenerationConfig(
                implementation=impl.name,
                context_len=context_len,
                chunk_len=chunk_len,
                prefill_batch_size=prefill_batch,
                decode_batch_size=decode_batch,
                max_new_tokens=max_new_tokens,
                stop_token_ids=tuple(stop_token_ids),
            )
            steps = impl.generate_batch_token_ids(
                runtime, tokenizer, [list(r.ids) for r in rows], config, host_params=host_params
            )
        tokens: list[list[int]] = [[] for _ in rows]
        batch_ttft = decode_start = None
        lane0_start = lane0_end = None  # lane 0's first token, and the step reporting it done
        first_step_tokens = 0
        for step in steps:
            now = clock()
            emitted = [step[b] is not None for b in range(len(rows))]
            if batch_ttft is None:
                batch_ttft = vision_total + (now - started)
                decode_start = now
                first_step_tokens = sum(emitted)
            if rows and emitted[0] and lane0_start is None:
                lane0_start = now
            elif rows and not emitted[0] and lane0_start is not None and lane0_end is None:
                lane0_end = now
            for b in range(len(rows)):
                if emitted[b]:
                    tokens[b].append(int(step[b]))
        end = clock()
    finally:
        impl.set_row_prompts(None)

    batch_ttft = batch_ttft if batch_ttft is not None else vision_total + (end - started)
    ttft = [batch_ttft if t is None else t for t in first_token]
    decode_s = end - decode_start if decode_start is not None else 0.0
    lane0 = len(tokens[0]) if tokens else 0
    # Lane 0 on its own clock: in a ragged batch it can finish while the others decode on.
    # The step that reports it finished closes it, as the loop's end closes a lane that runs
    # to the end (whose rate is then the batch's own).
    lane0_s = ((lane0_end or end) - lane0_start) if lane0_start is not None else 0.0
    aggregate = sum(len(t) for t in tokens)
    return {
        "tokens": tokens,
        "ttft_s": ttft,
        "batch_ttft_s": batch_ttft,
        "decode_s": decode_s,
        "decode_tok_per_s": (lane0 - 1) / lane0_s if lane0 > 1 and lane0_s > 0 else 0.0,
        "aggregate_decode_tok_per_s": (
            (aggregate - first_step_tokens) / decode_s
            if aggregate > first_step_tokens and decode_s > 0
            else 0.0
        ),
        "batch_size": decode_batch,
        "split": split,
    }


def _stop_ids(model) -> list[int]:
    """The ids a request stops on, as the batch-1 `generate()` reads them."""
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    return [eos] if isinstance(eos, int) else [int(e) for e in (eos or [])]


def measure_batch(
    model,
    artifact_dir,
    seam,
    *,
    prompt: str,
    image,
    max_new_tokens: int,
    clock: Callable[[], float] = perf_counter,
) -> dict:
    """Time one batch of the report's request on a batched artifact: `axzoo report`'s batch row.

    Every lane carries the same request, as the text family's batch rows do, so the batch's
    output is measured rather than derived from one real lane plus fillers; each request's
    picture still goes through the tower on its own. A short run first primes both graphs
    (and the tower), so the timed run's first token is not a first launch. `seam` is the
    family's benchmark module (`prepare_row`, `batch_handles`).
    """
    import json
    from pathlib import Path

    handles = seam.batch_handles(model)
    pipeline = json.loads((Path(artifact_dir) / "text" / "pipeline.json").read_text())
    _, decode_batch = _batches(pipeline)
    stops = _stop_ids(model)
    # The picture the family's batch-1 row is timed on (`measure_for_report` may fit it first),
    # so a batch row and its batch-1 row measure the same request.
    fit = getattr(seam, "report_frame", None)
    if fit is not None:
        image = fit(model, image)

    def run(budget):
        rows = [seam.prepare_row(model, prompt, image) for _ in range(decode_batch)]
        result = drive_rows(
            handles["impl"],
            handles["runtime"],
            handles["tokenizer"],
            handles["host_params"],
            pipeline,
            rows,
            context_len=handles["context_len"],
            chunk_len=pipeline.get("chunk_len"),
            max_new_tokens=budget,
            stop_token_ids=stops,
            clock=clock,
        )
        return rows, result

    run(2)
    rows, result = run(max_new_tokens)
    lane0 = result["tokens"][0]
    # Every lane carries the same greedy request, so every lane must answer as lane 0 does:
    # one that does not is a batching fault, and its tokens would count in the aggregate.
    # The row is refused (the sweep files the size as failed) rather than filed as measured.
    differ = [b for b, lane in enumerate(result["tokens"]) if lane != lane0]
    if differ:
        detail = "; ".join(f"lane {b}: {result['tokens'][b][:8]}" for b in differ)
        raise ValueError(
            f"lane {', '.join(map(str, differ))} of a batch carrying one request in every lane "
            f"answered differently from lane 0 ({lane0[:8]}): {detail}"
        )
    result.update(
        prompt_tokens=len(rows[0].ids),
        vision_s=[r.vision_s for r in rows],
        generated=len(lane0),
        response=handles["tokenizer"].decode(lane0, skip_special_tokens=True),
    )
    return result
