# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""lm_eval generate_until with continuous batching over a split artifact's KV-cache rows.

Greedy only, so a request's answer does not depend on its row or its neighbours.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from lm_eval.api.model import LM
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

    from ..split_batch_driver import SplitBatchDriver


@dataclass
class Request:
    """One generate_until request, tokenized: the prompt and when to stop."""

    ids: list[int]
    max_new: int
    until: list[str] = field(default_factory=list)


def run_requests(
    driver: SplitBatchDriver,
    requests: Sequence[Request],
    *,
    eos_ids: Collection[int],
    decode: Callable[[list[int]], str],
    rows: int | None = None,
) -> list[list[int]]:
    """Greedy generated ids per request, in request order, over `rows` of `driver` (default all).

    A finished row is refilled before the next decode call; `decode` detokenizes for stop strings.
    """
    rows = driver.rows if rows is None else min(int(rows), driver.rows)
    pending = deque(range(len(requests)))
    active: dict[int, tuple[int, list[int]]] = {}  # row -> (request index, generated ids)
    out: list[list[int] | None] = [None] * len(requests)

    def done(row: int, i: int, gen: list[int]) -> bool:
        req = requests[i]
        return (
            gen[-1] in eos_ids
            or len(gen) >= req.max_new
            or driver.positions[row] >= driver.context_len
            or any(s in decode(gen) for s in req.until)
        )

    def finish(row: int, i: int, gen: list[int]) -> None:
        out[i] = gen
        driver.free(row)

    while pending or active:
        for row in range(rows):
            while row not in active and pending:
                i = pending.popleft()
                gen = [int(np.argmax(driver.prefill(row, requests[i].ids)))]
                if done(row, i, gen):
                    finish(row, i, gen)
                else:
                    active[row] = (i, gen)
        if not active:
            continue
        logits = driver.decode({row: gen[-1] for row, (_, gen) in active.items()})
        for row, row_logits in logits.items():
            i, gen = active[row]
            gen.append(int(np.argmax(row_logits)))
            if done(row, i, gen):
                del active[row]
                finish(row, i, gen)
    return out


def greedy_budget(
    gen_kwargs: dict[str, Any], default_max_gen_toks: int, eos: str | None
) -> tuple[int, list[str]]:
    """(max new tokens, stop strings) for one request, by HFLM's own rules; refuses sampling."""
    try:  # lm-eval >= 0.4.10: token-budget aliases, and do_sample=False zeroes the temperature
        from lm_eval.models.utils import normalize_gen_kwargs
    except ImportError:
        kwargs = dict(gen_kwargs)
    else:
        kwargs = dict(normalize_gen_kwargs(gen_kwargs, default_max_gen_toks))
    sample = kwargs.get("do_sample")
    if sample or (sample is None and float(kwargs.get("temperature") or 0.0) > 0):
        raise NotImplementedError(f"greedy only, got {gen_kwargs}")
    until = kwargs.get("until") or []
    until = [until] if isinstance(until, str) else list(until)
    if eos and eos not in until:
        until.append(eos)
    return int(kwargs.get("max_gen_toks", default_max_gen_toks)), until


def row_lm(
    model: PreTrainedModel,
    *,
    tokenizer: PreTrainedTokenizerBase | str | None = None,
    max_length: int | None = None,
    rows: int | None = None,
) -> LM:
    """An lm_eval LM over a loaded split-artifact `AxeleraForCausalLM`; `rows` caps concurrency."""
    # evalsuite's HFLM, the one the batch-1 path scores through: it cuts a long prompt the same
    # way, keeping the BOS the tokenizer put first.
    from axelera.evalsuite.benchmarks.lm_eval_local import HFLM

    class RowLM(HFLM):
        def __init__(self, model: PreTrainedModel, rows: int | None):
            super().__init__(
                pretrained=model,
                tokenizer=tokenizer or model.tokenizer,
                batch_size=1,
                max_length=min(max_length or model.context_len, model.context_len),
            )
            self.driver = model.split_batch_driver()
            self.concurrency = rows
            gc = model.generation_config
            eos = gc.eos_token_id if gc.eos_token_id is not None else []
            self.eos_ids = set([eos] if isinstance(eos, int) else eos)
            if self.tokenizer.eos_token_id is not None:
                self.eos_ids.add(self.tokenizer.eos_token_id)

        def generate_until(self, requests: list[Any], disable_tqdm: bool = False) -> list[str]:
            eos = self.tok_decode(self.eot_token_id, skip_special_tokens=False)
            reqs = []
            for context, gen_kwargs in (r.args for r in requests):
                max_new, until = greedy_budget(gen_kwargs, self.max_gen_toks, eos)
                max_ctx = self.max_length - max_new
                if max_ctx <= 0:
                    raise ValueError(
                        f"max_gen_toks {max_new} leaves no room for a prompt in a "
                        f"{self.max_length}-token context"
                    )
                enc, _ = self.tok_batch_encode(
                    [context], left_truncate_len=max_ctx, truncation=self.truncation
                )
                reqs.append(Request(enc[0].tolist(), max_new, until))
            gens = run_requests(
                self.driver,
                reqs,
                eos_ids=self.eos_ids,
                decode=self.tok_decode,
                rows=self.concurrency,
            )
            res = []
            for (context, gen_kwargs), req, gen in zip((r.args for r in requests), reqs, gens):
                s = self.tok_decode(gen)
                for stop in req.until:
                    s = s.split(stop)[0]
                res.append(s)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), s)
            return res

        def loglikelihood(self, requests: list[Any], disable_tqdm: bool = False):
            raise NotImplementedError(
                "a split artifact has no full prefill graph, so loglikelihood tasks are not "
                "scored on its rows yet; score them on a batch-1 build"
            )

        def loglikelihood_rolling(self, requests: list[Any], disable_tqdm: bool = False):
            raise NotImplementedError(
                "a split artifact has no full prefill graph, so loglikelihood tasks are not "
                "scored on its rows yet; score them on a batch-1 build"
            )

    return RowLM(model, rows)
