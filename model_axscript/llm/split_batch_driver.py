# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Per-row prefill and decode on a split artifact (prefill batch 1, decode batch N).

Row r is prefilled through `prefill_slot{r}`; one decode call advances every row at its own
position. Inputs come from the implementation's own builders.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from ..shared.artifact_contract import prefill_slot_graph_name
from .host_inputs import BatchLayout, make_seq_pos

if TYPE_CHECKING:
    from ..shared.runtime import RuntimeModel
    from .implementation import DecoderLayerImplementation


class SplitBatchDriver:
    """Prefill, decode and free individual rows of a split artifact's shared KV cache."""

    def __init__(
        self,
        impl: DecoderLayerImplementation,
        runtime: RuntimeModel,
        host_params: dict[str, Any],
        *,
        rows: int,
        context_len: int,
        chunk_len: int | None,
    ):
        self.impl, self.runtime, self.host_params = impl, runtime, host_params
        self.rows, self.context_len, self.chunk_len = int(rows), int(context_len), chunk_len
        self.positions = [0] * self.rows  # each row's next write slot
        graphs = set(getattr(runtime, "graph_names", ()))
        # The driver runs the full-context graphs: the widest bucket, kv_span == context_len.
        ctx = self.context_len
        slots = [prefill_slot_graph_name(r, ctx, ctx) for r in range(self.rows)]
        missing = [g for g in slots + [impl.decode_graph_name()] if g not in graphs]
        if missing:
            raise ValueError(
                f"not a split artifact with {self.rows} rows: graphs {missing} are missing "
                f"(has {sorted(graphs)}); build with --prefill-batch-size 1 "
                f"--decode-batch-size {self.rows}"
            )
        if not impl.supports_batching:
            raise NotImplementedError(f"{impl.name} has no batch axis (supports_batching)")
        # A mixer's per-call state inputs are shared by every row, so rows at different
        # positions can share a decode call only through the implementation's own per-row
        # builder (decode_rows_inputs), which continues every row's state.
        if impl.carries_mixer_state() and not impl.has_rows_decode():
            raise NotImplementedError(
                f"{impl.name} carries mixer state across calls; rows at different positions "
                f"cannot share one decode call"
            )

    def prefill(self, row: int, ids: Sequence[int]) -> np.ndarray:
        """Write `ids` into `row` from slot 0; returns [vocab] logits for the next token."""
        n = len(ids)
        if not 0 < n < self.context_len:
            raise ValueError(f"prompt of {n} tokens for a {self.context_len}-token context")
        graph = prefill_slot_graph_name(row, self.context_len, self.context_len)
        layout = BatchLayout.from_prompts([list(ids)], 1)
        impl, hp, ctx, width = self.impl, self.host_params, self.context_len, self.chunk_len
        impl.bind_rows([row])  # this call's one lane is request row `row` (a VLM's image rows)
        if impl.carries_mixer_state():
            hidden, last = self._prefill_mixer(graph, list(ids))
        elif width:
            # A last window past the cache end slides back, rewriting earlier slots with equal KV.
            for c0 in range(0, n, width):
                start = min(c0, ctx - width)
                hidden = self.runtime.run(
                    graph, impl.batch_chunk_inputs(hp, layout, start, ctx, width)
                )
            last = n - 1 - start
        else:
            hidden = self.runtime.run(graph, impl.batch_prefill_inputs(hp, layout, ctx))
            last = n - 1
        self.positions[row] = n
        h = np.asarray(hidden, dtype=np.float32)[:, last : last + 1]
        if impl.has_device_head(self.runtime):
            h = np.repeat(h, self.rows, axis=0)  # the head graph is compiled at decode width
        return impl.compute_logits(h, hp, runtime=self.runtime)[0]

    def _prefill_mixer(self, graph: str, ids: list[int]) -> tuple[np.ndarray, int]:
        """Prefill a model that carries mixer state: every token exactly once, each call with
        enough real tokens to place the carried window; returns (hidden, last row index).

        A chunk cannot slide back over earlier tokens (the mixer would step them twice), and a
        right-padded call places its window from its last `min_padded_remainder` real tokens
        (see ops/causal_conv1d.valid_len), so a remainder shorter than that takes the missing
        tokens from the chunk before it. Every span is checked before the first dispatch, so a
        refused prompt leaves the row untouched.
        """
        impl, hp, ctx, width = self.impl, self.host_params, self.context_len, self.chunk_len
        n, floor = len(ids), max(1, int(getattr(impl, "min_padded_remainder", 1)))
        if n < floor:
            raise ValueError(
                f"a {n}-token prompt is shorter than the {floor} real tokens {impl.name} needs in "
                f"a prefill call to place its carried conv window"
            )
        if not width:
            layout = BatchLayout.from_prompts([ids], 1)
            return self.runtime.run(graph, impl.batch_prefill_inputs(hp, layout, ctx)), n - 1
        spans = [(s, min(s + width, n)) for s in range(0, n, width)]
        short = floor - (spans[-1][1] - spans[-1][0])
        if len(spans) > 1 and short > 0:
            (s0, e0), (_, e1) = spans[-2], spans[-1]
            spans[-2:] = [(s0, e0 - short), (e0 - short, e1)]
        for start, _ in spans:
            if start + width > ctx:
                raise ValueError(
                    f"a {n}-token prompt's {width}-token chunk at slot {start} would run past the "
                    f"{ctx}-slot cache, and it cannot slide back over earlier tokens: the mixer "
                    f"would step them twice. Use a shorter prompt or a chunk that divides the "
                    f"context"
                )
        for start, end in spans:
            part = BatchLayout.from_prompts([ids[:end]], 1)
            hidden = self.runtime.run(graph, impl.batch_chunk_inputs(hp, part, start, ctx, width))
        return hidden, n - 1 - spans[-1][0]

    def decode(self, tokens: Mapping[int, int]) -> dict[int, np.ndarray]:
        """One decode call over every row; idle rows write token 0 at slot 0."""
        positions = [self.positions[r] if r in tokens else 0 for r in range(self.rows)]
        if max(positions) >= self.context_len:
            raise ValueError(f"a row reached the {self.context_len}-token context")
        ids = [int(tokens.get(r, 0)) for r in range(self.rows)]
        self.impl.bind_rows(range(self.rows))  # lane r is row r
        logits = self._run_step(self._step_inputs(ids, positions))
        for r in tokens:
            self.positions[r] += 1
        return {r: logits[r] for r in tokens}

    def free(self, row: int) -> None:
        self.positions[row] = 0

    def _step_inputs(self, ids: list[int], positions: list[int]) -> dict[str, np.ndarray]:
        """The model's step inputs built once per distinct position; row b keeps its own slice."""
        if self.impl.has_rows_decode():
            return self.impl.decode_rows_inputs(self.host_params, ids, positions, self.context_len)
        layout = BatchLayout.from_prompts([[0]] * self.rows, self.rows)
        by_pos = {
            p: self.impl.batch_step_inputs(self.host_params, ids, p, layout, self.context_len)
            for p in set(positions)
        }
        out = {}
        for name in by_pos[positions[0]]:
            if name == "seq_pos":
                continue
            parts = [by_pos[p][name] for p in positions]
            if any(np.shape(a)[0] != self.rows for a in parts):
                raise ValueError(f"step input {name!r} has no batch axis to give rows apart")
            out[name] = np.stack([a[b] for b, a in enumerate(parts)])
        out["seq_pos"] = make_seq_pos(positions, rows=self.rows)
        return out

    def generate_token_ids(
        self,
        prompt_ids: Sequence[Sequence[int]],
        *,
        eos_ids: set[int],
        max_new_tokens: int | None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        on_prefill: Callable[[int], None] | None = None,
    ) -> Iterator[list[int | None]]:
        """Generate for each prompt in its own row; yields one entry per prompt per step.

        The split counterpart of the lockstep `generate_batch_token_ids`, with the same stream:
        entry b is prompt b's new token, or None once it has stopped, and each token is yielded
        before it is fed back. Unlike lockstep, a row is a sequence alone: prefilled from slot 0
        through the batch-1 prefill graph, stopped by its own eos, and given the budget its
        prompt has alone, `min(max_new_tokens, context_len - len(prompt))`. So a prompt
        generates here what it generates on a batch-1 artifact, whatever its neighbours' lengths.
        Rows past the prompts stay idle.

        `on_prefill(row)` is called as each row's prefill returns, before the next row's starts,
        so a caller can time each request's own prefill (its time to first token when it is
        admitted alone) apart from the batch's.
        """
        from .implementation import sample_next_token

        if len(prompt_ids) > self.rows:
            raise ValueError(f"{len(prompt_ids)} prompts for a {self.rows}-row split artifact")
        budgets = [self.context_len - len(ids) for ids in prompt_ids]
        if max_new_tokens is not None:
            budgets = [min(b, int(max_new_tokens)) for b in budgets]
        logits = {}
        for r, ids in enumerate(prompt_ids):
            logits[r] = self.prefill(r, list(ids))
            if on_prefill is not None:
                on_prefill(r)
        done = [False] * len(prompt_ids)
        step = 0
        while True:
            live = [r for r in range(len(prompt_ids)) if not done[r] and step < budgets[r]]
            if not live:
                return
            emitted: list[int | None] = [None] * len(prompt_ids)
            feed = {}
            for r in live:
                token = sample_next_token(logits[r], temperature, top_p, top_k)
                if token in eos_ids:
                    done[r] = True
                    continue
                emitted[r] = token
                if step + 1 < budgets[r]:
                    feed[r] = token
            yield emitted
            step += 1
            if not feed:
                return
            logits = self.decode(feed)
            # A row that emitted its last budgeted token is not decoded again.
            for r in live:
                if r not in feed:
                    done[r] = True

    def _run_step(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """[rows, vocab] logits, through the fused head graph when the artifact has one."""
        from .graph_descriptor import fused_graph_name
        from .models.lm_head_kernel import LM_HEAD_KIND

        impl, runtime = self.impl, self.runtime
        fused = fused_graph_name(impl.decode_graph_name(), LM_HEAD_KIND)
        if impl.has_device_head(runtime) and fused in getattr(runtime, "graph_names", ()):
            logits = np.asarray(runtime.run(fused, inputs), dtype=np.float32).reshape(
                self.rows, -1
            )
            # The device head pads the vocabulary to whole blocks; cut it back as the lockstep
            # decode_step does, or a pad column can win the argmax.
            return logits[:, : impl._vocab(self.host_params)]
        hidden = runtime.run(impl.decode_graph_name(), inputs)
        return impl.compute_logits(hidden, self.host_params, runtime=runtime)
