# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Single-sequence drivers over the batched Implementation API (a batch of one)."""

from __future__ import annotations

from typing import Iterator, Sequence

import numpy as np

from model_axscript.llm.host_inputs import BatchLayout

#: An unpadded lane's RoPE position and mask are the slot itself, so any such layout serves.
_STEP_LAYOUT = BatchLayout.from_prompts([[0]], 1)


def decode_step(impl, runtime, host_params, token_id: int, position: int, context_len: int):
    """Next-token logits for token_id at cache slot `position` (one lane)."""
    return impl.decode_step(
        runtime, host_params, [int(token_id)], position, _STEP_LAYOUT, context_len
    )


def step_inputs(impl, host_params, token_id: int, position: int, context_len: int) -> dict:
    """The decode graph's input set for token_id at `position` (one lane)."""
    return impl._batch_step_inputs(
        host_params, [int(token_id)], position, _STEP_LAYOUT, context_len
    )


def chunk_inputs(
    impl, host_params, chunk_tokens: Sequence[int], base_pos: int, context_len: int, chunk_len: int
) -> dict:
    """Prefill inputs for one chunk of `chunk_tokens` at `base_pos`, right-padded to chunk_len."""
    layout = BatchLayout.from_prompts([list(chunk_tokens)], 1, base_slot=base_pos)
    return impl._batch_chunk_inputs(host_params, layout, base_pos, context_len, chunk_len)


def prefill_hidden(
    impl,
    runtime,
    host_params,
    token_ids: Sequence[int],
    context_len: int,
    chunk_len: int | None = None,
    base_pos: int = 0,
) -> np.ndarray:
    """Hidden states of every prompt position, (1, len, hidden_pw, 64) when chunked."""
    layout = BatchLayout.from_prompts([list(token_ids)], 1, base_slot=base_pos)
    return impl.prefill_hidden(runtime, host_params, layout, context_len, chunk_len)


def generate_token_ids(
    impl, runtime, tokenizer, prompt, config, *, host_params, base_position: int = 0, timing=None
) -> Iterator[int]:
    """One sequence's new token ids, stopping (without emitting) at the eos set."""
    for step in impl.generate_batch_token_ids(
        runtime,
        tokenizer,
        [prompt],
        config,
        host_params=host_params,
        base_position=base_position,
        timing=timing,
    ):
        if step[0] is None:
            return
        yield step[0]
