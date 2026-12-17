# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""A benchmark at an exact size: a prompt of N tokens and an answer of M.

A text prompt is as many tokens as the tokenizer makes of it, so its length differs from
model to model. A device-only simulation is run at fixed sizes instead (1024 x 1024,
4096 x 4096, ...), and a measurement compared with it has to be taken at the same sizes.

Both benchmark doors use this module: `python -m model_axscript.llm benchmark` and
`axzoo benchmark`. It needs no torch, so a refusal costs nothing.
"""

from __future__ import annotations


def fixed_length_prompt(tokenizer, text: str, n_tokens: int) -> list[int]:
    """`text` tokenized, its ids repeated and cut to exactly `n_tokens`.

    Real text keeps the activations in the range a real prompt gives, which a prompt of one
    repeated id would not. The ids are what a caller sends: decoding them and tokenizing the
    text again does not give back the same count. A BOS the tokenizer adds is kept once, at
    the front, where a real prompt has it.
    """
    if n_tokens < 1:
        raise ValueError(f"a prompt needs at least one token, not {n_tokens}")
    body = _flat(tokenizer(text, add_special_tokens=False).input_ids)
    if not body:
        raise ValueError(f"{text!r} has no tokens to build a prompt from")
    ids = _flat(tokenizer(text).input_ids)
    while len(ids) < n_tokens:
        ids += body
    return ids[:n_tokens]


def _flat(ids) -> list[int]:
    """One text's token ids as a list, whether the tokenizer gave them flat or as a batch."""
    ids = list(ids)
    if ids and hasattr(ids[0], "__len__"):
        ids = list(ids[0])
    return [int(t) for t in ids]


def size_refusal(
    prompt_tokens: int,
    max_new_tokens: int | None,
    context_len: int,
    *,
    ignore_eos: bool,
    largest_context: int | None = None,
) -> str | None:
    """Why a prompt of `prompt_tokens` cannot be timed on a `context_len` artifact, or None.

    With `ignore_eos` the answer length is exact, so prompt and answer must fit whole: one that
    does not fit stops at the end of the cache and times a shorter answer than asked for.
    Without it `max_new_tokens` is only a cap, so the prompt needs room for one new token.
    `largest_context` is the longest context the model can be built for, named in a refusal.
    """
    answer = max_new_tokens if ignore_eos else 1
    needed = prompt_tokens + answer
    if needed <= context_len:
        return None
    room = context_len - prompt_tokens
    longest = context_len - answer
    if room < 1:
        refusal = (
            f"a {prompt_tokens}-token prompt leaves no room for an answer in the artifact's "
            f"{context_len}-token context"
        )
    else:
        refusal = (
            f"a {prompt_tokens}-token prompt plus {answer} new tokens needs {needed} positions, "
            f"more than the artifact's {context_len}-token context; at most {room} new tokens "
            f"fit after this prompt"
        )
    if longest >= 1:
        refusal += f", and the longest prompt with room for {answer} is {longest} tokens"
    if largest_context is not None and largest_context > context_len:
        if needed <= largest_context:
            refusal += (
                f". The largest context this model supports is {largest_context} tokens; build "
                f"it at a context the model lists to time a longer size"
            )
        else:
            refusal += (
                f". No context this model supports holds {needed} positions; the largest is "
                f"{largest_context} tokens"
            )
    elif largest_context is not None and largest_context < context_len:
        refusal += (
            f". The artifact's context is already more than the largest this model lists "
            f"({largest_context} tokens), so no build of it times a longer size"
        )
    elif largest_context is not None:
        refusal += f". {context_len} tokens is the largest context this model supports"
    return refusal
