# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Kev's decision interface: a request becomes causal rows, and a pointer head scores them.

Kev never generates. It reads a STATE and typed questions, and for each question returns a
probability per supplied option from the final hidden states at two kinds of position: the
`<decide>` token that closes the question and the `</opt>` token that closes each option.

Ported from github.com/jaredpalmer/kev at the Kev 1.0 release, Copyright 2026 Jared Palmer,
Apache License 2.0 (see licenses/Credits.txt):

* `render`, `option_text`, `question_keys`, `to_record` from `kev/api.py`;
* `SPECIAL`, `user_tokens` and `encode` in its row form (`rows_of`) from `kev/model.py`;
* `PointerHead.forward` from `kev/model.py`, with the calibration temperature applied.

A hybrid (Gated DeltaNet) backbone cannot honour Kev's packed block-causal mask, so Kev itself
runs each question as its own causal row, the state followed by that question's branch, with
positions 0..L-1. That row is an ordinary prompt to the compiled prefill graph, which is why this
model needs no device change: the device returns the hidden states, everything here is host work.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

#: Existing Qwen special tokens Kev reuses as delimiters: state, question, option open,
#: option close, decide. No embedding rows were added; the LoRA adapted their meaning.
SPECIAL = ("<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>")
_SPECIAL_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")
# Kev rewrites `<|name|>` in caller text to use U+00A6 so that text can never forge a delimiter.
_BROKEN_BAR = chr(0xA6)
HEAD_FILE = "head.pt"


def render(value, indent: int = 0) -> str:
    """Flatten a str / object / array into the text the model sees; field names stay as labels."""
    pad = "  " * indent
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "\n".join(f"{pad}- {render(x, indent + 1).lstrip()}" for x in value)
    return "\n".join(
        (
            f"{pad}{k}:\n{render(x, indent + 1)}"
            if isinstance(x, (dict, list))
            else f"{pad}{k}: {render(x)}"
        )
        for k, x in value.items()
    )


def option_text(name: str, description) -> str:
    return name if description is None or description == "" else f"{name}: {render(description)}"


def question_keys(qtype: str, criteria) -> list[str]:
    """The keys a question's probabilities are reported under, in option order."""
    if qtype == "choice":
        return list(criteria)
    if qtype == "noul":
        return ["false", "true"]
    return [str(i) for i in range(len(criteria))]


def to_record(request: dict) -> tuple[dict, list[dict]]:
    """A System One request -> (internal record, per-question metadata).

    `request` is `{"state": ..., "questions": {name: {"type", "instructions", "criteria"}}}`,
    the shape of Kev's public API and of its evaluation suites. The metadata carries each
    question's name, type and option keys, so probabilities map back to what was asked.
    """
    questions, meta = [], []
    for qid, q in request["questions"].items():
        qtype = q["type"]
        criteria = q.get("criteria")
        if qtype in ("choice", "score") and not criteria:
            raise ValueError(f"question {qid!r}: a {qtype} question needs criteria")
        if qtype == "noul":
            criteria = criteria or {}
            options = [
                option_text("no", criteria.get("false")),
                option_text("yes", criteria.get("true")),
            ]
        elif qtype == "choice":
            options = [option_text(k, v) for k, v in criteria.items()]
        elif qtype == "score":
            if not isinstance(criteria, list):
                raise ValueError(f"question {qid!r}: a score question's criteria is a list")
            options = [render(x) for x in criteria]
        else:
            raise ValueError(f"question {qid!r}: unknown type {qtype!r}")
        questions.append({"instr": render(q.get("instructions")), "options": options})
        meta.append({"id": qid, "type": qtype, "keys": question_keys(qtype, criteria)})
    return {"state": render(request["state"]), "questions": questions}, meta


def user_tokens(tokenizer, text: str) -> list[int]:
    """Caller text as token ids that can never contain a delimiter or control token."""
    text = _SPECIAL_RE.sub(rf"<{_BROKEN_BAR}\1{_BROKEN_BAR}>", text)
    return tokenizer(text, add_special_tokens=False).input_ids


@dataclass(frozen=True)
class Row:
    """One question as a causal row: its token ids and where the head reads them."""

    ids: list[int]
    decide: int
    options: list[int]


def rows(tokenizer, record: dict, max_len: int | None = None) -> list[Row]:
    """One `Row` per question: `<state>` state, then `<q>` instruction, options, `<decide>`.

    `max_len` refuses a row the compiled context cannot hold rather than cutting it: the head
    reads its last token, so a truncated row would score a different question.
    """
    state_id, q_id, o_id, c_id, d_id = (tokenizer.convert_tokens_to_ids(t) for t in SPECIAL)
    state = [state_id] + user_tokens(tokenizer, record["state"])
    out = []
    for q in record["questions"]:
        branch = [q_id] + user_tokens(tokenizer, q["instr"])
        ends = []
        for option in q["options"]:
            branch += [o_id] + user_tokens(tokenizer, option) + [c_id]
            ends.append(len(state) + len(branch) - 1)
        ids = state + branch + [d_id]
        if max_len is not None and len(ids) > max_len:
            raise ValueError(
                f"a question row is {len(ids)} tokens, over the {max_len}-token context"
            )
        out.append(Row(ids=ids, decide=len(ids) - 1, options=ends))
    return out


@dataclass(frozen=True)
class PointerHead:
    """Kev's head: `k(h_options) @ q(h_decide) / sqrt(dp) / temperature`, in float32."""

    q_weight: np.ndarray
    q_bias: np.ndarray
    k_weight: np.ndarray
    k_bias: np.ndarray
    temperature: float

    @classmethod
    def load(cls, repo_id: str) -> "PointerHead":
        import torch

        from model_axscript.llm.checkpoint import repo_file

        # weights_only: a third-party pickle must not be able to run code on load.
        path = repo_file(repo_id, HEAD_FILE)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        # Without T the argmax holds but every printed probability is uncalibrated.
        if "temperature" not in saved:
            raise ValueError(
                f"{path} has no 'temperature': Kev's probabilities are calibrated by it, so "
                "save the head as {'head': ..., 'temperature': T}"
            )
        head = {k: v.float().numpy() for k, v in saved["head"].items()}
        return cls(
            q_weight=head["q.weight"],
            q_bias=head["q.bias"],
            k_weight=head["k.weight"],
            k_bias=head["k.bias"],
            temperature=float(saved["temperature"]),
        )

    def logits(self, h_decide: np.ndarray, h_options: np.ndarray) -> np.ndarray:
        query = h_decide @ self.q_weight.T + self.q_bias
        keys = h_options @ self.k_weight.T + self.k_bias
        scale = 1.0 / np.sqrt(self.q_weight.shape[0])
        return (keys @ query) * scale / self.temperature


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def answers(hidden, tokenizer, head: PointerHead, request: dict, max_len: int) -> list[dict]:
    """Per question: its `id`, `type`, option `keys` and a probability per option, or None for a
    question whose row is over `max_len`. A request mixes short and long questions, so one row
    that does not fit leaves the others scored; it is never truncated (see `rows`).

    `hidden(ids)` is the final hidden state of one row, `[len(ids), hidden]` after the final
    norm: `last_hidden_state` on the device leg, the torch reference's on the fp leg, so both
    legs share every host step here.
    """
    record, meta = to_record(request)
    out = []
    for row, m in zip(rows(tokenizer, record), meta):
        p = None
        if len(row.ids) <= max_len:
            h = np.asarray(hidden(row.ids), dtype=np.float32)
            p = softmax(head.logits(h[row.decide], h[row.options]))
        out.append({**m, "probabilities": p})
    return out
