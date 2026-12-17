# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""How a d1 request becomes prompts, and how the logits at a prompt's end become answers.

d1 (LiquidAI/d1-2B) answers typed questions about a state (text, and optionally a picture)
from one prefill per question, without generating. For the three types served here the answer
slot is the prompt's last token; each option is scored by the highest logit among its
one-token spellings there, the scores are divided by the checkpoint's calibration temperature,
and a softmax over the options gives the probabilities.

The checkpoint learned one prompt layout, so the literal strings below (the ChatML turns, the
`QUESTION:` header, the option lines, the reply instructions, the empty reasoning block) are
the layout it was trained on and must be reproduced exactly. Everything else here is this
tree's own code.

Served: `noul` (yes/no), a single `choice` (1 to 26 options) and `score` (2 to 10 levels), one
question per prefill. Any other type, a multiple choice, or several questions packed after one
state is refused by name.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re

import numpy as np

# The trained layout.
_USER_TURN = "<|im_start|>user\n"
_ANSWER_TURN = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
_PICTURE = "<|vision_start|><|image|><|vision_end|>"
_QUESTION_HEADER = "\nQUESTION:\n"
_OPTIONS_HEADER = "\n\nOptions:\n"
_REPLY_CHOICE = "\n\nReply with the option code only."
_REPLY_NOUL = "\n\nReply with yes or no only."
_REPLY_SCORE = "\n\nReply with a single digit 0-{last} only."
_YES_SPELLINGS = ("yes", "Yes", "YES")
_NO_SPELLINGS = ("no", "No", "NO")

SERVED = ("noul", "choice", "score")
#: Inserted after the first character of a special token's text in caller input, so the text
#: still reads the same but no longer encodes to that token.
_ZERO_WIDTH_SPACE = "\u200b"


@dataclass(frozen=True)
class Question:
    """One served question of a request."""

    id: str
    type: str
    instructions: str
    criteria: object = None

    @property
    def keys(self) -> list[str]:
        """The keys its probabilities are reported under, as the decision suite names them."""
        if self.type == "choice":
            return list(self.criteria)
        if self.type == "noul":
            return ["false", "true"]
        return [str(level) for level in range(len(self.criteria))]


def parse_questions(request: dict) -> list[Question]:
    """The request's questions, in order, each checked against what this port serves."""
    parsed = []
    for qid, raw in request["questions"].items():
        if not isinstance(raw, dict):
            raise ValueError(f"question {qid!r} must be an object, not {type(raw).__name__}")
        kind, said, criteria = raw.get("type"), raw.get("instructions"), raw.get("criteria")
        if kind not in SERVED:
            raise ValueError(f"question {qid!r}: type {kind!r} is not served yet ({SERVED})")
        if raw.get("multiple"):
            raise ValueError(f"question {qid!r}: a multiple choice is not served yet")
        if not isinstance(said, str) or not said.strip():
            raise ValueError(f"question {qid!r}: 'instructions' is the question as text")
        if kind == "choice" and not (
            isinstance(criteria, dict) and 1 <= len(criteria) <= 26 and all(map(_is_str, criteria))
        ):
            raise ValueError(f"question {qid!r}: a choice's criteria maps 1 to 26 option names")
        if kind == "score" and not (
            isinstance(criteria, list) and 2 <= len(criteria) <= 10 and all(map(_is_str, criteria))
        ):
            raise ValueError(f"question {qid!r}: a score's criteria lists 2 to 10 levels as text")
        if kind == "noul" and criteria is not None and not isinstance(criteria, dict):
            raise ValueError(f"question {qid!r}: a noul's criteria maps 'true' / 'false'")
        parsed.append(Question(str(qid), kind, said, criteria))
    return parsed


def _is_str(value) -> bool:
    return isinstance(value, str)


_SPECIAL_PATTERNS: dict[object, re.Pattern | None] = {}


def _special_pattern(tokenizer) -> re.Pattern | None:
    """One alternation of the tokenizer's multi-character added tokens, longest first."""
    key = tokenizer  # the object, not id(): a freed tokenizer's id can be reused
    if key not in _SPECIAL_PATTERNS:
        names = set(getattr(tokenizer, "all_special_tokens", ()))
        # Every added token, special or not: the fast tokenizer matches a non-special one
        # (`<think>`, the tool-call markers) atomically too.
        names.update(
            added.content for added in getattr(tokenizer, "added_tokens_decoder", {}).values()
        )
        ordered = sorted((n for n in names if len(n) > 1 and n.strip()), key=len, reverse=True)
        _SPECIAL_PATTERNS[key] = re.compile("|".join(map(re.escape, ordered))) if ordered else None
    return _SPECIAL_PATTERNS[key]


def escape(tokenizer, text: str) -> str:
    """`text` with every special-token string in it defused, so caller text cannot close a turn
    or name a picture. Repeated until nothing matches, since one defused match can expose
    another that overlapped it."""
    pattern = _special_pattern(tokenizer)
    while pattern is not None:
        text, hits = pattern.subn(
            lambda m: m.group()[:1] + _ZERO_WIDTH_SPACE + m.group()[1:], text
        )
        if not hits:
            break
    return text


def render_state(state) -> str:
    """A state as the prompt carries it: text as given, anything else as indented JSON."""
    rendered = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=2)
    return rendered + "\n\n"


def letter_codes(labels) -> list[str]:
    """The code each option is answered with: its own label when every label is one letter,
    otherwise A, B, C ... by position."""
    names = [str(label).strip() for label in labels]
    # Only distinct ASCII letters are kept: a one-letter label need not be one token.
    if len(set(names)) == len(names) and all(
        len(name) == 1 and name.isascii() and name.isalpha() for name in names
    ):
        return names
    return [chr(ord("A") + i) for i in range(len(names))]


def render_question(q: Question) -> str:
    """A question's text, ending with its reply instruction."""
    if q.type == "noul":
        sides = (("Yes", "true"), ("No", "false"))
        detail = "".join(
            f"\n{name}: {q.criteria[key]}" for name, key in sides if key in (q.criteria or {})
        )
        return q.instructions + detail + _REPLY_NOUL
    if q.type == "score":
        levels = "\n".join(f"{i} {level}" for i, level in enumerate(q.criteria))
        return f"{q.instructions}\n\n{levels}" + _REPLY_SCORE.format(last=len(q.criteria) - 1)
    lines = [
        f"{code} {q.criteria[label] or label.replace('_', ' ')}"
        for code, label in zip(letter_codes(q.criteria), q.criteria)
    ]
    return q.instructions + _OPTIONS_HEADER + "\n".join(lines) + _REPLY_CHOICE


def render_prompt(tokenizer, state, q: Question, picture: bool = False) -> str:
    """One question's whole prompt. Its last token is the answer slot."""
    parts = [tokenizer.bos_token or "", _USER_TURN]
    if picture:
        parts.append(_PICTURE)
    if state is not None:
        parts += [escape(tokenizer, render_state(state)), _QUESTION_HEADER]
    parts += [escape(tokenizer, render_question(q)), _ANSWER_TURN]
    return "".join(parts)


def option_token_ids(tokenizer, q: Question) -> list[list[int]]:
    """For each option in `q.keys` order, the vocabulary ids that spell it in one token."""
    if q.type == "noul":
        spellings = [_NO_SPELLINGS, _YES_SPELLINGS]
    elif q.type == "score":
        spellings = [(str(level),) for level in range(len(q.criteria))]
    else:
        spellings = [(code, " " + code) for code in letter_codes(q.criteria)]
    groups = []
    for words in spellings:
        ids = {}
        for word in words:
            encoded = tokenizer.encode(word, add_special_tokens=False)
            if len(encoded) == 1:
                ids.setdefault(encoded[0], None)
        if not ids:
            raise RuntimeError(f"question {q.id!r}: {words[0]!r} is not one token")
        groups.append(list(ids))
    return groups


def calibration_temperature(calibration: dict, q: Question) -> float:
    """The temperature `calibration.json` gives this question's size class, else its default."""
    count = 2 if q.type == "noul" else len(q.criteria)
    if q.type in ("noul", "score"):
        size_class = "noul" if q.type == "noul" else f"score:{count}"
    else:
        size_class = "choice:" + ("small" if count <= 3 else "mid" if count <= 8 else "large")
    return float(calibration.get("temperatures", {}).get(size_class, calibration["default"]))


def option_probabilities(logits, option_ids, temperature: float) -> np.ndarray:
    """Each option's best spelling logit, tempered, as a softmax over the options."""
    vocab = np.asarray(logits, dtype=np.float64)
    best = np.array([vocab[ids].max() for ids in option_ids]) / temperature
    weights = np.exp(best - best.max())
    return weights / weights.sum()


def answers(
    slot_logits,
    tokenizer,
    calibration: dict,
    request: dict,
    max_len: int,
    extra_tokens: int = 0,
    *,
    rows_logits=None,
    width: int = 1,
) -> list[dict]:
    """Per question: `{id, type, keys, probabilities}`, with None for a row over `max_len`.

    `slot_logits(ids, media)` returns the vocabulary logits at one row's last token: the
    device's or the fp32 reference's, so every other step is shared by both legs.
    `rows_logits(rows, media)`, when given, replaces it: it answers up to `width` rows in one
    call (a batched artifact's one left-padded prefill) as `[len(rows), vocab]`.
    `extra_tokens` is what the request's picture expands to beyond its one placeholder. A row
    over the compiled context is skipped, never cut: its answer slot is its last token.
    """
    media = request.get("media") or None
    questions = parse_questions(request)
    rows = []
    for q in questions:
        text = render_prompt(tokenizer, request["state"], q, picture=media is not None)
        ids = tokenizer.encode(text, add_special_tokens=False)
        rows.append(ids if len(ids) + extra_tokens <= max_len else None)
    scored = [i for i, ids in enumerate(rows) if ids is not None]
    logits = {}
    if rows_logits is None:
        logits = {i: slot_logits(rows[i], media) for i in scored}
    else:
        for start in range(0, len(scored), width):
            group = scored[start : start + width]
            logits.update(zip(group, rows_logits([rows[i] for i in group], media)))
    out = []
    for i, q in enumerate(questions):
        probabilities = None
        if i in logits:
            probabilities = option_probabilities(
                logits[i], option_token_ids(tokenizer, q), calibration_temperature(calibration, q)
            )
        out.append({"id": q.id, "type": q.type, "keys": q.keys, "probabilities": probabilities})
    return out
