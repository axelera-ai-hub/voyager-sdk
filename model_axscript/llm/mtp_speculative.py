# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""MTP self-speculation: the checkpoint's MTP module drafts, one verify call scores the current
token and the drafts, and speculative sampling keeps the output exactly the target's (token for
token when greedy, in distribution when sampling). ``target`` and ``mtp`` are the device graphs
(qwen3_8's ``MTPArtifact``).

MTP row i pairs the target's hidden at i with the token at i + 1. Every draft call starts at
the last row it may keep (the last verified one, recomputed identically), so a catch-up
rewinds over the previous round's chain without a trace in the MTP's V sums. A turn leaves the
state of the last token its consumer took in slot 0, so the next turn (MTP or plain) continues
there, and a ``Conversation`` carries the MTP's side across turns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .implementation import token_distribution


class Sampling(NamedTuple):
    """``sample_next_token``'s policy over a candidate set (temperature 0: greedy)."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0

    def dist(self, cand) -> dict[int, float]:
        values, ids = cand
        order, probs = token_distribution(values, *self)
        return dict(zip(np.asarray(ids).reshape(-1)[order].tolist(), probs.tolist()))

    def sample(self, cand) -> int:
        return _draw(self.dist(cand))

    def accept(self, cand, draft_cand, draft: int) -> int | None:
        """None when ``draft`` (drawn from ``draft_cand``) stands, else the token drawn from the
        residual max(0, p - q): the result is distributed as ``cand`` itself."""
        p, q = self.dist(cand), self.dist(draft_cand)
        if np.random.random() * q[draft] < p.get(draft, 0.0):
            return None
        residual = {t: pt - q.get(t, 0.0) for t, pt in p.items() if pt > q.get(t, 0.0)}
        return _draw(residual or p)

    def judge(self, cands, draft_cands, drafts) -> list[int]:
        """The tokens a verify keeps: the drafts that stand, then a fix or a bonus token."""
        for i, draft in enumerate(drafts):
            fix = self.accept(cands[i], draft_cands[i], draft)
            if fix is not None:
                return [*drafts[:i], fix]
        return [*drafts, self.sample(cands[len(drafts)])]


def _draw(dist: dict[int, float]) -> int:
    if len(dist) == 1:
        return next(iter(dist))
    ids, probs = zip(*dist.items())
    probs = np.asarray(probs)
    return int(ids[np.random.choice(len(ids), p=probs / probs.sum())])


#: A round drafts on while its drafts' own probabilities multiply to at least this.
DRAFT_CONFIDENCE = 0.65


def _confidence(cand, token: int) -> float:
    """The draft's own probability of ``token`` over its candidates (temperature 1)."""
    values, ids = cand
    p = np.exp(values - values.max())
    return float(p[np.asarray(ids).reshape(-1) == token].sum() / p.sum())


class _Drafter:
    """``mtp.draft`` that drops whatever of the previous call a new base no longer keeps."""

    def __init__(self, mtp):
        self.mtp, self.base, self.n = mtp, 0, 0
        *rows, self.chunk = sorted(mtp.draft_rows)
        self.width = max(rows)

    def __call__(self, base, tokens, hidden):
        keep = base - self.base
        self.base, self.n, undo = base, len(tokens), keep if keep < self.n else -1
        return self.mtp.draft(tokens, hidden, base, undo)

    def catch_up(self, base, tokens, hidden):
        """Rows ``base..``: whole prompt chunks while two rows stay for the draft, then calls
        of at most ``width`` rows, each from the last one's end. A chunk cannot undo, so rows
        of the previous call still to drop go through one draft call first."""
        lo = 0
        if base - self.base < self.n and len(tokens) >= self.chunk + 2:
            self(base, tokens[: self.width], hidden[: self.width])
            lo = self.width
        while len(tokens) - lo >= self.chunk + 2:
            self.mtp.ingest(tokens[lo : lo + self.chunk], hidden[lo : lo + self.chunk], base + lo)
            self.base, self.n = base + lo, self.chunk
            lo += self.chunk
        while True:
            hi = min(lo + self.width, len(tokens))
            out = self(base + lo, tokens[lo:hi], hidden[lo:hi])
            if hi == len(tokens):
                return out
            lo = hi - 1


@dataclass
class Conversation:
    """What a turn leaves the next one: the position of the last token the target took, its
    hidden (the MTP's next row; None when a plain step produced it) and the drafter."""

    end: int = -1
    hidden: np.ndarray | None = None
    drafter: _Drafter | None = None

    def resumes(self, base: int) -> bool:
        """Whether a turn at cache slot ``base`` continues the MTP's rows."""
        return self.hidden is not None and self.end == base - 1


class _Target:
    """The target's rows as a turn leaves them: positions through ``end`` are taken; the last
    verify (at ``base``, ``rows`` rows, ``hidden``) still holds row r's state in slot r."""

    def __init__(self, target, end, hidden):
        self.t, self.end, self.base, self.rows, self.hidden = target, end, None, 0, [hidden]

    def slots(self) -> tuple[int, int]:
        """(state_slot, undo_slot) of a verify continuing after ``end``."""
        if self.base is None:
            return 0, -1
        s = self.end - self.base
        return s, s + 1 if s + 1 < self.rows else -1

    def verify(self, tokens, pos):
        cands, hidden = self.t.verify(tokens, pos, *self.slots())
        self.base, self.rows, self.hidden = pos, len(tokens), hidden
        return cands, hidden

    def at(self, pos):
        """The hidden at ``pos`` (<= end), or None."""
        if self.base is None:
            return self.hidden[0] if pos == self.end else None
        return self.hidden[pos - self.base]

    def feed(self, token):
        """Take ``token`` at end + 1; its candidates. A verify with the token repeated as
        filler rows where it fits (a plain step would read past-the-end V a verify left)."""
        pos, r = self.end + 1, min(r for r in self.t.rows if r > self.slots()[0])
        if pos + r <= self.t.context_len:
            cand = self.verify([token] * r, pos)[0][0]
        else:
            self.settle(self.end)
            cand = self.t.step(token, pos)
            self.hidden = [None]
        self.end = pos
        return cand

    def settle(self, end):
        """Leave the state at ``end`` (<= the last taken) in slot 0."""
        self.end = end
        if self.base is not None:
            s, undo = self.slots()
            if s or undo >= 0:
                self.t.commit(s, undo, self.base + s + 1)
            self.hidden, self.base = [self.at(end)], None


def mtp_generate(
    target,
    mtp,
    prompt_ids,
    *,
    max_new_tokens: int,
    eos=frozenset(),
    sampling: Sampling = Sampling(),
    base: int = 0,
    conversation: Conversation | None = None,
):
    """Yield the target's tokens for ``prompt_ids`` at cache slots ``base..`` (eos not
    yielded). A round drafts at least the fewest drafts a verify takes and stops below
    ``DRAFT_CONFIDENCE``; the choice reads only the drafts, so the output stays exact.
    Each yielded token counts as taken once the consumer asks for the next, the last one too
    when the budget ends the turn, so the target holds exactly what the consumer took."""
    conv = conversation or Conversation()
    fewest, most = min(target.rows) - 1, max(target.rows) - 1
    cand, hidden = target.prefill(prompt_ids, base)
    dev = _Target(target, base + len(prompt_ids) - 1, hidden[-1])
    cur = sampling.sample(cand)
    if conv.resumes(base):
        drafter, rows = conv.drafter, (conv.end, [*prompt_ids, cur], [conv.hidden, *hidden])
    else:
        drafter, rows = _Drafter(mtp), (base, [*prompt_ids[1:], cur], list(hidden))
    taken, last, failed = 0, None, False
    try:
        if cur in eos or max_new_tokens < 1:
            return
        last = cur
        yield cur
        taken = 1
        draft_cand, out = drafter.catch_up(*rows)
        while taken < max_new_tokens:
            end = dev.end
            if end + max(target.rows) >= target.context_len:  # no room left for any verify
                new = [sampling.sample(dev.feed(cur))]
            else:
                # A verify of R rows reads its state from an R-slot table.
                least = max(fewest, dev.slots()[0])
                h_end = dev.at(end)
                drafts, draft_cands, outs = [sampling.sample(draft_cand)], [draft_cand], [out]
                chain = _confidence(draft_cand, drafts[0])
                while len(drafts) < most and (len(drafts) < least or chain >= DRAFT_CONFIDENCE):
                    q, o = drafter(end, [cur, *drafts], [h_end, *outs])
                    drafts.append(sampling.sample(q))
                    draft_cands.append(q)
                    outs.append(o)
                    chain *= _confidence(q, drafts[-1])
                cands, hidden = dev.verify([cur, *drafts], end + 1)
                new = sampling.judge(cands, draft_cands, drafts)
                acc = len(new) - 1
                dev.end = end + 1 + acc
                draft_cand, out = drafter.catch_up(end, [cur, *new], [h_end, *hidden[: acc + 1]])
            cur = new[-1]
            for tok in new:
                if tok in eos:
                    return
                last = tok
                yield tok
                taken += 1
                if taken >= max_new_tokens:
                    return
    except BaseException as stop:
        failed = not isinstance(stop, GeneratorExit)  # only a consumer's close settles
        raise
    finally:
        if not failed:
            f = base + len(prompt_ids) - 1 + taken
            if f > dev.end:
                dev.feed(last)
            dev.settle(f)
            conv.end, conv.hidden, conv.drafter = f, dev.at(f), drafter
