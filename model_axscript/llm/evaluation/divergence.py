#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Paired divergence between a compiled artifact and its fp32 reference.

Perplexity compares each model to GROUND TRUTH, so the quantization signal (0.1%) sits
inside the model's own irreducible error (ppl ~27) -- a difference of two large, nearly
equal numbers. Everything here compares the two models TO EACH OTHER on the same tokens,
so the model's own error cancels and the measurement has full dynamic range.

Five aggregates, each answering something the others cannot:

  kl_mnats      KL(P_fp || P_q) per token, in millinats, as mean / median / p99 / max.
                The distribution, not just the mean: it is heavy-tailed and the tail is
                where a quantization bug shows before the average moves. 1/mean is kept
                only as a readable gloss.
  flip@conf     argmax disagreement restricted to positions where fp32 held a margin of
                --conf-margin logits. The RELEASE GATE: zero is the expected answer, so
                any non-zero is a red flag rather than a judgement call.
  rank@k        where fp32's top-1 lands in the quantized model's ranking -- the CHARACTER
                of the damage. Flips to the runner-up are healthy disagreement; fp32's
                choice falling to rank 50 is not, and an average cannot tell them apart.
  margin_ratio  mean(margin_q) / mean(margin_fp). The only LEADING indicator here: a
                quantizer that compresses decision margins makes the model likelier to
                derail under its own rollout before any flip count moves.
  flip_all      unconditional disagreement, and P(>=1 flip in K tokens) from it. Bridges a
                teacher-forced measurement to generation: 2.9%/token is 97% over 116 tokens.

CORPUS CHOICE DECIDES WHAT THE NUMBERS MEAN, so two things are reported beside them.
The margin distribution is a property of the CORPUS while the per-band flip rate is a
property of the MODEL; publishing both is what stops an easy corpus (mostly high-margin,
trivially predictable positions) from buying a tight bound on a quantity nobody cares
about. And the corpus is held out by construction -- each source is asked for
--calib-budget + N documents and only the tail is scored, so nothing calibration saw is
measured. Held out is still IN-DISTRIBUTION, though: these numbers can falsify
"quantization is fine on distributions like these" and can never establish more than that.

Usage:

    python -m model_axscript.llm.evaluation.divergence \
        --artifact-dir build/qwen3.5-0.8b-europa --docs 64 --doc-len 256 \
        --ref-device cuda --out divergence.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import _single_seq as _ss
from . import causality
from . import state_hygiene  # _ingest: the one call that continues a sequence

#: The suite's checks, grouped by whether they need an fp32 reference. That split is also
#: the practical one -- the consistency checks compare the device to ITSELF, so they need no
#: GPU -- and the statistical one: an accuracy check's null is the model's own quantization
#: error, unknown and irreducible, while a consistency check's null is measured in-run or is
#: exactly zero. "Leg A..E" said none of that and the letters encoded only the build order.
ACCURACY = ("accuracy-prefill", "accuracy-decode")
CONSISTENCY = ("consistency-phase", "consistency-causality")
CHECKS = ACCURACY + CONSISTENCY
#: The two accuracy contrasts share one pass of the corpus, so they are priced,
#: timed and reported together.
ACCURACY_ROW = "accuracy (prefill+decode)"
#: The pad sweep and the handoff tripwire are gone. Both asked "does a padded call
#: change the answer", which is a CLASS question the covariates answer on every scored
#: position, and both gated on a magnitude against a tolerance -- a sweep of an injected
#: state fault had the tripwire passing one that flipped 116 of 144 confident decisions,
#: because rel L2 on the hidden state was 5e-4 against a limit of 0.5. What was worth
#: keeping was their EXACT half, which is now a response type: see exact_gap.
ROUTINE = CHECKS
GROUPS = {"accuracy": ACCURACY, "consistency": CONSISTENCY, "all": ROUTINE, "deep": CHECKS}
#: --phase spellings kept working; "phase" was a poor name here because prefill and decode
#: are themselves called phases everywhere else in this codebase.
LEGACY_PHASE = {
    "prefill": ("accuracy-prefill",),
    "decode": ("accuracy-prefill", "accuracy-decode", "consistency-phase"),
    "both": ("accuracy-prefill", "accuracy-decode", "consistency-phase"),
    "causality": ("consistency-causality",),
    "all": CHECKS,
}
#: Draw index reserved for the held-out "fake quantized model" used to calibrate the
#: baseline. Kept away from the working draws so it is never one of them.
_HELD_OUT = 9973

#: Checks whose document count is a flag rather than a share of the budget, in the order
#: the floor is paid. Each answers one question per document, so spending more buys nothing.
#: Each maps to its own rule for turning a corpus into the documents it can use -- they
#: filter and pack differently -- so the allocator prices the achievable count rather than
#: the requested one.
FIXED = ("consistency-causality",)
DOC_RULE = {"consistency-causality": causality.docs_for}
#: Report key per check; the JSON already named these better than the letters did.
KEY = {
    "accuracy-prefill": "accuracy_prefill",
    "accuracy-decode": "accuracy_decode",
    "consistency-phase": "consistency_phase",
    "consistency-causality": "consistency_causality",
}


#: Work per document, fixed by the flags rather than the corpus, so tokens and documents
#: are exactly interconvertible for these two. Both scale with the chunk.
def check_cost(name: str, n_docs: int, chunk: int, args, rates) -> tuple[int, int, float]:
    """(blocks, steps, seconds) for the WHOLE check at this document count.

    Totals, not a per-document rate, so every column of the pricing table counts the same
    thing on every row. The consistency rows used to print their DOCUMENT count under a
    heading that said "blocks", leaving the reader to work out how sixteen blocks came to
    cost eight minutes. Totals also let a check price work it does once, or only on its
    first few documents, instead of folding it into an average.
    """
    runs = 2 * (1 + args.causality_variants) * n_docs
    return runs, 0, runs * (rates["block"] + chunk * rates["head_pos"])


#: What one decode step costs in prefill-token equivalents. Measured at 53 ms/step
#: against 261 ms per 128-token block on qwen3.5-2b-axq, so about 26 tokens. It is a
#: CONSTANT and not the ratio of the rates measured this minute, on purpose: the
#: SELECTION must not depend on how fast the machine happened to be, or a regression run
#: cannot reproduce the run it is being compared against. Measured rates still decide the
#: wall-clock estimate and where a --budget cuts off; they just do not choose documents.
_STEP_TOKENS = 26


def schedule_work(sched: list, chunk: int | None) -> int:
    """Device work a schedule performs, in prefill-token equivalents.

    Rate-free, so ranking candidates by it makes the selection a pure function of the
    corpus and the class targets. Padding counts: a prefill call occupies whole chunks
    whether or not its last one is full, which is exactly why a ragged call is not free.
    """
    ch = chunk or 1
    return sum(
        math.ceil(st.n / ch) * ch if st.kind == "prefill" else st.n * _STEP_TOKENS
        for st in sched or ()
    )


def schedule_cost(sched: list, length: int, chunk: int, args, rates) -> tuple:
    """(blocks, steps, seconds) a document's schedules cost.

    ONE formula, used by the allocator and by the pricing. Keeping two copies is how the
    allocator came to ignore the decode leg -- 16 of a 21 minute estimate -- and hand out
    a budget it could not honour.

    Counted from the operations a schedule actually performs rather than inferred from a
    length, which is the only way a shape the length does not imply -- several handoffs
    in one document -- can be priced at all.
    """
    ch = chunk or length or 1
    blocks = steps = head = dec_scored = 0
    for st in sched or ():
        if st.kind == "prefill":
            blocks += math.ceil(st.n / ch)
            head += st.n if st.score else 0
        else:
            steps += st.n
            dec_scored += st.n if st.score else 0
    # The gain floor is another reference forward per draw, and leaving it out is how a
    # 19.9-minute estimate became a 24-minute run the first time the floor was enabled.
    # The held-out draw is one MORE than --gain-floor-draws, and was the missing fifth.
    fwds = 1 + (args.gain_floor_draws + 1 if getattr(args, "gain_floor", False) else 0)
    # The reference terms scale with the DOCUMENT, not the schedule: one forward covers
    # every schedule of the same tokens, which is what makes extra schedules cheap.
    secs = (
        blocks * rates["block"]
        + steps * rates["step"]
        + head * rates["head_pos"]
        + length * (fwds * rates["fwd_pos"] + rates["stat_pos"])
        + 2 * dec_scored * rates["stat_pos"]
    )
    return blocks, steps, secs


def accuracy_doc_cost(length: int, chunk: int, args, rates, decode: bool) -> tuple:
    """What the two default accuracy schedules cost for one document."""
    sched = default_schedule(length, chunk, args) if decode else [_Step("prefill", length)]
    return schedule_cost(sched, length, chunk, args, rates)


def calibration_cost(order, chunk, args, rates) -> tuple[int, int, float]:
    """(blocks, steps, seconds) the gain-floor calibration costs before scoring starts.

    ONE formula, used by the allocator and by the pricing, for the same reason
    accuracy_doc_cost is. It was unpriced entirely, and it is not small: every sigma on
    the grid buys its own set of draws, so widening --gain-floor-grid silently costs
    minutes that the budget then overruns.
    """
    if not (getattr(args, "gain_floor", False) and args.gain_floor_eps is None):
        return 0, 0, 0.0
    docs = order[: args.gain_floor_docs]
    # One chunk per document, matching what the calibration actually scores.
    lens = [min(int(d.numel()), chunk) if chunk else int(d.numel()) for _, d in docs]
    fwds = 1 + len(args.gain_floor_grid) * (args.gain_floor_cal_draws + 1)
    blocks = len(lens) if chunk else sum(math.ceil(n / 1) for n in lens)
    secs = blocks * rates["block"] + sum(
        n * (fwds * rates["fwd_pos"] + rates["head_pos"]) for n in lens
    )
    return blocks, 0, secs


def stratified(items: list) -> list:
    """Round-robin across sources, so any prefix of the result spans every domain.

    held_out_corpus builds source by source, so a plain prefix is one domain -- and with
    alpaca at 44 tokens and wikitext at 512, that is both a biased corpus and a wildly
    different cost.
    """
    by: dict = {}
    for it in items:
        by.setdefault(it[0], []).append(it)
    out, queues = [], list(by.values())
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


def accuracy_selection(order, chunk, args, rates, decode, budget, spent) -> list:
    """Documents for the accuracy legs, chosen so the declared classes get filled.

    Taking the stratified order until the budget runs out fills classes by accident: it
    left the first-decode-step-after-a-pad class with 62 positions and its aligned
    control with ONE, on a corpus that had the documents to do better.

    Contributions are scored per document, which makes the pooled-statistic classes (a
    chunk edge is relative to the longest document) slightly approximate DURING
    selection. The coverage the report prints is recomputed exactly over the chosen set.
    """
    target = {c.name: (c.positions, c.documents) for c in _CLASSES}
    ch = chunk or 1
    # Which chunk residues a document might usefully be cut to. A whole final chunk,
    # a handoff that lands on a chunk boundary, and the three that leave a pad smaller
    # than the conv window -- the only lengths at which a padded chunk reaches its own
    # edge, and the condition that corrupted real tokens once already. The cut is always
    # to the LONGEST qualifying prefix, so it costs under one chunk.
    residues = {0, ch - 1, ch - 2, ch - 3} if args.truncate else set()
    need: dict = {}
    cand: list = []  # (document index, length, schedules)
    costs, work, contrib = [], [], []
    for i, (_, d) in enumerate(order):
        full = int(d.numel())
        lengths = {full}
        for r in residues:
            cut = full - (full - r) % ch
            if cut > max(chunk or 0, args.decode_tail) and cut != full:
                lengths.add(cut)
        for L in sorted(lengths, reverse=True):
            # Every decode shape this document could run: the single tail, its aligned
            # variant, and the dense alternations that carry several handoffs each.
            shapes = candidate_schedules(L, chunk, args) if decode else [[_Step("prefill", L)]]
            for sched in shapes:
                per = {}
                rec = schedule_record(i, sched, chunk, L)
                for leg in ("prefill", "decode"):
                    if rec[leg] is None:
                        continue
                    for c in class_coverage(rec[leg]):
                        need[(leg, c["class"])] = target[c["class"]]
                        if c["positions"]:
                            per[(leg, c["class"])] = c["positions"]
                cand.append((i, L, sched))
                costs.append(max(schedule_cost(sched, L, chunk, args, rates)[2], 1e-9))
                work.append(max(schedule_work(sched, chunk), 1))
                contrib.append(per)
    tokens = args.accuracy_tokens
    paired = {c.name: c.pairs_with for c in _CLASSES if c.pairs_with}

    def sweep(goals):
        got_p, got_d = {k: 0 for k in need}, {k: 0 for k in need}
        took, used, n_tok, left = [], spent, 0, set(range(len(cand)))
        seen: set = set()  # one candidate per document, never two cuts
        while left:
            best, rate = None, 0.0
            for j in left:
                if cand[j][0] in seen or (
                    budget is not None and used + costs[j] > budget
                ):  # one per doc
                    continue
                gain = 0.0
                for k, pos in contrib[j].items():
                    if k not in goals:
                        continue
                    tp, td = need[k]
                    mate = (k[0], paired.get(k[1]))
                    if mate[1] in need_names and mate in got_p:
                        # Match the case, do not out-collect it: a control is worth
                        # documents only up to the size of what it is controlling.
                        tp = min(tp, max(got_p[mate], 1))
                        td = min(td, max(got_d[mate], 1))
                    gain += (
                        min(1.0, (got_p[k] + pos) / tp)
                        - min(1.0, got_p[k] / tp)
                        + min(1.0, (got_d[k] + 1) / td)
                        - min(1.0, got_d[k] / td)
                    )
                if gain > 0 and gain / work[j] > rate:
                    best, rate = j, gain / work[j]
            if best is None:
                break
            for k, pos in contrib[best].items():
                got_p[k] += pos
                got_d[k] += 1
            i, L, sched = cand[best]
            took.append((order[i][0], order[i][1].reshape(-1)[:L], [("primary", sched)]))
            seen.add(i)
            used += costs[best]
            n_tok += L
            left.discard(best)
            if tokens is not None and n_tok >= tokens:
                break
        return took, got_p, got_d, used, n_tok, seen

    # A class that CANNOT be completed starves the ones that can: decode_step1_after_pad
    # yields exactly ONE position per document, so its 200-position target is 200
    # documents, and chasing it took chunk_edge from 510 positions to 194. So price each
    # class on its own first -- the cheapest set of documents that would satisfy it,
    # best-first -- and drop the ones this budget cannot reach before optimising. Doing
    # that empirically instead, from which classes a first pass happened to finish, was
    # unstable: enabling truncation changed the answer and lost a class that had been ok.
    def reach_cost(k):
        best: dict = {}
        for j, (i, _, _sc) in enumerate(cand):
            pos = contrib[j].get(k, 0)
            if pos and (i not in best or pos / work[j] > best[i][0]):
                best[i] = (pos / work[j], pos, costs[j])
        tp, td = need[k]
        total = seen_pos = seen_doc = 0.0
        for _, pos, c in sorted(best.values(), key=lambda t: -t[0]):
            if seen_pos >= tp and seen_doc >= td:
                break
            total += c
            seen_pos += pos
            seen_doc += 1
        return total if seen_pos >= tp and seen_doc >= td else float("inf")

    # A paired class is never priced as a black hole: its target follows its partner,
    # so it costs what the partner costs and cannot run away with the budget.
    need_names = {k[1] for k in need}
    reach = {k: 0.0 if paired.get(k[1]) else reach_cost(k) for k in need}
    goals = {k for k in need if budget is None or reach[k] <= budget - spent}
    took, got_p, got_d, used, n_tok, seen = sweep(goals or set(need))

    # Whatever the targets did not claim goes to the stratified order, which is what
    # accumulates power for the content-defined classes the forecast cannot see.
    for i, (dom, d) in enumerate(order):
        if i in seen:
            continue
        cost = accuracy_doc_cost(int(d.numel()), chunk, args, rates, decode)[2]
        if budget is not None and took and used + cost > budget:
            break
        if tokens is not None and n_tok >= tokens:
            break
        took.append((dom, d, [("primary", default_schedule(int(d.numel()), chunk, args))]))
        used += cost
        n_tok += int(d.numel())
    # Contrasts, on as few documents as each target allows and on the cheapest ones,
    # because every one pays a whole extra pass over the document.
    cheapest = sorted(took, key=lambda e: int(e[1].numel()))
    for kind, (want_pos, want_doc) in _CONTRAST_TARGET.items():
        have_pos = have_doc = 0
        for entry in cheapest:
            if have_pos >= want_pos and have_doc >= want_doc:
                break
            L = int(entry[1].numel())
            primary = entry[2][0][1]
            extra = primary if kind == "determinism" else contrast_plan(L, chunk, args).get(kind)
            if extra is None:
                continue
            rec = schedule_record(0, primary, chunk, L)
            if kind == "phase" and rec["decode"] is None:
                continue  # nothing decoded, nothing to contrast
            cost = schedule_cost(extra, L, chunk, args, rates)[2]
            if budget is not None and used + cost > budget:
                break
            entry[2].append((kind, extra))
            used += cost
            have_doc += 1
            have_pos += len(rec["decode"]["doc"]) if kind == "phase" else L
    return took, {k: v for k, v in reach.items() if k not in goals}


def allocate(corpus, chunk, args, rates) -> tuple[dict, dict]:
    """Documents per check, and what each is expected to cost.

    A budget is spent where it buys something. The consistency checks answer ONE question
    per document, so their counts are fixed and more spend is wasted; accuracy accumulates
    evidence per token and never saturates, so it takes the remainder.
    """
    order = stratified(corpus)
    want = enabled(args)
    sel: dict = {}
    spend = 0.0
    counts = {"consistency-causality": args.causality_docs}
    ids = [[int(t) for t in doc.reshape(-1).tolist()] for _, doc in order]
    if set(ACCURACY) & want:
        spend += calibration_cost(order, chunk, args, rates)[2]
    for name in FIXED:
        if name in want:
            # What the check can actually build from this corpus, not what was asked for:
            # a check that packs may yield fewer documents than the flag names, and the
            # estimate has to count the run rather than the request.
            sel[name] = len(DOC_RULE[name](ids, args, chunk, counts[name]))
            spend += check_cost(name, sel[name], chunk, args, rates)[2]

    unreachable: dict = {}
    if set(ACCURACY) & want:
        budget = parse_budget(args.budget)
        decode = "accuracy-decode" in want
        left = max(budget - spend, 0.0) if budget is not None else None
        if args.allocate == "classes":
            sel["accuracy"], unreachable = accuracy_selection(
                order, chunk, args, rates, decode, left, 0.0
            )
        else:
            took, spent, tokens = [], 0.0, args.accuracy_tokens
            for dom, doc in order:
                L = int(doc.numel())
                cost = accuracy_doc_cost(L, chunk, args, rates, decode)[2]
                if left is not None and took and spent + cost > left:
                    break
                if tokens is not None and sum(int(d.numel()) for _, d, _h in took) >= tokens:
                    break
                took.append((dom, doc, [("primary", default_schedule(L, chunk, args))]))
                spent += cost
            sel["accuracy"] = took
    return sel, {"order": order, "unreachable": unreachable}


def parse_budget(text: str | None) -> float | None:
    """A wall-clock budget: 600, 600s, 10m, 1h."""
    if not text:
        return None
    t = str(text).strip().lower()
    mult = {"s": 1, "m": 60, "h": 3600}.get(t[-1])
    return float(t[:-1]) * mult if mult else float(t)


def enabled(args) -> set:
    """The checks this invocation runs, from --checks or the legacy --phase."""
    if getattr(args, "checks", None):
        want: set = set()
        for tok in ",".join(args.checks).split(","):
            tok = tok.strip()
            if tok in GROUPS:
                want |= set(GROUPS[tok])
            elif tok in CHECKS:
                want.add(tok)
            elif tok:
                raise SystemExit(
                    f"unknown check {tok!r}; pick from "
                    f"{', '.join(CHECKS)} or a group "
                    f"({', '.join(GROUPS)})"
                )
        return want
    return set(LEGACY_PHASE[args.phase])


#: Fixed logit thresholds, so the band populations are comparable across corpora.
MARGIN_BANDS = (0.0, 0.25, 0.5, 1.0, 2.0, float("inf"))
RANK_BUCKETS = (1, 2, 3, 5, 10)


def _logits_of(out):
    """The model's logits, whatever container this tree's forward returned them in."""
    if hasattr(out, "logits"):
        return out.logits
    return out[0] if isinstance(out, (tuple, list)) else out


def doc_stats(lr: torch.Tensor, lq: torch.Tensor, conf_margin: float) -> dict:
    """Per-document counts for one aligned pair of logit blocks [seq, vocab].

    Everything is accumulated as SUMS so documents stay the resampling unit -- ratios are
    formed only after a bootstrap picks its documents. Kept in float64 because a per-token
    KL of ~1e-3 summed over a long corpus loses digits in float32.
    """
    lr, lq = lr.float(), lq.float()
    plr, plq = lr.log_softmax(-1), lq.log_softmax(-1)
    t2r = lr.topk(2, -1)
    t2q = lq.topk(2, -1)
    top = t2r.indices[:, 0]
    m_r = (t2r.values[:, 0] - t2r.values[:, 1]).double()
    m_q = (t2q.values[:, 0] - t2q.values[:, 1]).double()
    flip = lq.argmax(-1) != top
    # Rank of fp32's choice under the quantized model: 0 means it is still the argmax.
    rank = (lq > lq.gather(1, top[:, None])).sum(1)

    kl_tok = (plr.exp() * (plr - plq)).sum(-1)  # KL(fp32 || quant), per token
    conf = m_r > conf_margin
    bounds = torch.tensor(MARGIN_BANDS[1:-1], device=m_r.device)
    band = torch.bucketize(m_r.float(), bounds)
    nb = len(MARGIN_BANDS) - 1
    return {
        "n": int(top.numel()),
        "kl": float(torch.nn.functional.kl_div(plq, plr, log_target=True, reduction="sum")),
        "flip": int(flip.sum()),
        "conf_n": int(conf.sum()),
        "conf_flip": int((flip & conf).sum()),
        "margin_fp": float(m_r.sum()),
        "margin_q": float(m_q.sum()),
        "kl_tok": kl_tok.double().cpu().numpy(),
        "worst": _worst(kl_tok, m_r, flip, rank, top, lq),
        "rank": [int((rank < k).sum()) for k in RANK_BUCKETS],
        "band_n": [int((band == b).sum()) for b in range(nb)],
        "band_flip": [int((flip & (band == b)).sum()) for b in range(nb)],
    }


def _worst(kl_tok, m_r, flip, rank, top, lq, n: int = 8):
    """The n highest-KL positions, plus every confident flip, as inspectable records.

    Six events at a >2 logit margin cannot be studied statistically -- they are either a
    localized failure or a numerics artifact, and only reading them distinguishes those."""
    idx = set(kl_tok.topk(min(n, kl_tok.numel())).indices.tolist())
    idx |= set(torch.nonzero(flip & (m_r > 2.0)).flatten().tolist())
    return [
        {
            "pos": int(i),
            "kl": float(kl_tok[i]),
            "margin": float(m_r[i]),
            "flip": bool(flip[i]),
            "rank": int(rank[i]),
            "fp32_top1": int(top[i]),
            "quant_top1": int(lq[i].argmax()),
        }
        for i in sorted(idx)
    ]


def handoff_split(rs: list[dict]) -> dict:
    """Aligned vs padded final prefill chunk -- and how far that split is CONFOUNDED.

    Documents fall into the two groups by whether their length is a multiple of the chunk,
    and a windowed source truncates every document to exactly --doc-len while a chat source
    never does. On the 9B that made "aligned" 18/25 wikitext and "padded" 0/58 wikitext, so
    a 3.1x difference between the groups was a DOMAIN difference wearing a handoff's
    clothes. The paired figures below hold the domain fixed; the pooled ones do not, and
    `confound` says how badly.

    For the controlled version of this question -- same documents, same decoded tokens,
    only the prefill call sizes varying -- read the ragged contrast, which measures it
    per position instead of as one number per document.
    """
    # A row whose schedule mixed alignments has no single value, so it belongs to
    # neither group; the per-position clean_handoff covariate is what covers those.
    al = [r for r in rs if r["clean_handoff"] == 1]
    un = [r for r in rs if r["clean_handoff"] is not None and r["clean_handoff"] != 1]
    mean = lambda g: (float(np.mean([r["kl_by_step"].mean() for r in g]) * 1e3) if g else None)
    doms = lambda g: dict(sorted(collections.Counter(r["domain"] for r in g).items()))
    out = {
        "aligned_docs": len(al),
        "unaligned_docs": len(un),
        "aligned_kl": mean(al),
        "unaligned_kl": mean(un),
        "aligned_domains": doms(al),
        "unaligned_domains": doms(un),
    }
    # Total-variation distance between the two groups' domain mixes: 0 is a clean split,
    # 1 means they share no source and the comparison says nothing about the handoff.
    keys = set(out["aligned_domains"]) | set(out["unaligned_domains"])
    tv = (
        0.5
        * sum(
            abs(
                out["aligned_domains"].get(k, 0) / max(len(al), 1)
                - out["unaligned_domains"].get(k, 0) / max(len(un), 1)
            )
            for k in keys
        )
        if al and un
        else 1.0
    )
    out["confound"] = float(tv)
    # Per domain, where both groups have documents -- the only comparison that is paired.
    out["paired"] = {
        d: {
            "aligned_kl": mean([r for r in al if r["domain"] == d]),
            "unaligned_kl": mean([r for r in un if r["domain"] == d]),
            "n": [sum(r["domain"] == d for r in al), sum(r["domain"] == d for r in un)],
        }
        for d in keys
        if any(r["domain"] == d for r in al) and any(r["domain"] == d for r in un)
    }
    return out


def step_profile(rs: list[dict]) -> dict:
    """Per-decode-step KL across documents: the mean, the worst document, and which one.

    The mean alone cannot say whether a spike is systematic or one pathological document --
    step 16 read 25x the median on the 9B and the report could not distinguish "every
    document drifts here" from "one document is 600x". Aligned handoffs give each document
    a different decode length, so only the steps they all have are compared.
    """
    m = min(len(r["kl_by_step"]) for r in rs)
    k = np.stack([r["kl_by_step"][:m] for r in rs]) * 1e3
    mean, worst = k.mean(0), k.max(0)
    med = float(np.median(mean))
    peaks = [
        {
            "step": int(i) + 1,
            "mean": float(mean[i]),
            "max": float(worst[i]),
            "worst_doc": int(rs[int(k[:, i].argmax())].get("doc", k[:, i].argmax())),
            # The mean with its worst document removed. THE statistic that separates
            # "one document blew up" from "every document drifts here": step 23 read 78x
            # the median and fell to 1.5x trimmed, while step 29 read 4x and stayed at
            # 2.9x. A count of documents over some multiple of the median cannot tell
            # those apart, because a heavy tail puts several there at every step.
            "trimmed": float((k[:, i].sum() - k[:, i].max()) / max(len(rs) - 1, 1)),
        }
        for i in np.argsort(-mean)[:5]
    ]
    return {
        "kl_by_step": mean.tolist(),
        "kl_by_step_worst": worst.tolist(),
        "kl_by_step_median": med,
        "step_peaks": peaks,
    }


def _by_step(kl, step) -> np.ndarray:
    """Per-position KL folded onto the decode step it was taken at.

    With one handoff per document position order IS step order and this is the identity.
    With several, step s occurs once per handoff, so the entry is the mean over them --
    which is what makes a transient that decays with step comparable across schedules
    that transition a different number of times.
    """
    n = np.bincount(step, minlength=int(step.max()) + 1 if len(step) else 1)
    tot = np.bincount(step, weights=kl, minlength=len(n))
    return tot[n > 0] / n[n > 0]


def _step_kl(lr: torch.Tensor, lq: torch.Tensor):
    """Per-decode-step KL, so a constant kernel offset can be told from state that drifts."""
    plr, plq = lr.float().log_softmax(-1), lq.float().log_softmax(-1)
    return (plr.exp() * (plr - plq)).sum(-1).double().cpu().numpy()


def decode_logits(dev, ids: list[int], n_tail: int, align: bool = False):
    """Teacher-forced decode over the last n_tail positions, after a device prefill.

    Returns (prefill_len, logits[n_tail, vocab]). The prefill seeds the recurrent state,
    conv window and KV cache exactly as generation does, then each step is fed the TRUE
    next token -- so any divergence is the kernels and the state they carry, never a
    compounding sequence of the model's own choices.

    prefill_hidden resets state, so the full-document prefill used for the accuracy checks must
    run BEFORE this, not interleaved with it.
    """
    impl, rt, hp = dev._impl, dev._runtime, dev._host_params
    ctx, chunk = dev._context_len, dev._chunk_len
    n = min(n_tail, len(ids) - 1)
    p0 = len(ids) - n
    if align:
        # Hand off on a FULL prefill chunk. Otherwise p0 is wherever len-n_tail happens to
        # fall, the final chunk is padded, and its carried conv window is shifted -- which
        # is indistinguishable from a decode-kernel problem unless both are measured.
        # A document too short to hold one whole chunk cannot be aligned; the caller skips
        # it rather than quietly falling back and mixing the two handoffs in one average.
        if not chunk or len(ids) <= chunk:
            return None, None
        p0 = max(chunk, (p0 // chunk) * chunk)
    _ss.prefill_hidden(impl, rt, hp, ids[:p0], ctx, chunk)
    out = [
        np.asarray(_ss.decode_step(impl, rt, hp, ids[i], i, ctx)).reshape(-1)
        for i in range(p0, len(ids))
    ]
    return p0, np.stack(out)


def _sum(rows, key):
    return sum(r[key] for r in rows)


def _sum_vec(rows, key):
    return [sum(r[key][i] for r in rows) for i in range(len(rows[0][key]))]


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial interval. Used where the bootstrap is DEGENERATE: resampling a zero
    count only ever yields zero, so a bootstrap CI on flip@conf=0 reports [0, 0] -- a
    confident claim of perfect certainty on the one metric we gate releases with."""
    from scipy import stats

    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def bootstrap(rows, fn, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """Cluster bootstrap: resample DOCUMENTS, not tokens.

    Tokens inside a document are correlated, so token-level resampling would understate
    the interval. (Measured design effect on wikitext is ~1.0, i.e. the correlation is
    negligible there -- but that is a property of the corpus, not something to assume.)
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rows), size=(n_boot, len(rows)))
    vals = np.array([fn([rows[i] for i in row]) for row in idx])
    return tuple(float(v) for v in np.percentile(vals, [2.5, 97.5]))


def _count_ci(k: int, n: int, rows, parts, n_boot: int) -> tuple[float, float]:
    """The wider of an exact binomial interval and a cluster bootstrap over documents.

    Neither alone is safe. Clopper-Pearson is exact only for independent trials, and
    positions share a document; the bootstrap handles that but cannot resample a count
    of zero into anything but zero, which is the value the release gate usually takes.
    """
    if not n:
        return 0.0, 1.0
    lo, hi = clopper_pearson(k, n)
    if 0 < k < n and len(rows) > 1:

        def rate(g):
            a, b = parts(g)
            return a / b if b else 0.0

        b_lo, b_hi = bootstrap(rows, rate, n_boot)
        lo, hi = min(lo, b_lo), max(hi, b_hi)
    return lo, hi


def aggregate(rows: list[dict], conf_margin: float, gen_len: int, n_boot: int) -> dict:
    n, kl = _sum(rows, "n"), _sum(rows, "kl")
    flip, cf, cn = _sum(rows, "flip"), _sum(rows, "conf_flip"), _sum(rows, "conf_n")
    import numpy as _np

    kt = _np.concatenate([r["kl_tok"] for r in rows])
    mean_kl = kl / n
    kl_lo, kl_hi = bootstrap(rows, lambda g: _sum(g, "kl") / _sum(g, "n"), n_boot)
    f_lo, f_hi = bootstrap(rows, lambda g: _sum(g, "flip") / _sum(g, "n"), n_boot)
    r_lo, r_hi = bootstrap(rows, lambda g: _sum(g, "margin_q") / _sum(g, "margin_fp"), n_boot)
    # Clopper-Pearson assumes i.i.d. Bernoulli, and positions are not: they live in
    # documents. Simulated at this leg's shape (115 docs x 356 positions), coverage of
    # the population rate falls to 61% at a between-document sd of 0.5 and 30% at 1.0,
    # where a cluster bootstrap holds ~95%. But the bootstrap is DEGENERATE at k=0 --
    # resampling zero only ever yields zero, so it claims [0, 0] on the release gate.
    # Take the wider of the two: exact where the count is too small to resample,
    # cluster-aware where it is not.
    c_lo, c_hi = _count_ci(
        cf, cn, rows, lambda g: (_sum(g, "conf_flip"), _sum(g, "conf_n")), n_boot
    )
    # rank@1 and the KL MEDIAN were bare point estimates while sitting in the header --
    # and rank@1 is a count over a denominator, so it was one exact interval away. A
    # figure meant for comparison across models without a bound is not comparable: two
    # artifacts differing by less than either one's uncertainty read as different.
    top1 = _sum_vec(rows, "rank")[0]
    t1_lo, t1_hi = _count_ci(
        top1, n, rows, lambda g: (_sum_vec(g, "rank")[0], _sum(g, "n")), n_boot
    )
    m_lo, m_hi = bootstrap(
        rows, lambda g: float(_np.median(_np.concatenate([r["kl_tok"] for r in g]))), n_boot
    )
    exposure = lambda p: 1 - (1 - p) ** gen_len  # monotone, so endpoints map over
    bn, bf = _sum_vec(rows, "band_n"), _sum_vec(rows, "band_flip")
    return {
        "documents": len(rows),
        "tokens": n,
        # Millinats, as a distribution. 1/mean is kept only as a readable gloss: inverting
        # a mean gives an asymmetric interval and a scale that explodes near zero.
        "kl_mnats": {
            "mean": mean_kl * 1e3,
            "median": float(_np.median(kt)) * 1e3,
            "p99": float(_np.percentile(kt, 99)) * 1e3,
            "max": float(kt.max()) * 1e3,
            "ci": [kl_lo * 1e3, kl_hi * 1e3],
            "median_ci": [m_lo * 1e3, m_hi * 1e3],
            "direction": "KL(fp32 || quant)",
            "tokens_per_nat": 1 / mean_kl,
        },
        "flip_at_conf": {
            "k": cf,
            "n": cn,
            "value": cf / cn if cn else None,
            "ci": [c_lo, c_hi],
            "method": "clopper-pearson",
            "margin": conf_margin,
        },
        "flip_all": {"value": flip / n, "ci": [f_lo, f_hi]},
        "exposure": {
            "gen_len": gen_len,
            "value": exposure(flip / n),
            "ci": [exposure(f_lo), exposure(f_hi)],
        },
        "margin_ratio": {
            "value": _sum(rows, "margin_q") / _sum(rows, "margin_fp"),
            "ci": [r_lo, r_hi],
        },
        "rank": {f"top{k}": v / n for k, v in zip(RANK_BUCKETS, _sum_vec(rows, "rank"))},
        "rank_top1_ci": [t1_lo, t1_hi],
        # The corpus descriptor (band_n) beside the model property (band_flip / band_n).
        "margin_bands": [
            {
                "lo": MARGIN_BANDS[i],
                "hi": MARGIN_BANDS[i + 1],
                "n": bn[i],
                "share": bn[i] / n,
                "flip_rate": (bf[i] / bn[i]) if bn[i] else None,
            }
            for i in range(len(bn))
        ],
    }


#: build_calibration cuts these into fixed windows; the rest yield one document per
#: dataset row. The distinction decides how far to skip to clear the calibration slice.
_WINDOWED = {"wikitext"}


def extra_corpus(paths, tokenizer, doc_len, docs) -> list:
    """Scoring-only documents from local paths: long-form text or code.

    The calibration sources are overwhelmingly short -- alpaca averages 46 tokens, mmlu 102
    -- so only wikitext can supply a document long enough to reach a handoff, and the state
    checks end up measuring one domain. A path given here is never calibrated on, so it is
    held out by construction rather than by skipping a prefix, and long-form code is the
    shape the chat sources cannot provide at any length.

    Each entry is PATH or PATH:N, N being documents to take (default `docs`).
    """
    from ..calibration import _local_text

    out = []
    for entry in paths or ():
        path, _, n = str(entry).rpartition(":")
        want = int(n) if path and n.isdigit() else docs
        path = path if path and n.isdigit() else str(entry)
        text = _local_text(path)
        if text is None:
            raise SystemExit(f"--extra-source {path!r} is not a file or directory")
        ids = tokenizer(text, return_tensors="pt").input_ids[0]
        name = Path(path).name or path
        for j in range(min(want, ids.numel() // doc_len)):
            out.append((name, ids[j * doc_len : (j + 1) * doc_len]))
    return out


def held_out_corpus(repo_id, tokenizer, doc_len, docs, calib_budget, calib_sources, calib_window):
    """Documents from the calibration SOURCES that calibration itself never saw.

    Each source is asked for (its calibration share + docs) and only the tail is kept, so
    disjointness holds by construction rather than by choosing a different dataset. Raw
    windowed sources need the skip converted from calibration's window size into ours.
    """
    from ..calibration import build_calibration, distribute_budget

    plan = distribute_budget(calib_budget, calib_sources) if calib_budget else list(calib_sources)
    out = []
    for name, calib_n in plan:
        skip = math.ceil(calib_n * calib_window / doc_len) if name in _WINDOWED else calib_n
        got = build_calibration([(name, skip + docs)], tokenizer, doc_len)
        tail = got[skip:][:docs]
        if len(tail) < docs:
            print(f"  warning: {name} yielded {len(tail)}/{docs} held-out documents")
        out += [(name, t) for t in tail]
    return out


class Progress:
    """Live per-check feedback, measured against the pricing estimate.

    A run is tens of minutes with no output between the corpus line and the first result,
    which is indistinguishable from a hang -- it is what made a 19-minute run look like two
    hours earlier in this work. Each check reports where it is, how long it has taken and
    what is left, and closes with actual-vs-estimated so the estimate is auditable on every
    run rather than trusted.

    On a terminal the line rewrites in place; piped to a file or journald it prints
    periodically instead, because a carriage return there produces one unreadable line.
    """

    def __init__(self, checks: list, expected: dict):
        self.order = checks
        self.expected = expected
        self.tty = sys.stdout.isatty()
        self.t0 = time.perf_counter()
        self.cur = None

    @staticmethod
    def _clock(sec: float) -> str:
        return f"{int(sec) // 60}:{int(sec) % 60:02d}"

    def start(self, name: str, total: int) -> None:
        self.cur, self.total, self.n = name, max(total, 1), 0
        self.begun = self.last = time.perf_counter()
        self._emit(force=True)

    def step(self, n: int = 1) -> None:
        self.n += n
        now = time.perf_counter()
        if self.tty or now - self.last >= 15.0:  # 15 s is short enough to reassure
            self.last = now
            self._emit()

    def _emit(self, force: bool = False) -> None:
        if self.cur is None:
            return
        el = time.perf_counter() - self.begun
        idx = self.order.index(self.cur) + 1 if self.cur in self.order else 1
        # Project from measured rate once there is one; fall back to the priced estimate.
        left = (
            el / self.n * (self.total - self.n)
            if self.n
            else max(self.expected.get(self.cur, {}).get("s", 0) - el, 0)
        )
        line = (
            f"  [{idx}/{len(self.order)}] {self.cur:<24} {self.n:>4}/{self.total:<4}"
            f" {self._clock(el)} elapsed, ~{self._clock(left)} left"
        )
        print(f"\r{line}   " if self.tty else line, end="" if self.tty else "\n", flush=True)

    def finish(self) -> None:
        if self.cur is None:
            return
        el = time.perf_counter() - self.begun
        est = self.expected.get(self.cur, {}).get("s")
        tail = f"  (estimated {self._clock(est)})" if est else ""
        if self.tty:
            print("\r" + " " * 96, end="\r")
        print(f"  {self.cur:<26} done in {self._clock(el)}{tail}", flush=True)
        self.cur = None


def checkpoint_dtype(repo_id: str) -> str:
    """The dtype the checkpoint is actually stored in, from the safetensors header.

    Upcasting a bf16 checkpoint to fp32 adds no information -- it doubles the memory and
    the compute for a reference that is meant to BE the checkpoint. config.json is not a
    reliable source (the 9B's torch_dtype is null); the tensor header always says.
    """
    import glob
    import struct

    try:
        from huggingface_hub import snapshot_download

        root = snapshot_download(repo_id, allow_patterns=["*.json"])
        files = sorted(glob.glob(str(Path(root) / "*.safetensors")))
        if not files:
            files = sorted(
                glob.glob(str(Path(root).parent / "**" / "*.safetensors"), recursive=True)
            )
        with open(files[0], "rb") as f:
            hdr = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        seen = {v["dtype"] for v in hdr.values() if isinstance(v, dict) and "dtype" in v}
        return (
            {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}.get(
                next(iter(seen)), "float32"
            )
            if len(seen) == 1
            else "float32"
        )
    except Exception:
        return "float32"


def _load_reference(repo_id: str, args, dtype: str | None = None):
    """The fp reference, in the checkpoint's own dtype unless --ref-dtype overrides it."""
    from ..models.architecture import get_architecture
    from .regression import _architecture_for

    dtype = dtype or args.ref_dtype or checkpoint_dtype(repo_id)
    print(f"  reference: {repo_id} as {dtype} on {args.ref_device}", flush=True)
    return (
        get_architecture(_architecture_for(repo_id))
        .load_pretrained(repo_id, dtype=getattr(torch, dtype), device=args.ref_device)
        .eval()
    )


def measure_rates(dev, ids: list[int]) -> dict:
    """Seconds per prefill block call and per decode step, measured on THIS artifact.

    Device only -- the reference terms come from reference_rates, because whether the
    reference is needed at all depends on a selection that cannot be priced without these.
    The calls double as the warm-up that discards a stale first device run.
    """
    impl, rt, hp, ctx = dev._impl, dev._runtime, dev._host_params, dev._context_len
    chunk = dev._chunk_len or len(ids)
    # Tile the longest document up to what the probe needs: the rates are a property of the
    # kernels and the shapes, not of the token values, and no corpus is guaranteed to hold a
    # document this long -- which is the whole reason the schedule check has to pack.
    need = 2 * chunk + 8
    ids = (ids * -(-need // max(len(ids), 1)))[:need]
    _ss.prefill_hidden(impl, rt, hp, ids[:chunk], ctx, chunk)  # discard: stale program
    t = time.perf_counter()
    for _ in range(2):
        _ss.prefill_hidden(impl, rt, hp, ids[: 2 * chunk], ctx, chunk)
    block = (time.perf_counter() - t) / 4  # 2 calls x 2 blocks each
    t = time.perf_counter()
    for i in range(2 * chunk, 2 * chunk + 8):
        _ss.decode_step(impl, rt, hp, ids[i], i, ctx)
    step = (time.perf_counter() - t) / 8
    # The all-positions head. A decode step's rate already contains its own single-token
    # head, but _row_logits runs one over EVERY position of the document, and that is the
    # term the causality estimate was missing -- it read 0:14 against 0:25 actual.
    hidden = _ss.prefill_hidden(impl, rt, hp, ids[:chunk], ctx, chunk)
    t = time.perf_counter()
    impl.compute_logits_seq(hidden[:, :chunk], hp, runtime=rt)
    head_pos = (time.perf_counter() - t) / chunk
    return {
        "block": block,
        "step": step,
        "head_pos": head_pos,
        "fwd_pos": 0.0,
        "stat_pos": 0.0,
        "chunk": chunk,
    }


def reference_rates(dev, ref, ids: list[int], chunk: int, ref_device: str) -> dict:
    """The two per-position terms an accuracy document owes outside the device.

    The accuracy checks are not device-bound: per document they also run an fp reference
    forward and a KL over [positions x vocab]. Neither is a device rate, and leaving them
    out is why accuracy-prefill was priced at 0:20 and took 1:38. Measured separately from
    the device rates so that the device ones can be had before deciding whether the
    reference is needed at all.
    """
    d = torch.tensor([ids[:chunk]], device=ref_device)
    lq = torch.from_numpy(np.asarray(dev._row_logits(ids[:chunk]))).to(ref_device)
    with torch.no_grad():
        _logits_of(ref(d))  # warm the reference
        t = time.perf_counter()
        lr = _logits_of(ref(d))[0]
        fwd = (time.perf_counter() - t) / chunk
    t = time.perf_counter()
    doc_stats(lr[:chunk], lq[:chunk], 1.0)
    return {"fwd_pos": fwd, "stat_pos": (time.perf_counter() - t) / chunk}


def noisy_reference(ref, doc, layer: int, eps: float, device: str, draw: int = 0):
    """The reference's logits with a seeded isotropic perturbation injected at every layer.

    Its KL against the clean reference is the model's own response to a known disturbance,
    so dividing the device's KL by it cancels the model's conditioning and leaves the
    quantizer's contribution -- the difference between "this position is fragile" and
    "this kernel is wrong".

    ALL layers, not one. Quantization perturbs every layer's output at roughly uniform
    RELATIVE magnitude, so a floor injected at a single layer measures a different process
    and, worse, makes the answer depend on which layer was picked: gain at layer 4 was 1.23
    where layer 16 gave 0.85 for the same positions, so the implied noise would have been a
    property of the choice as much as of the quantizer. Injecting everywhere removes the
    choice and makes eps mean "relative error per layer", which is directly what a
    quantizer produces. `layer >= 0` restores the single-layer behaviour for a sweep.

    Seeded from the tokens, the draw index and the layer, so every draw is reproducible and
    cacheable. Several draws are averaged: one is a single random vector, and a ratio
    against it is a ratio of two single draws -- so variable that a per-position threshold
    on it measures the draw rather than the kernel.
    """
    import hashlib

    base = ref.model if hasattr(ref, "model") else ref
    seed = (
        int(hashlib.sha1(np.asarray(doc.reshape(-1), np.int64).tobytes()).hexdigest()[:8], 16)
        + draw
    )
    gen = torch.Generator().manual_seed(seed)

    def hook(m, args_, out):
        h = out[0] if isinstance(out, tuple) else out
        n = torch.randn(h.shape, generator=gen, dtype=torch.float32).to(h.device, h.dtype)
        # Scaled to each ROW's norm, so eps is a relative perturbation at every position
        # regardless of how large that position's residual stream happens to be.
        n = n / n.norm(dim=-1, keepdim=True) * h.norm(dim=-1, keepdim=True) * eps
        return ((h + n,) + tuple(out[1:])) if isinstance(out, tuple) else h + n

    targets = [base.layers[min(layer, len(base.layers) - 1)]] if layer >= 0 else list(base.layers)
    handles = [m.register_forward_hook(hook) for m in targets]
    try:
        with torch.no_grad():
            return _logits_of(ref(doc.reshape(1, -1).to(device)))[0]
    finally:
        for h in handles:
            h.remove()


def fit_floor(dev, ref, docs, args, device: str) -> tuple[float, float]:
    """Calibrate the floor to THIS artifact: return (sigma*, baseline).

    Neither can be a default. sigma* is the perturbation at which the noise model
    reproduces this quantizer -- a property of the model AND the scheme, so a number fitted
    on one artifact mis-scales g_t on the next, silently. The baseline is what a held-out
    draw scores against the mean of the others; it sits BELOW 1 because per-position KL is
    right-skewed, and how far below depends on that skew, which is also model-dependent.
    Measured here at 0.85-0.88 on qwen3.5-9b-axq, stable across schemes -- but measured.

    sigma* is found by driving d(sigma) = median_t[KL_device/g_t] onto b(sigma), not onto
    1. Both are medians of per-position ratios: a ratio of medians is a different quantity
    and using one for the other has been the single most productive source of wrong answers
    in this file's history.
    """
    # Scored on the CPU: the calibration holds every document's reference AND device
    # logits for the whole sweep, which at 12 documents x 512 tokens x a 152k vocab is
    # 7.5 GB before a single draw is taken.
    kl = (
        lambda a, b: ((a.log_softmax(-1).exp() * (a.log_softmax(-1) - b.log_softmax(-1))).sum(-1))
        .double()
        .cpu()
        .numpy()
    )
    grid = sorted(args.gain_floor_grid)
    # Calibration draws are DECOUPLED from the run's. sigma* is one scalar taken as a
    # median over thousands of positions, so per-position draw noise averages out of it
    # entirely: measured over 200 resamples, going from 2 draws to 8 moved its spread by
    # nothing (36/37/38/36% at 2 docs, 24/26/25/22% at 4). Documents are what set it --
    # 2 docs 36%, 4 docs 24%, 6 docs 17%, 8 docs 13% -- because documents are the
    # independent unit. g_t in the main run is the opposite: a per-position mean, so its
    # precision is draw-limited and --gain-floor-draws governs it.
    k_draws = args.gain_floor_cal_draws
    seen: list[tuple[float, float, float]] = []
    per_doc: list[list[tuple]] = []  # kept for the interval, see below

    def evaluate(sig: float) -> None:
        num, den, fake = [], [], []
        for lr, lq, doc, n in docs:
            draws = np.stack(
                [
                    kl(
                        lr[:n],
                        noisy_reference(ref, doc, args.gain_floor_layer, sig, device, d)
                        .float()
                        .cpu()[:n],
                    )
                    for d in range(k_draws)
                ]
            )
            g = draws.mean(0)
            num.append(kl(lr[:n], lq[:n]))
            den.append(g)
            fake.append(
                kl(
                    lr[:n],
                    noisy_reference(ref, doc, args.gain_floor_layer, sig, device, _HELD_OUT)
                    .float()
                    .cpu()[:n],
                )
            )
        per_doc.append(list(zip(num, den, fake)))
        d_, g_, f_ = (np.concatenate(v) for v in (num, den, fake))
        ok = g_ > 1e-12
        b = float(np.median(f_[ok] / g_[ok]))
        d = float(np.median(d_[ok] / g_[ok]))
        seen.append((sig, b, d / max(b, 1e-9)))
        print(
            f"    sigma {sig * 100:.3g}%   baseline {b:.2f}   " f"device/baseline {_plain(d / b)}",
            flush=True,
        )

    for sig in grid:
        evaluate(sig)
    # The ratio falls monotonically in sigma, so a grid that does not straddle 1.0 never
    # measured the crossing -- it fits a line through three points and reads it off
    # outside its own data. The default grid is tuned to the AxQ stack and a scheme with
    # several times the per-layer error crosses above it, so step outward geometrically
    # until the crossing is contained. Each step is a full set of draws on every
    # document, which is why the count is capped rather than open-ended.
    for _ in range(args.gain_floor_expand):
        rank = sorted(range(len(seen)), key=lambda i: seen[i][0])
        lo, hi = seen[rank[0]], seen[rank[-1]]
        if lo[2] > 1.0 > hi[2]:
            break
        below = lo[2] <= 1.0
        edge = lo if below else hi
        nxt = lo[0] / 2 if below else hi[0] * 2
        print(
            f"    {edge[0] * 100:.3g}% is still "
            f"{'below' if below else 'above'} the crossing "
            f"(ratio {_plain(edge[2])}); extending to {nxt * 100:.3g}%",
            flush=True,
        )
        evaluate(nxt)
    rank = sorted(range(len(seen)), key=lambda i: seen[i][0])
    seen = [seen[i] for i in rank]
    per_doc = [per_doc[i] for i in rank]
    grid = [r[0] for r in seen]
    x, y = np.log([r[0] for r in seen]), np.log([r[2] for r in seen])
    star = float(
        np.exp(
            np.interp(0.0, y[::-1], x[::-1])
            if y[0] > 0 > y[-1]
            else np.polyval(np.polyfit(y, x, 1), 0.0)
        )
    )
    base = float(np.median([r[1] for r in seen]))  # stable in sigma; median is robust
    if not (grid[0] <= star <= grid[-1]):
        print(
            f"    WARNING sigma* {star:.3%} is EXTRAPOLATED outside "
            f"{grid[0]:.3%}-{grid[-1]:.3%}, which --gain-floor-expand "
            f"{args.gain_floor_expand} steps did not reach; raise it or set "
            f"--gain-floor-grid around {star:.3%}",
            flush=True,
        )
    # An interval from THIS run's documents, by resampling them and re-solving. sigma*
    # is the header's cross-artifact number and it was quoted to three significant
    # figures with a +-10% borrowed from a convergence study on a different run -- so
    # values 0.717 and 0.841 got compared as though the difference meant something.
    rng = np.random.default_rng(0)
    n_doc = len(docs)
    draws_star = []
    for _ in range(200):
        pick = rng.integers(0, n_doc, n_doc)
        ys = []
        for gi in range(len(seen)):
            num = np.concatenate([per_doc[gi][j][0] for j in pick])
            den = np.concatenate([per_doc[gi][j][1] for j in pick])
            fk = np.concatenate([per_doc[gi][j][2] for j in pick])
            m = den > 1e-12
            if not m.any():
                ys = []
                break
            bb = float(np.median(fk[m] / den[m]))
            ys.append(np.log(float(np.median(num[m] / den[m])) / max(bb, 1e-9)))
        if len(ys) != len(seen):
            continue
        yy = np.asarray(ys)
        draws_star.append(
            float(
                np.exp(
                    np.interp(0.0, yy[::-1], x[::-1])
                    if yy[0] > 0 > yy[-1]
                    else np.polyval(np.polyfit(yy, x, 1), 0.0)
                )
            )
        )
    ci = (
        [float(np.percentile(draws_star, 2.5)), float(np.percentile(draws_star, 97.5))]
        if len(draws_star) > 20
        else None
    )
    if ci:
        print(f"    sigma* {_ci(star, *ci, 100, '%')}/layer from {n_doc} documents", flush=True)
    else:
        print(f"    sigma* {star * 100:.3g}%/layer from {n_doc} documents", flush=True)
    return star, base, ci


def ref_cache_path(root, repo_id: str, dtype: str, ids: list[int]) -> Path:
    """Where this document's reference logits live.

    Keyed by the tokens themselves, so a corpus rebuilt under different flags still hits
    for the documents it shares, and a different checkpoint or dtype can never collide.
    """
    import hashlib

    h = hashlib.sha1(np.asarray(ids, np.int64).tobytes()).hexdigest()[:20]
    return Path(root) / f"{repo_id.replace('/', '_')}.{dtype}" / f"{h}.npy"


def cached_reference(path: Path | None, compute, device: str) -> torch.Tensor:
    """Reference logits for one document, computed once and kept.

    The corpus is seeded and the reference is fixed, so every run against a new artifact
    recomputes a bit-identical forward -- the largest single cost in an accuracy run, and
    the only reason it needs a GPU. Stored as float16: the values feed a log_softmax and a
    top-2 margin, neither of which resolves below fp16 at these magnitudes, and fp32 would
    double an already large cache.
    """
    if path is not None and path.exists():
        return torch.from_numpy(np.load(path)).to(device).float()
    with torch.no_grad():
        lr = compute()
    if path is None:
        return lr
    path.parent.mkdir(parents=True, exist_ok=True)
    half = lr.detach().to(torch.float16)
    tmp = path.with_suffix(".tmp.npy")  # never leave a half-written entry
    np.save(tmp, half.cpu().numpy())
    tmp.replace(path)
    # Return what a later run will read, not the fp32 it was computed at, so a cold cache
    # and a warm one give the same numbers rather than differing in the last digits.
    return half.to(device).float()


#: Distance-from-a-control-token buckets. A turn boundary is where the residual stream is
#: least ordinary -- it is the "no-op" position a Qwen-family attention sink parks magnitude
#: on -- so if the damage is a property of the POSITION rather than of the token being
#: predicted, it shows up here and not in the split by predicted token.
_DIST_BUCKETS = ((0, 1), (2, 7), (8, 31), (32, 1 << 30))


def cached_floor(path, compute, plr) -> dict:
    """A floor draw reduced to the only two things anything downstream reads.

    Every use of a draw is KL(reference || draw) at a position, or the draw's argmax
    there. Two numbers -- against a [tokens x vocab] block that is 250 MB at a 248k
    vocab. Caching the logits stored 60000x what the suite ever reads back, and since a
    draw is computed once and used once WITHIN a run, none of it paid for itself: one
    directory reached 212 GB of draws that were never read, across six fitted sigmas.

    Reduced here, at the point the logits exist, so they are never written and never
    held. That also retires the host-to-accelerator streaming the full blocks needed.
    """
    if path is not None and path.exists():
        d = np.load(path)
        # Shape-checked, because the cache key is unchanged from when this stored the
        # draw's LOGITS. An old [tokens x vocab] file would load without complaint and
        # hand back one token's logits as a per-position KL -- wrong numbers, no error.
        # Treat anything that is not the two-row form as a miss and overwrite it.
        if d.ndim == 2 and d.shape[0] == 2:
            return {"kl": d[0], "argmax": d[1].astype(np.int64)}
    lg = compute().float()
    out = {
        "kl": (plr.exp() * (plr - lg.log_softmax(-1))).sum(-1).double().cpu().numpy(),
        "argmax": lg.argmax(-1).cpu().numpy(),
    }
    del lg
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, np.stack([out["kl"], out["argmax"].astype(np.float64)]))
        tmp.replace(path)
    return out


def token_strata(
    lr, lq, ids: list[int], special: set, conf_margin: float, floor: list | None = None, fake=None
) -> dict:
    """Per-position counts split by what the reference wanted, and by where the position is.

    The worst-token list is selected BY being worst, so it can show that control tokens are
    over-represented among the failures while saying nothing about whether they fail more
    OFTEN than anything else. This is the denominator: every position classified, so the
    comparison is a rate against a rate.
    """
    plr, plq = lr.float().log_softmax(-1), lq.float().log_softmax(-1)
    kl = (plr.exp() * (plr - plq)).sum(-1).double().cpu().numpy()
    # A draw arrives already reduced -- see cached_floor. Nothing here ever needed its
    # logits, which is why caching them was 60000x more than it read back.
    top = lr.float().argmax(-1).cpu().numpy()
    klf = klf_max = floor_flips = klfake = None
    if floor:
        draws = np.stack([f["kl"] for f in floor])
        klf, klf_max = draws.mean(0), draws.max(0)
        if fake is not None:
            klfake = fake["kl"]
        # Does a RANDOM perturbation of the reference, of the same size, also move the
        # argmax here? This is the question endorsement was a heuristic stand-in for, and
        # it needs no threshold and no assumption about which destinations are plausible:
        # a flip that noise reproduces is the position's doing, one it never reproduces is
        # the device's.
        floor_flips = np.zeros(len(kl), dtype=np.int64)
        for f in floor:
            floor_flips += f["argmax"] != top
    t2 = lr.float().topk(2, -1).values
    margin = (t2[:, 0] - t2[:, 1]).double().cpu().numpy()
    chose = lq.float().argmax(-1)
    flip = chose.cpu().numpy() != top
    n = len(kl)

    # How much probability the reference gave the device's pick. DESCRIPTIVE only: it
    # reads one point of one distribution, so a device whose mass is smeared everywhere
    # still scores well as long as its argmax lands somewhere the reference liked.
    endorse = plr.gather(1, chose[:, None]).squeeze(1).exp().double().cpu().numpy()

    # How surprised the REFERENCE itself was by the true next token, in nats. Computable
    # without the device, and it splits the two cases a raw KL conflates: the device
    # breaking a position the model had right, and the two of them differing where the
    # model was already lost. The largest divergence in the 9B run sat at a position the
    # reference got wrong by 10.65 nats; the largest where it was RIGHT was 5x smaller.
    nxt = np.asarray(ids[1 : n + 1], dtype=np.int64)
    m = len(nxt)
    surprise = np.full(n, np.nan)
    chose_np, truth_pad, m_truth = chose.cpu().numpy(), None, None
    if m:
        surprise[:m] = (
            -plr[:m]
            .gather(1, torch.from_numpy(nxt).to(plr.device)[:, None])
            .squeeze(1)
            .double()
            .cpu()
            .numpy()
        )
        truth_pad = np.full(n, -1, dtype=np.int64)
        truth_pad[:m] = nxt
        m_truth = True

    at = np.array([i for i, t in enumerate(ids[:n]) if t in special], dtype=np.int64)
    dist = np.abs(np.arange(n)[:, None] - at[None, :]).min(1) if at.size else np.full(n, 1 << 30)
    want = np.isin(top, list(special))

    out: dict = {}

    def add(key, m):
        if not m.any():
            return
        # The per-position values, not just their sum. A stratum of a few hundred
        # positions has a heavy enough tail that ONE event was 57% of its mean, which
        # makes a mean ratio useless as a comparator -- and was how a prefill-vs-decode
        # test came to compare one token through three legs.
        cf = m & (margin > conf_margin) & flip
        out[key] = {
            "n": int(m.sum()),
            "kl": kl[m].astype(np.float32),
            "conf_n": int((m & (margin > conf_margin)).sum()),
            "conf_flip": int(cf.sum()),
            "endorsed": int((cf & (endorse >= 0.05)).sum()),
        }
        if floor_flips is not None:
            # Confident flips the floor reproduces (the position flips under noise) and
            # confident flips it never does (only the device moves it).
            out[key]["flip_noise_too"] = int((cf & (floor_flips > 0)).sum())
            out[key]["flip_device_only"] = int((cf & (floor_flips == 0)).sum())
        if m_truth is not None:
            out[key]["flip_won"] = int((cf & (chose_np == truth_pad)).sum())
            out[key]["flip_lost"] = int((cf & (top == truth_pad)).sum())
        if klf is not None:
            out[key]["kl_floor"] = klf[m].astype(np.float32)
            # Beats EVERY draw: a rank test, so it is scale-free and has an exact null of
            # 1/(draws+1). A fixed multiple of the floor cannot work here -- strata differ
            # by 300x in KL, and the rate it produced ordered almost perfectly by stratum
            # magnitude rather than by anything about the kernel.
            out[key]["beats_all"] = int((kl[m] > klf_max[m]).sum())
            out[key]["draws"] = len(floor)
        if klfake is not None:
            out[key]["kl_fake"] = klfake[m].astype(np.float32)

    add("predicts_control", want)
    add("predicts_ordinary", ~want)
    # Only the first of these is unambiguously the artifact's problem.
    ok = ~np.isnan(surprise)
    add("ref_right", ok & (surprise < 0.1))
    add("ref_unsure", ok & (surprise >= 0.1) & (surprise < 2.0))
    add("ref_wrong", ok & (surprise >= 2.0))
    for lo, hi in _DIST_BUCKETS:
        add(f"dist_{lo}_{hi if hi < (1 << 30) else 'inf'}", (dist >= lo) & (dist <= hi))
    return out


def merge_strata(rows: list[dict], eps: float | None = None) -> dict:
    """Pool the per-position values, then form the statistics.

    Reports the MEDIAN beside the mean, and the mean with its single largest position
    removed. On these strata the mean is not a usable comparator: one position was 46% of
    the control mean in the prefill leg and 57% in decode, so two legs' means differed by
    2x purely because they weighted the same token differently.
    """
    keys = {k for r in rows for k in r}
    out = {}
    for k in sorted(keys):
        hit = [r[k] for r in rows if k in r]
        kl = np.concatenate([h["kl"] for h in hit]).astype(np.float64)
        n, cn = sum(h["n"] for h in hit), sum(h["conf_n"] for h in hit)
        cf = sum(h["conf_flip"] for h in hit)
        lo, hi = clopper_pearson(cf, max(cn, 1))
        won, lost = (sum(h.get(x, 0) for h in hit) for x in ("flip_won", "flip_lost"))
        ends = sum(h.get("endorsed", 0) for h in hit)
        # Only the legs with a noise floor can grade a flip. The phase contrast has no
        # reference at all, so its confident flips are unclassifiable -- summing them
        # with .get(x, 0) reported "not measured" as a measured zero, and the three
        # counts in the report then could not add up.
        graded = [h for h in hit if "flip_device_only" in h]
        fnt, fdo = (sum(h[x] for h in graded) for x in ("flip_noise_too", "flip_device_only"))
        trimmed = (kl.sum() - kl.max()) / max(len(kl) - 1, 1) if len(kl) > 1 else 0.0
        out[k] = {
            "n": n,
            "kl_mnats": 1e3 * float(kl.mean()),
            "kl_median": 1e3 * float(np.median(kl)),
            "kl_trimmed": 1e3 * float(trimmed),
            "kl_max": 1e3 * float(kl.max()),
            "top1_share": float(kl.max() / kl.sum()) if kl.sum() else 0.0,
            # Rates, not moments. The right summary for a bimodal stratum: one
            # position was 57% of a mean here, and no moment survives that.
            "over_1_mnat": float((kl > 1e-3).mean()),
            "over_10_mnat": float((kl > 1e-2).mean()),
            "over_100_mnat": float((kl > 1e-1).mean()),
            "conf_n": cn,
            "conf_flip": cf,
            "flip_ci": [lo, hi],
            "flip_rate": (cf / cn) if cn else None,
            # THE discriminator: a confident flip that a same-sized random
            # perturbation of the reference also produces is the position flipping,
            # not the kernel. One that noise never produces is the device's own.
            **(
                {
                    "flip_noise_too": fnt,
                    "flip_device_only": fdo,
                    "conf_flip_graded": sum(h["conf_flip"] for h in graded),
                }
                if graded
                else {}
            ),
            "flip_endorsed": ends,  # descriptive; see token_strata
            "flip_won": won,
            "flip_lost": lost,
        }
        if all("kl_floor" in h for h in hit):
            f = np.concatenate([h["kl_floor"] for h in hit]).astype(np.float64)
            # MEDIAN of per-position ratios, matching what fit_floor drives to the
            # baseline, and positions whose floor is near zero are dropped rather than
            # allowed to explode the ratio. Reporting a ratio-of-sums here while
            # calibrating on a median-of-ratios left the ordinary stratum reading 0.5-0.6
            # on a correctly calibrated floor -- the statistic has to be the same on
            # both sides.
            ok_f = f > 1e-12
            raw = float(np.median(kl[ok_f] / f[ok_f])) if ok_f.any() else None
            out[k]["floor_mnats"] = 1e3 * float(f.mean())
            # The baseline is computed in the SAME statistic it normalises -- a median
            # of per-position ratios, matching `raw` -- because a held-out draw does not
            # score 1 against the mean of its siblings (KL is right-skewed) and because
            # mixing the two statistics is the exact error that has produced most of the
            # wrong answers here.
            if all("kl_fake" in h for h in hit) and raw is not None:
                fk = np.concatenate([h["kl_fake"] for h in hit]).astype(np.float64)
                base = float(np.median(fk[ok_f] / f[ok_f])) if ok_f.any() else None
                out[k]["excess_baseline"] = base
                out[k]["excess"] = (raw / base) if base else None
                out[k]["excess_raw"] = raw
                # An interval, because excess is the header's magnitude number and a
                # figure meant for comparison across models without one is not
                # comparable: two artifacts differing by less than either's uncertainty
                # read as different. Resampled by DOCUMENT, like every other interval
                # here, since positions within one are anything but independent.
                if base:
                    per = [
                        (
                            h["kl"][h["kl_floor"] > 1e-12],
                            h["kl_floor"][h["kl_floor"] > 1e-12],
                            h["kl_fake"][h["kl_floor"] > 1e-12],
                        )
                        for h in hit
                    ]
                    per = [x for x in per if len(x[0])]
                    if len(per) > 1:

                        def _ex(g):
                            a = np.concatenate([x[0] for x in g])
                            b = np.concatenate([x[1] for x in g])
                            c = np.concatenate([x[2] for x in g])
                            bb = float(np.median(c / b))
                            return float(np.median(a / b)) / bb if bb else float("nan")

                        lo, hi = bootstrap(per, _ex, 2000)
                        out[k]["excess_ci"] = [lo, hi]
            else:
                out[k]["excess"] = raw
            # NO IMPLIED-NOISE FIGURE. eps*sqrt(excess) would convert excess into an
            # absolute "the quantizer behaves like X% perturbation", which is the number
            # you actually want and which compares quantizers across models -- but it
            # needs KL ~ eps^2, and that was MEASURED AND FAILED on this stack: floors at
            # eps 0.25/0.5/1/2% fit an exponent of 0.94, and the implied figure ranged
            # 0.311%..0.909% over that 8x sweep. The cause is that a bf16 reference
            # resolves only 2^-8 = 0.39% relatively, so the small-eps floors have their
            # noise rounded away while the large-eps ones leave the small-perturbation
            # regime -- there is no clean band. An fp32 reference, or bisecting for eps*
            # directly, would fix it. `excess` itself is unaffected: it is a ratio at one
            # fixed eps and assumes no exponent.
            dr = hit[0].get("draws", 0)
            if dr:
                beats = sum(h["beats_all"] for h in hit)
                null = 1.0 / (dr + 1)
                blo, bhi = clopper_pearson(beats, max(n, 1))
                out[k]["beats_all_rate"] = beats / max(n, 1)
                out[k]["beats_all_null"] = null
                out[k]["beats_all_ci"] = [blo, bhi]
                out[k]["beats_all_sig"] = bool(blo > null)
    return out


#: Covariates split by what an effect in them would MEAN. A kernel or masking bug is
#: structural -- it tracks geometry the tokens know nothing about. A weak quantization
#: scheme tracks token statistics instead. Which family carries the excess is the
#: attribution, which is why they are fitted together rather than as separate tables:
#: control-token positions carry a raw crest of 33.1 against ordinary's 24.9, so the two
#: families are confounded in the data and marginal tables would credit either.
#: `step` and `handoff_pad` exist only on the decode leg -- covariate_fit takes whatever
#: the record carries. The decode leg is the more likely home for a kernel bug: a
#: different kernel entirely, plus the prefill handoff that two of this file's retracted
#: findings lived on.
#: How the tokens were FED, described the way a reader would describe it rather than as
#: modular arithmetic on the chunking. The three these replace -- pos_mod_chunk,
#: pad_of_chunk, handoff_pad -- were expressions nobody would ask for who had not
#: already suspected a padding bug, and one of them (pad < conv window) was literally
#: the trigger condition of a defect this suite had already found once. A covariate set
#: shaped around a known defect finds that defect and reports nothing about the next
#: one. These ask only "did the way we fed the device matter", which is the thing the
#: suite varies and the question it can actually answer.
_STRUCTURAL = ("clean_chunk", "pos_frac", "step", "clean_handoff")
#: log_crest sits here because the claim it tests is a SCHEME claim -- "the quantizer is
#: weak where activations are outlier-dominated" -- but it is a property of the position's
#: computation rather than of the token, so it straddles the two families. One more reason
#: to fit them jointly.
_TOKEN_STAT = ("entropy", "margin", "is_control", "log_crest")


#: Token classes the suite tries to say something about, and the defect each exists to
#: catch. A class is a predicate over the per-position record, and a position belongs to
#: every class that matches it -- which is why these are COVERAGE counts and the analysis
#: is a joint fit. A class applies to a leg exactly when that leg's record carries the
#: columns it needs, so decode-only classes need no separate wiring.
#:
#: Both targets are derived, not picked. DOCUMENTS because they are the cluster unit and
#: 4000 positions in one document is n=1: the sigma* convergence study put the p10-p90
#: spread of a median-of-ratios at 36/24/17/13% for 2/4/6/8 documents, so 8 is where a
#: ~1.4x excess becomes callable. POSITIONS from the rank test, whose null is
#: 1/(draws+1) = 25% at the default 3 draws: resolving a 10-point departure at two
#: standard errors needs ~75, and 200 leaves room for the median-ratio excess beside it.
_Class = collections.namedtuple(
    "_Class", "name needs predicate positions documents catches pairs_with", defaults=(None,)
)

_CLASSES = (
    _Class(
        "first_step_ragged",
        {"step", "clean_handoff"},
        lambda r: (r["step"] == 0) & (r["clean_handoff"] == 0),
        200,
        8,
        "state carried wrong across a handoff that did not land on a boundary",
    ),
    # A CONTROL, so its target tracks the class it controls rather than standing alone.
    # Sized independently it is a black hole -- one sample per document, so 200 means
    # 200 documents -- and the allocator either starves everything else chasing it or
    # gives up and leaves the control at one, which is where it sat.
    _Class(
        "first_step_clean",
        {"step", "clean_handoff"},
        lambda r: (r["step"] == 0) & (r["clean_handoff"] == 1),
        200,
        8,
        "the control for first_step_ragged; without it the handoff is unattributable",
        "first_step_ragged",
    ),
    _Class(
        "decode_early",
        {"step"},
        lambda r: r["step"] < 4,
        200,
        8,
        "a handoff transient that decays over the first few steps",
    ),
    _Class(
        "decode_settled",
        {"step"},
        lambda r: r["step"] >= 32,
        200,
        8,
        "drift that accumulates with decode length instead of decaying",
    ),
    _Class(
        "in_ragged_chunk",
        {"clean_chunk"},
        lambda r: r["clean_chunk"] == 0,
        200,
        8,
        "a chunk that carried filler rather than only real tokens",
    ),
    _Class(
        "chunk_edge",
        {"chunk_offset"},
        lambda r: r["chunk_offset"] >= r["chunk_offset"].max() - 3,
        200,
        8,
        "tiling or attention masking at a chunk boundary",
    ),
    _Class(
        "chunk_start",
        {"chunk_offset"},
        lambda r: r["chunk_offset"] < 4,
        200,
        8,
        "carried state entering a chunk: conv window, recurrent state, KV base",
    ),
    # padded_chunk_edge is GONE. It was pad < conv-window -- the trigger condition of a
    # defect this suite had already found and fixed -- so it tested for one bug rather
    # than describing a situation the device gets into.
    _Class(
        "predicts_control",
        {"is_control"},
        lambda r: r["is_control"] > 0.5,
        200,
        8,
        "a quantizer that damages turn boundaries and stop tokens specifically",
    ),
    # Cut at MARGIN_BANDS edges, so these populations stay comparable across corpora
    # for the same reason the band table's do.
    _Class(
        "near_tie",
        {"margin"},
        lambda r: r["margin"] < MARGIN_BANDS[2],
        200,
        8,
        "positions where a small perturbation can change the decoded token",
    ),
    _Class(
        "confident",
        {"margin"},
        lambda r: r["margin"] > MARGIN_BANDS[4],
        200,
        8,
        "positions that must NOT move; a flip here is damage, not disagreement",
    ),
    _Class(
        "outlier_dominated",
        {"log_crest"},
        lambda r: r["log_crest"] >= np.quantile(r["log_crest"], 0.9),
        200,
        8,
        "int8 resolution lost to a massive activation in the residual stream",
    ),
)


#: One call into the device. A prefill hands the graph `n` tokens at once and the device
#: chunks them internally FROM THE CALL'S BASE, so a call that is not a whole number of
#: chunks pads its last one; a decode takes `n` single-token steps. `score` is whether the
#: logits are wanted -- the lm_head is a host matmul and skipping it over a prefix the run
#: never compares is most of what makes the decode leg affordable.
_Step = collections.namedtuple("_Step", "kind n score", defaults=(True,))


def schedule_record(doc: int, schedule, chunk: int | None, total: int) -> dict:
    """The structural columns each scored position of a schedule would carry, per leg.

    A schedule is what the suite actually varies; a document is only the token supply.
    Deriving the class geometry from the schedule rather than from the document's length
    is what lets ONE document carry several handoffs: `step` restarts at every prefill,
    so a prefill/decode alternation yields a first-decode-step sample per transition
    instead of one per document -- which is the whole reason that class cost 200
    documents and had to be priced as unreachable.
    """
    ch = chunk or total or 1
    pre: dict = {k: [] for k in ("doc", "chunk_offset", "pos_frac", "clean_chunk")}
    dec: dict = {k: [] for k in ("doc", "step", "clean_handoff", "chunk_offset")}
    base, last_prefill = 0, None
    for st in schedule:
        idx = np.arange(st.n)
        if st.kind == "prefill":
            if st.score:
                # Was this position's chunk entirely real tokens, or did it carry
                # filler? One bit, and it says what it means without the reader
                # knowing how the device chunks a call.
                clean = np.ones(st.n)
                clean[(st.n // ch) * ch :] = float((-st.n) % ch == 0)
                pre["doc"].append(np.full(st.n, doc))
                # Kept for the chunk_edge / chunk_start CLASSES, which bucket it
                # correctly. It is not a covariate: the offset is cyclic, so a linear
                # coefficient on it asks a question the geometry cannot answer.
                pre["chunk_offset"].append((idx % ch).astype(float))
                pre["pos_frac"].append((base + idx) / max(total - 1, 1))
                pre["clean_chunk"].append(clean)
            last_prefill = st.n
        elif st.score:
            dec["doc"].append(np.full(st.n, doc))
            dec["step"].append(idx.astype(float))
            # Did the prefill call this run continues from end on a chunk boundary?
            dec["clean_handoff"].append(
                np.full(st.n, float(last_prefill is not None and (-last_prefill) % ch == 0))
            )
            dec["chunk_offset"].append(((base + idx) % ch).astype(float))
        base += st.n
    join = lambda c: (
        {k: np.concatenate(v) for k, v in c.items()} if any(len(v) for v in c.values()) else None
    )
    return {"prefill": join(pre), "decode": join(dec)}


def default_schedule(length: int, chunk: int | None, args, handoff: int | None = None) -> list:
    """One prefill up to the handoff, then the decode tail -- everything scored.

    A position is scored ONCE, by whichever call produced it, so the prefill and decode
    records partition the document instead of the suite prefilling it twice. The second
    pass used to compute a hidden state at every position and throw it away.
    """
    span = decode_span(length, chunk, args.decode_tail, args.decode_align, handoff)
    if span is None or length <= args.decode_tail:
        return [_Step("prefill", length)]
    p0, m = span
    return [_Step("prefill", p0), _Step("decode", m)]


#: Positions and documents each contrast wants. The magnitude ones are derived as the
#: class targets are -- documents because they are the cluster unit, positions from the
#: rank test's own null. determinism asks for three documents and no position target at
#: all: its response is exact, so one violation is already a defect and depth buys
#: nothing. Every contrast costs a WHOLE extra pass over the document, so all of them
#: are capped rather than run everywhere.
_CONTRAST_TARGET = {"phase": (200, 8), "ragged": (200, 8), "determinism": (0, 3)}


def ragged_prefill(length: int, chunk: int) -> list:
    """The same tokens, fed as prefill calls that END MID-CHUNK.

    The pad sweep as a schedule. Every call after the first starts at a base the clean
    route never used, so the two are entitled to differ from there on -- and before it
    they fed identical chunks and must agree BIT FOR BIT. That exact half is the most
    sensitive detector in the suite: on an injected state fault it fires at 1e-9, where
    rel L2 is 1.7e-08 and the KL is still 0.00.

    It STARTS with whole chunks on purpose. The two routes have to share an entitled
    prefix or there is nothing for the exact response to sample -- go ragged from the
    first call and every position is entitled to differ, and the check measures nothing
    while looking like it ran.

    Deterministic in the length, so a pinned selection stays reproducible.
    """
    head = max(chunk, (length // 2 // chunk) * chunk)
    out, at, wide = [_Step("prefill", min(head, length))], min(head, length), False
    while at < length:
        n = min(chunk + (1 if wide else -1), length - at)
        out.append(_Step("prefill", max(n, 1)))
        at += max(n, 1)
        wide = not wide
    return out


def contrast_plan(length: int, chunk: int | None, args) -> dict:
    """Named second schedules a document could carry, and what each one answers.

    phase        the device's PREFILL answer where the primary decoded. Magnitude only:
                 the two kernels are different algorithms and are not owed agreement.
    ragged       the same tokens split across calls that end mid-chunk. Carries the
                 EXACT response -- positions both routes fed in the same chunk at the
                 same base -- and the pad effect after it.
    determinism  the primary again. Every position is entitled to be identical, so any
                 difference is nondeterminism or a stale program.
    """
    out = {"phase": contrast_schedule(length, chunk)}
    if chunk and length > 2 * chunk:
        out["ragged"] = ragged_prefill(length, chunk)
    return out


def provenance(sched, chunk: int | None, total: int) -> list:
    """What computation produced each position: (kind, chunk base, real tokens in it).

    Two schedules are ENTITLED to differ at a position only where these tags differ. Where
    they match, the device was handed the same tokens in the same chunk at the same base
    and performed literally the same arithmetic, so the outputs must be bit-identical --
    no tolerance, no interval, one difference is a defect. That is a different kind of
    answer from "how much did it diverge", and it cannot be regressed: the correct value
    is exactly zero and log(0) is not a number.
    """
    ch = chunk or total or 1
    tags: list = [None] * total
    at = 0
    for st in sched:
        if st.kind == "prefill":
            for c0 in range(0, st.n, ch):
                real = min(ch, st.n - c0)
                for j in range(real):
                    if at + c0 + j < total:
                        tags[at + c0 + j] = ("prefill", at + c0, real)
        else:
            for j in range(st.n):
                if at + j < total:
                    tags[at + j] = ("decode", at + j, 1)
        at += st.n
    return tags


def exact_gap(la, pa, lb, pb, ta: list, tb: list) -> dict:
    """Both responses for one pair of schedules, split by what each position is owed.

    ENTITLED positions -- fed in the same chunk at the same base, so the arithmetic was
    identical -- must be bit-equal. Counted, never averaged; one difference is a defect.

    The rest are owed nothing: a different chunking legitimately reassociates, so there
    the answer is a magnitude and it belongs to the covariates, not to a gate. Keeping
    both is what stops the split being a loss -- the exact half cannot see a fault that
    only corrupts state AFTER the routes diverge, which is where a pad fault lives, and
    the magnitude half cannot tell a defect from reassociation.
    """
    rows = {int(p): i for i, p in enumerate(pa)}
    bad = n = after = differ = 0
    num = den = 0.0
    for j, q in enumerate(pb):
        i = rows.get(int(q))
        if i is None or ta[int(q)] is None:
            continue
        if ta[int(q)] == tb[int(q)]:
            n += 1
            bad += int(bool((la[i] != lb[j]).any()))
        else:
            d = np.asarray(la[i], np.float64) - np.asarray(lb[j], np.float64)
            num += float((d**2).sum())
            den += float((np.asarray(la[i], np.float64) ** 2).sum())
            differ += int(bool(d.any()))
            after += 1
    # differ_after is DESCRIPTIVE, never a gate: a different chunking reassociates, so
    # on real silicon every position after the divergence differs (the 9B: 768 of 768
    # on a correct build). It is still the most sensitive thing here by orders of
    # magnitude -- it moves on an injected fault three decades below where the relative
    # magnitude does -- so it is reported and read against the clean run.
    return {
        "bad": bad,
        "n": n,
        "n_after": after,
        "differ_after": differ,
        "rel_after": (num / den) ** 0.5 if den else 0.0,
    }


def contrast_schedule(length: int, chunk: int | None) -> list:
    """One whole-document prefill, to read the device's PREFILL answer everywhere.

    The phase contrast compares the device against ITSELF, so quantization cancels and
    the floor is zero rather than irreducible -- which is where its sensitivity for
    state faults comes from, and why it localised this artifact's handoff defect at
    98.6% of the decode divergence when the covariate fit could only call it likely.
    """
    return [_Step("prefill", length)]


def candidate_schedules(length: int, chunk: int | None, args) -> list:
    """Candidate decode-leg schedules for one document.

    A handoff is a TRANSITION, not a property of a document, so a schedule with k of
    them yields k first-decode-step samples where the single-tail shape yields one --
    which is the whole reason that class cost a document per sample and had to be priced
    unreachable. Short runs make those samples cheap and starve the settled-drift class,
    which needs steps past 32, so both shapes are offered and the allocator buys whatever
    mix its targets ask for.

    The dense shapes hold their handoff pad FIXED across turns, so a row still has one
    well-defined alignment and the aligned pad-0 shape is a genuine control for the
    padded ones at the same cost.
    """

    def close(sched):
        """Score every position: a prefill segment's logits are wanted too, and the
        tokens a shape leaves over become one last scored call rather than going
        unmeasured."""
        rest = length - sum(st.n for st in sched)
        if rest > 0:
            sched = sched + [_Step("prefill", rest)]
        return [_Step(st.kind, st.n, True) for st in sched]

    out = [[_Step("prefill", length)]]
    if length <= args.decode_tail:
        return out
    span = decode_span(length, chunk, args.decode_tail, args.decode_align)
    if span is not None:
        out.append(close([_Step("prefill", span[0]), _Step("decode", span[1])]))
    h = aligned_handoff(length, chunk, args.decode_tail)
    if h is not None:
        out.append(close([_Step("prefill", h), _Step("decode", length - h)]))
    if not chunk:
        return out
    # The pad VARIES across turns, cycling 0, 1, chunk//2. Holding it fixed gave each
    # document one well-defined alignment, which suited a per-row aligned-vs-padded
    # split that no longer exists -- and it left handoff_pad with zero within-document
    # variance, so its coefficient was identified by comparing 64 documents rather than
    # 1115 positions. Varying it also lets ONE document carry both
    # decode_step1_after_pad and its aligned control, paired within the document
    # instead of across the corpus.
    pads = (0, 1, chunk // 2)
    for run_len in sorted({4, args.decode_tail}):
        turn = lambda q: (_Step("prefill", max(chunk - q, 1)), _Step("decode", run_len))
        per = sum(max(chunk - q, 1) + run_len for q in pads) / len(pads)
        turns = int(length // per)
        if run_len < 1 or turns < 2:
            continue  # one turn IS the single-handoff shape
        sched, at = [], 0
        for t in range(turns):
            steps = turn(pads[t % len(pads)])
            if at + sum(x.n for x in steps) > length:
                break
            sched += list(steps)
            at += sum(x.n for x in steps)
        if sum(1 for x in sched if x.kind == "decode") >= 2:
            out.append(close(sched))
    return out


def _take(t: torch.Tensor, pos: np.ndarray) -> torch.Tensor:
    """Rows `pos` of a [tokens x vocab] block, as a VIEW wherever that is possible.

    Fancy indexing copies. At a 152k vocab one copy is ~300 MB, and the run holds the
    reference plus a floor draw per --gain-floor-draws, so indexing each of them more
    than once is gigabytes and an out-of-memory part way through a document. Every
    single-handoff schedule scores a contiguous range, so the view covers the common
    case outright.
    """
    if len(pos) and int(pos[-1]) - int(pos[0]) == len(pos) - 1:
        return t[int(pos[0]) : int(pos[-1]) + 1]
    return t[torch.from_numpy(np.ascontiguousarray(pos)).to(t.device)]


def run_schedule(dev, ids: list[int], schedule) -> dict:
    """Execute a schedule on the device; logits, crest and positions for each scored leg.

    The first prefill starts the sequence, which resets the carried state; later prefills
    continue it at their absolute position through the same call the chat routes use, and
    decode steps advance one token. Writing that once is what makes a prefill/decode
    alternation cost nothing to express -- and it keeps every check making the device
    calls the same way, which is where the state-reset bugs have always lived.
    """
    impl, rt, hp, ctx = dev._impl, dev._runtime, dev._host_params, dev._context_len
    total = sum(st.n for st in schedule)
    if total > ctx:
        raise ValueError(
            f"schedule spans {total} tokens, over the artifact's context "
            f"{ctx}; truncate the document rather than the schedule, or the "
            f"positions stop lining up with the reference"
        )
    legs: dict = {
        k: {"logits": [], "crest": [], "pos": [], "hidden": []} for k in ("prefill", "decode")
    }
    at, started = 0, False
    for st in schedule:
        if st.kind == "prefill":
            seg = ids[at : at + st.n]
            if started:
                h = state_hygiene._ingest(dev, seg, at)
            else:
                h = _ss.prefill_hidden(impl, rt, hp, seg, ctx, dev._chunk_len)
                started = True
            if st.score:
                h = np.asarray(h)[:, : len(seg)]
                flat = h.reshape(h.shape[1], -1).astype(np.float64)
                # The device's own output, kept for the exact responses. Comparing
                # LOGITS there loses the sensitivity: the host lm_head is a projection
                # and it rounds away differences the device really made -- an injected
                # state fault is invisible in the logits three decades below where the
                # hidden state still shows it. At a 4096-wide residual stream this is
                # 60x smaller than the logits it sits beside.
                legs["prefill"]["hidden"].append(flat.astype(np.float32))
                legs["prefill"]["logits"].append(
                    np.asarray(impl.compute_logits_seq(h, hp, runtime=rt)).reshape(len(seg), -1)
                )
                legs["prefill"]["crest"].append(
                    np.abs(flat).max(1) / np.sqrt(np.maximum((flat**2).mean(1), 1e-30))
                )
                legs["prefill"]["pos"].append(np.arange(at, at + len(seg)))
        else:
            for j in range(st.n):
                h = np.asarray(
                    rt.run(
                        impl._decode_graph_name(),
                        _ss.step_inputs(impl, hp, ids[at + j], at + j, ctx),
                    )
                )
                if not st.score:
                    continue
                f = h.reshape(-1).astype(np.float64)
                legs["decode"]["logits"].append(
                    np.asarray(impl.compute_logits(h, hp, runtime=rt)).reshape(-1)
                )
                legs["decode"]["crest"].append(
                    float(np.abs(f).max() / np.sqrt(max((f**2).mean(), 1e-30)))
                )
            if st.score:
                legs["decode"]["pos"].append(np.arange(at, at + st.n))
        at += st.n
    out = {}
    for leg, v in legs.items():
        if not v["pos"]:
            out[leg] = None
            continue
        # A prefill call yields [tokens, vocab]; a decode step yields one row each.
        stack = np.concatenate if leg == "prefill" else np.stack
        out[leg] = {
            "logits": stack(v["logits"]),
            "crest": np.concatenate([np.atleast_1d(c) for c in v["crest"]]),
            "pos": np.concatenate(v["pos"]),
            "hidden": np.concatenate(v["hidden"]) if v["hidden"] else None,
        }
    return out


def structural_record(
    doc: int, length: int, chunk: int | None, args, handoff: int | None = None
) -> dict:
    """The structural columns of one document's per-position record, per leg.

    A thin naming of the two schedules the accuracy legs run, so the allocator can
    forecast class membership from a length before the device runs. The geometry itself
    lives in schedule_record -- one implementation, so a forecast cannot disagree with
    the measurement it predicts, and so the legs gain nothing to drift from once they
    take schedules that do more than one handoff.
    """
    return schedule_record(doc, default_schedule(length, chunk, args, handoff), chunk, length)


def forecast_coverage(order, chunk: int | None, args) -> dict:
    """Class coverage this selection WOULD get, from document lengths alone.

    Only the structural classes: whether a position is a near tie or outlier-dominated
    is a property of the content and cannot be known before the forward runs. Those are
    filled by tokens and have never been the classes that come up empty -- the ones that
    do are geometric, which is exactly the half this can see.
    """
    legs: dict = {"prefill": [], "decode": []}
    for i, entry in enumerate(order):
        d = entry[1]
        sched = (
            entry[2][0][1]
            if len(entry) > 2 and entry[2]
            else default_schedule(int(d.numel()), chunk, args)
        )
        rec = schedule_record(i, sched, chunk, int(d.numel()))
        for leg in legs:
            if rec[leg] is not None:
                legs[leg].append(rec[leg])
    out = {}
    for leg, recs in legs.items():
        if recs:
            out[leg] = class_coverage({k: np.concatenate([r[k] for r in recs]) for k in recs[0]})
    return out


def class_coverage(rec: dict) -> list[dict]:
    """Positions and documents each declared class got, against what it needs.

    Reported whether or not the floor ran, because coverage is a property of the DESIGN:
    a class nothing populated is a class this run never tested, and that has to read
    differently from one that was tested and came back clean.
    """
    got = {}
    for c in _CLASSES:
        if c.needs <= set(rec):
            m = np.asarray(c.predicate(rec))
            got[c.name] = (int(m.sum()), int(len(np.unique(rec["doc"][m]))) if m.any() else 0)
    out = []
    for c in _CLASSES:
        if c.name not in got:
            continue
        pos, docs = got[c.name]
        tp, td = c.positions, c.documents
        # A control is judged against the case it controls, not against the standalone
        # target: what makes it useful is matching its partner, and holding it to 200
        # reports a control that is doing its job as short.
        # Only when the case exists: a control with nothing to control is not "ok",
        # it is just another class that came up short.
        if got.get(c.pairs_with, (0, 0))[0] > 0:
            tp = min(tp, got[c.pairs_with][0])
            td = min(td, max(got[c.pairs_with][1], 1))
        short = pos < tp or docs < td
        out.append(
            {
                "class": c.name,
                "positions": pos,
                "documents": docs,
                "need_positions": tp,
                "need_documents": td,
                "paired_with": c.pairs_with,
                "catches": c.catches,
                "status": "EMPTY" if not pos else "SHORT" if short else "ok",
            }
        )
    return out


def decode_span(
    length: int, chunk: int | None, n_tail: int, align: bool, handoff: int | None = None
):
    """(handoff position, decode steps) this document would contribute, or None.

    `handoff` hands the position to the caller, because it is a knob and not a property
    of the document: prefilling to a chunk boundary and decoding from there gives an
    ALIGNED handoff on any document long enough, so the aligned and padded cases can be
    drawn from the same documents instead of from whichever lengths happen to occur.
    Treating it as fixed is what made the aligned class look unreachable.

    Pure geometry, so the allocator can forecast which classes a document lands in
    before any device work -- and so the forecast and the run cannot drift apart, which
    they would the moment either kept its own copy of this arithmetic.
    """
    if length <= 1:
        return None
    if handoff is not None:
        return (handoff, length - handoff) if 0 < handoff < length else None
    p0 = length - min(n_tail, length - 1)
    if align:
        if not chunk or length <= chunk:
            return None
        p0 = max(chunk, (p0 // chunk) * chunk)
    return p0, length - p0


def aligned_handoff(length: int, chunk: int | None, n_tail: int) -> int | None:
    """The chunk boundary to hand off at, for a document scored with `n_tail` in mind.

    The largest multiple of the chunk at or below where the natural tail would start,
    so the aligned variant costs MORE decode steps rather than fewer -- the comparison
    has to keep step 0, which is the position the whole handoff question is about.
    """
    if not chunk or length <= chunk:
        return None
    p0 = (max(length - min(n_tail, length - 1), 1) // chunk) * chunk
    return p0 if 0 < p0 < length else None


def covariate_fit(rec: dict, response: str, against: str | None = None) -> dict:
    """Joint OLS of log r_t on every covariate, with errors clustered by document.

    Jointly, because the families are correlated: a partial coefficient answers "does
    position mod chunk matter AFTER controlling for entropy", which is the claim worth
    making. Clustered, because positions within a document are anything but independent --
    treating 15k positions as 15k observations would shrink every interval by ~40x.

    `against` fits log(response / against) instead, which is how the reported finding is
    obtained. Both arms share this design matrix, so the coefficient is IDENTICAL to
    subtracting one fit from the other -- but the standard error is not. Differencing the
    two fits and adding their variances assumes they are independent, and they are not:
    both subtract the same log(g * baseline), so their errors move together and the
    difference cancels noise the sum still charges for. Measured on a true null, that
    made z a factor of 2.5 too small -- worst on the structural covariates, where the
    document-level structure the two arms share is strongest.
    """
    y = np.log(np.maximum(rec[response], 1e-12)) - (
        np.log(np.maximum(rec[against], 1e-12))
        if against is not None
        else np.log(np.maximum(rec["g"] * rec["baseline"], 1e-12))
    )
    names, cols, untestable = [], [], []
    for c in (x for x in _STRUCTURAL + _TOKEN_STAT if x in rec):
        v = rec[c].astype(np.float64)
        # A constant column is not evidence of innocence. --decode-align pins every
        # handoff to a chunk boundary, which makes handoff_pad identically zero; fitting
        # it returns coefficient 0, which reads exactly like a covariate that was tested.
        if v.std() == 0:
            untestable.append({"covariate": c, "why": "constant in this design"})
            continue
        names.append(c)
        cols.append((v - v.mean()) / v.std())
    X = np.column_stack([np.ones(len(y))] + cols)
    keep = np.isfinite(y) & np.isfinite(X).all(1)
    X, y, gid = X[keep], y[keep], rec["doc"][keep]
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    u = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(gid):  # cluster-robust sandwich
        Xg, ug = X[gid == g], u[gid == g]
        sg = Xg.T @ ug
        meat += np.outer(sg, sg)
    nc = len(np.unique(gid))
    scale = nc / max(nc - 1, 1)
    # The sandwich can return a marginally negative diagonal from rounding; clamping
    # keeps a NaN standard error out of the report, where it would read as "no effect".
    se = np.sqrt(np.clip(np.diag(xtx_inv @ (scale * meat) @ xtx_inv), 0.0, None))
    # Variance inflation, because a partial coefficient near zero means "no effect" only
    # if the covariate has variance the others do not explain. step and pos_frac on the
    # decode leg were collinear to 1e12, and pinv answered with the effect halved between
    # them rather than with an error.
    Z = X[:, 1:]  # X is already reduced by `keep`
    vif = []

    for j in range(Z.shape[1]):
        o = np.column_stack([np.ones(len(Z)), np.delete(Z, j, axis=1)])
        r = Z[:, j] - o @ np.linalg.lstsq(o, Z[:, j], rcond=None)[0]
        vif.append(float(Z[:, j].var() / max(r.var(), 1e-12)))
    for n, v in zip(names, vif):
        if v > 10.0:
            untestable.append({"covariate": n, "why": f"collinear, VIF {v:.0f}"})
    # Effective sample size PER COEFFICIENT. A regressor with no within-document
    # variance -- handoff_pad is one value per document by construction -- is identified
    # only by comparing documents, so its n is the CLUSTER count. Printing the fit's
    # 1115 observations beside it invited reading a 64-document comparison as a
    # 1115-position one, and that is the row carrying the headline effect.
    n_eff = []
    for j in range(Z.shape[1]):
        wv = float(np.mean([Z[gid == g, j].var() for g in np.unique(gid)]))
        share = wv / max(float(Z[:, j].var()), 1e-12)
        n_eff.append(nc if share < 0.01 else int(keep.sum()))
    return {
        n: {
            "coef": float(beta[i + 1]),
            "se": float(se[i + 1]),
            "vif": vif[i],
            "n_eff": n_eff[i],
            "family": "structural" if n in _STRUCTURAL else "token",
        }
        for i, n in enumerate(names)
    } | {"n": int(keep.sum()), "clusters": nc, "untestable": untestable}


def probe_doc(
    dev, reference, index: int, domain: str, doc, ids: list[int], args, tokenizer=None
) -> str:
    """Everything the aggregates throw away, for ONE document.

    A max over positions is an anecdote until the position is visible. A 5.7-nat KL is a
    defect if the reference held a real margin there, and it is noise amplified by a
    near-tie if it did not -- and no aggregate can tell those apart, which is why a step
    that was one document read as 78x the median.

    Runs the same three paths the accuracy loop does, on one document, and prints them
    position by position instead of reducing them.
    """
    lq = torch.from_numpy(np.asarray(dev._row_logits(ids))).float()  # device prefill
    p0, dec = decode_logits(dev, ids, args.decode_tail, args.decode_align)
    if p0 is None:
        return (
            f"\n  PROBE doc {index} ({domain}): too short for an aligned decode tail "
            f"({len(ids)} tokens, chunk {dev._chunk_len})"
        )
    dt = torch.from_numpy(dec).float()  # device decode
    lr = reference(doc, ids).float().cpu() if reference else None  # fp reference
    chunk = dev._chunk_len or 0
    pad = (-p0) % chunk if chunk else 0

    def top2(row):
        v, i = row.topk(2)
        return int(i[0]), float(v[0] - v[1])

    def kl(a, b):
        pa, pb = a.log_softmax(-1), b.log_softmax(-1)
        return float((pa.exp() * (pa - pb)).sum()) * 1e3

    rows = []
    for k in range(dt.shape[0]):
        i = p0 + k
        pre, dec_ = lq[i], dt[k]
        r = {
            "step": k + 1,
            "pos": i,
            "fed": ids[i],
            "pre_top1": top2(pre)[0],
            "pre_margin": top2(pre)[1],
            "dec_top1": top2(dec_)[0],
            "dec_margin": top2(dec_)[1],
            "kl_phase": kl(pre, dec_),
        }
        if lr is not None:
            ref = lr[i]
            r.update(
                ref_top1=top2(ref)[0],
                ref_margin=top2(ref)[1],
                kl_acc=kl(ref, dec_),
                kl_pre=kl(ref, pre),
            )
        rows.append(r)

    show = lambda t: (repr(tokenizer.decode([t]))[:14] if tokenizer else str(t))
    hdr = (
        f"  {'step':>5}{'pos':>6}{'KL(pre|dec)':>12}{'pre top1':>16}{'margin':>8}"
        f"{'dec top1':>16}{'margin':>8}"
    )
    if lr is not None:
        hdr += f"{'ref top1':>16}{'margin':>8}{'KL(ref|dec)':>12}{'KL(ref|pre)':>12}"
    o = [
        f"\n  PROBE doc {index} ({domain}): {len(ids)} tokens, decode from {p0}, "
        f"final prefill chunk {'ALIGNED' if pad == 0 else f'PADDED by {pad}'}",
        "  pre = the device's own prefill at the same position, dec = its decode path"
        + (", ref = the fp reference." if lr is not None else "."),
        "  A large KL(pre|dec) beside a SMALL margin on both sides is a near-tie, not a",
        "  fault -- the two paths merely landed either side of it.",
    ]

    def line(r):
        t = (
            f"  {r['step']:>5}{r['pos']:>6}{r['kl_phase']:>12.2f}"
            f"{show(r['pre_top1']):>16}{r['pre_margin']:>8.2f}"
            f"{show(r['dec_top1']):>16}{r['dec_margin']:>8.2f}"
        )
        if "ref_top1" in r:
            t += (
                f"{show(r['ref_top1']):>16}{r['ref_margin']:>8.2f}"
                f"{r['kl_acc']:>12.2f}{r['kl_pre']:>12.2f}"
            )
        return t

    worst = sorted(rows, key=lambda r: -r["kl_phase"])[:8]
    o += ["", "  the eight largest prefill-vs-decode divergences:", hdr]
    o += [line(r) for r in worst]
    w = worst[0]
    lo = max(0, w["step"] - 4)
    o += ["", f"  in context around step {w['step']}:", hdr]
    o += [line(r) for r in rows[lo : w["step"] + 3]]
    tie = max(w["pre_margin"], w["dec_margin"]) < args.conf_margin
    o += [
        "",
        f"  verdict: worst is step {w['step']} at {w['kl_phase']:.1f} mnat, margins"
        f" {w['pre_margin']:.2f} (prefill) / {w['dec_margin']:.2f} (decode)"
        + (
            "  -- a NEAR-TIE: neither path was decided, so the KL is the two of them"
            "\n           landing either side of a coin flip, not a fault"
            if tie
            else "  -- a REAL margin on at least one side: the paths disagree"
            "\n           where the model had made up its mind"
        ),
    ]
    return "\n".join(o)


def price(sel, meta, chunk, args, rates) -> tuple[list, float]:
    """Expected wall clock per check, from the SAME selection the checks will run on."""
    rows, want = [], enabled(args)

    if set(ACCURACY) & want:
        cal = calibration_cost(meta["order"], chunk, args, rates)
        if cal[2]:
            rows.append(("gain-floor calibration", *cal))
        decode = "accuracy-decode" in want
        b = d = 0
        secs = 0.0
        for _, doc, scheds in sel["accuracy"]:
            for _, sc in scheds:
                bb, dd, ss = schedule_cost(sc, int(doc.numel()), chunk, args, rates)
                b += bb
                d += dd
                secs += ss
        rows.append((ACCURACY_ROW if decode else "accuracy-prefill", b, d, secs))

    for name in FIXED:
        if name in sel:
            rows.append((name, *check_cost(name, sel[name], chunk, args, rates)))
    return rows, sum(r[3] for r in rows)


def run(args, report: dict | None = None) -> dict:
    """Fill `report` as each check completes.

    The caller owns the dict so that a check raising does not take the checks that already
    finished with it -- the accuracy checks are half an hour of device time and used to be discarded
    by a schedule-check precondition that costs nothing to check.
    """
    report = {} if report is None else report
    from ..generate import load_tokenizer
    from . import hf_model

    pipeline = json.loads((Path(args.artifact_dir) / "pipeline.json").read_text())
    repo_id = args.repo_id or pipeline["repo_id"]
    ck = Path(args.artifact_dir) / "cache_key.json"
    calib_budget = args.calib_budget
    if calib_budget is None and ck.exists():
        # Skip exactly what THIS artifact was calibrated on, not a guess.
        calib_budget = (json.loads(ck.read_text())["quant"] or {}).get("calib_budget")
    print(
        f"  artifact {args.artifact_dir}\n  repo {repo_id}   "
        f"calibration to skip: {calib_budget}",
        flush=True,
    )

    from ..shared.config import GenerationConfig

    defaults = GenerationConfig(implementation=pipeline["implementation"], repo_id=repo_id)
    tokenizer = load_tokenizer(repo_id)
    # The chunk is in pipeline.json, so doc_len can be derived before the corpus is built
    # and long before the device is loaded. 4 x chunk clears every check's floor
    # (3 x chunk + score + 1) with margin, and means each document spans four chunks.
    chunk_hint = int(pipeline.get("chunk_len") or 128)
    if args.doc_len is None:
        args.doc_len = 4 * chunk_hint
        print(f"  doc-len {args.doc_len} (4 x chunk {chunk_hint})", flush=True)
    # --docs was per SOURCE, which is why 64 meant 320. Keep it working, in tokens.
    per_source = args.docs if args.docs is not None else 64
    corpus = held_out_corpus(
        repo_id,
        tokenizer,
        args.doc_len,
        per_source,
        calib_budget,
        defaults.calib_sources,
        defaults.calib_window,
    )
    corpus += extra_corpus(args.extra_source, tokenizer, args.doc_len, per_source)
    by_dom: dict[str, list[int]] = {}
    for dom, t in corpus:
        by_dom.setdefault(dom, []).append(int(t.numel()))
    print(f"  corpus: {len(corpus)} held-out documents, <= {args.doc_len} tokens each", flush=True)
    # Print the shape, not just the count: a corpus can be large and still unable to
    # exercise a handoff, which is how the schedule check came to run on wikitext alone.
    for dom, ls in sorted(by_dom.items()):
        print(
            f"    {dom:<14}{len(ls):>4} docs   mean {sum(ls) // len(ls):>5}   "
            f"max {max(ls):>5} tokens",
            flush=True,
        )

    dev = hf_model.AxeleraForCausalLM.from_artifact(
        args.artifact_dir, repo_id, num_sub_devices=args.num_sub_devices
    )
    # The consistency checks compare the device to ITSELF, so they need no reference at
    # all -- which also means they run on a machine with no GPU.
    want = enabled(args)
    no_reference = not (set(ACCURACY) & want)

    ids_all = [[int(t) for t in doc.reshape(-1).tolist()] for _, doc in corpus]
    report.update(
        {
            "artifact": str(args.artifact_dir),
            "repo_id": repo_id,
            "doc_len": args.doc_len,
            "conf_margin": args.conf_margin,
            "by_domain": {},
            "worst_tokens": [],
        }
    )
    problems: list = []
    if problems:
        raise SystemExit("  " + "\n  ".join(problems))

    # The reference is the largest allocation in the run by far -- a bf16 9B checkpoint
    # upcast to fp32 is 32 GB, held beside a 23 GB artifact -- so it is loaded as late as
    # possible, not at all when only pricing, and not at all when --ref-cache already holds
    # every document the run will score. What it cannot move past is the pricing, because
    # the estimate's reference term is MEASURED; what it does come after is the corpus and
    # the preflight, so a config error never pays for it.
    probe = max(ids_all, key=len)
    rates = measure_rates(dev, probe)
    ref_dtype = args.ref_dtype or ""
    cache_root = Path(args.ref_cache) if args.ref_cache else None
    # Whether sigma was PINNED, recorded before the calibration overwrites the field.
    # The floor draws are keyed by it, and a fitted sigma moves every run -- six values
    # accumulated in one cache directory over six runs, 212 GB of draws that were never
    # read once. Each draw is also computed once and used once WITHIN a run, so caching
    # them buys nothing at all unless a later run reuses the same sigma.
    pinned_eps = args.gain_floor_eps is not None
    box: dict = {"ref": None}

    def reference():
        """Built on first use, so a fully cached selection never constructs it."""
        if box["ref"] is None:
            box["ref"] = _load_reference(repo_id, args, ref_dtype)
        return box["ref"]

    if not (no_reference or args.price_only):
        ref_dtype = ref_dtype or checkpoint_dtype(repo_id)
        # A provisional selection, only so the cache can be asked about the documents that
        # will actually be scored. Its reference terms are still zero, so it over-selects;
        # a superset answering "all present" still means the real selection is covered.
        paths = (
            [
                ref_cache_path(
                    cache_root, repo_id, ref_dtype, [int(t) for t in d.reshape(-1).tolist()]
                )
                for _, d, _sc in allocate(corpus, rates["chunk"], args, rates)[0].get(
                    "accuracy", []
                )
            ]
            if cache_root
            else []
        )
        hit = sum(p.exists() for p in paths)
        if cache_root:
            have = sum(f.stat().st_size for f in cache_root.rglob("*.npy")) / 1e9
            print(
                f"  reference cache {cache_root}: {hit}/{len(paths)} documents "
                f"present, {have:.0f} GB on disk"
                + (
                    ""
                    if pinned_eps
                    else "   (floor draws not cached: --gain-floor-eps is fitted, so their "
                    "key would differ every run)"
                ),
                flush=True,
            )
        if not paths or hit < len(paths):
            rates.update(reference_rates(dev, reference(), probe, rates["chunk"], args.ref_device))
        else:
            # Every forward the run needs is on disk: no GPU, no second copy of the
            # checkpoint in host memory. Price the read that replaces it.
            t = time.perf_counter()
            rows_n = len(np.load(paths[0]))
            rates["fwd_pos"] = (time.perf_counter() - t) / max(rows_n, 1)
            print("  reference: served entirely from cache, checkpoint not loaded", flush=True)

    sel, meta = allocate(corpus, rates["chunk"], args, rates)
    rows, total = price(sel, meta, rates["chunk"], args, rates)
    print(
        f"\n  pricing  ({1e3 * rates['block']:.0f} ms per {rates['chunk']}-token block, "
        f"{1e3 * rates['step']:.0f} ms per decode step, measured just now)"
    )
    print(f"  {'check':<26}{'blocks':>9}{'steps':>9}{'expected':>11}")
    for name, b, d, secs in rows:
        print(f"  {name:<26}{b:>9}{d:>9}{secs / 60:>10.1f}m")
    print(f"  {'TOTAL':<26}{'':>9}{'':>9}{total / 60:>10.1f}m", flush=True)
    # What this selection will be ABLE to say, before it is paid for. Structural classes
    # only: whether a position is a near tie is content, and cannot be known from here.
    if sel.get("accuracy"):
        short = [
            (leg, c)
            for leg, cs in forecast_coverage(sel["accuracy"], rates["chunk"], args).items()
            for c in cs
            if c["status"] != "ok"
        ]
        if short:
            print(
                f"  projected coverage ({args.allocate}): "
                f"{len(short)} class(es) short at this budget",
                flush=True,
            )
            for leg, c in short:
                print(
                    f"    {c['class']:<24}{leg:<9}{c['positions']:>6} pos "
                    f"{c['documents']:>4} docs   need "
                    f"{c['need_positions']}/{c['need_documents']}",
                    flush=True,
                )
    if "accuracy" in sel:
        tk = sum(int(d.numel()) for _, d, _sc in sel["accuracy"])
        cp = (1 - 0.025 ** (1 / max(int(tk * 0.45), 1))) * 100
        print(
            f"  allocated  accuracy {len(sel['accuracy'])} docs / {tk} tokens "
            f"(flip@conf bound ~{cp:.3f}%)",
            flush=True,
        )
        # A --budget selection depends on rates measured this minute, so it cannot be
        # reproduced. Print the dial that CAN be: with --accuracy-tokens and no --budget
        # nothing measured enters the choice, so the same corpus gives the same
        # documents and the same schedules on any machine, at any speed.
        if args.accuracy_tokens is None:
            print(
                f"  to reproduce this selection exactly, pin it: "
                f"--accuracy-tokens {tk} (and drop --budget)",
                flush=True,
            )
    for k in FIXED:
        if k in sel:
            print(
                f"  allocated  {k} {sel[k]} docs"
                + (
                    "   PINNED: the baseline is a max and is only comparable at this count"
                    if k.endswith("causality")
                    else ""
                ),
                flush=True,
            )
    if "consistency-handoff" in want and "consistency-schedule" not in want:
        # Say it rather than let someone discover it from the report: the sweep is the only
        # thing that localises a pad, and it is deliberately not a per-build cost.
        print(
            "  NOTE  consistency-schedule (the pad sweep) is not in this selection. The "
            "handoff\n        tripwire covers the same ground per build; run --checks deep "
            "to localise a pad",
            flush=True,
        )
    if any(r[0].startswith("accuracy") for r in rows) and not rates["fwd_pos"]:
        # Be explicit rather than quietly optimistic: the reference was deliberately not
        # loaded, so its per-document forward and KL are NOT in the figure above.
        print(
            "  NOTE  the accuracy row counts device work only -- the reference model was "
            "not\n        loaded, so its forward and KL per document are not included",
            flush=True,
        )
    report["pricing"] = {
        "block_s": rates["block"],
        "step_s": rates["step"],
        "expected_s": total,
        "checks": {n: {"blocks": b, "steps": d, "s": t} for n, b, d, t in rows},
    }
    prog = Progress([n for n, _, _, _ in rows], report["pricing"]["checks"])
    if args.price_only:
        return report

    if args.probe_doc:
        # One document, unreduced, instead of the suite. Goes through the SAME selection so
        # the index means what the report's worst_tokens and step_peaks mean by it.
        acc = sel.get("accuracy", [])

        def ref_fn(doc, ids):
            return cached_reference(
                ref_cache_path(cache_root, repo_id, ref_dtype, ids) if cache_root else None,
                lambda d=doc: _logits_of(reference()(d.reshape(1, -1).to(args.ref_device)))[0],
                args.ref_device,
            )

        for n in args.probe_doc:
            if not 0 <= n < len(acc):
                print(
                    f"  probe: doc {n} is outside the {len(acc)}-document selection; "
                    f"widen it with --budget or --accuracy-tokens",
                    flush=True,
                )
                continue
            dom, doc, _sc = acc[n]
            print(
                probe_doc(
                    dev,
                    None if no_reference else ref_fn,
                    n,
                    dom,
                    doc,
                    [int(t) for t in doc.reshape(-1).tolist()],
                    args,
                    tokenizer,
                ),
                flush=True,
            )
        return report

    # Calibrate the floor to THIS artifact before scoring anything. sigma* is not a
    # constant: it is where the noise model's divergence matches this quantizer's, so it
    # moves with the model and the scheme. Costs a short sweep on a few documents, and it
    # forces the reference to load even when the logit cache is warm -- the draws cannot
    # be cached before sigma is known.
    if args.gain_floor and args.gain_floor_eps is None and sel.get("accuracy"):
        cal = []
        for dom, doc, _sc in sel["accuracy"][: args.gain_floor_docs]:
            # ONE CHUNK per document. The device scores a calibration document through
            # its own chunked prefill, so a longer one puts handoff positions into the
            # fit -- and a chunking defect would then inflate sigma*, inflate g_t, and
            # deflate the `excess` it is judged by. Length is also the wrong thing to
            # buy: positions saturate (width ~ n^-0.14 past ~64/doc) while documents
            # keep paying (n^-0.39), so the quarter this frees is better spent on
            # --gain-floor-docs. Truncating is exact rather than approximate, because
            # attention is causal: position t sees only 0..t either way.
            doc = doc.reshape(-1)[: rates["chunk"] or None]
            cids = [int(t) for t in doc.reshape(-1).tolist()]
            cal.append(
                (
                    cached_reference(
                        (
                            ref_cache_path(cache_root, repo_id, ref_dtype, cids)
                            if cache_root
                            else None
                        ),
                        lambda d=doc: _logits_of(
                            reference()(d.reshape(1, -1).to(args.ref_device))
                        )[0],
                        args.ref_device,
                    ).cpu(),
                    torch.from_numpy(np.asarray(dev._row_logits(cids))),
                    doc,
                    len(cids),
                )
            )
        print(
            f"  calibrating the gain floor on {len(cal)} documents "
            f"x {max(n for _lr, _lq, _d, n in cal)} tokens "
            f"(layer {args.gain_floor_layer}, {args.gain_floor_draws} draws)",
            flush=True,
        )
        args.gain_floor_eps, base, sig_ci = fit_floor(dev, reference(), cal, args, args.ref_device)
        report["gain_floor"] = {
            "sigma_star": args.gain_floor_eps,
            "baseline": base,
            "sigma_ci": sig_ci,
            "layer": args.gain_floor_layer,
            "draws": args.gain_floor_draws,
            "docs": len(cal),
        }
        print(
            "  gain floor: sigma* "
            + (
                _ci(args.gain_floor_eps, *sig_ci, 100, "%")
                if sig_ci
                else f"{args.gain_floor_eps * 100:.3g}%"
            )
            + f" per layer, held-out baseline {base:.2f}",
            flush=True,
        )
    elif args.gain_floor and args.gain_floor_eps is not None:
        # Pinned, not absent. Recording it keeps the header honest: it read "not
        # calibrated" for a run whose sigma was given on the command line, and dropped
        # the floor line that makes `excess` readable.
        report["gain_floor"] = {
            "sigma_star": args.gain_floor_eps,
            "baseline": None,
            "layer": args.gain_floor_layer,
            "draws": args.gain_floor_draws,
            "docs": 0,
            "pinned": True,
        }
    elif args.gain_floor:
        args.gain_floor = False  # nothing to calibrate against

    rows: list[dict] = []
    dec_rows: list[dict] = []
    legc_rows: list[dict] = []
    exact_rows: list[dict] = []
    strata: dict[str, list] = {
        k: [] for k in ("accuracy_prefill", "accuracy_decode", "consistency_phase")
    }
    cov: list[dict] = []
    cov_dec: list[dict] = []
    # Control tokens by ID range, not by spelling: the added-token block sits past
    # vocab_size and is what <|im_end|> and <think> live in.
    control = set(getattr(tokenizer, "all_special_ids", []) or [])
    control |= set(range(int(tokenizer.vocab_size), len(tokenizer)))
    acc_docs = sel.get("accuracy", [])
    if acc_docs:
        prog.start(
            ACCURACY_ROW if "accuracy-decode" in want else "accuracy-prefill", len(acc_docs)
        )
    for i, (domain, doc, scheds) in enumerate(acc_docs):
        ids = [int(t) for t in doc.reshape(-1).tolist()]
        sched = scheds[0][1]
        # ONE pass. Every position is scored by whichever call produced it, so the two
        # records partition the document instead of the suite prefilling it twice --
        # the second pass used to compute a hidden state everywhere and discard it.
        got = run_schedule(dev, ids, sched)
        struct = schedule_record(i, sched, dev._chunk_len, len(ids))
        pre = got["prefill"]
        crest = pre["crest"]
        lq = torch.from_numpy(pre["logits"]).to(args.ref_device)
        lr = cached_reference(
            ref_cache_path(cache_root, repo_id, ref_dtype, ids) if cache_root else None,
            lambda d=doc: _logits_of(reference()(d.reshape(1, -1).to(args.ref_device)))[0],
            args.ref_device,
        )
        lf = []
        if args.gain_floor:
            plr_all = lr.float().log_softmax(-1)
            for k in list(range(args.gain_floor_draws)) + [_HELD_OUT]:
                tag = (
                    f"{ref_dtype}.floor-L{args.gain_floor_layer}" f"-e{args.gain_floor_eps:g}-{k}"
                )
                lf.append(
                    cached_floor(
                        ref_cache_path(cache_root, repo_id, tag, ids) if cache_root else None,
                        lambda d=doc, kk=k: noisy_reference(
                            reference(),
                            d,
                            args.gain_floor_layer,
                            args.gain_floor_eps,
                            args.ref_device,
                            kk,
                        ),
                        plr_all,
                    )
                )
            del plr_all
        pids = [ids[k] for k in pre["pos"]]
        lr_p = _take(lr, pre["pos"])
        lf_p = [{k: v[pre["pos"]] for k, v in f.items()} for f in lf]
        s = doc_stats(lr_p, lq, args.conf_margin)
        s["domain"] = domain
        rows.append(s)
        strata["accuracy_prefill"].append(
            token_strata(
                lr_p,
                lq,
                pids,
                control,
                args.conf_margin,
                lf_p[:-1] if lf_p else [],
                lf_p[-1] if lf_p else None,
            )
        )
        # Built whether or not the floor ran: without it there is no r_t to fit, but the
        # class coverage is a property of the DESIGN and has to be reported either way.
        rp = lr_p.float()
        kl_ = (
            lambda b: (
                (rp.log_softmax(-1).exp() * (rp.log_softmax(-1) - b.float().log_softmax(-1))).sum(
                    -1
                )
            )
            .double()
            .cpu()
            .numpy()
        )
        pr = rp.softmax(-1)
        t2 = rp.topk(2, -1).values
        cov.append(
            {
                "kl": kl_(lq),
                **(
                    {"kl_fake": lf_p[-1]["kl"], "g": np.mean([f["kl"] for f in lf_p[:-1]], axis=0)}
                    if lf_p
                    else {}
                ),
                **struct["prefill"],
                "entropy": -(pr * pr.clamp_min(1e-12).log()).sum(-1).double().cpu().numpy(),
                "margin": (t2[:, 0] - t2[:, 1]).double().cpu().numpy(),
                "is_control": np.isin(rp.argmax(-1).cpu().numpy(), list(control)).astype(float),
                "log_crest": np.log(np.maximum(crest, 1e-9)),
            }
        )
        if "accuracy-decode" in want and got["decode"] is not None:
            dec = got["decode"]
            # Indexed by POSITION, not sliced: a schedule with several handoffs scores
            # positions scattered through the document rather than one contiguous tail.
            del rp, lr_p, lf_p  # freed before the decode leg takes its own
            lr_d = _take(lr, dec["pos"])
            lf_d = [{k: v[dec["pos"]] for k, v in f.items()} for f in lf]
            dcrest = dec["crest"]
            dt = torch.from_numpy(dec["logits"]).to(args.ref_device)
            step_of = struct["decode"]["step"].astype(int)
            pad_of = struct["decode"]["clean_handoff"]
            b = doc_stats(lr_d, dt, args.conf_margin)
            b["domain"] = domain
            # The SELECTION index, so every row in the report names the same document.
            # dec_rows drops documents too short for a decode tail, so its own position
            # is a different numbering -- "doc 50" meant one document in worst_tokens and
            # another in step_peaks, which sends a probe to the wrong place.
            b["doc"] = i
            # A handoff whose final prefill chunk was padded carries a shifted conv window;
            # recording it lets the drift be split by whether that happened.
            # One pad for the row only when every handoff in the schedule shares it;
            # the dense shapes hold it fixed, so this stays well defined.
            uniform = float(pad_of[0]) if len(set(pad_of.tolist())) == 1 else None
            b["clean_handoff"] = uniform
            b["step_kl"] = None
            b["kl_by_step"] = _by_step(_step_kl(lr_d, dt), step_of)
            dec_rows.append(b)
            # The SAME stratification on the other comparisons. Gain is a property of the
            # model and the prefix, so it is shared by every comparison; if the control
            # enrichment differs between them, that comparison's own error is worse at
            # those positions and the difference is the kernel's, not the model's.
            dids = [ids[k] for k in dec["pos"]]
            # The contrast: the device's own PREFILL answer at the positions it just
            # reached by decoding. No reference on either side, so quantization cancels
            # and what is left is the two kernels disagreeing -- which is where its
            # sensitivity for state faults comes from.
            for kind, sc in scheds[1:]:
                if kind != "phase":
                    continue
                other = run_schedule(dev, ids, sc)["prefill"]
                where = np.searchsorted(other["pos"], dec["pos"])
                assert (other["pos"][where] == dec["pos"]).all(), "contrast must cover"
                lp = torch.from_numpy(other["logits"][where]).to(args.ref_device)
                c = doc_stats(lp, dt, args.conf_margin)
                c["domain"], c["doc"] = domain, i
                c["clean_handoff"] = uniform
                c["step_kl"] = None
                c["kl_by_step"] = _by_step(_step_kl(lp, dt), step_of)
                legc_rows.append(c)
                strata["consistency_phase"].append(
                    token_strata(lp, dt, dids, control, args.conf_margin)
                )
                del lp, other
            strata["accuracy_decode"].append(
                token_strata(
                    lr_d,
                    dt,
                    dids,
                    control,
                    args.conf_margin,
                    lf_d[:-1] if lf_d else [],
                    lf_d[-1] if lf_d else None,
                )
            )
            m_ = dt.shape[0]
            rr = lr_d.float()
            klr_ = (
                lambda b: (
                    (
                        rr.log_softmax(-1).exp() * (rr.log_softmax(-1) - b.float().log_softmax(-1))
                    ).sum(-1)
                )
                .double()
                .cpu()
                .numpy()
            )
            pr_ = rr.softmax(-1)
            t2_ = rr.topk(2, -1).values
            cov_dec.append(
                {
                    "kl": klr_(dt),
                    **(
                        {
                            "kl_fake": lf_d[-1]["kl"],
                            "g": np.mean([f["kl"] for f in lf_d[:-1]], axis=0),
                        }
                        if lf_d
                        else {}
                    ),
                    **struct["decode"],
                    "entropy": -(pr_ * pr_.clamp_min(1e-12).log()).sum(-1).double().cpu().numpy(),
                    "margin": (t2_[:, 0] - t2_[:, 1]).double().cpu().numpy(),
                    "is_control": np.isin(rr.argmax(-1).cpu().numpy(), list(control)).astype(
                        float
                    ),
                    "log_crest": np.log(np.maximum(dcrest[:m_], 1e-9)),
                }
            )
            del dt
        for kind, sc in scheds[1:]:
            if kind not in ("ragged", "determinism"):
                continue
            # EXACT. Positions both routes fed in the same chunk at the same base did
            # the same arithmetic, so they must be bit-identical: counted, never
            # averaged, and one difference is a defect rather than a magnitude.
            run2 = run_schedule(dev, ids, sc)["prefill"]
            g = exact_gap(
                pre["hidden"],
                pre["pos"],
                run2["hidden"],
                run2["pos"],
                provenance(sched, dev._chunk_len, len(ids)),
                provenance(sc, dev._chunk_len, len(ids)),
            )
            g.update(doc=i, domain=domain, kind=kind)
            exact_rows.append(g)
            del run2
        del lr, lq
        prog.step()

    prog.finish()
    worst = sorted(
        ({**w, "domain": r["domain"], "doc": i} for i, r in enumerate(rows) for w in r["worst"]),
        key=lambda w: -w["kl"],
    )[:20]
    report["worst_tokens"] = worst
    if rows:
        report[KEY["accuracy-prefill"]] = aggregate(
            rows, args.conf_margin, args.gen_len, args.n_boot
        )
    by_class = {
        k: merge_strata(v, args.gain_floor_eps if args.gain_floor else None)
        for k, v in strata.items()
        if v
    }
    coverage = {}
    for leg, recs, key in (
        ("prefill", cov, "covariates"),
        ("decode", cov_dec, "covariates_decode"),
    ):
        if not recs:
            continue
        rec = {k: np.concatenate([c[k] for c in recs]) for k in recs[0]}
        coverage[leg] = class_coverage(rec)
        if "g" not in rec:  # no floor, so no r_t to attribute
            continue
        # MEASURED from this run's own draws, whichever way sigma was obtained: the
        # held-out draw scored against the mean of the working ones, the same statistic
        # fit_floor drives sigma onto. A calibrated run used to inherit it from the
        # calibration's documents and a PINNED one had none at all -- which crashed the
        # fit, because a report field that is also read as data was set to None.
        ok = rec["g"] > 1e-12
        rec["baseline"] = float(np.median(rec["kl_fake"][ok] / rec["g"][ok])) if ok.any() else 1.0
        report.setdefault("gain_floor", {})["baseline"] = rec["baseline"]
        report[key] = {
            "device": covariate_fit(rec, "kl"),
            "fake": covariate_fit(rec, "kl_fake"),
            "diff": covariate_fit(rec, "kl", against="kl_fake"),
        }
    if coverage:
        report["class_coverage"] = coverage
    if by_class:
        report["by_token_class"] = by_class
    if legc_rows and dec_rows:
        # The contrast is only worth anything as a RATIO, and it runs on a subset of the
        # documents, so it has to be matched: the same documents on both sides. Near 1
        # means the device disagrees with itself by as much as it disagrees with the
        # reference -- quantization contributes almost nothing and the fault is in the
        # kernels. Well below 1 means the divergence really is the quant scheme.
        # Measured 98.6% on qwen3.5-2b-axq and 40.3% on the healthy 9B.
        same = {r["doc"] for r in legc_rows}
        dk = sum(r["kl"] for r in dec_rows if r["doc"] in same)
        pk = sum(r["kl"] for r in legc_rows)
        pair = [
            (r["kl"], next(x["kl"] for x in dec_rows if x["doc"] == r["doc"])) for r in legc_rows
        ]
        share_lo, share_hi = bootstrap(
            pair, lambda g: sum(a for a, _ in g) / max(sum(b for _, b in g), 1e-30), args.n_boot
        )
        matched = {
            "documents": len(same),
            "share_of_decode": pk / dk if dk else None,
            "share_ci": [share_lo, share_hi],
            "decode_kl_mnats": 1e3
            * dk
            / max(sum(r["n"] for r in dec_rows if r["doc"] in same), 1),
            "phase_kl_mnats": 1e3 * pk / max(sum(r["n"] for r in legc_rows), 1),
        }
    else:
        matched = None
    for tag, rs in ((KEY["accuracy-decode"], dec_rows), (KEY["consistency-phase"], legc_rows)):
        if rs:
            report[tag] = aggregate(rs, args.conf_margin, args.gen_len, args.n_boot)
            # Aligned handoffs give each document a different decode length; compare the
            # steps they all have.
            report[tag].update(step_profile(rs))
            report[tag]["handoff"] = handoff_split(rs)
    if exact_rows:
        # One table, because the response is the same wherever it comes from: how many
        # positions that were owed bit-equality did not have it. No interval, no
        # tolerance -- the correct answer is zero and any other answer is a defect.
        report["exact"] = {}
        for kind in sorted({r["kind"] for r in exact_rows}):
            rs = [r for r in exact_rows if r["kind"] == kind]
            report["exact"][kind] = {
                "bad": sum(r["bad"] for r in rs),
                "n": sum(r["n"] for r in rs),
                "documents": len({r["doc"] for r in rs}),
                "pass": sum(r["bad"] for r in rs) == 0,
            }
    if matched and KEY["consistency-phase"] in report:
        report[KEY["consistency-phase"]]["matched"] = matched
    # Causality needs no fp32 reference -- it perturbs a later token and re-reads the
    # device -- so it runs last, after the reference has done its work. It raising is
    # recorded and everything already measured survives.
    for check, fn in (("consistency-causality", causality.run_check),):
        if check not in want:
            continue
        name = KEY[check]
        try:
            # sel is keyed by the CHECK name; KEY[...] is the report key. Looking the
            # allocation up with the report key silently missed, so `take` was always None
            # and every consistency check ran on the whole corpus -- ignoring its document
            # flag and, for causality at chunk 64, pricing 20 documents against 278 run.
            # The WHOLE corpus in the allocator's order, with the allocated count as a
            # limit the check applies after its own filtering and packing. Slicing here
            # instead priced six documents and ran two.
            report[name] = fn(
                dev,
                [[int(t) for t in d.reshape(-1).tolist()] for _, d in stratified(corpus)],
                args,
                progress=prog,
                limit=sel.get(check),
            )
            prog.finish()
        except Exception as exc:
            prog.finish()
            report[name] = {"error": f"{type(exc).__name__}: {exc}", "pass": False}
            print(f"  check {name} FAILED: {type(exc).__name__}: {exc}", flush=True)
    for d in sorted({r["domain"] for r in rows}):
        sub = [r for r in rows if r["domain"] == d]
        report["by_domain"][d] = aggregate(sub, args.conf_margin, args.gen_len, args.n_boot)
    for r in rows:  # keep the per-token arrays out of the JSON
        r.pop("kl_tok", None)
        r.pop("worst", None)
    # Built last, once every leg has reported, so the header cannot describe a run that
    # a later check then changed.
    if KEY["accuracy-prefill"] in report:
        report["summary"] = summarise(report, args)
    return report


def summarise(rep: dict, args) -> dict:
    """The few numbers a reader or a CI job should look at first.

    Per LEG and never pooled. On qwen3.5-2b-axq the prefill leg is 0/14211 confident
    flips and the decode leg is 51/863; one combined figure would be the most misleading
    thing this suite could print.

    Which statistics belong here was measured, not chosen. Across seven runs spanning
    five allocator versions on one artifact, margin_ratio moved 1.05x and rank@1 1.10x
    while KL's mean moved 5.2x, its median 7.1x and flip@conf 5.2x -- because the last
    three scale with how hard the selection concentrates on the damage. So the first two
    are the comparable numbers and the others are read against what was sampled, which
    is why coverage and the selection's reproducibility sit in here beside them.
    """
    legs = {}
    for name, tag in (
        ("prefill", KEY["accuracy-prefill"]),
        ("decode", KEY["accuracy-decode"]),
        ("phase", KEY["consistency-phase"]),
    ):
        o = rep.get(tag)
        if not o or "skipped" in o:
            continue
        c, m = o["flip_at_conf"], o["margin_ratio"]
        legs[name] = {
            "positions": o["tokens"],
            "documents": o["documents"],
            "flip_at_conf": {"k": c["k"], "n": c["n"], "ci": c["ci"]},
            "rank_top1": o["rank"]["top1"],
            "margin_ratio": {"value": m["value"], "ci": m["ci"], "compressed": m["ci"][1] < 1.0},
            "kl_median_mnats": o["kl_mnats"]["median"],
            "excess": (
                rep.get("by_token_class", {})
                .get(tag, {})
                .get("predicts_ordinary", {})
                .get("excess")
            ),
            "excess_ci": (
                rep.get("by_token_class", {})
                .get(tag, {})
                .get("predicts_ordinary", {})
                .get("excess_ci")
            ),
        }

    # The largest structural effect anywhere: a kernel or masking bug shows up here and
    # a weak quantization scheme does not.
    worst = None
    for leg, key in (("prefill", "covariates"), ("decode", "covariates_decode")):
        fit = rep.get(key)
        if not fit:
            continue
        for k, a in fit["device"].items():
            b = fit["fake"].get(k) if isinstance(a, dict) else None
            if not isinstance(a, dict) or not b or a["family"] != "structural":
                continue
            se = (a["se"] ** 2 + b["se"] ** 2) ** 0.5
            z = (a["coef"] - b["coef"]) / se if se else 0.0
            if worst is None or abs(z) > abs(worst["z"]):
                worst = {"leg": leg, "covariate": k, "z": z}

    cvg = [c for cs in rep.get("class_coverage", {}).values() for c in cs]
    gf = rep.get("gain_floor") or {}
    return {
        "artifact": rep.get("artifact"),
        "repo_id": rep.get("repo_id"),
        "legs": legs,
        "sigma_star_per_layer": gf.get("sigma_star"),
        "floor_baseline": gf.get("baseline"),
        "exact": {
            k: {"bad": d["bad"], "n": d["n"], "pass": d["pass"]}
            for k, d in (rep.get("exact") or {}).items()
        },
        "phase_share": ((rep.get(KEY["consistency-phase"]) or {}).get("matched") or {}).get(
            "share_of_decode"
        ),
        "phase_share_ci": ((rep.get(KEY["consistency-phase"]) or {}).get("matched") or {}).get(
            "share_ci"
        ),
        "worst_structural": worst,
        "coverage": {st: sum(c["status"] == st for c in cvg) for st in ("ok", "SHORT", "EMPTY")},
        # A selection chosen against a wall-clock budget depends on rates measured that
        # minute, so it cannot be reproduced and these numbers cannot be diffed.
        "reproducible": bool(
            getattr(args, "accuracy_tokens", None) and not getattr(args, "budget", None)
        ),
        "not_tested": [
            "free generation (every figure is teacher-forced)",
            "a representative decode mix (handoffs are sampled deliberately)",
        ],
    }


def _sig(value: float, half: float | None = None, cap: int = 3) -> str:
    """A number quoted to the precision its uncertainty supports.

    The last digit kept sits at the scale of the interval's half-width, so a figure
    never claims resolution the data has not got. This is not formatting: the phase
    leg's KL mean was printed as 99.460 beside a 95% interval whose half-width is 100,
    five significant figures on a quantity known to none of them, and sigma* was quoted
    to three all along against its own convergence study's +-10%.
    """
    if half is None or not np.isfinite(half) or half <= 0:
        return f"{value:.{cap}g}"
    d = max(0, min(cap + 3, -int(math.floor(math.log10(half)))))
    return f"{value:.{d}f}"


def _ci(value: float, lo: float, hi: float, scale: float = 1.0, unit: str = "") -> str:
    """value [lo, hi], all three at the precision the interval supports."""
    v, a, b = value * scale, lo * scale, hi * scale
    half = (b - a) / 2
    return f"{_sig(v, half)}{unit} [{_sig(a, half)}, {_sig(b, half)}]{unit}"


def _plain(x: float) -> str:
    """Three significant figures without an exponent -- 2884, not 2.88e+03."""
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3g}"


def _cells(label: str, values: list, w: int = 21) -> str:
    """One statistic across the legs. The transpose is the point: the legs differ by
    100x on a broken artifact, and reading that off three sections thirty lines apart
    is how it went unexamined."""
    return f"    {label:<20}" + "".join(f"{v:>{w}}" for v in values)


def _where(rep: dict) -> list:
    """Every leg's numbers, legs as columns."""
    legs = [
        (n, rep[t])
        for n, t in (
            ("prefill", KEY["accuracy-prefill"]),
            ("decode", KEY["accuracy-decode"]),
            ("phase", KEY["consistency-phase"]),
        )
        if rep.get(t) and "skipped" not in rep[t]
    ]
    if not legs:
        return []
    col = lambda f: [f(o) for _, o in legs]
    kl = lambda o: o["kl_mnats"]
    # "phase" names the contrast internally and says nothing to a reader; the column is
    # the device against its OWN prefill, which is what SELF/REF divides by decode.
    shown = lambda n: "self" if n == "phase" else n
    out = [
        "\n  WHERE" + " " * 17 + "".join(f"{shown(n):>21}" for n, _ in legs),
        # Six figures that mean nothing without a zero point, anchored in one line
        # rather than a column per leg or a paragraph of gloss.
        "  a clean build reads   flip@conf 0   rank@1 100%   " "margin_ratio 1.000   excess 1.0x",
        _cells("positions", col(lambda o: o["tokens"])),
        _cells("documents", col(lambda o: o["documents"])),
        _cells(
            "flip@conf  GATE",
            col(lambda o: f"{o['flip_at_conf']['k']}/" f"{o['flip_at_conf']['n']}"),
        ),
        _cells(
            "   rate",
            col(
                lambda o: _ci(
                    o["flip_at_conf"]["value"] or 0.0, *o["flip_at_conf"]["ci"], 100, "%"
                )
            ),
        ),
        _cells(
            "rank@1",
            col(lambda o: _ci(o["rank"]["top1"], *o.get("rank_top1_ci", (0.0, 1.0)), 100, "%")),
        ),
        _cells(
            "margin_ratio",
            col(lambda o: _ci(o["margin_ratio"]["value"], *o["margin_ratio"]["ci"])),
        ),
        _cells("   lower?", col(lambda o: "yes" if o["margin_ratio"]["ci"][1] < 1 else "no")),
        _cells(
            "KL mnat  median",
            col(lambda o: _ci(kl(o)["median"], *kl(o).get("median_ci", (float("nan"),) * 2))),
        ),
        _cells("   mean", col(lambda o: _ci(kl(o)["mean"], *kl(o)["ci"]))),
        _cells(
            "   p99 / max", col(lambda o: f"{_plain(kl(o)['p99'])} / " f"{_plain(kl(o)['max'])}")
        ),
        _cells("excess vs floor", col(lambda o: "-")),
        _cells(
            "flip_all", col(lambda o: _ci(o["flip_all"]["value"], *o["flip_all"]["ci"], 100, "%"))
        ),
    ]
    sm = (rep.get("summary") or {}).get("legs") or {}

    def _ex(n):
        e, ci = sm.get(n, {}).get("excess"), sm.get(n, {}).get("excess_ci")
        if e is None:
            return "-"
        return f"{_ci(e, *ci)}x" if ci else f"{e:.2f}x"

    out[-2] = _cells("excess vs floor", [_ex(n) for n, _ in legs])
    # The two things that do not transpose, as one line each rather than a table.
    pre = rep.get(KEY["accuracy-prefill"]) or {}
    bands = pre.get("margin_bands") or []
    if bands:
        rates = "  ".join(
            (f"<{b['hi']:g}" if b["hi"] < float("inf") else f"{b['lo']:g}+")
            + (" -" if b["flip_rate"] is None else f" {b['flip_rate']*100:.2g}%")
            for b in bands
        )
        out.append(f"    flip rate by reference margin:  {rates}")
    for n, o in legs:
        st = o.get("kl_by_step")
        if st is not None and len(st):
            idx = sorted({i for i in (0, 1, 3, 7, 15, 31, len(st) - 1) if i < len(st)})
            out.append(
                f"    KL by decode step, {shown(n)}:  "
                + "  ".join(f"{i+1}:{_plain(st[i])}" for i in idx)
            )
    return out


def _why(rep: dict) -> list:
    """The covariate fits, legs as column groups. Only the diff from the held-out noise
    fit is a finding -- the device and noise coefficients themselves are not, so they
    are in the JSON and not here."""
    fits = [
        (n, rep[k])
        for n, k in (("prefill", "covariates"), ("decode", "covariates_decode"))
        if rep.get(k)
    ]
    if not fits:
        return []
    fam_of, seen = {}, set()
    for _, f in fits:
        for c, a in f["device"].items():
            if isinstance(a, dict) and c not in seen:
                seen.add(c)
                fam_of[c] = a["family"]
    names = sorted(seen, key=lambda c: (fam_of[c] != "structural", c))
    # How many z-tests this table prints, because one star out of a dozen is not a
    # finding: measured on a true null, 12 correctly calibrated tests star at least one
    # about a third of the time. The count is the honest way to say so without adding a
    # correction whose choice would need defending.
    tests = sum(isinstance(f["device"].get(c), dict) for _, f in fits for c in names)
    out = [
        "\n  WHY   how far each covariate moves the device ABOVE matched noise, "
        "clustered by document.",
        "  STRUCTURAL = kernel or masking, TOKEN = quant scheme. n_eff counts "
        "documents, not positions,",
        f"  where a covariate has no within-document variance. * is |z| > 2, and "
        f"{tests} tests here",
        f"  means ~{tests * 0.046:.1f} stars even on a clean build.",
        "    "
        + f"{'covariate':<18}{'family':<12}"
        + "".join(f"{n + ' diff':>14}{'z':>7}" for n, _ in fits)
        + f"{'VIF':>12}{'n_eff':>14}",
    ]
    for c in names:
        row, vifs, effs, fam = "", [], [], ""
        for _, f in fits:
            a, d = f["device"].get(c), (f.get("diff") or {}).get(c)
            if not isinstance(a, dict):
                row += f"{'-':>14}{'-':>7}"
                continue
            fam = a["family"]
            if not isinstance(d, dict):  # a report written before the diff fit
                b = f["fake"].get(c)
                d = {"coef": a["coef"] - b["coef"], "se": (a["se"] ** 2 + b["se"] ** 2) ** 0.5}
            se = d["se"]
            z = d["coef"] / se if se else 0.0
            row += f"{_sig(d['coef'], se):>14}{z:>6.1f}"
            row += "*" if abs(z) > 2 else " "
            vifs.append(f"{a['vif']:.1f}")
            effs.append(str(a.get("n_eff", f["device"].get("n", "?"))))
        out.append(f"    {c:<18}{fam:<12}{row}{'/'.join(vifs):>12}" f"{'/'.join(effs):>14}")
    for _, f in fits:
        for u in f.get("untestable", []):
            out.append(f"    {u['covariate']:<18}{'NOT TESTED':<12}{u['why']}")
    return out


def _limits(rep: dict) -> list:
    """What this run cannot tell you -- scattered across four places before."""
    out, v = ["\n  LIMITS"], rep.get("summary") or {}
    cvg = [(leg, c) for leg, cs in (rep.get("class_coverage") or {}).items() for c in cs]
    if cvg:
        short = [
            f"{c['class']}({leg[:3]}) {c['positions']}/{c['documents']}"
            for leg, c in cvg
            if c["status"] != "ok"
        ]
        ok = sum(1 for _, c in cvg if c["status"] == "ok")
        out.append(
            f"    coverage    {ok} classes ok. NOT TESTED -- too few positions "
            f"or documents to cluster over:"
        )
        for i in range(0, len(short), 3):
            out.append("                " + ", ".join(short[i : i + 3]))
    gf = rep.get("gain_floor")
    if gf:
        sci = gf.get("sigma_ci")
        out.append(
            "    floor       sigma* "
            + (
                _ci(gf["sigma_star"], *sci, 100, "%")
                if sci
                else _sig(gf["sigma_star"] * 100, gf["sigma_star"] * 10) + "%"
            )
            + "/layer "
            + ("PINNED" if gf.get("pinned") else f"from {gf['docs']} docs")
            + f" (layer {gf['layer']}, {gf['draws']} draws)"
            + (f", baseline {gf['baseline']:.2f}" if gf.get("baseline") else "")
        )
    out.append(
        "    selection   "
        + (
            "reproducible (--accuracy-tokens pinned)"
            if v.get("reproducible")
            else "NOT reproducible -- a wall-clock budget; do not diff these"
        )
    )
    for n in v.get("not_tested", []):
        out.append(f"    not tested  {n}")
    return out


def failures(rep: dict) -> list:
    """What failed, by name. The exit code and the report's verdict are the same
    question, and they were answered in two places -- so a reader could not tell from
    45 lines of numbers whether the artifact had passed, and had to go and echo $?.

    A check that errored carries pass=False and fails; one that skipped measured
    nothing, which is printed but is not a gate failure. Driven off KEY rather than a
    hand-written list: retiring a check once left a stale lookup that crashed main()
    AFTER the report was rendered, so the run lost only its exit code.
    """
    bad = [
        k
        for k in KEY.values()
        if (r := rep.get(k)) and "skipped" not in r and "pass" in r and not r["pass"]
    ]
    # The exact responses gate too. Their correct value is zero by construction, so
    # there is nothing to argue about and no baseline to record.
    return bad + [f"exact:{k}" for k, d in (rep.get("exact") or {}).items() if not d["pass"]]


def render(rep: dict) -> str:
    if KEY["accuracy-prefill"] not in rep:  # a consistency-only run renders itself
        return ""
    v = rep.get("summary") or {}
    bad = failures(rep)
    out = [
        f"\n  {'=' * 76}",
        f"  ACCURACY   {v.get('artifact')}  vs  {v.get('repo_id')}",
        f"  {'=' * 76}",
        "  VERDICT    "
        + ("FAIL -- " + ", ".join(sorted(bad)) if bad else "PASS -- every gate met"),
    ]
    ex = v.get("exact") or {}
    if ex:
        ok = all(d["pass"] for d in ex.values())
        out.append(
            f"  EXACT      {'ok' if ok else '** VIOLATED **'}   "
            + ", ".join(f"{k} {d['bad']}/{d['n']}" for k, d in sorted(ex.items()))
            + ("" if ok else "   <- one is a defect; no tolerance applies")
        )
    sig = v.get("sigma_star_per_layer")
    gfl = rep.get("gain_floor") or {}
    sci = gfl.get("sigma_ci")
    # The one figure meant to be compared across artifacts, so it carries the interval
    # this run measured rather than a +-10% borrowed from a convergence study elsewhere.
    out.append(
        "  CHARACTER  behaves like the reference plus "
        + (
            (_ci(sig, *sci, 100, "%") if sci else _sig(sig * 100, sig * 10) + "%")
            + "/layer"
            + (" (pinned)" if gfl.get("pinned") else "")
            if sig
            else "-- no floor, so no excess and no character"
        )
    )
    ph = v.get("phase_share")
    if ph is not None:
        pci = v.get("phase_share_ci")
        out.append(
            "  SELF/REF   "
            + (_ci(ph, *pci, 100, "%") if pci else f"{ph:.0%}")
            + "  (matched docs)"
            + ("   -> kernels, not the quantizer" if ph > 0.7 else "")
        )
    w = v.get("worst_structural")
    out.append(
        "  CAUSE      "
        + (
            "no structural covariate reaches |z| 2"
            if not w or abs(w["z"]) < 2
            else f"{w['covariate']} on {w['leg']} at z {w['z']:+.1f} -- kernel-shaped"
        )
    )
    out += _where(rep) + _why(rep) + _limits(rep)

    graded = [
        t[st]
        for t in (rep.get("by_token_class") or {}).values()
        for st in ("predicts_control", "predicts_ordinary")
        if st in t and "flip_device_only" in t[st]
    ]
    tot = {
        key: sum(g.get(key, 0) for g in graded)
        for key in (
            "conf_flip_graded",
            "flip_noise_too",
            "flip_device_only",
            "flip_won",
            "flip_lost",
        )
    }
    if tot["conf_flip_graded"]:
        decided = tot["flip_won"] + tot["flip_lost"]
        out += [
            "\n  CONFIDENT FLIPS   a flip is damage only if the device left the "
            "reference's opinion",
            f"    {tot['conf_flip_graded']} confident = "
            f"{tot['flip_noise_too']} that noise also flips + "
            f"{tot['flip_device_only']} only the device"
            + ("   <- read them with --probe-doc" if tot["flip_device_only"] else ""),
            f"    the corpus settles {decided} of them; the device wins "
            f"{tot['flip_won']}"
            + (
                " ("
                + _ci(
                    tot["flip_won"] / decided, *clopper_pearson(tot["flip_won"], decided), 100, "%"
                )
                + ")"
                if decided
                else ""
            ),
        ]
    if rep.get("by_domain"):
        # Every per-domain figure is a fifth of the corpus, so the split is only
        # readable with the intervals: without them two domains always look different.
        out.append(f"\n    {'domain':<12}{'KL mnat':>20}{'flip@conf':>22}{'margin':>22}")
        for d, s in rep["by_domain"].items():
            k, c, m = s["kl_mnats"], s["flip_at_conf"], s["margin_ratio"]
            out.append(
                f"    {d:<12}{_ci(k['mean'], *k['ci']):>20}"
                + f"{_ci(c['value'] or 0.0, *c['ci'], 100, '%'):>22}"
                + f"{_ci(m['value'], *m['ci']):>22}"
            )
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m model_axscript.llm.evaluation.divergence")
    p.add_argument("--artifact-dir", required=True)
    p.add_argument("--repo-id", default=None)
    p.add_argument(
        "--budget",
        default=None,
        metavar="DURATION",
        help="wall-clock budget (600s, 10m, 1h). EXPLORATORY: where it cuts "
        "off depends on rates measured at the start of the run, so two "
        "runs of the same command select differently. Size a run with "
        "it, then pin --accuracy-tokens for regression. The consistency "
        "checks take "
        "their fixed document counts -- more buys them nothing, since each "
        "document answers one question -- and the remainder goes to "
        "accuracy, the only check whose power scales with spend",
    )
    p.add_argument(
        "--accuracy-tokens",
        type=int,
        default=None,
        help="tokens to score for the accuracy checks. Tokens, not documents, "
        "because a document is 44 to 512 tokens depending on the source "
        "while accuracy accumulates evidence per TOKEN. This is also the "
        "REPRODUCIBLE dial: with it set and --budget unset, nothing "
        "measured on the device enters the selection, so the same corpus "
        "gives the same documents and the same schedules on any machine. "
        "Use --budget once to size a run, then pin the token count it "
        "prints for anything you intend to compare against",
    )
    p.add_argument(
        "--causality-docs",
        type=int,
        default=20,
        help="documents for consistency-causality. PINNED by default: the gated "
        "statistic is a max, which grows with the count, so a baseline is "
        "only comparable at the same value",
    )
    p.add_argument(
        "--docs",
        type=int,
        default=None,
        help="deprecated: documents PER SOURCE. --accuracy-tokens says what it "
        "means and is the same dial",
    )
    p.add_argument(
        "--doc-len",
        type=int,
        default=None,
        help="tokens per document; default is 4 x the artifact's chunk, which "
        "clears every check's floor (3 x chunk + score + 1) with margin. "
        "Raise it for long-context work -- it only affects the windowed "
        "sources, since the chat sources are naturally 44-168 tokens",
    )
    p.add_argument("--ref-device", default="cuda")
    p.add_argument(
        "--ref-dtype",
        default=None,
        choices=("float32", "bfloat16", "float16"),
        help="reference dtype; default is whatever the checkpoint is stored in, "
        "since upcasting only doubles memory and compute. Note the suite's "
        "published noise floor was characterised bf16-vs-fp32",
    )
    p.add_argument("--num-sub-devices", type=int, default=8)
    p.add_argument(
        "--checks",
        action="append",
        default=None,
        metavar="LIST",
        help="comma-separated checks to run: "
        + ", ".join(CHECKS)
        + "; or a group: "
        + ", ".join(GROUPS)
        + ". The consistency checks compare the device to ITSELF and need "
        "no fp32 reference, so they run without a GPU",
    )
    p.add_argument(
        "--price-only",
        action="store_true",
        help="measure this artifact's prefill/decode rates, print the expected "
        "runtime for the selected checks, and stop",
    )
    p.add_argument(
        "--phase",
        default="prefill",
        choices=tuple(LEGACY_PHASE),
        help="deprecated alias for --checks; "
        "'phase' is a poor name here since prefill and decode are "
        "themselves phases",
    )
    p.add_argument(
        "--decode-align",
        action="store_true",
        help="hand off on a full prefill chunk, so a padded final chunk's "
        "shifted conv window cannot be mistaken for a decode-kernel fault",
    )
    p.add_argument(
        "--decode-tail",
        type=int,
        default=64,
        help="positions per document scored through decode_step",
    )
    p.add_argument(
        "--conf-margin",
        type=float,
        default=1.0,
        help="logit margin above which fp32 counts as confident",
    )
    p.add_argument("--gen-len", type=int, default=116, help="K for P(>=1 flip in K)")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument(
        "--no-gain-floor",
        dest="gain_floor",
        action="store_false",
        help="skip the gain floor. It costs one extra reference forward per "
        "document (cached like the reference itself), and without it a KL "
        "cannot be split into the model's fragility and the kernel's error",
    )
    p.add_argument(
        "--gain-floor-layer",
        type=int,
        default=-1,
        help="decoder layer to inject the floor's perturbation at. The default "
        "-1 injects at EVERY layer, which is how quantization enters and "
        "which removes an arbitrary choice that the implied noise would "
        "otherwise depend on. A non-negative value pins one layer, for "
        "sweeping how gain varies with depth",
    )
    p.add_argument(
        "--gain-floor-draws",
        type=int,
        default=3,
        help="perturbations averaged into the floor. One draw makes the "
        "per-position ratio a ratio of two single random vectors, whose "
        "spread swamps the signal; the pooled 'excess' is fine at one "
        "draw, the per-position rate is not",
    )
    p.add_argument(
        "--gain-floor-docs",
        type=int,
        default=12,
        help="documents the floor calibration sweeps over. This is what sets "
        "sigma*'s precision -- measured p10-p90 spread is 36% at 2 docs, "
        "24% at 4, 17% at 6, 13% at 8. Draws do not help it",
    )
    p.add_argument(
        "--gain-floor-expand",
        type=int,
        default=4,
        help="how many times the floor sweep may step outside --gain-floor-grid "
        "to bracket the crossing. The default grid suits the AxQ stack; a "
        "scheme with several times the per-layer error crosses above it, "
        "and an unbracketed fit is read off outside its own data. Each "
        "step costs a full set of draws on every calibration document.",
    )
    p.add_argument(
        "--gain-floor-cal-draws",
        type=int,
        default=3,
        help="draws per sigma during calibration only. Deliberately below "
        "--gain-floor-draws: sigma* is a median over thousands of "
        "positions and is insensitive to this, while g_t in the run is a "
        "per-position mean and is not",
    )
    p.add_argument(
        "--gain-floor-grid",
        type=float,
        nargs="+",
        default=(0.004, 0.007, 0.012),
        help="sigma values the calibration sweeps to find sigma*. Widen it if "
        "the fit warns that sigma* fell outside",
    )
    p.add_argument(
        "--gain-floor-eps",
        type=float,
        default=None,
        help="skip the calibration and pin sigma. NOT defaulted on purpose: "
        "sigma* is a property of this model AND this quant scheme, so a "
        "value fitted elsewhere mis-scales g_t silently. Relative size of "
        "the perturbation AT EACH LAYER. Injected at all "
        "32 layers it accumulates, so this is far below the 0.04 that "
        "single-layer injection needed; the reported implied noise is what "
        "matters and it is derived, not assumed. Any value in the valid "
        "band gives the same RANKING of positions (Spearman 0.89-0.95 "
        "across a 4x sweep), but not the same relative magnitudes -- "
        "per-position exponents range 0.67-1.38, so a third of positions "
        "shift by >2x. Hence sigma is CALIBRATED to the device rather than "
        "chosen: 0.68%/layer is where the noise model's median KL matches "
        "this artifact's. Re-run the loop for a different artifact",
    )
    p.add_argument(
        "--ref-cache",
        default=None,
        metavar="DIR",
        help="keep fp reference logits here and reuse them. The corpus is "
        "seeded and the reference is fixed, so every run against a new "
        "artifact otherwise recomputes an identical forward -- the largest "
        "cost in an accuracy run. A fully cached selection skips loading "
        "the checkpoint at all, so the suite needs no GPU. Entries are "
        "float16 [tokens x vocab], so ~0.5 MB PER TOKEN at a 248k "
        "vocab -- a 512-token document is a quarter of a gigabyte. The "
        "gain-floor draws cost almost nothing beside it: only the two "
        "numbers anything reads back from one, so a draw is 8 bytes a "
        "position rather than 250 MB a document",
    )
    p.add_argument(
        "--extra-source",
        action="append",
        default=None,
        metavar="PATH[:N]",
        help="add scoring-only documents from a local file or directory -- "
        "long-form text or code. Never calibrated on, so held out by "
        "construction. Repeatable",
    )
    p.add_argument(
        "--calib-budget",
        type=int,
        default=None,
        help="override the artifact's calib_budget when choosing the held-out slice",
    )
    p.add_argument(
        "--probe-doc",
        type=int,
        action="append",
        default=None,
        metavar="N",
        help="skip the suite and dump ONE document position by position: the "
        "device's own prefill, its decode path and the reference side by "
        "side with their top-2 margins. Answers the question an aggregate "
        "cannot -- whether a large max KL is a fault or a near-tie. N "
        "indexes the accuracy selection, the same numbering worst_tokens "
        "and step_peaks use. Repeatable",
    )
    p.add_argument(
        "--truncate",
        action="store_true",
        help="let the allocator cut a document to a chunk residue, which is "
        "the only route to an aligned handoff -- a natural corpus "
        "supplied ONE in 320 documents, and 22 with this. OFF by "
        "default because it is not yet a net win: the shorter candidates "
        "it adds are cheaper per unit of gain, so at a 7-minute budget "
        "they won chunk_edge's documents away from it. Worth it once the "
        "budget can afford the classes it unlocks",
    )
    p.add_argument(
        "--allocate",
        default="classes",
        choices=("classes", "tokens"),
        help="how the accuracy budget picks documents. 'classes' fills the "
        "declared class targets first, which is the only way the "
        "once-per-document classes (a first decode step, an aligned "
        "handoff) ever reach a usable count -- taking the stratified "
        "order left the aligned control at ONE document. 'tokens' "
        "restores the plain order, for comparing against a report "
        "produced before this existed",
    )
    p.add_argument("--out", default=None)
    causality.add_arguments(p)
    args = p.parse_args(argv)
    # The report is written in a finally: a check that raises, or a render bug, must not
    # discard measurements that already cost device time.
    rep: dict = {}
    try:
        run(args, rep)
    finally:
        if args.out and rep:
            Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    print(render(rep))
    # A check that errored or skipped has no report to render; say so plainly instead of
    # dying in the renderer and taking the checks that did run off the screen with it.
    for name, mod in ((KEY["consistency-phase"], None), (KEY["consistency-causality"], causality)):
        res = rep.get(name)
        if not res:
            continue
        if "error" in res:
            print(f"\n  {name.upper().replace('_', ' ')}  FAILED: {res['error']}")
        elif "skipped" in res:
            print(f"\n  {name.upper().replace('_', ' ')}  did not run: {res['skipped']}")
        elif mod is not None:
            print(mod.render_check(res))
    if args.out:
        print(f"\n  wrote {args.out}")
    # A check that errored carries pass=False and fails the run; one that skipped measured
    # nothing, which is printed above but is not a gate failure. Driven off KEY rather
    # than a hand-written list: retiring a check left a stale lookup here that crashed
    # main() AFTER the report was written and rendered, so the run lost only its exit
    # code -- and nothing covers main(), which is how it shipped.
    return 1 if failures(rep) else 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
