#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Does the carried state depend only on the tokens, or also on how they were fed?

Every accumulator a decoder layer carries -- the KV cache, a deltanet recurrent state, a conv
window, the V column sums -- is mathematically a function of the token prefix alone. The
SCHEDULE that fed it is not part of that function, so the same prefix reached two ways must
predict identically and any gap is state mishandling rather than quantization.

That invariance is what makes this sensitive where the rest of the suite is not. Legs A-C
compare the device to an fp32 reference, so a state fault has to outrun the model's own
quantization error to be visible. Here both sides are the SAME weights on the SAME silicon,
so everything except state handling cancels and the floor is zero rather than "some
irreducible error".

WHY THE NULLS ARE MEASURED AND NOT ASSUMED
==========================================
The routes do not all run the same kernels. A chunked prefill drives the int8 chunked
recurrence; decode steps drive the fp32 step kernel. They are NOT supposed to agree, so a
raw disagreement proves nothing -- and taking the smallest number in a sweep as "the floor"
is how a real defect gets mistaken for noise, and how noise gets mistaken for a defect. This
check therefore measures three nulls in the same run and states every result against the one
that applies to it:

  determinism     the same route twice                     must be EXACTLY zero, else the
                  device is nondeterministic or returned a stale program's output
  cross_kernel    a chunked prefill vs decode steps over   larger and irreducible BY DESIGN;
                  the same tokens, aligned handoff         reported, never gated

There used to be a third, "two unpadded schedules". It measured nothing: every partition of
p_end into whole-chunk calls sends the device the SAME sequence of chunk invocations --
(64,base=0), (64,64), (64,128) for [192], for [128,64] and for [64,64,64] alike -- because
a call boundary that falls on a chunk boundary is invisible below the host. It was a second
determinism run under another name, and the gate that read "the tolerance for every other
gate comes from here" was reading its own determinism back. Padding is what makes a
schedule reach the device differently, which is why the pad axis is the whole measurement.

THE FILLS ARE CHOSEN, NOT SAMPLED
=================================
Whether a chunk is padded at all depends on document length, so a corpus whose lengths
happen to be multiples of the chunk width cannot exercise this no matter how large it is
(--doc-len 256 against --chunk-len 128 is exactly that). The fills below are picked to land
on structure that is known to matter: full, one short of full, half, a quarter, and a pad
smaller than the conv kernel's window -- that last one because its replay destination would
overlap live tokens, which is its own corner case.

Usage, standalone or as part of the suite:

    python -m model_axscript.llm.evaluation.state_hygiene --artifact-dir build/...
    python -m model_axscript.llm.evaluation.divergence --artifact-dir build/... --phase hygiene
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import _single_seq as _ss

#: Conv kernel width K for the hybrid stacks this targets; the pad < K-1 fill probes the
#: corner where a host-side window replay cannot help even in principle.
_GRANULE = 64  # PWORD / RVV_CHUNK / SLOT_TOKENS all agree
#: Documents used for the prefill-vs-decode row. It is reported, not gated, and it is
#: the only route that still walks the decode graph -- which used to be 83% of this
#: check's cost -- so it does not need the sample size the gated rows do.
_CROSS_DOCS = 4
_CONV_K_DEFAULT = 4


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def _kl(a: np.ndarray, b: np.ndarray) -> float:
    """Mean KL(a || b) in millinats over the scored positions, device against device."""
    pa = torch.from_numpy(np.asarray(a)).float().log_softmax(-1)
    pb = torch.from_numpy(np.asarray(b)).float().log_softmax(-1)
    return float((pa.exp() * (pa - pb)).sum(-1).mean()) * 1e3


def _flip(a: np.ndarray, b: np.ndarray, margin: float) -> tuple[int, int]:
    """(confident disagreements, confident positions), with a as the reference side.

    Counted over every scored position, not just the handoff step: one position per document
    leaves the count far too small for the gate to resolve anything.
    """
    pa = torch.from_numpy(np.asarray(a)).float().log_softmax(-1)
    pb = torch.from_numpy(np.asarray(b)).float().log_softmax(-1)
    top2 = pa.topk(2, dim=-1).values
    conf = (top2[..., 0] - top2[..., 1]) >= margin
    return int((conf & (pa.argmax(-1) != pb.argmax(-1))).sum()), int(conf.sum())


def _score(dev, ids: list[int], pos: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(hidden, logits) for n teacher-forced steps from pos, continuing whatever state exists.

    Hidden drives detection and logits drive the reported KL and flip gate: the hidden state
    resolved a fill effect on 8 documents that 16 documents of KL could not, and it needs no
    reference model, so this whole check runs without CUDA. The handoff damage decays over
    the first few steps, so scoring a short run after it both powers the flip gate and keeps
    the measurement centred on where the fault actually lives.

    ONE decode-graph call per position. decode_step is that same call followed by the host
    head, so asking it for the logits after asking the runtime for the hidden ran the graph
    twice per position -- half this check's scoring cost, for data the first call already
    produced.
    """
    impl, rt, hp, ctx = dev._impl, dev._runtime, dev._host_params, dev._context_len
    h, lg = [], []
    for i in range(pos, pos + n):
        hid = rt.run(impl._decode_graph_name(), _ss.step_inputs(impl, hp, ids[i], i, ctx))
        h.append(np.asarray(hid).reshape(-1))
        lg.append(np.asarray(impl.compute_logits(hid, hp, runtime=rt)).reshape(-1))
    return np.stack(h), np.stack(lg)


def _conv_k(args) -> int:
    """The depthwise conv width, from the artifact's own config rather than a constant.

    The conv corner is at pad < K-1, so hardcoding K silently probes the wrong pads on any
    model whose conv is not 4 wide -- it would keep testing pad 2 on a K=8 model.
    """
    try:
        cfg = json.loads(
            (Path(args.artifact_dir) / "quantized_model" / "quantized_model.json").read_text()
        )["config"]
        return int(cfg.get("linear_conv_kernel_dim", _CONV_K_DEFAULT))
    except Exception:
        return _CONV_K_DEFAULT


def _ingest_all(dev, ids: list[int], spans: list[int]) -> np.ndarray:
    """Reach sum(spans) by prefill alone, as calls of the given sizes.

    prefill_hidden starts a new sequence, so only the first call may use it; the rest
    continue through _ingest. A call that is not a whole number of chunks pads its last
    chunk, which is the variable this check sweeps.

    Returns the hidden state at every real position. Reaching the handoff already computed
    it, so comparing two routes position by position costs nothing, and it widens the pad
    rows from the handful of positions a decode run scores to every position the chunking
    touches. What it does NOT do is add an independent experiment: the same route produced
    both, so this is more evidence about the same comparison, not a second one.
    """
    at, out = 0, []
    for i, n in enumerate(spans):
        if i == 0:
            h = _ss.prefill_hidden(
                dev._impl,
                dev._runtime,
                dev._host_params,
                ids[:n],
                dev._context_len,
                dev._chunk_len,
            )
        else:
            h = _ingest(dev, ids[at : at + n], at)
        out.append(np.asarray(h))
        at += n
    return np.concatenate(out, axis=1)


def _first_divergence(spans: list[int], chunk: int) -> int:
    """The first position whose chunk is not what a single-call prefill would have fed.

    Before it, a route hands the same tokens to the same kernel at the same chunk base, so
    its output must match the reference BIT FOR BIT -- an exactly-zero null over every one
    of those positions, for no device work. From it on the route is genuinely different and
    the arithmetic may legitimately reassociate, so that window is a measurement rather
    than an assertion.
    """
    at = 0
    for n in spans:
        for c0 in range(0, n, chunk):
            if at % chunk or min(chunk, n - c0) != chunk:
                return at
            at += chunk
    return at


def _prefill_gap(h: np.ndarray, h0: np.ndarray, split: int) -> dict:
    """Route against reference over the prefill states both runs already produced.

    `prefix_bad` counts positions before `split` that are not bit-identical. That null is
    exact, so the count needs no interval and no confidence margin: one such position is a
    defect. It is also where the breadth is -- every route contributes `split` positions
    per document, against the handful the decode arm scores.

    `pre_rel` covers the window after `split`, where a different chunking reassociates the
    int8 recurrence and exact equality is not owed. It measures the same quantity as the
    decode arm's rel L2 on many more positions, so it is reported beside it.
    """
    a = np.asarray(h, np.float64).reshape(h.shape[1], -1)
    b = np.asarray(h0, np.float64).reshape(h0.shape[1], -1)
    n = min(len(a), len(b))
    a, b, split = a[:n], b[:n], min(split, n)
    off = np.abs(a - b).max(1) > 0
    tail = slice(split, n)
    return {
        "prefix_bad": int(off[:split].sum()),
        "prefix_n": int(split),
        "pre_rel": _rel(a[tail], b[tail]) if n > split else 0.0,
        "pre_bad": int(off[tail].sum()),
        "pre_n": int(n - split),
    }


def _decoded(dev, ids: list[int], pos: int, base: int) -> None:
    """Reach pos by prefilling a whole number of chunks then decoding the remainder."""
    impl, rt, hp, ctx = dev._impl, dev._runtime, dev._host_params, dev._context_len
    _ss.prefill_hidden(impl, rt, hp, ids[:base], ctx, dev._chunk_len)
    for i in range(base, pos):
        _ss.decode_step(impl, rt, hp, ids[i], i, ctx)


def _chat(dev, ids: list[int], pos: int, base: int, rng) -> int:
    """Alternate partial prefills and decode runs, the shape a real conversation has.

    Turn lengths are drawn around the chunk width rather than as multiples of it, so most
    turns end on a padded chunk. Returns the number of padded turns, which is what makes the
    route's result interpretable when it fails.
    """
    impl, rt, hp, ctx = dev._impl, dev._runtime, dev._host_params, dev._context_len
    chunk = dev._chunk_len or pos
    at, padded, first = 0, 0, True
    while at < pos:
        prompt = min(int(rng.integers(max(1, chunk // 4), max(2, 2 * chunk))), pos - at)
        gen = min(int(rng.integers(1, max(2, chunk // 2))), pos - at - prompt)
        if first:
            _ss.prefill_hidden(impl, rt, hp, ids[:prompt], ctx, chunk)  # starts the sequence
            first = False
        else:
            _ingest(dev, ids[at : at + prompt], at)
        padded += bool(prompt % chunk)
        at += prompt
        for j in range(gen):
            _ss.decode_step(impl, rt, hp, ids[at + j], at + j, ctx)
        at += gen
    return padded


def _ingest(dev, chunk_ids, base: int) -> np.ndarray:
    """prefill_hidden's chunk loop without its state reset, so a turn CONTINUES the session.

    prefill_hidden always starts a new sequence, so a multi-turn route cannot call it more
    than once. Returns the hidden state at every real position, right-pad dropped: the
    prefill graph computes it whether or not the caller looks at it.
    """
    impl, rt, hp, ctx = dev._impl, dev._runtime, dev._host_params, dev._context_len
    step = dev._chunk_len or len(chunk_ids)
    out = []
    for c0 in range(0, len(chunk_ids), step):
        part = list(chunk_ids[c0 : c0 + step])
        h = np.asarray(
            rt.run(
                impl._prefill_graph_name(), _ss.chunk_inputs(impl, hp, part, base + c0, ctx, step)
            )
        )
        out.append(h[:, : len(part)])
    return np.concatenate(out, axis=1)


def pads_for(chunk: int, conv_k: int) -> list[int]:
    """Filler slots in the final call, chosen from ABSOLUTE structure, not fractions.

    The granularities these kernels actually have are fixed token counts: PWORD, the
    deltanet's RVV_CHUNK and the V-sum slot are all 64, and the conv window is conv_k - 1.
    Expressing the probes as fractions of the chunk made the coverage an accident of the
    chunk size -- at 128 the half-fill lands exactly on the 64-granule and chunk-1/chunk-2
    land on the conv corner, but at 512 every fraction is a multiple of 64 and nothing
    probes a partial granule at all.

    The list is longer than the number of pads any one document runs. Pads are spread
    across documents by pad_blocks rather than run on all of them, so widening the set
    costs nothing and buys distinct configurations, which is what finds a state fault.
    """
    want = [
        0,
        1,
        max(1, conv_k - 1),
        _GRANULE // 4,
        _GRANULE // 2,
        _GRANULE,
        chunk - _GRANULE // 2,
        chunk - 1,
    ]
    return sorted({p for p in want if 0 <= p < chunk})


def pad_blocks(pads: list[int], n_docs: int, per_doc: int, rng) -> list[list[int]]:
    """Which pads each document runs: a balanced incomplete block design.

    Running every pad on every document is a full factorial, the most expensive layout
    there is. It buys depth within a cell, and against a null that is EXACTLY zero depth
    is worth very little -- one differing position is already a defect, and there is no
    variance to average down. Spending the same device time on more distinct (document,
    pad) pairs covers more of where a state fault can hide.

    Documents are the blocking factor, so per-pad means stay unbiased; each pad lands on as
    near the same number of documents as divides. The cost is that a per-pad interval now
    rests on n_docs * per_doc / len(pads) documents rather than all of them, which is why
    every row prints its own n.
    """
    used = {p: 0 for p in pads}
    plan = []
    for _ in range(n_docs):
        pick = sorted(sorted(pads, key=lambda p: (used[p], rng.random()))[:per_doc])
        for p in pick:
            used[p] += 1
        plan.append(pick)
    return plan


def schedule(p_end: int, f: int, chunk: int) -> list[int]:
    """Prefill call sizes reaching p_end, whose final call carries f real tokens.

    f == chunk is the unpadded control: both calls are whole numbers of chunks. Below that
    the split leaves filler in two chunks -- pad f in the first call's last chunk and
    chunk - f in the second -- which is what a real conversation produces and what no
    single-call schedule can express.
    """
    return [p_end] if f >= p_end else [p_end - f, f]


def preflight(dev, docs, args) -> list[str]:
    """Cheap preconditions, checked before ANY check does expensive work.

    Everything here is knowable the moment the corpus exists. Discovering it after the fp32
    checks have run costs half an hour of device time and -- since the report is written only
    once every check has returned -- throws their results away with it, which is exactly what
    happened with the default ``--doc-len 256`` against the default ``--hygiene-base 256``.
    """
    chunk = dev._chunk_len
    if not chunk:
        return []  # run_leg skips cleanly; not a usage error
    base = base_for(args, chunk)
    if base < chunk:
        return [
            f"--hygiene-base {args.hygiene_base} rounds down to {base}, below one "
            f"chunk ({chunk}); raise it to at least {chunk}, or omit it and it is "
            f"derived as two chunks"
        ]
    need = base + chunk + args.hygiene_score + 1
    longest = max((len(d) for d in docs), default=0)
    if longest < need and not pack(docs, need):
        # Only offer a smaller base when one exists: it still has to be a whole chunk, so
        # below 2 chunks of headroom there is nothing to suggest but a longer document.
        fits = (longest - chunk - args.hygiene_score - 1) // chunk * chunk
        how = f"raise --doc-len to at least {need}" + (
            f", or lower --hygiene-base to {fits}"
            if fits >= chunk
            else f" (no --hygiene-base works at --doc-len {longest})"
        )
        return [
            f"the schedule check needs {need} tokens per document (--hygiene-base "
            f"{base} + chunk {chunk} + --hygiene-score {args.hygiene_score} + 1); the "
            f"longest of {len(docs)} is {longest} and the whole corpus holds only "
            f"{sum(len(d) for d in docs)}, too few to pack even one; {how}"
        ]
    return []


def pack(docs, need: int) -> list[list[int]]:
    """Concatenate consecutive documents until each reaches `need` tokens.

    Without this the check silently runs on whichever source happens to produce long
    documents -- at chunk 128 that is wikitext alone, so the four chat-formatted sources,
    the ones carrying assistant turns and the end-of-text token, were excluded from the
    state checks entirely. Packing keeps their token distribution and simply makes the
    sequences long enough to reach a handoff. Documents are joined in corpus order, so the
    packing is deterministic.
    """
    out, cur = [], []
    for d in docs:
        cur = cur + list(d)
        if len(cur) >= need:
            out.append(cur)
            cur = []
    return out


def base_for(args, chunk: int) -> int:
    """Tokens ingested as whole chunks before the handoff under test.

    Derived from the chunk, not a fixed token count. The old default of 256 happened to suit
    chunk 128 and silently collapsed above it: at chunk 512 it rounded down to zero, below
    one chunk, and the check skipped having measured nothing. Two chunks reproduces the old
    value at 128 and scales; one chunk is the floor, since the unpadded null is the two-call
    schedule [base][chunk] and both calls must be whole.
    """
    if args.hygiene_base is None:
        return 2 * chunk
    return args.hygiene_base - (args.hygiene_base % chunk)


def docs_for(docs, args, chunk: int, limit: int | None = None) -> list[list[int]]:
    """The documents this check will actually run on.

    One rule, called by the check and by the pricing, because the two disagreeing is how an
    estimate silently becomes wrong: the price model once assumed the 16 documents that were
    individually long enough while the check packed and ran 23.
    """
    base = base_for(args, chunk)
    need = base + chunk + args.hygiene_score + 1
    long_enough = [list(d) for d in docs if len(d) >= need]
    enough = long_enough if len(long_enough) >= len(docs) // 2 else pack(docs, need)
    # Capped AFTER packing: the caller used to slice to the allocated count first, so
    # six documents of 168 tokens packed down to two and the check ran a third of
    # its sample while being priced for all of it.
    return enough[:limit]


def run_check(dev, docs, args, progress=None, limit=None) -> dict:
    """The schedule-consistency check. `docs` is a sequence of token-id lists."""
    chunk = dev._chunk_len
    if not chunk:
        return {"skipped": "the artifact has no chunked prefill, so no chunk can be padded"}
    base = base_for(args, chunk)
    if base < chunk:  # preflight reports this; skip rather than abort
        return {"skipped": f"--hygiene-base must be at least one chunk ({chunk})"}
    docs = docs_for(docs, args, chunk, limit)
    if not docs:  # preflight reports this; skip rather than abort
        return {"skipped": "no held-out document is long enough, even packed"}
    rng = np.random.default_rng(args.hygiene_seed)

    conv_k = _conv_k(args)
    pads = pads_for(chunk, conv_k)
    p_end = base + chunk  # a whole number of chunks: [p_end] is unpadded

    # Pad 0 is dropped: schedule(p_end, chunk, chunk) is [base, chunk], a whole-chunk
    # partition, which reaches the device as the reference's own call sequence. It was a
    # third run of the determinism route, paid for once as a pad row and once as a null.
    padded = [p for p in pads if p]
    per_doc = max(1, min(args.hygiene_pads_per_doc, len(padded)))
    plan = pad_blocks(padded, len(docs), per_doc, rng)

    det, chat, cross = [], [], []
    pairs: dict[int, list] = {p: [] for p in padded}
    if progress is not None:
        progress.start("consistency-schedule", len(docs))
    _ingest_all(dev, docs[0], [p_end])
    _score(dev, docs[0], p_end, 1)  # stale first run

    def route(ids, spans, H0, h0, l0) -> dict:
        """One prefill schedule, measured both ways.

        The prefill trace gives every position up to the handoff and costs nothing beyond
        reaching it; the decode run after it asks the separate question of whether the
        carried state is still right once the other kernel picks it up. Neither subsumes
        the other, which is why both are kept.
        """
        H = _ingest_all(dev, ids, spans)
        h, lg = _score(dev, ids, p_end, args.hygiene_score)
        f, nc = _flip(l0, lg, args.conf_margin)
        return {
            **_prefill_gap(H, H0, _first_divergence(spans, chunk)),
            "rel": _rel(h, h0),
            "kl": _kl(l0, lg),
            "flip": f,
            "nconf": nc,
        }

    def scored(ids, h0, l0) -> dict:
        """The decode-scored arm alone, for a route whose trace interleaves decode steps
        and so has no position-by-position prefill counterpart to compare."""
        h, lg = _score(dev, ids, p_end, args.hygiene_score)
        f, nc = _flip(l0, lg, args.conf_margin)
        return {
            "rel": _rel(h, h0),
            "kl": _kl(l0, lg),
            "flip": f,
            "nconf": nc,
            "pre_rel": 0.0,
            "pre_bad": 0,
            "pre_n": 0,
            "prefix_bad": 0,
            "prefix_n": 0,
        }

    for n, ids in enumerate(docs):
        # The reference: reach p_end by prefill alone, nothing padded anywhere.
        H0 = _ingest_all(dev, ids, [p_end])
        h0, l0 = _score(dev, ids, p_end, args.hygiene_score)
        det.append(route(ids, [p_end], H0, h0, l0))
        # The pad axis, one block of pads per document. Every route reaches p_end and is
        # scored at the SAME positions, so the comparison is paired on identical tokens and
        # the kernel is held fixed -- both sides are prefill.
        for pd in plan[n]:
            pairs[pd].append(route(ids, schedule(p_end, chunk - pd, chunk), H0, h0, l0))
        # Reported, not gated: prefill vs decode is a genuine kernel difference and this is
        # the only row that measures it. Kept because a change in it is worth seeing.
        if n < _CROSS_DOCS:
            _decoded(dev, ids, p_end, base)
            cross.append(scored(ids, h0, l0))
        npad = _chat(dev, ids, p_end, base, rng)
        chat.append({**scored(ids, h0, l0), "npad": npad})
        if progress is not None:
            progress.step()

    from .divergence import clopper_pearson

    boot = np.random.default_rng(args.hygiene_seed + 1)
    n_boot = max(1, args.n_boot)

    def resample(n):
        """One set of document indices per bootstrap draw, shared by every statistic.

        Documents are the independent unit -- every route runs on all of them -- so reusing
        the SAME draw across routes keeps their intervals comparable rather than inflating
        them with variance that cancels in the real comparison.
        """
        return boot.integers(0, n, (n_boot, n))

    draws: dict[int, np.ndarray] = {}

    def agg(rows):
        n = len(rows)
        col = lambda k: np.asarray([r[k] for r in rows], np.float64)
        idx = draws.setdefault(n, resample(n))
        q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
        rel, kl, pre = col("rel"), col("kl"), col("pre_rel")
        lo_f, hi_f = clopper_pearson(int(col("flip").sum()), max(int(col("nconf").sum()), 1))
        return {
            "rel_l2": float(rel.mean()),
            "rel_l2_max": float(rel.max()),
            "rel_l2_ci": q(rel[idx].mean(1)),
            "kl_mnats": float(kl.mean()),
            "kl_max": float(kl.max()),
            "kl_ci": q(kl[idx].mean(1)),
            "flip_conf": int(col("flip").sum()),
            "n_conf": int(col("nconf").sum()),
            "flip_ci": [lo_f, hi_f],
            # The prefill arm. pre_rel measures what rel_l2 measures, but over the
            # whole window the chunking touches rather than --hygiene-score positions
            # past it. prefix_bad counts against an exactly-zero null, so it carries no
            # interval: one is already a failure.
            "pre_rel": float(pre.mean()),
            "pre_rel_max": float(pre.max()),
            "pre_rel_ci": q(pre[idx].mean(1)),
            "pre_bad": int(col("pre_bad").sum()),
            "pre_n": int(col("pre_n").sum()),
            "prefix_bad": int(col("prefix_bad").sum()),
            "prefix_n": int(col("prefix_n").sum()),
            "n": n,
            "_rel": rel,
        }

    xk = agg(cross) if cross else None
    out = {
        "chunk_len": chunk,
        "base": base,
        "conv_k": conv_k,
        "documents": len(docs),
        "pads_per_doc": per_doc,
        "pad_set": padded,
        "nulls": {"determinism": agg(det)},
        "prefill_vs_decode": xk,
        "pads": {},
        "chat": {**agg(chat), "padded_turns": float(np.mean([r["npad"] for r in chat]))},
    }

    # Both nulls are EXACTLY zero -- the device is deterministic, and two unpadded prefill
    # schedules reaching the same position agree bit for bit (measured 0.0000e+00 on every
    # document of every build tried). So a padded schedule is quoted against zero, not
    # against a ratio. The old cross-kernel null was 0.037, the same size as the residual a
    # padded chunk still leaves, so every pad read as 1.00x and passed: the check was
    # validating against a yardstick as large as the error it was looking for.
    limit = args.hygiene_baseline + args.hygiene_tol
    null_rate = out["nulls"]["determinism"]["flip_conf"] / max(
        out["nulls"]["determinism"]["n_conf"], 1
    )

    def flips_ok(a):
        lo, _ = clopper_pearson(a["flip_conf"], max(a["n_conf"], 1))
        return lo <= null_rate

    def judge(a):
        # Fail on the INTERVAL, not the point estimate: a value whose lower bound sits
        # under the limit is not distinguishable from clean on this many documents.
        return a["rel_l2_ci"][0] <= limit and flips_ok(a)

    for pd in padded:
        a = agg(pairs[pd])
        a["pad"] = pd
        a["fill"] = (chunk - pd) / chunk
        a["pass"] = judge(a) and a["prefix_bad"] == 0
        out["pads"][str(pd)] = a
    out["chat"]["pass"] = judge(out["chat"])
    out["limit"] = limit
    # The exact arm, pooled over every route that has one. Its null is bit-equality, so
    # the only useful summary is how many positions were compared and how many differed --
    # and the count of positions is the check's real sample size, some two orders of
    # magnitude above the confident-flip count it used to rest on.
    exact_rows = [out["nulls"]["determinism"], *out["pads"].values()]
    out["exact"] = {
        "bad": sum(v["prefix_bad"] for v in exact_rows),
        "n": sum(v["prefix_n"] for v in exact_rows),
    }
    out["gates"] = {
        "determinism": out["nulls"]["determinism"]["rel_l2_max"] == 0.0,
        "exact_prefix": out["exact"]["bad"] == 0,
        "pads": all(v["pass"] for v in out["pads"].values()),
        "chat": out["chat"]["pass"],
    }
    out["pass"] = all(out["gates"].values())
    for d in (*out["nulls"].values(), *out["pads"].values(), out["chat"], *([xk] if xk else [])):
        d.pop("_rel", None)
    return out


def render_check(h: dict) -> str:
    if "skipped" in h:
        return f"\n  schedule consistency: skipped -- {h['skipped']}"
    n = h["nulls"]
    o = [
        f"\n  SCHEDULE CONSISTENCY   chunk {h['chunk_len']}, conv K {h['conv_k']}, "
        f"{h['documents']} documents, every route reaches {h['base'] + h['chunk_len']}",
        "  Every route below reaches the SAME position by prefill only and is scored on the",
        "  SAME tokens, so the kernel is held fixed and only the chunking varies.",
        f"  Pads are spread {h['pads_per_doc']} per document over {len(h['pad_set'])}"
        f" values, so each pad row carries its own n.\n",
        f"  {'null':<34}{'rel L2':>11}{'max':>11}{'KL mnat':>10}{'flip@conf':>12}",
    ]
    for key, label, note in (("determinism", "same route twice", "must be exactly 0"),):
        a = n[key]
        o.append(
            f"  {label:<34}{a['rel_l2']:>11.3e}{a['rel_l2_max']:>11.3e}"
            f"{a['kl_mnats']:>10.2f}{'%s/%s' % (a['flip_conf'], a['n_conf']):>12}   {note}"
        )
    if h.get("prefill_vs_decode"):
        a = h["prefill_vs_decode"]
        o.append(
            f"  {'prefill vs decode':<34}{a['rel_l2']:>11.3e}{a['rel_l2_max']:>11.3e}"
            f"{a['kl_mnats']:>10.2f}{'%s/%s' % (a['flip_conf'], a['n_conf']):>12}"
            f"   reported, not gated ({a['n']} docs)"
        )
    e = h["exact"]
    o += [
        "",
        f"  EXACT PREFIX   {e['bad']} of {e['n']} positions differ",
        "  Positions a route fed in the same chunk at the same base as the reference, so",
        "  the arithmetic is identical and the answer must be too. No interval applies and",
        "  no confidence margin is needed: one differing position is a defect. The prefill",
        "  states are a by-product of reaching the handoff, so this costs no device time.",
        "",
        f"  {'final call':<20}{'pad':>4}{'docs':>5}{'rel L2':>11}{'95% CI':>21}"
        f"{'prefill rel':>12}{'flip@conf':>11}{'':>7}",
    ]

    def row(label, v, note=""):
        ci = f"[{v['rel_l2_ci'][0]:.2e}, {v['rel_l2_ci'][1]:.2e}]"
        pre = f"{v['pre_rel']:.3e}" if v["pre_n"] else "-"
        return (
            f"  {label:<20}{v.get('pad', '~'):>4}{v['n']:>5}{v['rel_l2']:>11.3e}{ci:>21}"
            f"{pre:>12}{'%s/%s' % (v['flip_conf'], v['n_conf']):>11}"
            f"{'ok' if v['pass'] else 'FAIL':>7}{note}"
        )

    for k in sorted(h["pads"], key=lambda x: int(x)):
        v = h["pads"][k]
        o.append(row(f"{int(h['chunk_len'] - int(k))} real ({v['fill']:.2f})", v))
    o.append(
        row("chat schedule", h["chat"], f"   {h['chat']['padded_turns']:.1f} padded turns/doc")
    )
    g = h["gates"]
    o += [
        "",
        f"  GATES  determinism {'ok' if g['determinism'] else 'FAIL'}"
        f"   exact prefix {'ok' if g['exact_prefix'] else 'FAIL'}"
        f"   pads {'ok' if g['pads'] else 'FAIL'}"
        f"   chat {'ok' if g['chat'] else 'FAIL'}"
        f"   ->  {'PASS' if h['pass'] else 'FAIL'}",
        f"  The null is exactly zero, so a padded schedule is judged against "
        f"{h['limit']:.3f} rel L2",
        "  (--hygiene-baseline + --hygiene-tol), not against a ratio to an irreducible",
        "  figure. Any non-zero here is state the chunking carried and the tokens did not.",
        "  'prefill rel' is the same quantity as 'rel L2' measured over every position the",
        "  chunking touches instead of the scored tail; it is reported until a baseline",
        "  exists for it, then it should become the gated one.",
    ]
    return "\n".join(o)


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--hygiene-base",
        type=int,
        default=None,
        help="tokens ingested as whole chunks before the handoff under test; "
        "default is two chunks, which is 256 at the usual chunk 128 and "
        "scales with the artifact instead of being a magic number",
    )
    p.add_argument(
        "--hygiene-baseline",
        type=float,
        default=0.0,
        help="known rel L2 a padded schedule may already carry, to gate on "
        "REGRESSION from it. The null is exactly zero, so the default gates "
        "on zero and the shipping build fails it at ~0.037 -- which is the "
        "honest state of a residual that is diagnosed but unfixed",
    )
    p.add_argument(
        "--hygiene-tol",
        type=float,
        default=0.01,
        help="allowed excess over --hygiene-baseline, in rel L2",
    )
    p.add_argument(
        "--hygiene-score",
        type=int,
        default=4,
        help="teacher-forced positions decoded after each handoff. No longer the "
        "check's only evidence -- the prefill trace now supplies every "
        "position up to the handoff for free -- so this buys depth where "
        "the damage decays anyway, and 4 costs half what 8 did",
    )
    p.add_argument(
        "--hygiene-pads-per-doc",
        type=int,
        default=3,
        help="pad values each document runs, out of the full set. Below the set "
        "size this is an incomplete block design: the same device time "
        "covers more distinct (document, pad) pairs, which is what an "
        "exactly-zero null rewards, at the cost of a shorter n behind each "
        "pad's interval",
    )
    p.add_argument("--hygiene-seed", type=int, default=0, help="chat turn-plan RNG")


def main(argv=None) -> int:
    from .divergence import main as divergence_main

    return divergence_main(list(argv or []) + ["--phase", "hygiene"])


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv[1:]))
