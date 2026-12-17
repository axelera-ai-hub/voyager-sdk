#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Does a messy chat history leave the carried state wrong? A tripwire, not a measurement.

Two things make this cheap enough to run on every build.

WHERE THE COMPARISON IS TAKEN
=============================
Every route ends by prefilling the same whole chunk of the same tokens at the same absolute
position, so that final call reaches the device as a byte-identical invocation whatever came
before it:

    whole-call history   ...  (64 real @280 in 64)   <- compared
    ragged-call history  ...  (64 real @280 in 64)   <- compared

Nothing about that chunk's own arithmetic can differ, so the entire difference in its output
is attributable to the state that came in. Measuring inside the padded chunk instead -- as
the schedule check does -- mixes a real defect with the legitimate reassociation of the very
chunk being padded.

WHAT IS HELD FIXED
==================
The turn boundaries. A plan fixes the prompt lengths and the generation lengths once, and
the variants differ ONLY in how each prompt is split into prefill calls: one whole call, or
several that end mid-chunk. So every variant decodes the same tokens at the same positions,
and the prefill-versus-decode kernel difference -- measured at 0.037, the same size as the
residual a padded chunk leaves, which is what made the old ratio gates meaningless -- is
bit-identical on both sides and cancels exactly. What survives is padding alone.

That is also why there is no third "pad-free but differently shaped" route. Any whole-chunk
partition of a prompt reaches the device as the same sequence of chunk invocations, so such
a route can only re-measure determinism. It was tried; it measured nothing.

WHAT THIS CATCHES, AND WHAT IT DOES NOT
=======================================
Gross state corruption, which is the class that has actually occurred here: the
causal_conv1d window offset showed as handoff KL +812.35 against +0.19 once fixed. Seeing a
four thousand-fold effect takes a handful of documents and a loose threshold, not a powered
sample -- so the statistic is a MAX over documents against a generous absolute bound, and
there is no bootstrap here at all.

It is blind to subtle drift, and it cannot say WHICH pad is responsible. Both of those are
consistency-schedule's job, which is why that check is not in the routine group: localising
a pad needs a bootstrap over documents, about 34 of them.

Usage:

    python -m model_axscript.llm.evaluation.divergence --artifact-dir build/... \
        --checks consistency-handoff
"""

from __future__ import annotations

import argparse

import numpy as np

from . import _single_seq as _ss
from .state_hygiene import _flip, _ingest, _kl, _rel, pack


def _share(total: int, parts: int, rng) -> list[int]:
    """`total` split into `parts` positive pieces."""
    if parts <= 1:
        return [total]
    cuts = sorted(rng.choice(range(1, total), parts - 1, replace=False).tolist())
    edges = [0, *cuts, total]
    return [edges[i + 1] - edges[i] for i in range(parts)]


def _ragged(prompt: int, chunk: int, rng) -> list[int]:
    """Split one prompt into prefill calls that end mid-chunk.

    A call pads its last chunk exactly when its LENGTH is not a whole number of chunks, so
    the lengths are what get forced off the boundary -- not the cut positions. Without that
    a one-chunk prompt came through as a single aligned call and two turns in three
    exercised no padding at all. Roughly one call per chunk of prompt, plus one, which is
    the shape a session that streams its prompt actually has.
    """
    k = max(2, prompt // chunk + 1)
    cuts = sorted(rng.choice(range(1, prompt), min(k, prompt) - 1, replace=False).tolist())
    edges = [0, *cuts, prompt]
    out = [edges[i + 1] - edges[i] for i in range(len(edges) - 1)]
    for i in range(len(out) - 1):
        if out[i] % chunk == 0:
            out[i] -= 1
            out[i + 1] += 1
    return out


def turn_plan(blocks: int, decode: int, turns: int, chunk: int, rng) -> dict:
    """Turn boundaries, then two ways of splitting each prompt into prefill calls.

    The boundaries -- and so every decoded token, and every position anything is scored at
    -- are IDENTICAL in both. Only the prefill call sizes differ, which is what makes the
    ragged variant's reading pure padding rather than padding plus a kernel difference.
    """
    gens = _share(decode, turns, rng)
    prompt_blocks = _share(blocks, turns, rng)
    prompts = [chunk * b for b in prompt_blocks]
    return {
        "gens": gens,
        "prompts": prompts,
        "whole": [[p] for p in prompts],
        "ragged": [_ragged(p, chunk, rng) for p in prompts],
    }


def _history(dev, ids: list[int], calls: list[list[int]], gens: list[int]) -> int:
    """Prompt, generate, prompt, generate... the shape a real session has.

    `calls[i]` is how turn i's prompt is handed over, as one or more prefill calls.
    Returns the position reached, which every variant of a plan shares.
    """
    impl, rt, hp, ctx = dev._impl, dev._runtime, dev._host_params, dev._context_len
    at, first = 0, True
    for turn, g in zip(calls, gens):
        for n in turn:
            if first:
                # starts the sequence
                _ss.prefill_hidden(impl, rt, hp, ids[:n], ctx, dev._chunk_len)
                first = False
            else:
                _ingest(dev, ids[at : at + n], at)
            at += n
        for j in range(g):
            _ss.decode_step(impl, rt, hp, ids[at + j], at + j, ctx)
        at += g
    return at


def _probe(dev, ids: list[int], pos: int) -> tuple[np.ndarray, np.ndarray]:
    """The comparison: one whole chunk of prefill at `pos`, and its logits.

    Full, and at a fixed base, so this call is identical in every route and only the state
    reaching it can move the answer.
    """
    h = _ingest(dev, ids[pos : pos + dev._chunk_len], pos)
    return h, np.asarray(dev._impl.compute_logits_seq(h, dev._host_params, runtime=dev._runtime))


def p_end_for(args, chunk: int) -> int:
    """Where the probe chunk starts: whole chunks of prompt plus the decoded tokens."""
    return args.handoff_blocks * chunk + args.handoff_decode


def docs_for(docs, args, chunk: int, limit: int | None = None) -> list[list[int]]:
    """Documents long enough to hold a history and the probe chunk after it, packing
    shorter ones so the chat-formatted sources are not silently excluded."""
    need = p_end_for(args, chunk) + chunk
    long_enough = [list(d) for d in docs if len(d) >= need]
    enough = long_enough if len(long_enough) >= len(docs) // 2 else pack(docs, need)
    # Capped AFTER packing: the caller used to slice to the allocated count first, so
    # six documents of 168 tokens packed down to two and the check ran a third of
    # its sample while being priced for all of it.
    return enough[:limit]


def preflight(dev, docs, args) -> list[str]:
    """Checked before any device work: everything here is knowable from the corpus."""
    chunk = dev._chunk_len
    if not chunk:
        return []
    if min(args.handoff_blocks, args.handoff_decode) < args.handoff_turns:
        return [
            f"--handoff-turns {args.handoff_turns} needs at least that many prefill "
            f"chunks (--handoff-blocks {args.handoff_blocks}) and decoded tokens "
            f"(--handoff-decode {args.handoff_decode}), since every turn has both"
        ]
    if not docs_for(docs, args, chunk):
        need = p_end_for(args, chunk) + chunk
        return [
            f"the handoff check needs {need} tokens per document "
            f"(--handoff-blocks {args.handoff_blocks} x chunk {chunk} + "
            f"--handoff-decode {args.handoff_decode} + one probe chunk); the whole "
            f"corpus holds {sum(len(d) for d in docs)}, too few to pack even one"
        ]
    return []


def run_check(dev, docs, args, progress=None, limit=None) -> dict:
    """The handoff tripwire. `docs` is a sequence of token-id lists."""
    chunk = dev._chunk_len
    if not chunk:
        return {"skipped": "the artifact has no chunked prefill, so no chunk can be padded"}
    docs = docs_for(docs, args, chunk, limit)
    if not docs:
        return {"skipped": "no held-out document is long enough, even packed"}
    rng = np.random.default_rng(args.handoff_seed)
    pos = p_end_for(args, chunk)

    if progress is not None:
        progress.start("consistency-handoff", len(docs))
    _history(dev, docs[0], [[chunk]], [1])
    _probe(dev, docs[0], pos)  # stale first run

    rows = []
    for ids in docs:
        plan = turn_plan(args.handoff_blocks, args.handoff_decode, args.handoff_turns, chunk, rng)
        seen = {}
        for name in ("whole", "det", "ragged"):
            calls = plan["whole" if name == "det" else name]
            reached = _history(dev, ids, calls, plan["gens"])
            assert reached == pos, f"{name} reached {reached}, not {pos}"
            seen[name] = _probe(dev, ids, pos)
        h0, l0 = seen["whole"]
        row = {
            "calls": sum(len(c) for c in plan["ragged"]),
            "padded_calls": sum(1 for c in plan["ragged"] for n in c if n % chunk),
        }
        for name in ("det", "ragged"):
            h, lg = seen[name]
            f, nc = _flip(l0, lg, args.conf_margin)
            off = np.abs(np.asarray(h, np.float64) - np.asarray(h0, np.float64))
            row[name] = {
                "rel": _rel(h, h0),
                "kl": _kl(l0, lg),
                "flip": f,
                "nconf": nc,
                "bad": int((off.reshape(h.shape[1], -1).max(1) > 0).sum()),
            }
        rows.append(row)
        if progress is not None:
            progress.step()

    def agg(name):
        col = lambda k: np.asarray([r[name][k] for r in rows], np.float64)
        return {
            "rel_l2": float(col("rel").mean()),
            "rel_l2_max": float(col("rel").max()),
            "kl_mnats": float(col("kl").mean()),
            "kl_max": float(col("kl").max()),
            "flip_conf": int(col("flip").sum()),
            "n_conf": int(col("nconf").sum()),
            "bad": int(col("bad").sum()),
            "n_positions": len(rows) * chunk,
        }

    limit = args.handoff_baseline + args.handoff_tol
    out = {
        "chunk_len": chunk,
        "probe_at": pos,
        "documents": len(rows),
        "limit": limit,
        "prefill_calls": float(np.mean([r["calls"] for r in rows])),
        "padded_calls": float(np.mean([r["padded_calls"] for r in rows])),
        "determinism": agg("det"),
        "ragged": agg("ragged"),
    }
    # The MAX, not a mean with an interval. A tripwire asks whether any document trips it,
    # and each document is an independent chance to; there is nothing here to average down,
    # and a bootstrap over six documents would say less than the max does.
    out["gates"] = {
        "determinism": out["determinism"]["rel_l2_max"] == 0.0 and out["determinism"]["bad"] == 0,
        "ragged": out["ragged"]["rel_l2_max"] <= limit,
    }
    out["pass"] = all(out["gates"].values())
    return out


def render_check(h: dict) -> str:
    if "skipped" in h:
        return f"\n  handoff consistency: skipped -- {h['skipped']}"
    o = [
        f"\n  HANDOFF CONSISTENCY (tripwire)   chunk {h['chunk_len']}, "
        f"{h['documents']} documents, {h['padded_calls']:.1f} of "
        f"{h['prefill_calls']:.1f} prefill calls per document end mid-chunk",
        "  Both routes share every turn boundary, so they decode the same tokens at the",
        "  same positions and differ only in the prefill call sizes. Both then prefill the",
        f"  same whole chunk at position {h['probe_at']} -- a byte-identical call, so only",
        "  the state reaching it can move the answer.",
        "",
        f"  {'route':<28}{'rel L2':>11}{'max':>11}{'KL mnat':>10}{'flip@conf':>12}"
        f"{'differing':>12}",
    ]
    for key, label, note in (
        ("determinism", "same history twice", "must be exactly 0"),
        ("ragged", "ragged prefill calls", ""),
    ):
        a = h[key]
        o.append(
            f"  {label:<28}{a['rel_l2']:>11.3e}{a['rel_l2_max']:>11.3e}"
            f"{a['kl_mnats']:>10.2f}{'%s/%s' % (a['flip_conf'], a['n_conf']):>12}"
            f"{'%s/%s' % (a['bad'], a['n_positions']):>12}   {note}"
        )
    g = h["gates"]
    o += [
        "",
        f"  GATES  determinism {'ok' if g['determinism'] else 'FAIL'}"
        f"   ragged max {h['ragged']['rel_l2_max']:.3e} vs limit {h['limit']:.3g}"
        f" {'ok' if g['ragged'] else 'FAIL'}"
        f"   ->  {'PASS' if h['pass'] else 'FAIL'}",
        "  The limit is deliberately loose. The kernel difference cancels here, so what",
        "  is left on a correct build is reassociation -- and the defect class this is",
        "  sized for ran thousands of times that. Tighten it only against a recorded",
        "  --handoff-baseline, and use consistency-schedule to localise a pad.",
    ]
    return "\n".join(o)


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--handoff-docs",
        type=int,
        default=6,
        help="documents for consistency-handoff. Small on purpose: the gated "
        "statistic is a max against a loose bound, and the effect it is "
        "sized for is orders of magnitude above it, so documents buy "
        "chances to trip rather than precision",
    )
    p.add_argument(
        "--handoff-blocks",
        type=int,
        default=4,
        help="whole chunks of prompt across the history, before the probe chunk",
    )
    p.add_argument(
        "--handoff-decode",
        type=int,
        default=24,
        help="tokens decoded across the history. A decode step is ~17x a prefill "
        "token, so this is the check's cost dial",
    )
    p.add_argument(
        "--handoff-turns",
        type=int,
        default=3,
        help="prompt/generate turns; each needs at least one prefill chunk and "
        "one decoded token",
    )
    p.add_argument(
        "--handoff-baseline",
        type=float,
        default=0.0,
        help="rel L2 a ragged history is known to already carry on this "
        "artifact, to gate on REGRESSION from it",
    )
    p.add_argument(
        "--handoff-tol",
        type=float,
        default=0.5,
        help="allowed excess over --handoff-baseline, in rel L2. Loose by "
        "design: it passes the ~4e-02 reassociation a correct build leaves "
        "with an order of magnitude spare, and still catches the state "
        "corruption this exists to find",
    )
    p.add_argument("--handoff-seed", type=int, default=0, help="turn-plan RNG")


def main(argv=None) -> int:
    from .divergence import main as divergence_main

    return divergence_main(list(argv or []) + ["--checks", "consistency-handoff"])


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv[1:]))
