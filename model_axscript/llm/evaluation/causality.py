#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Do the logits at a position depend on tokens that come AFTER it?

Every other check in this suite compares two computations and has to establish how much
disagreement is legitimate first: the accuracy checks carry the model's own quantization error, and the
schedule check has to measure a cross-kernel null because a chunked prefill and a decode
step genuinely run different algorithms. This check needs none of that. Causality is structural,
not numerical -- logits at position p are a function of tokens 0..p and of nothing else -- so
changing a LATER token must move position p by exactly zero. Determinism on this hardware
measures 0.000e+00, so zero is achievable and any non-zero is a defect.

That exactness is the point. It is the only gate here with no tolerance to argue about, no
dependence on the bundle, and no dependence on whether the corpus happens to contain
documents of an awkward length.

WHAT IT COVERS THAT NOTHING ELSE DOES
=====================================
The schedule check actively HIDES prefill-only faults: its cross-kernel null is a chunked
prefill against decode steps, so anything wrong in prefill alone inflates the null instead of
tripping a gate -- and the fill gates are calibrated against that null, so a prefill fault
makes them more permissive. This check is what sees those.

The probe and the readout must sit in the SAME chunk. Across chunks causality holds
trivially: the earlier chunk was computed before the later one existed, so a violation there
would be a different (and much louder) bug.

READ THE REACH, NOT JUST THE MAGNITUDE
======================================
How far back a violation extends localises it. Reaching all the way to position 0 means a
term applied across a whole KV tile; reaching back K-1 means a conv window; reaching back
within 64 means something at slot granularity. A red gate should point at a mechanism.

KNOWN BASELINE. Qwen3.5-0.8B AxQ8 violates this today, and it is diagnosed: ``axq_sdpa``
puts P on an unsigned 255 grid by storing q-128, so a masked key contributes -128*V[r] and
``_flash_vsum``'s +128*sum_j V[j] cancels it -- exactly in integers, in FLOAT18 on the
device, which holds integers exactly only to 2048 against an int26 accumulator reaching
~16.6M. Its signature here is a profile that is FLAT with distance and reaches position 0:
the term is applied across a whole KV tile, so it does not decay the way a conv window or a
slot-granular fault would.

Measured 2.10 logits over 20 documents x 2 variants, with a per-distance mean near 0.6.
Pass --causality-baseline 2.5 to gate on REGRESSION while the fix (per-tile V centring,
worth +87.5%) is outstanding; without it the gate is exact zero and fails, which is the
honest default for an unfixed defect.

The gated statistic is a MAX, and a max grows with sample size -- 1.78 at 4 documents x 1
variant against 2.10 at 20 x 2. So a baseline is only comparable against the same --docs and
--causality-variants, and the default tolerance carries headroom for that. Once the defect
is fixed this stops mattering: the gate returns to exact zero, where sample size only ever
helps.
"""

from __future__ import annotations

import argparse

import numpy as np


def _delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-position max |logit difference| between two runs."""
    return np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max(axis=-1)


def _variants(ids: list[int], j: int, n: int, rng) -> list[list[int]]:
    """Copies of ids with token j replaced. Content is irrelevant to the invariant, but a
    token drawn from the same document keeps the perturbation in-distribution rather than
    exercising an embedding the model never sees."""
    pool = [t for t in dict.fromkeys(ids) if t != ids[j]]
    out = []
    for t in (rng.permutation(pool)[:n] if pool else []):
        v = list(ids)
        v[j] = int(t)
        out.append(v)
    return out


def docs_for(docs, args, chunk: int, limit: int | None = None) -> list[list[int]]:
    """The documents this check will actually run on, capped AFTER the length filter.

    Capping first and filtering second is how 20 allocated documents became 19 run, and --
    in the checks that pack -- how 6 became 2. One rule, called by the check and by the
    allocator, so the pricing counts what the run counts.
    """
    return [list(d) for d in docs if len(d) >= chunk][:limit]


def run_check(dev, docs, args, progress=None, limit=None) -> dict:
    chunk = dev._chunk_len
    if not chunk:
        return {"skipped": "the artifact has no chunked prefill"}
    rng = np.random.default_rng(args.causality_seed)
    # Two fills: a whole chunk, and one short enough that the final chunk is PADDED. The
    # mask is what the 255-grid offset interacts with, so a violation can differ between them.
    fills = [chunk, chunk - args.causality_pad]
    docs = docs_for(docs, args, chunk, limit)
    if not docs:
        return {"skipped": f"no held-out document reaches {chunk} tokens"}

    out = {"chunk_len": chunk, "documents": len(docs), "fills": {}}
    if progress is not None:  # two fills, so the unit of work is a (fill, document)
        progress.start("consistency-causality", len(docs) * len([f for f in fills if f >= 4]))
    for fill in fills:
        if fill < 4:
            continue
        j = fill - 1  # perturb the last real token: the most readouts
        worst, reach, prof = 0.0, 0, []
        for ids_full in docs:
            if progress is not None:
                progress.step()
            ids = list(ids_full[:fill])
            base = dev._row_logits(ids)[:j]
            for v in _variants(ids, j, args.causality_variants, rng):
                d = _delta(base, dev._row_logits(v)[:j])
                if d.max() > worst:
                    worst = float(d.max())
                nz = np.nonzero(d)[0]
                if nz.size:
                    reach = max(reach, int(j - nz.min()))
                prof.append(d)
        p = np.stack(prof).mean(0) if prof else np.zeros(j)
        # Distance from the perturbed token, so the profile reads the same at every fill.
        dist = {str(k): float(p[j - k]) for k in (1, 2, 4, 8, 16, 32, 64) if 0 <= j - k < j}
        out["fills"][str(fill)] = {
            "fill": fill,
            "pad": chunk - fill,
            "perturbed_at": j,
            "max_abs_logit": worst,
            "reach_tokens": reach,
            "reaches_position_0": bool(reach >= j),
            "mean_by_distance": dist,
            "readouts": int(j) * len(docs) * args.causality_variants,
        }

    out["max_abs_logit"] = max((v["max_abs_logit"] for v in out["fills"].values()), default=0.0)
    b = args.causality_baseline
    out["baseline"] = b
    if b is None:
        out["pass"] = out["max_abs_logit"] == 0.0
        out["gate"] = "exact zero (no --causality-baseline given)"
    else:
        out["pass"] = out["max_abs_logit"] <= b * (1.0 + args.causality_tol)
        out["gate"] = f"no worse than the {b:g} logit baseline +{args.causality_tol:.0%}"
    return out


def render_check(c: dict) -> str:
    if "skipped" in c:
        return f"\n  causality: skipped -- {c['skipped']}"
    o = [
        f"\n  CAUSALITY   chunk {c['chunk_len']}, {c['documents']} documents",
        "  Logits at p depend on tokens 0..p and nothing else, so perturbing a LATER token",
        "  must move them by EXACTLY zero. This is the one gate with no measured null.\n",
        f"  {'final chunk':<16}{'pad':>5}{'perturbed':>11}{'max |dlogit|':>15}"
        f"{'reach':>8}{'to pos 0':>10}",
    ]
    for k in sorted(c["fills"], key=lambda x: -int(x)):
        v = c["fills"][k]
        o.append(
            f"  {'%s real' % v['fill']:<16}{v['pad']:>5}{v['perturbed_at']:>11}"
            f"{v['max_abs_logit']:>15.4e}{v['reach_tokens']:>8}"
            f"{('yes' if v['reaches_position_0'] else 'no'):>10}"
        )
    first = c["fills"][sorted(c["fills"], key=lambda x: -int(x))[0]]
    if first["mean_by_distance"]:
        o += [
            "",
            "  mean |dlogit| by distance back from the perturbed token:",
            "  " + "   ".join(f"-{k}: {v:.2e}" for k, v in first["mean_by_distance"].items()),
        ]
    o += ["", f"  GATE  {c['gate']}  ->  {'PASS' if c['pass'] else 'FAIL'}"]
    if not c["pass"] and c["baseline"] is None:
        o += [
            f"  Measured {c['max_abs_logit']:.4g} logits. This is the known 255-grid float18",
            "  cancellation: exact in integers, evaluated in float18 against an int26",
            "  accumulator. Pass --causality-baseline with this figure to gate on regression",
            "  until per-tile V centring ships.",
        ]
    return "\n".join(o)


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--causality-baseline",
        type=float,
        default=None,
        help="known max |dlogit| to gate REGRESSION against; omit for exact zero",
    )
    p.add_argument(
        "--causality-tol", type=float, default=0.10, help="allowed excess over that baseline"
    )
    p.add_argument(
        "--causality-pad",
        type=int,
        default=3,
        help="second fill's padding, so the masked path is probed too",
    )
    p.add_argument(
        "--causality-variants", type=int, default=2, help="replacement tokens tried per document"
    )
    p.add_argument("--causality-seed", type=int, default=0)


def main(argv=None) -> int:
    from .divergence import main as divergence_main

    return divergence_main(list(argv or []) + ["--phase", "causality"])


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv[1:]))
