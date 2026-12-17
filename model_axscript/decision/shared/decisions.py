# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The decision seams every card spells the same way: timing one decision, printing answers.

A card owns how a request becomes rows and how its head scores them; what `benchmark` times
and what `run` prints is the family's, so it lives here once.
"""

from __future__ import annotations

import functools


def time_decision(one_decision, seq_len: int, device_name: str) -> dict:
    """One decision timed on the device, median of 3 after a warm-up: a report row
    (`seq_len`, `ttft_ms`) and the device it ran on (`device_used`)."""
    import statistics
    import time

    one_decision()
    times = []
    for _ in range(3):
        start = time.perf_counter()
        one_decision()
        times.append(time.perf_counter() - start)
    return {
        "seq_len": seq_len,
        "ttft_ms": round(statistics.median(times) * 1000, 1),
        "device_used": device_name,
    }


def describe(device: list[list[dict]], reference: list[list[dict]] | None) -> str:
    """Each question's answer and its probability per option on the device, with the fp32
    reference's beside it when one is given (a fidelity column: both legs read the same rows)."""
    lines = []
    for index, answers in enumerate(device):
        fp = reference[index] if reference is not None else answers
        for d, r in zip(answers, fp):
            if d["probabilities"] is None:
                lines.append(f"{d['id']} ({d['type']}): over the context, not scored")
                continue
            lines.append(f"{d['id']} ({d['type']}): {d['keys'][int(d['probabilities'].argmax())]}")
            for key, a, b in zip(d["keys"], d["probabilities"], r["probabilities"]):
                fp32_column = f"  fp32 {b:.4f}" if reference is not None else ""
                lines.append(f"  {key:<16} device {a:.4f}{fp32_column}")
    return "\n".join(lines)


@functools.lru_cache(maxsize=None)
def tokenizer(source: str):
    """The tokenizer at `source` (a hub id or an artifact directory), loaded once."""
    from model_axscript.llm.generate import load_tokenizer

    return load_tokenizer(source)
