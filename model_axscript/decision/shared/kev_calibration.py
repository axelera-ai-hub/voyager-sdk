# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Kev's calibration corpus: the question rows Kev reads, from its own data.

The default calibration mix (WikiText, chat-templated task data) never shows the backbone a
`<decide>` row. So a Kev card calibrates on rows rendered by `kev.rows`, the same layout
the device reads, from Kev's calibration, train and development splits, never the test split
it is scored on. The rows are joined into one text and cut into calibration windows like any
local corpus, so a window spans row boundaries.

The splits are Kev's own files (github.com/jaredpalmer/kev, Apache-2.0) at a pinned commit,
each refused unless its sha256 is the pinned one, cached under `AXELERA_KEV_CACHE` (default
`~/.cache/axelera_kev`).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import random

logger = logging.getLogger(__name__)

KEV_COMMIT = "1f04cfa28e6a708485b28a9585010b9e436b776e"
_URL = "https://raw.githubusercontent.com/jaredpalmer/kev/{commit}/evals/{path}"
#: (split file under `evals/`, records sampled from it or None for all, its sha256).
SOURCES = (
    (
        "v7/decision-v7/calibration.jsonl",
        None,
        "12c2029a07d24828f5f8cc48f09f572c81457de96f3d5d16180be4c090abd5ca",
    ),
    (
        "devtools-v1/train.jsonl",
        500,
        "587682c145cbbc0c8c990e9d649da7b972853a9eaaef71e9b7b0fa18163b962c",
    ),
    (
        "hard-v1/development.jsonl",
        500,
        "3cdbf12a6b7c3b70c73e8c39f2677127ea61ef32f0ea75b55a43556d884b2d98",
    ),
)
SEED = 0


def _split(path: str, digest: str) -> Path:
    from model_axscript.shared.pinned_fetch import fetch_pinned

    root = os.environ.get("AXELERA_KEV_CACHE", Path.home() / ".cache" / "axelera_kev")
    url = _URL.format(commit=KEV_COMMIT, path=path)
    return fetch_pinned(
        url,
        Path(root) / KEV_COMMIT / path,
        digest,
        tag="kev calibration",
        remedy="point AXELERA_KEV_CACHE at another directory",
    )


def sampled_records(rng: random.Random):
    """`(split, records)` per source in order: every record of a split counted None, else a
    seeded sample of it. `rng` is the caller's, so a caller that shuffles afterwards keeps one
    reproducible stream."""
    for path, count, digest in SOURCES:
        with open(_split(path, digest), encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        if count is not None:
            records = rng.sample(records, min(count, len(records)))
        yield path, records


def rows_text(tokenizer, max_len: int) -> list[str]:
    """Every sampled record's question rows, decoded, in a seeded shuffle."""
    from . import kev

    rng = random.Random(SEED)
    texts = []
    for path, records in sampled_records(rng):
        skipped = 0
        for raw in records:
            try:
                record, _ = kev.to_record(raw)
                rows = kev.rows(tokenizer, record, max_len=max_len)
            except (KeyError, ValueError):
                skipped += 1  # a record this port cannot render, or a row over the context
                continue
            texts += [tokenizer.decode(row.ids) for row in rows]
        logger.info("calibration: %s, %d records, %d skipped", path, len(records), skipped)
    rng.shuffle(texts)
    return texts


def corpus(tokenizer) -> str:
    """The corpus as one text, joined as a local `.jsonl` corpus is."""
    from .kev_card import CONTEXT_LEN

    text = "\n\n".join(t for t in rows_text(tokenizer, CONTEXT_LEN) if t.strip())
    if not text:
        raise RuntimeError(
            "Kev's calibration splits rendered no row, so there is nothing to calibrate on"
        )
    return text
