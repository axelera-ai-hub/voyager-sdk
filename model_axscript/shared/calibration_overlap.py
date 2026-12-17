# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Keep every VLM calibration picture apart from the images the zoo scores.

Pages: a DocVQA train page is never read when the scored DocVQA validation split holds a page
of the same document (``ucsf_document_id``), or when it is listed in `NEAR_PAGES` (another
year or version of a scored page under another id). `calibration_data.select_rows` applies
the rule; the excluded values are written to `calibration_data.EXCLUSIONS_FILE`.

Pictures: every picture of the other domains any allowed budget can read (each domain's share
of ``MAX_VLM_CALIBRATION_SAMPLES``, `caps`) is compared with every image of the scored splits
by a 256-bit difference hash. An exam figure found to be a scored one is listed in
`NEAR_FIGURES` and never read (MMStar takes items from MMMU's validation split, and a few are
also in its dev split). A resized or recompressed copy of a picture lands
within a few bits of it; nearly uniform pictures (a blank sky, a black screen) can land close
without being the same picture, so every pair within `THRESHOLD` bits must be looked at and
listed in `REVIEWED`, or the check fails.

    python -m model_axscript.shared.calibration_overlap --write   # re-measure, update both files

The result is committed beside this file (`calibration_overlap.json`): what it was measured
for, the train rows scanned and the pages selected from them, and the nearest benchmark image
per split. Offline tests hold the record to the pins and to the reader's selection rule; the
network test re-measures it.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

from . import calibration_data as C

#: The splits the zoo scores, as lmms-eval 0.7.3 names them, at the revisions
#: `axelera.evalsuite.benchmarks.vlm_tasks.VLM_BENCHMARKS` scores them at:
#: name -> (repo, revision, parquet files).
BENCHMARKS = {
    "docvqa": (
        "lmms-lab-encoder/DocVQA",
        "539088ef8a8ada01ac8e2e6d4e372586748a265e",
        "DocVQA/validation-*.parquet",
    ),
    "chartqa": (
        "lmms-lab-encoder/ChartQA",
        "9e63b7df1592a1c2158e735cc1725454aef0d6d9",
        "data/test-*.parquet",
    ),
    "ocrbench": (
        "echo840/OCRBench",
        "92a54bd1384387c178d5a07140a2d85e0a3d12e1",
        "data/test-*.parquet",
    ),
    "mmstar": (
        "Lin-Chen/MMStar",
        "bc98d668301da7b14f648724866e57302778ab27",
        "mmstar.parquet",
    ),
}

#: DocVQA train pages (``docId``) under a document id the validation split does not hold, yet
#: another year or version of a scored page: found by difference hash and looked at.
NEAR_PAGES = {
    341: "another version of the table document scored as 584100572",
    355: "within 20 bits of a scored validation page",
    367: "Coca-Cola's FY2011 10-K cover; the FY2010 one is scored",
}

#: MMMU dev questions (``id``) whose picture and question MMStar scores, taken from MMMU's
#: validation split: found by difference hash and looked at.
NEAR_FIGURES = {
    "dev_Manage_2": "MMStar 972: the same unemployment graph and question",
    "dev_Marketing_5": "MMStar 1059: the same survey table and question",
}

#: Bits (of 256) within which a picture pair is looked at by a person.
THRESHOLD = 20

#: Picture pairs within THRESHOLD that were looked at and are not the same picture, keyed as
#: `unreviewed` names them: (benchmark, benchmark image index, domain, row index in the domain).
REVIEWED: dict = {
    ("mmstar", 1058, "expert", 101): "another table in the same textbook layout (Table 12.13 "
    "against MMMU dev_Marketing_3's 12.16), other numbers and another question",
}

RECORD = Path(__file__).with_name("calibration_overlap.json")


def dhash(image, side: int = 16):
    """A 256-bit difference hash: whether each pixel is brighter than its right neighbour."""
    import numpy as np
    from PIL import Image

    grey = image.convert("L").resize((side + 1, side), Image.BILINEAR)
    pixels = np.asarray(grey, dtype=np.int16)
    return (pixels[:, 1:] > pixels[:, :-1]).reshape(-1)


def caps() -> dict[str, int]:
    """The most pictures of each domain any allowed budget reads: its share of the largest
    budget. The exam figures are spread over every dev row, so all but `NEAR_FIGURES` can be
    read."""
    most = C.shares(C.MAX_VLM_CALIBRATION_SAMPLES, C.VLM_CALIBRATION_WEIGHTS)
    return {**most, "expert": C.MMMU_DEV_ROWS - len(NEAR_FIGURES)}


def pins() -> dict:
    """What the record was measured for; any change here means re-measuring."""
    most = caps()
    return {
        "documents": C.source_label(C.DOCVQA_TRAIN),
        "pages": most["document"],
        "pictures": {
            domain: [C.source_label(C.DOMAIN_SOURCES[domain]), count]
            for domain, count in most.items()
            if domain != "document"
        },
        "near_pages": sorted(NEAR_PAGES),
        "near_figures": sorted(NEAR_FIGURES),
        "benchmarks": {name: revision for name, (_, revision, _) in BENCHMARKS.items()},
        "benchmark_files": {
            name: f"{repo}/{pattern}" for name, (repo, _, pattern) in BENCHMARKS.items()
        },
        "threshold": THRESHOLD,
    }


def candidate_rows(record: dict) -> list[dict]:
    """The scanned train rows as `select_rows` sees them (an image or none)."""
    return [
        {"docId": doc, "ucsf_document_id": ucsf, "image": True if has_image else None}
        for doc, ucsf, has_image in record["candidates"]
    ]


def _rows(repo: str, revision: str, pattern: str, columns: list[str]):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    for shard in sorted(fs.glob(f"datasets/{repo}@{revision}/{pattern}")):
        with fs.open(shard) as handle:
            for batch in pq.ParquetFile(handle).iter_batches(batch_size=64, columns=columns):
                yield from batch.to_pylist()


def _image(cell):
    from PIL import Image

    return Image.open(io.BytesIO(cell["bytes"] if isinstance(cell, dict) else cell))


def scored_documents() -> list[str]:
    """Every ``ucsf_document_id`` the scored DocVQA validation split holds."""
    repo, revision, pattern = BENCHMARKS["docvqa"]
    rows = _rows(repo, revision, pattern, ["ucsf_document_id"])
    documents = sorted({row["ucsf_document_id"] for row in rows})
    if not documents:
        raise RuntimeError(f"{repo}@{revision}/{pattern} holds no scored DocVQA document")
    return documents


def nearest(name: str, rows, hashes, labels=None) -> dict:
    """The benchmark's images against the pictures' hashes: the count hashed, the nearest
    distance and every pair within THRESHOLD, each named by its picture's (domain, row) in
    ``labels`` (default: photographs in hash order). A benchmark that yields no image was not
    checked, and is refused rather than recorded as clear."""
    import numpy as np

    closest, near, count = 256, [], 0
    for row in rows:
        if row["image"] is None:
            continue
        distances = (hashes != dhash(_image(row["image"]))).sum(axis=1)
        closest = min(closest, int(distances.min()))
        for k in np.flatnonzero(distances <= THRESHOLD):
            domain, row_index = labels[k] if labels else ("photo", int(k))
            near.append([count, domain, row_index, int(distances[k])])
        count += 1
    if not count:
        raise RuntimeError(f"benchmark {name} yielded no image: its files were not checked")
    return {"images": count, "nearest": closest, "near": near}


def measure() -> tuple[dict, dict]:
    """Return (the record, the exclusions file's content), measured from the network."""
    import numpy as np

    p = pins()
    exclude = {"docId": sorted(NEAR_PAGES), "ucsf_document_id": scored_documents()}
    rule = {column: frozenset(values) for column, values in exclude.items()}
    repo, revision = C.DOCVQA_TRAIN[0].split("@")
    pattern = f"{C.DOCVQA_TRAIN[1]}/{C.DOCVQA_TRAIN[2]}-*.parquet"
    scanned = []

    def stream():
        for row in _rows(repo, revision, pattern, ["docId", "ucsf_document_id", "image"]):
            seen = [row["docId"], row["ucsf_document_id"], row["image"] is not None]
            scanned.append(seen)
            yield {"docId": seen[0], "ucsf_document_id": seen[1], "image": seen[2] or None}

    pages = C.select_rows(stream(), p["pages"], "docId", rule)
    hashes, labels = [], []
    for domain, (_, count) in p["pictures"].items():
        # The exam figures skip NEAR_FIGURES, as `caps` counts them, not the exclusions file
        # on disk: this run is what rewrites that file.
        read = C.DOMAINS[domain]
        turns = read(count, skip=frozenset(NEAR_FIGURES)) if domain == "expert" else read(count)
        for index, turn in enumerate(turns):
            hashes.append(dhash(turn.image))
            labels.append((domain, index))
    hashes = np.stack(hashes)
    record = {
        "pins": p,
        "candidates": scanned,
        "pages": [row["docId"] for row in pages],
        "benchmarks": {},
    }
    for name, (repo, revision, pattern) in BENCHMARKS.items():
        rows = _rows(repo, revision, pattern, ["image"])
        record["benchmarks"][name] = nearest(name, rows, hashes, labels)
    return record, {
        C.source_label(C.DOCVQA_TRAIN): exclude,
        C.source_label(C.MMMU_DEV): {"id": sorted(NEAR_FIGURES)},
    }


def unreviewed(record: dict) -> list:
    """Picture pairs within THRESHOLD that nobody has looked at."""
    return [
        (name, *pair)
        for name, result in record["benchmarks"].items()
        for pair in result["near"]
        if (name, pair[0], pair[1], pair[2]) not in REVIEWED
    ]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="update the record and exclusions")
    args = parser.parse_args(argv)
    record, exclusions = measure()
    print(f"pages: {len(record['pages'])} selected from {len(record['candidates'])} train rows")
    for name, result in record["benchmarks"].items():
        print(f"{name:10s} {result['images']:6d} images, nearest {result['nearest']:3d} bits")
    if args.write:
        RECORD.write_text(json.dumps(record, indent=1) + "\n")
        C.EXCLUSIONS_FILE.write_text(json.dumps(exclusions, indent=1) + "\n")
    left = unreviewed(record)
    for pair in left:
        print("NOT REVIEWED:", pair)
    return 1 if left else 0


if __name__ == "__main__":
    raise SystemExit(main())
