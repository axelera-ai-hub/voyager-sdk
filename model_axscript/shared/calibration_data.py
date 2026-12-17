# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The corpora every vision-language build calibrates on, named once for all families.

A VLM is asked about many kinds of picture, so its vision tower is calibrated on five domains,
shared by `VLM_CALIBRATION_WEIGHTS` and interleaved (`vlm_calibration_turns`): document pages
and everyday photographs, the two it is asked about most, then charts, photographs with text in
them, and exam figures (diagrams, plots, tables). Post-training quantization fits each
activation range to what it sees. Fitted on pages alone (grey text on white), the ranges do not
cover a colour photograph: the image embeddings of a photo drift far from fp32 and the model
misnames its colours. Fitted on photographs alone, the ranges spend
the int8 levels on bulk image structure and lose the glyph detail a page needs.

DocVQA TRAIN: photographs of real documents, each with real questions and answers. The DocVQA
benchmark (`axelera.evalsuite.benchmarks.vlm_tasks`) scores the VALIDATION split, and DocVQA's
published split shares no page between train and validation.

DOCCI TRAIN (Descriptions of Connected and Contrasting Images, Google): everyday photographs
taken for the dataset by its authors, each with a long human description. Read from a parquet
mirror of `google/docci`, whose own loader fetches a 7.6 GB tarball; the mirror's rows are
DOCCI's train_00000, train_00001, ... in order, with the official descriptions.

PlotQA TRAIN: bar, line and dot-line plots of real-world data, with templated questions. TextVQA
TRAIN: Open Images photographs with text in them; OCRBench's textVQA items are TextVQA
validation questions. MMMU DEV: the five few-shot questions per subject of a college-exam
benchmark; MMMU, and MMStar's MMMU items, are its validation split.

None of the benchmarks the zoo scores (DocVQA, ChartQA, OCRBench, MMStar) is built from DOCCI.
COCO, Visual Genome, VizWiz, ImageNet and CC3M are not used: OCRBench and MMStar take images
from them, so a calibration photo could be a scored one. OpenImages enters only through TextVQA
train, whose pictures are checked like every other. Flickr30k is not used: its
images are provided for non-commercial research and education only. `calibration_overlap`
records what is checked: a page is never read when the scored DocVQA split holds its document
(or another version of it), and every picture of the other domains a build can read is
compared with every scored image. Pages are not hashed against ChartQA, OCRBench or MMStar.

That is the held-out rule the language-model calibration already follows (its GSM8K and MMLU
sources are train and validation splits; the benchmarks score test).

Pinned, so a rebuild at the same budget calibrates on the same rows. The revision rides in
the repo part, which is the form `HfFileSystem` takes:
`datasets/<repo>@<revision>/<config>/<split>-*.parquet`. The rows a build reads are kept in
a local cache (`$AXELERA_CALIBRATION_CACHE`, default `~/.cache/axelera_calibration`), so a
rebuild needs no network.
"""

from __future__ import annotations

import ast
import hashlib
import io
import itertools
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable, NamedTuple

logger = logging.getLogger(__name__)

#: (repo, config, split). `config` is the shard directory; this repo keeps every split in `data/`.
DOCVQA_TRAIN = (
    "HuggingFaceM4/DocumentVQA@a44195f8f989c10d06ab4ccc98ffe9cdb6d928e4",
    "data",
    "train",
)

#: (repo, config, split), as for `DOCVQA_TRAIN`.
DOCCI_TRAIN = (
    "not-lain/docci@c16644a7fc921512164aa22e9179d7172f70575f",
    "data",
    "train",
)

#: (repo, config, split), as for `DOCVQA_TRAIN`. PlotQA (Methani et al., WACV 2020): bar, line
#: and dot-line plots drawn from real-world data, several templated questions per plot.
PLOTQA_TRAIN = (
    "Abd223653/Plot-QA-V1@2bedee82790fff3a05a03d23960b4be75b559692",
    "data",
    "train",
)

#: (repo, config, split), as for `DOCVQA_TRAIN`. TextVQA (Singh et al., CVPR 2019): Open Images
#: photographs with text in them. OCRBench's textVQA items are validation questions.
TEXTVQA_TRAIN = (
    "lmms-lab-encoder/textvqa@9c0699cd19768ac5ab97568f6b3cbac4c0062884",
    "data",
    "train",
)

#: (repo, config, split). MMMU (Yue et al., CVPR 2024) keeps one shard directory per subject,
#: hence the "*" config. Its dev split is the five few-shot questions per subject; MMMU and
#: MMStar score validation.
MMMU_DEV = ("MMMU/MMMU@876ce5cb130f7f7e290ce4d9984357737d4db5cf", "*", "dev")

#: The terms each pinned corpus is used under, and where they are stated. A build downloads
#: these rows on the user's machine, so a corpus is pinned only with terms that allow it.
LICENCES = {
    DOCVQA_TRAIN: (
        "DocVQA (Mathew et al., WACV 2021): pages from the UCSF Industry Documents Library; "
        "the Hugging Face card states no licence",
        "https://www.docvqa.org/",
    ),
    DOCCI_TRAIN: ("CC-BY-4.0 (Google LLC)", "https://google.github.io/docci/"),
    PLOTQA_TRAIN: (
        "CC-BY-4.0 (the dataset; its code is MIT); the Hugging Face mirror states none",
        "https://github.com/NiteshMethani/PlotQA",
    ),
    TEXTVQA_TRAIN: (
        "CC-BY-4.0 (the annotations); images from Open Images, listed as CC BY 2.0; the "
        "Hugging Face mirror states none",
        "https://textvqa.org/",
    ),
    MMMU_DEV: (
        "Apache-2.0 (the Hugging Face card); the images were collected from textbooks and the web",
        "https://mmmu-benchmark.github.io/",
    ),
}

#: The image column of a corpus that does not call it ``image``.
_IMAGE_COLUMNS = {MMMU_DEV: "image_1"}

#: Rows a build never reads, per corpus: column -> values. For DocVQA train, every page of a
#: document (``ucsf_document_id``) that the scored DocVQA validation split also holds, and the
#: pages (``docId``) found to be another year or version of a scored page. Written by
#: `calibration_overlap --write` from the scored split itself, and committed.
EXCLUSIONS_FILE = Path(__file__).with_name("calibration_excluded.json")


def exclusions(source) -> dict[str, frozenset]:
    """The rows of ``source`` a build never reads, as column -> values."""
    recorded = json.loads(EXCLUSIONS_FILE.read_text()).get(source_label(source), {})
    return {column: frozenset(values) for column, values in recorded.items()}


#: What a calibration photograph is asked: DOCCI's own question for its descriptions, and the
#: commonest thing a user asks about a photograph.
PHOTO_QUESTION = "Describe this image."

#: How a VLM's calibration budget is shared among the domains (`DOMAINS`), and the order they
#: interleave in. Pages and photographs keep the 48 each that stopped photographs being
#: misnamed; charts (PlotQA), scene text (TextVQA) and MMMU's mixed exam figures are added on
#: top. Measured on the host (image-embedding cosine against fp32, fake-quant, 8 probes per
#: kind) on Qwen3-VL-2B: charts .946 -> .960, scene text .931 -> .944, handwriting .947 ->
#: .964, photographs .910 -> .917, against 144 pages and photographs alone at .949 / .932 /
#: .949 / .921.
VLM_CALIBRATION_WEIGHTS = {"document": 2, "photo": 2, "chart": 1, "scene_text": 1, "expert": 1}

#: The corpus each domain reads.
DOMAIN_SOURCES = {
    "document": DOCVQA_TRAIN,
    "photo": DOCCI_TRAIN,
    "chart": PLOTQA_TRAIN,
    "scene_text": TEXTVQA_TRAIN,
    "expert": MMMU_DEV,
}

#: The calibration budget a VLM build takes when its card names none: 48 pages, 48
#: photographs and 24 of each other domain (`VLM_CALIBRATION_WEIGHTS`).
DEFAULT_VLM_CALIBRATION_SAMPLES = 168

#: The largest VLM calibration budget, so `calibration_overlap` can check every row a build
#: can read. A budget above it is refused rather than read past the checked rows.
MAX_VLM_CALIBRATION_SAMPLES = 256

_ROWS_PER_BATCH = 64  # parquet rows decoded at a time


class CalibrationTurn(NamedTuple):
    """One (picture, question, answer) a VLM calibrates on; `domain` is a key of `DOMAINS`,
    `source` the pinned corpus it was read from."""

    image: Any
    question: str
    answer: str | None
    domain: str
    source: tuple[str, str, str]


class CalibrationSet(list):
    """Calibration samples, and `source`: the corpora they were read from, as metadata.json
    records it. Built from what was read, never written apart from it."""

    def __init__(self, samples, source: str):
        super().__init__(samples)
        self.source = source


def source_of(calibration, named: str | None = None) -> str | None:
    """The corpus label to record for ``calibration``: the label a `CalibrationSet` carries,
    else the name the caller gave its own set."""
    return getattr(calibration, "source", None) or named


def source_label(source: tuple[str, str, str]) -> str:
    """`repo@revision/config/split`: how a build records the corpus it calibrated on."""
    return "/".join(source)


def vlm_calibration_label() -> str:
    """What metadata.json records for a build calibrated on `vlm_calibration_turns`."""
    return " + ".join(source_label(DOMAIN_SOURCES[d]) for d in VLM_CALIBRATION_WEIGHTS)


def label_of(turns) -> str:
    """The label of the corpora ``turns`` were read from, in the order they were read."""
    seen = []
    for turn in turns:
        if turn.source not in seen:
            seen.append(turn.source)
    return " + ".join(source_label(s) for s in seen)


def vlm_calibration_turns(n: int) -> CalibrationSet:
    """``n`` calibration turns shared among the domains by `VLM_CALIBRATION_WEIGHTS`,
    interleaved one domain at a time so a caller that spends only a prefix still sees each.

    One question per page or picture: DocVQA asks several questions about each scan, so
    consecutive rows repeat the image. A budget too small to give every domain a picture is
    refused, as is one above `MAX_VLM_CALIBRATION_SAMPLES`.
    """
    k = len(VLM_CALIBRATION_WEIGHTS)
    if not k <= n <= MAX_VLM_CALIBRATION_SAMPLES:
        raise ValueError(
            f"a VLM calibration budget must be {k} to {MAX_VLM_CALIBRATION_SAMPLES}, not {n}: "
            f"at least one picture of each domain ({', '.join(VLM_CALIBRATION_WEIGHTS)}), and "
            "no more rows than calibration_overlap has checked against the scored benchmarks"
        )
    return counted_calibration_turns(shares(n, VLM_CALIBRATION_WEIGHTS))


def shares(n: int, weights: dict[str, int]) -> dict[str, int]:
    """``n`` split in proportion to ``weights``, each at least 1 (largest remainder)."""
    total = sum(weights.values())
    exact = {d: n * w / total for d, w in weights.items()}
    counts = {d: max(1, int(x)) for d, x in exact.items()}
    while sum(counts.values()) < n:
        counts[max(exact, key=lambda d: exact[d] - counts[d])] += 1
    while sum(counts.values()) > n:
        counts[max((d for d in counts if counts[d] > 1), key=lambda d: counts[d] - exact[d])] -= 1
    return counts


def document_turns(n: int, source=DOCVQA_TRAIN) -> list[CalibrationTurn]:
    """The first ``n`` distinct pages of a DocVQA-shaped corpus, each with its first question
    and that question's first answer."""
    columns = ["docId", "ucsf_document_id", "question", "image", "answers"]
    turns = []
    for row in _read_rows(source, columns, n, key="docId", exclude=exclusions(source)):
        question = row["question"]
        # A plain string on DocVQA, an {"en": ...} dict on some mirrors of it.
        question = question["en"] if isinstance(question, dict) else question
        answers = row.get("answers") or []
        answer = answers[0] if answers else None
        turns.append(CalibrationTurn(_as_rgb(row["image"]), question, answer, "document", source))
    return turns


def photo_turns(n: int, source=DOCCI_TRAIN) -> list[CalibrationTurn]:
    """The first ``n`` photographs of a described corpus, each asked `PHOTO_QUESTION`, with
    the human description as its answer."""
    turns = []
    for row in _read_rows(source, ["image", "answer"], n):
        description = row.get("answer") or None
        turns.append(
            CalibrationTurn(_as_rgb(row["image"]), PHOTO_QUESTION, description, "photo", source)
        )
    return turns


def chart_turns(n: int, source=PLOTQA_TRAIN) -> list[CalibrationTurn]:
    """The first ``n`` distinct plots of a PlotQA-shaped corpus, each with its first question
    and answer."""
    columns = ["image", "image_index", "question_string", "answer"]
    return [
        CalibrationTurn(
            _as_rgb(row["image"]), row["question_string"], str(row["answer"]), "chart", source
        )
        for row in _read_rows(source, columns, n, key="image_index")
    ]


def scene_text_turns(n: int, source=TEXTVQA_TRAIN) -> list[CalibrationTurn]:
    """The first ``n`` distinct photographs of a TextVQA-shaped corpus, each with its first
    question and that question's first answer."""
    turns = []
    for row in _read_rows(source, ["image", "image_id", "question", "answers"], n, key="image_id"):
        answers = row.get("answers") or []
        answer = answers[0] if answers else None
        turns.append(
            CalibrationTurn(_as_rgb(row["image"]), row["question"], answer, "scene_text", source)
        )
    return turns


#: Questions in MMMU's dev split: five for each of its 30 subjects.
MMMU_DEV_ROWS = 150


def expert_turns(n: int, source=MMMU_DEV, *, skip=None) -> list[CalibrationTurn]:
    """``n`` of MMMU dev's questions, spread evenly over its subjects (one shard each, in name
    order, so a prefix would be the first few subjects only), never one excluded as a scored
    picture (``skip``, by ``id``; default the committed `exclusions`). Each is asked with its
    lettered options, and answered with the right letter. The pictures are what college exams
    show: diagrams, tables, charts, chemical structures, artworks, sheet music, scans. All 150
    dev rows are read (and cached) whatever ``n``, because the picks are spread over all of
    them."""
    if skip is None:
        skip = exclusions(source).get("id", frozenset())
    if not 0 <= n <= MMMU_DEV_ROWS - len(skip):
        raise ValueError(f"MMMU dev holds {MMMU_DEV_ROWS - len(skip)} usable questions, not {n}")
    columns = ["image", "id", "question", "options", "answer"]
    rows = _read_rows(source, columns, MMMU_DEV_ROWS, key="id") if n else []
    # Spread over every row, so excluding one moves the pick that landed on it to the next
    # free row and leaves the other picks where they were. At the default budget the picks are
    # six rows apart; only a budget dense enough that the next row is itself a pick moves more.
    taken: set[int] = set()
    for i in range(n):
        k = i * len(rows) // n
        while rows[k]["id"] in skip or k in taken:
            k = (k + 1) % len(rows)
        taken.add(k)
    turns = []
    for row in (rows[k] for k in sorted(taken)):
        question = re.sub(r"<image \d+>", "", row["question"]).strip()
        options = ast.literal_eval(row["options"]) if row.get("options") else []
        lines = [question] + [f"{chr(ord('A') + i)}. {o}" for i, o in enumerate(options)]
        turns.append(
            CalibrationTurn(
                _as_rgb(row["image"]), "\n".join(lines), row["answer"], "expert", source
            )
        )
    return turns


#: The calibration domains a set can mix, by name: the reader of each.
DOMAINS = {
    "document": document_turns,
    "photo": photo_turns,
    "chart": chart_turns,
    "scene_text": scene_text_turns,
    "expert": expert_turns,
}


def mixed_calibration_turns(n: int, domains: Iterable[str]) -> CalibrationSet:
    """``n`` turns split evenly over ``domains`` (keys of `DOMAINS`), the earlier domains taking
    the remainder, and interleaved one domain at a time so any prefix holds every domain."""
    return counted_calibration_turns(mixed_counts(n, domains))


def mixed_counts(n: int, domains: Iterable[str]) -> dict[str, int]:
    """How `mixed_calibration_turns` splits ``n`` over ``domains``; reads nothing."""
    domains = list(domains)
    unknown = [d for d in domains if d not in DOMAINS]
    if unknown or len(set(domains)) != len(domains):
        raise ValueError(f"domains must be distinct names of {sorted(DOMAINS)}, not {domains}")
    k = len(domains)
    if not k <= n <= MAX_VLM_CALIBRATION_SAMPLES:
        raise ValueError(
            f"a budget of {n} cannot give each of {k} domains a turn, or exceeds "
            f"{MAX_VLM_CALIBRATION_SAMPLES}, the rows calibration_overlap has checked"
        )
    return {d: n // k + (i < n % k) for i, d in enumerate(domains)}


def checked_rows() -> dict[str, int]:
    """The most rows of each domain `calibration_overlap` has checked: the domain's share of
    `MAX_VLM_CALIBRATION_SAMPLES`, and every usable exam figure (the picks spread over all of
    MMMU dev). A set of any other shape is held to these, not only to the total."""
    most = shares(MAX_VLM_CALIBRATION_SAMPLES, VLM_CALIBRATION_WEIGHTS)
    return {**most, "expert": MMMU_DEV_ROWS - len(exclusions(MMMU_DEV).get("id", ()))}


def counted_calibration_turns(counts: dict[str, int]) -> CalibrationSet:
    """``counts[d]`` turns of each domain ``d`` (keys of `DOMAINS`, in the order given),
    interleaved one domain at a time while each lasts."""
    check_counts(counts)
    groups = [DOMAINS[d](c) for d, c in counts.items()]
    turns = [t for row in itertools.zip_longest(*groups) for t in row if t is not None]
    return CalibrationSet(turns, label_of(turns))


def check_counts(counts: dict[str, int]) -> None:
    """Refuse ``counts`` that `counted_calibration_turns` cannot read as asked, before any row
    is read: an unknown domain, a domain with no turn, or more turns than calibration_overlap
    has checked, in total or in a domain."""
    unknown = [d for d in counts if d not in DOMAINS]
    total = sum(counts.values())
    if unknown or min(counts.values(), default=0) < 1:
        raise ValueError(f"counts must give names of {sorted(DOMAINS)} at least 1, not {counts}")
    if total > MAX_VLM_CALIBRATION_SAMPLES:
        raise ValueError(
            f"{total} turns exceeds {MAX_VLM_CALIBRATION_SAMPLES}, the rows calibration_overlap "
            "has checked"
        )
    checked = checked_rows()
    over = {d: c for d, c in counts.items() if c > checked[d]}
    if over:
        raise ValueError(
            f"{over} reads past the rows calibration_overlap has checked in each domain "
            f"({checked})"
        )


def _as_rgb(image):
    """A parquet image cell (``{"bytes": ...}``) as an RGB PIL image."""
    from PIL import Image

    data = image["bytes"] if isinstance(image, dict) else image
    return Image.open(io.BytesIO(data)).convert("RGB")


def select_rows(rows: Iterable[dict], n: int, key: str | None, exclude: dict) -> list[dict]:
    """The first ``n`` rows of ``rows`` a build reads, in order.

    A row with no image is skipped. ``key`` keeps the first row per value of that column, and
    ``exclude`` (column -> values) skips every row whose value in that column is listed.
    """
    selected, seen = [], set()
    for row in rows:
        if row.get("image") is None:
            continue
        if any(row.get(column) in values for column, values in exclude.items()):
            continue
        if key is not None:
            if row[key] in seen:
                continue
            seen.add(row[key])
        selected.append(row)
        if len(selected) == n:
            break
    return selected


def _cache_file(source, columns: list[str], n: int, key: str | None, exclude: dict) -> Path:
    root = Path(
        os.environ.get("AXELERA_CALIBRATION_CACHE", Path.home() / ".cache" / "axelera_calibration")
    )
    rule = json.dumps({c: sorted(map(str, v)) for c, v in sorted(exclude.items())})
    digest = hashlib.sha256(rule.encode()).hexdigest()[:12]
    parts = [*source, *columns, key or "rows", digest, str(n)]
    name = re.sub(r"[^A-Za-z0-9_.@-]+", "_", "_".join(parts))
    return root / f"{name}.parquet"


def _read_rows(
    source, columns: list[str], n: int, *, key: str | None = None, exclude: dict | None = None
) -> list[dict]:
    """The first ``n`` rows of a pinned parquet corpus a build reads (`select_rows`).

    Read with pyarrow straight from the hub's parquet shards rather than through
    ``load_dataset``: the hub's dataset server hangs on DocVQA (``lmms-lab/DocVQA`` was
    renamed and now redirects), ``datasets``' streaming reader leaves a native thread that
    aborts the interpreter at exit, and a full ``load_dataset`` downloads whole shards when
    calibration needs a prefix of the first. The rows read are cached locally (see the module
    docstring), so the same budget rebuilds offline; a cache file that does not read back is
    removed and fetched again. Every failure of the fetch raises naming the source: a
    calibration set that silently shrank still produces an artifact, one whose scales nobody
    can account for.
    """
    if n <= 0:
        return []
    import pyarrow as pa
    import pyarrow.parquet as pq

    exclude = exclude or {}
    cached = _cache_file(source, columns, n, key, exclude)
    if cached.is_file():
        try:
            return pq.read_table(cached).to_pylist()
        except Exception as error:  # noqa: BLE001 - any unreadable cache is fetched again
            logger.warning(
                "calibration cache %s for %s does not read back (%s); fetching again",
                cached,
                source_label(source),
                error,
            )
            cached.unlink(missing_ok=True)
    rows = _fetch_rows(source, columns, n, key, exclude)
    cached.parent.mkdir(parents=True, exist_ok=True)
    # A temporary file of this process's own, renamed into place: two builds filling the same
    # cache never write one file.
    handle, partial = tempfile.mkstemp(dir=cached.parent, suffix=".partial")
    os.close(handle)
    try:
        pq.write_table(pa.Table.from_pylist(rows), partial)
        os.replace(partial, cached)
    finally:
        Path(partial).unlink(missing_ok=True)
    return rows


def _fetch_rows(source, columns: list[str], n: int, key: str | None, exclude: dict) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    repo, config, split = source
    fs = HfFileSystem()
    try:
        shards = sorted(fs.glob(f"datasets/{repo}/{config}/{split}-*.parquet"))
    except Exception as exc:  # noqa: BLE001 - name the source; a partial set is not usable
        raise RuntimeError(f"calibration source {repo}:{config} unavailable: {exc}") from exc
    if not shards:
        raise RuntimeError(f"no {split} shards in {repo} ({config})")

    image_column = _IMAGE_COLUMNS.get(source, "image")
    wanted = [image_column if c == "image" else c for c in columns]

    def stream():
        for shard in shards:
            try:
                with fs.open(shard) as handle:
                    parquet = pq.ParquetFile(handle)
                    present = [c for c in wanted if c in parquet.schema_arrow.names]
                    for batch in parquet.iter_batches(batch_size=_ROWS_PER_BATCH, columns=present):
                        for row in batch.to_pylist():
                            if image_column != "image":
                                row["image"] = row.pop(image_column)
                            yield row
            except Exception as exc:  # noqa: BLE001 - name the source; a partial set is unusable
                raise RuntimeError(f"calibration source {shard} unreadable: {exc}") from exc

    rows = select_rows(stream(), n, key, exclude)
    if len(rows) < n:
        raise RuntimeError(
            f"{repo} ({config}/{split}) has only {len(rows)} rows, {n} were asked for"
        )
    return rows
