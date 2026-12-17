# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Multimodal calibration set for SmolVLM2 PTQ.

Produces samples consumed directly by ``SmolVLM2Reference.forward(batch)`` (so one
``quantize_model`` / ``record_lut_ranges`` pass calibrates vision + connector + text
jointly, in distribution). Two kinds, both accepted by that one forward, and both derived
from the SAME calibration entries, so the smallest budget (one picture of each domain) covers
both:

* ``{"input_ids", "pixel_values"}`` -- a real image with a real question, tokenized +
  tiled by the model's own HF processor (global view + up to 16 crops). Half carry the
  dataset's assistant answer too. Stills only: the video regime (untiled frames + the
  frame-timestamp scaffold) needs real clips to calibrate honestly, and is left out rather
  than approximated with stills stitched into a fake clip.
* bare ``input_ids`` tensors: the pages' (question, answer) rendered as a chat turn with
  the page left out, decoder only, no vision pass, ending in the eos token.

Images, questions and answers come from `shared.calibration_data.vlm_calibration_turns`: DocVQA
pages (photographs of real documents with real questions about them, one question per page)
and everyday photographs (each asked for a description, with a human description as its
answer), 48 of each by default, with charts, scene text and exam figures on top. Pages and
photographs are load-bearing for a W8A8 vision tower, because PTQ fits
each activation scale to what it sees. Natural photographs alone contain no small,
low-amplitude glyph detail, so scales fitted on them spend their int8 levels on bulk image
structure and quantise fine text to nothing: measured on the 256M, the fp reference reads the
dates off a plain invoice, a variant calibrated on photos alone misreads them. Pages alone leave
a colour photograph outside the fitted ranges. There is no offline fallback: an unreachable
source raises, because a calibration set that silently shrank (or quietly swapped in different
images) still produces an artifact -- one whose int8 scales were fitted on a recipe nobody
recorded, discovered much later as unexplained accuracy loss.

The text-only half is not optional. SmolVLM2's decoder IS a Llama, and an
image-conditioned prompt is >90% image tokens (1142 of ~1240 for one photo on the
500M), so a purely multimodal set calibrates the text trunk on a few hundred tokens of a
handful of questions. The scales it fits then don't cover the regime the model generates
in -- most sharply at the assistant turn and the eos logit, which is how a W8A8 decoder
ends up unable to stop.

That half is drawn from the same pages, not from the text-only family's chat mix. One source
means one download, which is what lets the smallest budget calibrate every regime. The cost is
breadth: the assistant-turn/eos scales are fitted on short document answers rather than on
varied prose, arithmetic and code. Deliberate: this model is asked about documents in
production. Pass ``calibration=`` to the builder to substitute a wider set.
"""

from __future__ import annotations

from ....shared.calibration_data import (
    DEFAULT_VLM_CALIBRATION_SAMPLES,
    VLM_CALIBRATION_WEIGHTS,
    CalibrationSet,
    vlm_calibration_turns,
)
from .processor import build_inputs, make_processor


# How a budget is spent. It counts calibration ENTRIES, drawn from every domain. Every
# entry is a still (its picture and question through the vision tower), and every page is also
# spent as text alone (its question with the dataset's answer, decoder only). A photograph has
# no text-only form (nor has any other non-page picture): its question is about the picture,
# so without it there is nothing to ask. The smallest budget is 5, one picture of each domain,
# which calibrates every regime. Note
# this is not a count of forwards: n entries cost about 1.3n of them.
#
# Both regimes are load-bearing and one entry carries both: the still fixes the tiling geometry
# and the fine-glyph scales, the text-only pass fixes the assistant-turn / eos regime that an
# image-conditioned prompt (>90% image tokens) barely touches. They are nowhere near equal in
# COST -- a still is a vision forward over every tile (up to 17), the text pass none -- so an
# entry is ~97% still by time.
#
# ONE set of turns for both halves, rather than the text-only family's chat mix (wikitext /
# gsm8k / humaneval / mmlu): a page or a photo is what this model is asked about,
# and it keeps the whole set to one download that a budget of 1 can satisfy. What that gives up
# is breadth -- the mix covered general prose, arithmetic and code -- so the text half now
# calibrates the assistant-turn/eos regime on short document answers rather than on varied
# prose. A deliberate trade, not an oversight.
#
# There is no CLIP kind. The video path (untiled frames + the Frame from MM:SS scaffold) is a
# genuinely different regime, but calibrating it needs real clips: a "clip" assembled from
# unrelated stills fits the scales to frame-to-frame statistics no video has, which is worse than
# leaving the regime out, because it looks covered. Video prompts therefore run on scales fitted
# to stills and text only.
# -> 168 stills (48 pages, 48 photographs, 24 each of the other domains) + up to 48 text samples
DEFAULT_BUDGET = DEFAULT_VLM_CALIBRATION_SAMPLES

# one picture of each domain: the vision tower sees every kind of picture
MIN_BUDGET = len(VLM_CALIBRATION_WEIGHTS)


def text_calibration(tokenizer, turns, window: int) -> list:
    """Text-only samples ([1, <=window] id tensors) from the document pages in ``turns``.

    The same entries the stills come from, with the page left out, so the decoder sees a real
    question and a real answer ending in the model's eos token -- the regime an
    image-conditioned prompt barely reaches. ``typed=True`` is required: SmolVLM2's chat
    template indexes ``content[0]['type']`` and silently drops plain-string content (see
    llm/calibration.chat_ids).

    A turn whose answer is missing is skipped, and so is one that renders to fewer than 8
    tokens (the floor ``build_calibration`` uses): the assistant half is the whole point here,
    and a user turn on its own calibrates neither the answer nor the eos position.
    """
    import torch

    # The one renderer for a (user, assistant) turn, shared with the text-only models so both
    # families calibrate on identically-templated chat rather than on two spellings of it.
    from ...calibration import chat_ids

    samples: list = []
    for turn in turns:
        # A photograph's question asks about the picture, so it has no text-only form.
        if turn.domain != "document" or not turn.answer:
            continue
        ids = chat_ids(tokenizer, turn.question, turn.answer, typed=True)[:window]
        if len(ids) >= 8:
            samples.append(torch.tensor([ids]))
    return samples


def _sample(enc) -> dict:
    """One calibration sample from processor output. The pixel stack is flattened to
    (blocks, 3, H, W) -- tiles for a still, frames for a clip; the reference encodes one
    block per vision pass either way."""
    return {
        "input_ids": enc["input_ids"],
        "pixel_values": enc["pixel_values"].reshape(-1, *enc["pixel_values"].shape[-3:]),
    }


def multimodal_calibration(
    repo_id: str,
    *,
    n: int = DEFAULT_BUDGET,
    n_still: int | None = None,
    n_text: int | None = None,
    window: int | None = None,
) -> list:
    """Calibration samples from ``n`` entries drawn from every calibration domain, each spent
    as a still, and each page also as text.

    ``n`` counts dataset ENTRIES, not forwards: n entries produce n still samples plus up to
    2n/7 text-only samples (one per page). ``n=5`` (one picture of each domain) is the smallest
    budget that shows the vision tower every kind of picture.

    ``n_still`` / ``n_text`` cap one regime for callers that want the other alone; a still
    budget, when there is one, is at least 5 for the same reason. The entries are fetched once
    and shared, so the same pages back both halves. The samples come back as a
    `CalibrationSet` whose ``source`` names the corpora read.

    Everything is tokenized by the model's own HF processor, so pixel normalization and
    ``<image>`` expansion match inference exactly. In each domain about half the stills stop at the
    generation prompt, the way inference starts, and the rest continue into the dataset's
    answer, so the quantizer sees an assistant-turn activation with the picture attached as
    well as without it.

    Stills only on the vision side. Video prompts (untiled frames plus the frame-timestamp
    scaffold) are a different regime, and it is NOT calibrated here -- covering it honestly needs
    real clips, and stitching unrelated stills into a fake one fits the scales to frame-to-frame
    statistics no video has while making the gap invisible.
    """
    still = n if n_still is None else n_still
    text_count = n if n_text is None else n_text
    entries = max(still, text_count)
    if entries < MIN_BUDGET or 0 < still < MIN_BUDGET:
        raise ValueError(
            f"calibration budget {entries} ({still} stills) cannot show the vision tower one "
            f"picture of each domain; pass at least {MIN_BUDGET}"
        )
    print(
        f"[calib] {entries} entries -> {still} images + {text_count} text samples, "
        f"{still + text_count} forwards per pass",
        flush=True,
    )
    turns = vlm_calibration_turns(entries)
    processor = make_processor(repo_id)

    samples: list = []
    for i, turn in enumerate(turns[:still]):
        # The domains interleave five to a round, then pages and photos alternate. From 18
        # entries up (the default included) every domain's stills fall on both halves of this
        # 4-cycle, so each gets stills with and without the assistant turn; below that a
        # domain with one or two stills may land on one half only.
        with_answer = i % 4 in (1, 2)
        enc = build_inputs(
            processor, turn.image, turn.question, answer=turn.answer if with_answer else None
        )
        samples.append(_sample(enc))
    if window is None:
        from ...generate import GenerationConfig

        window = GenerationConfig().calib_window
    text = text_calibration(processor.tokenizer, turns[:text_count], window)
    # What was actually built, which can fall short of what was asked for: a photograph or a
    # page with no answer carries no text sample.
    print(
        f"[calib] calibrating on {len(samples)} images and {len(text)} text samples "
        f"-- {len(samples) + len(text)} forwards per pass",
        flush=True,
    )
    return CalibrationSet(samples + text, turns.source)
