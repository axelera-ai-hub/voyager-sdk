# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""What a d1 card declares: its config, build, request parsing and the decision seams.

d1 (LiquidAI/d1-2B) has LFM3-VL-2B's weights' shapes and answers typed questions from one
prefill. The device graph is the LFM3-VL two-tower build, prefill only; the decoder runs under
`lfm3vl-d1-metis-opt`, which only changes the full-attention mask so a question's row is read
in both directions, as d1 reads it. What differs from a VLM card is the OUTPUT: the tied LM head
is read at the row's last token and softmaxed over each option's spellings (`d1.py`), so `run`
prints a probability per option, not text.

The build snapshots what the answer depends on beyond the weights into the artifact
(`d1.json`: the checkpoint's calibration temperatures, its d1 flags, what was calibrated on),
and both legs read it from there, with the artifact's own tokenizer.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

#: The context a build takes when none is named; one question row (state, question and any
#: picture) over the built context is skipped rather than truncated.
CONTEXT_LEN = 2048
#: Every context a d1 build accepts, each measured on chip by `axzoo report d1-2b`.
SUPPORTED_CONTEXT_LENS = (512, 1024, 2048, 4096)
IMAGE_SIZE = (512, 512)
IMPLEMENTATION = "lfm3vl-d1-metis-opt"
#: Narrower prefill graphs beside the full-context one: a row goes in as one call through the
#: narrowest that holds it (Typed Decisions rows: p50 347, max 668 tokens, 923 with a picture).
PREFILL_WIDTHS = (256, 512, 1024)
#: What the build writes beside the towers and both legs read back.
SNAPSHOT = "d1.json"
#: Decision rows the build calibrates on, beside the VLM calibration pictures.
TEXT_CALIBRATION_ROWS = 256
#: The decision half of what `metadata.json` records as the calibration corpus.
DECISION_ROWS_LABEL = "d1 decision rows: calibration, train and dev splits"
#: The d1 flags the device graph and `d1.py` implement. `set` attention with one question per
#: row is a row every full-attention query reads whole (`lfm3vl-d1-metis-opt`); prompt layout 1
#: is the one `d1.py` renders.
SERVED_FLAGS = {"d1_attention": "set", "d1_prompt": 1}
DISPLAY_NAME = "d1-2B"

DEFAULT_REQUEST = {
    "state": (
        "Order 1182 was charged twice, on March 3 and March 5, both for $96.40. The parcel "
        "arrived complete, and support said the second charge would disappear in three days, "
        "but it is now March 20 and it has not."
    ),
    "questions": {
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {
                "billing": "Charges and refunds",
                "shipping": "Deliveries",
                "returns": "Exchanges",
            },
        },
        "urgent": {"type": "noul", "instructions": "Does this need a reply today?"},
    },
}
DEFAULT_PROMPT = json.dumps(DEFAULT_REQUEST)


def d1_config(repo_id: str, artifact_dir, cal_device: str = "", **overrides):
    """The build+run config of the d1 checkpoint `repo_id`: the LFM3-VL-2B card's geometry.
    `overrides` are the VLM door's build flags (context_len, generation, num_cores,
    num_calibration_samples), each only when typed."""
    from model_axscript.vlm.shared.config import VlmConfig

    fields = {
        "implementation": IMPLEMENTATION,
        "repo_id": repo_id,
        "artifact_dir": Path(artifact_dir),
        "context_len": CONTEXT_LEN,
        "supported_context_lens": SUPPORTED_CONTEXT_LENS,
        "image_size": IMAGE_SIZE,
        "supported_image_sizes": (IMAGE_SIZE,),
        "fit_mode": "stretch",
        "generation": "OMEGA",
        "cal_device": cal_device,
        # A row is read in both directions, so it goes in as one call (`select_prefill`).
        "chunked_prefill": False,
    }
    fields.update({k: v for k, v in overrides.items() if v is not None})
    return VlmConfig(**fields)


def check_flags(hf_config: dict, where: str) -> dict:
    """The checkpoint's d1 flags, refused by name when they ask for what is not implemented."""
    flags = {
        name: hf_config.get(name, 1 if name == "d1_prompt" else None) for name in SERVED_FLAGS
    }
    for name, served in SERVED_FLAGS.items():
        if flags[name] != served:
            raise SystemExit(
                f"{where} declares {name}={flags[name]!r}; this port implements {name}={served!r} "
                "only, so its answers would be read under the wrong layout"
            )
    return flags


def compile_towers(repo_id, out_dir, **kwargs):
    """Both towers under the d1 mask, prefill only, calibrated on d1's own rows (`calibration`),
    with `d1.json` written beside them."""
    from model_axscript.llm.checkpoint import repo_file
    from model_axscript.llm.models.lfm3vl.pipeline import build_artifacts
    from model_axscript.shared.calibration_data import DEFAULT_VLM_CALIBRATION_SAMPLES

    with open(repo_file(repo_id, "config.json"), encoding="utf-8") as f:
        flags = check_flags(json.load(f), repo_id)
    with open(repo_file(repo_id, "calibration.json"), encoding="utf-8") as f:
        temperatures = _checked_calibration(json.load(f), repo_id)
    samples, counts = calibration(
        repo_id,
        kwargs.get("num_samples", DEFAULT_VLM_CALIBRATION_SAMPLES),
        kwargs.get("context_len", CONTEXT_LEN),
    )
    built = build_artifacts(
        repo_id,
        out_dir,
        calibration=samples,
        calibration_source=f"{counts['pictures_source']}; {DECISION_ROWS_LABEL}",
        implementation=IMPLEMENTATION,
        phases=("prefill",),
        prefill_widths=PREFILL_WIDTHS,
        **kwargs,
    )
    snapshot = {"calibration": temperatures, "flags": flags, "calibrated_on": counts}
    (Path(out_dir) / SNAPSHOT).write_text(json.dumps(snapshot, indent=2) + "\n")
    return built


def calibration(
    repo_id: str, num_images: int, context_len: int = CONTEXT_LEN
) -> tuple[list[dict], dict]:
    """Calibration samples as the device reads them, every one with the d1 mask, and how many of
    each kind there are.

    The default VLM set (pictures under a chat prompt) never shows the decoder a
    decision row, so d1 calibrates on decision rows too: the served questions of the decision
    suite's calibration, training and development splits (never its test split), rendered by
    `d1.render_prompt`, beside those pictures.
    """
    import random

    import torch

    from model_axscript.llm.models.lfm3vl.lfm3vl import config_from_pretrained
    from model_axscript.llm.models.lfm3vl.pipeline import multimodal_calibration

    from . import d1
    from .decisions import tokenizer as load
    from .kev_calibration import SEED, sampled_records

    tokenizer = load(repo_id)
    rng = random.Random(SEED)
    rows = []
    for _split, records in sampled_records(rng):
        for record in records:
            for raw in record["questions"].values():
                try:
                    (question,) = d1.parse_questions({"questions": {"q": raw}})
                except ValueError:
                    continue  # a question type this port does not serve yet
                text = d1.render_prompt(tokenizer, record["state"], question)
                ids = tokenizer.encode(text, add_special_tokens=False)
                if len(ids) <= context_len:
                    rows.append(ids)
    rng.shuffle(rows)
    samples = [
        {"input_ids": torch.as_tensor(ids)[None], "patches": None, "bidirectional": True}
        for ids in rows[:TEXT_CALIBRATION_ROWS]
    ]
    config = config_from_pretrained(repo_id, image_size=IMAGE_SIZE)
    pictures = multimodal_calibration(tokenizer, config, num_samples=num_images)
    samples += [{**sample, "bidirectional": True} for sample in pictures]
    return samples, {
        "decision_rows": len(samples) - len(pictures),
        "pictures": len(pictures),
        "pictures_source": pictures.source,
    }


def parse_request(prompt: str) -> dict:
    """A `run` prompt as a request: a JSON request as given, plain text as the state.

    `media` is an optional list of one picture, `[{"type": "image", "path": ...}]`, which is
    stretched to the compiled 512x512 grid. Checked here, before any model loads, so a
    malformed request is refused by name.
    """
    from . import d1

    try:
        request = json.loads(prompt)
    except json.JSONDecodeError as exc:
        if prompt.lstrip().startswith("{"):
            raise SystemExit(f"the request is not valid JSON: {exc}") from None
        request = None
    if not isinstance(request, dict):
        return {**DEFAULT_REQUEST, "state": prompt}
    if "state" not in request or not isinstance(request.get("questions"), dict):
        raise SystemExit("a JSON request needs 'state' and 'questions' (name -> question)")
    if not request["questions"]:
        raise SystemExit("'questions' is empty: a request asks at least one question")
    media = request.get("media")
    if media is not None and not (
        isinstance(media, list)
        and len(media) == 1
        and isinstance(media[0], dict)
        and media[0].get("type") == "image"
        and isinstance(media[0].get("path"), str)
    ):
        raise SystemExit('\'media\' is one picture: [{"type": "image", "path": "<file>"}]')
    if media and not Path(media[0]["path"]).is_file():
        raise SystemExit(f"the picture {media[0]['path']!r} is not a readable file")
    try:
        d1.parse_questions(request)
    except ValueError as refused:
        raise SystemExit(f"malformed request: {refused}") from None
    return request


def _checked_calibration(calibration, where) -> dict:
    """`calibration.json`'s content, refused by name unless its default temperature is a
    positive number."""
    default = calibration.get("default") if isinstance(calibration, dict) else None
    if isinstance(default, bool) or not isinstance(default, (int, float)) or default <= 0:
        raise SystemExit(f"{where}: calibration.json's 'default' temperature is {default!r}")
    return calibration


def load_head(config) -> dict:
    """The artifact's `d1.json`: the calibration temperatures both legs score with, read and
    checked before anything loads, so an artifact without one (not a d1 build) is refused."""
    path = Path(config.artifact_dir) / SNAPSHOT
    if not path.is_file():
        raise SystemExit(
            f"{config.artifact_dir} has no {SNAPSHOT}, so it is not a d1 artifact: pass that "
            "model's tag, or rebuild it with the d1 tag"
        )
    return _snapshot(str(path))


@functools.lru_cache(maxsize=None)
def _snapshot(path: str) -> dict:
    snapshot = json.loads(Path(path).read_text())
    check_flags(snapshot["flags"], path)
    return _checked_calibration(snapshot["calibration"], path)


def _tokenizer(config):
    """The artifact's own tokenizer, the one object both legs encode with."""
    from .decisions import tokenizer

    return tokenizer(str(config.artifact_dir))


def _expand(ids, image_token_id: int, count: int) -> list[int]:
    """`ids` with each picture's one placeholder expanded to its `count` image tokens."""
    out = []
    for t in ids:
        out += [t] * count if t == image_token_id else [t]
    return out


def _patches(media, vision_config):
    import numpy as np

    from model_axscript.llm.models.lfm2vl.pipeline import load_image
    from model_axscript.llm.models.lfm3vl.lfm3vl import preprocess

    # fit: d1's own processor keeps the aspect ratio at a variable size; this port has one
    # compiled grid and stretches every picture onto it, as the README says.
    pictures = [preprocess(load_image(m["path"]), vision_config, fit=True) for m in media]
    return np.concatenate(pictures)


class D1Device:
    """The compiled towers and `slot_logits(ids, media)`: the logits at a row's last token."""

    def __init__(self, artifact_dir, device=None):
        from model_axscript.llm.models.lfm2vl.pipeline import open_artifact
        from model_axscript.llm.models.lfm3vl.pipeline import Lfm3VlPipeline
        from model_axscript.shared.artifact_contract import decoder_batches

        self.pipe = Lfm3VlPipeline(*open_artifact(artifact_dir), device=device)
        #: Question rows the decoder's prefill graph carries per call.
        self.batch_size = decoder_batches(artifact_dir)[0]
        self._encoded = (None, None)
        if self.pipe.impl.name != IMPLEMENTATION:
            name = self.pipe.impl.name
            self.release()
            raise SystemExit(
                f"{artifact_dir} was compiled for {name}, not {IMPLEMENTATION}: its decoder "
                "reads a row causally, which is not how d1 answers. Rebuild it with the d1 tag."
            )

    @property
    def context_len(self) -> int:
        return self.pipe.context_len

    @property
    def num_cores(self) -> int:
        """What the pair reserves: the wider of the two towers, one connection for both."""
        return self.pipe.num_cores

    @property
    def _runtime(self):
        """The decoder's runtime, which holds the device both towers share."""
        return self.pipe.text_runtime

    def slot_logits(self, ids, media):
        import numpy as np

        from model_axscript.llm.host_inputs import BatchLayout
        from model_axscript.llm.models.lfm3vl.pipeline import VisionInputs, build_prompt

        pipe = self.pipe
        ids = _expand(ids, pipe.config.image_token_id, pipe.config.vision.num_merged)
        patches, vision = self._encode(media)
        pipe.impl.set_prompt(
            build_prompt(pipe.config, VisionInputs(np.asarray(ids), patches), vision)
        )
        try:
            width = pipe.impl.select_prefill(
                len(ids), None, pipe.context_len, pipe.text_runtime.graph_names
            )
            hidden = pipe.impl.prefill_hidden(
                pipe.text_runtime,
                pipe.host_params,
                BatchLayout.from_prompts([ids], 1),
                pipe.context_len,
                width,
            )
            return pipe.impl.compute_logits(
                hidden, pipe.host_params, position=len(ids) - 1, runtime=pipe.text_runtime
            )[0]
        finally:
            pipe.impl.set_prompt(None)

    def slot_logits_rows(self, rows, media):
        """`[len(rows), vocab]`: up to `batch_size` question rows in one left-padded prefill.

        Left padding puts every real row's last token at slot `padded_length - 1`, so one read
        answers every row. With a picture, each row carries its own prompt context, sharing the
        request's encoded pictures (`set_row_prompts`); without one no row has image rows to
        splice, so no context is set and every lane embeds its tokens as they are. The unused
        lanes are fillers.
        """
        import numpy as np

        from model_axscript.llm.host_inputs import BatchLayout
        from model_axscript.llm.models.lfm3vl.pipeline import VisionInputs, build_prompt

        pipe = self.pipe
        expanded = [
            _expand(ids, pipe.config.image_token_id, pipe.config.vision.num_merged) for ids in rows
        ]
        patches, vision = self._encode(media)
        if vision is not None:
            pipe.impl.set_row_prompts(
                [
                    build_prompt(pipe.config, VisionInputs(np.asarray(ids), patches), vision)
                    for ids in expanded
                ]
            )
        try:
            unwidened = BatchLayout.from_prompts(expanded, self.batch_size)
            width = pipe.impl.select_prefill(
                unwidened.padded_length,
                None,
                pipe.context_len,
                pipe.text_runtime.graph_names,
                batch_size=unwidened.batch_size,
            )
            # The decode loop's layout: each padded row's keys where its lanes are alone.
            layout = pipe.impl.lockstep_layout(
                expanded, self.batch_size, width, context_len=pipe.context_len
            )
            hidden = pipe.impl.prefill_hidden(
                pipe.text_runtime, pipe.host_params, layout, pipe.context_len, chunk_len=width
            )
            logits = pipe.impl.compute_logits(
                hidden,
                pipe.host_params,
                position=layout.padded_length - 1,
                runtime=pipe.text_runtime,
            )
            return logits[: len(rows)]
        finally:
            pipe.impl.set_row_prompts(None)

    def _encode(self, media):
        """(patches, vision tokens) for a request's pictures, encoded once for all its questions."""
        if not media:
            return None, None
        key = tuple(m["path"] for m in media)
        if self._encoded[0] != key:
            patches = _patches(media, self.pipe.config.vision)
            self._encoded = (key, (patches, self.pipe.vision.encode(patches)))
        return self._encoded[1]

    def device_name(self) -> str:
        return self._runtime._device.name

    def release(self) -> None:
        self.pipe.release()


def load_device(artifact_dir, device=None) -> D1Device:
    """The compiled towers, with a `release()`."""
    return D1Device(artifact_dir, device)


def load_reference(config):
    """The fp32 torch d1 on the GPU when the machine has one (`config.cal_device`), else the CPU."""
    from model_axscript.llm.calibration import calibration_device
    from model_axscript.llm.models.lfm3vl.lfm3vl import Lfm3VlForConditionalGeneration

    return Lfm3VlForConditionalGeneration.from_pretrained(
        config.repo_id,
        image_size=tuple(config.image_size),
        device=calibration_device(config.cal_device),
        quantize_attention=False,
    )


def reference_slot_logits(model):
    """`slot_logits(ids, media)` on the fp32 leg: the head at the last row only."""
    import torch

    def slot_logits(ids, media):
        ids = _expand(ids, model.config.image_token_id, model.config.vision.num_merged)
        sample = {"input_ids": torch.tensor([ids]), "patches": None}
        if media:
            sample["patches"] = torch.from_numpy(_patches(media, model.config.vision))
        with torch.no_grad():
            hidden = model.text_model(
                inputs_embeds=model.input_embeddings(sample), bidirectional=True
            )
            return model.lm_head(hidden[0, -1]).float().cpu().numpy()

    return slot_logits


def _extra_tokens(request, num_merged: int) -> int:
    return (num_merged - 1) * len(request.get("media") or ())


def device_probabilities(model: D1Device, request: dict, config) -> list[dict]:
    """The device leg of a score: `d1.answers` over the compiled towers."""
    from . import d1

    extra = _extra_tokens(request, model.pipe.config.vision.num_merged)
    return d1.answers(
        model.slot_logits,
        _tokenizer(config),
        load_head(config),
        request,
        model.context_len,
        extra,
        **_rows(model),
    )


def _rows(model) -> dict:
    """A batched artifact's questions go in `batch_size` rows per call; one row otherwise."""
    if model.batch_size == 1:
        return {}
    return {"rows_logits": model.slot_logits_rows, "width": model.batch_size}


def reference_probabilities(reference, request: dict, config) -> list[dict]:
    """The fp32 leg: the same host steps over the torch model, with the same tokenizer and at
    the device's context, so a question the device cannot hold is skipped on both legs."""
    from . import d1

    extra = _extra_tokens(request, reference.config.vision.num_merged)
    return d1.answers(
        reference_slot_logits(reference),
        _tokenizer(config),
        load_head(config),
        request,
        config.context_len,
        extra,
    )


def decision_call(model: D1Device, config):
    """`(call, seq_len)`: one decision on the device (the default request's first question)."""
    from . import d1

    request = {
        **DEFAULT_REQUEST,
        "questions": dict(list(DEFAULT_REQUEST["questions"].items())[:1]),
    }
    (question,) = d1.parse_questions(request)
    tokenizer = _tokenizer(config)
    ids = tokenizer.encode(
        d1.render_prompt(tokenizer, request["state"], question), add_special_tokens=False
    )
    option_ids = d1.option_token_ids(tokenizer, question)
    temperature = d1.calibration_temperature(load_head(config), question)

    batch = getattr(model, "batch_size", 1)
    if batch == 1:

        def one_decision():
            return d1.option_probabilities(model.slot_logits(ids, None), option_ids, temperature)

    else:
        # A batched artifact answers `batch` rows per call: the question in every lane.
        def one_decision():
            return [
                d1.option_probabilities(logits, option_ids, temperature)
                for logits in model.slot_logits_rows([ids] * batch, None)
            ]

    return one_decision, len(ids)


def benchmark(model: D1Device, config) -> dict:
    """One call timed on the device, median of 3 after a warm-up (`seq_len`, `ttft_ms`). A
    batched artifact's call answers `batch_size` rows, so its row states `batch_size` and the
    `decisions_per_s` the call gives."""
    from .decisions import time_decision

    one_decision, seq_len = decision_call(model, config)
    timing = time_decision(one_decision, seq_len, model.device_name())
    batch = getattr(model, "batch_size", 1)
    if batch > 1:
        timing["batch_size"] = batch
        timing["decisions_per_s"] = round(batch * 1000 / timing["ttft_ms"], 2)
    return timing


def decide(model: D1Device, requests, config, fp32: bool = False) -> str:
    """Each question's answer and its probability per option on the device, with the fp32
    reference's beside it when `fp32` (a fidelity column: both legs read the same rows)."""
    from .decisions import describe

    device = [device_probabilities(model, request, config) for request in requests]
    if not fp32:
        return describe(device, None)
    reference = load_reference(config)
    return describe(device, [reference_probabilities(reference, r, config) for r in requests])
