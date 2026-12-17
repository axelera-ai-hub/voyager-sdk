# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""What every Kev card shares: its config, request parsing and the decision seams.

A Kev checkpoint is a LoRA adapter on a Qwen3.5 base plus a pointer head (`head.pt`). The
adapter is merged into the base at load (`checkpoint.lora_adapter`), so the device graph is the
`qwen3.5-metis` kernel the matching Qwen3.5 card compiles, at the same one core. What differs is
the OUTPUT: Kev runs prefill only and scores the options it is given with a host head over the
final hidden states (`kev.py`), so `run` prints probabilities per option, not generated text.
A card is its tag and its checkpoint; everything here reads the rest from the config.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

from .decisions import tokenizer as shared_tokenizer

#: One question row is the state plus that question's branch. Kev's validated length is 8192;
#: 4096 is the largest context the Metis Qwen3.5 kernel compiles, so a row over it is refused
#: by `kev.rows` rather than truncated.
CONTEXT_LEN = 4096

#: A request in Kev's System One shape. `run` takes one as its prompt; plain text is read as
#: the state, asked this default question.
DEFAULT_QUESTIONS = {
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
}
# Long enough that the timed row (the state and the first question, 251 tokens) prefills two
# 128-token chunks.
DEFAULT_STATE = (
    "Order 1182, placed on March 3 for a pair of running shoes and two packs of socks, was "
    "charged twice to my card: once on March 3 and again on March 5, both for $96.40. The "
    "bank statement shows two separate transactions with the same merchant reference, and "
    "the order history in my account lists only one order. The parcel arrived on March 8 "
    "and everything in it was correct, so I do not want to return anything. I contacted "
    "support by chat on March 9 and was told the second charge was a temporary hold that "
    "would disappear within three business days, but it is now March 20 and the money has "
    "not come back. My card has a low limit and this second charge has already caused another "
    "payment to be declined. I would like the duplicate charge of $96.40 refunded to the "
    "original card as soon as possible, and a written confirmation that only one charge "
    "remains on the order. Please also tell me whether the declined payment fee my bank "
    "charged can be covered, since it was caused by the duplicate charge."
)


def kev_config(repo_id: str, artifact_dir, cal_device: str = ""):
    """The build+run config of the Kev checkpoint `repo_id`.

    ``cal_device`` is the torch device calibration runs on, and where `run --fp32` loads the
    fp32 reference.
    """
    from model_axscript.llm.shared.config import GenerationConfig

    return GenerationConfig(
        implementation="qwen3.5-metis",
        repo_id=repo_id,
        artifact_dir=Path(artifact_dir),
        context_len=CONTEXT_LEN,
        supported_context_lens=(CONTEXT_LEN,),
        chunk_lens=(128,),
        num_cores=1,
        # `--generation EUROPA` builds the Europa kernel of the same architecture, sharded
        # over the part's 8 cores, prefill only: Kev never decodes, and the Europa Qwen3.5
        # decode kernels do not compile with this toolchain ("token hp_dma_0->sw not
        # produced"). Metis builds the kernel's full phase set, the configuration the device
        # golden gate measures; a decision reads the prefill alone.
        generation_overrides={
            "EUROPA": {"implementation": "qwen3.5-europa-multicore", "phases": ("prefill",)}
        },
        # Kev's own question rows (`kev_calibration.py`), 256 windows: the default mix never
        # shows the backbone a decision row. On Kev-0.8B on Metis it lost 2.3 points of hard-v1
        # accuracy (442 questions, 0.652 against fp32 0.674) where these rows lose 0.7 (0.667).
        calib_sources=(("model_axscript.decision.shared.kev_calibration:corpus", 256),),
        calib_budget=256,
        prompt=json.dumps({"state": DEFAULT_STATE, "questions": DEFAULT_QUESTIONS}),
        cal_device=cal_device,
    )


def parse_request(prompt: str) -> dict:
    """A `run` prompt as a request: a JSON request as given, plain text as the state.

    Checked here, before any model loads, so a malformed request is refused by name.
    """
    from . import kev

    try:
        request = json.loads(prompt)
    except json.JSONDecodeError as exc:
        # A typo in a JSON request must not quietly score the default questions over its text.
        if prompt.lstrip().startswith("{"):
            raise SystemExit(f"the request is not valid JSON: {exc}") from None
        request = None
    if isinstance(request, list):
        raise SystemExit("a JSON request is one object, not an array")
    if not isinstance(request, dict):
        return {"state": prompt, "questions": DEFAULT_QUESTIONS}
    if "state" not in request or "questions" not in request:
        raise SystemExit("a JSON request needs both 'state' and 'questions'")
    if not isinstance(request["questions"], dict):
        raise SystemExit("'questions' must map each question's name to the question")
    if not request["questions"]:
        raise SystemExit("'questions' is empty: a request asks at least one question")
    for name, question in request["questions"].items():
        if not isinstance(question, dict) or "type" not in question:
            raise SystemExit(f"question {name!r} must be an object with a 'type'")
    try:
        kev.to_record(request)
    except ValueError as refused:
        raise SystemExit(str(refused)) from None
    except (AttributeError, TypeError) as refused:
        # A field of the wrong shape (criteria as a list rather than an object).
        raise SystemExit(f"malformed request: {refused}") from None
    return request


def load_reference(config):
    """The fp32 torch backbone, the same merged checkpoint the device leg was built from, on
    the GPU when the machine has one (`config.cal_device`), else the CPU."""
    from model_axscript.llm.models.qwen3_5.qwen3_5 import Qwen3_5ForCausalLM

    return Qwen3_5ForCausalLM.from_pretrained(config.repo_id, device=config.cal_device).eval()


def reference_hidden(model):
    """`hidden(ids)` for `kev.answers` on the fp32 leg."""
    import torch

    device = next(model.parameters()).device

    def hidden(ids):
        with torch.no_grad():
            x = torch.tensor([ids], device=device)
            positions = torch.arange(len(ids), device=device)[None]
            return model.model(x, positions).float()[0].cpu().numpy()

    return hidden


def load_device(artifact_dir, device=None):
    """The compiled backbone: `last_hidden_state(ids)` over one causal row, and `release()`."""
    from model_axscript.llm.huggingface import model_cls

    return model_cls().from_artifact(artifact_dir, device=device)


def decision_call(model, config):
    """Return `(call, seq_len)`: `call` makes one decision on the device, the default request's
    first question, prefill plus head. What `benchmark` and each report copy time."""
    from . import kev

    head = _head(config.repo_id)
    record, _ = kev.to_record(parse_request(config.prompt))
    row = kev.rows(model.tokenizer, record, max_len=model._context_len)[0]

    def one_decision():
        hidden = model.last_hidden_state(row.ids)
        return kev.softmax(head.logits(hidden[row.decide], hidden[row.options]))

    return one_decision, len(row.ids)


def benchmark(model, config) -> dict:
    """One decision timed on the device, median of 3 after a warm-up. A report row (`seq_len`,
    `ttft_ms`) and the device it ran on (`device_used`)."""
    from .decisions import time_decision

    one_decision, seq_len = decision_call(model, config)
    return time_decision(one_decision, seq_len, model._runtime._device.name)


def load_head(config):
    """The checkpoint's pointer head, resolved before the device or the reference loads, so a
    checkpoint that has none (not a decision model's) is refused by name."""
    from . import kev

    try:
        return _head(config.repo_id)
    except FileNotFoundError:
        raise SystemExit(
            f"{config.artifact_dir} was built from {config.repo_id}, which has no "
            f"{kev.HEAD_FILE} (or it is not cached and the hub is unreachable), so it is not a "
            "decision artifact: pass that model's tag, or another --output-dir"
        ) from None
    except ValueError as refused:
        raise SystemExit(str(refused)) from None


@functools.lru_cache(maxsize=None)
def _head(repo_id: str):
    from . import kev

    return kev.PointerHead.load(repo_id)


def device_probabilities(model, request: dict, config) -> list[dict]:
    """The device leg of a score: `kev.answers` over the compiled backbone."""
    from . import kev

    head = _head(config.repo_id)
    return kev.answers(model.last_hidden_state, model.tokenizer, head, request, model._context_len)


def reference_probabilities(reference, request: dict, config) -> list[dict]:
    """The fp32 leg of a score: the same host steps over the torch backbone, at the same
    context, so a question the device cannot hold is skipped on both legs."""
    from . import kev

    head = _head(config.repo_id)
    tokenizer = shared_tokenizer(config.repo_id)
    return kev.answers(reference_hidden(reference), tokenizer, head, request, config.context_len)


def decide(model, requests, config, fp32: bool = False) -> str:
    """Each question's answer and its probability per option on the device.

    `fp32` adds the fp32 reference's probability beside each: a FIDELITY column, not the card's
    accuracy, since both legs read the same rows through the same host head. The reference is a
    second model load and an fp32 prefill per question, so it loads only when asked, after the
    device leg.
    """
    from .decisions import describe

    device = [device_probabilities(model, request, config) for request in requests]
    if not fp32:
        return describe(device, None)
    reference = load_reference(config)
    return describe(device, [reference_probabilities(reference, r, config) for r in requests])
