# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Stage-by-stage diff of an AxScript VLM against its HuggingFace fp32 reference.

A debug tool for an accuracy report: it names the FIRST stage boundary where a leg stops
agreeing with fp32, so a bad answer is attributed to a stage rather than to the final metric.

Artifact mode, one (image, prompt) through every leg::

    python -m model_axscript.vlm.shared.stage_diff lfm2.5-vl-450m \\
        --artifact-dir build/lfm2.5-vl-450m/axscript --image examples/images/apple.jpg \\
        --prompt "What color is the fruit?" --legs hf,host_fp,host_q,chip --device metis-0-2d-0

* ``chip``: the built artifact through the family's HuggingFace-shaped class, with the
  artifact's own processor. Its inputs (token ids, pixels) feed the ``hf`` leg too.
* ``hf``: stock transformers model and processor of the card's ``repo_id``, fp32: the
  reference every other leg is compared against.
* ``host_fp`` / ``host_q``: the family's torch reference, unquantized and fake-quantized the
  way the build calibrates it (on ``--host-calib``). Needs a host adapter (`HOST_ADAPTERS`).

Stages, each as cosine against ``hf``: ``pixel_values`` (artifact processor vs stock
processor), ``image_embeds`` (vision tower + connector output spliced into the prompt),
``prefill_logits`` (last prompt position, mean-centered since a constant offset does not change
the softmax; with the top-5 tokens), and the first N greedy tokens. The chip row also carries
its cosine against ``host_q``: high there and low against ``hf`` means the quantization, not
the device, lost the answer.

Host-only mode, no artifact and no device: the image-embedding cosine of the fake-quantized
tower against fp32, per picture and per calibration set::

    python -m model_axscript.vlm.shared.stage_diff qwen3-vl-2b-instruct --host-only \\
        --image examples/images/apple.jpg --pages 3 --host-calib documents,default --num-cal 72

``--pages N`` adds the first N DocVQA validation pages. ``--host-calib`` takes ``default``
(what a build calibrates on, `shared.calibration_data.vlm_calibration_turns`), ``documents``
(pages only), ``photos`` (photographs only), or a mix of `calibration_data.DOMAINS` joined by
``+`` (``document+photo+chart``), split evenly (`calibration_data.mixed_calibration_turns`), or
with a count each (``document:48+photo:48+chart:24``, `counted_calibration_turns`). No set
reads more of a domain than calibration_overlap checked (`calibration_data.checked_rows`: 73
pages or photographs, 37 charts or scene-text photographs), so a one-domain or even set needs a
``--num-cal`` below the card's own budget.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch

_TEXT_KEYS = ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids")

#: The DocVQA split the benchmark scores, at the revision it scores: probe pages, never
#: calibration ones.
_DOCVQA_VALIDATION = (
    "lmms-lab-encoder/DocVQA@539088ef8a8ada01ac8e2e6d4e372586748a265e",
    "DocVQA",
    "validation",
)


def card(tag: str):
    """The vlm card module for a tag."""
    from model_axscript.shared import cli

    directory = cli.tags("vlm").get(tag)
    if directory is None:
        raise SystemExit(f"unknown vlm tag {tag!r}; known: {sorted(cli.tags('vlm'))}")
    return importlib.import_module(f"model_axscript.vlm.{directory.name}")


def family_package(module) -> str:
    """``model_axscript.llm.models.<family>``, from the card's RUN_MODULE."""
    return module.RUN_MODULE.rsplit(".", 1)[0]


def cosine(x: torch.Tensor, r: torch.Tensor, centered: bool = False) -> float:
    x, r = x.detach().double().cpu().reshape(-1), r.detach().double().cpu().reshape(-1)
    if centered:
        x, r = x - x.mean(), r - r.mean()
    return float(x @ r / (x.norm() * r.norm()).clamp_min(1e-30))


def stats(x: torch.Tensor, ref: torch.Tensor | None, centered: bool = False) -> dict:
    x = x.detach().double().cpu().reshape(-1)
    row = {"mean": float(x.mean()), "std": float(x.std())}
    if ref is not None:
        r = ref.detach().double().cpu().reshape(-1)
        if r.numel() != x.numel():
            row["note"] = f"size {x.numel()} vs ref {r.numel()}"
        else:
            row["cos"] = cosine(x, r, centered)
            row["max_abs"] = float((x - r).abs().max())
    return row


def top5(logits: torch.Tensor, tokenizer) -> list[str]:
    ids = logits.detach().float().cpu().reshape(-1).topk(5).indices.tolist()
    return [repr(tokenizer.decode([i])) for i in ids]


def first_tensor(out) -> torch.Tensor:
    """The image embeddings out of whatever a get_image_features or encode call returns."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        out = out.pooler_output
    elif hasattr(out, "last_hidden_state"):
        out = out.last_hidden_state
    if isinstance(out, list):
        parts = [first_tensor(o) for o in out]
        return torch.cat([p.reshape(-1, p.shape[-1]) for p in parts])
    if isinstance(out, tuple):
        return first_tensor(out[0])
    return out if torch.is_tensor(out) else torch.as_tensor(np.asarray(out))


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------------------
# Host adapters: one per family, quantizing through the build's own shared step.
# --------------------------------------------------------------------------------------


class HostAdapter:
    """How one family's torch reference loads, samples, encodes and quantizes.

    `load` follows the family's ``build_artifacts``, and `quantize` is the build's own step
    (`vlm_quant.calibrate_and_quantize` with the family's ``QUANT_RECIPE``); `samples` renders
    pictures the way its calibration does, so a probe picture reaches the tower as an
    inference one would. Text-only calibration samples a build adds are left out: they never reach the
    vision tower, which is what `image_embeds` measures.
    """

    def load(self, cfg, device):
        raise NotImplementedError

    def samples(self, model, images, prompts) -> list[dict]:
        raise NotImplementedError

    def image_embeds(self, model, sample) -> torch.Tensor:
        raise NotImplementedError

    #: The family's model module, which declares its `QUANT_RECIPE`.
    family_module = ""

    def quantize(self, model, samples, cfg) -> None:
        """The build's own step (`vlm_quant.calibrate_and_quantize`) with the family's recipe
        and the card's strengths, so the host reference is the model the build quantizes."""
        import importlib

        from model_axscript.llm.vlm_quant import calibrate_and_quantize, resolve

        family = importlib.import_module(self.family_module).QUANT_RECIPE
        # Resolved as the entry's build resolves it (the card's strengths over the family's),
        # with the LUT ranges recorded after the quantization, as a default build records them.
        recipe = resolve(family, smooth_alpha=cfg.smooth_alpha, qk_alpha=cfg.qk_alpha)
        calibrate_and_quantize(model, samples, recipe, luts="after")

    def logits(self, model, sample):
        """Last-position logits, or None where the family has no host splice here."""
        return None

    def greedy(self, model, sample, tokens: int, eos) -> list[int]:
        """Greedy tokens through a reference with `input_embeddings` and `text_model`."""
        emb = model.input_embeddings(sample)
        out = []
        for _ in range(tokens):
            t = int(model.lm_head(model.text_model(emb))[0, -1].argmax())
            out.append(t)
            if t in eos:
                break
            step = model.text_model.embed_tokens(torch.tensor([[t]], device=emb.device))
            emb = torch.cat([emb, step], 1)
        return out


class _Lfm2Vl(HostAdapter):
    family_module = "model_axscript.llm.models.lfm2vl.lfm2vl"

    def load(self, cfg, device):
        from model_axscript.llm.models.lfm2vl import pipeline as P
        from model_axscript.llm.models.lfm2vl.lfm2vl import Lfm2VlForConditionalGeneration

        model = Lfm2VlForConditionalGeneration.from_pretrained(
            cfg.repo_id, image_size=tuple(cfg.image_size), device=device, quantize_attention=True
        )
        model.config.vision.fit_mode = cfg.fit_mode
        self.processor = P.load_processor(cfg.repo_id)
        return model

    def samples(self, model, images, prompts):
        from model_axscript.llm.models.lfm2vl import pipeline as P

        return P.multimodal_calibration(self.processor, model.config, images, prompts)

    def image_embeds(self, model, sample):
        return model.visual(sample["patches"].to(model.device)).float()

    def logits(self, model, sample):
        return model(sample)[0, -1].float()


class _Lfm3Vl(HostAdapter):
    family_module = "model_axscript.llm.models.lfm3vl.lfm3vl"

    def load(self, cfg, device):
        from model_axscript.llm.generate import load_tokenizer
        from model_axscript.llm.models.lfm3vl.lfm3vl import Lfm3VlForConditionalGeneration

        self.tokenizer = load_tokenizer(cfg.repo_id)
        return Lfm3VlForConditionalGeneration.from_pretrained(
            cfg.repo_id, image_size=tuple(cfg.image_size), device=device, quantize_attention=True
        )

    def samples(self, model, images, prompts):
        from model_axscript.llm.models.lfm3vl import pipeline as P

        out = []
        for image, prompt in zip(images, prompts):
            item = P.render(self.tokenizer, model.config, P.user_turn(prompt), [image], fit=True)
            out.append(
                {
                    "input_ids": torch.as_tensor(item.input_ids)[None],
                    "patches": torch.as_tensor(item.patches),
                }
            )
        return out

    def image_embeds(self, model, sample):
        return model.visual(sample["patches"].to(model.text_model.embed_tokens.weight.device))


class _Qwen3Vl(HostAdapter):
    family_module = "model_axscript.llm.models.qwen3vl.qwen3vl"

    def load(self, cfg, device):
        from transformers import AutoProcessor

        from model_axscript.llm.models.qwen3vl.qwen3vl import Qwen3VLForConditionalGeneration

        model = Qwen3VLForConditionalGeneration.from_pretrained(
            cfg.repo_id, image_size=tuple(cfg.image_size), device=device, quantize_attention=True
        )
        model.config.vision.fit_mode = cfg.fit_mode
        self.processor = AutoProcessor.from_pretrained(cfg.repo_id)
        return model

    def samples(self, model, images, prompts):
        from model_axscript.llm.models.qwen3vl import pipeline as P

        return P.multimodal_calibration(self.processor, model.config, images, prompts)

    def image_embeds(self, model, sample):
        return first_tensor(model.visual(sample["patches"].to(model.device))).float()

    def logits(self, model, sample):
        # forward() runs the splice, the DeepStack injection, MRoPE and the lm_head.
        return model(sample)[0, -1].float()

    def greedy(self, model, sample, tokens: int, eos) -> list[int]:
        # No KV cache in the torch reference: the whole sequence is re-run per token.
        ids = torch.as_tensor(sample["input_ids"]).reshape(1, -1).to(model.device)
        out = []
        for _ in range(tokens):
            t = int(model({**sample, "input_ids": ids})[0, -1].argmax())
            out.append(t)
            if t in eos:
                break
            ids = torch.cat([ids, torch.tensor([[t]], device=ids.device)], 1)
        return out


class _Ministral3(HostAdapter):
    family_module = "model_axscript.llm.models.ministral3.ministral3"

    def load(self, cfg, device):
        from model_axscript.llm.models.ministral3 import pipeline as P
        from model_axscript.llm.models.ministral3.ministral3 import (
            Ministral3ForConditionalGeneration,
        )

        model = Ministral3ForConditionalGeneration.from_pretrained(
            cfg.repo_id, image_size=tuple(cfg.image_size), device=device, quantize_attention=True
        )
        model.config.vision.fit_mode = cfg.fit_mode
        self.processor = P.load_processor(cfg.repo_id)
        return model

    def samples(self, model, images, prompts):
        from model_axscript.llm.models.ministral3 import pipeline as P

        return P.multimodal_calibration(self.processor, model.config, images, prompts)

    def image_embeds(self, model, sample):
        return model.encode_images(sample["patches"].to(model.device)).float()


class _SmolVlm2(HostAdapter):
    family_module = "model_axscript.llm.models.smolvlm2.smolvlm2"

    def load(self, cfg, device):
        from model_axscript.llm.models.smolvlm2.processor import make_processor
        from model_axscript.llm.models.smolvlm2.smolvlm2 import load_pretrained

        self.processor = make_processor(cfg.repo_id)
        return load_pretrained(cfg.repo_id, dtype=torch.float32, device=device)

    def samples(self, model, images, prompts):
        from model_axscript.llm.models.smolvlm2.calibration import _sample
        from model_axscript.llm.models.smolvlm2.processor import build_inputs

        return [_sample(build_inputs(self.processor, i, p)) for i, p in zip(images, prompts)]

    def image_embeds(self, model, sample):
        device = next(model.parameters()).device
        return model.encode_images(sample["pixel_values"].to(device)).float()


HOST_ADAPTERS = {
    "lfm2vl": _Lfm2Vl,
    "lfm3vl": _Lfm3Vl,
    "qwen3vl": _Qwen3Vl,
    "ministral3": _Ministral3,
    "smolvlm2": _SmolVlm2,
}


def adapter_for(module) -> HostAdapter:
    family = family_package(module).rsplit(".", 1)[-1]
    if family not in HOST_ADAPTERS:
        raise SystemExit(f"no host adapter for {family}; add one to HOST_ADAPTERS")
    return HOST_ADAPTERS[family]()


def calibration_counts(name: str, n: int) -> dict[str, int]:
    """How many turns of each domain the host_q set ``name`` reads at budget ``n``. Refused
    with the usage, before any row is read, when it cannot be read as asked: a malformed name,
    or a domain past the rows calibration_overlap checked (``documents`` at a card's 168)."""
    from model_axscript.shared import calibration_data as C

    usage = (
        f"unknown calibration set {name!r}: default, documents, photos, or a mix of "
        f"{', '.join(C.DOMAINS)} joined by '+', either all with counts (document:48+chart:24) "
        "or none"
    )
    domains = name.split("+")
    try:
        if name == "default":
            least, most = len(C.VLM_CALIBRATION_WEIGHTS), C.MAX_VLM_CALIBRATION_SAMPLES
            if not least <= n <= most:
                raise ValueError(f"the default set takes {least} to {most} turns")
            counts = C.shares(n, C.VLM_CALIBRATION_WEIGHTS)
        elif name == "documents":
            counts = {"document": n}
        elif name == "photos":
            counts = {"photo": n}
        elif all(":" in d for d in domains):  # document:48+photo:48+chart:24, the budget ignored
            pairs = [d.split(":") for d in domains]
            named = [p[0] for p in pairs]
            if len(set(named)) != len(named) or not all(
                len(p) == 2 and p[0] in C.DOMAINS and p[1].isdigit() for p in pairs
            ):
                raise SystemExit(usage)
            counts = {d: int(c) for d, c in pairs}
        elif all(d in C.DOMAINS for d in domains):
            counts = C.mixed_counts(n, domains)
        else:
            raise SystemExit(usage)
        C.check_counts(counts)
    except ValueError as exc:
        raise SystemExit(f"--host-calib {name!r} at --num-cal {n}: {exc}") from exc
    return counts


def calibration_turns(name: str, n: int):
    """The calibration set a host_q leg quantizes on, by name (`calibration_counts`), read
    through the counted reader, which holds each domain to the rows calibration_overlap
    checked."""
    from model_axscript.shared import calibration_data as C

    return C.counted_calibration_turns(calibration_counts(name, n))


def to(sample: dict, device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in sample.items()}


# --------------------------------------------------------------------------------------
# Legs (artifact mode)
# --------------------------------------------------------------------------------------


def chip_leg(module, artifact_dir, device, image, prompt, tokens, run: bool = True):
    """Load the artifact and build the inputs every leg shares; with ``run``, also run every
    stage on the device."""
    hf_model = importlib.import_module(family_package(module) + ".hf_model")
    if hasattr(hf_model, "register_auto"):
        hf_model.register_auto()
    cls = next(
        getattr(hf_model, n)
        for n in dir(hf_model)
        if n.startswith("Ax")
        and n.endswith("ForConditionalGeneration")
        and getattr(hf_model, n) is not None
    )
    model = cls.from_artifact(str(artifact_dir), device=device)
    if hasattr(model, "fit_images"):
        image = model.fit_images([image])[0]
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
        }
    ]
    processor = model.processor
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    out = {"inputs": inputs, "image": image, "messages": messages, "processor": processor}
    if not run:
        return out

    captured = []
    vision = getattr(getattr(model, "pipeline", None), "vision", None)
    if vision is not None and hasattr(vision, "encode"):
        original = vision.encode

        def spy(*a, **k):
            result = original(*a, **k)
            captured.append(result)
            return result

        vision.encode = spy
    with torch.no_grad():
        logits = model(**inputs, logits_to_keep=1).logits[0, -1]
        gen = model.generate(**inputs, max_new_tokens=tokens, do_sample=False)
    if captured:
        out["image_embeds"] = first_tensor(captured[0]).float()
    out["prefill_logits"] = logits.float()
    out["tokens"] = gen[0, inputs["input_ids"].shape[1] :].tolist()
    return out


def hf_leg(repo_id, shared, tokens):
    """Stock transformers fp32 on the chip leg's inputs, plus the stock processor's pixels."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dev = _device()
    model = AutoModelForImageTextToText.from_pretrained(repo_id, dtype=torch.float32)
    model = model.to(dev).eval()
    stock = AutoProcessor.from_pretrained(repo_id)
    stock_inputs = stock.apply_chat_template(
        shared["messages"],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = to(dict(shared["inputs"]), dev)
    vision_kwargs = {k: v for k, v in inputs.items() if k not in _TEXT_KEYS}
    get = model.model.get_image_features
    accepted = inspect.signature(get).parameters
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values()):
        vision_kwargs = {k: v for k, v in vision_kwargs.items() if k in accepted}
    with torch.no_grad():
        embeds = first_tensor(get(**vision_kwargs)).float()
        logits = model(**inputs).logits[0, -1].float()
        gen = model.generate(**inputs, max_new_tokens=tokens, do_sample=False)
    return {
        "stock_pixel_values": stock_inputs.get("pixel_values"),
        "stock_input_ids": stock_inputs["input_ids"],
        "image_embeds": embeds,
        "prefill_logits": logits,
        "tokens": gen[0, inputs["input_ids"].shape[1] :].tolist(),
    }


def host_legs(module, image, prompt, tokens, calib, n_calib, eos):
    """host_fp, then host_q[calib] when ``calib`` is set, on the family's torch reference."""
    cfg = module.make_config("/nonexistent")
    adapter = adapter_for(module)
    dev = _device()
    model = adapter.load(cfg, dev)
    sample = to(adapter.samples(model, [image], [prompt])[0], dev)

    def run():
        with torch.no_grad():
            leg = {"image_embeds": adapter.image_embeds(model, sample)}
            logits = adapter.logits(model, sample)
            if logits is not None:
                leg["prefill_logits"] = logits
                leg["tokens"] = adapter.greedy(model, sample, tokens, eos)
        return leg

    legs = {"host_fp": run()}
    if calib:
        turns = calibration_turns(calib, n_calib)
        cal = adapter.samples(model, [t.image for t in turns], [t.question for t in turns])
        adapter.quantize(model, [to(s, dev) for s in cal], cfg)
        legs[f"host_q[{calib}]"] = run()
    return legs


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------


def report(legs: dict, tokenizer) -> dict:
    ref = legs.get("hf")
    host_q = next((v for k, v in legs.items() if k.startswith("host_q")), None)
    rows = []
    chip = legs.get("chip")
    if ref is not None and chip is not None and ref.get("stock_pixel_values") is not None:
        mine = chip["inputs"].get("pixel_values")
        rows.append(
            (
                "pixel_values",
                "chip-proc vs stock-proc",
                tuple(mine.shape),
                stats(mine.float(), ref["stock_pixel_values"].float()),
            )
        )
        same = torch.equal(chip["inputs"]["input_ids"], ref["stock_input_ids"])
        rows.append(("input_ids", "chip-proc vs stock-proc", (), {"equal": same}))
    for stage in ("image_embeds", "prefill_logits"):
        centered = stage == "prefill_logits"
        for name, leg in legs.items():
            if stage not in leg:
                continue
            r = ref.get(stage) if ref is not None and name != "hf" else None
            row = stats(leg[stage], r, centered)
            if name == "chip" and host_q is not None and stage in host_q:
                if host_q[stage].numel() == leg[stage].numel():
                    row["cos_vs_host_q"] = round(cosine(leg[stage], host_q[stage], centered), 4)
            if stage == "prefill_logits":
                row["top5"] = top5(leg[stage], tokenizer)
            rows.append((stage, name, tuple(leg[stage].shape), row))
    for name, leg in legs.items():
        if "tokens" in leg:
            row = {"text": tokenizer.decode(leg["tokens"], skip_special_tokens=True)}
            if ref is not None and name != "hf":
                a, b = leg["tokens"], ref["tokens"]
                diverge = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
                row["prefix_match"] = diverge[0] if diverge else min(len(a), len(b))
            rows.append(("greedy_tokens", name, (len(leg["tokens"]),), row))
    head = f"{'stage':15s} {'leg':26s} {'shape':18s} {'cos':>8s} {'max_abs':>10s}"
    print(f"{head} {'mean':>9s} {'std':>9s}  extra")
    for stage, leg, shape, row in rows:
        cos = f"{row['cos']:.4f}" if "cos" in row else "-"
        mx = f"{row['max_abs']:.4g}" if "max_abs" in row else "-"
        mean = f"{row['mean']:.4f}" if "mean" in row else ""
        std = f"{row['std']:.4f}" if "std" in row else ""
        extra = {k: v for k, v in row.items() if k not in ("cos", "max_abs", "mean", "std")}
        line = f"{stage:15s} {leg:26s} {str(shape):18s} {cos:>8s} {mx:>10s}"
        print(f"{line} {mean:>9s} {std:>9s}  {extra or ''}")
    return {"rows": [{"stage": s, "leg": name, "shape": list(sh), **r} for s, name, sh, r in rows]}


def host_only(module, images, pages, calibs, n_calib, prompt) -> dict:
    """Image-embedding cosine, fake-quantized against fp32, per picture and calibration set."""
    from PIL import Image

    from model_axscript.shared import calibration_data as C

    cfg = module.make_config("/nonexistent")
    adapter = adapter_for(module)
    dev = _device()
    probes = [(Path(p).stem, Image.open(p).convert("RGB")) for p in images]
    if pages:
        for i, turn in enumerate(C.document_turns(pages, _DOCVQA_VALIDATION)):
            probes.append((f"docvqa_val_page{i}", turn.image))
    table = {}
    for calib in calibs:
        model = adapter.load(cfg, dev)  # a fresh model each time: the smoothing folds once
        samples = [
            to(s, dev)
            for s in adapter.samples(model, [im for _, im in probes], [prompt] * len(probes))
        ]
        with torch.no_grad():
            fp = [adapter.image_embeds(model, s) for s in samples]
        turns = calibration_turns(calib, n_calib)
        cal = adapter.samples(model, [t.image for t in turns], [t.question for t in turns])
        adapter.quantize(model, [to(s, dev) for s in cal], cfg)
        with torch.no_grad():
            q = [adapter.image_embeds(model, s) for s in samples]
        table[calib] = {name: round(cosine(a, b), 4) for (name, _), a, b in zip(probes, q, fp)}
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    names = [name for name, _ in probes]
    print(f"{'calibration':12s} " + " ".join(f"{n[:18]:>18s}" for n in names))
    for calib, row in table.items():
        print(f"{calib:12s} " + " ".join(f"{row[n]:18.4f}" for n in names))
    return table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stage_diff", description=__doc__.splitlines()[0])
    ap.add_argument("tag", help="vlm model tag, e.g. lfm2.5-vl-450m")
    ap.add_argument("--artifact-dir", help="built artifact (the chip leg)")
    ap.add_argument("--image", nargs="+", required=True)
    ap.add_argument("--prompt", default="What is in this image?")
    ap.add_argument("--legs", default="hf,chip", help="comma list of hf, chip, host_fp, host_q")
    ap.add_argument("--device", default=None, help="Metis device, e.g. metis-0-2d-0")
    ap.add_argument("--tokens", type=int, default=16, help="greedy tokens per leg")
    ap.add_argument(
        "--host-calib",
        default="default",
        help="calibration set(s) for host_q / --host-only: default, documents, photos, or a "
        "+-joined mix of calibration_data.DOMAINS",
    )
    ap.add_argument("--num-cal", type=int, default=None, help="default: the card's own budget")
    ap.add_argument("--host-only", action="store_true", help="image-embedding cosine, no chip")
    ap.add_argument("--pages", type=int, default=0, help="--host-only: DocVQA validation pages")
    ap.add_argument("--json", default=None, help="write the result here")
    args = ap.parse_args(argv)

    from PIL import Image

    module = card(args.tag)
    n_calib = args.num_cal
    if n_calib is None:
        from model_axscript.shared.calibration_data import DEFAULT_VLM_CALIBRATION_SAMPLES

        n_calib = int(
            getattr(module, "DEFAULT_CALIBRATION_SAMPLES", DEFAULT_VLM_CALIBRATION_SAMPLES)
        )
    # Every set is checked at the budget before any model loads.
    for calib in args.host_calib.split(","):
        calibration_counts(calib, n_calib)
    if args.host_only:
        result = host_only(
            module, args.image, args.pages, args.host_calib.split(","), n_calib, args.prompt
        )
    else:
        if not args.artifact_dir:
            raise SystemExit("--artifact-dir is required unless --host-only")
        cfg = module.make_config(args.artifact_dir)
        wanted = set(args.legs.split(","))
        image = Image.open(args.image[0]).convert("RGB")
        # The artifact's processor builds the inputs every leg shares, so it loads first; the
        # device runs only when the chip leg is asked for.
        legs = {
            "chip": chip_leg(
                module,
                args.artifact_dir,
                args.device,
                image,
                args.prompt,
                args.tokens,
                run="chip" in wanted,
            )
        }
        tokenizer = legs["chip"]["processor"].tokenizer
        if "hf" in wanted:
            legs["hf"] = hf_leg(cfg.repo_id, legs["chip"], args.tokens)
        if wanted & {"host_fp", "host_q"}:
            calib = args.host_calib if "host_q" in wanted else None
            eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
            host = host_legs(module, image, args.prompt, args.tokens, calib, n_calib, eos)
            legs.update({k: v for k, v in host.items() if k != "host_fp" or "host_fp" in wanted})
        ordered = {k: legs[k] for k in ("hf", "host_fp") if k in legs}
        ordered.update({k: v for k, v in legs.items() if k not in ordered})
        result = report(ordered, tokenizer)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
