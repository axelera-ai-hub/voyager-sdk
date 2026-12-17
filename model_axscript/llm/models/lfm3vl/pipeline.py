# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""LFM3-VL host pipeline: prompt rendering, calibration, the two-tower build, the runtime.

The checkpoint's own processor is remote code, which this tree never runs, so its work at
a fixed grid is done here in numpy (``lfm3vl.preprocess``) and the prompt is the tokenizer's
chat template with each ``<|image|>`` expanded to the picture's image-token count.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ....shared import build_timing
from ..lfm2vl.helpers import DEFAULT_GENERATION, supported_generation
from ....shared.calibration_data import (
    DEFAULT_VLM_CALIBRATION_SAMPLES,
    CalibrationSet,
    source_of,
    vlm_calibration_turns,
)
from ..lfm2vl.pipeline import (
    Lfm2VlPipeline,
    VisionInputs,
    build_prompt,
    load_image,
)
from ..lfm2vl.text_impl import Lfm2VlPrompt

logger = logging.getLogger(__name__)

IMAGE_TOKEN = "<|image|>"


def render(
    tokenizer, config, messages: list[dict], images=(), *, fit: bool = False, **template
) -> VisionInputs:
    """Chat-template a conversation and expand every image placeholder to its token count.

    ``fit`` stretches each picture to the compiled grid; without it a picture the
    checkpoint's processor would size to another grid is refused (see ``lfm3vl.preprocess``).
    ``template`` keywords (``enable_thinking``) reach the chat template.
    """
    from .lfm3vl import preprocess

    text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, **template
    )
    if text.count(IMAGE_TOKEN) != len(images):
        raise ValueError(f"{text.count(IMAGE_TOKEN)} image placeholders for {len(images)} images")
    text = text.replace(IMAGE_TOKEN, IMAGE_TOKEN * config.vision.num_merged)
    ids = np.asarray(tokenizer(text, add_special_tokens=False)["input_ids"], dtype=np.int64)
    patches = (
        np.concatenate([preprocess(load_image(i), config.vision, fit=fit) for i in images])
        if images
        else None
    )
    return VisionInputs(ids, patches)


def fit_image(config, image):
    """Stretch a picture (a path, PIL image or array) to the compiled geometry, as RGB.

    The family hook a vision eval fits both of its legs with; ``config`` needs only ``vision``.
    """
    from .lfm3vl import fit_image as stretch

    return stretch(load_image(image), config.vision)


def user_turn(prompt: str, n_images: int = 1) -> list[dict]:
    """One user message: the pictures, then the text."""
    content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": prompt}]
    return [{"role": "user", "content": content}]


def multimodal_calibration(
    tokenizer, config, *, num_samples: int = DEFAULT_VLM_CALIBRATION_SAMPLES
) -> list[dict]:
    """Joint calibration samples: (picture, question) pairs drawn from every calibration domain
    (`shared.calibration_data.vlm_calibration_turns`), labelled with the corpora read."""
    import torch

    turns = vlm_calibration_turns(num_samples)
    samples = []
    for turn in turns:
        # Calibration fits every picture to the grid, as inference with `fit` does.
        item = render(tokenizer, config, user_turn(turn.question), [turn.image], fit=True)
        samples.append(
            {
                "input_ids": torch.as_tensor(item.input_ids)[None],
                "patches": torch.as_tensor(item.patches),
            }
        )
    return CalibrationSet(samples, turns.source)


#: Text samples a build calibrates on beside the picture turns (see `text_calibration`).
DEFAULT_TEXT_SAMPLES = 256


def text_calibration(tokenizer, num_samples: int = DEFAULT_TEXT_SAMPLES) -> list:
    """Text-only samples from the LLM calibration mix, to calibrate beside the picture turns.

    A picture turn is mostly image rows and a short question, so it never shows the decoder
    the activation outliers of plain text, and min/max scales fitted on it alone clip them.
    The mix is the one the text LFM3 calibrates on (`GenerationConfig.calib_sources`): corpus
    windows of `calib_window` tokens and single chat turns.
    """
    from ...calibration import build_calibration, distribute_budget
    from ...generate import GenerationConfig

    config = GenerationConfig()
    sources = distribute_budget(num_samples, config.calib_sources)
    # `build_calibration` skips a source it cannot load; the label would then claim text the
    # build never saw. One source at a time, because a source can also come back short on
    # purpose (capped at its dataset size, short chat turns dropped), which is not a failure.
    samples = []
    for name, count in sources:
        got = build_calibration([(name, count)], tokenizer, config.calib_window)
        if not got:
            raise RuntimeError(
                f"text calibration source {name!r} gave no samples; check the dataset cache "
                f"or hub access"
            )
        samples += got
    return samples


def default_calibration(
    tokenizer,
    config,
    *,
    num_samples: int = DEFAULT_VLM_CALIBRATION_SAMPLES,
    num_text_samples: int = DEFAULT_TEXT_SAMPLES,
) -> tuple[list, str]:
    """The joint calibration a build uses when given none, and the label metadata.json records.

    ``num_samples`` picture turns (every calibration domain) set the vision tower's scales
    and the decoder's on image rows; ``num_text_samples`` text samples (`text_calibration`)
    set the decoder's on plain text.
    """
    from ...generate import GenerationConfig

    samples = multimodal_calibration(tokenizer, config, num_samples=num_samples)
    label = samples.source
    if num_text_samples:
        samples += text_calibration(tokenizer, num_text_samples)
        names = ", ".join(name for name, _ in GenerationConfig().calib_sources)
        label += f"; text: {names}"
    return samples, label


def calibration_for(
    calibration,
    tokenizer,
    config,
    *,
    num_samples: int,
    num_text_samples: int,
    calibration_source: str | None = None,
) -> tuple[list, str | None]:
    """The set a build calibrates on, and its label.

    A caller's own ``calibration`` is used as given, under the label a `CalibrationSet`
    carries or else the ``calibration_source`` the caller names (None when it names none:
    only the caller knows what it holds). Otherwise `default_calibration`, which names itself.
    """
    if calibration is not None:
        return calibration, source_of(calibration, calibration_source)
    return default_calibration(
        tokenizer, config, num_samples=num_samples, num_text_samples=num_text_samples
    )


def build_artifacts(
    repo_id: str,
    out_dir,
    *,
    num_samples: int = DEFAULT_VLM_CALIBRATION_SAMPLES,
    num_text_samples: int = DEFAULT_TEXT_SAMPLES,
    image_size=512,
    fit_mode: str = "stretch",
    context_len: int = 2048,
    target: str = "device",
    num_cores: int = 1,
    generation: str = DEFAULT_GENERATION,
    smooth_alpha: float | None = None,
    qk_alpha: float | None = None,
    calib_method: str | None = None,
    percentile: float | None = None,
    device: str = "cpu",
    calibration=None,
    calibration_source: str | None = None,
    implementation: str = "lfm3vl-metis-opt",
    phases: tuple[str, ...] = ("prefill", "decode"),
    chunk_len: int | None = None,
    prefill_widths: tuple[int, ...] = (),
    target_control_ir: bool = False,
    prefill_batch_size: int = 1,
    decode_batch_size: int = 1,
) -> dict:
    """Quantize both towers once, then compile them into ``out_dir``.

    Without a caller's ``calibration`` the towers calibrate on `default_calibration`.
    ``calib_method``, ``percentile``, ``smooth_alpha`` and ``qk_alpha`` override the family's
    declared quantization; None takes `lfm3vl.QUANT_RECIPE` (min/max observers, SmoothQuant
    0.8, QK smoothing 0.5).
    ``prefill_batch_size`` / ``decode_batch_size`` are the decoder's batch (the vision tower
    has none), as ``GenerationConfig`` spells them; both 1 is the batch-1 artifact.

    Returns ``{"vision": dir, "text": dir, "bundle": dir}``, plus ``"calibration_source"``:
    the corpora the default set was read from, or the ``calibration_source`` a caller names
    for its own set.
    """
    from ...calibration import calibration_device, to_device
    from ...generate import GenerationConfig, build_quantized_model, load_tokenizer
    from ...implementation import get_implementation
    from ...vlm_quant import calibrate_and_quantize, resolve
    from .lfm3vl import QUANT_RECIPE, Lfm3VlForConditionalGeneration
    from .vision_impl import build_vision_graph

    if fit_mode != "stretch":
        raise ValueError(f"fit_mode must be 'stretch' for LFM3-VL, not {fit_mode!r}")
    out_dir = Path(out_dir)
    calib_device = calibration_device(device)
    model = Lfm3VlForConditionalGeneration.from_pretrained(
        repo_id, image_size=image_size, device=calib_device, quantize_attention=True
    )
    tokenizer = load_tokenizer(repo_id)
    calibration, source = calibration_for(
        calibration,
        tokenizer,
        model.config,
        num_samples=num_samples,
        num_text_samples=num_text_samples,
        calibration_source=calibration_source,
    )
    calibration = [to_device(sample, calib_device) for sample in calibration]
    logger.info("calibrating %s on %d samples (%s)", repo_id, len(calibration), calib_device)
    # The family's quantization is declared in `lfm3vl.QUANT_RECIPE`; the step is shared.
    calibrate_and_quantize(
        model,
        calibration,
        resolve(
            QUANT_RECIPE,
            calib_method=calib_method,
            percentile=percentile,
            smooth_alpha=smooth_alpha,
            qk_alpha=qk_alpha,
        ),
    )
    model.to("cpu")

    bundle = build_quantized_model("lfm3vl", model)
    bundle.save(out_dir / "quantized_model")
    with build_timing.compiling():
        text_dir = get_implementation(implementation).compile(
            bundle,
            GenerationConfig(
                implementation=implementation,
                repo_id=repo_id,
                artifact_dir=out_dir / "text",
                context_len=context_len,
                chunk_len=chunk_len,
                prefill_widths=tuple(prefill_widths),
                phases=phases,
                prefill_batch_size=prefill_batch_size,
                decode_batch_size=decode_batch_size,
                num_cores=num_cores,
                generation=supported_generation(generation),
                target=target,
                device="cpu",
                target_control_ir=target_control_ir,
            ),
        )
        from axelera.compiler.alto.compiler.config import Target

        vision_dir, _ = build_vision_graph(
            model.visual,
            bundle,
            out_dir / "vision",
            target=Target.DEVICE if target == "device" else Target.AICORE_SIM,
            cores=num_cores,
            generation=generation,
            target_control_ir=target_control_ir,
        )
    # The tokenizer, chat template and an `ax_lfm3_vl` config beside the towers, so the
    # directory loads through AutoModelForImageTextToText with no hub.
    save_hf_metadata(out_dir, repo_id, model.config)
    built = {
        "vision": Path(vision_dir),
        "text": Path(text_dir),
        "bundle": out_dir / "quantized_model",
    }
    if source is not None:
        built["calibration_source"] = source
    return built


def save_hf_metadata(out_dir, repo_id: str, config) -> None:
    """Write the HuggingFace files into a built artifact: an ``ax_lfm3_vl`` config, the
    tokenizer (chat template included) and the checkpoint's generation defaults."""
    from transformers import GenerationConfig as HFGenerationConfig

    from ...checkpoint import has_file, repo_file
    from ...generate import load_tokenizer
    from .hf_model import artifact_config

    out_dir = Path(out_dir)
    load_tokenizer(repo_id).save_pretrained(out_dir)
    artifact_config(config, repo_id).save_pretrained(out_dir)
    if has_file(repo_id, "generation_config.json"):
        # From the resolved file: an adapter's generation defaults may be its base's.
        source = Path(repo_file(repo_id, "generation_config.json")).parent
        HFGenerationConfig.from_pretrained(source).save_pretrained(out_dir)
    else:  # a checkpoint that never generates (d1) ships no generation defaults
        logger.info("[axscript] %s ships no generation_config", repo_id)


class Lfm3VlPipeline(Lfm2VlPipeline):
    """A loaded LFM3-VL: lfm2vl's two-tower pipeline with this family's three pieces.

    The load (generation check, shared connection, out-of-memory message) and the decode
    driving are lfm2vl's. LFM3-VL has no image processor in this tree (the checkpoint's is
    remote code), so its "processor" is the tokenizer and pictures are rendered here.
    """

    def _load_processor(self, source):
        from ...generate import load_tokenizer

        return load_tokenizer(source)

    def _vision_device_cls(self):
        from .vision_impl import Lfm3VlVisionDevice

        return Lfm3VlVisionDevice

    def _config_cls(self):
        from .lfm3vl import Lfm3VlConfig

        return Lfm3VlConfig

    def release(self) -> None:
        """Give back the sub-devices both towers hold. The vision runtime shares the
        decoder's connection, so it closes first (closing the owner tears the context down)."""
        try:
            self.vision.runtime.close()
        finally:
            self.text_runtime.close()

    def encode_images(self, images, *, split=None, fit: bool = False) -> np.ndarray:
        inputs = render(
            self.tokenizer, self.config, user_turn("", len(images)), list(images), fit=fit
        )
        return self.vision.encode(inputs.patches)

    def prepare(self, messages: list[dict], images=None, *, split=None, vision=None, fit=False):
        inputs = render(self.tokenizer, self.config, messages, list(images or ()), fit=fit)
        return self.prepare_inputs(inputs, vision)

    def prepare_inputs(self, inputs: VisionInputs, vision=None) -> Lfm2VlPrompt:
        """Rendered inputs -> decoder prompt: encode the pictures (raster patches).

        A prompt that carries image tokens with no picture is refused: decoding it would
        answer from the placeholders' plain token embeddings, without the image.
        """
        if vision is None and inputs.patches is not None:
            vision = self.vision.encode(inputs.patches)
        if vision is None and np.any(np.asarray(inputs.input_ids) == self.config.image_token_id):
            raise ValueError(
                "the prompt carries image tokens but no picture; pass the picture "
                "(pixel_values) with it, or drop the image from the conversation"
            )
        return build_prompt(self.config, inputs, vision)
