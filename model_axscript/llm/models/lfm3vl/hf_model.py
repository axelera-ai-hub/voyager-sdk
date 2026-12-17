# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""LFM3-VL on an Axelera accelerator, behind the HuggingFace image-text-to-text API.

transformers ships no LFM3-VL class, and the checkpoint's own modelling code is remote code
this tree never runs, so ``AxLfm3VlForConditionalGeneration`` is a ``PreTrainedModel`` +
``GenerationMixin`` of our own under the model type ``ax_lfm3_vl``. Generation is
``GenerationMixin.generate`` itself; this class supplies ``forward`` and
``prepare_inputs_for_generation`` and refuses what one device KV cache cannot do.

The device half of ``forward`` (prefill / decode step bookkeeping, the stage timers, the
prompt ingestion) is lfm2vl's adapter, reused as functions rather than copied: the two
families drive the same LFM-style decoder loop and differ only in how a picture arrives.

Pictures arrive the way the checkpoint's processor emits them: ``pixel_values`` is
``(n_patches, 1536)`` in 2x2 merge-block order with ``image_grid_thw`` (one ``(1, H, W)``
row per picture). The tower runs in raster order, so the host reorders them. The grid must
be the compiled one; :meth:`process` produces exactly that from any picture.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ...huggingface import drop_processor_only_keys, require_transformers_5_generation

MODEL_TYPE = "ax_lfm3_vl"
#: Load keywords that set what `generate()` defaults to, honoured as the LLM wrapper does.
_GENERATION_DEFAULTS = ("max_new_tokens", "temperature", "stop_token_ids")


class ChatProcessor:
    """``processor.apply_chat_template(chat, tokenize=True, return_dict=True)`` for LFM3-VL.

    The pictures ride in the chat's image parts (``{"type": "image", "image": <picture>}``), as
    a HuggingFace processor takes them, and come back as the model's ``process`` inputs. Any
    other call is the tokenizer's.
    """

    def __init__(self, model):
        self._model = model

    def apply_chat_template(self, conversation, *, tokenize=False, return_dict=False, **kwargs):
        if not (tokenize and return_dict):
            return self._model.tokenizer.apply_chat_template(
                conversation, tokenize=tokenize, return_dict=return_dict, **kwargs
            )
        images = [
            part["image"]
            for message in conversation
            if isinstance(message.get("content"), list)
            for part in message["content"]
            if part.get("type") == "image" and "image" in part
        ]
        return_tensors = kwargs.pop("return_tensors", "pt")
        if not kwargs.pop("add_generation_prompt", True):
            raise ValueError(
                "add_generation_prompt=False is not supported: `process` always adds the "
                "assistant header"
            )
        return self._model.process(
            conversation, images or None, return_tensors=return_tensors, **kwargs
        )

    def __getattr__(self, name):
        return getattr(self._model.tokenizer, name)


def _merge_order(vision) -> np.ndarray:
    """Raster row of each merge-block-ordered patch (lfm2vl's ``merge_permutation``)."""
    from ..lfm2vl.lfm2vl import merge_permutation

    return merge_permutation(vision.grid_h, vision.grid_w, vision.spatial_merge_size).numpy()


def to_raster(patches: np.ndarray, vision) -> np.ndarray:
    """One picture's merge-block-ordered patch rows (the processor's order) -> raster order."""
    out = np.empty_like(patches)
    out[_merge_order(vision)] = patches
    return out


def to_merge_blocks(patches: np.ndarray, vision) -> np.ndarray:
    """The inverse of :func:`to_raster`: the order the checkpoint's processor emits."""
    return patches[_merge_order(vision)]


def _build_model_cls():  # noqa: C901
    """Define the shim against transformers (imported lazily)."""
    from transformers import (
        AutoConfig,
        AutoModelForImageTextToText,
        GenerationConfig as HFGenerationConfig,
        GenerationMixin,
        PretrainedConfig,
        PreTrainedModel,
    )
    from transformers.feature_extraction_utils import BatchFeature

    from ..lfm2vl import hf_model as lfm2vl_hf

    # The decoder-loop half of lfm2vl's adapter: plain functions over `self`, so they bind to
    # this class unchanged. Its `generate` is not among them (it calls a zero-argument
    # `super()` bound to its own class).
    lfm2vl_cls = lfm2vl_hf.AxLfm2VlForConditionalGeneration
    if lfm2vl_cls is None:
        raise ImportError("the lfm2vl adapter needs transformers")

    class AxLfm3VlConfig(PretrainedConfig):
        """LFM3-VL's config under a model type of ours, so an artifact routes here.

        ``text`` / ``vision`` are the model tree's own config dicts (the quantized
        bundle's), named so transformers does not take them for sub-config objects, with the
        decoder's causal-LM fields lifted to the top level where ``GenerationMixin`` reads
        them.
        """

        model_type = MODEL_TYPE

        def __init__(self, text=None, vision=None, image_token_id=125030, **kw):
            self.text = dict(text or {})
            self.vision = dict(vision or {})
            self.image_token_id = image_token_id
            for name in ("vocab_size", "hidden_size", "num_hidden_layers"):
                kw.setdefault(name, self.text.get(name))
            super().__init__(**kw)

    class AxLfm3VlForConditionalGeneration(PreTrainedModel, GenerationMixin):
        """LFM3-VL backed by a compiled Axelera artifact pair (vision + decoder)."""

        config_class = AxLfm3VlConfig
        main_input_name = "input_ids"

        def __init__(self, config):
            super().__init__(config)
            # One parameter so .device / .dtype resolve; the compute is off the torch graph.
            self._marker = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
            self._pipeline = None
            self._position = 0
            self._layout = lfm2vl_hf.BatchLayout.from_prompts([[0]], 1)
            self.stats = lfm2vl_hf.RunStats()
            self.history: list = []

        # ----- construction -----------------------------------------------------------

        @classmethod
        def from_artifact(
            cls,
            artifact_dir,
            repo_id: str | None = None,
            *,
            generation=None,
            device=None,
            allow_batched=False,
        ):
            """Load a built artifact directory (vision/ + text/ + quantized_model/).

            ``allow_batched`` is for a caller that drives a batch (`vlm_batch`): every other
            load drives one request, so a batched decoder is refused before anything loads.
            """
            if not allow_batched:
                from model_axscript.shared.artifact_contract import refuse_batched_artifact

                refuse_batched_artifact(artifact_dir)
            import json

            from ..lfm2vl.pipeline import open_artifact
            from .pipeline import Lfm3VlPipeline

            artifacts, repo_id = open_artifact(artifact_dir, repo_id)
            manifest = json.loads(
                (Path(artifacts["bundle"]) / "quantized_model.json").read_text()
            )["config"]
            model = cls(
                AxLfm3VlConfig(
                    text=manifest["text"],
                    vision=manifest["vision"],
                    image_token_id=manifest["image_token_id"],
                )
            )
            if (Path(artifact_dir) / "generation_config.json").exists():
                model.generation_config = HFGenerationConfig.from_pretrained(artifact_dir)
            model.config.name_or_path = repo_id
            started = perf_counter()
            model._pipeline = Lfm3VlPipeline(
                artifacts, repo_id, generation=generation, device=device
            )
            model._load_s = perf_counter() - started
            model.eval()
            return model

        @classmethod
        def from_pretrained(cls, path, *args, **kwargs):
            """``from_pretrained`` on a directory that is an artifact, not a checkpoint."""
            if not (Path(path) / "text" / "pipeline.json").exists():
                raise ValueError(
                    f"{path} is not a compiled LFM3-VL artifact (no text/pipeline.json); "
                    "build one with model_axscript.llm.models.lfm3vl.pipeline.build_artifacts"
                )
            from ...huggingface import _apply_generation_defaults

            kept = {k: kwargs[k] for k in ("repo_id", "generation", "device") if k in kwargs}
            defaults = {k: kwargs[k] for k in _GENERATION_DEFAULTS if k in kwargs}
            model = cls.from_artifact(path, *args, **kept)
            _apply_generation_defaults(model.generation_config, **defaults)
            return model

        load_compiled = from_pretrained

        @property
        def pipeline(self):
            if self._pipeline is None:
                raise RuntimeError("construct via AxLfm3VlForConditionalGeneration.from_artifact")
            return self._pipeline

        @property
        def processor(self):
            """A processor-shaped door: ``apply_chat_template`` on a chat whose image parts
            carry the picture goes through :meth:`process`; everything else (decode, the
            special tokens) is the tokenizer's. The checkpoint's image processor is remote
            code, so this stands in for it."""
            return ChatProcessor(self)

        @property
        def tokenizer(self):
            return self.pipeline.tokenizer

        @property
        def num_cores(self) -> int:
            return self.pipeline.num_cores

        @property
        def context_len(self) -> int:
            return self.pipeline.context_len

        @property
        def load_s(self) -> float:
            return getattr(self, "_load_s", float("nan"))

        @property
        def image_shape(self) -> tuple[int, int]:
            return self.pipeline.config.vision.image_shape

        def release(self) -> None:
            """Give back both towers' sub-devices (the eval driver duck-types on this).
            Idempotent."""
            pipeline, self._pipeline = self._pipeline, None
            if pipeline is not None:
                pipeline.release()

        def can_generate(self) -> bool:
            return True

        get_input_embeddings = lfm2vl_cls.get_input_embeddings
        set_input_embeddings = lfm2vl_cls.set_input_embeddings

        def save_pretrained(self, *args, **kwargs):
            """Refused: the weights are the compiled artifact; copy the directory instead."""
            raise NotImplementedError(
                "this model's weights are the compiled artifact, not torch parameters: "
                "copy the artifact directory, or rebuild with "
                "model_axscript.llm.models.lfm3vl.pipeline.build_artifacts"
            )

        # ----- inputs -----------------------------------------------------------------

        def fit_images(self, images):
            """Stretch picture(s) to the compiled geometry: the explicit opt-in for a picture
            the checkpoint's processor would size to another grid (which is refused)."""
            from .lfm3vl import fit_image
            from .pipeline import load_image

            vision = self.pipeline.config.vision
            single = not isinstance(images, (list, tuple))
            fitted = [fit_image(load_image(i), vision) for i in ([images] if single else images)]
            return fitted[0] if single else fitted

        def process(
            self, messages, images=None, *, split=None, fit=False, return_tensors="pt", **template
        ):
            """A conversation + its pictures as the inputs ``generate`` takes.

            The checkpoint processor's format at the compiled grid: ``input_ids``,
            ``pixel_values`` in merge-block order and ``image_grid_thw``. A picture that
            processor would size to another grid is refused unless ``fit`` stretches it.
            ``split`` is accepted for the family seam and must be falsy: this tower does not
            tile. ``template`` keywords (``enable_thinking``) reach the chat template.
            """
            from .pipeline import render

            if split:
                raise NotImplementedError("LFM3-VL is compiled for one grid and does not tile")
            pipeline = self.pipeline
            vision = pipeline.config.vision
            if images is not None and not isinstance(images, (list, tuple)):
                images = [images]
            inputs = render(
                pipeline.tokenizer,
                pipeline.config,
                messages,
                list(images or ()),
                fit=fit,
                **template,
            )
            data = {"input_ids": np.asarray(inputs.input_ids)[None]}
            if inputs.patches is not None:
                n = vision.num_patches
                pictures = inputs.patches.reshape(-1, n, vision.patch_dim)
                data["pixel_values"] = np.concatenate(
                    [to_merge_blocks(p, vision) for p in pictures]
                )
                data["image_grid_thw"] = np.asarray(
                    [[1, vision.grid_h, vision.grid_w]] * len(pictures)
                )
            return BatchFeature(data=data, tensor_type=return_tensors)

        def _vision_inputs(self, row_ids, pixel_values, image_grid_thw, _mask=None):
            """Processor-format pictures -> raster patches for the tower (one row per picture)."""
            from .pipeline import VisionInputs

            ids = np.asarray(row_ids, dtype=np.int64).reshape(-1)
            if pixel_values is None:
                return VisionInputs(ids, None)
            vision = self.pipeline.config.vision
            if image_grid_thw is None:
                raise ValueError("pixel_values were passed without image_grid_thw")
            grids = np.asarray(image_grid_thw).reshape(-1, 3)
            compiled = [1, vision.grid_h, vision.grid_w]
            for grid in grids:
                if list(map(int, grid)) != compiled:
                    raise ValueError(
                        f"a picture with patch grid {list(map(int, grid))} reached a tower "
                        f"compiled for {compiled}; resize it to {vision.image_shape} pixels "
                        "first, or build its inputs with `process`"
                    )
            values = np.asarray(pixel_values, dtype=np.float32).reshape(
                len(grids), vision.num_patches, vision.patch_dim
            )
            patches = np.concatenate([to_raster(p, vision) for p in values])
            return VisionInputs(ids, patches)

        # ----- forward / generate -----------------------------------------------------

        def forward(
            self,
            input_ids=None,
            pixel_values=None,
            image_grid_thw=None,
            attention_mask=None,
            axelera_prefill=None,
            logits_to_keep=0,
            labels=None,
            **kwargs,
        ):
            """Logits for ``input_ids``: lfm2vl's device step, with this family's pictures.

            Its ``spatial_shapes`` slot carries ``image_grid_thw`` to :meth:`_vision_inputs`.
            """
            return lfm2vl_cls.forward(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                spatial_shapes=image_grid_thw,
                pixel_attention_mask=None,
                attention_mask=attention_mask,
                axelera_prefill=axelera_prefill,
                logits_to_keep=logits_to_keep,
                labels=labels,
                **kwargs,
            )

        _ingest_prompt = lfm2vl_cls._ingest_prompt

        def _check_room(self, length: int) -> None:
            if length > self.context_len:
                raise ValueError(
                    f"{length} tokens against the artifact's {self.context_len}-token "
                    "context: pass fewer pictures, shorten the prompt, lower max_new_tokens, "
                    "or build the artifact with a larger context_len"
                )

        def prepare_inputs_for_generation(
            self,
            input_ids,
            next_sequence_length=None,
            past_key_values=None,
            attention_mask=None,
            is_first_iteration=None,
            pixel_values=None,
            image_grid_thw=None,
            **kwargs,
        ):
            """The NEW tokens only: the device holds the cache. Pictures ride on the prompt."""
            require_transformers_5_generation(kwargs)
            prefill = bool(is_first_iteration)
            inputs = {
                "input_ids": input_ids if prefill else input_ids[:, -1:],
                "axelera_prefill": prefill,
                "logits_to_keep": 1,
            }
            if prefill:
                inputs.update(
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                )
            return inputs

        @torch.no_grad()
        def generate(self, *args, **kwargs):
            """``GenerationMixin.generate``, refusing what one device cache cannot do."""
            config = kwargs.get("generation_config") or self.generation_config
            for flag in ("num_beams", "num_return_sequences"):
                asked = int(kwargs.get(flag, getattr(config, flag, 1)) or 1)
                if asked > 1:
                    raise NotImplementedError(
                        f"{flag}={asked} needs several KV caches; the device has one, and "
                        "it cannot be reordered or duplicated"
                    )
            lookup, early_exit = (
                kwargs.get(key, getattr(config, key, None))
                for key in ("prompt_lookup_num_tokens", "assistant_early_exit")
            )
            if kwargs.get("assistant_model") is not None or lookup or early_exit is not None:
                raise NotImplementedError(
                    "assisted and speculative decoding need a cache that can be rolled back; "
                    "this one cannot"
                )
            if kwargs.get("penalty_alpha", getattr(config, "penalty_alpha", None)):
                raise NotImplementedError(
                    "contrastive search needs the hidden states of every candidate and a cache "
                    "that can be reordered; this device gives neither"
                )
            drop_processor_only_keys(kwargs)
            started, previous = perf_counter(), self.stats
            try:
                return super().generate(*args, **kwargs)
            finally:
                self.pipeline.impl.set_prompt(None)
                self._position = 0
                if self.stats is not previous:
                    self.stats.wall_s = perf_counter() - started
                    if self.stats.generated_tokens:
                        self.history.append(self.stats)

    AutoConfig.register(MODEL_TYPE, AxLfm3VlConfig, exist_ok=True)
    AutoModelForImageTextToText.register(
        AxLfm3VlConfig, AxLfm3VlForConditionalGeneration, exist_ok=True
    )
    return AxLfm3VlConfig, AxLfm3VlForConditionalGeneration


def artifact_config(config, repo_id: str):
    """The ``ax_lfm3_vl`` config a built artifact carries, from the model tree's config."""
    from dataclasses import asdict

    register_auto()
    data = asdict(config)
    out = AxLfm3VlConfig(
        text=data["text"], vision=data["vision"], image_token_id=data["image_token_id"]
    )
    out.name_or_path = repo_id  # provenance: what it was built from
    return out


try:
    AxLfm3VlConfig, AxLfm3VlForConditionalGeneration = _build_model_cls()
except ImportError:  # transformers absent: the rest of the suite still imports
    AxLfm3VlConfig = AxLfm3VlForConditionalGeneration = None


def register_auto() -> None:
    """Teach the transformers Auto classes the ``ax_lfm3_vl`` model type (idempotent)."""
    global AxLfm3VlConfig, AxLfm3VlForConditionalGeneration

    if AxLfm3VlForConditionalGeneration is None:
        AxLfm3VlConfig, AxLfm3VlForConditionalGeneration = _build_model_cls()
