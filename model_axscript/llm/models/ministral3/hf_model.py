# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Ministral 3 on Metis behind the HuggingFace image-text-to-text API.

``AxMinistral3ForConditionalGeneration`` subclasses
``transformers.Mistral3ForConditionalGeneration`` with its weights in a compiled artifact:
the vision tower and the decoder run on the device, the host does the embedding splice, the
rotary tables and the lm_head. Everything above the model is stock transformers::

    >>> from transformers import AutoModelForImageTextToText, AutoProcessor
    >>> from model_axscript.llm.models.ministral3.hf_model import register_auto
    >>> register_auto()   # teaches the Auto classes our model type; see its docstring
    >>> model = AutoModelForImageTextToText.from_pretrained("build/ministral-3-3b-instruct-2512")
    >>> processor = AutoProcessor.from_pretrained("build/ministral-3-3b-instruct-2512")
    >>> image = model.fit_images(image)          # the compiled geometry
    >>> messages = [{"role": "user", "content": [
    ...     {"type": "image", "image": image}, {"type": "text", "text": "Describe it."}]}]
    >>> inputs = processor.apply_chat_template(messages, tokenize=True,
    ...     add_generation_prompt=True, return_dict=True, return_tensors="pt")
    >>> ids = model.generate(**inputs.to(model.device), max_new_tokens=64)
    >>> processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

The artifact directory is a HuggingFace model directory (config, processor, generation
defaults), so the Auto classes load it with no network. Its model type is ``ax_ministral3``,
so ordinary Mistral 3 checkpoints still go to stock transformers.

``fit_images`` is the one Axelera-specific line: the vision tower is compiled for ONE patch
grid, which Pixtral's aspect-preserving resize cannot produce. Skip it and the geometry
check raises, naming the size to use.

Generation is ``GenerationMixin.generate`` itself; this class implements ``forward`` and
``prepare_inputs_for_generation``. The device's KV cache cannot be inspected, reordered or
duplicated, so ``past_key_values`` is None and beam search, num_return_sequences > 1 and
batches > 1 raise. ``forward`` with ``logits_to_keep=0`` computes every position.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ...host_inputs import BatchLayout
from ...huggingface import (
    context_refusal,
    drop_processor_only_keys,
    require_transformers_5_generation,
    row_ids,
)
from ...shared.run_stats import RunStats as _SharedRunStats
from ...shared.run_stats import session_rows  # noqa: F401  # the run CLI reads it here
from .pipeline import Ministral3Pipeline, VisionInputs, check_image_sizes, fit_image, open_artifact

logger = logging.getLogger(__name__)


@dataclass
class RunStats(_SharedRunStats):
    """``shared.run_stats.RunStats``, counting the pictures the tower was shown."""

    images: int = 0

    def vision_rows(self) -> list[tuple[str, str, str]]:
        per_picture = self.vision_tokens / self.images if self.images else 0.0
        return [
            ("vision", "pictures", f"{self.images}"),
            ("vision", "dispatches", f"{self.vision_dispatches}"),
            ("vision", "tokens produced", f"{self.vision_tokens}"),
            ("vision", "tokens per picture", f"{per_picture:.0f}"),
            *self.vision_timing_rows(),
        ]


def _build_model_cls():  # noqa: C901
    """Define the shim against transformers (imported lazily)."""
    from transformers import (
        AutoConfig,
        AutoModelForImageTextToText,
        AutoProcessor,
        GenerationConfig as HFGenerationConfig,
        PreTrainedModel,
    )
    from transformers.modeling_outputs import CausalLMOutputWithPast
    from transformers.models.mistral3.configuration_mistral3 import Mistral3Config
    from transformers.models.mistral3.modeling_mistral3 import Mistral3ForConditionalGeneration
    from transformers.models.pixtral.processing_pixtral import PixtralProcessor

    class AxMinistral3Config(Mistral3Config):
        """Mistral 3's own config under a model type of ours.

        Only the name differs, so the Auto classes route an artifact directory here without
        hijacking ordinary ``mistral3`` loads.
        """

        model_type = "ax_ministral3"

    class AxMinistral3ForConditionalGeneration(Mistral3ForConditionalGeneration):
        """Ministral 3 backed by a compiled Axelera artifact pair (vision + decoder)."""

        config_class = AxMinistral3Config

        def __init__(self, config):
            # Not Mistral3ForConditionalGeneration.__init__, which allocates the torch weights;
            # the weights are in the artifact.
            PreTrainedModel.__init__(self, config)
            # One parameter so .device / .dtype resolve; the compute is off the torch graph.
            self._marker = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
            self._pipeline = None
            #: the device's KV write position, the only decode state the host tracks.
            self._position = 0
            #: the prefilled prompt's batch layout, reused by the decode steps: one
            #: unpadded lane, so slot == position.
            self._layout = BatchLayout.from_prompts([[0]], 1)
            #: what the last (or running) generation cost; see RunStats.
            self.stats = RunStats()
            #: every finished generation, for the session averages (session_rows).
            self.history: list[RunStats] = []

        # ----- construction -----------------------------------------------------------

        @classmethod
        def from_artifact(
            cls,
            artifact_dir,
            repo_id: str | None = None,
            *,
            generation: str | None = None,
            device=None,
            allow_batched: bool = False,
        ):
            """Load a built artifact directory (vision/ + text/ + quantized_model/).

            Config, processor and generation defaults come from the artifact; ``repo_id``
            overrides them. ``generation`` must match the artifact's record when given; the
            core count is read off the artifact. ``device`` names the Metis part
            (``--device``), defaulting to the first.

            ``allow_batched`` is for a caller that drives a batch (`vlm_batch`): every other
            load drives one request, so a batched decoder is refused before anything loads.
            """
            if not allow_batched:
                from model_axscript.shared.artifact_contract import refuse_batched_artifact

                refuse_batched_artifact(artifact_dir)
            from .pipeline import hf_metadata_dir

            artifacts, repo_id = open_artifact(artifact_dir, repo_id)
            source = str(hf_metadata_dir(artifact_dir) or repo_id)
            model = cls(as_ax_config(AutoConfig.from_pretrained(source)))
            model.generation_config = HFGenerationConfig.from_pretrained(source)
            # The checkpoint it was built from, not the artifact directory.
            model.config.name_or_path = repo_id
            model._repo_id = repo_id
            # Timed: the upload of both towers' weights.
            started = perf_counter()
            model._pipeline = Ministral3Pipeline(
                artifacts, repo_id, generation=generation, device=device
            )
            model._load_s = perf_counter() - started
            model.eval()
            return model

        # `from_pretrained` on an artifact directory, routed to `from_artifact`.
        @classmethod
        def from_pretrained(cls, path, *args, **kwargs):
            if not (Path(path) / "text" / "pipeline.json").exists():
                raise ValueError(
                    f"{path} is not a compiled Ministral 3 artifact (no text/pipeline.json). "
                    "Build one with model_axscript.llm.models.ministral3.pipeline.build_artifacts, or use "
                    "transformers.Mistral3ForConditionalGeneration for a plain HF checkpoint."
                )
            # Keep only what `from_artifact` takes (an allow list): the Auto factory passes
            # hub kwargs and keywords of its own that the artifact makes redundant.
            kept = {k: kwargs[k] for k in ("repo_id", "generation", "device") if k in kwargs}
            return cls.from_artifact(path, *args, **kept)

        #: What the other Axelera model wrappers call it; ``from_pretrained`` is the HF
        #: spelling of the same load.
        load_compiled = from_pretrained

        @property
        def pipeline(self) -> Ministral3Pipeline:
            if self._pipeline is None:
                raise RuntimeError(
                    "construct via AxMinistral3ForConditionalGeneration.from_artifact"
                )
            return self._pipeline

        @property
        def processor(self):
            """The model's own processor: chat template, tokenizer, image processor."""
            return self.pipeline.processor

        @property
        def tokenizer(self):
            return self.pipeline.tokenizer

        @property
        def num_cores(self) -> int:
            """AI cores the artifact places work on (and sub-devices it claims)."""
            return self.pipeline.num_cores

        @property
        def context_len(self) -> int:
            """The compiled KV-cache capacity: prompt + answer must fit in it."""
            return self.pipeline.context_len

        @property
        def load_s(self) -> float:
            """Seconds the artifact took to load onto the device, or nan if not measured."""
            return getattr(self, "_load_s", float("nan"))

        def can_generate(self) -> bool:
            return True

        def get_input_embeddings(self):
            """None: the embedding table is in the artifact, not in torch.

            ``PreTrainedModel``'s version reaches for a submodule this class never allocates.
            """
            return None

        def set_input_embeddings(self, value):
            raise NotImplementedError(
                "the embedding table lives in the compiled artifact; change it in the "
                "checkpoint and rebuild"
            )

        def save_pretrained(self, *args, **kwargs):
            """Refused: there are no torch weights here to save.

            The inherited version would write only the placeholder parameter. The artifact
            is the saved form; copy the directory.
            """
            raise NotImplementedError(
                "this model's weights are the compiled artifact, not torch parameters: copy "
                "the artifact directory, or rebuild with "
                "model_axscript.llm.models.ministral3.pipeline.build_artifacts"
            )

        # ----- the one Axelera-specific step ------------------------------------------

        @property
        def image_shape(self) -> tuple[int, int]:
            """(height, width) in pixels the vision tower was compiled for."""
            return self.pipeline.config.vision.image_shape

        @property
        def image_geometry(self) -> str:
            """The compiled geometry for a log line: "448", or "448x672" (HxW)."""
            return self.pipeline.config.vision.image_geometry

        def fit_images(self, images):
            """Resize picture(s) to the compiled geometry, before the processor runs.

            Pins the processor's patch grid to the one the tower was compiled for.
            """
            single = not isinstance(images, (list, tuple))
            fitted = [fit_image(self.pipeline.config, i) for i in ([images] if single else images)]
            return fitted[0] if single else fitted

        # ----- prompt assembly from processor outputs ---------------------------------

        def _vision_inputs(self, input_ids, pixel_values, image_sizes) -> VisionInputs:
            """A processor batch (input_ids + pixel_values + image_sizes) -> VisionInputs."""
            from .pipeline import flatten_patches

            ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
            if pixel_values is None:
                return VisionInputs(ids, None, [])
            config = self.pipeline.config
            if image_sizes is None:
                pixels = np.asarray(pixel_values)
                pixels = pixels[None] if pixels.ndim == 3 else pixels
                image_sizes = [pixels.shape[-2:]] * pixels.shape[0]
            sizes = check_image_sizes(config, image_sizes)
            return VisionInputs(ids, flatten_patches(config, pixel_values, sizes), sizes)

        # ----- forward: the device, in the shape GenerationMixin.generate expects ------

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            pixel_values=None,
            image_sizes=None,
            axelera_prefill=None,
            logits_to_keep=0,
            labels=None,
            **kwargs,
        ):
            """Logits for ``input_ids``, prefilling or stepping the device as HF asks.

            Transformers 5.7's iteration signal is relayed as ``axelera_prefill``; the cache
            lives on the device. ``logits_to_keep=1`` computes the lm_head at the last
            position only; 0 computes every position.
            """
            pipeline = self.pipeline
            impl, host = pipeline.impl, pipeline.host_params
            _, row = row_ids(input_ids, attention_mask)
            prefill = True if axelera_prefill is None else bool(axelera_prefill)

            if prefill:
                # Geometry first: a wrongly sized picture also overflows the context, and
                # "resize it" is the actionable error.
                vision_inputs = self._vision_inputs(row, pixel_values, image_sizes)
                self._check_room(len(row))
                stats = self.stats = RunStats(
                    prompt_tokens=len(row), context_len=pipeline.context_len, load_s=self.load_s
                )
                # Cleared so a prompt with no picture reports no vision cost.
                tower = getattr(pipeline, "vision", None)
                if tower is not None:
                    tower.last_encode = (0, 0.0)
                # No cache reset between generations: the decoder's state is the
                # position-indexed KV cache and the prefill rewrites it from position 0.
                start = perf_counter()
                prompt = pipeline.prepare_inputs(vision_inputs)
                stats.vision_s = perf_counter() - start
                # The tower times its own dispatches; the rest of the above is host prep.
                stats.vision_dispatches, stats.vision_device_s = getattr(
                    tower, "last_encode", (0, 0.0)
                )
                stats.vision_tokens = (
                    0 if prompt.image_embeds is None else len(prompt.image_embeds)
                )
                stats.images = vision_inputs.num_images
                impl.set_prompt(prompt)

                # Host input prep and device dispatch are timed apart.
                logits = self._ingest_prompt(row, stats, logits_to_keep)
                # logits_to_keep=1 is generation asking for the next token: this prefill
                # produced the answer's first one. 0 is teacher-forced scoring.
                stats.prefill_generated = logits_to_keep == 1
            else:
                # decode_step inlined so the device call and the host lm_head are timed apart.
                graph = impl._decode_graph_name()
                if not row:
                    # Every position masked out (or empty input_ids): no token to step with.
                    raise ValueError(
                        "a decode step with no token to feed: forward() past position 0 needs "
                        "at least one unmasked position in input_ids"
                    )
                for token in row:  # generation feeds one; nothing stops a caller feeding more
                    self._check_room(self._position + 1)
                    start = perf_counter()
                    step_inputs = impl._batch_step_inputs(
                        host, [token], self._position, self._layout, pipeline.context_len
                    )
                    prep_s = perf_counter() - start
                    start = perf_counter()
                    device_out = pipeline.text_runtime.run(graph, step_inputs)
                    self.stats.step_device_s.append(perf_counter() - start)
                    start = perf_counter()
                    logits = impl.compute_logits(device_out, host)
                    self.stats.step_host_s.append(prep_s + perf_counter() - start)
                    self._position += 1

            logits = np.asarray(logits, dtype=np.float32)
            out = torch.from_numpy(np.ascontiguousarray(logits.reshape(1, -1, logits.shape[-1])))
            loss = None
            if labels is not None:
                loss = torch.nn.functional.cross_entropy(
                    out[:, :-1].reshape(-1, out.shape[-1]),
                    labels[:, 1:].reshape(-1).to(torch.long),
                    ignore_index=-100,
                )
            return CausalLMOutputWithPast(loss=loss, logits=out, past_key_values=None)

        def _ingest_prompt(self, row, stats, logits_to_keep):
            """Run the prompt through the decoder; returns the logits asked for.

            The routes are `Implementation.ingest_prompt`'s, shared with every AxScript LLM.
            The host lm_head is timed apart from the dispatches. Teacher-forced scoring needs
            every position, so `keep_hidden` collects each chunk's hidden states.
            """
            pipeline = self.pipeline
            impl, host, ctx = pipeline.impl, pipeline.host_params, pipeline.context_len
            # The prompt as lane 0 of a batch of one; kept for the decode steps after it.
            layout = self._layout = BatchLayout.from_prompts([row], 1)
            # logits_to_keep=1 is generation asking for the next token; 0 is teacher-forced
            # scoring, which wants every position.
            want_all = logits_to_keep != 1
            chunk_len = impl.select_prefill(
                len(row), pipeline.chunk_len, ctx, pipeline.text_runtime.graph_names
            )
            kept = [] if want_all else None
            hidden, last_row, self._position = impl.ingest_prompt(
                pipeline.text_runtime,
                host,
                layout,
                ctx,
                chunk_len,
                timing=stats,
                keep_hidden=kept,
            )
            start = perf_counter()
            logits = (
                impl.compute_logits_seq(np.concatenate(kept, axis=1), host)
                if want_all
                else impl.compute_logits(hidden, host, position=last_row)
            )
            stats.prefill_host_s += perf_counter() - start
            return logits

        def _check_room(self, length: int) -> None:
            if length > self.context_len:
                raise ValueError(
                    f"{length} tokens against the artifact's {self.context_len}-token "
                    "context: shorten the prompt, lower max_new_tokens, or build the "
                    "artifact with a larger context_len"
                )

        def _turn_refusal(self, args, kwargs, config):
            """Why this ``generate`` call cannot fit, or None: asked BEFORE any device work.

            The prompt and the answer share one compiled KV cache, so a prompt that fits
            with no room left for ``max_new_tokens`` is refused here rather than prefilled
            and decoded until the cache runs out mid-answer. A call with no ids to count
            falls back to the per-position check in ``forward`` (``_check_room``).
            """
            ids = kwargs.get("input_ids")
            if ids is None and args:
                ids = args[0]  # GenerationMixin.generate(inputs, ...)
            if not (torch.is_tensor(ids) or isinstance(ids, (list, tuple, np.ndarray))):
                return None
            asked = kwargs.get("max_new_tokens") or getattr(config, "max_new_tokens", None)
            _, row = row_ids(ids, kwargs.get("attention_mask"))
            return context_refusal(len(row), asked, self.context_len)

        # ----- generate: HuggingFace's, with only the device bookkeeping added ---------

        def prepare_inputs_for_generation(
            self,
            input_ids,
            next_sequence_length=None,
            past_key_values=None,
            attention_mask=None,
            is_first_iteration=None,
            pixel_values=None,
            image_sizes=None,
            **kwargs,
        ):
            """What each generate() step passes to forward: the NEW tokens only.

            The device holds the cache, so this only says "prefill" or "one more token".
            """
            require_transformers_5_generation(kwargs)
            prefill = bool(is_first_iteration)
            inputs = {
                "input_ids": input_ids if prefill else input_ids[:, -1:],
                "axelera_prefill": prefill,
                "logits_to_keep": 1,  # generation only ever reads the last position
            }
            if prefill:  # the pictures ride on the prompt, and only on the prompt
                inputs.update(
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    image_sizes=image_sizes,
                )
            return inputs

        @torch.no_grad()
        def generate(self, *args, **kwargs):
            """``GenerationMixin.generate``, unchanged.

            This override only refuses what one device cache cannot do, and drops the prompt
            context afterwards.
            """
            config = kwargs.get("generation_config") or self.generation_config
            for flag in ("num_beams", "num_return_sequences"):
                asked = int(kwargs.get(flag, getattr(config, flag, 1)) or 1)
                if asked > 1:
                    raise NotImplementedError(
                        f"{flag}={asked} needs several KV caches; the device has one, and it "
                        "cannot be reordered or duplicated"
                    )
            drop_processor_only_keys(kwargs)
            refusal = self._turn_refusal(args, kwargs, config)
            if refusal is not None:
                raise ValueError(refusal)
            # Wall clock, so time spent outside `forward` lands in `other_s`. `previous`
            # keeps a run refused before `forward` from stamping the last run's stats.
            started, previous = perf_counter(), self.stats
            try:
                return super().generate(*args, **kwargs)
            finally:
                self.pipeline.impl.set_prompt(None)
                self._position = 0
                if self.stats is not previous:  # a real run, not a refusal
                    self.stats.wall_s = perf_counter() - started
                    if self.stats.generated_tokens:
                        self.history.append(self.stats)

    def as_ax_config(config):
        """A Mistral 3 config (from anywhere) as this model's config type."""
        if isinstance(config, AxMinistral3Config):
            return config
        data = config.to_dict()
        data.pop("model_type", None)  # the class attribute is the one that counts
        return AxMinistral3Config(**data)

    # Register with the Auto classes on import (no trust_remote_code); exist_ok for re-imports.
    AutoConfig.register(AxMinistral3Config.model_type, AxMinistral3Config, exist_ok=True)
    AutoModelForImageTextToText.register(
        AxMinistral3Config, AxMinistral3ForConditionalGeneration, exist_ok=True
    )
    AutoProcessor.register(AxMinistral3Config, PixtralProcessor, exist_ok=True)

    return AxMinistral3Config, AxMinistral3ForConditionalGeneration, as_ax_config


try:
    AxMinistral3Config, AxMinistral3ForConditionalGeneration, as_ax_config = _build_model_cls()
except ImportError:  # transformers absent: the rest of the suite still imports
    AxMinistral3Config = AxMinistral3ForConditionalGeneration = as_ax_config = None


def register_auto() -> None:
    """Teach the transformers Auto classes about Ministral 3's model type, so an artifact resolves.

    Call it once before `AutoModelForImageTextToText.from_pretrained(artifact_dir)`; every
    AxScript family has the same call. Importing this module registers too; without
    transformers, this raises the ImportError.
    """
    global AxMinistral3Config, AxMinistral3ForConditionalGeneration, as_ax_config

    if AxMinistral3ForConditionalGeneration is None:
        AxMinistral3Config, AxMinistral3ForConditionalGeneration, as_ax_config = _build_model_cls()


def artifact_config(repo_id: str):
    """The config to write into an artifact: the checkpoint's, under our model type.

    Written by ``save_hf_metadata`` so the artifact loads through the Auto classes without
    claiming to be a plain Mistral 3 checkpoint. Needs transformers 5 or newer.
    """
    from transformers import AutoConfig

    if as_ax_config is None:
        raise RuntimeError("transformers is not installed, so there is no config to write")
    config = as_ax_config(AutoConfig.from_pretrained(repo_id))
    config.name_or_path = repo_id  # provenance: what it was built from
    return config
