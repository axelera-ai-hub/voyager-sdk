# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The build+run config a vision-language model in this family declares.

A text model returns a :class:`~model_axscript.llm.generate.GenerationConfig`.
A VLM cannot: its build compiles TWO towers, and the vision one is pinned to a patch grid
that has no counterpart in a decoder-only config (``image_size``, ``fit_mode``). Rather
than widen ``GenerationConfig`` with fields every text model must leave unset, a VLM
declares this one.

Every field the rest of the stack reads off a model config keeps its ``GenerationConfig``
spelling (``repo_id``, ``artifact_dir``, ``context_len``, ``supported_context_lens``,
``chunk_len``, ``chunk_lens``, ``prefill_batch_size``, ``decode_batch_size``, ``num_cores``,
``generation``, ``target``, ``cal_device``), because the zoo
reads them structurally and does not care which class it was handed:
``llm_runner.axscript_target_for`` takes the checkpoint id off ``repo_id``, and the entry's
own ``--help`` prints the declared sizes. A renamed field here would be a silent hole
there, so the overlap is a contract, not a coincidence.

Stdlib plus one leaf module that itself imports nothing, so asking a model package what it
declares costs no torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from model_axscript.shared.calibration_data import DEFAULT_VLM_CALIBRATION_SAMPLES

# The one definition of the mapping, in a module that imports nothing: repeating it here
# is what let the two families' defaults drift.
from model_axscript.shared.hardware import (
    CORES_PER_GENERATION,
    DEFAULT_CAL_THREADS,
    default_cal_device,
)


@dataclass
class VlmConfig:
    """One VLM artifact: which checkpoint, at which geometry, over how many cores."""

    #: The decoder implementation the build registers. ``build_artifacts`` picks between the
    #: single-core and multicore kernels from ``num_cores``, so this names what a build at
    #: this core count resolves to; it is what lands in the artifact's ``pipeline.json``.
    implementation: str = "qwen3vl-metis-multicore"
    repo_id: str = "Qwen/Qwen3-VL-2B-Instruct"
    artifact_dir: Path = Path("build/qwen3-vl-2b-instruct/axscript")

    #: Compiled KV-cache capacity: prompt (text + image placeholder rows) + answer must fit.
    #: TTFT is a function of THIS, not of the prompt -- the prefill graph ingests every
    #: compiled position whatever it is sent -- so it is a latency decision as much as a
    #: capacity one.
    context_len: int = 512
    #: The context lengths this model has been measured at on chip. ``context_len`` must be
    #: one of them (``artifact_contract.validate_run_size`` refuses the rest before the
    #: compile starts): an unmeasured size does not fail at compile, it hangs at prefill
    #: minutes later and far from the cause. Widening the set is an on-chip measurement.
    supported_context_lens: tuple[int, ...] = (512,)
    #: Chunked prefill, as the text-only family spells it: the decoder's prefill graph is
    #: compiled for this many query positions and the host ingests a prompt in chunks of it.
    #: None -- the family default -- compiles one whole-context prefill. A model opts in from
    #: its own ``make_config``: Qwen3-VL does, at 256 on a multicore build; LFM3-VL does
    #: for a context whose full-context prefill does not compile. SmolVLM2 refuses it,
    #: because its image splice needs the whole prompt at once. Declared here either way
    #: because the entry's ``--help`` and the eval adapter both read it off a model config
    #: and must not special-case one.
    chunk_len: int | None = None
    #: The text family's per-size chunk widths, aligned with ``supported_context_lens``.
    #: Always None here: a VLM that chunks states ONE width, and ``chunk_len`` is it. Declared
    #: for the same reason ``chunk_len`` is: the overlap with
    #: ``GenerationConfig`` is what lets the shared readers (the entry's ``--help``, the eval
    #: adapter, the context sweep) take a model config of either family without asking which.
    chunk_lens: tuple[int, ...] | None = None
    #: Sequences the decoder's compiled PREFILL graph takes per call, the text family's field
    #: of the same name. 1 (every shipped card) is the batch-1 artifact. Equal to
    #: ``decode_batch_size`` is a uniform build, whose prefill chunk the entry narrows so B rows
    #: x chunk stay the rows one batch-1 prefill holds; 1 under a larger decode batch is a split
    #: build, which prefills one row a call. Set by ``--batch-size`` /
    #: ``--prefill-batch-size``, never by a card: baked into the graphs, so another value is
    #: another build.
    prefill_batch_size: int = 1
    #: Sequences the decoder's compiled DECODE graph takes per call, which is also the row count
    #: of its KV cache. Only the text tower batches: the vision tower encodes one request's
    #: pictures a call either way. Set by ``--batch-size`` / ``--decode-batch-size``.
    decode_batch_size: int = 1
    #: The widest prefill chunk ONE row of a uniform batch may take, in positions, or None for
    #: no cap beyond the rows rule (B rows x chunk = the rows one batch-1 prefill call holds).
    #: At batch > 1 the compiler tiles the attention's q transpose only along the batch, so a
    #: row's whole chunk of queries must fit L1 alone; a card with many wide heads declares the
    #: width it was measured to compile at. Read by the entry only for a uniform batched build.
    max_batched_prefill_chunk: int | None = None
    #: False for a decoder that must read each row whole in ONE prefill call from slot 0 (d1's
    #: bidirectional rows: no chunk sees the chunks after it). The entry then keeps the card's
    #: unchunked prefill for a uniform batch instead of narrowing it to a chunk.
    chunked_prefill: bool = True

    #: The patch grid the vision tower is pinned to, in pixels: (height, width). ONE artifact
    #: serves ONE geometry -- the patch count, the interpolated position embeddings, the 2-D
    #: RoPE tables and the attention mask are all baked at it -- so a second resolution is a
    #: second build, not a runtime flag.
    image_size: tuple[int, int] = (256, 256)
    #: The geometries measured on chip, the vision-side counterpart of
    #: ``supported_context_lens`` and gated the same way.
    supported_image_sizes: tuple[tuple[int, int], ...] = ((256, 256),)
    #: How a picture is made to fit the compiled grid, baked into the artifact so inference
    #: reproduces the geometry calibration saw. "stretch" uses every patch and distorts;
    #: "letterbox" keeps the trained aspect ratio and pads; "tile" is SmolVLM2's, which cuts
    #: native-size tiles so no single fit is chosen. Each pipeline refuses what it cannot do.
    fit_mode: str = "stretch"

    #: The (geometry, context) PAIRS this model has been measured at on chip, as
    #: ``run_sizes.INPUTS_DECLARED_ATTR`` mappings. A VLM is the model that paragraph is
    #: written for: it is compiled for a patch grid AND a context length, so neither
    #: ``supported_context_lens`` nor ``supported_image_sizes`` identifies an artifact on its
    #: own, and a report row may state only ONE identity kind, never both.
    #:
    #: Stated as PAIRS and not derived, because the two axes are gated independently
    #: (``validate_run_size`` admits each on its own) while a report row is one artifact. The
    #: cartesian product of the two sets is what the gates admit BETWEEN them, which is a
    #: superset of what anyone has run: a card at ``validated`` or above needs a measured row
    #: for every declared identity -- widening the set is a measurement, not an edit -- so
    #: declaring the product would claim combinations nobody compiled.
    #:
    #: Left empty, the product is used, which is right for a model measured at every
    #: combination and wrong the moment one axis grows without the other. Narrow it by
    #: stating the pairs.
    supported_inputs: tuple[dict[str, list[int]], ...] = ()

    @staticmethod
    def inputs_for(image_size: tuple[int, int], context_len: int) -> dict[str, list[int]]:
        """One compiled identity, spelled the way a report row spells it.

        Logical shapes with the dims explicit: `image` is NCHW at the compiled geometry and
        `tokens` is the decoder's compiled window. The one place the spelling lives, so the
        declared set and `axscript_vlm.row_inputs` cannot disagree about it.
        """
        height, width = image_size
        return {"image": [1, 3, int(height), int(width)], "tokens": [1, int(context_len)]}

    #: AI cores both towers shard over. A build reserves one sub-device per core at load, so
    #: this names a hardware requirement and not only a speed. None means "the whole part",
    #: resolved from ``generation`` through :data:`CORES_PER_GENERATION` -- so a model states which
    #: generation it targets and gets that generation's core count without repeating it.
    num_cores: int | None = None
    #: Hardware generation the artifact targets: OMEGA (Metis) or EUROPA. Both are supported
    #: by every VLM in this family; which one a model DEFAULTS to is its own declaration,
    #: because it follows from whether its resident weights fit that part.
    generation: str = "OMEGA"
    #: Lower both towers' device kernels via ControlIR instead of ATEX (device target only).
    target_control_ir: bool = False
    #: "device" for a real part, "sim" for AICoreSim.
    target: str = "device"

    #: (picture, question) pairs the W8A8 post-training quantization is calibrated on, drawn
    #: from every calibration domain (`shared.calibration_data.vlm_calibration_turns`).
    #: Both towers are calibrated together, which is what lets the decoder's activation
    #: scales see the embeddings the vision tower actually produces.
    num_calibration_samples: int = DEFAULT_VLM_CALIBRATION_SAMPLES
    #: Calibrating on pictures of your own is a build-time choice with no shipped default, so
    #: it is NOT a field here: pass a sample list built by ``pipeline.multimodal_calibration``
    #: to ``pipeline.build_artifacts(calibration=..., calibration_source="<what it is>")``.
    #: No entry point in this tree exposes that as a flag -- a shipped config declares the
    #: calibration a released artifact was actually built with, and a custom set is a caller
    #: reaching for the builder directly.
    #: SmoothQuant and QK-smoothing strengths; None takes the family's declared recipe
    #: (`QUANT_RECIPE`, run by `llm.vlm_quant.calibrate_and_quantize`).
    smooth_alpha: float | None = None
    qk_alpha: float | None = None

    #: The torch device build-time calibration runs on ("cpu" / "cuda"). Distinct from the
    #: Metis device a run selects, and from ``generation``/``target``: calibration is the bulk
    #: of a build, so a GPU is worth having. It is NOT bit-identical to a CPU calibration (the
    #: int8 weights and LUT ranges differ), which is why the build records the device it used
    #: in ``metadata.json``. Empty resolves to a GPU when there is one, mirroring
    #: ``GenerationConfig`` -- eager, so every consumer sees a concrete device rather than one
    #: path defaulting and another raising.
    cal_device: str = ""
    #: torch threads calibration runs on. Fixed, because the count changes the calibrated
    #: weights (see ``shared.hardware.DEFAULT_CAL_THREADS``); ``--cal-threads N`` names another.
    cal_threads: int = DEFAULT_CAL_THREADS

    def __post_init__(self) -> None:
        # Normalized and checked here rather than at the compile, so a typo is a message
        # naming the two generations instead of a KeyError minutes into a build.
        self.generation = str(self.generation).upper()
        if self.generation not in CORES_PER_GENERATION:
            raise ValueError(
                f"unsupported hardware generation {self.generation!r}; supported: "
                f"{', '.join(CORES_PER_GENERATION)}"
            )
        if self.num_cores is None:
            self.num_cores = CORES_PER_GENERATION[self.generation]
        self.num_cores = int(self.num_cores)
        if not self.cal_device:
            self.cal_device = default_cal_device()
        if int(self.cal_threads) < 1:
            raise ValueError(f"cal_threads must be at least 1, got {self.cal_threads!r}")
        # Checked before any weights load: the reader refuses the same budget, but only after a
        # model has been loaded to calibrate.
        from model_axscript.shared.calibration_data import (
            MAX_VLM_CALIBRATION_SAMPLES,
            VLM_CALIBRATION_WEIGHTS,
        )

        least = len(VLM_CALIBRATION_WEIGHTS)
        if not least <= int(self.num_calibration_samples) <= MAX_VLM_CALIBRATION_SAMPLES:
            raise ValueError(
                f"num_calibration_samples must be {least} to {MAX_VLM_CALIBRATION_SAMPLES} (at "
                f"least one picture of each calibration domain), got "
                f"{self.num_calibration_samples!r}"
            )
        # A square spelling is normalized here so nothing downstream carries two
        # representations of one geometry.
        if isinstance(self.image_size, int):
            self.image_size = (self.image_size, self.image_size)
        self.image_size = tuple(self.image_size)
        self.supported_image_sizes = tuple(
            (size, size) if isinstance(size, int) else tuple(size)
            for size in self.supported_image_sizes
        )
        # The product only when a model states no pairs. Filled HERE rather than on read so
        # `supported_inputs` is one value however it was arrived at: a reader (and the report
        # gate that checks the declared set against measured rows) never has to ask whether
        # it was declared or derived.
        if not self.supported_inputs:
            self.supported_inputs = tuple(
                self.inputs_for(size, context)
                for context in self.supported_context_lens
                for size in self.supported_image_sizes
            )
        self.artifact_dir = Path(self.artifact_dir)


def geometry_label(shape: tuple[int, int]) -> str:
    """``(256, 256)`` -> "256", ``(288, 512)`` -> "288x512": a geometry as a person writes it.

    The spelling a person writes and ``pipeline.build_artifacts``'s ``image_size`` accepts, so
    a geometry printed by ``--help`` reads the same way it is passed to a build.
    """
    height, width = shape
    return str(height) if height == width else f"{height}x{width}"
