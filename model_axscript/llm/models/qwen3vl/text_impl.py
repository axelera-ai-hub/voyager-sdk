# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL decoder on Metis (registered as qwen3vl-metis-opt).

The device side of the text tower is the Qwen3 optimized layer kernel, unchanged
-- Qwen3-VL's decoder IS a Qwen3 decoder (GQA, QK-Norm, SwiGLU, RMSNorm), and the
two things it adds live on the host:

  * **interleaved MRoPE.** The kernel consumes rotary tables, not positions, so a
    3-D rope costs nothing on device: the host builds cos/sin from the prompt's
    (t, h, w) position ids (qwen3vl.mrope_cos_sin). After the prompt every token
    is text, where t == h == w, and the interleaving collapses to ordinary 1-D
    RoPE at ``position + delta`` -- so decode reuses the standard tables.
  * **image embeddings.** ``embed_tokens`` splices the vision tower's merged
    embeddings over the image-placeholder rows of ``inputs_embeds``.

  * **DeepStack.** A different merged feature map is added into the output of each
    of the first three decoder layers, at the image-token positions. It runs on
    device as one extra kind (``deepstack_add``) spliced into the activation spine
    after each injected layer:

        [layer 0, ds add, layer 1, ds add, layer 2, ds add, layer 3, ...]

    An elementwise kernel of its own rather than a variant of the layer kernel: that
    keeps both Qwen3 layer kernels untouched and costs 2 extra codegen units instead
    of 6. Each add reads its own host buffer (``deepstack_L<position>`` in the graph
    descriptor's ``per_layer_inputs``), which the host pre-scatters into the
    image-placeholder rows of a buffer as tall as the prefill activation, so the device
    side needs no indexing. The features come from the vision tower's tap outputs (see
    vision_impl).

**Chunked prefill** (multicore only, ``chunk_len``) works because all three are indexed by
absolute prompt position: a chunk reads its window of the MRoPE tables, splices the image
embeddings that fall inside it, and scatters the DeepStack rows that fall inside it, while
the DeepStack add is compiled at the chunk's row count like the layer kernel beside it.
"""

# flake8: noqa: F821  -- A.Buffer dtype-string annotations look like F821 names
#
# NB: no `from __future__ import annotations` here -- this module now authors a
# prim_func (the DeepStack add), and TVMScript reads its parameter annotations at
# runtime; PEP 563 would hand it strings instead of the A.Buffer objects it parses
# (same reason vision_impl and the qwen3/dino kernel modules omit it).

from dataclasses import dataclass, field
import inspect
from typing import TYPE_CHECKING

import numpy as np

from ...host_inputs import BatchLayout, make_rope_cos_sin
from ...implementation import (
    CodegenJob,
    HostKernel,
    LayerKernel,
    UniformDecoderImplementation,
    register_implementation,
)
from ..multicore_layer import MulticoreDecoderImplementation
from ..qwen3.multicore_impl import QWEN3_SPEC, make_qwen3_layer_kernel, qwen3_layer_buffers
from ..qwen3.optimized_impl import make_optimized_layer_kernel, optimized_decode_layer_buffers

if TYPE_CHECKING:
    from .qwen3vl import Qwen3VLConfig


#: The spine kind that adds one DeepStack feature map into the activation.
_DEEPSTACK_KIND = "deepstack_add"


def deepstack_kinds(layer_kind: str, num_layers: int, num_deepstack: int) -> list[str]:
    """The decoder's spine kinds: a DeepStack add after each of the first N layers.

    ``[layer0, ds, layer1, ds, layer2, ds, layer3, ...]`` -- HF adds feature k into the
    output of decoder layer k, so the add sits directly after that layer.
    """
    kinds: list[str] = []
    for layer in range(num_layers):
        kinds.append(layer_kind)
        if layer < num_deepstack:
            kinds.append(_DEEPSTACK_KIND)
    return kinds


def deepstack_positions(num_deepstack: int) -> list[int]:
    """Spine positions of the DeepStack adds -- the ``deepstack_L<position>`` suffixes.

    Add k follows layer k, so it lands at 2k + 1.
    """
    return [2 * layer + 1 for layer in range(num_deepstack)]


def make_deepstack_add_kernel(
    config: "Qwen3VLConfig",
    ctx_len: int,
    phase: str,
    chunk_len: int | None = None,
    batch_size: int = 1,
):
    """DeepStack injection: hidden += this layer's merged vision features.

    The host writes the feature map into a buffer as tall as the prefill activation (zeros
    outside the image-placeholder rows), so the device side is one elementwise add over the
    whole activation -- no indexing, no per-core work, identical for every core count.

    ``chunk_len`` is what makes chunked prefill possible: ``_compile_phase`` forwards it to
    every builder whose signature takes it, so the add is compiled at the SAME row count as
    the decoder layer beside it on the spine. The host then scatters only the image rows that
    fall inside each chunk (``_deepstack_inputs``). ``batch_size`` is the same: each of that
    many sequences adds its own request's feature rows, laid out like the layer's activation.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A

    hidden_pw = config.text.hidden_size // 64
    seq_len = 1 if phase == "decode" else (chunk_len or ctx_len)

    @A.ir_module
    class Qwen3VLDeepStackAdd:
        @A.prim_func
        def main(
            hidden_states: A.Buffer((batch_size, seq_len, hidden_pw), "float32x64", scope=A.DDR),
            deepstack: A.Buffer((batch_size, seq_len, hidden_pw), "float32x64", scope=A.DDR),
        ):  # noqa: F821
            A.output(axol.core.add(hidden_states, deepstack))

    return Qwen3VLDeepStackAdd


def no_layer_buffers(bundle, spec, layer):
    """The DeepStack add owns no constants: its addend is a host input."""
    return {}


def make_text_layer_kernel(config: "Qwen3VLConfig", ctx_len: int, phase: str, batch_size: int = 1):
    """The single-core decoder layer kernel: Qwen3's, built from the text sub-config."""
    return make_optimized_layer_kernel(config.text, ctx_len, phase, batch_size=batch_size)


def make_text_layer_kernel_multicore(
    config: "Qwen3VLConfig",
    ctx_len: int,
    phase: str,
    chunk_len: int | None = None,
    cores: int = 1,
    batch_size: int = 1,
):
    """The multicore decoder layer kernel (SDPA heads + MLP matmuls across cores).

    Qwen3's, one layer per kernel: a DeepStack add may follow any of the first layers. The
    signature has to carry ``chunk_len``/``cores``/``batch_size`` because
    DecoderLayerImplementation._compile_phase forwards them by inspecting it.
    """
    return make_qwen3_layer_kernel(
        config.text,
        ctx_len,
        phase,
        chunk_len=chunk_len,
        cores=cores,
        layers_per_kernel=1,
        batch_size=batch_size,
    )


def multicore_layer_buffers(bundle, spec, layer):
    """Qwen3's multicore packer, over the TEXT half of a Qwen3-VL bundle.

    The packer reads `bundle.config["hidden_size"]`, and a VLM bundle's config is nested,
    so hand it a view whose config is the text sub-config. Everything else it reads is
    keyed by ".layers.<i>." and already selects the decoder only.
    """
    import dataclasses

    text_view = dataclasses.replace(bundle, config=bundle.config["text"])
    return qwen3_layer_buffers(text_view, spec, layer)


@dataclass
class Qwen3VLPrompt:
    """Everything about the current multimodal prompt the decode loop needs.

    Built once per prompt by the pipeline (see pipeline.build_prompt) and handed
    to the implementation for the duration of one generation.
    """

    #: token ids of the full prompt (image placeholders included).
    input_ids: np.ndarray
    #: indices of the image-placeholder tokens, in order.
    image_positions: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    #: (num_image_tokens, hidden) merged vision embeddings for those positions.
    image_embeds: np.ndarray | None = None
    #: One (num_image_tokens, hidden) DeepStack feature map per injected decoder layer,
    #: in tower order -- added into those layers' outputs at the image positions.
    deepstack: list[np.ndarray] | None = None
    #: (prompt_len, head_dim/2) MRoPE tables for the prompt positions.
    rope_cos: np.ndarray | None = None
    rope_sin: np.ndarray | None = None
    #: absolute rotary position of generated token i == len(input_ids) + i + delta.
    delta: int = 0


def prompt_rope_tables(
    prompt: Qwen3VLPrompt | None, positions, head_dim: int, rope_theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """One sequence's rotary tables: ``prompt``'s MRoPE rows inside it, 1-D RoPE (shifted by
    its delta) beyond it, plain RoPE without a prompt. (1, n_positions, rope_pw, 64) each."""
    # One sequence's positions, a scalar or 1-D: the batched hook calls this once per row
    # (see DecoderLayerImplementation._rope_tables_batched). A 2-D array still works.
    pos = np.asarray(positions, dtype=np.int64)
    pos = pos.reshape(1, -1) if pos.ndim < 2 else pos
    if prompt is None or prompt.rope_cos is None:
        return make_rope_cos_sin(pos, head_dim, rope_theta)
    batch, n_pos = pos.shape
    flat = pos.reshape(-1)  # the prompt tables are indexed per position, whatever the lane
    rope_pw = (head_dim // 2) // 64
    cos = np.empty((flat.size, head_dim // 2), dtype=np.float32)
    sin = np.empty_like(cos)
    prompt_len = prompt.rope_cos.shape[0]
    inside = flat < prompt_len
    cos[inside] = prompt.rope_cos[flat[inside]]
    sin[inside] = prompt.rope_sin[flat[inside]]
    if (~inside).any():
        tail_cos, tail_sin = make_rope_cos_sin(flat[~inside] + prompt.delta, head_dim, rope_theta)
        cos[~inside] = tail_cos.reshape(-1, head_dim // 2)
        sin[~inside] = tail_sin.reshape(-1, head_dim // 2)
    return (
        cos.reshape(batch, n_pos, rope_pw, 64),
        sin.reshape(batch, n_pos, rope_pw, 64),
    )


class Qwen3VLHostMixin:
    """The VLM half of the host loop: the prompt context, MRoPE, image splice, DeepStack.

    Mixed into both decoder implementations (single- and multi-core) because the two
    differ only in the device kernel and the shape of the rotary buffer it wants.
    """

    #: A lane's rotary rows are its request's MRoPE tables, not a function of its positions.
    reuse_rope_tables = False

    def __init__(self) -> None:
        self._prompt: Qwen3VLPrompt | None = None

    # --- the layer stack: decoder layers + the DeepStack adds between them -----------

    def layer_kernels(self, model_config):
        from ...implementation import LayerKernel

        return {
            **super().layer_kernels(model_config),
            _DEEPSTACK_KIND: LayerKernel(
                _DEEPSTACK_KIND,
                build=make_deepstack_add_kernel,
                layer_buffers=no_layer_buffers,
                phases=("prefill", "decode"),
                # One host buffer per injected layer: "deepstack_L<position>".
                per_layer_inputs=frozenset({"deepstack"}),
            ),
        }

    def layer_kinds(self, model_config):
        return deepstack_kinds(
            self._layer_kernel().name,
            model_config.num_hidden_layers,
            len(model_config.vision.deepstack_visual_indexes),
        )

    def check_chunk_len(self, chunk_len: int | None, context_len: int | None) -> None:
        """Refuse a chunked-prefill width this implementation cannot build.

        Both spliced kinds must honour ``chunk_len`` or neither may be asked to: the DeepStack
        add's builder takes it, and so does the multicore Qwen3 layer kernel's, so a chunked
        build gives both the same ``chunk_len``-row prefill activation. The single-core layer
        kernel takes no ``chunk_len``; ``_compile_phase`` would then build IT at the full
        context and the add at the chunk, on the same spine tensor, and only the device
        would say so -- so that pairing is refused at the flag.

        The chunk must also divide the context, so a prompt's last partial chunk can always
        go in as ONE right-padded chunk inside the cache.

        ``build_artifacts`` calls this before calibration (the bulk of a build) and
        ``codegen_jobs`` again as the backstop every compile route passes through.
        """
        if not chunk_len:
            return
        chunk_len = int(chunk_len)
        build = self._layer_kernel().build
        if "chunk_len" not in inspect.signature(build).parameters:
            raise ValueError(
                f"chunk_len={chunk_len} is not supported by {self.name}: its decoder "
                f"layer kernel has no chunked form, while the {_DEEPSTACK_KIND} kernel "
                "spliced into the same spine does -- the two would compile at different "
                "row counts. Build the multicore implementation (num_cores > 1) or "
                "build with --chunk-len 0 (one whole-context prefill)."
            )
        context_len = int(context_len or 0)
        if chunk_len <= 0 or chunk_len % 64:
            raise ValueError(
                f"chunk_len={chunk_len} must be a positive multiple of 64 (the causal "
                "mask packs 64 keys to a PWORD)"
            )
        if context_len and (chunk_len > context_len or context_len % chunk_len):
            raise ValueError(
                f"chunk_len={chunk_len} must divide context_len={context_len}: a "
                "prompt's last partial chunk is ingested as one padded chunk, which "
                "has to fit inside the cache"
            )

    def codegen_jobs(self, model_config, config) -> list[CodegenJob]:
        """The (kind, phase) codegen units -- checking a chunked-prefill build first.

        Every compile route reaches codegen through here (``compile`` -> ``compile_codegen``
        -> this, and the parallel eval path calls it directly), which is why the backstop
        check sits here rather than in ``compile``. See ``check_chunk_len``.
        """
        self.check_chunk_len(
            getattr(config, "chunk_len", None), getattr(config, "context_len", None)
        )
        return super().codegen_jobs(model_config, config)

    def bundle_layers(self, kinds):
        """Map spine position -> decoder layer; the DeepStack adds hold no weights."""
        layers = []
        layer = 0
        for kind in kinds:
            if kind == _DEEPSTACK_KIND:
                layers.append(None)
                continue
            layers.append(layer)
            layer += 1
        return layers

    def _pipeline_stages(self, kernels, used_kinds, config):
        stages = super()._pipeline_stages(kernels, used_kinds, config)
        if _DEEPSTACK_KIND in kernels:
            stages.append(
                {
                    "name": _DEEPSTACK_KIND,
                    "placement": "device",
                    "graphs": self._stage_graphs(kernels[_DEEPSTACK_KIND], config),
                }
            )
        return stages

    # --- prompt context -----------------------------------------------------------
    # The registry hands out one implementation instance, so the prompt is set for the
    # duration of a generation and cleared after (one generation at a time per process).

    def set_prompt(self, prompt: Qwen3VLPrompt | None) -> None:
        self._prompt = prompt

    def prompt(self) -> Qwen3VLPrompt:
        if self._prompt is None:
            raise RuntimeError(
                "no prompt context set; call set_prompt() (pipeline.Qwen3VLPipeline does) "
                "before generating -- the MRoPE tables and image embeddings live there"
            )
        return self._prompt

    # --- host hooks ---------------------------------------------------------------
    # Every hook below is per LANE: lane b carries the prompt context `_lane_prompts` gives
    # it, at prompt position ``slot - layout.pads[b]`` (a lockstep batch is LEFT-padded; see
    # `BatchLayout.positions`). An unpadded batch of one is the batch-1 path, unchanged.

    def _lane_prompts(self, lanes: int) -> list:
        """The prompt context each of ``lanes`` lanes carries (None: no request in it).

        With row contexts attached (`set_row_prompts`), lane b is request row ``bound[b]``
        (`bind_rows`); without, lane 0 takes `set_prompt`'s, the batch-1 seam.
        """
        rows = getattr(self, "_row_prompts", None)
        if rows is None:
            return [getattr(self, "_prompt", None)] + [None] * (lanes - 1)
        bound = self._bound_rows or tuple(range(lanes))
        return [rows[bound[b]] if b < len(bound) else None for b in range(lanes)]

    def _check_lane_prompts(self, layout: BatchLayout) -> None:
        """Refuse a lane whose tokens are not its bound row's prompt.

        A row's context records WHERE its images sit, as indices into its own prompt, so a
        lane carrying other tokens would take that row's image rows at the wrong slots and
        nothing downstream could tell. A continuation's layout holds only the turn's delta,
        so only a fresh sequence is checked.
        """
        if getattr(self, "_row_prompts", None) is None or layout.base_slot:
            return
        for lane, prompt in enumerate(self._lane_prompts(layout.batch_size)):
            if prompt is None:
                continue
            ids = np.asarray(prompt.input_ids).reshape(-1)
            if not np.array_equal(ids, np.asarray(layout.prompts[lane])):
                raise ValueError(
                    f"lane {lane} carries {len(layout.prompts[lane])} tokens that are not the "
                    f"{ids.size}-token prompt of the request row bound to it "
                    f"({self._bound_rows[lane]}): its image rows would land on the wrong "
                    "slots. Pass each row's own prompt ids, in set_row_prompts' order."
                )

    def _rope_tables(self, positions, head_dim: int, rope_theta: float, inv_freq=None):
        """MRoPE inside the prompt, plain 1-D RoPE (shifted by delta) beyond it.

        Text tokens carry t == h == w, so the interleaved sections all read the same
        position and the tables equal the 1-D ones: decode needs only the position offset
        the images introduced. The batch-1 prompt's; a batch's lanes take their own
        request's in `_rope_tables_batched`.
        """
        return prompt_rope_tables(self._prompt, positions, head_dim, rope_theta)

    def _rope_tables_batched(self, positions, head_dim: int, rope_theta: float, inv_freq=None):
        """Each lane's rotary rows from its OWN request's prompt: its MRoPE tables at its
        prompt positions, then 1-D RoPE shifted by its own delta.

        The base hook hands `_rope_tables` one row at a time without saying which row, which
        is all a text model needs; a lane here must know its request. ``positions`` are
        already each lane's own (its left pad taken off). Without row contexts this is the
        base's, so the batch-1 path is unchanged.
        """
        if getattr(self, "_row_prompts", None) is None:
            return super()._rope_tables_batched(positions, head_dim, rope_theta, inv_freq)
        positions = np.atleast_2d(np.asarray(positions))
        prompts = self._lane_prompts(positions.shape[0])
        tables = [
            prompt_rope_tables(prompt, row, head_dim, rope_theta)
            for prompt, row in zip(prompts, positions)
        ]
        return (
            np.concatenate([cos for cos, _ in tables], axis=0),
            np.concatenate([sin for _, sin in tables], axis=0),
        )

    def _deepstack_inputs(
        self,
        host_params: dict,
        seq_len: int,
        *,
        prefill,
        base_pos: int = 0,
        layout: BatchLayout | None = None,
    ) -> dict:
        """The per-layer DeepStack buffers: ``{"deepstack_L<position>": (batch, seq, hidden)}``.

        Scattered here rather than on device: the feature map covers only the image
        placeholder rows, so the host writes those rows of an otherwise-zero buffer and the
        device kernel stays a plain add. A generated token is never an image position, so a
        decode step feeds zeros and one kernel serves both phases.

        The buffer covers cache slots ``[base_pos, base_pos + seq_len)``: the whole context
        for an unchunked prefill (base 0), one chunk for a chunked one, one slot for a
        replayed prompt token. Each lane's scatter is indexed by ITS prompt position (the
        slot less its left pad), so each call carries exactly the image rows that fall inside
        it and an image straddling a chunk boundary is split between two calls, row for row.
        ``prefill`` is one flag for every lane, or one per lane (a replay step). Without a
        layout: one unpadded lane.
        """
        count = int(host_params.get("deepstack_layers", 0))
        if not count:
            return {}
        hidden_pw = host_params["embed_weight"].shape[-1] // 64
        lanes = 1 if layout is None else layout.batch_size
        pads = (0,) * lanes if layout is None else layout.pads
        live = [bool(prefill)] * lanes if np.ndim(prefill) == 0 else [bool(p) for p in prefill]
        buffers = [
            np.zeros((lanes, seq_len, hidden_pw, 64), dtype=np.float32) for _ in range(count)
        ]
        for lane, prompt in enumerate(self._lane_prompts(lanes)):
            if not live[lane] or prompt is None or prompt.deepstack is None:
                continue
            base = base_pos - pads[lane]
            positions = np.asarray(prompt.image_positions, dtype=np.int64)
            inside = (positions >= base) & (positions < base + seq_len)
            if not inside.any():
                continue
            for slot in range(count):
                rows = np.asarray(prompt.deepstack[slot], dtype=np.float32)[inside]
                buffers[slot][lane, positions[inside] - base] = rows.reshape(rows.shape[0], -1, 64)
        return {
            f"deepstack_L{position}": buffer
            for position, buffer in zip(deepstack_positions(count), buffers)
        }

    def _splice(
        self, embeds: np.ndarray, base_pos: int, count: int, layout: BatchLayout | None = None
    ) -> np.ndarray:
        """Write each lane's image rows falling in cache slots ``[base_pos, base_pos + count)``.

        ``embeds`` row 0 is cache slot ``base_pos``, which is lane b's prompt position
        ``base_pos - pads[b]``. Indexed by position, so one call serves the whole prompt,
        any chunk of it and a replayed prompt token, wherever a left pad puts the lane.
        Without a layout: unpadded lanes.
        """
        pads = (0,) * embeds.shape[0] if layout is None else layout.pads
        spliced = False
        for lane, prompt in enumerate(self._lane_prompts(embeds.shape[0])):
            if prompt is None or prompt.image_embeds is None:
                continue
            base = base_pos - pads[lane]
            positions = np.asarray(prompt.image_positions, dtype=np.int64)
            inside = (positions >= base) & (positions < base + count)
            if not inside.any():
                continue
            rows = np.asarray(prompt.image_embeds, dtype=np.float32)[inside]
            embeds[lane, positions[inside] - base] = rows.reshape(rows.shape[0], -1, 64)
            spliced = True
        return np.ascontiguousarray(embeds) if spliced else embeds

    supports_batching = True

    #: One request row's prompt context each (None: an idle lane), and the request row each
    #: lane of the next calls carries. Unset, lane 0 takes `_prompt` (the batch-1 seam).
    _row_prompts: list | None = None
    _bound_rows: tuple[int, ...] | None = None

    def set_row_prompts(self, rows) -> None:
        """Attach (or clear, with None) every request row's prompt context for a batch."""
        if rows is None:
            self._row_prompts, self._bound_rows = None, None
            return
        self._row_prompts = list(rows)
        self._bound_rows = tuple(range(len(self._row_prompts)))

    def bind_rows(self, rows) -> None:
        self._bound_rows = tuple(int(r) for r in rows)

    def _batch_prefill_inputs(self, host_params, layout, context_len):
        self._check_lane_prompts(layout)
        inputs = super()._batch_prefill_inputs(host_params, layout, context_len)
        # By position, like a chunk, so the splice does not hinge on `embed_tokens`
        # recognising the prompt in the context_len window (re-splicing is idempotent).
        inputs["inputs_embeds"] = self._splice(inputs["inputs_embeds"], 0, layout.end_slot, layout)
        inputs.update(
            self._deepstack_inputs(host_params, context_len, prefill=True, layout=layout)
        )
        return inputs

    def _batch_step_inputs(self, host_params, token_ids, slot, layout, context_len):
        inputs = super()._batch_step_inputs(host_params, token_ids, slot, layout, context_len)
        # A generated token is never an image placeholder, so for decode proper both of
        # these are no-ops (zeros). They are not when `ingest_prompt` REPLAYS prompt tokens
        # through the decode graph -- a short chunked-prefill remainder below the padded-
        # chunk breakeven, or an artifact with no prefill graph -- and a replayed image row
        # must carry its embedding and its DeepStack features like any prefill would. Per
        # lane: a lane replays while the slot is still inside its own prompt.
        replaying = [
            prompt is not None and 0 <= slot - pad < np.asarray(prompt.input_ids).size
            for prompt, pad in zip(self._lane_prompts(layout.batch_size), layout.pads)
        ]
        if any(replaying):
            inputs["inputs_embeds"] = self._splice(inputs["inputs_embeds"], slot, 1, layout)
        inputs.update(
            self._deepstack_inputs(host_params, 1, prefill=replaying, base_pos=slot, layout=layout)
        )
        return inputs

    def _batch_chunk_inputs(self, host_params, layout, base_write_slot, context_len, chunk_len):
        """One chunk of a chunked prefill: the base inputs plus this chunk's vision rows.

        Everything the VLM adds is indexed by prompt position, so a chunk only has to select
        its window of it: ``_rope_tables`` reads the MRoPE rows at the chunk's positions (and
        1-D RoPE past the prompt, for the right-pad of the last chunk), the image embeddings
        are spliced over the placeholders inside the chunk, and the DeepStack buffers carry
        the feature rows inside it. In a left-padded batch each lane's window is the chunk's
        slots less its own pad.
        """
        self._check_lane_prompts(layout)
        inputs = super()._batch_chunk_inputs(
            host_params, layout, base_write_slot, context_len, chunk_len
        )
        n_real = max(0, min(chunk_len, layout.end_slot - base_write_slot))
        inputs["inputs_embeds"] = self._splice(
            inputs["inputs_embeds"], base_write_slot, n_real, layout
        )
        inputs.update(
            self._deepstack_inputs(
                host_params, chunk_len, prefill=True, base_pos=base_write_slot, layout=layout
            )
        )
        return inputs

    def embed_tokens(self, token_ids: np.ndarray, host_params: dict) -> np.ndarray:  # noqa: D401
        """Token embeddings with the vision embeddings spliced over image placeholders.

        Only a prefill call covers the whole prompt: the batched prefill embeds every
        compiled slot, so it passes the prompt followed by padding; the prompt is unpadded
        lane 0 of a batch of one (slot == position), so the recorded placeholder indices
        line up with the leading rows. Decode feeds one generated text token at a time and
        touches no image row; a chunk and a replayed prompt token splice their own rows, by
        position (see ``_splice``). With row contexts attached (a batch) this is the gather
        alone: each builder splices every lane by position.
        """
        embeds = super().embed_tokens(token_ids, host_params)
        if getattr(self, "_row_prompts", None) is not None:
            return embeds
        prompt = self._prompt
        if prompt is None or prompt.image_embeds is None:
            return embeds
        ids = np.asarray(token_ids).reshape(-1)
        prompt_ids = np.asarray(prompt.input_ids).reshape(-1)
        if ids.size < prompt_ids.size or not np.array_equal(ids[: prompt_ids.size], prompt_ids):
            return embeds  # a decode step or a chunk, not the prompt
        return self._splice(embeds, 0, prompt_ids.size)


class Qwen3VLTextImplementation(Qwen3VLHostMixin, UniformDecoderImplementation):
    """Single-core: host embed (+ image splice) -> device decoder stack -> host lm_head."""

    name = "qwen3vl-metis-opt"
    architecture = "qwen3vl"

    def kernels(self):
        return [
            HostKernel("embedding", params=("embed_weight",)),
            LayerKernel(
                "decode_layer",
                build=make_text_layer_kernel,
                layer_buffers=optimized_decode_layer_buffers,
                phases=("prefill", "decode"),
                shared_inputs=self.shared_inputs,
                state=frozenset({"k_out", "v_out"}),
                enable_buffer_promotion=True,
            ),
            HostKernel("lm_head", params=("final_norm_weight", "embed_weight", "rms_eps")),
        ]


class Qwen3VLMulticoreImplementation(Qwen3VLHostMixin, MulticoreDecoderImplementation):
    """Multicore: the Qwen3 multicore decoder layer (SDPA heads + MLP matmuls sharded).

    The device kernel and its packer are Qwen3's, unchanged. Its host contract differs
    from the single-core one only in an int8 1-head causal mask and one combined
    ``rope_trig`` (sin||cos) instead of four rotary buffers; the multicore ``_trig`` builds
    it from the mixin's MRoPE ``_rope_tables``, and the VLM takes the rest from the mixin.
    """

    name = "qwen3vl-metis-multicore"
    architecture = "qwen3vl"
    spec = QWEN3_SPEC
    layer_build = staticmethod(make_text_layer_kernel_multicore)
    layer_buffers_fn = staticmethod(multicore_layer_buffers)


register_implementation(Qwen3VLTextImplementation())
register_implementation(Qwen3VLMulticoreImplementation())
