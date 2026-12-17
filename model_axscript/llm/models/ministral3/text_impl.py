# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Ministral 3 decoder on Metis (ministral3-metis-opt / ministral3-metis-multicore).

The device side is ``models.llama``'s decoder layer kernel, unchanged: a Ministral 3
decoder is Llama-shaped (RMSNorm, GQA, no QK-Norm, no biases, SwiGLU, head_dim 128).
Everything Ministral 3 adds lives on the host:

  * **YaRN.** The kernel consumes cos/sin tables, which the host builds from the inverse
    frequencies the export carried (``rope_inv_freq``).
  * **The position-based softmax temperature.** HF multiplies Q by
    ``1 + beta * log(1 + floor(pos / period))`` after the rotation. RoPE is linear in
    (cos, sin), so scaling Q's cos and sin tables gives exactly ``temperature * rope(q)``.
    The multicore kernel shares one sin||cos buffer between Q and K, so it refuses a
    context longer than ``period`` (16384), below which the factor is exactly 1.0.
  * **Image embeddings.** ``embed_tokens`` splices the vision tower's merged rows over the
    prompt's ``[IMG]`` positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ...implementation import (
    HostKernel,
    LayerKernel,
    UniformDecoderImplementation,
    register_implementation,
)
from ..llama.multicore_impl import LLAMA_SPEC, llama_layer_buffers, make_llama_layer_kernel
from ..llama.optimized_impl import make_optimized_layer_kernel, optimized_decode_layer_buffers
from ..multicore_layer import MulticoreDecoderImplementation
from .helpers import attention_temperature

PWORD = 64


@dataclass
class Ministral3Prompt:
    """The current multimodal prompt, set for the duration of one generation."""

    #: token ids of the full prompt ([IMG] placeholders included).
    input_ids: np.ndarray
    #: indices of the [IMG] tokens, in order.
    image_positions: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    #: (num_image_tokens, hidden) merged vision embeddings for those positions.
    image_embeds: np.ndarray | None = None


def _text_view(bundle):
    """A bundle whose ``config`` is the TEXT sub-config.

    A VLM bundle's config is nested; the weights Llama's packers read are keyed by
    ".layers.<i>." and so already select the decoder (the vision blocks are ``blocks``).
    """
    return replace(bundle, config=bundle.config["text"])


def make_text_layer_kernel(config, ctx_len: int, phase: str, batch_size: int = 1):
    """The single-core decoder layer kernel: Llama's, built from the text sub-config."""
    return make_optimized_layer_kernel(config.text, ctx_len, phase, batch_size=batch_size)


def make_text_layer_kernel_multicore(
    config,
    ctx_len: int,
    phase: str,
    chunk_len: int | None = None,
    cores: int = 1,
    batch_size: int = 1,
):
    """The multicore decoder layer kernel: Llama's, built from the text sub-config.

    The signature carries ``chunk_len``/``cores``/``batch_size`` because ``_compile_phase``
    forwards them by inspecting it.
    """
    return make_llama_layer_kernel(
        config.text, ctx_len, phase, chunk_len=chunk_len, cores=cores, batch_size=batch_size
    )


def text_layer_buffers(bundle, spec, layer):
    """Llama's single-core packer, over the text half of a Ministral 3 bundle."""
    return optimized_decode_layer_buffers(_text_view(bundle), spec, layer)


def multicore_layer_buffers(bundle, spec, layer):
    """Llama's multicore packer, over the text half of a Ministral 3 bundle."""
    return llama_layer_buffers(_text_view(bundle), spec, layer)


class Ministral3HostMixin:
    """The host half of the decoder: YaRN tables, the Q temperature, the image splice."""

    #: The rotary tables read the YaRN parameters pinned on the instance (`set_rope_params`).
    reuse_rope_tables = False

    #: Llama's kernels carry a batch axis, and every per-request input below is per lane: each
    #: row splices its own request's image rows (`set_row_prompts`, `bind_rows`), and the
    #: YaRN tables and the Q temperature follow each lane's own positions.
    supports_batching = True

    #: One prompt context per request row of a batch (None: a row without a picture), and the
    #: request row each lane of the next calls carries. Unset, lane 0 takes ``_prompt`` (the
    #: batch-1 seam, `set_prompt`).
    _row_prompts: list | None = None
    _bound_rows: tuple[int, ...] | None = None

    def __init__(self) -> None:
        self._prompt: Ministral3Prompt | None = None
        self._rope: dict | None = None

    # --- prompt context ------------------------------------------------------------
    # The registry hands out one instance, so one generation at a time per process.

    def set_prompt(self, prompt: Ministral3Prompt | None) -> None:
        self._prompt = prompt

    def set_row_prompts(self, rows) -> None:
        """Attach (or clear, with None) every request row's prompt context for a batch.

        Entry r is row r's `Ministral3Prompt` (its [IMG] positions and vision rows), or None
        for a row with nothing to splice. Binds every row to its own lane until `bind_rows`
        says otherwise.
        """
        if rows is None:
            self._row_prompts, self._bound_rows = None, None
            return
        self._row_prompts = list(rows)
        self._bound_rows = tuple(range(len(self._row_prompts)))

    def bind_rows(self, rows) -> None:
        self._bound_rows = tuple(int(r) for r in rows)

    def _lane_prompts(self, lanes: int) -> list:
        """The prompt context each lane of a ``lanes``-wide call splices from."""
        bound = self._bound_rows or tuple(range(lanes))
        return [self._row_prompts[bound[b]] if b < len(bound) else None for b in range(lanes)]

    def prompt(self) -> Ministral3Prompt:
        if self._prompt is None:
            raise RuntimeError(
                "no prompt context set; call set_prompt() (pipeline.Ministral3Pipeline does) "
                "before generating: the image embeddings live there"
            )
        return self._prompt

    # --- rotary parameters ---------------------------------------------------------

    def set_rope_params(self, inv_freq, beta: float, period: int) -> None:
        """Pin the YaRN frequencies + temperature (normally read off the artifact)."""
        self._rope = {
            "inv_freq": np.asarray(inv_freq, dtype=np.float64).reshape(-1),
            "beta": float(beta),
            "period": int(period),
        }

    def _adopt_rope_params(self, host_params: dict) -> None:
        """Take the rotary parameters off the artifact's host params, on every call.

        The YaRN temperature has no ``_rope_tables`` argument, so it and the frequencies
        are adopted together here (``inv_freq`` carries the same values). The registry hands
        out one instance per process, so a second artifact must replace the first one's tables;
        only host params without them fall back to what ``set_rope_params`` pinned.
        """
        if "rope_inv_freq" not in host_params and self._rope is not None:
            return
        if "rope_inv_freq" not in host_params:
            raise KeyError(
                "this artifact carries no rope_inv_freq: it predates the Ministral 3 "
                "export (or was built for another architecture). Rebuild it."
            )
        self.set_rope_params(
            host_params["rope_inv_freq"],
            float(host_params.get("attn_temperature_beta", 0.0)),
            int(host_params.get("attn_temperature_period", 0)),
        )

    def _rope_tables(self, positions, head_dim: int, rope_theta: float, inv_freq=None):
        """YaRN cos/sin for one or more positions, x64-packed (1, n_pos, rope_pw, 64).

        ``rope_theta`` is unused: the exported frequencies already include the YaRN ramp.
        """
        if self._rope is None:
            raise RuntimeError(
                "rotary parameters not set: call set_rope_params(), or drive this "
                "implementation through its _batch_*_inputs hooks (which read them off "
                "the artifact's host params)"
            )
        inv_freq = self._rope["inv_freq"]
        if inv_freq.size != head_dim // 2:
            raise ValueError(
                f"rope_inv_freq has {inv_freq.size} frequencies but head_dim {head_dim} "
                f"needs {head_dim // 2}"
            )
        if (head_dim // 2) % PWORD:
            raise ValueError(f"head_dim/2 must be a multiple of {PWORD}, got {head_dim}")
        pos = np.atleast_1d(np.asarray(positions, dtype=np.float64))
        angles = pos[:, None] * inv_freq[None, :]
        rope_pw = (head_dim // 2) // PWORD
        cos = np.cos(angles).astype(np.float32).reshape(1, pos.size, rope_pw, PWORD)
        sin = np.sin(angles).astype(np.float32).reshape(1, pos.size, rope_pw, PWORD)
        return cos, sin

    def _temperature(self, positions) -> np.ndarray:
        """The softmax temperature at (lanes, n) positions (or n for one lane), shaped to scale
        a (lanes, n, rope_pw, 64) rotary table lane by lane."""
        params = self._rope or {}
        beta, period = params.get("beta", 0.0), params.get("period", 0)
        pos = np.asarray(positions)
        pos = pos.reshape(1, -1) if pos.ndim < 2 else pos
        if not beta or not period:
            return np.ones((*pos.shape, 1, 1), dtype=np.float32)
        scale = attention_temperature(pos, beta, period)
        return scale.astype(np.float32).reshape(*pos.shape, 1, 1)

    # --- host hooks ----------------------------------------------------------------

    def _fold_temperature(self, inputs: dict, positions) -> dict:
        """Scale Q's rotary tables by the position-based temperature, in place.

        ``rope(q) * t == q * (t*cos) + rotate_half(q) * (t*sin)``. K is left alone; a kernel
        that shares one rotary buffer between Q and K is refused here when ``t != 1``.
        """
        temperature = self._temperature(positions)
        if not np.any(temperature != 1.0):
            return inputs
        if "q_rope_cos" not in inputs:
            raise NotImplementedError(
                f"position {int(np.max(positions))} needs a softmax temperature of "
                f"{float(temperature.max()):.4f} on Q alone, and this implementation's "
                "kernel shares one rotary buffer between Q and K. Use ministral3-metis-opt "
                "for a context past the temperature's period."
            )
        for name in ("q_rope_cos", "q_rope_sin"):
            inputs[name] = np.ascontiguousarray(inputs[name] * temperature)
        return inputs

    def _splice(self, embeds: np.ndarray, base_position: int, count: int) -> np.ndarray:
        """Write the vision rows falling in ``[base_position, base_position + count)``.

        Indexed by absolute prompt position, so one call serves the full prefill, a
        chunked-prefill chunk, and the token-by-token replay of a decode-only artifact.
        """
        prompt = self._prompt
        if prompt is None or prompt.image_embeds is None:
            return embeds
        positions = np.asarray(prompt.image_positions, dtype=np.int64)
        inside = (positions >= base_position) & (positions < base_position + count)
        if not inside.any():
            return embeds
        rows = np.asarray(prompt.image_embeds, dtype=np.float32)[inside]
        embeds[0, positions[inside] - base_position] = rows.reshape(rows.shape[0], -1, PWORD)
        return np.ascontiguousarray(embeds)

    def _splice_lanes(self, embeds: np.ndarray, layout, query_slots) -> np.ndarray:
        """Write each lane's own request's vision rows over its [IMG] slots in this call.

        A lane's slot holds the token at its position in the conversation (the slot less the
        lane's left pad), so the k-th [IMG] of its prompt lands wherever the pad puts it. A
        pad slot's position is negative and a decode step's lies past the prompt, so neither
        takes a row; the prompt replay of a decode-only artifact does.
        """
        slots = np.atleast_1d(np.asarray(query_slots)).reshape(-1)
        out = None
        for lane, prompt in enumerate(self._lane_prompts(layout.batch_size)):
            if prompt is None or prompt.image_embeds is None:
                continue
            where = np.asarray(prompt.image_positions, dtype=np.int64)
            position = slots - layout.pads[lane]
            hit = np.isin(position, where)
            if not hit.any():
                continue
            out = np.array(embeds, dtype=np.float32) if out is None else out
            rows = np.asarray(prompt.image_embeds, dtype=np.float32)[
                np.searchsorted(where, position[hit])
            ]
            out[lane, hit] = rows.reshape(rows.shape[0], -1, PWORD)
        return embeds if out is None else np.ascontiguousarray(out)

    def _spliced(self, embeds, layout, query_slots, base_position: int, count: int):
        """The batch-1 splice (`set_prompt`) unless a batch's row prompts are set."""
        if self._row_prompts is None:
            return self._splice(embeds, base_position, count)
        return self._splice_lanes(embeds, layout, query_slots)

    # Every lane's temperature follows its own RoPE positions (which a left pad decouples
    # from the cache slot); the image rows follow each lane's own prompt.

    def _check_lane_prompts(self, layout) -> None:
        """Refuse a lane whose ids are not its bound row's prompt (prefill and chunks only).

        A row's image positions index ITS prompt, so a lane carrying other ids would take that
        row's image rows at the wrong slots, silently. A continuation's layout holds only the
        turn's delta, and a split decode step's is a placeholder, so neither is checked.
        """
        if self._row_prompts is None or layout.base_slot:
            return
        for lane, prompt in enumerate(self._lane_prompts(layout.batch_size)):
            if prompt is None:
                continue
            ids = np.asarray(prompt.input_ids).reshape(-1)
            if not np.array_equal(ids, np.asarray(layout.prompts[lane])):
                raise ValueError(
                    f"lane {lane} carries {len(layout.prompts[lane])} tokens that are not the "
                    f"{ids.size}-token prompt of the request row bound to it: its image rows "
                    "would land on the wrong slots. Pass each row's own prompt ids, in "
                    "set_row_prompts' order."
                )

    def _batch_prefill_inputs(self, host_params, layout, context_len):
        self._adopt_rope_params(host_params)
        self._check_lane_prompts(layout)
        inputs = super()._batch_prefill_inputs(host_params, layout, context_len)
        slots = np.arange(context_len)
        inputs["inputs_embeds"] = self._spliced(
            inputs["inputs_embeds"], layout, slots, 0, context_len
        )
        return self._fold_temperature(inputs, layout.positions(slots))

    def _batch_chunk_inputs(self, host_params, layout, base_write_slot, context_len, chunk_len):
        self._adopt_rope_params(host_params)
        self._check_lane_prompts(layout)
        inputs = super()._batch_chunk_inputs(
            host_params, layout, base_write_slot, context_len, chunk_len
        )
        slots = np.arange(base_write_slot, base_write_slot + chunk_len)
        inputs["inputs_embeds"] = self._spliced(
            inputs["inputs_embeds"], layout, slots, base_write_slot, chunk_len
        )
        return self._fold_temperature(inputs, layout.positions(slots))

    def _batch_step_inputs(self, host_params, token_ids, slot, layout, context_len):
        self._adopt_rope_params(host_params)
        inputs = super()._batch_step_inputs(host_params, token_ids, slot, layout, context_len)
        # A no-op during decode; not during the prompt replay of a decode-only artifact.
        slots = np.array([slot])
        inputs["inputs_embeds"] = self._spliced(inputs["inputs_embeds"], layout, slots, slot, 1)
        return self._fold_temperature(inputs, layout.positions(slots))


class Ministral3TextImplementation(Ministral3HostMixin, UniformDecoderImplementation):
    """Single-core: host embed (+ image splice) -> device decoder stack -> host lm_head."""

    name = "ministral3-metis-opt"
    architecture = "ministral3"

    def kernels(self):
        return [
            HostKernel("embedding", params=("embed_weight",)),
            LayerKernel(
                "decode_layer",
                build=make_text_layer_kernel,
                layer_buffers=text_layer_buffers,
                phases=("prefill", "decode"),
                shared_inputs=self.shared_inputs,
                state=frozenset({"k_out", "v_out"}),
                enable_buffer_promotion=True,
            ),
            HostKernel("lm_head", params=("final_norm_weight", "embed_weight", "rms_eps")),
        ]


class Ministral3MulticoreImplementation(Ministral3HostMixin, MulticoreDecoderImplementation):
    """Multicore: Llama's multicore decoder layer (SDPA heads + the MLP matmuls sharded).

    Its single ``rope_trig`` (sin||cos) buffer is shared by Q and K, so the Q temperature
    cannot be folded in; only contexts where the temperature is 1 are built.
    """

    name = "ministral3-metis-multicore"
    architecture = "ministral3"
    spec = LLAMA_SPEC
    layer_build = staticmethod(make_text_layer_kernel_multicore)
    layer_buffers_fn = staticmethod(multicore_layer_buffers)

    def codegen_jobs(self, model_config, config):
        """Refuses a context past the temperature's period, on every compile route.

        ``compile`` and the parallel eval path both reach codegen through here, and the
        config is the bundle's own, so a misspelt host scalar cannot let a build through.
        """
        text = model_config.text
        self._check_temperature_is_identity(
            text.attn_temperature_beta,
            text.rope_original_max_position_embeddings,
            int(config.context_len),
        )
        return super().codegen_jobs(model_config, config)

    @staticmethod
    def _check_temperature_is_identity(beta: float, period: int, context_len: int) -> None:
        if beta and period and context_len > period:
            raise NotImplementedError(
                f"context_len {context_len} exceeds the position-based softmax "
                f"temperature's period ({period}), where the temperature stops being 1, "
                "and this multicore kernel shares one rotary buffer between Q and K, so it "
                "cannot carry a Q-only scale. Build with a context up to the period, or use "
                "ministral3-metis-opt (which folds the temperature into Q's own tables)."
            )

    def _trig(self, positions, host_params):
        """YaRN tables as the multicore kernel's sin||cos buffer; refuses past the period."""
        self._adopt_rope_params(host_params)
        params = self._rope or {}
        self._check_temperature_is_identity(
            params.get("beta", 0.0), params.get("period", 0), int(np.max(positions)) + 1
        )
        return super()._trig(positions, host_params)


register_implementation(Ministral3TextImplementation())
register_implementation(Ministral3MulticoreImplementation())
