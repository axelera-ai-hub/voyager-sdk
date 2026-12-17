# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""LFM3-VL decoder on Metis (registered as lfm3vl-metis-opt).

The decoder IS the LFM3 decoder, so its three layer kinds (conv, full_attention,
sliding_attention, the last bound to its own band mask and RoPE tables through input
aliases), its packers and its host tables come from ``lfm3-metis-opt``. What lfm2vl's text
implementation adds for a VLM (the nested ``{"text", "vision"}`` config and the splice of
the image rows into ``inputs_embeds`` at their absolute positions) is inherited from it.
"""

from __future__ import annotations

from ...implementation import prefill_rungs, register_implementation
from ..lfm2vl.text_impl import FULL_PREFILL_GRAPH, Lfm2VlTextImplementation, _rebuild, _text_view
from ..lfm3.optimized_impl import (
    Lfm3OptimizedImplementation,
    attention_layer_buffers,
    conv_layer_buffers,
    make_attention_layer_kernel_multicore,
    make_conv_layer_kernel_multicore,
)


def make_vl_attention_kernel(
    config, ctx_len, phase, chunk_len=None, cores: int = 1, batch_size: int = 1
):
    """LFM3's attention layer kernel (both attention kinds), from the text sub-config."""
    return make_attention_layer_kernel_multicore(
        config.text, ctx_len, phase, chunk_len=chunk_len, cores=cores, batch_size=batch_size
    )


def make_vl_conv_kernel(
    config, ctx_len, phase, chunk_len=None, cores: int = 1, batch_size: int = 1
):
    """LFM3's conv layer kernel, from the text sub-config."""
    return make_conv_layer_kernel_multicore(
        config.text, ctx_len, phase, chunk_len=chunk_len, cores=cores, batch_size=batch_size
    )


def vl_attention_layer_buffers(bundle, spec, layer):
    return attention_layer_buffers(_text_view(bundle), spec, layer)


def vl_conv_layer_buffers(bundle, spec, layer):
    return conv_layer_buffers(_text_view(bundle), spec, layer)


class Lfm3VlTextImplementation(Lfm2VlTextImplementation, Lfm3OptimizedImplementation):
    """Host embed (+ image splice) -> the LFM3 device stack -> host lm_head.

    The MRO puts lfm2vl's prompt context and splice hooks first and LFM3's kinds, masks,
    RoPE tables and window remainder after them.
    """

    name = "lfm3vl-metis-opt"
    architecture = "lfm3vl"
    #: Every kind takes batch_size (the LFM3 builders, with the conv's pad mask), and lfm2vl's
    #: splice is per lane. d1 inherits it.
    supports_batching = True
    #: No split build (prefill 1, decode N): it is not measured on chip, and the prefill width
    #: rungs would compile at the decode width. The VLM door and the report refuse it before
    #: anything is calibrated; `_phases` is the last guard.
    supports_split_batch = False

    def _phases(self, kernel, config):
        if getattr(config, "split_batch", False) and not self.supports_split_batch:
            raise ValueError(
                f"{self.name} refuses a split batch (prefill {config.prefill_batch_size}, "
                f"decode {config.decode_batch_size}): only the uniform build is measured on "
                f"chip. Build a uniform batch (--batch-size N) instead."
            )
        return super()._phases(kernel, config)

    def layer_kernels(self, model_config):
        base = Lfm3OptimizedImplementation.layer_kernels(self, model_config.text)
        adapters = {
            "full_attention": (make_vl_attention_kernel, vl_attention_layer_buffers),
            "sliding_attention": (make_vl_attention_kernel, vl_attention_layer_buffers),
            "conv": (make_vl_conv_kernel, vl_conv_layer_buffers),
        }
        phases = ("prefill", FULL_PREFILL_GRAPH, "decode")
        # `_rebuild` replaces only these fields, so the sliding kind keeps its input aliases.
        return {
            kind: _rebuild(base[kind], build=build, layer_buffers=buffers, phases=phases)
            for kind, (build, buffers) in adapters.items()
        }

    def select_prefill(
        self, n_tokens, chunk_len, context_len, available=(), batch_size=1, **layout
    ) -> int | None:
        """The cheapest width by `plan_prefill_width`, among the artifact's width rungs, its
        ``prefill`` chunk and its whole-context graph.

        Not lfm2vl's `plan_prefill`: that one costs a chunked remainder as decode replay, and
        LFM3 takes a remainder of `min_padded_remainder` or more as one padded chunk. A
        whole-context graph is ``prefill`` itself on an unchunked artifact and
        ``prefill_full`` beside a chunked one; recorded for `_prefill_graph_name`.
        """
        available = set(available)
        widths = [*prefill_rungs(available)]
        if chunk_len:
            widths.append(chunk_len)
        if not chunk_len or FULL_PREFILL_GRAPH in available:
            widths.append(None)
        planned = self.plan_prefill_width(n_tokens, widths, context_len, batch_size, **layout)
        full = planned is None and FULL_PREFILL_GRAPH in available
        self._prefill_graph = FULL_PREFILL_GRAPH if full else "prefill"
        return planned


class Lfm3VlD1TextImplementation(Lfm3VlTextImplementation):
    """The LFM3-VL decoder as d1 reads it (registered as lfm3vl-d1-metis-opt).

    d1 answers a question from one prefill call over its row, and its full-attention layers
    read that row in both directions: every query sees every real token. The device
    graph is lfm3vl-metis-opt's; only the full-attention mask differs. The sliding-window
    layers keep their causal band.
    """

    name = "lfm3vl-d1-metis-opt"

    def select_prefill(
        self, n_tokens, chunk_len, context_len, available=(), batch_size=1, **layout
    ) -> int | None:
        """The narrowest width rung that holds the whole row, else the full-context graph.

        A row is read in both directions, so it must go in as ONE call from slot 0: no chunk
        can see the chunks after it. The narrowest such call is the cheapest, whatever the
        ``layout`` (one call has no remainder to widen).
        """
        fits = [width for width in prefill_rungs(available) if width >= n_tokens]
        return min(fits) if fits else None

    #: The whole-row mask ends at the prompt's last slot, so it repeats only for a prompt of the
    #: same length: it is built per call (its RoPE tables are still kept).
    mask_layout_fields = ("pads", "key_shifts", "end_slot")
    reuse_masks = False

    def _mask_inputs(self, query_slots, layout, host_params, context_len):
        inputs = super()._mask_inputs(query_slots, layout, host_params, context_len)
        if query_slots[0] != 0 or len(query_slots) < layout.end_slot:
            raise ValueError(
                f"{self.name} reads a row in both directions, so the whole row must go in as "
                f"one call from slot 0; slots {query_slots[0]}..{query_slots[-1]} do not hold "
                f"its {layout.end_slot}"
            )
        inputs["attn_mask"] = row_mask(
            inputs["attn_mask"], layout.pads, layout.end_slot, layout.key_shifts
        )
        return inputs


def row_mask(causal, pads, end_slot, key_shifts=()):
    """The head-broadcast mask with every query seeing the keys [pad, end_slot) of its row,
    each moved by the row's key shift (`BatchLayout.key_shifts`).

    ``causal`` is (batch, 1, n_queries, context_len // 64, 64) as make_batched_causal_mask
    builds it; the result keeps its dtype and its masked value (-127 in int8, the large
    negative in float).
    """
    import numpy as np

    from ...host_inputs import _MASK_NEG

    masked = np.int8(-127) if causal.dtype == np.int8 else causal.dtype.type(_MASK_NEG)
    keys = np.arange(causal.shape[-2] * 64).reshape(causal.shape[-2], 64)
    pads = np.atleast_1d(np.asarray(pads)).reshape(-1, 1, 1, 1, 1)
    shifts = np.asarray(key_shifts or 0, dtype=np.int64).reshape(-1, 1, 1, 1, 1)
    seen = (keys >= pads + shifts) & (keys < int(end_slot) + shifts)
    return np.where(np.broadcast_to(seen, causal.shape), causal.dtype.type(0), masked)


register_implementation(Lfm3VlTextImplementation())
register_implementation(Lfm3VlD1TextImplementation())
