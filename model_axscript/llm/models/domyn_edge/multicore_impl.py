# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Domyn Edge on the Qwen3 multicore kernel: two layer kinds told apart by their host inputs."""

from dataclasses import replace
from functools import partial

import numpy as np

from ...implementation import HostKernel, LayerKernel, register_implementation
from ..multicore_layer import PWORD, ModelSpec
from ..qwen3.multicore_impl import (
    Qwen3MulticoreImplementation,
    make_qwen3_layer_kernel,
    qwen3_layer_buffers,
)

SPEC = ModelSpec(has_qk_norm=True, sandwich_norms=True, axq_mlp=True)
KINDS = {
    "sliding": (3, {"attn_mask": "swa_mask"}),
    "full": (1, {"rope_trig": "nope_trig"}),
}


def _build(kind, config, ctx_len, phase, chunk_len=None, cores=1, generation=None, batch_size=1):
    layers, names = KINDS[kind]
    if kind == "full":
        config = replace(config, head_dim=config.full_head_dim)
    return make_qwen3_layer_kernel(
        config,
        ctx_len,
        phase,
        chunk_len,
        cores,
        layers_per_kernel=layers,
        generation=generation,
        batch_size=batch_size,
        spec=SPEC,
        input_names=names,
    )


def sliding_mask(causal, query_slots, window):
    """``causal`` with every key more than ``window`` slots behind its query masked."""
    slots = np.atleast_1d(np.asarray(query_slots)).reshape(-1)
    far = slots[:, None] - np.arange(causal.shape[-2] * PWORD) > window
    return np.where(far.reshape(1, 1, slots.size, -1, PWORD), np.int8(-127), causal)


def _layer_view(bundle, layer):
    """The bundle with this layer's head_dim, a 64-wide head's channels scattered design-P."""
    import torch

    from ..llama.naive_impl import _interleave_indices, _pad_axis

    c = bundle.config
    d = c["head_dim"] if c["layer_types"][layer] == "sliding" else c["full_head_dim"]
    view = replace(bundle, host_scalars={**bundle.host_scalars, "head_dim": d})
    if d % (2 * PWORD) == 0:
        return view
    q, kv = c["num_attention_heads"], c["num_key_value_heads"]
    heads = {"q_proj": q, "k_proj": kv, "v_proj": kv, "o_proj": q}

    def scatter(t, n=1, axis=0):
        idx = _interleave_indices(n, d, 2 * PWORD)
        return _pad_axis(torch.as_tensor(t), idx, n * 2 * PWORD, axis)

    tag = f".layers.{layer}."
    linear = dict(bundle.linear)
    for path, p in bundle.linear.items():
        n = heads.get(path.rsplit(".", 1)[-1])
        if tag not in path or n is None:
            continue
        if path.endswith("o_proj"):
            linear[path] = {
                **p,
                "w": scatter(p["w"], n, 1),
                **{f: scatter(p[f], n) for f in ("qs", "qz")},
            }
        else:
            linear[path] = {**p, **{f: scatter(p[f], n) for f in ("w", "dz", "ds")}}
    norm = {k: scatter(v) if tag in k and v.numel() == d else v for k, v in bundle.norm.items()}
    sdpa = dict(bundle.sdpa)
    for path, v in bundle.sdpa.items():
        if tag in path:
            per_channel = [f for f in ("qs_q", "qs_k") if torch.as_tensor(v[f]).numel() == d]
            sdpa[path] = {**v, **{f: scatter(v[f]) for f in per_channel}}
    return replace(view, linear=linear, norm=norm, sdpa=sdpa)


def _layer_buffers(bundle, spec, layer):
    return qwen3_layer_buffers(_layer_view(bundle, layer), spec, layer)


class DomynEdgeMulticoreImplementation(Qwen3MulticoreImplementation):
    name = "domyn-edge-multicore"
    architecture = "domyn_edge"
    spec = SPEC
    shared_inputs = Qwen3MulticoreImplementation.shared_inputs | {"swa_mask", "nope_trig"}
    # The AxQ MLP stages every prefill row in L1 (ops/axq_mlp._Stream): 128 rows fit beside the
    # 9728-wide weight slot, 512 (a uniform batch of 4 at the 128 chunk) do not.
    max_prefill_rows = 128
    # Its own layer kernels (partial(_build, kind)) take neither quant recipe option.
    two_plane_softmax_generations = frozenset()
    per_token_down_proj_generations = frozenset()

    def kernels(self):
        base = super().kernels()
        (layer,) = [k for k in base if isinstance(k, LayerKernel)]
        inputs = Qwen3MulticoreImplementation.shared_inputs
        return [k for k in base if isinstance(k, HostKernel)] + [
            replace(
                layer,
                name=kind,
                build=partial(_build, kind),
                layer_buffers=_layer_buffers,
                shared_inputs=frozenset(names.get(n, n) for n in inputs),
            )
            for kind, (_, names) in KINDS.items()
        ]

    def layer_kernels(self, model_config):
        return {k.name: k for k in self.kernels() if isinstance(k, LayerKernel)}

    def layer_kinds(self, model_config):
        return list(model_config.layer_types)

    def _rope_tables(self, positions, head_dim, rope_theta, inv_freq=None):
        half = head_dim // 2
        pos = np.atleast_1d(np.asarray(positions, np.float64))
        angles = pos[:, None] * rope_theta ** (-2.0 * np.arange(half) / head_dim)
        cos, sin = np.zeros((2, 1, pos.size, 1, PWORD), np.float32)
        cos[0, :, 0, :half], sin[0, :, 0, :half] = np.cos(angles), np.sin(angles)
        return cos, sin

    def _batch_inputs(
        self, host_params, layout, query_slots, context_len, base_write_slot, ids=None
    ):
        inputs = super()._batch_inputs(
            host_params, layout, query_slots, context_len, base_write_slot, ids
        )
        window = int(host_params["sliding_window"])
        inputs["swa_mask"] = sliding_mask(inputs["attn_mask"], query_slots, window)
        b, n = inputs["rope_trig"].shape[:2]
        half = np.zeros(
            (b, n, int(host_params["full_head_dim"]) // (2 * PWORD), PWORD), np.float32
        )
        inputs["nope_trig"] = np.concatenate([half, half + 1], axis=2)
        return inputs


register_implementation(DomynEdgeMulticoreImplementation())
