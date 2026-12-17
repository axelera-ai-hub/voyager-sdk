# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Domyn Edge: the Qwen3 decoder with sliding-window and full-attention layers."""

import dataclasses

import numpy as np
import torch
import torch.nn as nn

from ...axq import AxQLinear, AxQPolicy, convert_to_axq, quantize_weights
from ...modules import RMSNorm, RotaryEmbedding
from ...quant import quantize_model
from ..architecture import register_architecture
from ..qwen3.qwen3 import (
    Qwen3Architecture,
    Qwen3Config,
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    smoothquant_groups,
)

SLIDING, FULL = "sliding", "full"


@dataclasses.dataclass
class DomynEdgeConfig(Qwen3Config):
    full_head_dim: int = 256
    sliding_window: int = 1024
    layer_types: tuple = ()

    @classmethod
    def from_hf_dict(cls, cfg: dict) -> "DomynEdgeConfig":
        sliding = [p == "rope" for p in cfg["position_layers"]]
        kinds = {
            s: {
                (h, *w)
                for t, h, w in zip(sliding, cfg["head_sizes"], cfg["window_sizes"])
                if t == s
            }
            for s in (True, False)
        }
        if len(kinds[True]) != 1 or len(kinds[False]) != 1:
            raise ValueError(f"one head size and window per layer kind, got {kinds}")
        ((head_dim, window, right),), ((full_head_dim, full_left, full_right),) = kinds.values()
        if window < 0 or full_left >= 0 or right or full_right:
            raise ValueError(
                "only causal RoPE sliding layers and NoPE full layers are implemented"
            )
        return dataclasses.replace(
            super().from_hf_dict({**cfg, "head_dim": head_dim}),
            full_head_dim=full_head_dim,
            sliding_window=window,
            layer_types=tuple(SLIDING if s else FULL for s in sliding),
        )


class DomynEdgeDecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config: DomynEdgeConfig, sliding: bool) -> None:
        if not sliding:
            config = dataclasses.replace(config, head_dim=config.full_head_dim)
        super().__init__(config)
        self.sliding = sliding
        q_norm = self.self_attn.q_norm
        del q_norm.weight
        q_norm.register_buffer("weight", torch.ones(config.head_dim), persistent=False)
        self.post_attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, cos, sin, attention_mask):
        h = self.self_attn(self.input_layernorm(hidden_states), cos, sin, attention_mask)
        hidden_states = hidden_states + self.post_attn_norm(h)
        h = self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states + self.post_ffn_norm(h)


class DomynEdgeModel(nn.Module):
    def __init__(self, config: DomynEdgeConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            DomynEdgeDecoderLayer(config, t == SLIDING) for t in config.layer_types
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(
            config.head_dim, config.max_position_embeddings, config.rope_theta
        )

    def forward(self, input_ids, position_ids=None):
        seq_len, device = input_ids.shape[1], input_ids.device
        hidden_states = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        rope = self.rotary_emb(position_ids)
        trig_shape = (*position_ids.shape, self.config.full_head_dim)
        nope = torch.ones(trig_shape, device=device), torch.zeros(trig_shape, device=device)
        i = torch.arange(seq_len, device=device)
        dist = i[:, None] - i[None, :]
        neg = torch.finfo(hidden_states.dtype).min
        full = torch.zeros(seq_len, seq_len, dtype=hidden_states.dtype, device=device)
        full = full.masked_fill(dist < 0, neg)[None, None]
        window = full.masked_fill(dist > self.config.sliding_window, neg)
        for layer in self.layers:
            cos, sin = rope if layer.sliding else nope
            hidden_states = layer(hidden_states, cos, sin, window if layer.sliding else full)
        return self.norm(hidden_states)


class DomynEdgeForCausalLM(Qwen3ForCausalLM):
    config_cls = DomynEdgeConfig
    model_cls = DomynEdgeModel
    renames = (
        ("pre_attention_norm", "input_layernorm"),
        ("pre_feedforward_norm", "post_attention_layernorm"),
        ("post_attention_norm", "post_attn_norm"),
        ("post_feedforward_norm", "post_ffn_norm"),
        (".attention.", ".self_attn."),
        (".feedforward.", ".mlp."),
    )


class DomynEdgeArchitecture(Qwen3Architecture):
    name = "domyn_edge"

    def load_pretrained(self, repo_id, **kwargs):
        return DomynEdgeForCausalLM.from_pretrained(repo_id, **kwargs)

    def config_from_dict(self, data):
        return DomynEdgeConfig(**data)

    def quantize(self, model, calibration, *, smooth_alpha=0.8, qk_alpha=0.5):
        convert_to_axq(model, AxQPolicy([(r"\.mlp\.(gate|up|down)_proj$", "AxQ8_H")]))
        groups = [g for g in smoothquant_groups(model) if not isinstance(g[0], AxQLinear)]
        quantize_model(
            model, calibration, groups=groups, smooth_alpha=smooth_alpha, qk_alpha=qk_alpha
        )
        quantize_weights(model)

    def export_host_io(self, model):
        c = model.config
        return {
            **super().export_host_io(model),
            "sliding_window": np.int64(c.sliding_window),
            "full_head_dim": np.int64(c.full_head_dim),
        }


register_architecture(DomynEdgeArchitecture())
