# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Self-contained LFM3 reference in PyTorch, built on the LFM2 reference.

LFM3 keeps LFM2's hybrid decoder (short-conv token mixers with grouped-query attention
layers between them, a SwiGLU channel mixer on every block) and changes five things:

- A third layer type, ``sliding_attention``: the same attention block, but each query sees
  only the last ``sliding_window`` keys (itself included), with its own RoPE (full rotation,
  ``swa_rope_theta``).
- Partial RoPE on the ``full_attention`` layers, in the zero-tail form: the first
  ``partial_rotary_factor * head_dim / 2`` frequencies follow the full-head progression and
  the rest are zero, so their dimensions pass through unrotated.
- A head-wise output gate: ``head_gate`` maps the attention input to one logit per query
  head, and ``sigmoid`` of it scales that head's output before the output projection. The
  checkpoint calls it ``gate_proj``; it is renamed here because the layer's SwiGLU already
  owns that name and the packer keys linears by their leaf name.
- Sandwich norm: ``post_operator_norm`` on the mixer output and ``post_ffn_norm`` on the
  MLP output, each before its residual add.
- A wider conv (``conv_L_cache`` 7 against LFM2's 3) and an MLP width taken from the
  checkpoint as is (no ``block_auto_adjust_ff_dim`` rounding).

The checkpoint's ``o_proj`` / ``q_norm`` / ``k_norm`` are renamed onto LFM2's ``out_proj`` /
``q_layernorm`` / ``k_layernorm``, so the LFM2 packers and observers apply unchanged.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from ...host_inputs import rope_inv_freq
from ...modules import RMSNorm, RotaryEmbedding, SwiGLUMLP, apply_rotary_pos_emb, repeat_kv
from ...quant import QuantLinear
from ..architecture import register_architecture
from ..lfm2.lfm2 import (
    LFM2Config,
    Lfm2Architecture,
    Lfm2Attention,
    Lfm2ForCausalLM,
    Lfm2ShortConv,
    _quant_linear_kwargs,
)
from ..lfm2.lfm2 import _remap_hf_key as _lfm2_remap_hf_key


@dataclass
class LFM3Config(LFM2Config):
    """Hyperparameters for an LFM3 model. Defaults match LiquidAI/LFM3-1.7B."""

    vocab_size: int = 128_000
    hidden_size: int = 2048
    intermediate_size: int = 7680
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    full_attn_idxs: tuple[int, ...] = (2, 6, 10, 14, 18, 22)
    swa_idxs: tuple[int, ...] = (4, 8, 12, 16, 20)
    conv_L_cache: int = 7
    # LFM3's MLP uses intermediate_size as is.
    block_auto_adjust_ff_dim: bool = False
    max_position_embeddings: int = 262_144
    rope_theta: float = 1_000_000.0
    partial_rotary_factor: float = 0.5
    swa_rope_theta: float = 10_000.0
    sliding_window: int = 256

    def layer_type(self, layer_idx: int) -> str:
        """'full_attention', 'sliding_attention' or 'conv'."""
        if layer_idx in self.full_attn_idxs:
            return "full_attention"
        if layer_idx in self.swa_idxs:
            return "sliding_attention"
        return "conv"

    @classmethod
    def from_hf_dict(cls, cfg: dict) -> "LFM3Config":
        """Builds an LFM3Config from a HuggingFace config.json dict."""
        # What the device kernels implement; anything else would be read silently wrong.
        if not cfg.get("use_sandwich_norm", True):
            raise ValueError("lfm3 supports only use_sandwich_norm=true checkpoints")
        types = cfg["layer_types"]
        unknown = set(types) - {"conv", "full_attention", "sliding_attention"}
        if unknown:
            raise ValueError(f"lfm3 does not implement layer types {sorted(unknown)}")
        if len(types) != cfg["num_hidden_layers"]:
            raise ValueError("lfm3 layer_types must name every layer")
        if cfg["conv_L_cache"] != 7:
            raise ValueError(f"lfm3 kernels implement conv_L_cache 7, got {cfg['conv_L_cache']}")
        rope = cfg["rope_parameters"]
        for kind, params in rope.items():
            if params.get("rope_type", "default") != "default":
                raise ValueError(f"lfm3 implements default RoPE only, {kind} is {params}")
        if rope["sliding_attention"].get("partial_rotary_factor", 1.0) != 1.0:
            raise ValueError("lfm3 rotates sliding_attention heads in full")
        if not cfg.get("tie_word_embeddings", True):
            raise ValueError("lfm3 reads its LM head from the tied embedding")
        return cls(
            vocab_size=cfg["vocab_size"],
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            num_hidden_layers=cfg["num_hidden_layers"],
            num_attention_heads=cfg["num_attention_heads"],
            num_key_value_heads=cfg["num_key_value_heads"],
            head_dim=cfg["head_dim"],
            full_attn_idxs=tuple(i for i, t in enumerate(types) if t == "full_attention"),
            swa_idxs=tuple(i for i, t in enumerate(types) if t == "sliding_attention"),
            conv_L_cache=cfg["conv_L_cache"],
            conv_bias=cfg.get("conv_bias", False),
            block_auto_adjust_ff_dim=False,
            max_position_embeddings=cfg["max_position_embeddings"],
            norm_eps=cfg["norm_eps"],
            rope_theta=float(rope["full_attention"]["rope_theta"]),
            partial_rotary_factor=float(rope["full_attention"].get("partial_rotary_factor", 1.0)),
            swa_rope_theta=float(rope["sliding_attention"]["rope_theta"]),
            sliding_window=cfg["sliding_window"],
            tie_word_embeddings=cfg.get("tie_word_embeddings", True),
        )


class ZeroTailRotaryEmbedding(RotaryEmbedding):
    """RotaryEmbedding with LFM3's zero-tail partial frequencies (see rope_inv_freq)."""

    def __init__(self, head_dim, max_position_embeddings, theta, partial_rotary_factor):
        self.partial_rotary_factor = partial_rotary_factor
        super().__init__(head_dim, max_position_embeddings, theta)

    def reset_derived_buffers(self) -> None:
        inv = rope_inv_freq(self.head_dim, self.theta, self.partial_rotary_factor)
        self._buffers["inv_freq"] = torch.from_numpy(inv).to(torch.float32)


class Lfm3Attention(Lfm2Attention):
    """LFM2 attention plus a sigmoid output gate per query head."""

    def __init__(self, config: LFM3Config) -> None:
        super().__init__(config)
        self.head_gate = QuantLinear(
            config.hidden_size, config.num_attention_heads, **_quant_linear_kwargs(config)
        )

    def shared_input_linears(self) -> list:
        return [*super().shared_input_linears(), self.head_gate]

    def forward(self, hidden_states, cos, sin, attention_mask):
        batch, seq_len, _ = hidden_states.shape
        hidden_shape = (batch, seq_len, -1, self.head_dim)

        q = self.q_layernorm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k = self.k_layernorm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        attn = self.sdpa(q, k, v, attention_mask).transpose(1, 2)  # [batch, seq, heads, d]
        gate = torch.sigmoid(self.head_gate(hidden_states)).unsqueeze(-1)
        return self.out_proj((attn * gate).reshape(batch, seq_len, -1))


class Lfm3DecoderLayer(nn.Module):
    """One LFM3 block: pre-norm mixer and SwiGLU MLP, each followed by a sandwich norm."""

    def __init__(self, config: LFM3Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_type = config.layer_type(layer_idx)
        self.is_attention_layer = self.layer_type != "conv"
        if self.is_attention_layer:
            self.self_attn: nn.Module = Lfm3Attention(config)
        else:
            self.conv: nn.Module = Lfm2ShortConv(config)
        self.feed_forward = SwiGLUMLP(
            config.hidden_size, config.mlp_intermediate_size, **_quant_linear_kwargs(config)
        )
        self.operator_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.post_operator_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.post_ffn_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)

    def forward(self, hidden_states, cos, sin, attention_mask):
        mixer = self.self_attn if self.is_attention_layer else self.conv
        out = mixer(self.operator_norm(hidden_states), cos, sin, attention_mask)
        hidden_states = hidden_states + self.post_operator_norm(out)
        out = self.feed_forward(self.ffn_norm(hidden_states))
        return hidden_states + self.post_ffn_norm(out)


def sliding_causal_mask(seq_len, window, dtype, device) -> torch.Tensor:
    """Additive mask where query i sees keys i - window < j <= i: [1, 1, seq, seq]."""
    i = torch.arange(seq_len, device=device)
    seen = (i[None, :] <= i[:, None]) & (i[None, :] > i[:, None] - window)
    mask = torch.zeros((seq_len, seq_len), dtype=dtype, device=device)
    return mask.masked_fill(~seen, torch.finfo(dtype).min)[None, None]


class Lfm3Model(nn.Module):
    """The LFM3 trunk: embeddings, hybrid decoder layers, final norm."""

    def __init__(self, config: LFM3Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Lfm3DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.embedding_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.rotary_emb = ZeroTailRotaryEmbedding(
            config.head_dim,
            config.max_position_embeddings,
            config.rope_theta,
            config.partial_rotary_factor,
        )
        self.swa_rotary_emb = RotaryEmbedding(
            config.head_dim, config.max_position_embeddings, config.swa_rope_theta
        )

    def forward(self, input_ids=None, position_ids=None, inputs_embeds=None, bidirectional=False):
        """``inputs_embeds`` replaces the token lookup (a VLM splices image rows into it).

        ``bidirectional`` lets every full-attention query see the whole row; sliding-window
        and conv layers stay causal either way.
        """
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        seq_len = hidden_states.shape[1]
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        dtype, device = hidden_states.dtype, hidden_states.device
        full_mask = (
            torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device)
            if bidirectional
            else sliding_causal_mask(seq_len, seq_len, dtype, device)
        )
        full = (*self.rotary_emb(position_ids), full_mask)
        swa = (
            *self.swa_rotary_emb(position_ids),
            sliding_causal_mask(seq_len, self.config.sliding_window, dtype, device),
        )
        for layer in self.layers:
            cos, sin, mask = swa if layer.layer_type == "sliding_attention" else full
            hidden_states = layer(hidden_states, cos, sin, mask)
        return self.embedding_norm(hidden_states)


def _remap_hf_key(key: str) -> str:
    """Rewrite HF LFM3 keys onto this module's names (see the module docstring)."""
    return (
        _lfm2_remap_hf_key(key)
        .replace("self_attn.gate_proj.", "self_attn.head_gate.")
        .replace("self_attn.o_proj.", "self_attn.out_proj.")
        .replace("self_attn.q_norm.", "self_attn.q_layernorm.")
        .replace("self_attn.k_norm.", "self_attn.k_layernorm.")
    )


class Lfm3ForCausalLM(Lfm2ForCausalLM):
    """LFM3 with a language-modeling head (tied to the embeddings)."""

    config_cls = LFM3Config
    model_cls = Lfm3Model
    remap_hf_key = staticmethod(_remap_hf_key)


class Lfm3Architecture(Lfm2Architecture):
    """LFM3 architecture: LFM2's loading and quantization over the LFM3 reference."""

    name = "lfm3"
    model_cls = Lfm3ForCausalLM

    def export_host_io(self, model):
        c = model.config
        return {
            **super().export_host_io(model),
            "partial_rotary_factor": np.float64(c.partial_rotary_factor),
            "swa_rope_theta": np.float64(c.swa_rope_theta),
            "sliding_window": np.int64(c.sliding_window),
        }


register_architecture(Lfm3Architecture())
