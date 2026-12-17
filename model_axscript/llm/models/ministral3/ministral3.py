# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Self-contained Ministral 3 reference (vision tower + text tower) in PyTorch.

Ministral 3 (https://arxiv.org/abs/2601.08584) is a dense decoder-only transformer with a
frozen Pixtral ViT bolted on through a learned patch merger. The technical report's own
summary of the decoder (§2): "Grouped Query Attention with 32 query heads and 8 key-value
heads, RoPE positional embeddings, SwiGLU activation, and RMSNorm. For long-context
extension, we use YaRN and position-based softmax temperature scaling in the attention
layer." Relative to Llama 3 the two differences are both host arithmetic on the rotary
tables:

  * **YaRN inverse frequencies.** ``rope_parameters`` carries a yarn block (factor 16,
    original_max_position_embeddings 16384, beta_fast 32, beta_slow 1); the attention
    factor works out to exactly 1.0 for these checkpoints (mscale == mscale_all_dim ==
    1.0), so YaRN only reshapes inv_freq (see :func:`yarn_inv_freq`).
  * **Position-based softmax temperature.** Q is multiplied, after RoPE, by
    ``1 + beta * log(1 + floor(pos / original_max_position_embeddings))`` (HF's
    ``get_llama_4_attn_scale``, beta = ``llama_4_scaling_beta`` = 0.1). RoPE is linear in
    (cos, sin), so the host scales Q's cos/sin tables by that factor (see text_impl). It is
    exactly 1.0 for every position below 16384.

Everything else in the decoder is Llama-shaped (RMSNorm, GQA, no QK-Norm, no biases,
SwiGLU, head_dim 128), so the decoder layer kernel and its binder are ``models.llama``'s,
unchanged.

The vision side is Pixtral (report §2: a frozen 410M ViT shared with Mistral Small 3.1):

    patch_conv (14x14, stride 14, no bias) -> ln_pre (RMSNorm) -> 24 blocks
    (RMSNorm -> GQA-free MHA with 2-D RoPE -> RMSNorm -> SwiGLU) -> projector
    (RMSNorm -> 2x2 patch merge -> merging_layer -> linear_1 -> GELU -> linear_2)

A Pixtral block IS a Llama decoder layer with bidirectional attention and a 2-D rotary
embedding, which is why the vision block kernel reads like the decoder's (vision_impl).

Layout of the pieces:
  ministral3.py:   this file: configs, the torch fake-quant reference, HF loading, the
                     host geometry (merge-block order, the 2-D rope tables, YaRN, the
                     attention temperature), and the architecture.
  vision_impl.py:  the alto-script vision kernels + the one-dispatch device graph.
  text_impl.py:    the decoder implementations (llama's layer kernels over a nested
                     config) plus the VLM host hooks (YaRN rope + the image splice).

Scope: the 3B and 8B Instruct checkpoints, ``mistralai/Ministral-3-{3B,8B}-Instruct-2512``
(decoder linears in fp8, dequantized on load by ``checkpoint.dequantize_fp8``) and their
``-BF16`` mirrors. The mirror is the better build source: int8 weights quantized from fp8
inherit fp8's own error.
"""

from __future__ import annotations

import dataclasses

from dataclasses import asdict, dataclass, field, replace
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...checkpoint import FP8_DTYPES, dequantize_fp8, load_hf_safetensors, repo_file
from ...modules import QuantSDPA, RMSNorm, SwiGLUMLP, apply_rotary_pos_emb, repeat_kv
from ...quant import ActivationObserver, QuantLinear, RangeObserver, exclude_input_clip
from ...vlm_quant import VlmQuantRecipe, calibrate_and_quantize
from ...quant import record_lut_ranges as _record_lut_ranges
from ..architecture import LLMArchitecture, register_architecture
from .helpers import attention_temperature  # noqa: F401  # re-exported: the reference applies it

PWORD = 64

#: The two Instruct checkpoints this port targets, by (hidden_size, num_hidden_layers).
SUPPORTED_DECODERS = {(3072, 26): "Ministral 3 3B", (4096, 34): "Ministral 3 8B"}
#: Quantized weight formats the loader dequantizes on load: the fp8_e4m3 +
#: ``weight_scale_inv`` format every ``-Instruct-2512`` release ships its decoder in.
SUPPORTED_QUANT_METHODS = ("fp8",)
#: Sizes out of scope. Architecturally the same model, so they are refused by name.
#: Mistral-Small-3.x and Magistral-Small share the 14B's shape; their decoders are not
#: ``ministral3``, so ``check_supported`` refuses them on that before the shape is read.
OUT_OF_SCOPE_DECODERS = {(5120, 40): "Ministral 3 14B"}


def _rope_block(cfg: dict) -> dict:
    """The rope parameters, under transformers 5's key or the ``rope_scaling`` before it."""
    return dict(cfg.get("rope_parameters") or cfg.get("rope_scaling") or {})


def _round_up(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m


# --------------------------------------------------------------------------------------
# Rotary arithmetic: YaRN, and the position-based softmax temperature
# --------------------------------------------------------------------------------------


# Follows _compute_yarn_parameters in Hugging Face transformers
# (src/transformers/modeling_rope_utils.py), Copyright 2024 The HuggingFace Team, Apache
# License 2.0. See licenses/LICENSE-transformers.txt.
def yarn_inv_freq(
    head_dim: int,
    rope_theta: float,
    *,
    factor: float,
    original_max_position_embeddings: int,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    truncate: bool = True,
) -> torch.Tensor:
    """The YaRN inverse frequencies, a port of HF's ``_compute_yarn_parameters``.

    High frequencies extrapolate unchanged, low ones are interpolated by ``factor``, and a
    linear ramp between the beta_fast / beta_slow correction dimensions blends the two.
    Returns the ``head_dim/2`` frequencies (the device table layout). The companion
    attention factor is checked separately by :func:`yarn_attention_factor`.
    """
    pos_freqs = rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)

    def correction_dim(rotations: float) -> float:
        return (
            head_dim
            * math.log(original_max_position_embeddings / (rotations * 2 * math.pi))
            / (2 * math.log(rope_theta))
        )

    low, high = correction_dim(beta_fast), correction_dim(beta_slow)
    if truncate:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, head_dim - 1)
    if low == high:
        high += 0.001  # HF's singularity guard
    ramp = ((torch.arange(head_dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
    extrapolation = 1 - ramp
    return inv_freq_interpolation * (1 - extrapolation) + inv_freq_extrapolation * extrapolation


def yarn_attention_factor(
    factor: float,
    mscale: float | None,
    mscale_all_dim: float | None,
    attention_factor: float | None = None,
) -> float:
    """HF's YaRN cos/sin rescaling factor; only 1.0 is supported by the build.

    As HF: an explicit ``attention_factor`` wins, the mscale ratio needs both keys, and
    otherwise the factor alone sets it (1 + 0.1 ln factor).
    """

    def get_mscale(scale: float, m: float = 1.0) -> float:
        return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0

    if attention_factor is not None:
        return float(attention_factor)
    if not (mscale and mscale_all_dim):
        return get_mscale(factor)
    return float(get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim))


# --------------------------------------------------------------------------------------
# Configs
# --------------------------------------------------------------------------------------


@dataclass
class Ministral3TextConfig:
    """Decoder hyperparameters (defaults are Ministral 3 8B's).

    Field names match what ``models.llama``'s kernel builders and binder read.
    """

    vocab_size: int = 131072
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 34
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False
    # --- rope_parameters, flattened (the yarn block every release ships).
    rope_theta: float = 1000000.0
    rope_factor: float = 16.0
    rope_original_max_position_embeddings: int = 16384
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    rope_truncate: bool = True
    #: beta of the position-based softmax temperature (HF's llama_4_scaling_beta).
    attn_temperature_beta: float = 0.1
    # W8A8: per-tensor asymmetric activations, per-channel symmetric weights.
    activation_quant_bits: int = 8
    weight_quant_bits: int = 8
    activation_quant_symmetric: bool = False
    #: Fake-quantize Q/K/V and the softmax weights; a device build needs this on.
    quantize_attention: bool = False
    sdpa_quant_bits: int = 8

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    def inv_freq(self) -> torch.Tensor:
        """This config's YaRN inverse frequencies (head_dim/2 of them)."""
        return yarn_inv_freq(
            self.head_dim,
            self.rope_theta,
            factor=self.rope_factor,
            original_max_position_embeddings=self.rope_original_max_position_embeddings,
            beta_fast=self.rope_beta_fast,
            beta_slow=self.rope_beta_slow,
            truncate=self.rope_truncate,
        )

    @classmethod
    def from_hf_dict(cls, cfg: dict, *, tie_word_embeddings: bool) -> "Ministral3TextConfig":
        rope = _rope_block(cfg)
        rope_type = rope.get("rope_type") or rope.get("type") or "default"
        if rope_type not in ("yarn", "default"):
            raise NotImplementedError(
                f"rope_type {rope_type!r}: this implementation covers Ministral 3's yarn "
                "rope (and plain rope); anything else changes the host rotary tables"
            )
        original_max = int(rope.get("original_max_position_embeddings", 16384))
        factor = rope.get("factor")
        if factor is None and rope_type == "yarn":  # HF's fallback
            factor = cfg["max_position_embeddings"] / original_max
        factor = float(factor or 1.0)
        if rope_type == "yarn":
            attention_factor = yarn_attention_factor(
                factor,
                rope.get("mscale"),
                rope.get("mscale_all_dim"),
                rope.get("attention_factor"),
            )
            if abs(attention_factor - 1.0) > 1e-9:
                raise NotImplementedError(
                    f"this checkpoint's yarn parameters ask for a cos/sin attention factor "
                    f"of {attention_factor:.6f}; only 1.0 (mscale == mscale_all_dim, which "
                    "every released Ministral 3 ships) is supported"
                )
        if cfg.get("sliding_window"):
            raise NotImplementedError(
                f"sliding_window={cfg['sliding_window']}: the decoder layer kernel attends "
                "the whole causal context, so a windowed checkpoint would compute a "
                "different attention (every Ministral 3 release has sliding_window: null)"
            )
        return cls(
            vocab_size=cfg["vocab_size"],
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            num_hidden_layers=cfg["num_hidden_layers"],
            num_attention_heads=cfg["num_attention_heads"],
            num_key_value_heads=cfg["num_key_value_heads"],
            head_dim=cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"],
            max_position_embeddings=cfg["max_position_embeddings"],
            rms_norm_eps=cfg["rms_norm_eps"],
            tie_word_embeddings=tie_word_embeddings,
            rope_theta=float(rope.get("rope_theta") or cfg.get("rope_theta") or 1000000.0),
            rope_factor=factor,
            rope_original_max_position_embeddings=original_max,
            rope_beta_fast=float(rope.get("beta_fast") or 32.0),
            rope_beta_slow=float(rope.get("beta_slow") or 1.0),
            rope_truncate=bool(rope.get("truncate", True)),
            attn_temperature_beta=float(rope.get("llama_4_scaling_beta") or 0.0),
        )


@dataclass
class Ministral3VisionConfig:
    """Pixtral tower hyperparameters + the compile-pinned image geometry.

    Defaults are the shared 410M tower at 448x448 (a 32x32 patch grid, 1024 patches, 256
    image tokens after the 2x2 merge). The grid is baked into the device graph, so a
    different resolution is a different artifact.
    """

    num_hidden_layers: int = 24
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    head_dim: int = 64
    patch_size: int = 14
    num_channels: int = 3
    #: The checkpoint's image_size, NOT the compiled geometry: it sets the rotary row stride
    #: (position id == h * (image_size / patch_size) + w).
    image_size: int = 1540
    rope_theta: float = 10000.0
    #: Pixtral hard-codes 1e-5 for ln_pre and both block norms.
    rms_norm_eps: float = 1e-5
    spatial_merge_size: int = 2
    #: The compiled patch grid (rows, cols) == image height/width divided by patch_size.
    grid_h: int = 32
    grid_w: int = 32
    #: How a picture meets the grid: "letterbox" (keep aspect, pad mid-grey) or "stretch".
    #: Fixed at build time, so calibration sees the geometry inference will.
    fit_mode: str = "stretch"
    # W8A8, as for the text tower.
    activation_quant_bits: int = 8
    weight_quant_bits: int = 8
    activation_quant_symmetric: bool = False
    quantize_attention: bool = True
    sdpa_quant_bits: int = 8

    @property
    def patch_dim(self) -> int:
        """Flattened patch length: C * P * P (the conv kernel, flattened)."""
        return self.num_channels * self.patch_size**2

    @property
    def padded_patch_dim(self) -> int:
        """patch_dim rounded up to a PWORD multiple (588 -> 640): the device's K axis."""
        return _round_up(self.patch_dim, PWORD)

    @property
    def num_patches(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def seq_len(self) -> int:
        """Patch count padded up to a PWORD multiple (the compiled token axis)."""
        return _round_up(self.num_patches, PWORD)

    @property
    def merge_unit(self) -> int:
        return self.spatial_merge_size**2

    @property
    def merged_dim(self) -> int:
        return self.hidden_size * self.merge_unit

    @property
    def num_merged(self) -> int:
        """Image tokens the decoder sees (patches after the 2x2 spatial merge)."""
        return self.num_patches // self.merge_unit

    @property
    def prompt_tokens_per_picture(self) -> int:
        """Prompt tokens one picture costs: the [IMG] rows plus one [IMG_BREAK]/[IMG_END] each.

        A 448x448 picture is 16 rows of 16 [IMG] plus 16 markers: 272, not 256.
        """
        return self.num_merged + self.grid_h // self.spatial_merge_size

    @property
    def merged_seq(self) -> int:
        """The merged token axis on device (seq_len folded by merge_unit)."""
        return self.seq_len // self.merge_unit

    @property
    def max_patches_per_side(self) -> int:
        """The rotary table's side: what a position id's row stride is."""
        return self.image_size // self.patch_size

    @property
    def image_height(self) -> int:
        return self.grid_h * self.patch_size

    @property
    def image_width(self) -> int:
        return self.grid_w * self.patch_size

    @property
    def image_shape(self) -> tuple[int, int]:
        """(height, width) in pixels of the compiled geometry."""
        return self.image_height, self.image_width

    @property
    def image_geometry(self) -> str:
        """The compiled geometry for a log line: "448" if square, else "448x672" (HxW)."""
        height, width = self.image_shape
        return str(height) if height == width else f"{height}x{width}"

    @property
    def head_count_dim(self) -> int:
        """Width of q/k/v on device: heads * head_dim (== hidden_size for this tower)."""
        return self.num_attention_heads * self.head_dim

    def validate(self) -> None:
        merge = self.spatial_merge_size
        if self.grid_h % merge or self.grid_w % merge:
            raise ValueError(
                f"patch grid {self.grid_h}x{self.grid_w} must divide by the spatial merge "
                f"size {merge}; pick an image size that is a multiple of "
                f"{self.patch_size * merge} on both sides"
            )
        if self.grid_h > self.max_patches_per_side or self.grid_w > self.max_patches_per_side:
            raise ValueError(
                f"patch grid {self.grid_h}x{self.grid_w} exceeds the checkpoint's rotary "
                f"table ({self.max_patches_per_side} per side, i.e. {self.image_size} px)"
            )
        if self.head_dim != PWORD:
            raise NotImplementedError(
                f"vision head_dim {self.head_dim}: the lane-swizzle RoPE rotates a head's "
                f"two halves inside ONE {PWORD}-lane PWORD, and the head view packs one "
                "PWORD per head, so both want exactly that width (which is what every "
                "Ministral 3 release has). A wider head would take the block-level rope op "
                "and a padded head layout, as qwen3vl's 8B tower does."
            )
        for name in ("hidden_size", "intermediate_size", "merged_dim"):
            value = getattr(self, name)
            if value % PWORD:
                raise NotImplementedError(f"vision {name}={value} must be a multiple of {PWORD}")

    @classmethod
    def from_hf_dict(cls, cfg: dict, *, grid_h: int, grid_w: int) -> "Ministral3VisionConfig":
        rope = _rope_block(cfg)
        return cls(
            num_hidden_layers=cfg["num_hidden_layers"],
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            num_attention_heads=cfg["num_attention_heads"],
            head_dim=cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"],
            patch_size=cfg["patch_size"],
            num_channels=cfg.get("num_channels", 3),
            image_size=cfg["image_size"],
            rope_theta=float(rope.get("rope_theta", cfg.get("rope_theta", 10000.0))),
            grid_h=grid_h,
            grid_w=grid_w,
        )


@dataclass
class Ministral3Config:
    """The whole VLM: the decoder config + the Pixtral config + the token ids."""

    text: Ministral3TextConfig = field(default_factory=Ministral3TextConfig)
    vision: Ministral3VisionConfig = field(default_factory=Ministral3VisionConfig)
    #: "[IMG]": the only placeholder the vision rows land on.
    image_token_id: int = 10
    #: "[IMG_BREAK]" / "[IMG_END]", which the processor puts at the end of each merged row
    #: and of the picture. They keep their ordinary text embeddings.
    image_break_token_id: int = 12
    image_end_token_id: int = 13
    #: The projector's activation ("gelu": the exact erf form, as ACT2FN spells it).
    projector_hidden_act: str = "gelu"

    @property
    def num_hidden_layers(self) -> int:
        """Decoder depth: what the layer-per-kind machinery counts."""
        return self.text.num_hidden_layers

    @property
    def spatial_merge_size(self) -> int:
        return self.vision.spatial_merge_size

    def __post_init__(self) -> None:
        # dataclass fields survive a JSON round trip as plain dicts; rebuild them.
        if isinstance(self.text, dict):
            self.text = Ministral3TextConfig(**self.text)
        if isinstance(self.vision, dict):
            self.vision = Ministral3VisionConfig(**self.vision)

    @classmethod
    def from_hf_dict(cls, cfg: dict, *, grid_h: int, grid_w: int) -> "Ministral3Config":
        check_supported(cfg)
        text_cfg = dict(cfg["text_config"])
        # 3B ties inside text_config, 8B says so at the top level; neither has both.
        tie = text_cfg.get("tie_word_embeddings")
        if tie is None:
            tie = cfg.get("tie_word_embeddings", False)
        return cls(
            text=Ministral3TextConfig.from_hf_dict(text_cfg, tie_word_embeddings=bool(tie)),
            vision=Ministral3VisionConfig.from_hf_dict(
                cfg["vision_config"], grid_h=grid_h, grid_w=grid_w
            ),
            image_token_id=int(cfg.get("image_token_index", 10)),
            projector_hidden_act=cfg.get("projector_hidden_act", "gelu"),
        )


def check_supported(cfg: dict) -> None:
    """Refuse a checkpoint these kernels are not written for, at the config, by name.

    Refused: any weight quantization other than fp8; a decoder that is not ``ministral3``; a
    non-Pixtral vision tower, a vision head that is not one PWORD, a projector with a bias,
    a non-gelu projector, a vision feature layer other than the last, widths that are not
    PWORD multiples, a decoder head_dim that is not a multiple of 2 * PWORD; and the 14B
    shape, by name. The checks are
    structural, so a fine-tune of a supported release loads.
    """
    quantization = cfg.get("quantization_config") or {}
    method = str(quantization.get("quant_method", "?")).lower()
    if quantization and method not in SUPPORTED_QUANT_METHODS:
        raise NotImplementedError(
            f"this checkpoint ships {method}-quantized weights, which this port cannot read "
            "(it quantizes a float reference itself). Ministral 3's own FP8 releases "
            "(quant_method: fp8) load (they are dequantized on the way in), so build from "
            "one of those, or from the BF16 mirror: "
            "mistralai/Ministral-3-3B-Instruct-2512-BF16 or "
            "mistralai/Ministral-3-8B-Instruct-2512-BF16."
        )
    text = cfg.get("text_config") or {}
    text_kind = text.get("model_type", "ministral3")
    if text_kind != "ministral3":
        raise NotImplementedError(
            f"a {text_kind!r} decoder: this implementation targets Ministral 3's (YaRN rope and "
            "the position-based Q temperature); another Mistral 3 decoder computes a "
            "different attention"
        )
    shape = (text.get("hidden_size"), text.get("num_hidden_layers"))
    if shape in OUT_OF_SCOPE_DECODERS:
        supported = ", ".join(sorted(SUPPORTED_DECODERS.values()))
        raise NotImplementedError(
            f"{OUT_OF_SCOPE_DECODERS[shape]} is out of scope for this port, which targets "
            f"{supported}. Nothing structural stops it (it is the same architecture, one "
            "size up), so the only work is deciding to support it (and finding the device "
            "memory for a 40-layer, 5120-wide decoder)."
        )
    for name in ("hidden_size", "intermediate_size"):
        if text.get(name, 0) % PWORD:
            raise NotImplementedError(f"decoder {name}={text[name]} must be a multiple of {PWORD}")
    head_dim = text.get("head_dim") or (
        text.get("hidden_size", 0) // max(text.get("num_attention_heads", 1), 1)
    )
    if head_dim % (2 * PWORD):
        raise NotImplementedError(
            f"decoder head_dim {head_dim}: the host rotary tables hold head_dim/2 "
            f"frequencies per PWORD row, so it must be a multiple of {2 * PWORD} (128 in "
            "every Ministral 3 release)"
        )
    if cfg.get("multimodal_projector_bias"):
        raise NotImplementedError(
            "multimodal_projector_bias: true: the projector kernel has no bias, so linear_1 / "
            "linear_2's biases would be dropped (every Ministral 3 release has false)"
        )
    feature_layer = cfg.get("vision_feature_layer", -1)
    if feature_layer != -1:
        raise NotImplementedError(
            f"vision_feature_layer={feature_layer}: the device tower hands the projector its "
            "last layer's output (every Ministral 3 release has -1)"
        )
    projector_act = cfg.get("projector_hidden_act", "gelu")
    if projector_act != "gelu":
        raise NotImplementedError(
            f"projector_hidden_act={projector_act!r}: the projector's activation is the exact "
            "(erf) GELU in the reference AND the curve the device kernel fits its LUT to "
            "(ACT2FN['gelu']), so another one would be computed as gelu without saying so. "
            "Every Ministral 3 release says 'gelu'."
        )
    vision = cfg.get("vision_config") or {}
    kind = vision.get("model_type", "pixtral")
    vision_head = vision.get("head_dim") or (
        vision.get("hidden_size", 0) // max(vision.get("num_attention_heads", 1), 1)
    )
    activation = vision.get("hidden_act", "silu")
    if kind != "pixtral" or vision_head != PWORD or activation != "silu":
        detail = ", ".join(
            filter(
                None,
                [
                    f"a {kind} tower" if kind != "pixtral" else "",
                    f"head_dim {vision_head}" if vision_head != PWORD else "",
                    f"a {activation} MLP" if activation != "silu" else "",
                ],
            )
        )
        raise NotImplementedError(
            f"this implementation targets Ministral 3's Pixtral ViT: a 410M tower with "
            f"head_dim {PWORD} and a SwiGLU (silu) MLP. This checkpoint has {detail}, which "
            "the fused encoder-block kernel and its binder do not cover (its lane-swizzle "
            f"RoPE rotates one {PWORD}-lane head, and the MLP is the fused gate||up SwiGLU)."
        )


# --------------------------------------------------------------------------------------
# Host-side geometry: everything the device graph bakes in, as pure functions of the
# config, so the torch reference and the compiled pipeline call the same code.
# --------------------------------------------------------------------------------------


def merge_block_order(grid_h: int, grid_w: int, merge: int) -> np.ndarray:
    """Row-major patch index of each token in **merge-block order**.

    ``out[t]`` is the row-major (h * grid_w + w) index of the patch token ``t`` holds. In
    this order each 2x2 block's patches are adjacent, so the projector's fold is a reshape
    rather than a gather. The permutation is exact: the rotary tables move with the rows and
    attention is bidirectional with a uniform mask.
    """
    mh, mw = grid_h // merge, grid_w // merge
    rows = np.arange(mh)[:, None, None, None] * merge + np.arange(merge)[None, None, :, None]
    cols = np.arange(mw)[None, :, None, None] * merge + np.arange(merge)[None, None, None, :]
    rows = np.broadcast_to(rows, (mh, mw, merge, merge)).reshape(-1)
    cols = np.broadcast_to(cols, (mh, mw, merge, merge)).reshape(-1)
    return (rows * grid_w + cols).astype(np.int64)


def merge_column_order(hidden: int, merge_unit: int) -> np.ndarray:
    """Column permutation taking HF's merged layout to the device's.

    HF's ``unfold`` is channel-major (column ``c * merge_unit + k``); four adjacent packed
    rows reshape to sub-token-major (``k * hidden + c``). Use as
    ``w_device = w_hf[:, merge_column_order(...)]``.
    """
    k = np.arange(merge_unit)[:, None]
    c = np.arange(hidden)[None, :]
    return (c * merge_unit + k).reshape(-1).astype(np.int64)


def vision_position_ids(cfg: Ministral3VisionConfig) -> np.ndarray:
    """Pixtral's rotary position id per token, in merge-block order.

    ``h * max_patches_per_side + w`` (``position_ids_in_meshgrid``), indexed through the
    merge-block permutation so a token's rotary phase follows its row.
    """
    order = merge_block_order(cfg.grid_h, cfg.grid_w, cfg.spatial_merge_size)
    rows, cols = order // cfg.grid_w, order % cfg.grid_w
    return rows * cfg.max_patches_per_side + cols


def vision_rope_cos_sin(cfg: Ministral3VisionConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """The tower's 2-D rotary tables, (num_patches, head_dim) each, in merge-block order.

    Pixtral interleaves the axes: even-indexed frequencies carry the row, odd-indexed the
    column; the head_dim/2 values are duplicated for the half-rotation convention.
    """
    dim = cfg.head_dim
    freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    side = cfg.max_patches_per_side
    axis = torch.arange(side, dtype=torch.float32)
    freqs_h = torch.outer(axis, freqs[::2])  # (side, dim/4)
    freqs_w = torch.outer(axis, freqs[1::2])
    table = torch.cat(
        [
            freqs_h[:, None, :].repeat(1, side, 1),
            freqs_w[None, :, :].repeat(side, 1, 1),
        ],
        dim=-1,
    ).reshape(
        -1, dim // 2
    )  # (side*side, dim/2), indexed by position id
    angles = table[torch.from_numpy(vision_position_ids(cfg))]
    emb = torch.cat((angles, angles), dim=-1)  # (num_patches, head_dim)
    return emb.cos(), emb.sin()


def patch_rows(pixel_values, cfg: Ministral3VisionConfig) -> np.ndarray:
    """(1, 3, H, W) pixels -> (num_patches, patch_dim) rows in merge-block order.

    The host im2col for the stride == kernel patch conv; features are in the conv weight's
    (channel, row, column) order.
    """
    pixels = np.asarray(pixel_values, dtype=np.float32)
    if pixels.ndim == 4:
        if pixels.shape[0] != 1:
            raise ValueError(f"one image at a time here; got a batch of {pixels.shape[0]}")
        pixels = pixels[0]
    channels, height, width = pixels.shape
    patch = cfg.patch_size
    if (height, width) != cfg.image_shape:
        raise ValueError(
            f"expected a {cfg.image_height}x{cfg.image_width} image for the compiled "
            f"{cfg.grid_h}x{cfg.grid_w} grid; got {height}x{width}"
        )
    # (C, gh, p, gw, p) -> (gh, gw, C, p, p) -> row-major rows of C*p*p features.
    rows = (
        pixels.reshape(channels, cfg.grid_h, patch, cfg.grid_w, patch)
        .transpose(1, 3, 0, 2, 4)
        .reshape(cfg.num_patches, cfg.patch_dim)
    )
    return np.ascontiguousarray(
        rows[merge_block_order(cfg.grid_h, cfg.grid_w, cfg.spatial_merge_size)]
    )


# --------------------------------------------------------------------------------------
# Torch fake-quant reference
# --------------------------------------------------------------------------------------


def _quant_kwargs(config) -> dict:
    """The W8A8 keyword arguments shared by every quantizable linear of a tower."""
    return {
        "act_bits": config.activation_quant_bits,
        "weight_bits": config.weight_quant_bits,
        "act_symmetric": config.activation_quant_symmetric,
    }


class Ministral3PatchEmbed(nn.Module):
    """The patch convolution as a QuantLinear over flattened patches, then ln_pre.

    Input quant is symmetric so the host quantizes pixels with one calibrated scale.
    """

    def __init__(self, cfg: Ministral3VisionConfig) -> None:
        super().__init__()
        # Symmetric input quant, outside every SmoothQuant group: keeps the pixel quantize
        # one scalar.
        self.proj = QuantLinear(
            cfg.patch_dim, cfg.hidden_size, **{**_quant_kwargs(cfg), "act_symmetric": True}
        )
        self.ln_pre = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        # (num_patches, patch_dim) -> (1, num_patches, hidden)
        return self.ln_pre(self.proj(patches.unsqueeze(0)))


def apply_vision_rope(q, k, cos, sin):
    """2-D RoPE for (1, heads, seq, head_dim) q/k against (seq, head_dim) tables."""
    cos = cos[None, None].to(q.dtype)
    sin = sin[None, None].to(q.dtype)

    def rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class Ministral3VisionBlock(nn.Module):
    """One Pixtral encoder block: RMSNorm -> MHA with 2-D RoPE -> RMSNorm -> SwiGLU.

    A Llama decoder layer with bidirectional attention, no KV cache and no grouped queries.
    """

    def __init__(self, cfg: Ministral3VisionConfig) -> None:
        super().__init__()
        self.config = cfg
        qkw = _quant_kwargs(cfg)
        width = cfg.head_count_dim
        self.attention_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.q_proj = QuantLinear(cfg.hidden_size, width, **qkw)
        self.k_proj = QuantLinear(cfg.hidden_size, width, **qkw)
        self.v_proj = QuantLinear(cfg.hidden_size, width, **qkw)
        self.o_proj = QuantLinear(width, cfg.hidden_size, **qkw)
        self.sdpa = QuantSDPA(
            cfg.head_dim, quantize=cfg.quantize_attention, bits=cfg.sdpa_quant_bits
        )
        self.ffn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.feed_forward = SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size, **qkw)
        # A vision tower: the down_proj clip is measured on text decoders only.
        exclude_input_clip(self)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        cfg = self.config
        return x.view(batch, seq, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        cfg = self.config
        x = self.attention_norm(hidden)
        q, k, v = (
            self._heads(self.q_proj(x)),
            self._heads(self.k_proj(x)),
            self._heads(self.v_proj(x)),
        )
        q, k = apply_vision_rope(q, k, cos, sin)
        attn = self.sdpa(q, k, v, None)  # bidirectional: every patch sees every patch
        batch, _, seq, _ = attn.shape
        attn = attn.transpose(1, 2).reshape(batch, seq, cfg.head_count_dim)
        residual = hidden + self.o_proj(attn)
        return residual + self.feed_forward(self.ffn_norm(residual))


class Ministral3VisionModel(nn.Module):
    """Patch embed (+ ln_pre) -> N Pixtral blocks. The tower, without the projector.

    Geometry is fixed by the config, so the tower is a function of the patch rows alone.
    """

    def __init__(self, cfg: Ministral3VisionConfig) -> None:
        super().__init__()
        cfg.validate()
        self.config = cfg
        self.patch_embed = Ministral3PatchEmbed(cfg)
        # `blocks`, not `layers`: the per-layer binders match ".layers.<i>." and would
        # confuse a vision block with a decoder layer.
        self.blocks = nn.ModuleList(
            [Ministral3VisionBlock(cfg) for _ in range(cfg.num_hidden_layers)]
        )
        cos, sin = vision_rope_cos_sin(cfg)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def encode_one(self, patches: torch.Tensor) -> torch.Tensor:
        hidden = self.patch_embed(patches)
        for block in self.blocks:
            hidden = block(hidden, self.rope_cos, self.rope_sin)
        return hidden

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """(num_images * num_patches, patch_dim) -> (1, num_images * num_patches, hidden).

        Images are encoded one at a time: HF blocks vision attention per image, so a patch
        never attends across an image boundary.
        """
        cfg = self.config
        if patches.shape[0] % cfg.num_patches:
            raise ValueError(
                f"{patches.shape[0]} patch rows is not a whole number of "
                f"{cfg.num_patches}-patch images"
            )
        chunks = [
            self.encode_one(patches[i : i + cfg.num_patches])
            for i in range(0, patches.shape[0], cfg.num_patches)
        ]
        return torch.cat(chunks, dim=1)


class Ministral3Projector(nn.Module):
    """RMSNorm -> 2x2 patch merge -> merging_layer -> linear_1 -> GELU -> linear_2.

    HF's ``Mistral3MultiModalProjector`` with the merge as a reshape (rows in merge-block
    order, ``merging_layer`` columns permuted at load; see merge_column_order).
    """

    def __init__(self, config: "Ministral3Config") -> None:
        super().__init__()
        vision, text = config.vision, config.text
        qkw = _quant_kwargs(vision)
        self.merge_unit = vision.merge_unit
        self.norm = RMSNorm(vision.hidden_size, eps=text.rms_norm_eps)
        self.merging_layer = QuantLinear(vision.merged_dim, vision.hidden_size, **qkw)
        self.linear_1 = QuantLinear(vision.hidden_size, text.hidden_size, **qkw)
        # Exact (erf) GELU; the device fits its LUT to the curve this observer names.
        self.gelu_range = RangeObserver("gelu")
        self.linear_2 = QuantLinear(text.hidden_size, text.hidden_size, **qkw)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, seq, width = hidden.shape
        merged = self.norm(hidden).reshape(batch, seq // self.merge_unit, width * self.merge_unit)
        x = self.merging_layer(merged)
        x = F.gelu(self.gelu_range(self.linear_1(x)))
        return self.linear_2(x)


class Ministral3Attention(nn.Module):
    """GQA with YaRN RoPE and the position-based softmax temperature on Q.

    ``temperature`` (broadcast over (batch, heads, seq, head_dim)) multiplies Q after RoPE,
    as upstream ``Ministral3Attention.forward`` does.
    """

    def __init__(self, config: Ministral3TextConfig) -> None:
        super().__init__()
        self.config = config
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_key_value_groups
        qkw = _quant_kwargs(config)
        self.q_proj = QuantLinear(config.hidden_size, self.num_heads * self.head_dim, **qkw)
        self.k_proj = QuantLinear(config.hidden_size, self.num_kv_heads * self.head_dim, **qkw)
        self.v_proj = QuantLinear(config.hidden_size, self.num_kv_heads * self.head_dim, **qkw)
        self.o_proj = QuantLinear(self.num_heads * self.head_dim, config.hidden_size, **qkw)
        self.sdpa = QuantSDPA(
            self.head_dim, quantize=config.quantize_attention, bits=config.sdpa_quant_bits
        )

    def forward(self, hidden_states, cos, sin, attention_mask, temperature=None):
        batch, seq_len, _ = hidden_states.shape
        shape = (batch, seq_len, -1, self.head_dim)
        q = self.q_proj(hidden_states).view(shape).transpose(1, 2)
        k = self.k_proj(hidden_states).view(shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if temperature is not None:
            q = q * temperature.to(q.dtype)

        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)
        attn = self.sdpa(q, k, v, attention_mask)
        return self.o_proj(attn.transpose(1, 2).reshape(batch, seq_len, -1))


class Ministral3DecoderLayer(nn.Module):
    """One pre-norm decoder block. Names match HF's, so weight loading is a rename."""

    def __init__(self, config: Ministral3TextConfig) -> None:
        super().__init__()
        self.self_attn = Ministral3Attention(config)
        self.mlp = SwiGLUMLP(config.hidden_size, config.intermediate_size, **_quant_kwargs(config))
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, cos, sin, attention_mask, temperature=None):
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states), cos, sin, attention_mask, temperature
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + hidden_states


class Ministral3TextModel(nn.Module):
    """The decoder stack, driven by pre-computed rotary tables.

    Takes embeddings (images spliced in by the caller) and cos/sin (YaRN and the
    temperature are host-side).
    """

    def __init__(self, config: Ministral3TextConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Ministral3DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, inputs_embeds, cos, sin, temperature=None):
        seq_len = inputs_embeds.shape[1]
        dtype, device = inputs_embeds.dtype, inputs_embeds.device
        mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, dtype=dtype, device=device)
        mask = torch.triu(mask, diagonal=1)[None, None]
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden, cos, sin, mask, temperature)
        return self.norm(hidden)


class Ministral3ForConditionalGeneration(nn.Module):
    """The full VLM: Pixtral tower + projector + decoder + (tied) LM head.

    ``forward`` takes one sample dict so the PTQ toolkit calibrates both towers jointly::

        {"input_ids": (1, T) int64,
         "patches":   (num_images * num_patches, patch_dim) float or None}
    """

    def __init__(self, config: Ministral3Config) -> None:
        super().__init__()
        self.config = config
        self.vision = Ministral3VisionModel(config.vision)
        self.projector = Ministral3Projector(config)
        self.text_model = Ministral3TextModel(config.text)
        self.lm_head = nn.Linear(config.text.hidden_size, config.text.vocab_size, bias=False)
        if config.text.tie_word_embeddings:
            self.lm_head.weight = self.text_model.embed_tokens.weight

    @property
    def device(self) -> torch.device:
        return self.text_model.embed_tokens.weight.device

    def encode_images(self, patches: torch.Tensor) -> torch.Tensor:
        """Patch rows -> (1, num_image_tokens, text hidden) merged image embeddings."""
        return self.projector(self.vision(patches))

    def input_embeddings(self, sample: dict):
        """(inputs_embeds, image_mask) for one sample, images spliced in."""
        cfg = self.config
        input_ids = torch.as_tensor(sample["input_ids"]).reshape(1, -1).to(self.device)
        embeds = self.text_model.embed_tokens(input_ids)
        patches = sample.get("patches")
        mask = input_ids == cfg.image_token_id
        if patches is None:
            return embeds, mask
        merged = self.encode_images(patches.to(device=self.device, dtype=embeds.dtype))
        rows = merged.reshape(-1, embeds.shape[-1])
        if int(mask.sum()) != rows.shape[0]:
            raise ValueError(
                f"{int(mask.sum())} [IMG] placeholders but {rows.shape[0]} image tokens: "
                "the prompt and the compiled grid disagree"
            )
        embeds = embeds.masked_scatter(mask.unsqueeze(-1).expand_as(embeds), rows)
        return embeds, mask

    def rotary_tables(self, seq_len: int, device, dtype):
        """(cos, sin, temperature) for positions 0..seq_len-1 (cos/sin in full head_dim form)."""
        cfg = self.config.text
        inv_freq = cfg.inv_freq().to(device=device, dtype=torch.float32)
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)
        emb = torch.cat((angles, angles), dim=-1)[None]
        temperature = None
        if cfg.attn_temperature_beta:
            scale = attention_temperature(
                np.arange(seq_len),
                cfg.attn_temperature_beta,
                cfg.rope_original_max_position_embeddings,
            )
            temperature = torch.from_numpy(scale).to(device=device, dtype=torch.float32)
            temperature = temperature.reshape(1, 1, seq_len, 1)
        to = {"device": device, "dtype": dtype}
        return emb.cos().to(**to), emb.sin().to(**to), temperature

    def forward(self, sample) -> torch.Tensor:
        if torch.is_tensor(sample):  # text-only convenience form
            sample = {"input_ids": sample}
        embeds, _ = self.input_embeddings(sample)
        cos, sin, temperature = self.rotary_tables(embeds.shape[1], embeds.device, embeds.dtype)
        return self.lm_head(self.text_model(embeds, cos, sin, temperature))

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "mistralai/Ministral-3-3B-Instruct-2512",
        *,
        image_size: int | tuple[int, int] = 448,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
        quantize_attention: bool = True,
        fp8_dequantize: bool = True,
        **config_overrides,
    ) -> "Ministral3ForConditionalGeneration":
        """Load a HF Ministral 3 checkpoint (hub id or local dir), pinning image_size.

        ``quantize_attention`` fake-quantizes the decoder's SDPA (the vision tower's always
        is); the device layer kernel needs calibrated SDPA scales. ``fp8_dequantize``: see
        :func:`load_weights`.
        """
        config = config_from_pretrained(repo_id, image_size=image_size)
        config = replace(config, text=replace(config.text, quantize_attention=quantize_attention))
        if config_overrides:
            config = replace(config, **config_overrides)
        model = cls(config).to(device=device, dtype=dtype)
        # Staged on the host in the checkpoint's own dtype: copy_ widens into the allocated
        # parameters, and an upfront upcast would hold a second full-size model.
        model.load_weights(repo_id, fp8_dequantize=fp8_dequantize)
        return model.eval()

    def load_weights(
        self,
        repo_id: str,
        *,
        fp8_dequantize: bool = True,
        fp8_dtype: torch.dtype = torch.bfloat16,
    ) -> "Ministral3ForConditionalGeneration":
        """Load a HF checkpoint's weights into this (already configured) model.

        :func:`checkpoint.dequantize_fp8` is a no-op on a bf16 mirror and converts fp8 tensors
        to ``fp8_dtype`` otherwise. ``fp8_dequantize=False`` refuses a checkpoint with fp8
        tensors (they cannot be read raw). ``fp8_dtype`` is the staging dtype (bf16, as the
        model cards dequantize to; wider only costs memory).
        """
        state = load_hf_safetensors(repo_id, device="cpu", dtype=None)
        if fp8_dequantize:
            import json

            quantization = {}
            if (config_path := repo_file(repo_id, "config.json", optional=True)) is not None:
                with open(config_path) as f:
                    quantization = json.load(f).get("quantization_config") or {}
            state = dequantize_fp8(
                state, dtype=fp8_dtype, block_size=quantization.get("weight_block_size")
            )
        else:
            quantized = [name for name, t in state.items() if t.dtype in FP8_DTYPES]
            if quantized:
                raise ValueError(
                    f"fp8_dequantize=False, but {len(quantized)} of this checkpoint's tensors "
                    f"are fp8 with separate scales (e.g. {quantized[0]}): read as floats they "
                    "would be wrong by their scale factor. Leave the dequantization on, or "
                    "build from the -BF16 mirror of the same model, which needs none."
                )
        load_hf_weights(self, state)
        return self


# --------------------------------------------------------------------------------------
# HuggingFace checkpoint -> reference module
# --------------------------------------------------------------------------------------


def patch_grid(image_size: int | tuple[int, int], patch: int, merge: int) -> tuple[int, int]:
    """(grid_h, grid_w) for a square side or an (H, W) pair of pixel sizes.

    Both sides must be a multiple of ``patch * merge``: the patch grid has to tile with
    14x14 patches AND fold by the 2x2 merge, which is the processor's own constraint
    (it rounds to ``patch_size * spatial_merge_size``).
    """
    height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
    step = patch * merge
    for name, value in (("height", height), ("width", width)):
        if value <= 0 or value % step:
            raise ValueError(
                f"image {name} {value} must be a positive multiple of "
                f"patch_size * spatial_merge_size ({step})"
            )
    return height // patch, width // patch


def config_from_pretrained(
    repo_id: str, *, image_size: int | tuple[int, int] = 448
) -> Ministral3Config:
    """The config for a HF repo or local checkpoint dir at a pinned geometry (no weights).

    Cheap enough for the host-side tools that want the geometry without loading billions
    of parameters.
    """
    import json

    with open(repo_file(repo_id, "config.json")) as f:
        hf_config = json.load(f)
    vision = hf_config["vision_config"]
    grid_h, grid_w = patch_grid(
        image_size, vision["patch_size"], hf_config.get("spatial_merge_size", 2)
    )
    config = Ministral3Config.from_hf_dict(hf_config, grid_h=grid_h, grid_w=grid_w)
    config.vision.spatial_merge_size = int(hf_config.get("spatial_merge_size", 2))
    config.vision.validate()
    return config


#: vision block parameter (relative) -> its HF name under vision_tower.transformer.layers.<i>.
_BLOCK_MAP = {
    "attention_norm.weight": "attention_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "q_proj.weight": "attention.q_proj.weight",
    "k_proj.weight": "attention.k_proj.weight",
    "v_proj.weight": "attention.v_proj.weight",
    "o_proj.weight": "attention.o_proj.weight",
    "feed_forward.gate_proj.weight": "feed_forward.gate_proj.weight",
    "feed_forward.up_proj.weight": "feed_forward.up_proj.weight",
    "feed_forward.down_proj.weight": "feed_forward.down_proj.weight",
}


def _getter(state: dict):
    """``state``'s lookup, with a message naming what a checkpoint was missing."""

    def get(name: str) -> torch.Tensor:
        try:
            return state[name]
        except KeyError:
            raise KeyError(f"missing checkpoint tensor {name!r}") from None

    return get


@torch.no_grad()
def load_hf_weights(model: Ministral3ForConditionalGeneration, state: dict) -> None:
    """Copy a HF Ministral 3 state dict into the reference model.

    The decoder is a prefix rename. The vision side flattens the patch Conv2d to a matmul,
    renames ``transformer.layers`` -> ``blocks``, and permutes the merger's input columns
    (see merge_column_order).
    """
    load_text_weights(model, state)
    load_vision_weights(model, state)


@torch.no_grad()
def load_text_weights(model: Ministral3ForConditionalGeneration, state: dict) -> None:
    """The decoder half of :func:`load_hf_weights`: a prefix rename and the LM head."""
    cfg = model.config
    get = _getter(state)

    # language_model.model.* -> text_model.* (identical leaf layout).
    prefix = "language_model.model."
    text_state = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    missing, unexpected = model.text_model.load_state_dict(text_state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected decoder keys: {unexpected}")
    observers = {
        name
        for name, module in model.text_model.named_modules()
        if isinstance(module, ActivationObserver)
    }
    missing = [key for key in missing if key.rsplit(".", 1)[0] not in observers]
    if missing:
        raise RuntimeError(f"missing decoder keys: {missing}")
    if cfg.text.tie_word_embeddings:
        model.lm_head.weight = model.text_model.embed_tokens.weight
    else:
        model.lm_head.weight.copy_(get("language_model.lm_head.weight"))


@torch.no_grad()
def load_vision_weights(model: Ministral3ForConditionalGeneration, state: dict) -> None:
    """The Pixtral half of :func:`load_hf_weights`: the tower and the projector."""
    cfg = model.config
    consumed = set()
    lookup = _getter(state)

    def get(name: str) -> torch.Tensor:
        consumed.add(name)
        return lookup(name)

    # --- patch embed: Conv2d (hidden, C, P, P) -> (hidden, C*P*P) matmul + ln_pre.
    conv = get("vision_tower.patch_conv.weight")
    model.vision.patch_embed.proj.weight.copy_(conv.reshape(conv.shape[0], -1))
    model.vision.patch_embed.ln_pre.weight.copy_(get("vision_tower.ln_pre.weight"))

    # --- blocks.
    for i, block in enumerate(model.vision.blocks):
        src = f"vision_tower.transformer.layers.{i}."
        for dst, name in _BLOCK_MAP.items():
            block.get_parameter(dst).copy_(get(src + name))

    # --- projector, with the merge columns permuted into sub-token-major order.
    projector = model.projector
    projector.norm.weight.copy_(get("multi_modal_projector.norm.weight"))
    merging = get("multi_modal_projector.patch_merger.merging_layer.weight")
    order = torch.from_numpy(merge_column_order(cfg.vision.hidden_size, cfg.vision.merge_unit))
    projector.merging_layer.weight.copy_(merging[:, order])
    projector.linear_1.weight.copy_(get("multi_modal_projector.linear_1.weight"))
    projector.linear_2.weight.copy_(get("multi_modal_projector.linear_2.weight"))

    unused = sorted(
        k
        for k in state
        if k.startswith(("vision_tower.", "multi_modal_projector.")) and k not in consumed
    )
    if unused:
        raise RuntimeError(f"unexpected vision/projector keys: {unused}")


# --------------------------------------------------------------------------------------
# Quantization
# --------------------------------------------------------------------------------------


def smoothquant_groups(model: Ministral3ForConditionalGeneration) -> list[list[QuantLinear]]:
    """Input-sharing linear groups across both towers.

    q/k/v and gate/up each share a norm output; o_proj, down_proj and the projector's
    linears are singletons.
    """
    groups: list[list[QuantLinear]] = []
    for block in model.vision.blocks:
        groups.append([block.q_proj, block.k_proj, block.v_proj])
        groups.append([block.o_proj])
    for layer in model.text_model.layers:
        attn = layer.self_attn
        groups.append([attn.q_proj, attn.k_proj, attn.v_proj])
        groups.append([attn.o_proj])
    for mlp in model.modules():
        if isinstance(mlp, SwiGLUMLP):
            groups.append([mlp.gate_proj, mlp.up_proj])
            groups.append([mlp.down_proj])
    projector = model.projector
    groups += [[projector.merging_layer], [projector.linear_1], [projector.linear_2]]
    return groups


def quantize_model(model, calibration, *, smooth_alpha=0.8, qk_alpha=None) -> None:
    """Calibrate + enable W8A8 over the whole VLM through the shared step
    (`vlm_quant.calibrate_and_quantize`) with this family's `QUANT_RECIPE`; ``smooth_alpha`` /
    ``qk_alpha`` None turn that smoothing off. The LUT ranges are the caller's to record."""
    calibrate_and_quantize(
        model,
        calibration,
        dataclasses.replace(QUANT_RECIPE, smooth_alpha=smooth_alpha, qk_alpha=qk_alpha),
        luts=None,
    )


#: How this family quantizes, for the shared `vlm_quant.calibrate_and_quantize` step: min/max
#: observers throughout, SmoothQuant at 0.8, and no QK smoothing (neither tower has QK-Norm).
QUANT_RECIPE = VlmQuantRecipe(
    groups=smoothquant_groups,
    architecture="ministral3",
    vision=lambda model: model.vision,
    smooth_alpha=0.8,
    qk_alpha=None,
)


class Ministral3Architecture(LLMArchitecture):
    """Step 1 for Ministral 3: load + quantize the torch reference.

    The vision graph (vision_impl) and the per-layer decoder (text_impl) share the
    quantized bundle this owns.
    """

    name = "ministral3"

    def load_pretrained(self, repo_id, **kwargs):
        """Build the float reference.

        Build artifacts through ``pipeline.build_artifacts``: a text-only calibration leaves
        the vision observers empty and fails the export.
        """
        return Ministral3ForConditionalGeneration.from_pretrained(repo_id, **kwargs)

    def quantize(self, model, calibration, *, smooth_alpha=0.8, qk_alpha=None):
        # qk_alpha is forced to None: no QK-Norm in either tower (see quantize_model).
        quantize_model(model, calibration, smooth_alpha=smooth_alpha, qk_alpha=None)

    def record_lut_ranges(self, model, calibration):
        _record_lut_ranges(model, calibration)

    def num_layers(self, model):
        return model.config.text.num_hidden_layers

    def config_to_dict(self, model_config):
        return asdict(model_config)

    def config_from_dict(self, data):
        return Ministral3Config(**data)

    def export_host_io(self, model):
        text = model.config.text
        host = {
            "embed_weight": model.text_model.embed_tokens.weight.detach()
            .cpu()
            .to(torch.float16)
            .numpy(),
            "final_norm_weight": model.text_model.norm.weight.detach()
            .cpu()
            .to(torch.float32)
            .numpy(),
            "rms_eps": np.float32(text.rms_norm_eps),
            "head_dim": np.int64(text.head_dim),
            "num_q_heads": np.int64(text.num_attention_heads),
            "rope_theta": np.float64(text.rope_theta),
            # The YaRN frequencies themselves, so the runtime need not re-derive the ramp.
            "rope_inv_freq": text.inv_freq().cpu().to(torch.float64).numpy(),
            # The position-based softmax temperature the host folds into Q's tables.
            "attn_temperature_beta": np.float64(text.attn_temperature_beta),
            "attn_temperature_period": np.int64(text.rope_original_max_position_embeddings),
            "image_token_id": np.int64(model.config.image_token_id),
        }
        # Untied checkpoints (the 8B) need their own lm_head; tied ones (the 3B) reuse
        # embed_weight.
        if not text.tie_word_embeddings:
            host["lm_head_weight"] = model.lm_head.weight.detach().cpu().to(torch.float16).numpy()
        return host


register_architecture(Ministral3Architecture())
