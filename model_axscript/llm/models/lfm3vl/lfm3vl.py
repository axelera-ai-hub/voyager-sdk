# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Self-contained LFM3-VL reference (LFM3-VL vision tower + LFM3 decoder) in PyTorch.

LFM3-VL-2B is the LFM3-1.7B decoder (``models/lfm3``) fed by a 164M vision tower through a
two-layer connector. The tower is built from LFM2 layers, which is what lets its device
side reuse the LFM2 kernels:

* a linear **patchifier** over host-flattened patches (``C * T * P * P`` = 1536 features,
  the temporal axis a duplicated still frame for a picture) and an RMSNorm;
* 14 layers alternating a **gated 2D convolution** (``in_proj`` -> B, C, x; B*x through a
  3x3 depthwise conv over the patch grid; C*; ``out_proj``) and **bidirectional GQA
  attention** with QK RMSNorm and a 2-D axial RoPE; every layer ends in a SwiGLU MLP. These
  are LFM2's short-conv and attention layers with the causal 1-D conv made a 2-D one and
  the causal mask dropped;
* the **connector**: a LayerNorm, a 2x2 fold of neighbouring patches into one token, then
  a GELU MLP into the decoder width.

**Token order.** The checkpoint's processor emits patches in 2x2 merge-block order, and the
checkpoint's conv layers permute to raster order around every convolution. This port keeps
the tower in RASTER order instead: attention, the norms and the MLPs are per-token (and the
RoPE positions travel with their tokens), so the order only matters to the convolution,
which wants raster, and to the connector's fold, which does one 2x2 regroup. That is one
permute per picture rather than two per conv layer.

**Positions.** The axial RoPE rotates the first half of a head's angle vector by the patch
row and the second half by the patch column (16 frequencies each at head_dim 64), the same
rotate-half pairing as the decoder's, so on device it is the LFM2 attention kernel's own
table with these angles in it.
"""

from __future__ import annotations

import dataclasses

from dataclasses import asdict, dataclass, field, replace
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...checkpoint import load_hf_safetensors
from ...modules import RMSNorm
from ...quant import ActivationObserver, QuantLinear, exclude_input_clip
from ...vlm_quant import VlmQuantRecipe, calibrate_and_quantize
from ...quant import record_lut_ranges as _record_lut_ranges
from ..architecture import LLMArchitecture, register_architecture
from ..lfm2.lfm2 import LFM2Config, Lfm2DecoderLayer, Lfm2ShortConv, _quant_linear_kwargs
from ..lfm2.lfm2 import _remap_hf_key as _remap_lfm2_key
from ..lfm2.lfm2 import smoothquant_groups as _lfm2_groups
from ..lfm2vl.lfm2vl import Lfm2VlConnector
from ..lfm3.lfm3 import LFM3Config, Lfm3Model
from ..lfm3.lfm3 import _remap_hf_key as _remap_lfm3_key

PWORD = 64


@dataclass
class Lfm3VlVisionConfig:
    """Vision tower + connector hyperparameters, and the compile-pinned patch grid.

    Defaults are LFM3-VL-2B's at a 32x32 grid (512x512 pixels): 1024 tower tokens in, 256
    image tokens out. The grid is part of the config because the device graph is compiled
    for one token count.
    """

    hidden_size: int = 1024
    intermediate_size: int = 2560
    num_heads: int = 16
    num_kv_heads: int = 8
    layer_types: tuple[str, ...] = ("conv", "conv") + ("full_attention", "conv") * 6
    conv_kernel_size: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    num_channels: int = 3
    spatial_merge_size: int = 2
    rope_theta: float = 1_000_000.0
    norm_eps: float = 1e-5

    # --- connector (HF's multi_modal_projector); names follow Lfm2VlConnector -------------
    layernorm_eps: float = 1e-6
    projector_hidden_size: int = 4096
    out_hidden_size: int = 2048
    projector_use_layernorm: bool = False  # the one LayerNorm is the vision-width `norm`
    norm_n_luts: int = 2
    gelu_n_luts: int = 1

    grid_h: int = 32
    grid_w: int = 32
    #: The checkpoint processor's pixel budget (its processor_config.json ``size``), which
    #: decides the grid it sizes a picture to.
    min_pixels: int = 65536
    max_pixels: int = 16777216

    def __post_init__(self) -> None:
        self.layer_types = tuple(self.layer_types)

    @property
    def depth(self) -> int:
        return len(self.layer_types)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.temporal_patch_size * self.patch_size**2

    @property
    def num_patches(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def seq_len(self) -> int:
        return self.num_patches

    @property
    def merge_unit(self) -> int:
        return self.spatial_merge_size**2

    @property
    def merged_dim(self) -> int:
        return self.hidden_size * self.merge_unit

    @property
    def num_merged(self) -> int:
        return self.num_patches // self.merge_unit

    @property
    def image_shape(self) -> tuple[int, int]:
        return self.grid_h * self.patch_size, self.grid_w * self.patch_size

    def validate(self) -> None:
        if self.num_patches % PWORD:
            # Keeps the tower free of padded tokens: no padded key mask, and the conv's
            # (H, W) view of the token axis has no pad rows in it.
            raise ValueError(f"patch count {self.num_patches} must be a multiple of {PWORD}")
        if self.grid_h % self.spatial_merge_size or self.grid_w % self.spatial_merge_size:
            raise ValueError(f"patch grid {self.grid_h}x{self.grid_w} must divide by the merge")

    def layer_config(self) -> LFM2Config:
        """The LFM2 config the tower's layers are built from (and the device kernels read).

        ``conv_L_cache`` is the 3x3 kernel's tap count: the depthwise weight is carried as
        LFM2's ``[C, 1, K]`` with K = 9 taps in row-major (kh, kw) order.
        """
        return LFM2Config(
            vocab_size=PWORD,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.depth,
            num_attention_heads=self.num_heads,
            num_key_value_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            full_attn_idxs=tuple(i for i, t in enumerate(self.layer_types) if t != "conv"),
            conv_L_cache=self.conv_kernel_size**2,
            block_auto_adjust_ff_dim=False,
            max_position_embeddings=max(self.grid_h, self.grid_w),
            norm_eps=self.norm_eps,
            rope_theta=self.rope_theta,
            quantize_attention=True,
            quantize_conv=True,
        )

    @classmethod
    def from_hf_dict(cls, cfg: dict, *, grid_h: int, grid_w: int) -> "Lfm3VlVisionConfig":
        vision = cfg["vision_config"]
        if vision["rope_parameters"].get("rope_type") != "axial":
            raise NotImplementedError("only the axial vision RoPE is supported")
        # What the connector kernel hard-wires: a GELU MLP with biases folding the processor's
        # own merge blocks. A checkpoint that differs is refused here, not mis-run.
        merge = vision["spatial_merge_size"]
        if cfg.get("downsample_factor", merge) != merge:
            raise NotImplementedError(
                f"downsample_factor {cfg['downsample_factor']} != spatial_merge_size {merge}"
            )
        if cfg.get("projector_hidden_act", "gelu") != "gelu":
            raise NotImplementedError(f"projector_hidden_act {cfg['projector_hidden_act']!r}")
        if not cfg.get("projector_bias", True):
            raise NotImplementedError("a projector without biases")
        return cls(
            hidden_size=vision["hidden_size"],
            intermediate_size=vision["intermediate_size"],
            num_heads=vision["num_attention_heads"],
            num_kv_heads=vision["num_key_value_heads"],
            layer_types=tuple(vision["layer_types"]),
            conv_kernel_size=vision["conv_kernel_size"],
            patch_size=vision["patch_size"],
            temporal_patch_size=vision["temporal_patch_size"],
            num_channels=vision.get("in_channels", 3),
            spatial_merge_size=vision["spatial_merge_size"],
            rope_theta=float(vision["rope_parameters"]["rope_theta"]),
            norm_eps=vision.get("norm_eps", 1e-5),
            layernorm_eps=cfg.get("projector_layer_norm_eps", 1e-6),
            projector_hidden_size=cfg["projector_hidden_size"],
            out_hidden_size=cfg["text_config"]["hidden_size"],
            grid_h=grid_h,
            grid_w=grid_w,
        )


@dataclass
class Lfm3VlConfig:
    """The whole model: an LFM3 text config + the vision/connector config + token ids."""

    text: LFM3Config = field(default_factory=LFM3Config)
    vision: Lfm3VlVisionConfig = field(default_factory=Lfm3VlVisionConfig)
    image_token_id: int = 125030

    @property
    def num_hidden_layers(self) -> int:
        return self.text.num_hidden_layers

    # The decoder's causal-LM fields, read off the model config by the decoder artifact's
    # HuggingFace metadata (`huggingface.text_config` fallback).
    vocab_size = property(lambda self: self.text.vocab_size)
    hidden_size = property(lambda self: self.text.hidden_size)
    max_position_embeddings = property(lambda self: self.text.max_position_embeddings)
    tie_word_embeddings = property(lambda self: self.text.tie_word_embeddings)

    def __post_init__(self) -> None:
        if isinstance(self.text, dict):
            self.text = LFM3Config(**self.text)
        if isinstance(self.vision, dict):
            self.vision = Lfm3VlVisionConfig(**self.vision)
        self.text.full_attn_idxs = tuple(self.text.full_attn_idxs)
        self.text.swa_idxs = tuple(self.text.swa_idxs)

    @classmethod
    def from_hf_dict(cls, cfg: dict, *, grid_h: int, grid_w: int) -> "Lfm3VlConfig":
        text = replace(LFM3Config.from_hf_dict(cfg["text_config"]), quantize_conv=True)
        if not cfg.get("tie_word_embeddings", text.tie_word_embeddings):
            # The host lm_head is the embedding table: nothing exports a separate head.
            raise NotImplementedError("an untied lm_head; this port reuses the embeddings")
        return cls(
            text=text,
            vision=Lfm3VlVisionConfig.from_hf_dict(cfg, grid_h=grid_h, grid_w=grid_w),
            image_token_id=cfg["image_token_id"],
        )


def config_from_pretrained(repo_id: str, *, image_size=512) -> Lfm3VlConfig:
    """The config for a HF repo or local checkpoint dir at a pinned geometry (no weights)."""
    import json

    from ...checkpoint import repo_file

    with open(repo_file(repo_id, "config.json")) as f:
        hf_config = json.load(f)
    height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
    patch = hf_config["vision_config"]["patch_size"]
    if height % patch or width % patch:
        raise ValueError(f"image size {height}x{width} must divide by the patch size {patch}")
    config = Lfm3VlConfig.from_hf_dict(hf_config, grid_h=height // patch, grid_w=width // patch)
    config.vision.validate()
    return config


# --------------------------------------------------------------------------------------
# Host-side geometry and preprocessing: numpy, shared by the reference and the runtime.
# --------------------------------------------------------------------------------------


def axial_angles(cfg: Lfm3VlVisionConfig) -> np.ndarray:
    """(num_patches, head_dim // 2) RoPE angles of the raster-ordered tokens, float64.

    Row ``h * grid_w + w`` is ``[h * inv_freq, w * inv_freq]`` with ``inv_freq`` the
    ``head_dim // 4`` frequencies of a ``head_dim // 2`` axis, as the checkpoint's axial
    rotary embedding computes them.
    """
    spatial = cfg.head_dim // 2
    inv = 1.0 / (cfg.rope_theta ** (np.arange(0, spatial, 2, dtype=np.float64) / spatial))
    rows, cols = np.meshgrid(np.arange(cfg.grid_h), np.arange(cfg.grid_w), indexing="ij")
    return np.concatenate(
        [rows.reshape(-1, 1) * inv[None], cols.reshape(-1, 1) * inv[None]], axis=1
    )


# Follows smart_resize in the LiquidAI/LFM3-VL-2B processor code
# (image_processing_lfm3_vl.py on Hugging Face), Copyright 2026 The HuggingFace Team, Apache
# License 2.0. See licenses/LICENSE-transformers.txt for the license text.
def smart_resize(height: int, width: int, cfg: Lfm3VlVisionConfig) -> tuple[int, int]:
    """The (height, width) the checkpoint's processor resizes a picture to.

    A port of its ``smart_resize``: each side rounded to the merged-patch size, the area held
    inside the processor's pixel budget, the aspect ratio kept as closely as that allows.
    """
    factor = cfg.patch_size * cfg.spatial_merge_size
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > cfg.max_pixels:
        beta = math.sqrt(height * width / cfg.max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < cfg.min_pixels:
        beta = math.sqrt(cfg.min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def fit_image(image, cfg: Lfm3VlVisionConfig):
    """Stretch a picture to the compiled geometry: the explicit opt-in for any picture."""
    from PIL import Image

    height, width = cfg.image_shape
    return image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)


def preprocess(image, cfg: Lfm3VlVisionConfig, *, fit: bool = False) -> np.ndarray:
    """A PIL picture -> ``(num_patches, patch_dim)`` float32 patches in RASTER order.

    The checkpoint's processor at the compiled grid: bicubic resize to its size, rescale to
    [0, 1], normalize with mean = std = 0.5, patchify with each patch's features in (channel,
    frame, row, column) order, the still frame duplicated over the temporal axis.

    A picture the processor would size to ANOTHER grid is refused, naming the size to use,
    because stretching it silently changes what the model sees. ``fit`` opts in to that
    stretch (``fit_image``).
    """
    from PIL import Image

    height, width = cfg.image_shape
    if not fit:
        wanted = smart_resize(image.height, image.width, cfg)
        if wanted != (height, width):
            raise ValueError(
                f"a {image.width}x{image.height} picture is sized to {wanted[1]}x{wanted[0]} by "
                f"the checkpoint's processor, but the tower is compiled for {width}x{height}; "
                f"resize it to {width}x{height} first, or pass fit=True to stretch it there"
            )
    pixels = np.asarray(
        image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC), np.float32
    )
    pixels = (pixels / 255.0 - 0.5) / 0.5
    p, t = cfg.patch_size, cfg.temporal_patch_size
    grid = pixels.reshape(cfg.grid_h, p, cfg.grid_w, p, cfg.num_channels)
    grid = grid.transpose(0, 2, 4, 1, 3)  # (gh, gw, C, P, P)
    framed = np.repeat(grid[:, :, :, None], t, axis=3)  # (gh, gw, C, T, P, P)
    return np.ascontiguousarray(framed.reshape(cfg.num_patches, cfg.patch_dim))


def fold_raster(hidden: torch.Tensor, cfg: Lfm3VlVisionConfig) -> torch.Tensor:
    """``(B, N, C)`` raster tokens -> ``(B, N / 4, 4C)``, each 2x2 block one row.

    The block's four tokens are concatenated row-major ((0, 0), (0, 1), (1, 0), (1, 1)),
    which is the checkpoint's merge-block order, so this equals its projector reshape.
    """
    b, _, c = hidden.shape
    m = cfg.spatial_merge_size
    x = hidden.reshape(b, cfg.grid_h // m, m, cfg.grid_w // m, m, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(b, cfg.num_merged, cfg.merged_dim)


# --------------------------------------------------------------------------------------
# Torch fake-quant reference
# --------------------------------------------------------------------------------------


class Lfm3VlSpatialConv(Lfm2ShortConv):
    """LFM2's gated short conv with a 3x3 depthwise conv over the raster patch grid.

    Built through ``Lfm2ShortConv`` (W8A8 in/out projections, a symmetric per-channel
    QuantConv1d) so the export and the device packer treat it as an LFM2 conv with 9 taps.
    """

    def __init__(self, config: LFM2Config, grid: tuple[int, int]) -> None:
        super().__init__(config)
        self.grid = grid

    def forward(self, hidden_states, cos=None, sin=None, attention_mask=None):
        b, n, c = hidden_states.shape
        bcx = self.in_proj(hidden_states)
        gate_b, gate_c, x = bcx.chunk(3, dim=-1)
        # The LFM2 layer config sets quantize_conv, so the conv is always a QuantConv1d.
        bx = self.conv.act_observer((gate_b * x).transpose(1, 2))  # [B, C, N]
        weight = self.conv._quantized_weight()
        k = int(round(weight.shape[-1] ** 0.5))
        out = F.conv2d(
            bx.reshape(b, c, *self.grid),
            weight.reshape(c, 1, k, k),
            groups=c,
            padding=k // 2,
        )
        return self.out_proj(gate_c * out.reshape(b, c, n).transpose(1, 2))


class Lfm3VlVisionLayer(Lfm2DecoderLayer):
    """One tower layer: LFM2's layer, its conv replaced by the spatial conv."""

    def __init__(self, config: LFM2Config, layer_idx: int, grid: tuple[int, int]) -> None:
        super().__init__(config, layer_idx)
        if not self.is_attention_layer:
            self.conv = Lfm3VlSpatialConv(config, grid)
        # A vision tower: the down_proj clip is measured on text decoders only.
        exclude_input_clip(self)


class Lfm3VlConnector(Lfm2VlConnector):
    """LayerNorm -> 2x2 fold (from raster order) -> GELU MLP."""

    def __init__(self, cfg: Lfm3VlVisionConfig, **quant_kwargs) -> None:
        super().__init__(cfg, **quant_kwargs)
        self.vision_config = cfg

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = fold_raster(self.norm(hidden_states), self.vision_config)
        x = F.gelu(self.gelu_range(self.linear_fc1(x) + self.fc1_bias))
        return self.linear_fc2(x) + self.fc2_bias


class Lfm3VlVisionModel(nn.Module):
    """Patchifier -> embedding norm -> layers (raster order) -> connector."""

    def __init__(self, cfg: Lfm3VlVisionConfig) -> None:
        super().__init__()
        cfg.validate()
        self.config = cfg
        layer_cfg = cfg.layer_config()
        qkw = _quant_linear_kwargs(layer_cfg)
        # Symmetric input quant, so the host quantizes pixels with a single scale.
        self.patchifier = QuantLinear(
            cfg.patch_dim, cfg.hidden_size, **{**qkw, "act_symmetric": True}
        )
        self.embedding_norm = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        grid = (cfg.grid_h, cfg.grid_w)
        self.blocks = nn.ModuleList(
            [Lfm3VlVisionLayer(layer_cfg, i, grid) for i in range(cfg.depth)]
        )
        self.connector = Lfm3VlConnector(cfg, **qkw)
        angles = torch.from_numpy(axial_angles(cfg)).to(torch.float32)
        emb = torch.cat([angles, angles], dim=-1)[None]
        self.register_buffer("rope_cos", emb.cos(), persistent=False)
        self.register_buffer("rope_sin", emb.sin(), persistent=False)

    def _encode_one(self, patches: torch.Tensor) -> torch.Tensor:
        hidden = self.embedding_norm(self.patchifier(patches.unsqueeze(0)))
        cos, sin = self.rope_cos.to(hidden.dtype), self.rope_sin.to(hidden.dtype)
        for block in self.blocks:
            hidden = block(hidden, cos, sin, None)  # bidirectional
        return self.connector(hidden)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """``(n_images * num_patches, patch_dim)`` raster patches -> ``(1, n * merged, out)``."""
        n = self.config.num_patches
        if patches.shape[0] % n:
            raise ValueError(f"{patches.shape[0]} patch rows is not a whole number of images")
        return torch.cat(
            [self._encode_one(patches[i : i + n]) for i in range(0, patches.shape[0], n)], dim=1
        )


class Lfm3VlForConditionalGeneration(nn.Module):
    """The full VLM. ``forward`` takes one sample dict, as the PTQ toolkit calls it::

    {"input_ids": (1, T) int64, "patches": (n * num_patches, patch_dim) float or None}
    """

    def __init__(self, config: Lfm3VlConfig) -> None:
        super().__init__()
        self.config = config
        self.visual = Lfm3VlVisionModel(config.vision)
        self.text_model = Lfm3Model(config.text)
        self.lm_head = nn.Linear(config.text.hidden_size, config.text.vocab_size, bias=False)
        self.lm_head.weight = self.text_model.embed_tokens.weight

    @property
    def device(self) -> torch.device:
        return self.text_model.embed_tokens.weight.device

    def input_embeddings(self, sample: dict) -> torch.Tensor:
        """Token embeddings with the image embeddings scattered over the placeholders."""
        input_ids = torch.as_tensor(sample["input_ids"]).reshape(1, -1).to(self.device)
        embeds = self.text_model.embed_tokens(input_ids)
        patches = sample.get("patches")
        if patches is None:
            return embeds
        merged = self.visual(torch.as_tensor(patches).to(device=self.device, dtype=embeds.dtype))
        mask = (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(embeds)
        return embeds.masked_scatter(mask, merged.reshape(-1, embeds.shape[-1]))

    def forward(self, sample) -> torch.Tensor:
        if torch.is_tensor(sample):
            sample = {"input_ids": sample}
        hidden = self.text_model(
            inputs_embeds=self.input_embeddings(sample),
            bidirectional=bool(sample.get("bidirectional", False)),
        )
        return self.lm_head(hidden)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "LiquidAI/LFM3-VL-2B",
        *,
        image_size=512,
        dtype: torch.dtype = torch.float32,
        device="cpu",
        quantize_attention: bool = True,
    ) -> "Lfm3VlForConditionalGeneration":
        """Load a HF LFM3-VL checkpoint with the vision tower pinned to ``image_size``.

        ``quantize_attention`` fake-quantizes the DECODER's SDPA, whose calibrated scales the
        device kernel binds (the tower's attention is always quantized).
        """
        config = config_from_pretrained(repo_id, image_size=image_size)
        config = replace(config, text=replace(config.text, quantize_attention=quantize_attention))
        model = cls(config).to(device=device, dtype=dtype)
        load_hf_weights(model, load_hf_safetensors(repo_id, device="cpu", dtype=None))
        return model.eval()


# --------------------------------------------------------------------------------------
# HuggingFace checkpoint -> reference module
# --------------------------------------------------------------------------------------

_TEXT_PREFIX = "model.language_model."
_VISION_PREFIX = "model.vision_tower."
_PROJECTOR_PREFIX = "model.multi_modal_projector."
#: connector parameter -> checkpoint name.
_CONNECTOR_MAP = {
    "norm.weight": "layer_norm.weight",
    "norm.bias": "layer_norm.bias",
    "linear_fc1.weight": "linear_1.weight",
    "fc1_bias": "linear_1.bias",
    "linear_fc2.weight": "linear_2.weight",
    "fc2_bias": "linear_2.bias",
}


def _load_strict(module: nn.Module, state: dict, what: str, loaded_apart: str = "") -> None:
    """``load_state_dict`` that tolerates only the observers' non-persistent buffers and the
    parameters under ``loaded_apart``, which the caller fills from another prefix."""
    missing, unexpected = module.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected {what} keys: {unexpected}")
    observers = {
        f"{name}.{buf}"
        for name, m in module.named_modules()
        if isinstance(m, ActivationObserver)
        for buf, _ in m.named_buffers()
    }
    missing = [
        k
        for k in missing
        if k not in observers and not (loaded_apart and k.startswith(loaded_apart))
    ]
    if missing:
        raise RuntimeError(f"missing {what} keys: {missing}")


@torch.no_grad()
def load_hf_weights(model: Lfm3VlForConditionalGeneration, state: dict) -> None:
    """Copy a HF LFM3-VL state dict into the reference model."""
    text = {
        _remap_lfm3_key(k[len(_TEXT_PREFIX) :]): v
        for k, v in state.items()
        if k.startswith(_TEXT_PREFIX)
    }
    _load_strict(model.text_model, text, "text-tower")
    model.lm_head.weight = model.text_model.embed_tokens.weight

    vision = {}
    for key, value in state.items():
        if not key.startswith(_VISION_PREFIX):
            continue
        name = _remap_lfm2_key(key[len(_VISION_PREFIX) :])
        name = name.replace("layers.", "blocks.", 1).replace("conv.spatial_conv.", "conv.conv.")
        if name.endswith("conv.conv.weight"):
            value = value.reshape(value.shape[0], 1, -1)  # [C, 1, 3, 3] -> [C, 1, 9]
        vision[name] = value
    _load_strict(model.visual, vision, "vision-tower", loaded_apart="connector.")
    for dst, src in _CONNECTOR_MAP.items():
        model.visual.connector.get_parameter(dst).copy_(state[_PROJECTOR_PREFIX + src])


# --------------------------------------------------------------------------------------
# Quantization + architecture
# --------------------------------------------------------------------------------------


def smoothquant_groups(model: Lfm3VlForConditionalGeneration) -> list[list[QuantLinear]]:
    """Input-sharing linear groups across both towers.

    The tower's layers group as LFM2's; the connector's two linears and the patchifier
    each stand alone (the patchifier stays out so its input quant is the plain symmetric
    scale the host applies to pixels); the decoder groups as LFM2's too, which takes in
    LFM3's head gate through `shared_input_linears`.
    """
    connector = model.visual.connector
    groups = _lfm2_groups(model.visual.blocks)
    groups += [[connector.linear_fc1], [connector.linear_fc2]]
    return groups + _lfm2_groups(model.text_model)


def quantize_model(model, calibration, *, smooth_alpha=0.8, qk_alpha=0.5) -> None:
    """Calibrate + enable W8A8 over the whole VLM through the shared step
    (`vlm_quant.calibrate_and_quantize`) with this family's `QUANT_RECIPE`; ``smooth_alpha`` /
    ``qk_alpha`` None turn that smoothing off. The LUT ranges are the caller's to record."""
    calibrate_and_quantize(
        model,
        calibration,
        dataclasses.replace(QUANT_RECIPE, smooth_alpha=smooth_alpha, qk_alpha=qk_alpha),
        luts=None,
    )


#: How this family quantizes, for the shared `vlm_quant.calibrate_and_quantize` step.
#: min/max, NOT lfm2vl's percentile: on this tower percentile clipping costs accuracy.
#: Fake-quant tower output against fp32, token cosine on two COCO pictures: 0.86 / 0.81 with
#: p=99.99, 0.93 / 0.91 with min/max (48 DocVQA samples).
QUANT_RECIPE = VlmQuantRecipe(
    groups=smoothquant_groups,
    architecture="lfm3vl",
    calib_method="minmax",
    smooth_alpha=0.8,
    qk_alpha=0.5,
)


class Lfm3VlArchitecture(LLMArchitecture):
    """LFM3-VL: load + quantize the torch reference (both towers share one bundle)."""

    name = "lfm3vl"

    def load_pretrained(self, repo_id, **kwargs):
        return Lfm3VlForConditionalGeneration.from_pretrained(repo_id, **kwargs)

    def quantize(self, model, calibration, *, smooth_alpha=0.8, qk_alpha=0.5, **_unused):
        quantize_model(model, calibration, smooth_alpha=smooth_alpha, qk_alpha=qk_alpha)

    def record_lut_ranges(self, model, calibration):
        _record_lut_ranges(model, calibration)

    def num_layers(self, model):
        return model.config.text.num_hidden_layers

    def config_to_dict(self, model_config):
        return asdict(model_config)

    def config_from_dict(self, data):
        return Lfm3VlConfig(**data)

    def export_host_io(self, model):
        text = model.config.text
        return {
            "embed_weight": model.text_model.embed_tokens.weight.detach()
            .cpu()
            .to(torch.float16)
            .numpy(),
            "final_norm_weight": model.text_model.embedding_norm.weight.detach()
            .cpu()
            .to(torch.float32)
            .numpy(),
            "rms_eps": np.float32(text.norm_eps),
            "head_dim": np.int64(text.head_dim),
            "num_q_heads": np.int64(text.num_attention_heads),
            "rope_theta": np.float64(text.rope_theta),
            "partial_rotary_factor": np.float64(text.partial_rotary_factor),
            "swa_rope_theta": np.float64(text.swa_rope_theta),
            "sliding_window": np.int64(text.sliding_window),
            "image_token_id": np.int64(model.config.image_token_id),
        }


register_architecture(Lfm3VlArchitecture())
