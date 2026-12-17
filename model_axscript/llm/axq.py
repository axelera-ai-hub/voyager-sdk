# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""AxQ fake-quantization: the torch mirror of the Europa AxQ weight formats.

The device-side spec is ``ops/AXQ_FORMAT.md``; the numpy encoders that feed the RVV
unpack kernels live in ``ops/rot_int4_rvv.py``. This module is the third face of the
same format -- a torch, CPU, bf16 implementation that quantize-dequantizes a whole
model in place so accuracy can be measured before any of it is compiled. AxQ4 comes out
bit-identical to the numpy encoder; AxQ6 differs on the handful of scale blocks where
two codes tie at exactly equal MSE and the two libraries' reductions break the tie
differently, at no cost in error. ``tests/test_axq.py`` pins both.

A format is named ``AxQ<bits>[_H][_S]``:

* **tier** 4 / 6 / 8 -- int4 + a 4-bit code per 8 weights (4.50 bpw), int5 + a 3-bit
  code per 4 (5.75 bpw), or plain int8 (8.00 bpw). Every tier carries one fp16 scale
  per output channel and nothing else.
* **_H** -- Hadamard rotation along K, on the weights here and on the activations at
  runtime. Effectively mandatory: it is what makes every tensor quantise alike, so
  bits get allocated by sensitivity rather than by weight distribution.
* **_S** -- SmoothQuant, folded into the weight offline. Applied BEFORE the rotation,
  since the rotation mixes input channels and a per-input-channel scale afterwards
  would mean nothing.

Activations are always AxQ8-shaped: int8, one scale per row (per token), rotated by the
same block as the weight. The per-row scale is what collapses the matmul to a single
int32 accumulation -- see AXQ_FORMAT.md.

MEMORY
======
Written for a 27B model on a 62 GB host. Every encoder works on a band of output rows
(``row_bands``) so peak scratch is bounded by the band, never by the tensor, and the
quantized weight is written back over the original -- no second copy of the model
exists at any point.

Encoding is bf16 in, fp32 scratch, bf16 out. Storing the reconstruction in bf16 rather
than fp32 costs +0.004 / +0.008 / +0.032 points on the 4 / 6 / 8 tiers, against a bf16
rounding floor of 0.166% -- the tier errors themselves reproduce AXQ_FORMAT.md's
6.66 / 3.07 / 0.89% at 6.67 / 3.04 / 0.82%. Only AxQ8 notices, and it is measured
against a bf16 baseline that pays the same 0.166% anyway.
"""

from __future__ import annotations

import functools
import contextlib
import logging
import math
import os
import re
import tempfile
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import QuantSDPA
from .quant import QuantLinear, row_bands

logger = logging.getLogger(__name__)

# The clip-search grids, shared with ops/rot_int4_rvv.py: the step must be chosen
# MSE-optimally and THEN encoded, not derived by rounding the absmax (worth 0.4 points).
_ALPHAS = torch.linspace(0.55, 1.0, 19, dtype=torch.float64)
_S_MULTS = torch.linspace(0.88, 1.06, 10, dtype=torch.float64)
_DC = (-2, -1, 0, 1, 2)
_TINY = 1e-30

#: Rotation block sizes, largest first. Everything on Europa is aligned to at least 64.
ROTATION_BLOCKS = (256, 128, 64)


@dataclass(frozen=True)
class AxQTier:
    """The quantiser of one AxQ tier, before any rotation or smoothing."""

    #: bits in the quant itself (the tier NAME is the effective bits including the code)
    quant_bits: int
    #: quant range; qlo is always -(qhi + 1), matching the device nibble extract
    qhi: int
    #: largest code value; 0 means the tier has no code at all
    code_max: int
    #: weights sharing one code
    scale_block: int
    #: effective bits per weight including the code
    bpw: float

    @property
    def qlo(self) -> int:
        return -(self.qhi + 1)


#: The three tiers. ``max|q| * max|c| <= 127`` is the binding constraint -- the product
#: must be an int8 for the MVM -- which is why a 4-bit code forces int4 (8*15 = 120),
#: int5 caps the code at 3 bits (16*7 = 112), and int8 has no code.
TIERS: dict[int, AxQTier] = {
    4: AxQTier(quant_bits=4, qhi=7, code_max=15, scale_block=8, bpw=4.50),
    6: AxQTier(quant_bits=5, qhi=15, code_max=7, scale_block=4, bpw=5.75),
    8: AxQTier(quant_bits=8, qhi=127, code_max=0, scale_block=0, bpw=8.00),
}

_NAME_RE = re.compile(r"^AxQ(4|6|8)(_H)?(_S)?$|^AxQ(4|6|8)(_HS|_SH)$")


@dataclass(frozen=True)
class AxQFormat:
    """A parsed ``AxQ<bits>[_H][_S]`` name."""

    tier: int
    rotate: bool = True
    smooth: bool = False

    @classmethod
    def parse(cls, name: str | AxQFormat) -> AxQFormat:
        if isinstance(name, AxQFormat):
            return name
        if not _NAME_RE.match(name):
            raise ValueError(f"not an AxQ format name: {name!r}")
        tier = int(re.search(r"\d", name).group())
        suffix = name.split("_", 1)[1] if "_" in name else ""
        return cls(tier=tier, rotate="H" in suffix, smooth="S" in suffix)

    @property
    def quantiser(self) -> AxQTier:
        return TIERS[self.tier]

    @property
    def bpw(self) -> float:
        return self.quantiser.bpw

    @property
    def name(self) -> str:
        return (
            f"AxQ{self.tier}"
            + ("_" if self.rotate or self.smooth else "")
            + ("H" if self.rotate else "")
            + ("S" if self.smooth else "")
        )

    def __str__(self) -> str:
        return self.name


def rotation_block(k: int) -> int:
    """The largest of 256 / 128 / 64 that divides ``k``.

    Weights barely care which; activations decide it, because a rotation only
    neutralises an outlier if it spans the scale block and the activation scale is
    per-row. Prefer 256.
    """
    for block in ROTATION_BLOCKS:
        if k % block == 0:
            return block
    raise ValueError(
        f"K={k} is divisible by none of {ROTATION_BLOCKS}; it needs padding to be rotated"
    )


@functools.lru_cache(maxsize=8)
def hadamard(n: int) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard of order ``n`` (a power of two), float32.

    Symmetric, so the forward rotation ``x @ H.T`` and its inverse ``x_rot @ H`` are
    the same matrix. The DEVICE Hadamard is unnormalised (+-1 entries), so the two
    conventions differ by a factor of the block size; AXQ_FORMAT.md says where that
    goes at pack time. Nothing here is affected -- this module is orthonormal
    throughout, so the rotation is transparent to the reconstruction.
    """
    if n & (n - 1):
        raise ValueError(f"Hadamard order {n} is not a power of two")
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(n)).to(torch.float32)


def rotate(x: torch.Tensor, block: int, *, inverse: bool = False) -> torch.Tensor:
    """Rotate the last axis of ``x`` in blocks of ``block``. Shape is preserved."""
    k = x.shape[-1]
    if k % block:
        raise ValueError(f"K={k} must be a multiple of the rotation block {block}")
    h = hadamard(block).to(device=x.device, dtype=x.dtype)
    blocked = x.reshape(*x.shape[:-1], k // block, block)
    return (blocked @ (h if inverse else h.T)).reshape(x.shape)


def quantize_activation(x: torch.Tensor, *, bits: int = 8) -> torch.Tensor:
    """Per-row symmetric fake-quant: one scale per token, computed at runtime.

    This is what ``act_had_quant_i8_rvv`` emits. The per-row (rather than per-256)
    scale is the whole reason the matmul needs a single accumulator instead of a
    partial every 256 inputs.
    """
    qmax = 2 ** (bits - 1) - 1
    scale = (x.detach().abs().amax(dim=-1, keepdim=True).float() / qmax).clamp_min(_TINY)
    q = torch.clamp(torch.round(x.float() / scale), -qmax, qmax)
    return (q * scale).to(x.dtype)


def encode_rows(w: torch.Tensor, tier: AxQTier, *, s_search_blocks: int = 512):
    """One band of rotated fp32 weights ``(rows, K)`` -> ``(q, code, S)``.

    ``q`` is int8 in ``[qlo, qhi]``, ``code`` is uint8 holding ``16*c`` (the form the
    device nibble extract wants) or empty for a tier with no code, and ``S`` is one
    float32 per output channel. The reconstruction is ``S[:, None] * q * c``.

    The search is the two stages of ``rot_int4_rvv.derive_codes``: an MSE-optimal step
    per scale block, then one S per CHANNEL chosen by that channel's TOTAL error --
    never per sub-block, which is the bug that inflated every early measurement.
    ``s_search_blocks`` caps how many scale blocks the second stage scores; the choice
    is one of ten candidates per channel, and a deterministic stride over a few hundred
    blocks ranks them identically to scoring all of them for a fraction of the cost.
    """
    rows, k = w.shape
    qlo, qhi = tier.qlo, tier.qhi
    if tier.code_max == 0:
        amax = w.abs().amax(dim=1)
        best_s = torch.empty_like(amax)
        best_e = torch.full_like(amax, float("inf"))
        scratch = torch.empty_like(w)
        for alpha in _ALPHAS:
            s = (amax * float(alpha) / qhi).clamp_min(_TINY)
            torch.div(w, s[:, None], out=scratch)
            e = scratch.round_().clamp_(qlo, qhi).mul_(s[:, None]).sub_(w).pow_(2).sum(1)
            take = e < best_e
            best_s = torch.where(take, s, best_s)
            best_e = torch.minimum(e, best_e)
        q = torch.clamp(torch.round(w / best_s[:, None]), qlo, qhi)
        return q.to(torch.int8), torch.empty(rows, 0, dtype=torch.uint8), best_s

    sb = tier.scale_block
    if k % sb:
        raise ValueError(f"K={k} must be a multiple of the scale block {sb}")
    x = w.view(rows, k // sb, sb)
    nb = x.shape[1]

    # Stage 1: the MSE-optimal step per scale block, unconstrained by the code grid.
    amax = x.abs().amax(2)
    step = torch.empty_like(amax)
    err = torch.full_like(amax, float("inf"))
    scratch = torch.empty_like(x)
    for alpha in _ALPHAS:
        s = (amax * float(alpha) / qhi).clamp_min(_TINY)
        torch.div(x, s[..., None], out=scratch)
        e = scratch.round_().clamp_(qlo, qhi).mul_(s[..., None]).sub_(x).pow_(2).sum(2)
        step = torch.where(e < err, s, step)
        err = torch.minimum(e, err)

    # Stage 2: one S per channel. c absorbs the per-block variation; S cannot.
    stride = max(1, nb // s_search_blocks)
    xs = x[:, ::stride] if stride > 1 else x
    step_s = step[:, ::stride] if stride > 1 else step
    peak = step.amax(1)
    scratch_s = torch.empty_like(xs)
    best_S = torch.empty_like(peak)
    best_tot = torch.full_like(peak, float("inf"))
    for mult in _S_MULTS:
        s0 = (peak / tier.code_max * float(mult)).clamp_min(_TINY)
        c0 = torch.round(step_s / s0[:, None])
        e_best = torch.full_like(step_s, float("inf"))
        for dc in _DC:
            st = (s0[:, None] * (c0 + dc).clamp_(1, tier.code_max))[..., None]
            torch.div(xs, st, out=scratch_s)
            e = scratch_s.round_().clamp_(qlo, qhi).mul_(st).sub_(xs).pow_(2).sum(2)
            e_best = torch.minimum(e, e_best)
        tot = e_best.sum(1)
        take = tot < best_tot
        best_S = torch.where(take, s0, best_S)
        best_tot = torch.minimum(tot, best_tot)

    # Final pass: the achievable code per block under the chosen S, then the quants.
    c0 = torch.round(step / best_S[:, None])
    code = torch.empty_like(step, dtype=torch.int64)
    e_best = torch.full_like(step, float("inf"))
    for dc in _DC:
        c = (c0 + dc).clamp_(1, tier.code_max)
        st = (best_S[:, None] * c)[..., None]
        torch.div(x, st, out=scratch)
        e = scratch.round_().clamp_(qlo, qhi).mul_(st).sub_(x).pow_(2).sum(2)
        take = e < e_best
        code = torch.where(take, c.to(torch.int64), code)
        e_best = torch.minimum(e, e_best)
    st = (best_S[:, None] * code)[..., None]
    q = torch.clamp(torch.round(x / st), qlo, qhi).to(torch.int8).view(rows, k)
    return q, (16 * code).to(torch.uint8), best_S


def dequantize_rows(q: torch.Tensor, code: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """``(q, code, S)`` -> the float32 weights the device reconstructs.

    ``code`` holds ``16*c``, the form the device nibble extract produces; the /16 here
    is that convention, not the separate factor of 16 the unnormalised device Hadamard
    contributes (see ``hadamard``).
    """
    w = q.to(torch.float32)
    if code.numel():
        sb = q.shape[1] // code.shape[1]
        w = w * (code.to(torch.float32) / 16.0).repeat_interleave(sb, dim=1)
    return w * s[:, None]


@torch.no_grad()
def fake_quantize_(
    weight: torch.Tensor,
    fmt: AxQFormat,
    *,
    band_elems: int = 1 << 23,
    streams: list | None = None,
    hessian: torch.Tensor | None = None,
    smooth: torch.Tensor | None = None,
) -> float:
    """Quantize-dequantize ``weight`` (out_features, in_features) IN PLACE.

    Under ``_H`` the result is left in the ROTATED domain -- the activation carries the
    matching rotation at runtime, and rotating the weight back every forward would cost
    more than the matmul saves. ``AxQLinear`` owns that contract; call this directly
    only when you intend to hold a rotated weight.

    Returns the relative Frobenius error, the metric every figure in AXQ_FORMAT.md is
    quoted in. Measuring it in the rotated domain costs nothing and is exact: the
    rotation is orthonormal, so it leaves both norms alone.

    NOT IDEMPOTENT: the reconstruction is representable on more than one (S, c) grid, so
    encoding it again finds a different one and loses another 0.07 / 0.02 / 0.04 points on
    the 4 / 6 / 8 tiers. Running a model through this twice degrades it, and a device
    export that re-encodes the result ships different integers from the ones the torch
    model was measured with.

    Pass ``streams`` -- a list -- to keep the ``(q, code, S)`` this produces, one entry per
    row band. That is what the packer ships, and it makes the float left in ``weight`` a
    VIEW of the shipped encoding rather than a second, incompatible quantization of it.

    Pass ``hessian`` -- the raw ``X^T X`` for this weight's input -- to choose the integers
    with GPTQ rather than round-to-nearest. The SCALES stay the RTN grid, which is what
    ``gptq.solve`` quantizes onto, so the format is unchanged and only ``q`` differs. Bands
    split output channels, which GPTQ treats independently given the shared H, so banding
    is safe. ``smooth`` is the factor already folded into the weight: H is recorded on the
    UNSMOOTHED, UNROTATED input, and ``prepare_hessian`` has to move it into the basis the
    weight is in by the time GPTQ sees it -- feeding the raw H inverts the result rather
    than merely degrading it.
    """
    tier = fmt.quantiser
    block = rotation_block(weight.shape[1]) if fmt.rotate else 0
    h_prepared = gptq_cfg = gptq_prepared = None
    if hessian is not None:
        from .evaluation import gptq as _gptq

        # Back to the weight: --hessian-device may have parked it on the host (and
        # --hessian-dtype in something narrower), and the rotation and the solve both run
        # against `weight`.
        h_prepared = _gptq.prepare_hessian(
            torch.as_tensor(hessian, dtype=torch.float32).to(weight.device), smooth, block or 0
        )
        gptq_cfg = _gptq.GPTQConfig()
        # Hoisted: it depends on the Hessian alone, so every band shares it.
        gptq_prepared = _gptq.hessian_inverse(h_prepared, gptq_cfg)
    sq_err = sq_ref = 0.0
    for band in row_bands(weight, band_elems):
        w = weight[band].to(torch.float32)
        if block:
            w = rotate(w, block)
        q, code, s = encode_rows(w, tier)
        if h_prepared is not None:
            from .evaluation import gptq as _gptq

            q = (
                _gptq.solve(
                    w,
                    h_prepared,
                    _gptq.scale_grid(w, tier),
                    tier.qlo,
                    tier.qhi,
                    gptq_cfg,
                    prepared=gptq_prepared,
                )
                .round()
                .to(q.dtype)
            )
        if streams is not None:
            streams.append((q, code, s))
        recon = dequantize_rows(q, code, s)
        # Out of place, and accumulated in float64. `w` aliases `weight[band]` whenever
        # the weight is already fp32 and unrotated -- `.to()` is a no-op there and slice
        # indexing gives a view -- so an in-place square would corrupt the model.
        sq_err += float((recon - w).square().sum(dtype=torch.float64))
        sq_ref += float(w.square().sum(dtype=torch.float64))
        weight[band] = recon.to(weight.dtype)
    return math.sqrt(sq_err / sq_ref) if sq_ref else 0.0


@dataclass(frozen=True)
class AxQEncoded:
    """One weight matrix's quantized form, before any device layout.

    This is the boundary between QUANTIZATION -- which needs the model, a format and
    (for GPTQ) calibration statistics, and should run once -- and PACKING, which needs a
    build configuration and runs per artifact. ``q`` and ``scale`` are in torch
    ``(out, in)`` order and the ROTATED domain, and ``scale`` carries the orthonormal
    convention: the unnormalised-Hadamard ``NORM`` belongs to the device layout and is
    folded in by ``device_layout``, not here.
    """

    q: np.ndarray  #: (out, in) integer codes
    scale: np.ndarray  #: (out,) float32, one per output channel
    code: np.ndarray | None  #: (out, in/16) sub-byte scale codes, coded tiers only
    fmt: str


def _assemble_encoded(streams: list, fmt: AxQFormat):
    """Row bands of ``(q, code, S)`` -> the single ``AxQEncoded`` the device packer takes.

    The bands split the OUTPUT channels, and both the codes and the per-channel scale are
    indexed by output channel, so reassembly is a concatenation with nothing to reconcile.
    """
    import numpy as np

    # .cpu() throughout: quantization runs wherever the reference model was calibrated,
    # and the encoded form is host data that goes on to the packer and the bundle.
    q = np.concatenate([b[0].cpu().numpy() for b in streams], axis=0)
    scale = np.concatenate([b[2].cpu().numpy() for b in streams], axis=0).astype(np.float32)
    codes = [b[1] for b in streams if b[1] is not None and b[1].numel()]
    code = np.concatenate([c.cpu().numpy() for c in codes], axis=0) if codes else None
    return AxQEncoded(q=q, scale=scale, code=code, fmt=fmt.name)


class AxQLinear(QuantLinear):
    """A ``QuantLinear`` whose weight is an AxQ tier instead of per-channel int8.

    Constructed only by ``convert_to_axq``, which steals the weight tensor of an
    existing QuantLinear rather than allocating a second one. Subclassing QuantLinear
    is what keeps the rest of the toolkit working unchanged: ``smoothquant_groups``
    finds these by isinstance, ``apply_smooth_quant`` folds into ``self.weight`` and
    sets ``smooth_scale``, and ``calibrate`` drives ``act_observer`` for the per-input-
    channel statistics SmoothQuant needs.

    Three states, in the order they must happen:

    1. **float** -- ``axq_enabled`` False. Plain ``F.linear``; this is the bf16
       reference, and it is also what calibration runs through.
    2. **smoothed** -- ``apply_smoothing`` has folded s into the weight (``_S`` only).
    3. **quantized** -- ``quantize_weight_`` has rotated and quantize-dequantized the
       weight in place and set ``axq_enabled``. Irreversible: recovering the float
       model means reloading the checkpoint.
    """

    def __init__(self, in_features: int, out_features: int, fmt: str | AxQFormat, **kwargs):
        super().__init__(in_features, out_features, **kwargs)
        self._init_axq(fmt)

    def _init_axq(self, fmt: str | AxQFormat) -> None:
        self.fmt = AxQFormat.parse(fmt)
        self.rot_block = rotation_block(self.in_features) if self.fmt.rotate else 0
        self.axq_enabled = False

    @classmethod
    def from_quant_linear(cls, src: QuantLinear, fmt: str | AxQFormat) -> AxQLinear:
        """Retype ``src`` in place-ish: a new module sharing its weight and observer.

        No tensor is copied, so converting a 27B model costs nothing. ``src`` must not
        be used afterwards -- the two share one Parameter.
        """
        m = cls.__new__(cls)
        nn.Module.__init__(m)
        m.in_features, m.out_features = src.in_features, src.out_features
        m.weight = src.weight
        m.act_observer = src.act_observer
        m.weight_bits, m.eps = src.weight_bits, src.eps
        m.weight_quant = False
        m.smoothing_enabled = src.smoothing_enabled
        m.register_buffer("smooth_scale", src.smooth_scale, persistent=False)
        m._init_axq(fmt)
        return m

    @torch.no_grad()
    def quantize_weight_(self, *, band_elems: int = 1 << 23, hessian=None) -> float:
        """Quantize in place; returns the relative Frobenius error of this weight."""
        if self.axq_enabled:
            raise RuntimeError("weight already AxQ-quantized; quantize_weight_ runs once")
        if self.fmt.smooth and not self.smoothing_enabled:
            raise RuntimeError(f"{self.fmt} requires apply_smoothing before quantize_weight_")
        streams: list = []
        err = fake_quantize_(
            self.weight.data,
            self.fmt,
            band_elems=band_elems,
            streams=streams,
            hessian=hessian,
            smooth=self.smooth_scale if getattr(self, "smoothing_enabled", False) else None,
        )
        self.axq_encoded = _assemble_encoded(streams, self.fmt)
        self.axq_enabled = True
        return err

    @torch.no_grad()
    def adopt_quantized_weight(self, smooth_scale: torch.Tensor | None = None) -> None:
        """Mark a weight that is ALREADY smoothed, rotated and quantized as ready to run.

        The counterpart of ``quantize_weight_`` for the split path, where the encoding
        happened in another process straight from the checkpoint. Nothing is recomputed
        -- re-encoding would not even be idempotent (see ``fake_quantize_``) -- so this
        only restores the runtime half of the contract: the activation-side smoothing
        factor, and the flag that turns the rotation and int8 activation quant on.
        """
        if self.axq_enabled:
            raise RuntimeError("weight already marked AxQ")
        if self.fmt.smooth:
            if smooth_scale is None:
                raise ValueError(f"{self.fmt} needs its smooth_scale to run")
            self.smooth_scale = smooth_scale.to(self.weight.dtype)
            self.smoothing_enabled = True
        self.axq_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.axq_enabled:
            # The float path still divides by smooth_scale when smoothing has been
            # folded, so a smoothed-but-not-yet-quantized model is output-neutral.
            return super().forward(x)
        if self.smoothing_enabled:
            x = x / self.smooth_scale
        if self.rot_block:
            x = rotate(x, self.rot_block)
        return F.linear(quantize_activation(x), self.weight)

    def extra_repr(self) -> str:
        state = "axq" if self.axq_enabled else "float"
        return f"{self.in_features}, {self.out_features}, fmt={self.fmt}, {state}"


class AxQPolicy:
    """An ordered ``(pattern, format)`` rule list mapping module paths to AxQ formats.

    First match wins, so put the exceptions first and the bulk default last. A format
    of ``None`` means leave that linear in float. Patterns are ``re.search``ed against
    the dotted module path, so ``"mlp.down_proj$"`` and ``"layers.0."`` both work.
    """

    def __init__(self, rules: list[tuple[str, str | AxQFormat | None]]) -> None:
        self.rules = [(re.compile(p), None if f is None else AxQFormat.parse(f)) for p, f in rules]
        #: The rules as plain data, so a policy survives being written to JSON between
        #: the phases of a split quantization run.
        self.spec = [[p, None if f is None else AxQFormat.parse(f).name] for p, f in rules]

    @classmethod
    def from_spec(cls, spec) -> AxQPolicy:
        return cls([(pattern, fmt) for pattern, fmt in spec])

    def needs_smoothing(self) -> bool:
        return any(f is not None and f.smooth for _, f in self.rules)

    def for_name(self, name: str) -> AxQFormat | None:
        for pattern, fmt in self.rules:
            if pattern.search(name):
                return fmt
        return None

    def __repr__(self) -> str:
        return "AxQPolicy(" + ", ".join(f"{p.pattern}->{f}" for p, f in self.rules) + ")"


def convert_to_axq(model: nn.Module, policy: AxQPolicy) -> dict[str, AxQFormat]:
    """Replace every policy-matched ``QuantLinear`` under ``model`` with an AxQLinear.

    Weights are moved, not copied. Returns the paths actually converted, so the caller
    can report the mix. Idempotent on already-converted modules.
    """
    converted: dict[str, AxQFormat] = {}
    for name, module in list(model.named_modules()):
        if isinstance(module, AxQLinear) or not isinstance(module, QuantLinear):
            continue
        fmt = policy.for_name(name)
        if fmt is None:
            continue
        parent_path, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attr, AxQLinear.from_quant_linear(module, fmt))
        converted[name] = fmt
    return converted


def axq_linears(model: nn.Module) -> list[tuple[str, AxQLinear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, AxQLinear)]


@torch.no_grad()
@contextlib.contextmanager
def collect_hessians(
    model: nn.Module,
    device=None,
    *,
    dtype=torch.float32,
    groups=None,
    directory=None,
    exclude=None,
):
    """Accumulate ``X^T X`` per AxQLinear input while the body runs calibration.

    Collected on the SmoothQuant calibration pass rather than a second one, on the RAW input
    (before smoothing or rotation); ``fake_quantize_`` moves it into the weight's basis.
    Kept only for the duration of the ``with``: one (in x in) sum per linear is gigabytes.

    ``device`` keeps the running sums off the calibration device; the product is still
    formed there and only the (in x in) result crosses. The default path is the fused
    ``addmm_``.

    ``groups`` are the shared-input groups (see ``validate_groups``): every member of one is
    fed the same activation, so they share one accumulator and one ``prepare_hessian``.

    ``dtype`` parks the sums in something narrower than fp32; the product is still formed in
    fp32. bfloat16 keeps fp32's range; float16 does not, and a summed diagonal passes 65504.

    ``directory`` parks the fp32 sums in unlinked mmap files; ``exclude`` (regex) linears stay RTN.

    The footprint does not depend on the sample count: each accumulator is allocated on the
    first forward that reaches its linear.
    """
    if directory is not None:
        if dtype is not torch.float32 or device not in (None, "cpu"):
            raise ValueError(
                "a Hessian directory holds fp32 host sums: use hessian_dtype "
                "float32 and no hessian_device other than cpu"
            )
        os.makedirs(directory, exist_ok=True)
    hess: dict[str, torch.Tensor] = {}
    handles = []
    linears = axq_linears(model)
    if exclude is not None:
        linears = [(n, m) for n, m in linears if not re.search(exclude, n)]
    by_name = dict(linears)
    name_of = {id(m): n for n, m in linears}

    # One accumulator per shared input, keyed by the group's first member.
    members: dict[str, list[str]] = {}
    for group in groups or []:
        shared = [name_of[id(m)] for m in group if id(m) in name_of]
        if shared:
            members[shared[0]] = shared
    covered = {n for shared in members.values() for n in shared}
    members.update({n: [n] for n, _ in linears if n not in covered})

    if device is not None and linears:
        home = next(linears[0][1].parameters()).device
        if torch.device(device) == home:
            logger.warning(
                "hessian_device=%s is already the calibration device: the sums take the "
                "unfused path, an extra (in x in) temporary per linear plus a second pass "
                "over it, and buy nothing. Leave it unset to get the fused addmm_.",
                device,
            )

    def hook(key, shared):
        def fn(module, args):
            x = args[0].detach()
            x = x.reshape(-1, x.shape[-1]).to(torch.float32)
            h = hess.get(key)
            if h is None:
                if directory is None:
                    h = (x.T @ x).to(device or x.device, dtype)
                else:
                    h = torch.from_numpy(
                        np.memmap(
                            tempfile.TemporaryFile(dir=directory),
                            np.float32,
                            "w+",
                            shape=(x.shape[-1],) * 2,
                        )
                    )
                    # The fused addmm_ needs both on one device. A GPU calibration forms
                    # the product there and only the (in x in) result crosses to the host.
                    if h.device == x.device:
                        h.addmm_(x.T, x)
                    else:
                        h.add_((x.T @ x).to(h.device))
                # Aliases of one tensor; every later accumulation is in place, so the
                # whole group keeps seeing it.
                for name in shared:
                    hess[name] = h
            elif device is None and dtype is torch.float32 and h.device == x.device:
                h.addmm_(x.T, x)
            else:
                h.add_((x.T @ x).to(h.device, h.dtype))

        return fn

    for key, shared in members.items():
        handles.append(by_name[key].register_forward_pre_hook(hook(key, shared)))
    try:
        yield hess
        # One hook per group, so a group whose first member never ran leaves every member
        # without a Hessian -- and quantize_weights falls back to round-to-nearest without
        # a word.
        missing = [k for k in members if k not in hess]
        if missing:
            logger.warning(
                "no Hessian recorded for %d of %d groups (%s): those linears fall back to "
                "round-to-nearest",
                len(missing),
                len(members),
                ", ".join(missing[:3]),
            )
    finally:
        for h in handles:
            h.remove()


def quantize_weights(
    model: nn.Module, *, band_elems: int = 1 << 23, progress=None, hessians=None
) -> dict[str, float]:
    """Rotate + quantize-dequantize every AxQLinear weight in place.

    Returns each layer's relative Frobenius error, which is what says whether the policy
    is spending its bits in the right places. Ordered largest-first only so a host that
    is going to run out of memory does it early rather than after twenty minutes of
    encoding.
    """
    layers = sorted(axq_linears(model), key=lambda kv: -kv[1].weight.numel())
    errors: dict[str, float] = {}
    for i, (name, layer) in enumerate(layers):
        errors[name] = layer.quantize_weight_(
            band_elems=band_elems, hessian=None if hessians is None else hessians.get(name)
        )
        # Drop each Hessian once its linear is done (a group's aliases free with the last).
        if hessians is not None:
            hessians.pop(name, None)
        if progress is not None:
            progress(i + 1, len(layers), name, layer.fmt, errors[name])
    return errors


def quantize_model_axq(
    model: nn.Module,
    calibration=None,
    *,
    policy: AxQPolicy,
    groups_fn=None,
    smooth_alpha: float = 0.8,
    band_elems: int = 1 << 23,
    progress=None,
    gptq: bool = False,
    hessian_device=None,
    hessian_dtype="float32",
    hessian_dir=None,
    hessian_exclude=None,
) -> dict[str, float]:
    """Convert, (optionally) smooth, and quantize a model to AxQ in one call.

    Returns each converted layer's relative Frobenius weight error.

    ``calibration`` is required only when the policy asks for ``_S`` anywhere: the
    per-input-channel activation maxima come from an OBSERVE pass, and SmoothQuant is
    NOT free insurance -- on captures with no massive activations it costs ~0.3 points
    when calibrated on unrepresentative data.

    ``groups_fn`` is the architecture's input-sharing grouping (e.g.
    ``qwen3_5.smoothquant_groups``), taken as a FUNCTION rather than a list because the
    conversion below replaces the very modules a prebuilt list would hold. Members of a
    group must share one smoothing factor: the device quantises their shared input once
    and reuses the int8 result for all of them.

    Must run on a freshly-loaded model: the smoothing fold and the weight quantization
    are both one-shot and in place.
    """
    from .quant import QuantMode, apply_smooth_quant, calibrate, set_quant_mode

    converted = convert_to_axq(model, policy)
    if gptq and calibration is None:
        raise ValueError("gptq needs calibration data to record its Hessians")
    # The Hessians are per shared INPUT, so the grouping saves residency whether or not
    # the policy smooths.
    hess_groups = groups_fn(model) if groups_fn else None
    hess_dtype = (
        hessian_dtype if isinstance(hessian_dtype, torch.dtype) else getattr(torch, hessian_dtype)
    )
    if any(fmt.smooth for fmt in converted.values()):
        if calibration is None:
            raise ValueError("policy requests _S but no calibration data was given")
        groups = hess_groups if hess_groups is not None else [[m] for _, m in axq_linears(model)]
        validate_groups(model, groups)
        smoothing = [
            [m for m in group if isinstance(m, AxQLinear) and m.fmt.smooth] for group in groups
        ]
        smoothing = [g for g in smoothing if g]
        with (
            collect_hessians(
                model,
                hessian_device,
                dtype=hess_dtype,
                groups=groups,
                directory=hessian_dir,
                exclude=hessian_exclude,
            )
            if gptq
            else contextlib.nullcontext({})
        ) as hess:
            calibrate(model, calibration)
        set_quant_mode(model, QuantMode.DISABLED)
        apply_smooth_quant(smoothing, alpha=smooth_alpha)
    elif gptq:
        # No _S anywhere, so nothing has run calibration yet -- GPTQ still needs a pass.
        with collect_hessians(
            model,
            hessian_device,
            dtype=hess_dtype,
            groups=hess_groups,
            directory=hessian_dir,
            exclude=hessian_exclude,
        ) as hess:
            calibrate(model, calibration)
        set_quant_mode(model, QuantMode.DISABLED)
    else:
        # No _S and no GPTQ, so nothing above has run a forward pass -- but the ATTENTION
        # quantizer still needs one. QuantSDPA's q/k/w/v observers and its V channel mean
        # are ACTIVATION statistics, not weight ones, and the device attention op cannot be
        # bound without them. Skipping the pass leaves them empty and export then fails
        # late, after every graph has already been compiled.
        hess = {}
        from .modules import QuantSDPA

        if any(isinstance(m, QuantSDPA) and m.quantize for m in model.modules()):
            if calibration is None:
                raise ValueError(
                    "the model has quantized attention but no calibration data was given: "
                    "QuantSDPA's scales are activation statistics and cannot be derived "
                    "from the weights"
                )
            calibrate(model, calibration)
            set_quant_mode(model, QuantMode.DISABLED)
    return quantize_weights(
        model, band_elems=band_elems, progress=progress, hessians=hess if gptq else None
    )


def size_report(model: nn.Module, formats: dict[str, str | AxQFormat]) -> dict:
    """Parameter counts and bytes per format, from the SAME map the encoder is given.

    Driven by the explicit ``{module path: format}`` map rather than by re-resolving a
    policy, so the plan cannot disagree with what ``quantize_checkpoint`` actually does --
    a policy resolved against checkpoint keys matches things a policy resolved against the
    model does not (see ``quantize_checkpoint``).

    Anything the map does not name is counted at its real dtype, which is the honest
    answer for a tensor the host keeps in fp16 rather than one the device unpacks. Tied
    parameters are counted once.
    """
    formats = {k: AxQFormat.parse(v) for k, v in formats.items()}
    by_format: dict[str, list] = {}
    total_bits = 0.0
    total_params = 0
    for name, param in model.named_parameters():
        fmt = formats.get(name.removesuffix(".weight"))
        key = fmt.name if fmt else f"float {str(param.dtype).replace('torch.', '')}"
        bits = fmt.bpw if fmt else param.element_size() * 8
        entry = by_format.setdefault(key, [0, 0.0])
        entry[0] += param.numel()
        entry[1] += param.numel() * bits / 8 / 2**20
        total_bits += param.numel() * bits
        total_params += param.numel()
    return {
        "by_format": {k: {"params": v[0], "MB": v[1]} for k, v in sorted(by_format.items())},
        "params": total_params,
        "MB": total_bits / 8 / 2**20,
        "bpw": total_bits / max(total_params, 1),
    }


# --- the split path: calibrate, then quantize a checkpoint without loading it ---------


def validate_groups(model: nn.Module, groups: list[list[QuantLinear]]) -> None:
    """Raise unless every group agrees on BOTH ``_S`` and ``_H``.

    A group is the set of linears fed by ONE activation, and the device prepares that
    activation once -- smoothed, rotated, quantised -- and hands the same int8 to all of
    them. So both suffixes are properties of the group, not of a tensor: splitting either
    one would need two differently-prepared copies of the same activation. A policy that
    does that is not a slightly-worse policy, it is one the kernel cannot run.

    Cheap to check and easy to reintroduce by editing a single regex, so it runs on every
    quantize. ``_H`` matters here as much as ``_S`` does: a per-site rotation policy is a
    reasonable thing to want (the rotation is the dominant cost of the activation path),
    and the sites it is tempting to vary are not always singleton groups.
    """
    paths = {id(m): n for n, m in model.named_modules()}
    for group in groups:
        members = [m for m in group if isinstance(m, AxQLinear)]
        for suffix, values in (
            ("_S", {m.fmt.smooth for m in members}),
            ("_H", {m.fmt.rotate for m in members}),
        ):
            if len(values) > 1:
                names = ", ".join(f"{paths[id(m)]}={m.fmt}" for m in members)
                raise ValueError(
                    f"group is split between {suffix} and non-{suffix} members, which the "
                    f"device cannot run (it prepares their shared input once): {names}"
                )


#: Superseded name; the check covers _H as well as _S.
validate_smoothing = validate_groups


@torch.no_grad()
def collect_smooth_scales(
    model: nn.Module, groups: list[list[QuantLinear]], *, alpha: float = 0.8
) -> dict[str, torch.Tensor]:
    """Per-input-channel SmoothQuant factors for every ``_S`` layer, keyed by module path.

    Computed but NOT folded. Folding rewrites the weights, which for a 27B means turning
    54 GB of mapped checkpoint into 54 GB of anonymous memory before quantization has even
    started; ``quantize_checkpoint`` instead applies these to one tensor at a time as it
    streams. Requires calibrated observers.
    """
    from .quant import smooth_quant_scale

    paths = {id(m): n for n, m in model.named_modules()}
    scales: dict[str, torch.Tensor] = {}
    for group in groups:
        members = [m for m in group if isinstance(m, AxQLinear) and m.fmt.smooth]
        if not members:
            continue
        s = smooth_quant_scale(members, alpha=alpha).float()
        for member in members:
            # A clone per member, not the shared tensor: a group's members really do get
            # the same factor, but safetensors refuses to write aliased tensors, and
            # these are a few KB each.
            scales[paths[id(member)]] = s.clone()
    return scales


def _module_path(key: str) -> str:
    """Default checkpoint key -> module path: just drop the parameter name."""
    return key.removesuffix(".weight")


@torch.no_grad()
def quantize_checkpoint(
    repo_id: str,
    out_dir: str,
    formats: dict[str, str | AxQFormat],
    *,
    key_to_path=_module_path,
    key_filter=None,
    smooth_scales: dict[str, torch.Tensor] | None = None,
    band_elems: int = 1 << 23,
    shard_bytes: int = 2 << 30,
    progress=None,
) -> dict[str, float]:
    """Stream a checkpoint through the AxQ encoder into a new one. No model is built.

    This is the phase that makes a 27B tractable on a 62 GB host. The in-process route
    (load, convert, ``quantize_weights``) needs the whole model resident and ends holding
    ~51 GB of anonymous memory; this holds one tensor and one output shard, so its peak is
    a couple of GB regardless of model size.

    The output is an ordinary safetensors checkpoint under the SAME keys, so
    ``from_pretrained`` reads it back unchanged -- but its quantized weights are in the
    ROTATED domain and carry the smoothing fold, so the model that loads it has to be put
    into AxQ mode (``restore_axq``) or it will produce noise. ``out_dir/axq.json`` records
    what is needed to do that.

    ``formats`` is an EXPLICIT ``{module path: format}`` map, not a policy. A policy is a
    regex over module paths and is resolved against the model, where it only ever matches
    a ``QuantLinear``; resolving the same regexes against checkpoint KEYS instead matches
    things the model never would -- a catch-all rule quantizes ``embed_tokens``, which is
    an nn.Embedding the in-process path leaves alone. Taking the map from a converted
    model makes the two paths agree by construction rather than by careful regex writing.

    ``key_to_path`` turns a checkpoint key into the module path the map is keyed by, and
    must be the SAME rewrite the loader applies -- Qwen3.5 checkpoints keep the text tower
    under ``model.language_model.`` and ``from_pretrained`` renames that to ``model.``, so
    a mapping that merely strips the prefix matches nothing at all. Returns each quantized
    tensor's relative Frobenius error.
    """
    import json
    import shutil
    from pathlib import Path

    from safetensors.torch import save_file

    from .checkpoint import iter_hf_safetensors, repo_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    formats = {k: AxQFormat.parse(v) for k, v in formats.items()}
    smooth_scales = smooth_scales or {}
    errors: dict[str, float] = {}
    index: dict[str, str] = {}
    shard: dict[str, torch.Tensor] = {}
    pending = 0
    shard_no = 0

    def flush():
        nonlocal shard, pending, shard_no
        if not shard:
            return
        shard_no += 1
        name = f"model-{shard_no:05d}.safetensors"
        save_file(shard, str(out / name))
        index.update(dict.fromkeys(shard, name))
        shard, pending = {}, 0

    for key, tensor in iter_hf_safetensors(repo_id, key_filter=key_filter):
        path = key_to_path(key)
        fmt = formats.get(path)
        if fmt is None:
            shard[key] = tensor
        else:
            weight = tensor.clone()
            if fmt.smooth:
                if path not in smooth_scales:
                    raise KeyError(f"{path} is {fmt} but no smooth scale was supplied")
                weight *= smooth_scales[path].to(weight.dtype)
            errors[path] = fake_quantize_(weight, fmt, band_elems=band_elems)
            shard[key] = weight
            if progress is not None:
                progress(len(errors), path, fmt, errors[path])
        pending += tensor.numel() * tensor.element_size()
        if pending >= shard_bytes:
            flush()
    flush()

    with open(out / "model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {}, "weight_map": index}, f, indent=1)
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "generation_config.json",
        "chat_template.jinja",
    ):
        src = repo_file(repo_id, name, optional=True)
        if src is not None:
            shutil.copyfile(src, out / name)
    with open(out / "axq.json", "w") as f:
        json.dump(
            {
                "source": repo_id,
                "formats": {k: v.name for k, v in formats.items()},
                "quantized": sorted(errors),
            },
            f,
            indent=1,
        )
    if smooth_scales:
        save_file(
            {k: v.contiguous() for k, v in smooth_scales.items()},
            str(out / "axq_smooth.safetensors"),
        )
    return errors


def restore_axq(model: nn.Module, out_dir: str) -> dict[str, AxQFormat]:
    """Put a model loaded from ``quantize_checkpoint``'s output into AxQ mode.

    The weights on disk are already smoothed, rotated and quantized, so nothing is
    re-encoded here -- only the runtime half is restored: the policy, the per-layer
    smoothing factors, and the flags that make the forward rotate and int8-quantize its
    activations. Skipping this step loads a model whose weights are in the rotated domain
    and whose activations are not, which produces noise rather than a degraded model.
    """
    import json
    from pathlib import Path

    out = Path(out_dir)
    with open(out / "axq.json") as f:
        meta = json.load(f)
    converted = convert_to_axq(
        model,
        AxQPolicy([(f"^{re.escape(path)}$", fmt) for path, fmt in meta["formats"].items()]),
    )

    scales: dict[str, torch.Tensor] = {}
    smooth_path = out / "axq_smooth.safetensors"
    if smooth_path.exists():
        from safetensors.torch import load_file

        scales = load_file(str(smooth_path))
    # A layer the policy names but the encoder never saw is the silent failure mode
    # here: a tied lm_head, for instance, has no weight of its own in the checkpoint, so
    # it would be marked AxQ while still holding an unrotated embedding table -- and the
    # model would produce noise with nothing to point at.
    quantized = set(meta["quantized"])
    missing = [n for n, _ in axq_linears(model) if n not in quantized]
    if missing:
        raise RuntimeError(
            f"{len(missing)} layer(s) the policy quantizes were not in the checkpoint "
            f"the encoder wrote, so their weights are still float: {missing[:4]}"
        )
    for name, layer in axq_linears(model):
        layer.adopt_quantized_weight(scales.get(name))
    return converted


# --- the attention interior ------------------------------------------------------------


def quantize_per_channel(x: torch.Tensor, *, dim: int = -2, bits: int = 8) -> torch.Tensor:
    """Symmetric fake-quant with one scale per channel, reducing over ``dim``.

    The counterpart of ``quantize_activation`` for an operand whose scale must be
    constant along the REDUCTION axis rather than across it -- V in ``P @ V``, where the
    reduction is over the sequence and a per-token scale would sit inside the sum.
    """
    qmax = 2 ** (bits - 1) - 1
    scale = (x.detach().abs().amax(dim=dim, keepdim=True).float() / qmax).clamp_min(_TINY)
    q = torch.clamp(torch.round(x.float() / scale), -qmax, qmax)
    return (q * scale).to(x.dtype)


class AxQSDPA(QuantSDPA):
    """Attention with the AxQ8 activation convention on all four quantized tensors.

    AxQ has no int4/int5 ACTIVATION format -- the tiers are weight formats, and the code
    ``c`` only exists so ``q*c`` stays an int8 against an int8 activation. Both operands
    of ``Q@K.T`` and ``P@V`` are activations, so the whole interior is int8; what differs
    per tensor is which axis the scale lives on, and that follows from which axis each
    matmul reduces over:

    * ``Q`` -- reduces over head_dim, so one scale per ROW (token x head), and ``_H``
      rotates along head_dim. Orthonormal, so ``Q@K.T`` is preserved exactly.
    * ``K`` -- same reduction, so one scale per CACHED TOKEN, rotated the same way. This
      is the operand with weight-matmul structure, and the one that could later take a
      sub-8-bit tier.
    * ``P`` (the softmax numerator) -- reduces over the sequence, so one scale per query
      row, which is constant along that reduction. Nothing to rotate along. Its range is
      [0,1] after the row-max subtraction, so the scale is near-fixed.
    * ``V`` -- also reduces over the sequence, so its scale must be per HEAD-DIM CHANNEL;
      a per-token scale would sit inside the sum and not factor out. This is the one
      place AxQ's per-row convention does not apply.

      NOTE this module is AHEAD of the export path here. Every kernel's ``v_cache_qs``
      is per-channel SHAPED (float16x64 over head_dim), but ``export.py`` reduces
      ``v_observer`` to a per-tensor scalar and ``layout.pack`` broadcasts it over the
      lanes, so the device runs one V scale today. Only the buffers are ready; the
      statistics are not -- ``v_observer`` carries no ``num_features``.

    Rotation goes AFTER RoPE, because RoPE's channel pairing does not commute with a
    Hadamard -- which this module gets for free, since it is handed q/k post-RoPE.

    Two ways this is optimistic against the device. V's per-channel scale is computed
    over the sequence present rather than calibrated once for the whole cache; and
    QK-smoothing is left off (the parent applies it before these hooks when enabled),
    on the grounds that it is partly redundant with the rotation -- untested either way.
    """

    def _init_axq(self, fmt: str | AxQFormat, head_dim: int) -> None:
        self.fmt = AxQFormat.parse(fmt)
        if self.fmt.tier != 8:
            raise ValueError(f"the attention interior is int8 throughout; got {self.fmt}")
        self.rot_block = rotation_block(head_dim) if self.fmt.rotate else 0

    @classmethod
    def from_quant_sdpa(cls, src: QuantSDPA, fmt: str | AxQFormat) -> "AxQSDPA":
        if not src.quantize:
            raise ValueError(
                "the model was built with quantize_attention off, so this QuantSDPA has "
                "no observers and no quantized path to replace"
            )
        src.__class__ = cls
        src._init_axq(fmt, src.q_smooth_scale.numel())
        return src

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        return rotate(x, self.rot_block) if self.rot_block else x

    def quantize_q(self, q: torch.Tensor) -> torch.Tensor:
        return quantize_activation(self._rotate(q))

    def quantize_k(self, k: torch.Tensor) -> torch.Tensor:
        return quantize_activation(self._rotate(k))

    def quantize_w(self, w: torch.Tensor) -> torch.Tensor:
        return quantize_activation(w)

    def quantize_v(self, v: torch.Tensor) -> torch.Tensor:
        return quantize_per_channel(v, dim=-2)


def convert_attention_to_axq(model: nn.Module, fmt: str | AxQFormat) -> list[str]:
    """Retype every quantized QuantSDPA under ``model`` as an AxQSDPA. Returns the paths."""
    converted = []
    for name, module in model.named_modules():
        if type(module) is QuantSDPA and module.quantize:
            AxQSDPA.from_quant_sdpa(module, fmt)
            converted.append(name)
    return converted
