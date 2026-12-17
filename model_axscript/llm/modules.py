# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Reusable decoder-LLM building blocks (torch nn.Module ops).

Architecture-agnostic layers shared across decoder transformers: RMSNorm and
LayerNorm1P, rotary position embeddings (full and partial), a quantizable SDPA, and
the SwiGLU / squared-ReLU MLPs. Depend only on the fake-quant toolkit in quant, not
on any particular model config.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant import ActivationObserver, QuantLinear, QuantMode, RangeObserver


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization (x / sqrt(mean(x^2) + eps) * weight).

    Mean over the last dim; reduction in float32 for numerical stability.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        # Records the inverse-sqrt input range for the RMSNorm LUT.
        self.inv_sqrt_range = RangeObserver("inv_sqrt")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(self.inv_sqrt_range(variance + self.eps))
        return self.weight * x.to(input_dtype)


class RotaryEmbedding(nn.Module):
    """Precomputes the cos/sin tables for rotary position embeddings."""

    def __init__(self, head_dim: int, max_position_embeddings: int, theta: float) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        self.max_position_embeddings = max_position_embeddings
        self.register_buffer("inv_freq", torch.empty(head_dim // 2), persistent=False)
        self.reset_derived_buffers()

    def reset_derived_buffers(self) -> None:
        """Recompute inv_freq. No checkpoint carries it, so a model built on the meta
        device (see checkpoint.materialize_derived_buffers) has to rebuild it here."""
        head_dim, theta = self.head_dim, self.theta
        self._buffers["inv_freq"] = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [batch, seq_len]
        inv_freq = self.inv_freq[None, :, None].float()  # [1, dim/2, 1]
        position_ids = position_ids[:, None, :].float()  # [batch, 1, seq_len]
        freqs = (inv_freq @ position_ids).transpose(1, 2)  # [batch, seq_len, dim/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [batch, seq_len, dim]
        return emb.cos(), emb.sin()


# `rotate_half`, `apply_rotary_pos_emb` and `repeat_kv` follow the reference implementation in
# Hugging Face transformers (src/transformers/models/llama/modeling_llama.py), Copyright 2022
# EleutherAI and the HuggingFace Inc. team, Apache License 2.0.
# See licenses/LICENSE-transformers.txt at the release root (model_axscript/licenses/ in a wheel).
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates the two halves of the last dimension."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies RoPE to query and key tensors.

    q/k are shaped [batch, num_heads, seq_len, head_dim] and
    cos/sin are shaped [batch, seq_len, head_dim].
    """
    # The tables are built in float32 for positional accuracy; rotating in that type would
    # hand the rest of the layer a wider activation than it was given (a bf16 calibration then
    # fails at o_proj, the first weight the promoted activation meets). A no-op at float32.
    cos = cos.unsqueeze(1).to(q.dtype)  # [batch, 1, seq_len, head_dim]
    sin = sin.unsqueeze(1).to(q.dtype)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeats key/value heads to match the number of query heads (GQA)."""
    batch, num_kv_heads, seq_len, head_dim = x.shape
    if n_rep == 1:
        return x
    x = x[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
    return x.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


class QuantSDPA(nn.Module):
    """Scaled dot-product attention with optional fake quantization.

    quantize=False is plain fp attention. quantize=True mirrors the
    production SDPA scheme:

    * Q and K: per-tensor, zero pinned to 0, plus an optional per-head-dim
      QK-smoothing factor that cancels in Q·Kᵀ (K does x/s, Q does
      x·s); see smooth_qk.
    * the softmax numerator exp(scores - max) is fake-quantized per-tensor
      (zero pinned, full int range), but the normalising sum uses the
      *unquantized* weights.
    * V: zero-pinned; per-tensor by default, per head-dim channel after
      ``enable_per_channel_v``. Pinning V's zero point keeps the output dequant a
      static scale (a non-zero zero point would make it depend on the per-row weight
      sum). The scale may vary along head_dim but NOT along the sequence, because
      P@V reduces over the sequence and a per-token scale would sit inside the sum.
    """

    def __init__(self, head_dim: int, *, quantize: bool = False, bits: int = 8) -> None:
        super().__init__()
        self.scaling = head_dim**-0.5
        self.quantize = quantize
        if not self.quantize:
            return
        # Q/K head-dim channel stats (channel_abs_max) feed the QK-smoothing factor.
        self.q_observer = ActivationObserver(
            bits, pinned_zero=True, signed_full_range=True, num_features=head_dim
        )
        self.k_observer = ActivationObserver(
            bits, pinned_zero=True, signed_full_range=True, num_features=head_dim
        )
        self.w_observer = ActivationObserver(bits, pinned_zero=True, signed_full_range=True)
        self.v_observer = ActivationObserver(bits, pinned_zero=True, signed_full_range=True)
        self.head_dim = head_dim
        # Per-(head, channel) V mean accumulator. Non-persistent and lazily sized: the head
        # count is not known until the first forward, and this is consumed at export time,
        # right after calibration.
        self.register_buffer("v_sum", torch.zeros(0), persistent=False)
        self.register_buffer("v_count", torch.zeros((), dtype=torch.long), persistent=False)
        # Per-(head, channel) extrema, tracked alongside the mean so the CENTRED range can
        # be derived in ONE pass: max_h max(|hi - mu|, |lo - mu|). Deriving it is what
        # avoids a second calibration pass, since mu is not final until the first ends.
        self.register_buffer("v_hi", torch.zeros(0), persistent=False)
        self.register_buffer("v_lo", torch.zeros(0), persistent=False)
        #: Quantize V about its per-head channel mean rather than about zero. Opt in with
        #: enable_v_centring: it changes what qs_v means, so both sides must agree.
        self.v_centred = False
        #: Softmax-weight quantization levels. P = exp(s - max) is zero-pinned in [0, 1],
        #: so a SIGNED int8 P@V wastes its whole negative half; the device recovers it by
        #: storing q-128 on an unsigned 255 grid and correcting with 128*colsum(V). 127
        #: keeps the signed grid. Opt in with enable_p255 -- both sides must agree, and the
        #: correction only survives float18 on a CENTRED V cache.
        self.p_levels = 127
        #: Write P as two int8 planes, P * 127 = hi + lo / 127 (hi = round(127 P) in [0, 127],
        #: lo = round(127 (127 P - hi)) in [-64, 64]), normalised by the unquantized sum: the ALTO
        #: SDPA two_plane_weights mode. No zero point, so a masked
        #: key's weight is exactly 0. Opt in with enable_two_plane_softmax.
        self.two_plane_weights = False
        # QK-smoothing factors (non-persistent; set by smooth_qk).
        self.qk_smoothing_enabled = False
        self.register_buffer("q_smooth_scale", torch.ones(head_dim), persistent=False)
        self.register_buffer("k_smooth_scale", torch.ones(head_dim), persistent=False)
        # Q/K rotation along head_dim (non-persistent; set by enable_qk_rotation).
        self.qk_rotation_enabled = False
        self.register_buffer("qk_rotation", torch.eye(head_dim), persistent=False)
        # LUT input ranges for the softmax exp and reciprocal.
        self.exp_range = RangeObserver("exp")
        self.reciprocal_range = RangeObserver("reciprocal")
        # Optional modelling of the device exp / reciprocal LUTs (set via reference.
        # set_lut_modeling); empty = exact fp softmax (default, unchanged).
        self.lut_sites = frozenset()
        # Chain length of the modelled softmax exp / reciprocal LUTs; device default 2 (LLM path).
        # Callers override per-instance (the dino block uses 1 -- see models/dino/reference.py).
        # Bumping exp (torch-only) also tests how much exp accuracy long-sequence softmax needs.
        self.exp_n_luts = 2
        self.reciprocal_n_luts = 2

    # The four quantization points, as overridable hooks. The softmax between them --
    # the max subtraction, the optional LUT modelling of exp/reciprocal, the UNQUANTIZED
    # normalising sum -- is scheme-independent, so a different quantizer (axq.AxQSDPA)
    # replaces these four and inherits the rest rather than restating it.
    def reset_derived_buffers(self) -> None:
        """Rebuild the buffers no checkpoint carries, for a model built on the meta device
        (see checkpoint.materialize_derived_buffers). ``qk_rotation`` is why this needs a
        method rather than a name in ``_DERIVED_ZEROS``: it starts as an identity, not a
        constant fill. The V accumulators stay zero-length -- they are sized on the first
        forward, once the head count is known."""
        if not self.quantize:  # __init__ registers none of these in fp mode
            return
        d = self.head_dim
        for name in ("v_sum", "v_hi", "v_lo"):
            self._buffers[name] = torch.zeros(0)
        self._buffers["v_count"] = torch.zeros((), dtype=torch.long)
        self._buffers["q_smooth_scale"] = torch.ones(d)
        self._buffers["k_smooth_scale"] = torch.ones(d)
        self._buffers["qk_rotation"] = torch.eye(d)

    def quantize_q(self, q: torch.Tensor) -> torch.Tensor:
        return self.q_observer(q)

    def quantize_k(self, k: torch.Tensor) -> torch.Tensor:
        return self.k_observer(k)

    def quantize_w(self, w: torch.Tensor) -> torch.Tensor:
        if (
            getattr(self, "two_plane_weights", False)
            and self.w_observer.mode is QuantMode.FAKE_QUANT
        ):
            return two_plane_weights(w)
        if self.p_levels == 127 or self.w_observer.mode is not QuantMode.FAKE_QUANT:
            # OBSERVE / HIST / DISABLED all pass through unchanged, so the observed range
            # is the same one the 127 grid would have seen; only the GRID differs below.
            return self.w_observer(w)
        # Unsigned [0, p_levels]: zero-pinned by construction, so there is no zero point
        # and the negative half of the signed grid was never reachable.
        scale = self.w_observer.qparams()[0].to(w.dtype) * (127.0 / self.p_levels)
        return torch.clamp(torch.round(w / scale), 0, self.p_levels) * scale

    def quantize_v(self, v: torch.Tensor) -> torch.Tensor:
        if self.v_observer.mode is QuantMode.OBSERVE:
            # Running per-(head, channel) MEAN of V, for axq_sdpa's dropped-mass
            # restoration: the numerator drops every weight below half a quant step, and
            # the dropped keys' weighted mean V is approximately this plain column mean
            # (they are the large majority and all carry tiny near-uniform weights).
            # Kept here rather than in ActivationObserver because it must stay PER HEAD --
            # V's DC vector differs by head, and the observer's channel stats reduce over
            # every axis but the last.
            xd = v.detach()
            dims = tuple(i for i in range(xd.ndim) if i not in (xd.ndim - 3, xd.ndim - 1))
            s = xd.sum(dim=dims).to(torch.float32)
            if self.v_sum.numel() != s.numel():
                self.v_sum = torch.zeros_like(s)
            self.v_sum = self.v_sum + s
            n = 1
            for i in dims:
                n *= int(xd.shape[i])
            self.v_count = self.v_count + n
            hi, lo = xd.amax(dim=dims).float(), xd.amin(dim=dims).float()
            if self.v_hi.numel() != hi.numel():
                self.v_hi, self.v_lo = hi.clone(), lo.clone()
            else:
                self.v_hi = torch.maximum(self.v_hi, hi)
                self.v_lo = torch.minimum(self.v_lo, lo)
        if self.v_centred:
            # V is stored as round((V - mu)/sv); the read side adds (sum p)*mu back, which
            # is exact for ANY mu, so this is a change of BASIS and not an estimate. The
            # gain is entirely in the RANGE, so it is only real once qs_v is refitted on the
            # centred tensor -- see v_centred_abs_max, which export uses instead of the
            # observer's own abs_max.
            # (heads, head_dim) -> (heads, 1, head_dim): the mean is per HEAD and per
            # channel, so it needs the sequence axis to broadcast against v.
            mu = self.v_channel_mean.to(v.dtype).unsqueeze(-2)
            return self.v_observer(v - mu) + mu
        return self.v_observer(v)

    @property
    def v_centred_abs_max(self) -> torch.Tensor:
        """Per-channel absmax of V AFTER centring, from the one-pass (head, channel) extrema.

        The device shares one sv across heads but centres per head, so the bound is over
        heads: max_h max(hi[h,c] - mu[h,c], mu[h,c] - lo[h,c]). Exact, not conservative --
        these are the real per-head extrema, not the head-reduced ones the observer keeps.
        """
        if self.v_sum.numel() == 0 or self.v_hi.numel() == 0:
            raise RuntimeError("no V statistics; calibrate before reading v_centred_abs_max")
        mu = self.v_channel_mean
        return torch.maximum(self.v_hi - mu, mu - self.v_lo).amax(dim=0).clamp_min(1e-30)

    @property
    def v_channel_mean(self) -> torch.Tensor:
        """(heads, head_dim) mean of V, one row per head. Calibrate first.

        V reaches this module already repeat_kv'd, so rows within a KV group are
        identical: a GQA consumer takes every ``kv_groups``-th row.
        """
        # v_sum is sized by the first observed V, so its shape answers "observed yet?"
        # without reading v_count back from the device, which a centred V does per forward.
        if self.v_sum.numel() == 0:
            raise RuntimeError("no V statistics; calibrate before reading v_channel_mean")
        return self.v_sum / self.v_count

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.quantize:
            scores = torch.matmul(q, k.transpose(2, 3)) * self.scaling
            if attn_mask is not None:
                scores = scores + attn_mask[:, :, :, : k.shape[-2]]
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            return torch.matmul(weights, v)

        if self.qk_smoothing_enabled:
            q = q / self.q_smooth_scale  # q_smooth_scale = 1/s  ->  q * s
            k = k / self.k_smooth_scale  # k_smooth_scale = s    ->  k / s
        if self.qk_rotation_enabled:
            # head_dim IS the reduction axis of Q@K^T, so (QR)(KR)^T = QRR^T K^T = QK^T
            # for orthonormal R: exact, and nothing downstream un-rotates it -- unlike V,
            # whose rotation has to come back out of the output. Composes with smoothing
            # above, which cancels the same way: (QSR)(KS^-1 R)^T = QK^T.
            q = q @ self.qk_rotation
            k = k @ self.qk_rotation
        q = self.quantize_q(q)
        k = self.quantize_k(k)
        scores = torch.matmul(q, k.transpose(2, 3)) * self.scaling
        if attn_mask is not None:
            scores = scores + attn_mask[:, :, :, : k.shape[-2]]
        scores = scores.float()
        exp_input = scores - scores.max(dim=-1, keepdim=True).values
        if self.exp_range.recording:
            # Masked positions underflow exp to 0, so the LUT need not cover them;
            # record only the finite domain.
            self.exp_range(exp_input, exp_input > -1e4)
        if "exp" in self.lut_sites:
            # The device exp LUT is fit as exp(-x) over x>=0, so it is fed (max - scores) =
            # -exp_input; ADDITIVE chain reconstructs the softmax numerator.
            from .luts import apply_chained_lut

            weights = apply_chained_lut(
                -exp_input,
                "exp",
                self.exp_range.min_val.item(),
                self.exp_range.max_val.item(),
                n_luts=self.exp_n_luts,
            )
        else:
            weights = torch.exp(exp_input)
        weights_q = self.quantize_w(weights)
        v_q = self.quantize_v(v)
        out = torch.matmul(weights_q.to(v_q.dtype), v_q)
        # UNQUANTIZED sum, also for the two planes: the kernel divides by the softmax's own sum.
        denom = self.reciprocal_range(weights.sum(dim=-1, keepdim=True))
        if "reciprocal" in self.lut_sites:
            from .luts import apply_chained_lut

            recip = apply_chained_lut(
                denom,
                "reciprocal",
                self.reciprocal_range.min_val.item(),
                self.reciprocal_range.max_val.item(),
                n_luts=self.reciprocal_n_luts,
            )
            return (out * recip).to(q.dtype)
        return (out / denom).to(q.dtype)


def enable_p255(model: nn.Module) -> list[str]:
    """Put the softmax weights on the unsigned 255 grid. Returns the paths.

    P is zero-pinned in [0, 1], so a signed int8 P@V never uses its negative half. The
    device stores ``q - 128`` and owes back ``128 * sum_j V_j``, taken in-op from the
    resident V tile -- worth +75% on a whole decode layer at zero measured cost.

    Needs a CENTRED V cache ([[enable_v_centring]]): the correction adds a large term to a
    small signed q@V, and uncentred that cancellation costs 19% in float18.

    Unlike the two enable_* above this may run at any time -- it changes only the GRID, not
    what the observer measures.
    """
    changed = []
    for name, sdpa in model.named_modules():
        if isinstance(sdpa, QuantSDPA) and sdpa.quantize and sdpa.p_levels != 255:
            sdpa.p_levels = 255
            changed.append(name)
    return changed


def two_plane_weights(p: torch.Tensor) -> torch.Tensor:
    """P as the two int8 planes reconstruct it: (hi + lo / 127) / 127, hi = round(t),
    lo = round(127 (t - hi)) with t = 127 P in float16, as the kernel forms it (about 11 bits
    of P). Round half to even, as the DPU's add-then-subtract round."""
    t = (p * 127.0).to(torch.float16).to(p.dtype)
    hi = torch.round(t)
    lo = torch.round((t - hi) * 127.0)
    return (hi + lo / 127.0) / 127.0


def enable_two_plane_softmax(model: nn.Module) -> list[str]:
    """Put every quantized QuantSDPA's softmax weights on the two int8 planes the ALTO SDPA
    two_plane_weights mode multiplies; the denominator stays the unquantized sum. Returns the
    paths. May run at any time: it changes only the grid, not what the observers see."""
    changed = []
    for name, sdpa in model.named_modules():
        if isinstance(sdpa, QuantSDPA) and sdpa.quantize and not sdpa.two_plane_weights:
            sdpa.two_plane_weights = True
            changed.append(name)
    return changed


def enable_v_centring(model: nn.Module) -> list[str]:
    """Quantize V about its per-head channel MEAN instead of about zero. Returns the paths.

    Must run BEFORE calibration, like ``enable_per_channel_v``: it changes what the V
    observer sees, so statistics already collected would describe the wrong tensor.

    ``pq @ (Vq + mu) = pq @ Vq + (sum pq) * mu`` -- exact for ANY mu, so this is a change of
    BASIS rather than an estimate, which is what lets mu be fixed before the first token
    even though V is quantized once as it enters a growing KV cache.

    The whole gain is in the RANGE, so it only pays when the scale is refitted on the
    centred tensor: quantizing (V - mu) against a scale fitted for V uses strictly FEWER
    of the levels and is a small pessimisation. ``export_sdpa_quant_params`` therefore
    reads ``v_centred_abs_max`` rather than the observer's own, and both are derived from
    the same one-pass statistics.
    """
    centred = []
    for name, sdpa in model.named_modules():
        if not (isinstance(sdpa, QuantSDPA) and sdpa.quantize):
            continue
        if sdpa.v_centred:
            continue
        if int(sdpa.v_observer.num_batches.item()) != 0:
            raise RuntimeError(
                f"{name}: v_observer has already been calibrated; enable V centring "
                "before observing, or reset_observers() first"
            )
        sdpa.v_centred = True
        centred.append(name)
    return centred


def enable_per_channel_v(model: nn.Module) -> list[str]:
    """Give every quantized QuantSDPA a per-head-dim-channel V scale. Returns the paths.

    Must run BEFORE calibration -- it replaces the observer, so any statistics already
    collected are discarded, and it refuses rather than silently losing them.

    V is the one attention operand whose scale may vary along head_dim: P@V reduces over
    the SEQUENCE, so a per-channel scale factors out of the sum into the output dequant
    while a per-token one would not. Calibrating it is sound because a head-dim channel
    is a fixed linear functional of the residual stream (one v_proj output neuron), so
    its range is a property of the trained model rather than of the input -- but the
    calibration set must span the deployment CONTEXT LENGTH; short-document statistics
    transfer poorly to long context even at equal token counts.

    The scale is shared across heads, matching the kernels' single dequant operand.
    """
    converted = []
    for name, sdpa in model.named_modules():
        if not (isinstance(sdpa, QuantSDPA) and sdpa.quantize):
            continue
        if sdpa.v_observer.per_channel:
            continue
        if int(sdpa.v_observer.num_batches.item()) != 0:
            raise RuntimeError(
                f"{name}: v_observer has already been calibrated; enable per-channel V "
                "before observing, or reset_observers() first"
            )
        old_obs = sdpa.v_observer
        sdpa.v_observer = ActivationObserver(
            old_obs.num_bits,
            pinned_zero=True,
            signed_full_range=True,
            num_features=sdpa.head_dim,
            per_channel=True,
        ).to(old_obs.min_val.device)
        sdpa.v_observer.mode = old_obs.mode
        converted.append(name)
    return converted


def enable_qk_rotation(model: nn.Module) -> list[str]:
    """Hadamard-rotate Q and K along head_dim in every quantized QuantSDPA. Returns paths.

    Must run BEFORE calibration: the observers must see the ROTATED tensors, since the
    scale that ships is the rotated basis's scale.

    Q and K are the operands a scale cannot follow -- head_dim is the reduction axis of
    Q@K^T, so neither admits a per-channel scale the way V does, leaving one scalar to
    cover the whole tensor. Rotation is what makes that scalar cheap: it spreads the
    head-dim outliers over every channel, so absmax stops being set by a few large
    channels. It is exact rather than approximate because the same reduction axis that
    forbids per-channel scaling makes the rotation cancel: (QR)(KR)^T = QK^T.

    It CANNOT be folded into q_proj/k_proj. RoPE mixes head_dim pairs by position and does
    not commute with R, so the rotation has to happen after RoPE, at runtime.
    """
    from .axq import hadamard

    converted = []
    for name, sdpa in model.named_modules():
        if not (isinstance(sdpa, QuantSDPA) and sdpa.quantize):
            continue
        if sdpa.qk_rotation_enabled:
            continue
        # axq.AxQSDPA already rotates inside its quantize_q/quantize_k hooks (gated on the
        # format's _H); enabling this too would rotate twice, which is not a no-op -- H is
        # symmetric and orthonormal, so H@H = I and the second rotation UNDOES the first.
        if getattr(sdpa, "rot_block", 0):
            raise RuntimeError(
                f"{name}: this AxQSDPA already rotates Q/K via its AxQ format (_H); "
                "drop the _H or do not call enable_qk_rotation"
            )
        for obs_name in ("q_observer", "k_observer"):
            if int(getattr(sdpa, obs_name).num_batches.item()) != 0:
                raise RuntimeError(
                    f"{name}: {obs_name} has already been calibrated; enable Q/K rotation "
                    "before observing, or reset_observers() first"
                )
        r = hadamard(sdpa.head_dim).to(sdpa.qk_rotation.device, sdpa.qk_rotation.dtype)
        sdpa.qk_rotation = r
        sdpa.qk_rotation_enabled = True
        converted.append(name)
    return converted


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, hidden_size: int, intermediate_size: int, **quant_kwargs) -> None:
        super().__init__()
        self.gate_proj = QuantLinear(hidden_size, intermediate_size, **quant_kwargs)
        self.up_proj = QuantLinear(hidden_size, intermediate_size, **quant_kwargs)
        self.down_proj = QuantLinear(intermediate_size, hidden_size, **quant_kwargs)
        # In a text decoder the SwiGLU product carries a few first-token values far above the
        # rest, so this input is a clip site: quant.quantize_model searches a clip of its range
        # once a build enables it (quant.apply_down_proj_clip). A vision or audio tower built
        # from this module removes the site (quant.exclude_input_clip).
        self.down_proj.clip_site = True
        # Records the SiLU input range for the activation LUT.
        self.silu_range = RangeObserver("silu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.silu_range(self.gate_proj(x)))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class LayerNorm1P(nn.Module):
    """LayerNorm with a unit-offset weight: F.layer_norm(x, ..., weight + 1, bias, eps).

    The "1P" (one-plus) parameterisation stores the gain as a deviation from 1, so a
    freshly initialised norm is the identity and the checkpoint's `weight` is centred
    on zero. Used by Nemotron-family models (Megatron-LM's `layernorm1p`).

    Unlike RMSNorm this is a *full* LayerNorm: it subtracts the mean and applies a
    bias. Reduction is in float32 for numerical stability.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.normalized_shape = (hidden_size,)
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps
        # Records the inverse-sqrt input range for the LayerNorm LUT.
        self.inv_sqrt_range = RangeObserver("inv_sqrt")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        # Spelled out rather than F.layer_norm so the variance flows through the
        # RangeObserver (the device lowers the rsqrt as a LUT, as in RMSNorm).
        mean = x.mean(-1, keepdim=True)
        centered = x - mean
        variance = centered.pow(2).mean(-1, keepdim=True)
        normed = centered * torch.rsqrt(self.inv_sqrt_range(variance + self.eps))
        out = (self.weight + 1.0) * normed + self.bias
        return out.to(input_dtype)


class ReLU2MLP(nn.Module):
    """Squared-ReLU feed-forward network: down_proj(relu(up_proj(x))**2).

    The un-gated MLP used by Nemotron-family models (`hidden_act="relu2"`): a single
    up projection, so it has two thirds of a SwiGLU block's parameters at the same
    intermediate width, and no elementwise gate multiply.
    """

    def __init__(self, hidden_size: int, intermediate_size: int, **quant_kwargs) -> None:
        super().__init__()
        self.up_proj = QuantLinear(hidden_size, intermediate_size, **quant_kwargs)
        self.down_proj = QuantLinear(intermediate_size, hidden_size, **quant_kwargs)
        # Records the relu^2 input range for the activation LUT.
        self.relu2_range = RangeObserver("relu2")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = self.relu2_range(self.up_proj(x))
        return self.down_proj(torch.square(F.relu(up)))


def apply_partial_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE applied to the leading `cos.shape[-1]` channels of each head only.

    Partial rotary embeddings (Nemotron's `partial_rotary_factor`) rotate the first
    `rot_dim` channels of every head and pass the remaining channels through
    unchanged. q/k are [batch, num_heads, seq_len, head_dim]; cos/sin are
    [batch, seq_len, rot_dim] with rot_dim <= head_dim. rot_dim == head_dim
    reduces to apply_rotary_pos_emb.
    """
    rot_dim = cos.shape[-1]
    if rot_dim == q.shape[-1]:
        return apply_rotary_pos_emb(q, k, cos, sin)
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    q_embed, k_embed = apply_rotary_pos_emb(q_rot, k_rot, cos, sin)
    return torch.cat((q_embed, q_pass), dim=-1), torch.cat((k_embed, k_pass), dim=-1)
