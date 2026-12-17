# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Architecture-agnostic W8A8 + SmoothQuant fake-quantization toolkit.

Provides activation observers, a quantizable linear, SmoothQuant / QK-smoothing,
a LUT input-range recorder, and the calibrate/smooth/recalibrate/enable
orchestration for post-training-quantizing a decoder LLM.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
import enum
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantMode(enum.Enum):
    """Operating mode of an ActivationObserver."""

    DISABLED = "disabled"  # passthrough; the tensor is returned unchanged
    OBSERVE = "observe"  # collect statistics, but do not modify the tensor
    HIST = "hist"  # accumulate a histogram over the observed range (percentile calib)
    FAKE_QUANT = "fake_quant"  # quantize-dequantize using the collected scale


class ActivationObserver(nn.Module):
    """Per-tensor minmax activation observer with optional fake-quant.

    Symmetric (zero_point = 0, q in [-qmax, qmax]) or asymmetric/affine (learned
    zero_point, q in [qmin, qmax]); the affine zero-point lets the int range
    straddle a non-zero-centred distribution (e.g. SiLU output) without wasting
    codes (the per-channel part comes from SmoothQuant). FAKE_QUANT does a
    quantize-dequantize round-trip; DISABLED (default) is a no-op; OBSERVE tracks
    running min/max and, when num_features is given, a per-input-channel abs_max
    for SmoothQuant. per_channel promotes those channel stats to the quantizer's own
    range, so the scale is per feature instead of per tensor.
    """

    #: The (scale, zero_point) _frozen_quantization holds for a pass. A class attribute, so an
    #: observer unpickled without __init__ reads None too.
    _frozen_qparams = None

    def __init__(
        self,
        num_bits: int = 8,
        symmetric: bool = True,
        *,
        num_features: int | None = None,
        per_channel: bool = False,
        pinned_zero: bool | None = None,
        signed_full_range: bool | None = None,
        eps: float = 1e-12,
        calib_method: str = "minmax",
        percentile: float = 99.99,
        n_bins: int = 2048,
    ) -> None:
        super().__init__()
        self.num_bits = num_bits
        # Calibration for the activation clip range: "minmax" (running min/max) or
        # "percentile" (clip both tails at the (100-percentile)th / percentile-th
        # value of a histogram accumulated over the observed range -- a second HIST
        # pass; the ViT-standard fix for heavy activation outliers, cf. FQ-ViT/TensorRT).
        self.calib_method = calib_method
        self.percentile = percentile
        self.n_bins = n_bins
        # symmetric couples zero-pinning and restricted range; the two knobs can be
        # overridden independently for decoupled cases (e.g. attn_weight: zero
        # pinned but full int range).
        self.pinned_zero = symmetric if pinned_zero is None else pinned_zero
        self.signed_full_range = (
            (not symmetric) if signed_full_range is None else signed_full_range
        )
        self.eps = eps
        self.mode = QuantMode.DISABLED
        self.register_buffer("min_val", torch.zeros(()))
        self.register_buffer("max_val", torch.zeros(()))
        self.register_buffer("num_batches", torch.zeros((), dtype=torch.long))
        # Per-input-channel running abs-max for SmoothQuant (optional), plus the SIGNED
        # per-channel range. The signed pair is what lets the post-smoothing per-tensor
        # range be derived instead of re-observed: smoothing divides the input by a
        # positive per-channel s, so the smoothed tensor's min/max is just the min/max
        # over channels of (channel_min/s, channel_max/s). See rescale_from_channels.
        if num_features is not None:
            self.register_buffer("channel_abs_max", torch.zeros(num_features))
            self.register_buffer("channel_min", torch.zeros(num_features))
            self.register_buffer("channel_max", torch.zeros(num_features))
        else:
            self.channel_abs_max = None
            self.channel_min = None
            self.channel_max = None
        # per_channel makes those stats the QUANTIZER's range rather than SmoothQuant
        # input, giving one scale per feature. Only legal with a pinned zero point: a
        # per-channel zero point would not factor out of a matmul that reduces over a
        # DIFFERENT axis, which is the only situation this is used in (V in P@V).
        self.per_channel = per_channel
        if per_channel:
            if num_features is None:
                raise ValueError("per_channel quantization needs num_features")
            if not self.pinned_zero:
                raise ValueError("per_channel quantization needs a pinned zero point")
            if calib_method != "minmax":
                raise ValueError(
                    "per_channel quantization needs calib_method='minmax'; a percentile "
                    "clip reads one global histogram and cannot give a per-channel range"
                )
        # Histogram over [hist_lo, hist_hi] for percentile calibration (HIST pass).
        self.register_buffer("hist", torch.zeros(n_bins), persistent=False)
        self.register_buffer("hist_lo", torch.zeros(()), persistent=False)
        self.register_buffer("hist_hi", torch.zeros(()), persistent=False)

    @property
    def qmin(self) -> int:
        # Restricted symmetric range [-(2^(b-1)-1), .] vs full signed [-2^(b-1), .].
        return (
            -(2 ** (self.num_bits - 1))
            if self.signed_full_range
            else -(2 ** (self.num_bits - 1) - 1)
        )

    @property
    def qmax(self) -> int:
        return 2 ** (self.num_bits - 1) - 1

    @property
    def abs_max(self) -> torch.Tensor:
        """Observed maximum absolute value (drives the symmetric scale)."""
        return torch.maximum(self.min_val.abs(), self.max_val.abs())

    def qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Static (scale, zero_point) from the observed min/max (or percentile clip).

        Shaped [num_features] when per_channel, else scalar. The per-channel scale
        broadcasts against the last axis, which is what makes _fake_quant work unchanged.
        Returns the pair _frozen_quantization holds while this observer is still in
        FAKE_QUANT; an observer switched to another mode inside a hold derives its own.
        """
        if self._frozen_qparams is not None and self.mode is QuantMode.FAKE_QUANT:
            return self._frozen_qparams
        if self.per_channel:
            return self._range_to_qparams(self.channel_min, self.channel_max)
        if self.calib_method == "percentile" and float(self.hist.sum()) > 0:
            a = (100.0 - self.percentile) / 100.0
            lo = self._hist_quantile(a)
            hi = self._hist_quantile(1.0 - a)
            return self._range_to_qparams(lo, hi)
        return self._range_to_qparams(self.min_val, self.max_val)

    def can_rescale(self) -> bool:
        """Whether the post-smoothing range can be derived rather than re-observed.

        Needs the signed per-channel range, and a min/max clip: a percentile clip reads a
        HISTOGRAM of the smoothed tensor, which per-channel extremes cannot reconstruct.
        """
        return self.channel_min is not None and self.calib_method == "minmax"

    def rescale_from_channels(self, smooth_scale: torch.Tensor) -> None:
        """Set the per-tensor range to what OBSERVING x / smooth_scale would have given.

        SmoothQuant is output-neutral -- it folds s into the weight and divides the input
        by it -- so after smoothing every layer sees the identical input it saw before, and
        the only thing a second calibration pass learns is this range. s is positive, so
        dividing preserves order per channel and the tensor extremes are just the extremes
        over channels of the divided per-channel ones.
        """
        if not self.can_rescale():
            raise RuntimeError("observer cannot derive a post-smoothing range; re-observe")
        s = smooth_scale.to(self.channel_min.dtype)
        self.min_val = torch.minimum((self.channel_min / s).min(), (self.channel_max / s).min())
        self.max_val = torch.maximum((self.channel_min / s).max(), (self.channel_max / s).max())

    def _init_hist(self) -> None:
        """Freeze the histogram range to the observed min/max and zero the counts."""
        lo, hi = self.min_val.detach().clone(), self.max_val.detach().clone()
        if float(hi - lo) <= 0:  # degenerate (constant tensor): give it a tiny width
            hi = lo + self.eps
        self.hist_lo, self.hist_hi = lo, hi
        self.hist = torch.zeros(self.n_bins, device=lo.device)

    def _hist_quantile(self, q: float) -> torch.Tensor:
        """Value at cumulative fraction q of the accumulated histogram."""
        cdf = torch.cumsum(self.hist, 0)
        target = q * float(cdf[-1])
        idx = int(
            torch.searchsorted(cdf, torch.tensor(target, device=cdf.device)).clamp(
                0, self.n_bins - 1
            )
        )
        width = (self.hist_hi - self.hist_lo) / self.n_bins
        return self.hist_lo + (idx + 0.5) * width

    @property
    def scale(self) -> torch.Tensor:
        return self.qparams()[0]

    @property
    def zero_point(self) -> torch.Tensor:
        return self.qparams()[1]

    def _range_to_qparams(self, min_v: torch.Tensor, max_v: torch.Tensor):
        if self.pinned_zero:
            # Zero pinned to 0: a single symmetric scale from the abs-max.
            scale = (torch.maximum(min_v.abs(), max_v.abs()) / self.qmax).clamp_min(self.eps)
            return scale, torch.zeros_like(scale)
        # Asymmetric/affine: include 0 in the range so it is exactly representable.
        min_v = torch.minimum(min_v, torch.zeros_like(min_v))
        max_v = torch.maximum(max_v, torch.zeros_like(max_v))
        scale = ((max_v - min_v) / (self.qmax - self.qmin)).clamp_min(self.eps)
        zero_point = torch.round(self.qmin - min_v / scale).clamp(self.qmin, self.qmax)
        return scale, zero_point

    def reset(self) -> None:
        self.min_val.zero_()
        self.max_val.zero_()
        self.num_batches.zero_()
        if self.channel_abs_max is not None:
            self.channel_abs_max.zero_()
            self.channel_min.zero_()
            self.channel_max.zero_()
        self.hist.zero_()
        self.hist_lo.zero_()
        self.hist_hi.zero_()

    def _fake_quant(self, x, scale, zero_point):
        q = torch.clamp(torch.round(x / scale) + zero_point, self.qmin, self.qmax)
        return (q - zero_point) * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode is QuantMode.OBSERVE:
            xd = x.detach()
            self.min_val = torch.minimum(self.min_val, xd.min().to(self.min_val.dtype))
            self.max_val = torch.maximum(self.max_val, xd.max().to(self.max_val.dtype))
            if self.channel_abs_max is not None:
                reduce_dims = tuple(range(xd.ndim - 1))
                channel_max = xd.abs().amax(dim=reduce_dims).to(self.channel_abs_max.dtype)
                self.channel_abs_max = torch.maximum(self.channel_abs_max, channel_max)
                self.channel_min = torch.minimum(
                    self.channel_min, xd.amin(dim=reduce_dims).to(self.channel_min.dtype)
                )
                self.channel_max = torch.maximum(
                    self.channel_max, xd.amax(dim=reduce_dims).to(self.channel_max.dtype)
                )
            self.num_batches += 1
            return x
        if self.mode is QuantMode.HIST:
            xd = x.detach().flatten().float()
            lo, hi = self.hist_lo, self.hist_hi
            idx = ((xd - lo) / (hi - lo) * self.n_bins).long().clamp_(0, self.n_bins - 1)
            self.hist += torch.bincount(idx, minlength=self.n_bins).to(self.hist.dtype)
            return x
        if self.mode is QuantMode.FAKE_QUANT:
            scale, zero_point = self.qparams()
            return self._fake_quant(x, scale.to(x.dtype), zero_point.to(x.dtype))
        return x


def set_quant_mode(module: nn.Module, mode: QuantMode) -> None:
    """Sets the QuantMode on every observer under module."""
    for observer in module.modules():
        if isinstance(observer, ActivationObserver):
            observer.mode = mode


def reset_observers(module: nn.Module) -> None:
    """Clears the collected statistics on every observer under module."""
    for observer in module.modules():
        if isinstance(observer, ActivationObserver):
            observer.reset()


class RangeObserver(nn.Module):
    """Pass-through module recording its input's running min/max.

    Captures the input range of a LUT-approximated nonlinearity (inverse-sqrt,
    SiLU, exp, reciprocal) so a downstream component can fit a table over that
    range. Records only while recording is set. Buffers are non-persistent
    (recomputed per session, kept out of the HF state dict).
    """

    def __init__(self, function: str) -> None:
        super().__init__()
        self.function = function
        self.recording = False
        self.register_buffer("min_val", torch.full((), float("inf")), persistent=False)
        self.register_buffer("max_val", torch.full((), float("-inf")), persistent=False)
        self.register_buffer("num_batches", torch.zeros((), dtype=torch.long), persistent=False)

    def reset(self) -> None:
        self.min_val.fill_(float("inf"))
        self.max_val.fill_(float("-inf"))
        self.num_batches.zero_()

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        """Returns x; while recording, folds the range of its ``valid`` elements (all of
        them when ``valid`` is None or selects none) into the running min/max.

        The selection is reduced on the device: indexing x by ``valid`` would wait for the
        GPU on every call to learn the result's size.
        """
        if valid is not None and valid.shape != x.shape:
            raise ValueError(f"valid mask shape {tuple(valid.shape)} != input {tuple(x.shape)}")
        if self.recording:
            xd = x.detach()
            if valid is None:
                lo, hi = xd.min(), xd.max()
            else:
                valid = valid | ~valid.any()  # none selected: record the whole input
                lo = torch.where(valid, xd, math.inf).min()
                hi = torch.where(valid, xd, -math.inf).max()
            self.min_val = torch.minimum(self.min_val, lo.to(self.min_val.dtype))
            self.max_val = torch.maximum(self.max_val, hi.to(self.max_val.dtype))
            self.num_batches += 1
        return x


def set_lut_recording(module: nn.Module, recording: bool) -> None:
    """Toggles range recording on every RangeObserver under module."""
    for observer in module.modules():
        if isinstance(observer, RangeObserver):
            observer.recording = recording


def reset_lut_ranges(module: nn.Module) -> None:
    """Clears the recorded ranges on every RangeObserver."""
    for observer in module.modules():
        if isinstance(observer, RangeObserver):
            observer.reset()


def record_lut_ranges(module: nn.Module, calibration) -> None:
    """Records LUT-input ranges by running calibration through module.

    Run on the *quantized* model (after quantize_model) so the captured
    ranges match the values the hardware LUTs will see.
    """
    reset_lut_ranges(module)
    set_lut_recording(module, True)
    try:
        with torch.no_grad(), _frozen_quantization(module):
            for batch in calibration:
                module(batch)
    finally:
        set_lut_recording(module, False)


#: Marks an attribute _frozen_quantization found unset, so its exit removes it again.
_UNSET = object()


@contextmanager
def _frozen_quantization(module: nn.Module):
    """Derive each fake-quant scale once for the body instead of in every forward.

    Nothing in a forward changes a FAKE_QUANT observer's statistics or a QuantLinear's
    weight, so every forward would rederive the same tensors. Holding each observer's
    (scale, zero_point) and each weight's per-row scale saves about a dozen kernel launches
    per observer and a reduction over every weight per forward; the forward still divides,
    rounds and clamps the weight with the held scale, so its result is the same tensor bit
    for bit and the only memory held is one scale per output row. Observers in any other
    mode are left alone. Whatever an enclosing hold set is put back on exit, also when the
    body or the setup raises.

    Nothing inside the body may change a weight or an observer's statistics: a QuantLinear
    keeps dividing by the scale held at setup, and so does any observer that is still in
    FAKE_QUANT. An observer switched to another mode derives its scale again.
    """
    held = []  # (owner, attribute, the value it had before)
    try:
        for m in module.modules():
            if isinstance(m, ActivationObserver) and m.mode is QuantMode.FAKE_QUANT:
                attr, value = "_frozen_qparams", m.qparams()
            elif isinstance(m, QuantLinear) and m.weight_quant:
                attr, value = "_frozen_weight_scale", m.row_scales()
            else:
                continue
            held.append((m, attr, m.__dict__.get(attr, _UNSET)))
            setattr(m, attr, value)
        yield
    finally:
        for m, attr, previous in reversed(held):
            if previous is _UNSET:
                m.__dict__.pop(attr, None)
            else:
                setattr(m, attr, previous)


#: Elements of a weight that quantization arithmetic will materialise at once. Past this,
#: callers walk output-row bands so the temporaries stay bounded; 64M elements is 256 MB per
#: fp32 copy, small beside a calibration GPU and far above every layer weight in the models
#: here (only a vocabulary projection reaches it).
_QUANT_BAND_ELEMS = 64 << 20


def row_bands(weight: torch.Tensor, band_elems: int = _QUANT_BAND_ELEMS) -> list[slice]:
    """Output-row bands to quantize ``weight`` in, one slice covering it all when it is small.

    Quantizing a weight costs several temporaries its own size (the abs, the divide, the
    round, the int32 cast for the zero-point sum). At a 248320x2048 lm_head that is 1.9 GiB
    each, enough to OOM a 12 GB calibration GPU; banding bounds the peak to one band. The
    scale is per output channel and the zero-point sum is per row, so no reduction crosses a
    band and the quantization is unchanged by the split. ``band_elems`` overrides the budget
    for a caller running where less memory is free.
    """
    rows_per_band = max(1, band_elems // weight.shape[1])
    if weight.shape[0] <= rows_per_band:
        return [slice(None)]
    return [
        slice(lo, min(lo + rows_per_band, weight.shape[0]))
        for lo in range(0, weight.shape[0], rows_per_band)
    ]


class QuantLinear(nn.Module):
    """A bias-free linear layer with optional W8A8 fake quantization.

    Owns its weight parameter directly so a HuggingFace checkpoint maps onto
    <path>.weight as for an nn.Linear. Combines two independently-
    toggled pieces (both off by default, so it is initially identical to an
    unquantized linear):

    * an ActivationObserver on the input (the "A8" half; per-tensor
      asymmetric to match the production kernels), and
    * per-output-channel symmetric weight fake-quant (the "W8" half). Weights are
      static, so the scale is computed directly (one per output row); per-channel
      absorbs per-row magnitude variation a per-tensor scale would average over.

    Supports SmoothQuant: apply_smoothing folds a per-input-channel s
    into the weight (W <- W * s) and divides the input by s in
    forward. Since (x / s) @ (W * s).T == x @ W.T this is exact in
    float but moves activation outliers into the easy-to-quantize weights.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        act_bits: int = 8,
        weight_bits: int = 8,
        act_symmetric: bool = False,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))  # nn.Linear default

        self.act_observer = ActivationObserver(
            num_bits=act_bits, symmetric=act_symmetric, num_features=in_features
        )
        self.weight_bits = weight_bits
        self.weight_quant = False  # toggled via set_weight_quant
        self.eps = eps

        # SmoothQuant per-input-channel factor; ones until apply_smoothing runs.
        # Non-persistent: it is folded into the (persistent) weight, so it need
        # not be checkpointed, and this keeps it out of HF state-dict loading.
        self.smoothing_enabled = False
        self.register_buffer("smooth_scale", torch.ones(in_features), persistent=False)
        #: Quantize the input per row (token) with its own absmax / 127 instead of the static
        #: scale, once fake-quantized. Opt in with enable_per_token_input.
        self.per_token_input = False

    #: The per-row weight scale _frozen_quantization holds for a pass; a class attribute, so
    #: a layer unpickled without __init__ reads None too.
    _frozen_weight_scale = None

    @property
    def weight_qmax(self) -> int:
        return 2 ** (self.weight_bits - 1) - 1

    def weight_scale(self, rows: slice = slice(None)) -> torch.Tensor:
        """Per-output-channel symmetric scale, shape [out_features, 1].

        ``rows`` restricts it to a band of output channels. The scale is per output channel,
        so a band's scale is exactly the corresponding slice of the whole one.
        """
        abs_max = self.weight[rows].detach().abs().amax(dim=1, keepdim=True)
        return (abs_max / self.weight_qmax).clamp_min(self.eps)

    def row_scales(self) -> torch.Tensor:
        """weight_scale in the weight's dtype, as the fake-quant multiplies by it, built in
        row bands so the temporaries stay bounded."""
        return torch.cat(
            [self.weight_scale(band).to(self.weight.dtype) for band in row_bands(self.weight)]
        )

    def _quantized_weight(self, rows: slice = slice(None)) -> torch.Tensor:
        weight = self.weight[rows]
        if not self.weight_quant:
            return weight
        if self._frozen_weight_scale is not None:
            scale = self._frozen_weight_scale[rows]
        else:
            scale = self.weight_scale(rows).to(weight.dtype)
        q = torch.clamp(torch.round(weight / scale), -self.weight_qmax, self.weight_qmax)
        return q * scale

    @torch.no_grad()
    def apply_smoothing(self, s: torch.Tensor) -> None:
        """Folds a per-input-channel SmoothQuant factor s ([in_features])
        into the weight. The fold is in-place and irreversible (run at most once).
        """
        if self.smoothing_enabled:
            raise RuntimeError("smoothing already applied; smooth_quant must run only once")
        s = s.to(self.weight.dtype)
        self.weight.mul_(s)  # W[:, j] *= s[j]
        self.smooth_scale = s
        self.smoothing_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.smoothing_enabled:
            x = x / self.smooth_scale
        # getattr: AxQLinear is made by swapping the class of a built module, so it may predate
        # the attribute.
        if (
            getattr(self, "per_token_input", False)
            and self.act_observer.mode is QuantMode.FAKE_QUANT
        ):
            x = self._quantize_rows(x)
        else:
            x = self.act_observer(x)
        # See row_bands: a vocabulary-sized head cannot be fake-quantized in one shot on a
        # calibration GPU. Banding leaves the quantization unchanged, though the result is
        # not bitwise equal to the one-shot path -- float32 F.linear picks different kernels
        # per weight shape (~1e-6, reproduced with no quantization in play at all).
        bands = row_bands(self.weight) if self.weight_quant else [slice(None)]
        if len(bands) == 1:
            return F.linear(x, self._quantized_weight())
        out = x.new_empty((*x.shape[:-1], self.weight.shape[0]))
        for band in bands:
            out[..., band] = F.linear(x, self._quantized_weight(band))
        return out

    def _quantize_rows(self, x: torch.Tensor) -> torch.Tensor:
        """Symmetric int8 per row: s = absmax / 127, codes clamped to [-127, 127].

        The row scale in the kernel's units (the input after the exported static quantize
        multiplier, 1 / act_scale) is recorded in ``row_scale``: it is the range the device's
        reciprocal LUT spans (models.qwen3.multicore_impl.DOWN_ROW_SCALE_SITE).
        """
        s = (x.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(self.eps)
        self.row_scale(s / self.act_observer.qparams()[0].reshape(()).to(s.dtype))
        return torch.clamp(torch.round(x / s), -127, 127) * s


def enable_per_token_input(module: nn.Module, suffix: str = "mlp.down_proj") -> list[str]:
    """Quantize the input of every QuantLinear whose path ends in ``suffix`` per token
    (QuantLinear.per_token_input). Returns the paths. May run at any time: calibration still
    fits the static scale, which the kernel uses as a plain multiplier before the per-row
    quantize, and the row-scale range is recorded by record_lut_ranges."""
    changed = []
    for name, layer in module.named_modules():
        if (
            isinstance(layer, QuantLinear)
            and name.endswith(suffix)
            and not getattr(layer, "per_token_input", False)
        ):
            layer.per_token_input = True
            layer.row_scale = RangeObserver("reciprocal")
            changed.append(name)
    return changed


class PerChannelActivationObserver(ActivationObserver):
    """Per-channel symmetric activation observer (for the depthwise conv input).

    The depthwise conv input is [B, C, L] and each channel is convolved
    independently, so a single per-tensor activation scale (what QuantLinear uses,
    tamed there by SmoothQuant) crushes the low-magnitude channels of the gated
    B*x to zero and destroys the model. This instead tracks abs-max per channel
    along channel_axis and produces a per-channel symmetric scale (zero-point 0);
    quant/dequant broadcast it back over the batch/length axes. Subclasses
    ActivationObserver so calibrate / enable_w8a8 still discover and drive it.
    """

    def __init__(
        self, num_channels: int, channel_axis: int = 1, *, num_bits: int = 8, eps: float = 1e-12
    ) -> None:
        super().__init__(num_bits=num_bits, symmetric=True, eps=eps)
        self.channel_axis = channel_axis
        # Widen the (scalar) running min/max to one entry per channel.
        self.register_buffer("min_val", torch.zeros(num_channels))
        self.register_buffer("max_val", torch.zeros(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode is QuantMode.OBSERVE:
            xd = x.detach()
            dims = tuple(d for d in range(xd.ndim) if d != self.channel_axis)
            self.min_val = torch.minimum(self.min_val, xd.amin(dim=dims).to(self.min_val.dtype))
            self.max_val = torch.maximum(self.max_val, xd.amax(dim=dims).to(self.max_val.dtype))
            self.num_batches += 1
            return x
        if self.mode is QuantMode.FAKE_QUANT:
            scale, zero_point = self.qparams()  # per-channel, zero_point == 0
            shape = [1] * x.ndim
            shape[self.channel_axis] = -1
            s = scale.reshape(shape).to(x.dtype)
            return self._fake_quant(x, s, torch.zeros_like(s))
        return x


class QuantConv1d(nn.Module):
    """A bias-free depthwise causal Conv1d with optional W8A8 fake quantization.

    The depthwise (groups == channels) analogue of QuantLinear for the LFM2
    short-conv token mixer: each channel owns K FIR taps (weight shape
    [channels, 1, K]) and there is no cross-channel mixing. Owns its weight
    directly so a HuggingFace nn.Conv1d checkpoint maps onto <path>.weight.
    Combines the same two independently-toggled pieces as QuantLinear (both off
    by default, so it is initially identical to an unquantized conv):

    * a PerChannelActivationObserver on the input (the "A8" half): per-channel
      symmetric, because the depthwise conv has no SmoothQuant to migrate the
      gated B*x's per-channel outliers, so a per-tensor scale would zero out the
      quiet channels, and
    * per-output-channel symmetric weight fake-quant (the "W8" half): one scale
      per channel over its K taps.

    Causal like torch.nn.Conv1d(..., padding=K-1)[..., :T]: left-pad by K-1 and
    drop the trailing K-1 outputs. Symmetric (zero-point 0) activation keeps the
    int8 DWPU dequant a pure per-channel scale and lets the zero-init conv-state
    cache represent real-zero exactly.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        *,
        act_bits: int = 8,
        weight_bits: int = 8,
        act_symmetric: bool = True,  # accepted for kwarg-compat; per-channel is always symmetric
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))  # nn.Conv1d default

        # Per-channel symmetric activation quant over the channel axis (conv input is
        # [B, C, L], so axis 1). Per-channel is essential for a depthwise conv (see
        # PerChannelActivationObserver); per-tensor here breaks the model.
        self.act_observer = PerChannelActivationObserver(
            channels, channel_axis=1, num_bits=act_bits
        )
        self.weight_bits = weight_bits
        self.weight_quant = False  # toggled via set_weight_quant
        self.eps = eps

    @property
    def weight_qmax(self) -> int:
        return 2 ** (self.weight_bits - 1) - 1

    def weight_scale(self) -> torch.Tensor:
        """Per-output-channel symmetric scale, shape [channels, 1, 1]."""
        abs_max = self.weight.detach().abs().amax(dim=(1, 2), keepdim=True)
        return (abs_max / self.weight_qmax).clamp_min(self.eps)

    def _quantized_weight(self) -> torch.Tensor:
        if not self.weight_quant:
            return self.weight
        scale = self.weight_scale().to(self.weight.dtype)
        q = torch.clamp(torch.round(self.weight / scale), -self.weight_qmax, self.weight_qmax)
        return q * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[-1]
        y = F.conv1d(
            self.act_observer(x),
            self._quantized_weight(),
            groups=self.channels,
            padding=self.kernel_size - 1,
        )
        return y[..., :seq_len]


def set_weight_quant(module: nn.Module, enabled: bool = True) -> None:
    """Enables or disables weight fake-quant on every QuantLinear / QuantConv1d."""
    for layer in module.modules():
        if isinstance(layer, (QuantLinear, QuantConv1d)):
            layer.weight_quant = enabled


def enable_w8a8(module: nn.Module) -> None:
    """Turn on 8-bit weights and activation fake-quant.

    Per-token (dynamic) activations need no calibration; per_tensor ones must
    be calibrated first in OBSERVE mode (after SmoothQuant, if used).
    """
    set_quant_mode(module, QuantMode.FAKE_QUANT)
    set_weight_quant(module, True)


def disable_quant(module: nn.Module) -> None:
    """Convenience: return the model to full-precision behaviour."""
    set_quant_mode(module, QuantMode.DISABLED)
    set_weight_quant(module, False)


def _is_qk_smoothable(module: nn.Module) -> bool:
    """Whether module is a quantized attention supporting QK-smoothing.

    Duck-typed so the toolkit needs no architecture import.
    """
    return (
        getattr(module, "quantize", False)
        and hasattr(module, "q_observer")
        and hasattr(module, "k_observer")
        and hasattr(module, "q_smooth_scale")
        and hasattr(module, "k_smooth_scale")
        and hasattr(module, "qk_smoothing_enabled")
    )


def apply_smooth_quant(
    groups: list[list[QuantLinear]], alpha: float = 0.8, eps: float = 1e-5
) -> None:
    """Applies SmoothQuant to each group of input-sharing QuantLinear.

    For each group, computes one per-input-channel factor

        s_j = max|X_j|**alpha / max|W_j|**(1 - alpha)

    (max|X_j| the shared calibrated activation max, max|W_j| the max over
    all the group's weights) and folds it into each member, migrating activation
    outliers into the weights so cheap per-tensor activation quant is accurate.
    alpha is the migration strength (0.8 matches the production
    recommendation). Requires calibrated observers. Members of a group share one
    set of activation quant params; the grouping is the caller's responsibility.
    """
    for group in groups:
        s = smooth_quant_scale(group, alpha=alpha, eps=eps)
        for layer in group:
            layer.apply_smoothing(s)


def smooth_quant_scale(
    group: list[QuantLinear], alpha: float = 0.8, eps: float = 1e-5
) -> torch.Tensor:
    """The per-input-channel SmoothQuant factor for one input-sharing group.

    Split out from apply_smooth_quant so a caller can compute the factors WITHOUT folding
    them: a streaming quantizer applies them to one checkpoint tensor at a time and never
    holds a smoothed copy of the model (see axq.quantize_checkpoint).

    The weight max is taken a band of output rows at a time. A max needs no accumulator,
    so banding it is exact, and it keeps a vocabulary-sized head from materializing its own
    abs() -- 2.4 GB at a 27B lm_head.
    """
    act_max = None
    weight_max = None
    for layer in group:
        cam = layer.act_observer.channel_abs_max
        if cam is None or int(layer.act_observer.num_batches.item()) == 0:
            raise RuntimeError("calibrate before smooth_quant (no activation stats)")
        for band in row_bands(layer.weight):
            wm = layer.weight[band].detach().abs().amax(dim=0)  # [in_features]
            weight_max = wm if weight_max is None else torch.maximum(weight_max, wm)
        act_max = cam if act_max is None else torch.maximum(act_max, cam)
    return (
        act_max.clamp_min(eps).pow(alpha) / weight_max.clamp_min(eps).pow(1 - alpha)
    ).clamp_min(eps)


def smooth_qk(module: nn.Module, alpha: float = 0.5, eps: float = 1e-5) -> None:
    """Applies QK-smoothing to every QK-smoothable attention under module.

    Computes a per-head-dim factor

        s_d = max|K_d|**alpha / max|Q_d|**(1 - alpha)

    from the calibrated Q/K channel maxima, split between K (x/s) and Q
    (x*s) so it cancels in Q*K^T while balancing their per-channel
    magnitudes for quantization. alpha defaults to 0.5 (production
    recommendation). Requires calibrated attention observers.
    """
    for sdpa in module.modules():
        if not _is_qk_smoothable(sdpa):
            continue
        if sdpa.qk_smoothing_enabled:
            raise RuntimeError("QK-smoothing already applied; smooth_qk must run only once")
        max_q = sdpa.q_observer.channel_abs_max
        max_k = sdpa.k_observer.channel_abs_max
        if int(sdpa.q_observer.num_batches.item()) == 0:
            raise RuntimeError("calibrate before smooth_qk (no Q/K stats)")
        s = (max_k.clamp_min(eps).pow(alpha) / max_q.clamp_min(eps).pow(1 - alpha)).clamp_min(eps)
        sdpa.k_smooth_scale = s  # K: x / s
        sdpa.q_smooth_scale = 1.0 / s  # Q: x / (1/s) = x * s
        sdpa.qk_smoothing_enabled = True


def set_calibration_method(
    module: nn.Module, method: str, *, percentile: float = 99.99, only_asymmetric: bool = True
) -> int:
    """Set the activation clip calibration ("minmax" | "percentile") on observers.

    only_asymmetric restricts it to the affine (non-zero-pinned) observers -- the
    Linear activations the percentile fix targets -- leaving the softmax/V observers
    (pinned-zero, bounded ranges) on min-max. Returns the count of observers changed.
    """
    n = 0
    for obs in module.modules():
        if isinstance(obs, ActivationObserver) and not (only_asymmetric and obs.pinned_zero):
            obs.calib_method = method
            obs.percentile = percentile
            n += 1
    return n


#: Tokens per lm_head slice during calibration. The head's logits are (tokens x vocab)
#: and Qwen3.5's vocab is 248320, so at fp32 a 512-token window is 0.47 GB -- larger than
#: a third of an 0.8B model, and the whole of what --calib-batch multiplies (measured
#: 0.48 / 1.91 / 3.81 GB of transient at batch 1 / 4 / 8).
_HEAD_CHUNK = 64


def _calibration_forward(module: nn.Module, batch) -> None:
    """One calibration forward, without materialising the whole logits tensor.

    The head is still RUN -- its ActivationObserver watches its INPUT, and
    `export_linear_quant_params` exports every QuantLinear including this one, so skipping
    it would silently ship an uncalibrated head. But nothing reads the logits, so off the
    host the sequence is fed through in slices and each slice's output dropped. The
    observer sees exactly the same values either way: it reduces over the input, and both
    the min/max and the histogram passes are order-independent.
    """
    backbone = getattr(module, "model", None)
    head = getattr(module, "lm_head", None)
    if backbone is None or head is None:
        module(batch)
        return
    out = backbone(batch)
    hidden = out[0] if isinstance(out, (tuple, list)) else getattr(out, "last_hidden_state", out)
    # Slicing bounds the logits tensor on a calibration GPU, and costs one pass over the
    # vocabulary-sized weight per slice: at 248320x4096 the 16 slices of a 1024-token
    # window measured 25.6s against 0.33s for the single call, 62% of the whole
    # calibration pass. The host has room for the logits, so it takes the window whole.
    chunk = hidden.shape[-2] if hidden.device.type == "cpu" else _HEAD_CHUNK
    for i in range(0, hidden.shape[-2], chunk):
        head(hidden[..., i : i + chunk, :])


def calibrate(module: nn.Module, calibration) -> None:
    """Run calibration through module in OBSERVE mode (resetting first).

    Percentile observers get a second HIST pass: the OBSERVE pass fixes each one's
    histogram range to its min/max, then HIST accumulates the distribution so qparams
    can clip the tails at the requested percentile.

    Observers are reset and driven on the WHOLE module; only the head's output is
    chunked -- see ``_calibration_forward``.
    """
    reset_observers(module)
    set_quant_mode(module, QuantMode.OBSERVE)
    with torch.no_grad():
        for batch in calibration:
            _calibration_forward(module, batch)
    hist_obs = [
        o
        for o in module.modules()
        if isinstance(o, ActivationObserver) and o.calib_method == "percentile"
    ]
    if hist_obs:
        set_quant_mode(module, QuantMode.DISABLED)  # others: passthrough, keep their min/max
        for o in hist_obs:
            o._init_hist()
            o.mode = QuantMode.HIST
        with torch.no_grad():
            for batch in calibration:
                _calibration_forward(module, batch)


#: Candidate scales of a searched input range, as fractions of its calibrated min/max.
CLIP_RATIOS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)


class CalibrationBatches(list):
    """A calibration list whose entries may stack several samples, carrying beside each entry
    the original index of each of its rows (``rows[e][r]``), so a reader can find a sample
    whatever the stacking (generate._stack). Survives ``list()`` in quantize_model by being
    read before it."""

    def __init__(self, entries, rows):
        super().__init__(entries)
        self.rows = list(rows)

    def replace(self, entries) -> "CalibrationBatches":
        """The same stacking over new entries (the entries moved to a device)."""
        return CalibrationBatches(entries, self.rows)


def _search_rows(calibration, samples: int, rows_of=None) -> list:
    """``samples`` calibration rows spread evenly over the samples, each as a batch of one.

    The rows are ordered by their original sample index (``rows_of``, from
    CalibrationBatches), so the same samples are picked, and run alone, whatever calib_batch
    stacked them into. Without it, the list order is the sample order. An entry that is not a
    [batch, ...] tensor (a dict of inputs) counts as one row.
    """
    rows = []
    for entry, batch in enumerate(calibration):
        stacked = isinstance(batch, torch.Tensor) and batch.dim() >= 2
        for r in range(batch.shape[0] if stacked else 1):
            index = rows_of[entry][r] if rows_of is not None else len(rows)
            rows.append((index, entry, r if stacked else None))
    if not rows:
        return []
    rows = [(entry, r) for _, entry, r in sorted(rows)]
    picks = torch.linspace(0, len(rows) - 1, min(samples, len(rows))).round().long().unique()
    out = []
    for i in picks.tolist():
        entry, r = rows[i]
        batch = calibration[entry]
        out.append(batch if r is None else batch[r : r + 1])
    return out


def search_input_clip(
    module: nn.Module,
    calibration,
    linears: Sequence[QuantLinear],
    *,
    ratios: Sequence[float] = CLIP_RATIOS,
    samples: int = 64,
    rows_of=None,
) -> list[float]:
    """Scale each linear's calibrated input range by the ratio that minimises its output error.

    A min/max range is sized by the largest values the calibration ever saw. When a few values
    are far above the rest (the first-token values of a SwiGLU output, which down_proj takes),
    that grid rounds most other values to the zero point. For every candidate ratio c the
    linear's input is fake-quantized on [c * min, c * max] and its weight as in its forward, and
    the error is the mean over tokens of |out - ref|^2 / |ref|^2 against the fp output, over
    ``samples`` calibration rows spread evenly over the set (_search_rows): each token weighs
    the same, so the few clipped values cost only their own tokens, and a token's |ref|^2 is
    floored at 1e-4 of its batch's mean so a near-zero output cannot decide the choice. The
    ranges must be final (after smoothing), and it runs once: a second call would clip the
    clipped range again. Observer modes are restored. Returns the chosen ratio per linear.
    """
    if not linears:
        return []
    if any(getattr(layer, "input_clip_searched", False) for layer in linears):
        raise RuntimeError("search_input_clip already applied; it must run only once")
    errors = {layer: torch.zeros(len(ratios), dtype=torch.float64) for layer in linears}

    def measure(layer, inputs):
        x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
        if layer.smoothing_enabled:
            x = x / layer.smooth_scale.float()
        observer = layer.act_observer
        weight = layer.weight.detach().float()
        w_scale = layer.weight_scale().float()  # the per-row grid the forward uses
        quantized_weight = (
            torch.clamp(torch.round(weight / w_scale), -layer.weight_qmax, layer.weight_qmax)
            * w_scale
        )
        ref = F.linear(x, weight)
        norm = ref.pow(2).sum(-1)
        norm = norm.clamp_min(max(1e-4 * float(norm.mean()), 1e-30))
        for i, c in enumerate(ratios):
            scale, zero_point = observer._range_to_qparams(
                observer.min_val * c, observer.max_val * c
            )
            out = F.linear(
                observer._fake_quant(x, scale.float(), zero_point.float()), quantized_weight
            )
            errors[layer][i] += float(((out - ref).pow(2).sum(-1) / norm).sum())

    modes = {o: o.mode for o in module.modules() if isinstance(o, ActivationObserver)}
    set_quant_mode(module, QuantMode.DISABLED)  # the fp forward, as in calibration
    handles = [layer.register_forward_pre_hook(measure) for layer in linears]
    try:
        with torch.no_grad():
            for batch in _search_rows(calibration, samples, rows_of):
                _calibration_forward(module, batch)
    finally:
        for handle in handles:
            handle.remove()
        for observer, mode in modes.items():
            observer.mode = mode
    chosen = []
    for layer in linears:
        c = ratios[int(torch.argmin(errors[layer]))]
        layer.act_observer.min_val = layer.act_observer.min_val * c
        layer.act_observer.max_val = layer.act_observer.max_val * c
        layer.input_clip_searched = True
        chosen.append(c)
    return chosen


def clip_input_range_linears(module: nn.Module) -> list[QuantLinear]:
    """The clip sites with the clip enabled whose input is a static min/max per-tensor range.

    A clip site is a linear whose ``clip_site`` is set (each SwiGLU down_proj); its clip is on
    only once ``set_input_clip`` enables it. An AxQ linear (``axq_enabled`` present) quantizes
    on its own scheme and is left out, as is a percentile or per-channel observer, whose range
    is not a min/max to scale.
    """
    if not isinstance(module, nn.Module):
        return []
    return [
        m
        for m in module.modules()
        if isinstance(m, QuantLinear)
        and getattr(m, "clip_site", False)
        and getattr(m, "clip_input_range", False)
        and not hasattr(m, "axq_enabled")
        and m.act_observer.calib_method == "minmax"
        and not m.act_observer.per_channel
    ]


def set_input_clip(module: nn.Module, enabled: bool) -> int:
    """Turn the input clip of every clip site under module on or off; returns the site count.

    A build calls it through ``apply_down_proj_clip``, which resolves the architecture's
    declared default and GenerationConfig.clip_down_proj.
    """
    count = 0
    for m in module.modules() if isinstance(module, nn.Module) else ():
        if isinstance(m, QuantLinear) and getattr(m, "clip_site", False):
            m.clip_input_range = bool(enabled)
            count += 1
    return count


def exclude_input_clip(module: nn.Module) -> None:
    """Remove every clip site under module for good: a vision or audio tower built from a text
    decoder's layers is never clipped, whatever a build enables."""
    for m in module.modules():
        if isinstance(m, QuantLinear):
            m.clip_site = False
            m.clip_input_range = False


def apply_down_proj_clip(module: nn.Module, architecture: str, setting: bool | None) -> bool:
    """Enable or disable the down_proj clip of a loaded model before it is quantized: the
    architecture's declared default (shared.config.CLIP_DOWN_PROJ_ON_BY_DEFAULT) when
    ``setting`` is None, else ``setting``. Returns whether it is on."""
    from .shared.config import clip_down_proj_enabled

    enabled = clip_down_proj_enabled(architecture, setting)
    set_input_clip(module, enabled)
    return enabled


def _smoothed_observers(module: nn.Module) -> list:
    """(observer, smooth_scale) for every observer whose input smoothing rescaled.

    An observer that was NOT smoothed needs nothing: smoothing is output-neutral, so its
    input is unchanged and its first-pass range still holds.
    """
    pairs = []
    for m in module.modules():
        if isinstance(m, QuantLinear) and getattr(m, "smoothing_enabled", False):
            pairs.append((m.act_observer, m.smooth_scale))
        if getattr(m, "qk_smoothing_enabled", False):
            pairs.append((m.q_observer, m.q_smooth_scale))
            pairs.append((m.k_observer, m.k_smooth_scale))
    return pairs


def quantize_model(
    module: nn.Module,
    calibration,
    *,
    groups: list[list[QuantLinear]] | None = None,
    smooth_alpha: float | None = 0.8,
    qk_alpha: float | None = 0.5,
    clip_searched: Sequence[QuantLinear] | None = None,
) -> None:
    """Calibrate and enable W8A8 (+ SmoothQuant / QK-smoothing) in one call.

    Runs the order-sensitive PTQ sequence: calibrate, smooth (linears via
    smooth_alpha/groups, attention via qk_alpha; each skipped when its
    alpha is None or nothing is smoothable), re-calibrate on the smoothed
    activations, then switch to fake-quant. groups is the input-sharing
    grouping (per-layer singletons when None). clip_searched names linears whose
    final input range is then clipped by search_input_clip; None (the default) means every
    clip site whose clip is enabled (clip_input_range_linears), and () turns the clip off.

    Must run on a freshly-loaded model — the smoothing folds are one-shot.
    """
    rows_of = getattr(calibration, "rows", None)  # CalibrationBatches: the sample of each row
    calibration = list(calibration)
    if groups is None:
        groups = [[m] for m in module.modules() if isinstance(m, QuantLinear)]

    calibrate(module, calibration)
    smoothed = False
    if smooth_alpha is not None:
        apply_smooth_quant(groups, alpha=smooth_alpha)
        smoothed = True
    if qk_alpha is not None and any(_is_qk_smoothable(m) for m in module.modules()):
        smooth_qk(module, alpha=qk_alpha)
        smoothed = True
    if smoothed:
        # Second pass, or derive it. SmoothQuant is output-neutral (it folds s into the
        # weight and divides the input by it), so every layer sees the SAME input it saw in
        # the first pass and the only thing this pass learns is each smoothed observer's
        # own range, over x / s. That is recoverable from the signed per-channel range the
        # first pass already recorded -- so a whole extra sweep of the corpus, half of
        # calibration, is avoidable. Falls back to re-observing whenever any smoothed
        # observer cannot derive it (a percentile clip needs a histogram of the smoothed
        # tensor, which per-channel extremes cannot reconstruct).
        smoothed_observers = _smoothed_observers(module)
        if smoothed_observers and all(o.can_rescale() for o, _ in smoothed_observers):
            for observer, scale in smoothed_observers:
                observer.rescale_from_channels(scale)
        else:
            calibrate(module, calibration)  # per-tensor scales must see smoothed inputs
    if clip_searched is None:
        clip_searched = clip_input_range_linears(module)
    search_input_clip(module, calibration, clip_searched, rows_of=rows_of)
    enable_w8a8(module)
