#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Scoring a quantization scheme against a fixture.

``fixtures`` pins the data; this turns it into a number that two schemes can be compared
on. The whole point is that the metric, the calibration/evaluation split, and the noise
floor are decided ONCE here rather than re-derived by each experiment -- every wrong answer
this bench exists to prevent came from an experiment inventing its own.

WHAT IS MEASURED
================
Relative Frobenius error of the SITE OR BLOCK OUTPUT against an fp32 reference built from
the real weights and held-out activations:

    ||y_hat - y||_F / ||y||_F

Output, never weights. A weight-space proxy is what let a GPTQ run with a Hessian in the
wrong basis look like a 28% improvement while the thing that ships got 28% worse: the proxy
moved the right way and the output moved the other. ``score_block`` goes further and scores
a whole MLP with its activations quantized too, which is the only number that tracked
end-to-end quality in practice.

THE SPLIT IS STRUCTURAL
=======================
A scheme is fitted through a ``Calibration`` handle, which exposes calibration activations,
moments and Hessians and has NO path to the evaluation set -- not by convention, by
construction: it closes over ``split="calib"`` and never sees the fixture. Fitting a scale
on the tokens it is then scored on flatters every calibrated scheme, and is invisible in
the result.

NOISE IS REPORTED, NOT ASSUMED
==============================
Every score carries a bootstrap interval over evaluation WINDOWS (the unit that is actually
independent -- tokens within a window are not), and ``compare`` bootstraps the RATIO of two
schemes against the same resamples. A paired interval is much tighter than two separate
ones and it answers the question actually being asked. Two claims retracted from this work
-- "_S buys 8-45%" and "alpha 0.5 beats _H" -- were both differences inside an interval
nobody had computed.

PRECISION
=========
Reference and quantized paths both run fp32 with sums accumulated in fp64, so matmul
rounding sits at 5.7e-7 relative -- four orders below anything measurable here. TF32 is
DISABLED below because it costs 500x of that: 2.9e-4, which is still small against an AxQ8
error of ~1.6e-2 but is the same size as the DIFFERENCES between schemes (~5e-4 absolute),
which is what this harness exists to resolve. The default has flipped between torch
versions, so it is pinned rather than assumed.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np
import torch

from .. import axq
from .fixtures import SITES, Fixture
from .gptq import GPTQConfig, prepare_hessian, quantize_rotated

# See PRECISION above. Pinned, not assumed: the torch default has changed between versions
# and TF32 costs 500x on the reference, enough to swamp the differences being measured.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclasses.dataclass(frozen=True)
class Score:
    """A relative Frobenius error with a bootstrap interval over evaluation windows."""

    error: float
    lo: float
    hi: float
    #: Per-window squared error and reference energy. Kept so ``compare`` can bootstrap a
    #: PAIRED ratio against the same resamples rather than two independent intervals.
    sq_err: np.ndarray
    sq_ref: np.ndarray

    def __str__(self) -> str:
        return f"{self.error:.4f} [{self.lo:.4f}, {self.hi:.4f}]"


def _resamples(n_windows: int, draws: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_windows, (draws, n_windows))


def _score(
    ref: torch.Tensor, got: torch.Tensor, windows: int, *, draws: int = 2000, seed: int = 0
) -> Score:
    """Windows are axis 0 of both tensors; everything after it is one window's output."""
    d = (got - ref).reshape(windows, -1).double()
    r = ref.reshape(windows, -1).double()
    sq_err = d.square().sum(1).cpu().numpy()
    sq_ref = r.square().sum(1).cpu().numpy()
    idx = _resamples(windows, draws, seed)
    boot = np.sqrt(sq_err[idx].sum(1) / sq_ref[idx].sum(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return Score(float(np.sqrt(sq_err.sum() / sq_ref.sum())), float(lo), float(hi), sq_err, sq_ref)


class Calibration:
    """Everything a scheme may see while fitting, and nothing else.

    Built by ``_calibration`` from closures bound to the calibration split, so there is no
    reachable path from here to the evaluation activations."""

    def __init__(self, layer: int, site: str, weights: dict, x, moments, hessian, stat) -> None:
        self.layer, self.site, self.weights = layer, site, weights
        self.x, self.moments, self.hessian = x, moments, hessian
        #: ``stat(kind)`` -- rms, abs_max, lp<p> or p<q>; see Fixture.channel_stat.
        self.stat = stat

    def rms(self, name: str = "x") -> torch.Tensor:
        return self.moments(name)["sq_mean"].sqrt()

    def abs_max(self, name: str = "x") -> torch.Tensor:
        return self.moments(name)["abs_max"]


def _calibration(fx: Fixture, layer: int, site: str, weights: dict) -> Calibration:
    def tensor(name: str = "x") -> torch.Tensor:
        return _t(fx.tensor("calib", layer, site, name, weights))

    def moments(name: str = "x") -> dict:
        m = fx.calib(layer, site, name)
        return {k: _t(v) if isinstance(v, np.ndarray) else v for k, v in m.items()}

    return Calibration(
        layer,
        site,
        {k: _t(v) for k, v in weights.items()},
        tensor,
        moments,
        lambda name="x": _t(fx.hessian(layer, site)),
        lambda kind: _t(fx.channel_stat(layer, site, kind, weights)),
    )


def _t(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).float().to(DEVICE)


class Scheme(Protocol):
    """Fits against calibration only, and returns the site's forward pass."""

    name: str

    def fit(self, cal: Calibration) -> Callable[..., dict[str, torch.Tensor]]: ...


@dataclasses.dataclass(frozen=True)
class Exact:
    """fp32 reference. Scores 0 by construction, which is the point: it is the sanity
    check that the harness is comparing a thing against itself correctly."""

    name: str = "fp32"

    def fit(self, cal: Calibration):
        w = cal.weights
        return lambda x: {n: x @ w[n].T for n in _weight_names(cal.site)}


def smooth_scale(
    act: torch.Tensor,
    weights: Sequence[torch.Tensor],
    alpha: float,
    wstat: str = "max",
    eps: float = 1e-5,
) -> torch.Tensor:
    """SmoothQuant per-input-channel factor: ``act**alpha / weight**(1 - alpha)``.

    Identical to ``quant.smooth_quant_scale`` at ``wstat="max"`` with ``act`` the channel
    abs-max -- pinned by a test, because that function needs calibrated ``QuantLinear``
    observers and cannot be handed a fixture's statistics.

    BOTH statistics are arguments because both change the answer. The activation max loses
    to its RMS at most layers. And the error model ``||dy|| ~ ||W s||_F ||x / s||_F`` is
    minimised at ``s_k ~ (||x_k|| / ||W_k||)**0.5``, which is an RMS on BOTH sides -- so
    pairing an activation RMS with a weight max is a hybrid of two derivations, not either
    one of them."""
    w = channel_stat(torch.cat(list(weights), dim=0), wstat)
    return (act.clamp_min(eps).pow(alpha) / w.clamp_min(eps).pow(1 - alpha)).clamp_min(eps)


def block_constant(s: torch.Tensor, block: int) -> torch.Tensor:
    """Collapse a per-channel smoothing factor to one value per rotation block, using the
    geometric mean because the objective is a product of norms.

    A block-constant factor COMMUTES with the Hadamard -- ``rotate(x/s) == rotate(x)/s``
    when s is constant across the block -- while a per-channel one does not, since the
    rotation mixes differently-scaled channels. So this separates the two things _S could
    be doing after a rotation: rebalancing energy ACROSS blocks, which the rotation cannot
    do because it never mixes across them, and shaping WITHIN a block, which it undoes."""
    return s.reshape(-1, block).log().mean(1, keepdim=True).exp().expand(-1, block).reshape(-1)


def channel_stat(rows: torch.Tensor, kind: str) -> torch.Tensor:
    """Per-COLUMN statistic of a ``(rows, K)`` matrix. The weight-side counterpart of
    ``Fixture.channel_stat``, and it takes the same kind names: ``max``, ``rms``,
    ``lp<p>`` (``mean(|.|^p)^(1/p)``, so p=2 is rms and p->inf is max), ``p<q>`` (the
    q'th percentile of the absolute value)."""
    a = rows.abs()
    if kind == "max":
        return a.amax(0)
    if kind == "rms":
        return a.square().mean(0).sqrt()
    if kind.startswith("lp"):
        p = float(kind[2:])
        return a.pow(p).mean(0).pow(1.0 / p)
    if kind.startswith("p"):
        q = float(kind[1:].replace("_", "."))
        k = max(1, min(a.shape[0], round(q / 100.0 * a.shape[0])))
        return a.kthvalue(k, dim=0).values
    raise ValueError(f"unknown statistic {kind!r}")


@dataclasses.dataclass(frozen=True)
class AxQ:
    """An AxQ format, weights and activations both, exactly as ``AxQLinear`` runs it.

    ``stat`` selects the activation statistic the ``_S`` factor is built from. It is a knob
    rather than a constant because the shipped ``smooth_quant_scale`` uses ``max`` and the
    measurements say ``rms``; scoring both against each other is the point."""

    fmt: str = "AxQ8_H"
    alpha: float = 0.5
    stat: str = "rms"
    wstat: str = "max"
    #: 0 keeps the factor per input channel; a block size makes it constant over each
    #: rotation block. See ``block_constant``.
    smooth_block: int = 0
    #: "row" is the shipped per-token int8 scale. "tensor" is one scale for the whole
    #: activation -- what SmoothQuant assumes, and the reason it uses a max: minimising a
    #: GLOBAL max means equalising channel maxima, which is its formula exactly.
    act_scope: str = "row"
    gptq: GPTQConfig | None = None

    @property
    def name(self) -> str:
        return (
            self.fmt
            + (
                f" {self.stat}/{self.wstat} {self.alpha:g}"
                + (f" blk{self.smooth_block}" if self.smooth_block else "")
                if axq.AxQFormat.parse(self.fmt).smooth
                else ""
            )
            + (f" gptq:{self.gptq.key}" if self.gptq else "")
        )

    def fit(self, cal: Calibration):
        fmt = axq.AxQFormat.parse(self.fmt)
        names = _weight_names(cal.site)
        s = None
        if fmt.smooth:
            act = cal.stat(self.stat)
            s = smooth_scale(act, [cal.weights[n] for n in names], self.alpha, self.wstat)
            if self.smooth_block:
                s = block_constant(s, self.smooth_block)
        block = axq.rotation_block(cal.weights[names[0]].shape[1]) if fmt.rotate else 0
        # One Hessian per SITE, not per matrix: the site's weights share an input, which is
        # the whole reason they share a smoothing factor and an activation quantization.
        h = prepare_hessian(cal.hessian(), s, block) if self.gptq else None

        wq = {}
        for n in names:
            w = cal.weights[n].double()
            if s is not None:
                w = w * s.double()  # fold s into the weight; x carries 1/s
            w = w.float().contiguous()
            if h is None:
                axq.fake_quantize_(w, fmt)  # leaves w ROTATED under _H
            else:
                w = quantize_rotated(axq.rotate(w, block) if block else w, h, fmt, self.gptq)
            wq[n] = w

        def forward(x):
            if s is not None:
                x = x / s
            if block:
                x = axq.rotate(x, block)
            if self.act_scope == "tensor":
                scale = (x.abs().amax() / 127.0).clamp_min(1e-30)
                xq = torch.round(x / scale).clamp(-127, 127) * scale
            else:
                xq = axq.quantize_activation(x)
            return {n: xq @ wq[n].T for n in names}

        return forward


@dataclasses.dataclass(frozen=True)
class PerSite:
    """Different schemes at different sites of one block: mixed precision BETWEEN the
    projections of an op.

    That is the only granularity at which mixed precision survived measurement. Within a
    tensor it is dead -- the error is uniform at 64-channel block granularity, with the
    top 10% of channels carrying 10.0-11.1% of it -- so there is no concentration of
    importance to spend extra bits on."""

    schemes: dict

    @property
    def name(self) -> str:
        return " | ".join(f"{k}:{v.name}" for k, v in self.schemes.items())

    def fit(self, cal: Calibration):
        return self.schemes[cal.site].fit(cal)


@dataclasses.dataclass(frozen=True)
class RTN:
    """Per-output-channel round-to-nearest weights with per-row int8 activations: the
    shape of the shipped W8A8 path, and the baseline AxQ has to beat."""

    bits: int = 8

    @property
    def name(self) -> str:
        return f"RTN w{self.bits}a8"

    def fit(self, cal: Calibration):
        qmax = 2 ** (self.bits - 1) - 1
        wq = {}
        for n in _weight_names(cal.site):
            w = cal.weights[n]
            scale = (w.abs().amax(1, keepdim=True) / qmax).clamp_min(1e-12)
            wq[n] = torch.round(w / scale).clamp(-qmax, qmax) * scale

        def forward(x):
            xq = axq.quantize_activation(x)
            return {n: xq @ w.T for n, w in wq.items()}

        return forward


def _weight_names(site: str) -> list[str]:
    return [p.split(".")[-1] for p in SITES[site].weights]


@dataclasses.dataclass(frozen=True)
class Block:
    """An ordered composition of sites, scored at its output with every site quantized."""

    sites: tuple[str, ...]
    #: ``(run, x) -> y``, where ``run(site, x)`` returns that site's projections.
    forward: Callable


def _mlp(run, x):
    p = run("mlp_in", x)
    return run("mlp_out", torch.nn.functional.silu(p["gate_proj"]) * p["up_proj"])["down_proj"]


BLOCKS: dict[str, Block] = {"mlp": Block(("mlp_in", "mlp_out"), _mlp)}


@dataclasses.dataclass(frozen=True)
class Operator:
    """A site with inputs and NO weights, scored against an exact evaluation of the
    mathematical function rather than against a quantized model of it.

    Attention needs its own kind because three things about it are not true of a
    projection. It is not pointwise in tokens, so a token subsample is a different
    computation and only whole windows may be sampled. Its error depends on how much
    CONTEXT a query sees, so a single scalar per layer averages a curve and hides it --
    ``bands`` splits the report by query position, which is the effective context. And it
    has no weights, so there is nothing for GPTQ to do and no Hessian to take."""

    site: str
    tensors: tuple[str, ...]
    #: ``(**tensors) -> exact output``, in fp32.
    exact: Callable
    #: Query-position ranges the error is reported over. A query at position p attends
    #: over p+1 keys, so one window already spans every context up to its length.
    bands: tuple[tuple[int, int], ...] = ()


def _causal_mask(n: int, device) -> torch.Tensor:
    # QuantSDPA slices this as attn_mask[:, :, :, :ctx], so it has to be 4-D.
    return torch.triu(torch.full((n, n), float("-inf"), device=device), 1)[None, None]


def _exact_attention(q, k, v):
    """Causal softmax attention in fp32. The capture ran independent windows, so causality
    is within a window and each window is one sequence."""
    s = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
    return torch.softmax(s + _causal_mask(q.shape[-2], q.device), -1) @ v


OPERATORS: dict[str, Operator] = {
    "sdpa": Operator(
        "sdpa",
        ("q", "k", "v"),
        _exact_attention,
        bands=((0, 16), (16, 64), (64, 256), (256, 1024), (1024, 4096)),
    ),
}


def score_operator(
    fx: Fixture, layer: int, name: str, scheme, weights: dict | None = None, **kw
) -> dict[str, Score]:
    """Score an operator per context band. Returns ``{band label: Score}`` plus "all".

    Reporting the bands separately is not presentation: for attention the aggregate over a
    window is dominated by early query positions, and two schemes whose per-band curves
    CROSS can look settled in the mean."""
    spec = OPERATORS[name]
    w = weights if weights is not None else {}
    cal = _calibration(fx, layer, spec.site, w)
    fitted = scheme.fit(cal)
    ins = {t: _t(fx.tensor("eval", layer, spec.site, t, w)) for t in spec.tensors}
    ref = spec.exact(**ins)
    got = fitted(**ins)
    windows, seq = ref.shape[0], ref.shape[-2]
    out = {}
    for lo, hi in (*spec.bands, (0, seq)):
        if lo >= seq:
            continue
        hi = min(hi, seq)
        label = "all" if (lo, hi) == (0, seq) else f"{lo}-{hi}"
        a, b = ref[..., lo:hi, :], got[..., lo:hi, :]
        out[label] = _score(a.reshape(windows, -1), b.reshape(windows, -1), windows, **kw)
    return out


def reference(
    fx: Fixture, layer: int, target: str, weights: dict | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(eval input, fp32 reference output)`` for a site or block.

    Depends on the layer and nothing else, so a sweep computes it once and hands it to
    every variant rather than rebuilding it per scheme."""
    w = weights if weights is not None else fx.weights(layer)
    if target in BLOCKS:
        spec = BLOCKS[target]
        exact = {s: Exact().fit(_calibration(fx, layer, s, w)) for s in spec.sites}
        x = _t(fx.eval_x(layer, spec.sites[0], w))
        return x, spec.forward(lambda s, t: exact[s](t), x)
    x = _t(fx.eval_x(layer, target, w))
    exact = Exact().fit(_calibration(fx, layer, target, w))
    return x, torch.cat([exact(x)[n] for n in _weight_names(target)], dim=-1)


def score_site_parts(
    fx: Fixture,
    layer: int,
    site: str,
    scheme: Scheme,
    weights: dict | None = None,
    *,
    ref=None,
    **kw,
) -> dict[str, Score]:
    """One score per WEIGHT MATRIX of a site, plus ``all`` for the concatenation.

    The two are not interchangeable, and reporting only the concatenation misleads on any
    site whose matrices differ in width. ``all`` is WIDTH-WEIGHTED: on ``qkv``, q_proj is
    4096 of 5120 output channels, so ``all`` is essentially q_proj's number and says
    nothing about k and v -- which measure ~2x worse. The GGUF ecosystem allocates bits
    per matrix (llama.cpp and Unsloth both give attn_v ~1.4 bits more than attn_q/k), so a
    per-matrix number is the one that can be compared against it."""
    w = weights if weights is not None else fx.weights(layer)
    fitted = scheme.fit(_calibration(fx, layer, site, w))
    x, ref = ref if ref is not None else reference(fx, layer, site, w)
    got = fitted(x)
    names = _weight_names(site)
    windows = fx.spec.eval_windows
    out, off = {}, 0
    for n in names:
        width = got[n].shape[-1]
        # the reference is the parts concatenated in _weight_names order, so slicing it
        # back apart costs nothing and keeps one fp32 evaluation for the whole site
        part = ref[..., off : off + width]
        off += width
        out[n] = _score(part.reshape(windows, -1), got[n].reshape(windows, -1), windows, **kw)
    cat = torch.cat([got[n] for n in names], dim=-1)
    out["all"] = _score(ref.reshape(windows, -1), cat.reshape(windows, -1), windows, **kw)
    return out


def score_site(
    fx: Fixture,
    layer: int,
    site: str,
    scheme: Scheme,
    weights: dict | None = None,
    *,
    ref=None,
    **kw,
) -> Score:
    """One site in isolation: exact activations in, quantized projections out."""
    return score_site_parts(fx, layer, site, scheme, weights, ref=ref, **kw)["all"]


def score_block(
    fx: Fixture,
    layer: int,
    block: str,
    scheme: Scheme,
    weights: dict | None = None,
    *,
    ref=None,
    **kw,
) -> Score:
    """A whole block with every site quantized, scored at the block output.

    This is the number that tracked end-to-end quality: a scheme can win on each projection
    in isolation and lose here, because the error that matters is the one that survives the
    nonlinearity between them."""
    w = weights if weights is not None else fx.weights(layer)
    spec = BLOCKS[block]
    x, ref = ref if ref is not None else reference(fx, layer, block, w)
    if hasattr(scheme, "fit_block"):
        # A whole-block implementation -- the device op, which computes gate/up, the
        # SwiGLU and down as one thing and cannot be decomposed into per-site schemes.
        x, ref = _subsample(scheme, fx, x, ref)
        out = scheme.fit_block(fx, layer, w)(x)
        got = torch.as_tensor(out, dtype=ref.dtype, device=ref.device)
    else:
        fitted = {s: scheme.fit(_calibration(fx, layer, s, w)) for s in spec.sites}
        got = spec.forward(lambda s, t: fitted[s](t), x)
    windows = fx.spec.eval_windows
    return _score(ref.reshape(windows, -1), got.reshape(windows, -1), windows, **kw)


def _subsample(scheme, fx: Fixture, x: torch.Tensor, ref: torch.Tensor):
    """Take the tokens a whole-block scheme can run, evenly from every eval window.

    Sound for an MLP because it is POINTWISE in tokens, so this is an unbiased draw
    rather than a truncation -- and taking from every window keeps the bootstrap
    resampling the unit that is actually independent. It would not be sound for
    attention."""
    if not hasattr(scheme, "subsample"):
        return x, ref
    idx = torch.as_tensor(
        scheme.subsample(fx.spec.eval_windows, x.shape[0]), device=x.device, dtype=torch.long
    )
    return x[idx], ref[idx]


def agreement(
    fx: Fixture, layer: int, block: str, a: Scheme, b: Scheme, weights: dict | None = None
) -> dict:
    """Relative difference between two implementations of one scheme, on IDENTICAL inputs.

    This is what validates an op. Scoring each against its own baseline is indirect: two
    implementations can both sit near a baseline and still disagree with each other, and
    the quantity that matters -- does the thing that ships do what the model says -- is
    the difference between them, not either one's distance from fp32.

    The MOST CONSTRAINED implementation sets the token set for both. A device compile is
    pinned to a token count, and comparing its subsample against the full evaluation split
    is not a comparison."""
    w = weights if weights is not None else fx.weights(layer)
    x, ref = reference(fx, layer, block, w)
    subs = [
        s.subsample(fx.spec.eval_windows, x.shape[0]) for s in (a, b) if hasattr(s, "subsample")
    ]
    if subs:
        idx = torch.as_tensor(min(subs, key=len), device=x.device, dtype=torch.long)
        x, ref = x[idx], ref[idx]

    out, ys = {}, {}
    for tag, scheme in (("a", a), ("b", b)):
        if hasattr(scheme, "fit_block"):
            y = torch.as_tensor(
                scheme.fit_block(fx, layer, w)(x), dtype=ref.dtype, device=ref.device
            )
        else:
            fit = {s: scheme.fit(_calibration(fx, layer, s, w)) for s in BLOCKS[block].sites}
            y = BLOCKS[block].forward(lambda s, t, f=fit: f[s](t), x)
        ys[tag] = y
        out[tag] = {"name": scheme.name, "vs_fp32": float((y - ref).norm() / ref.norm())}
    out["tokens"] = int(x.shape[0])
    out["rel_diff"] = float((ys["a"] - ys["b"]).norm() / ys["a"].norm())
    return out


def compare(
    fx: Fixture,
    layers: Sequence[int],
    target: str,
    schemes: Sequence[Scheme],
    *,
    weights: dict | None = None,
    draws: int = 2000,
    seed: int = 0,
) -> str:
    """Score every scheme on every layer, against the FIRST scheme as baseline.

    The gain column is a paired bootstrap: the same window resamples drive both schemes, so
    the interval is on their RATIO and answers "is this better" rather than leaving two
    overlapping intervals to be eyeballed."""
    run = score_block if target in BLOCKS else score_site
    rows = [
        (
            f"{'layer':>5} {'scheme':<22} {'error':>8}  {'95% CI':<18} "
            f"{'vs ' + schemes[0].name:>10}  {'95% CI':<16}"
        )
    ]
    for layer in layers:
        w = weights if weights is not None else fx.weights(layer)
        base, ref = None, reference(fx, layer, target, w)
        for scheme in schemes:
            s = run(fx, layer, target, scheme, w, ref=ref, draws=draws, seed=seed)
            gain, ci = "", ""
            if base is None:
                base = s
            else:
                idx = _resamples(len(s.sq_err), draws, seed)
                ratio = np.sqrt(
                    (base.sq_err[idx].sum(1) / base.sq_ref[idx].sum(1))
                    / (s.sq_err[idx].sum(1) / s.sq_ref[idx].sum(1))
                )
                lo, hi = np.percentile(100 * (ratio - 1), [2.5, 97.5])
                gain = f"{100 * (base.error / s.error - 1):+.1f}%"
                ci = f"[{lo:+.1f}%, {hi:+.1f}%]"
            rows.append(
                f"{layer:>5} {scheme.name:<22} {s.error:>8.4f}  "
                f"[{s.lo:.4f}, {s.hi:.4f}]  {gain:>10}  {ci:<16}"
            )
    return "\n".join(rows)
