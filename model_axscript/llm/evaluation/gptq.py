#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""GPTQ for the AxQ formats: same format, same bits, better integer choices.

GPTQ (arXiv:2210.17323) quantizes a weight one input channel at a time and pushes each
column's rounding residual into the columns it has not reached yet, weighted by the inverse
Hessian of the calibration activations. When that Hessian is diagonal the weights are zero
and the whole thing collapses to round-to-nearest, so it buys exactly as much as the
activation covariance is non-diagonal.

THE SCALES ARE FIXED BEFORE THE SWEEP
=====================================
Derived by the ordinary RTN path; GPTQ only chooses integers on that grid. This is the
standard treatment for group quantization and it is forced here anyway: AxQ4's per-output-
channel ``S`` is a row absmax and its code is an 8-block absmax, so both depend on columns
GPTQ has not decided yet. The output is therefore bit-compatible with the shipped format --
same ``(q, code, S)`` streams, different ``q``.

THE HESSIAN MUST BE IN THE WEIGHT'S BASIS
=========================================
``prepare_hessian`` is not optional bookkeeping. Fixtures record ``X^T X`` as the
activations arrive, but the weight GPTQ sees has been smoothed (``x / s`` folded the other
way) and rotated (``_H``), so the covariance has to follow it through both:

    H' = R (D H D) R,    D = diag(1 / s)

Feeding the raw H instead does not fail loudly -- it INVERTS the result. Calibration error
improves while held-out error degrades by the same margin, which reads exactly like
overfitting and cost a day of chasing a sampling explanation that did not exist.
"""

from __future__ import annotations

import dataclasses
import logging

import torch

from .. import axq

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class GPTQConfig:
    """Everything that changes GPTQ's answer, and nothing that does not."""

    #: Columns per panel. Only the residual-propagation blocking; the answer is
    #: insensitive to it, the cost is not.
    blocksize: int = 128
    #: Ridge added to the Hessian diagonal, as a fraction of its mean. The paper's 1%.
    damp: float = 0.01

    @property
    def key(self) -> str:
        return f"b{self.blocksize}d{self.damp:g}"


def scale_grid(w_rot: torch.Tensor, tier: axq.AxQTier) -> torch.Tensor:
    """Per-ELEMENT reconstruction scale of the RTN encoding, so that ``q * scale`` is
    exactly ``dequantize_rows(q, code, S)``. Shape matches ``w_rot``."""
    _, code, s = axq.encode_rows(w_rot, tier)
    scale = s[:, None].expand_as(w_rot)
    if code.numel():
        sb = w_rot.shape[1] // code.shape[1]
        scale = scale * (code.float() / 16.0).repeat_interleave(sb, dim=1)
    return scale.clamp_min(axq._TINY).contiguous()


def prepare_hessian(h: torch.Tensor, smooth: torch.Tensor | None, block: int) -> torch.Tensor:
    """Move ``X^T X`` from the basis it was captured in into the weight's. See the module
    docstring -- getting this wrong inverts the result rather than degrading it."""
    if smooth is not None:
        h = h / smooth[:, None] / smooth[None, :]
    if block:
        # R is symmetric and orthonormal, so R H R is two passes of the same rotation.
        h = axq.rotate(axq.rotate(h, block).T, block)
    return h


def hessian_inverse(h: torch.Tensor, cfg: GPTQConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """The factor the sweep propagates residuals through, and the dead-column mask.

    Depends on nothing but ``h``, so a caller quantizing a weight in row bands hoists it
    above the band loop: three KxK factorisations per band was 12 minutes of the 30 a 9B
    model's solves cost, and 121 of the lm_head's 122 were the same matrix.
    ``cholesky_inverse`` rather than ``inv`` -- better conditioned, and the workspace
    matters once K reaches 25600.
    """
    h = h.float().clone()
    diag = torch.diagonal(h)
    dead = diag == 0
    diag[dead] = 1.0
    mean = diag.mean()
    # Escalate the ridge while H is not PD (rank deficient when K > calibration tokens).
    damp, added = cfg.damp, 0.0
    while True:
        diag += (damp - added) * mean
        added = damp
        lower, info = torch.linalg.cholesky_ex(h)
        if not info:
            u, info = torch.linalg.cholesky_ex(torch.cholesky_inverse(lower), upper=True)
        if not info:
            if damp != cfg.damp:
                logger.warning(
                    "GPTQ: K=%d Hessian needed damp %g (configured %g) to " "factorise",
                    h.shape[0],
                    damp,
                    cfg.damp,
                )
            return u, dead
        if not 0 < damp < 10.0:  # a zero ridge never escalates
            raise torch.linalg.LinAlgError(
                f"GPTQ: K={h.shape[0]} Hessian not positive definite even at damp {damp:g}"
            )
        damp *= 10.0


def solve(
    w: torch.Tensor,
    h: torch.Tensor,
    scale: torch.Tensor,
    qlo: int,
    qhi: int,
    cfg: GPTQConfig,
    prepared: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """The GPTQ sweep. Returns the integer grid choices, shaped like ``w``.

    fp32 throughout, which is the reference implementation's precision: the two hot spots
    are a KxK factorisation and the panel matmuls, and consumer cards throttle fp64 hard
    enough that a float64 port would cost 30x for nothing.

    ``prepared`` is ``hessian_inverse(h, cfg)`` from a caller that shares one factorisation
    across several sweeps; ``h`` is then unused.
    """
    w = w.float().clone()
    k = w.shape[1]

    hinv, dead = prepared if prepared is not None else hessian_inverse(h, cfg)
    w[:, dead] = 0.0
    q = torch.zeros_like(w)
    for b0 in range(0, k, cfg.blocksize):
        b1 = min(b0 + cfg.blocksize, k)
        panel = w[:, b0:b1].clone()
        err = torch.zeros_like(panel)
        hb = hinv[b0:b1, b0:b1]
        for j in range(b1 - b0):
            s = scale[:, b0 + j]
            qj = torch.clamp(torch.round(panel[:, j] / s), qlo, qhi)
            q[:, b0 + j] = qj
            e = (panel[:, j] - qj * s) / hb[j, j]
            panel[:, j + 1 :] -= e[:, None] * hb[j, j + 1 :][None, :]
            err[:, j] = e
        w[:, b1:] -= err @ hinv[b0:b1, b1:]
    return q


def quantize_rotated(
    w_rot: torch.Tensor, h: torch.Tensor, fmt: axq.AxQFormat, cfg: GPTQConfig
) -> torch.Tensor:
    """Quantize-dequantize an ALREADY smoothed and rotated weight, given a Hessian already
    moved into that same basis by ``prepare_hessian``.

    Mirrors what ``axq.fake_quantize_`` leaves behind, so the two are drop-in alternatives
    for each other in a scheme's weight step."""
    tier = fmt.quantiser
    scale = scale_grid(w_rot, tier)
    return solve(w_rot, h, scale, tier.qlo, tier.qhi, cfg) * scale
