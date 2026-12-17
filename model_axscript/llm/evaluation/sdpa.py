#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""SDPA quantization schemes, as ``sublayer`` operator schemes.

Two exist in the tree and they fail differently, which is the whole reason to score them
per context band rather than per layer:

* ``QuantSDPA`` -- what ships. Q and K per-tensor with zero pinned, an optional
  per-head-dim QK-smoothing factor that cancels in Q.K^T, the softmax numerator
  fake-quantized per-tensor, and V per-tensor. Its error is dominated by the per-tensor
  Q/K quantization, which does not care how much context a query sees, so its curve is
  nearly FLAT in context.
* ``AxQSDPA`` -- the AxQ8 convention on all four tensors: rotated, per-row. Rotation
  removes the Q/K floor, which leaves the per-tensor softmax numerator as the binding
  constraint -- and THAT degrades with context, because P's scale is pinned near 1.0 (every
  row's max weight is ~0.99 whatever the position) while the number of weights below
  1/254 grows. Measured: 0.15% of softmax mass lost at ctx 16, 20% by ctx 512.

So the two curves CROSS, and which scheme is better is a question about context length
rather than a fact about the schemes.
"""

from __future__ import annotations

import dataclasses

import torch

from ..axq import AxQSDPA
from ..modules import QuantSDPA
from ..ops.axq_sdpa import choose_tiles
from ..quant import QuantMode, set_quant_mode, smooth_qk
from .sublayer import DEVICE, _causal_mask

PWORD = 64


@dataclasses.dataclass(frozen=True)
class SDPAScheme:
    """One of the two quantizers, calibrated on the fixture's calibration split."""

    kind: str = "quant"
    bits: int = 8
    #: QK-smoothing strength, or None to leave it off. Only ``quant`` supports it:
    #: ``AxQSDPA`` replaces the parent's four quantize hooks and records no Q/K channel
    #: statistics, so ``smooth_qk`` has nothing to build a factor from.
    qk_alpha: float | None = None
    #: AxQ format for the ``axq`` kind; the attention interior is int8 throughout.
    fmt: str = "AxQ8_H"

    @property
    def name(self) -> str:
        base = {"quant": "QuantSDPA", "axq": f"AxQSDPA {self.fmt}"}[self.kind]
        return base + (f" qk{self.qk_alpha:g}" if self.qk_alpha is not None else "")

    def fit(self, cal):
        q, k, v = (cal.x(t) for t in ("q", "k", "v"))
        head_dim = q.shape[-1]
        if self.kind == "axq":
            if self.qk_alpha is not None:
                raise ValueError(
                    "AxQSDPA records no Q/K channel stats, so smooth_qk "
                    "cannot build a factor; leave qk_alpha None"
                )
            m = AxQSDPA(head_dim, quantize=True, bits=self.bits)
            m._init_axq(self.fmt, head_dim)
        else:
            m = QuantSDPA(head_dim, quantize=True, bits=self.bits)
        m = m.to(DEVICE)

        # One window at a time: attention is O(ctx^2) in the score tensor, which at
        # ctx=4096 is 2 GB per window in fp32, and the observers only need to see the
        # values, not see them together.
        set_quant_mode(m, QuantMode.OBSERVE)
        with torch.no_grad():
            for w in range(q.shape[0]):
                m(q[w : w + 1], k[w : w + 1], v[w : w + 1], _causal_mask(q.shape[-2], q.device))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if self.qk_alpha is not None:
            smooth_qk(m, alpha=self.qk_alpha)
        set_quant_mode(m, QuantMode.FAKE_QUANT)

        def run(q, k, v):
            with torch.no_grad():
                return m(q, k, v, _causal_mask(q.shape[-2], q.device))

        return run


@dataclasses.dataclass(frozen=True)
class AxQKernel:
    """Host model of ``llm.axq_sdpa`` -- the ONLINE softmax the device actually runs.

    ``SDPAScheme`` above models the ONE-SHOT softmax, and is therefore 2-2.6x pessimistic
    at long context: the device quantizes P per KV TILE against that tile's running max,
    which is finer than a single per-tensor scale, so fewer small weights round to zero.
    Scoring the one-shot form measures a quantizer nobody runs. This mirrors the kernel
    instead, tile for tile, and takes its tiling from the same ``choose_tiles`` the op
    does -- the result depends on the tiling, so guessing it scores a different
    computation than the one being validated.

    The three flags are the kernel's improvements, kept switchable HERE (they are not
    switchable in the op) so the suite can attribute the error rather than only total it.
    All default on, matching what ships.
    """

    #: Sum l from the ROUNDED P the matmul multiplies, not the raw one.
    quantized_denominator: bool = True
    #: Quantize P against each tile's own row max; rescale by exp(tile_max - m_new).
    per_tile_p_scale: bool = True
    #: One V scale per head-dim channel (the axis P@V does NOT reduce over).
    v_per_channel: bool = True
    #: RESTORE the dropped mass instead of choosing which error to keep. The two
    #: denominators leave f*|b| (raw) or f*|a-b| (quantized), where b is the
    #: dropped-key weighted mean V; neither recovers the dropped contribution. The
    #: dropped mass L_drop = L_tot - L_surv is knowable from both rowsums, and b is
    #: approximately the plain column mean of V (the dropped keys are the large
    #: majority and all carry tiny near-uniform weights), so adding L_drop * vbar
    #: back into the numerator leaves only f*|b - vbar|. Supersedes
    #: quantized_denominator when set.
    restore_dropped: bool = True
    #: NOTE quantized_denominator is now dead in the op -- restoration replaced the
    #: denominator CHOICE entirely. It stays here only to reproduce the old behaviour for
    #: ablation.
    #: 'tile' = each KV tile's own column mean (needs a per-tile operand indexed in
    #: the KV loop); 'context' = ONE global column mean of V, shaped exactly like
    #: output_dq and far cheaper to plumb. If they score the same, take 'context'.
    #: The op ships 'context' -- ONE value_column_mean per KV head, a calibrated constant --
    #: so that is the default here, per "all default on, matching what ships" above. 'tile' is
    #: device-measured at +79.3% on L11 / +25.6% on L23 at 32k decode and is the right target,
    #: but it is a RUNTIME quantity needing a per-64-token column-sum slab in the KV cache; it
    #: is deferred. Scoring the wrong one against a device run is a 1.5x error on L11.
    restore_scope: str = "context"
    bits: int = 8
    #: 0 -> ask choose_tiles, exactly as the op does.
    kv_tile_blocks: int = 0
    #: DIAGNOSTIC: tensors left in fp32 -- any of 'q', 'k', 'p', 'v'. Attribution
    #: only: give each quantizer exact values in turn and the residual says which one
    #: binds. It lives on the real scheme rather than in a parallel harness on
    #: purpose -- two tiled loops that drifted apart would make every attribution
    #: suspect.
    exact: tuple[str, ...] = ()
    #: Quantize V about its per-channel MEAN instead of about zero, adding the DC back in
    #: float: V_hat = quant(V - mu) + mu, so the grid spends its range on the spread rather
    #: than on an offset carrying no information. Symmetric quantization only wastes range
    #: where |mu| is large NEXT TO the spread -- DC energy fraction is not the same thing,
    #: since absmax is usually set by outliers (measured absmax ratio 1.01-1.03 on most
    #: layers, but 1.45 on the 92%-DC layer 23).
    v_centred: bool = False
    #: Where the centring mean comes from. 'calib' is the only DEPLOYABLE choice: V is
    #: quantized once as it is written to a growing KV cache, so the mean has to be known
    #: up front. 'eval' uses the actual context and exists only to bound what calibration
    #: gives up.
    v_centre_from: str = "calib"
    #: Hadamard-rotate P along the KEY axis and counter-rotate V the same way. P@V reduces
    #: over keys, so (P R)(R^T V) = P V exactly. P is the most rotation-friendly tensor in
    #: the kernel: exp(s - tile_max) is maximally spiky -- one entry at exactly 1.0 and a
    #: long tail below half an LSB -- and a Hadamard flattens exactly that, so the tail
    #: stops rounding to zero. It also makes P SIGNED, so the negative half of int8 gets
    #: used without a zero point -- which the 255-level grid now also does, by storing
    #: q-128 and correcting with 128*colsum(V).
    #: The cost is that V must be counter-rotated ALONG THE KEY AXIS, i.e. mixing tokens,
    #: which a KV cache cannot do until a tile is complete.
    rotate_p: bool = False
    #: CONTROL for rotate_p: take the identity instead of the Hadamard, keeping the per-tile
    #: V centring and per-tile V scale that the rotate_p path also introduces. The
    #: difference between the two isolates the ROTATION from the V handling riding with it.
    p_rot_control: bool = False
    #: ABLATION levers, none of them in the op today.
    #: Hadamard along head_dim on Q and K. Exact: (QR)(KR)^T = QK^T, since head_dim
    #: IS the reduction axis, so it needs no un-rotation anywhere.
    rotate_qk: bool = False
    #: Hadamard along head_dim on V. Also exact -- (P@VR)R^T = P@V -- and foldable
    #: into W_v/W_o offline, so free at runtime.
    rotate_v: bool = False
    #: P quantization levels. The device carries 255 by storing q-128 and correcting
    #: with 128*colsum(V) from the resident tile (_flash_vsum), so this is no longer an
    #: ablation-only lever -- but the default tracks what the layer actually passes as
    #: attention_weights_quantizer_scale, which is still 127.
    p_levels: int = 127
    #: Per-ROW Q scale (one per token x head) and per-TOKEN K scale. Both factor out
    #: of Q@K^T -- head_dim is the reduction axis, so a scale on the FREE axis of
    #: either operand comes straight out: S[i,j] *= sq[i]*sk[j]. Both are also
    #: dynamic-computable (each row is complete when needed), and per-row is the
    #: standard AxQ activation convention, which this op does not use.
    q_per_row: bool = False
    #: QK-SMOOTHING strength, or None for off. A per-channel scale on K's REDUCTION
    #: axis cannot factor out of Q@K^T on its own -- but migrating it onto Q does:
    #: (q*s)(k/s)^T = q k^T exactly. That is the only way to get per-channel K.
    #: `axq.AxQSDPA` leaves this off as 'partly redundant with the rotation --
    #: untested either way', which was written when Q/K did not matter.
    qk_smooth_alpha: float | None = None
    k_per_token: bool = False
    #: DIAGNOSTIC: 'calib' (what ships) or 'eval' -- fit V's per-channel scale on the
    #: EVAL window itself, i.e. an oracle. The gap between them is what calibration
    #: transfer costs, which is not a given per layer: a peaked softmax concentrates
    #: the output on few V rows, so their errors average down far less.
    v_scale_from: str = "calib"

    @property
    def name(self) -> str:
        on = [
            n
            for n, f in (
                ("qden", self.quantized_denominator and not self.restore_dropped),
                ("restore", self.restore_dropped),
                ("ptps", self.per_tile_p_scale),
                ("vchan", self.v_per_channel),
            )
            if f
        ]
        base = "axq_sdpa[" + (",".join(on) if on else "none") + "]"
        base += f" exact:{'+'.join(self.exact)}" if self.exact else ""
        return base + ("" if self.v_scale_from == "calib" else " v:oracle")

    def fit(self, cal):
        q, k, v = (cal.x(t) for t in ("q", "k", "v"))
        levels = 2 ** (self.bits - 1) - 1
        sq = float(q.abs().max()) / levels
        sk = float(k.abs().max()) / levels

        # P = exp(x - max) peaks at EXACTLY 1.0 by construction, per tile under
        # per_tile_p_scale and in the max-holding tile otherwise, so the weights
        # quantizer's observed range is 1.0 and its scale is analytic. Observing it
        # would mean materialising the dense (ctx, ctx) score tensor for nothing.
        def v_scale(t):
            if self.v_per_channel:
                return (t.abs().amax(dim=(0, 1, 2)) / levels).clamp_min(1e-30)
            return torch.full(
                (t.shape[-1],), float(t.abs().max()) / levels, device=t.device
            ).clamp_min(1e-30)

        sv = v_scale(v)
        # PER HEAD: V's DC vector differs by head, and sharing it across heads keeps only
        # 67-84% of |mu| (see value_column_mean in the op).
        mu_cal = v.mean(dim=tuple(i for i in range(v.ndim - 1) if i != v.ndim - 3), keepdim=True)
        mu_cal = mu_cal.reshape(1, v.shape[-3], 1, v.shape[-1])

        smooth = None
        if self.qk_smooth_alpha is not None:
            # RMS on BOTH sides, not max -- see the MLP result, rms wins in every regime.
            a = self.qk_smooth_alpha
            qc = q.square().mean(dim=(0, 1, 2)).sqrt().clamp_min(1e-30)
            kc = k.square().mean(dim=(0, 1, 2)).sqrt().clamp_min(1e-30)
            smooth = (kc.pow(a) / qc.pow(1 - a)).clamp_min(1e-30)
            smooth = smooth / smooth.mean()  # keep the overall scale put
            q, k = q * smooth, k / smooth

        rot = None
        if self.rotate_qk or self.rotate_v:
            from ..axq import hadamard

            rot = hadamard(q.shape[-1]).to(q.device, q.dtype)  # orthonormal, symmetric

        def qt(x, s):
            return torch.clamp(torch.round(x / s), -levels - 1, levels) * s

        if self.rotate_qk:
            sq = float((q @ rot).abs().max()) / levels
            sk = float((k @ rot).abs().max()) / levels
        # Per-row scales are computed from the EVAL tensor at runtime, not calibrated --
        # that is the point of them, and what makes them exact for whatever arrives.
        _rowwise = self.q_per_row or self.k_per_token
        if self.rotate_v:
            vr = v @ rot
            sv = (
                v_scale(vr)
                if self.v_per_channel
                else torch.full(
                    (v.shape[-1],), float(vr.abs().max()) / levels, device=v.device
                ).clamp_min(1e-30)
            )

        def run(q, k, v):
            seq, ctx = q.shape[-2], k.shape[-2]
            hd_blocks = q.shape[-1] // PWORD
            kvtb = (
                self.kv_tile_blocks
                or choose_tiles(
                    seq, ctx, head_dim_blocks=hd_blocks, dv_blocks=v.shape[-1] // PWORD
                )[1]
            )
            tile = kvtb * PWORD
            out = torch.empty_like(q)
            with torch.no_grad():
                for w in range(q.shape[0]):  # window at a time: the score tile is large
                    qw, kw, vw = q[w : w + 1], k[w : w + 1], v[w : w + 1]
                    if smooth is not None:
                        qw, kw = qw * smooth, kw / smooth
                    if self.rotate_qk:
                        qw, kw = qw @ rot, kw @ rot
                    if self.rotate_v:
                        vw = vw @ rot
                    sq_w = (
                        (qw.abs().amax(dim=-1, keepdim=True) / levels).clamp_min(1e-30)
                        if self.q_per_row
                        else sq
                    )
                    sk_w = (
                        (kw.abs().amax(dim=-1, keepdim=True) / levels).clamp_min(1e-30)
                        if self.k_per_token
                        else sk
                    )
                    Q = qw if "q" in self.exact else qt(qw, sq_w)
                    K = kw if "k" in self.exact else qt(kw, sk_w)
                    sv_w = v_scale(vw) if self.v_scale_from == "eval" else sv
                    if self.v_centred:
                        # mu rides back in float, so only the SPREAD is quantized. Folding
                        # it into V here is exactly the device's two terms: pq @ (Vq + mu)
                        # = pq @ Vq + (sum pq) * mu, the second being a scalar-times-vector
                        # the datapath already has a slot for.
                        mu = (
                            mu_cal
                            if self.v_centre_from == "calib"
                            else vw.mean(dim=-2, keepdim=True)
                        )
                        Vq = (vw - mu) if "v" in self.exact else qt(vw - mu, v_scale(vw - mu))
                        V = Vq + mu
                    else:
                        V = vw if "v" in self.exact else qt(vw, sv_w)
                    B, H, S, D = Q.shape
                    m_run = torch.full((B, H, S, 1), float("-inf"), device=Q.device)
                    l_run = torch.zeros((B, H, S, 1), device=Q.device)
                    o_run = torch.zeros((B, H, S, D), device=Q.device)
                    # Queries are the LAST S positions of the context -- the same
                    # assumption axq_sdpa's mask synthesis makes. Identical to arange(S)
                    # for prefill (S == ctx); without the offset a DECODE row (S=1) is
                    # treated as position 0 and every key but the first is masked away.
                    pos = (ctx - S) + torch.arange(S, device=Q.device)[:, None]
                    for j in range(0, ctx, tile):
                        hi = min(j + tile, ctx)
                        s = (Q @ K[..., j:hi, :].transpose(-1, -2)) / D**0.5
                        # Causality within the window, as _exact_attention assumes.
                        s = s.masked_fill(
                            pos < torch.arange(j, hi, device=Q.device), float("-inf")
                        )
                        tmax = s.max(-1, keepdim=True).values
                        m_new = torch.maximum(m_run, tmax)
                        # A tile entirely below the diagonal has tmax = -inf, and
                        # -inf - -inf = nan, which would poison the running state. Such a
                        # tile contributes nothing, so nan -> 0 is the right reading.
                        alpha = torch.nan_to_num(torch.exp(m_run - m_new))
                        ref = tmax if self.per_tile_p_scale else m_new
                        beta = (
                            torch.nan_to_num(torch.exp(tmax - m_new))
                            if self.per_tile_p_scale
                            else 1.0
                        )
                        p = torch.exp(s - ref)
                        pl = self.p_levels
                        swl = 1.0 / pl
                        pq = (
                            p
                            if "p" in self.exact
                            else torch.clamp(torch.round(p / swl), 0, pl) * swl
                        )
                        den = pq if self.quantized_denominator else p
                        # A fully-masked row gives -inf - -inf = nan; it contributes nothing.
                        p = torch.nan_to_num(p)
                        pq = torch.nan_to_num(pq)
                        den = torch.nan_to_num(den)
                        Vj = V[..., j:hi, :]
                        if (self.rotate_p or self.p_rot_control) and (hi - j) & (hi - j - 1) == 0:
                            from ..axq import hadamard

                            Rp = (
                                torch.eye(hi - j, device=Q.device, dtype=Q.dtype)
                                if self.p_rot_control
                                else hadamard(hi - j).to(Q.device, Q.dtype)
                            )
                            # rotate P along keys; counter-rotate V (H is symmetric)
                            p_r = torch.nan_to_num(p) @ Rp
                            # V MUST be centred over the rotated block first. Along the KEY
                            # axis V's per-channel mean is a FLAT component, and a Hadamard
                            # CONCENTRATES flat vectors: R@V's first row is sqrt(n)*mu, ~45x
                            # the rest at n=2048, so V's absmax collapses onto that one spike
                            # and every other rotated row gets a 45x coarser grid. Centred,
                            # sum_j V_j = 0 and the spike is gone; the DC rides back through
                            # the mass term, since pq @ (V_c + mu) = pq @ V_c + (sum pq)*mu.
                            vj_raw = vw[..., j:hi, :]
                            mu_t = vj_raw.mean(dim=-2, keepdim=True)
                            Vj_r = Rp @ (vj_raw - mu_t)
                            # P now spans both signs, so a per-ROW symmetric scale uses the
                            # whole grid. Per-row is legal: the scale must be constant along
                            # the REDUCTION axis, and a query row is exactly that.
                            sp = (p_r.abs().amax(-1, keepdim=True) / levels).clamp_min(1e-30)
                            pq_r = (
                                p_r
                                if "p" in self.exact
                                else torch.clamp(torch.round(p_r / sp), -levels - 1, levels) * sp
                            )
                            svr = v_scale(Vj_r)
                            Vq_r = Vj_r if "v" in self.exact else qt(Vj_r, svr)
                            contrib = pq_r @ Vq_r
                            # un-rotate to recover the P the numerator effectively used, so
                            # the dropped-mass accounting below stays in P units
                            pq = torch.nan_to_num(pq_r @ Rp)
                            contrib = contrib + pq.sum(-1, keepdim=True) * mu_t
                            den = pq if self.quantized_denominator else p
                        else:
                            contrib = pq @ Vj
                        if self.restore_dropped:
                            # l carries the TOTAL mass, and the numerator gets the dropped
                            # contribution back, estimated as L_drop * (column mean of V).
                            den = p
                            l_drop = (
                                p.sum(-1, keepdim=True) - pq.sum(-1, keepdim=True)
                            ).clamp_min(0)
                            vbar = (
                                V.mean(dim=-2, keepdim=True)
                                if self.restore_scope == "context"
                                else Vj.mean(dim=-2, keepdim=True)
                            )
                            contrib = contrib + l_drop * vbar
                        l_run = alpha * l_run + beta * den.sum(-1, keepdim=True)
                        o_run = alpha * o_run + beta * contrib
                        m_run = m_new
                    o_run = o_run / l_run.clamp_min(1e-30)
                    # V was rotated along head_dim, so the output is too: (P@VR) R^T = P@V.
                    # On device this folds into o_proj; here just undo it.
                    out[w : w + 1] = o_run @ rot if self.rotate_v else o_run
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            return out

        return run
