#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Everything between the fused QKV projection and the attention op (llm.axq_attn_prep_rvv).

    qkv --> q int8 + per-row scale     (QK-norm, partial RoPE, H256, per-row int8)
            k int8 + per-token scale   (the same, plus the scale fold axq_sdpa expects)
            v int8                     (per-CHANNEL calibrated scale, no rotation)

WHAT IT REPLACES
================
Written out of the ops it fuses, this stretch of the attention block is ~30 graph nodes --
4 copies, 3 transposes, 2 ``rms_norm_kahan``, 2 partial-RoPE expansions (concat, copy,
swizzle, rope, swizzle, concat, each), 2 ``act_had_quant_i8_rvv``, a 3-op affine for v and a
multiply -- and over half of them only move bytes between one L1 round trip and the next. It
also retires four operands that existed only to feed them: the two fitted ``inv_sqrt`` LUT
tables, the eps constant, the K-scale constant, and the pair of design-P swizzle matrices.

The output gate is deliberately NOT here. It is the widest thing this op could emit
(``seq * num_q * head_dim`` floats, 1 MB at chunk 128 on the 2B and 3 MB on the 27B), and
staging it in L1 would cost more chunk length than the sigmoid costs anywhere else; it stays
a DPU slice and ``pointwise_lut``.

Two things get strictly BETTER, not just cheaper:

* **The inverse square root stops being a fitted LUT.** ``rms_norm_kahan`` approximates it
  with a chained piecewise table whose range has to be calibrated per site;
  ``ax_rsqrt_fast`` is a 7-bit estimate plus two Newton steps, exact to fp32.
* **rotary_dim stops being pinned to 64.** ``_partial_rope_weights`` refuses anything else
  because the DPU rope op pairs WHOLE BLOCKS and the swizzle is what fakes a half-rotation
  inside one. Pairing lane j with j+half is native on RVV.

WHAT IT COSTS, MEASURED
=======================
Device, 1 core, 8/2 heads at head_dim 256, this stretch alone against the ops it replaces:

    seq            1        128
    unfused    209.1     2064.8 us
    fused       49.5     2204.8 us
    ratio       0.24       1.07

**4.2x faster at decode, 6.8% slower at a 128-token prefill chunk.** Both follow from the
same thing. At seq 1 there is almost no work and ~30 op launches dominate, so collapsing them
to one is nearly the whole cost. At seq 128 the work is real, and the norm, the RoPE and V's
affine were running on the DPU -- separate hardware, in parallel -- whereas here they queue
behind the butterfly on the single RVV core.

It ships as the only path rather than being selected per phase: decode is the latency-critical
direction and 160 us a layer there is worth 140 us at a prefill chunk, against carrying two
versions of the stretch. Closing the prefill gap did not need a second path either: the kernel
now takes q/k rows four at a time, one per 256-lane block of the butterfly's 1024-lane chunk,
since a single 256-wide row is latency-bound. On one core of the 27B's layer (opbench, cycles
at 1.2 GHz) that is 975k -> 395k for a 128-token band of 4 query heads and 781k -> 320k for
3 kv heads, and 16.2k -> 7.5k / 15.8k -> 7.5k at decode; the table above predates it.

ONE INVOKE, AND WHY THAT IS NOT NEGOTIABLE
==========================================
Inputs and outputs are staged in L1 around the kernel.
That is a correctness requirement before it is an L1 one. ``A.extern`` is a bare void call
and ``FunctionArgument`` carries no direction, so **the graph sees no reads or writes for an
extern at all** -- the same fact that makes an extern's DDR write a silent no-op. With a
single invoke the surrounding copies keep program order anyway. With several, nothing orders
them against each other: a token-tiled version of this op (a Python loop of invokes over
shared L1) computed exactly one tile correctly and left the rest holding whatever the
scheduler had put there, and *which* tile survived flipped with an unrelated change to the
L1 allocation. Debugging that cost more than the tiling was worth.

A proper ``A.tiles`` loop over GQA GROUPS does not escape this either, and it fails QUIETLY,
which is worse. Tried, measured and reverted: on Qwen3.5-9B, whole-model device perplexity
was 6.63 with one tile against 9.15 with four AT THE SAME CHUNK LENGTH (and 9.09 at chunk
128, which needs two) -- the model still generates fluent text, so nothing looks broken
until you score it. The op passes a standalone device check against ``emulate`` in every
one of those configurations, cores=8 and buffer promotion included: with nothing else
competing for L1 there is nothing for the stage to alias with. In the real layer there is.
The stage is sized to ONE tile and rewritten per iteration, so the graph sees write -> (an
extern that declares nothing) -> write, and a promoting allocator is free to treat the
first write as dead. ``axq_mlp._weights_to_imc`` runs an extern inside ``A.tiles`` safely
because its L1 buffers are allocated at FULL width and each tile writes a disjoint slice --
no region is ever rewritten, which is exactly what makes it not an L1 saving.

So the chunk length stays bounded by what ONE invoke can stage: about 512 tokens at 8 query
heads and 64 at 16 (Qwen3.5-9B), which is what that model ships. Buying chunk 128 back means
shrinking the stage rather than splitting it -- ``l1_qs`` is the fat target, 512 KiB holding
one scalar per (head, token) broadcast across the PWORD because every consumer is a DPU
elementwise op -- or making an extern's reads and writes visible to the graph.

Reading the input from DDR also removes the largest staging buffer, so the chunk length this
op supports is bounded only by its OUTPUTS -- roughly 512 tokens on the 2B and 128 on the 27B,
against the 128/64 that ``act_had_quant_i8_rvv``'s untiled L1 staging allows today.

The outputs are HEAD-MAJOR ``(heads, seq, ...)``, which is what the three consumers want --
``axq_sdpa``'s query, ``update_kv_cache``'s k/v, ``axq_kscale_update_rvv``'s slab -- so the
three transposes the DPU path needed are gone rather than moved. Only the gate is
token-major, because its consumer is the elementwise multiply after attention.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

import math
import struct

from axelera.compiler.alto import script as A
import axelera.compiler.alto.axol as axol
from axelera.compiler.alto.axol import intrinsic_registry
from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgument, FunctionArgumentType
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
import numpy as np
from tvm import tir

from ._rvv import kernel_source, shard_bands
from .act_had_quant_i8_rvv import _BLOCK
from .act_had_quant_i8_rvv import reference as _had_quant_reference

_INTRINSIC_NAME = "rvv_axq_attn_prep"
_DL = FunctionArgumentType.DLTENSOR
_U64 = FunctionArgumentType.UINT64

intrinsic_registry.set(
    name=_INTRINSIC_NAME,
    arguments=[
        *(
            FunctionArgument(name=n, type=_DL)
            for n in (
                "qkv",
                "qg",
                "kg",
                "cs",
                "sn",
                "vrs",
                "vmu",
                "qo",
                "qs",
                "ko",
                "ks",
                "vo",
                "tmp",
            )
        ),
        *(
            FunctionArgument(name=n, type=_U64)
            for n in ("num_q", "num_kv", "rot", "qmax", "eps", "kfold")
        ),
    ],
    implementation=kernel_source("axq_attn_prep_rvv", "_had_quant_common"),
)


def _f32_bits(x: float) -> int:
    """A float as the uint64 bit pattern the extern's scalar arguments carry."""
    return int(struct.unpack("<I", struct.pack("<f", float(x)))[0])


class AxQAttnPrepRvv(ScriptOp):
    """QK-norm + RoPE + rotate + quantize for q/k, per-channel quantize for v, gate sigmoid."""

    qkv = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(seq, qkv_blocks) float32x64, the fused projection, laid out "
        "[query heads][gate heads][k heads][v heads]. pack_axq_attention "
        "de-interleaves the query and gate that q_proj stores per head, which "
        "is a pure channel permutation, so both are contiguous here.",
    )
    q_gamma = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(1, head_blocks) float32x64 q_norm affine weight.",
    )
    k_gamma = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(1, head_blocks) float32x64 k_norm affine weight.",
    )
    cos = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(seq, rot_blocks) float32x64 RoPE cosines for this chunk's "
        "ABSOLUTE positions, each angle duplicated into lanes [0,half) "
        "and [half,rot) -- the layout _rope_tables already emits.",
    )
    sin = Arg(MetisTypes[tir.Buffer, "..."], description="(seq, rot_blocks) RoPE sines.")
    v_rscale = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(1, head_blocks) float32x64 RECIPROCAL per-channel V quant scale. "
        "Per-channel and not rotated because P@V reduces over the SEQUENCE, so "
        "head_dim is V's free axis -- the mirror of K, whose free axis is the "
        "token. Calibrated offline, so the kernel clamps.",
    )
    v_mean = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(num_kv, head_blocks) float32x64 per-head per-channel V mean, "
        "subtracted before quantizing. A change of BASIS, not an estimate: the "
        "read side reconstructs P@V = P@(Vq*sv) + (sum p)*mu, exact for ANY mu, "
        "so a poor one costs grid efficiency and never correctness -- which is "
        "what makes it safe to fix before the first token, as a write-once cache "
        "requires. Zeros reproduce the uncentred behaviour exactly.",
    )
    num_q = Arg(int, kw=True, description="Query heads.")
    num_kv = Arg(int, kw=True, description="Key/value heads.")
    scale = Arg(
        float,
        default=1.0,
        kw=True,
        description="The qk dot-product scale. Folded into the emitted key scale "
        "with log2(e) and the unnormalised Hadamard's 1/256, so "
        "axq_sdpa's score datapath needs no further multiply.",
    )
    eps = Arg(float, default=1e-6, kw=True, description="Added to mean(x^2) in QK-norm.")
    qmax = Arg(int, default=127, kw=True, description="Quantization ceiling.")
    query = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(num_q, seq, head_blocks) int8x64.",
    )
    query_scale = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(num_q, seq, 1) float32x64, broadcast across the PWORD.",
    )
    key = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(num_kv, seq, head_blocks) int8x64.",
    )
    key_scale = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(num_kv, seq, 1) float32x64, scale folded in.",
    )
    value = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(num_kv, seq, head_blocks) int8x64.",
    )
    core = Arg(int | None, default=None, kw=True)
    cores = Arg(
        int | tuple[int, ...] | None,
        default=None,
        kw=True,
        description="AI cores to distribute the heads across: query heads, then "
        "key/value heads, in contiguous bands (None -> one core).",
    )
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def _dims(self) -> tuple[int, int, int, int]:
        """(seq, qkv_width, head_dim, rotary_dim), all in scalars.

        Positive axis indices only, never ``[-1]``: at trace time a buffer is
        ``(rows, blocks)``, but ``emulate()`` sees the same buffer as numpy WITH the PWORD
        lane materialised as a trailing axis, so the last axis means different things in
        the two contexts and the block count is the one that does not move.
        """
        return (
            int(self.qkv.shape[0]),
            int(self.qkv.shape[1]) * PWORD,
            int(self.q_gamma.shape[1]) * PWORD,
            int(self.cos.shape[1]) * PWORD,
        )

    def validate(self) -> None:
        seq, w, hd, rot = self._dims()
        nq, nkv = int(self.num_q), int(self.num_kv)
        if self.qkv.dtype != "float32x64":
            raise ValueError(f"qkv must be float32x64, got {self.qkv.dtype}")
        if hd != _BLOCK:
            raise ValueError(
                f"head_dim={hd} must be the rotation block {_BLOCK}: one H256 "
                "per head is what makes the Q/K rotation cancel in Q@K^T, and "
                "the kernel packs four rows into one 1024-lane chunk"
            )
        if w != 2 * nq * hd + 2 * nkv * hd:
            raise ValueError(
                f"qkv width {w} does not match {nq} query heads (each carrying a gate) "
                f"plus {nkv} k and v heads at head_dim {hd}: expected "
                f"{2 * nq * hd + 2 * nkv * hd}"
            )
        if rot > hd or rot % 2:
            raise ValueError(f"rotary_dim={rot} must be even and at most head_dim={hd}")
        for name in ("cos", "sin"):
            if int(getattr(self, name).shape[0]) != seq:
                raise ValueError(f"{name} must carry one row per query position ({seq})")
        if tuple(int(s) for s in self.v_mean.shape[:2]) != (nkv, hd // PWORD):
            raise ValueError(
                f"v_mean must be ({nkv}, {hd // PWORD}), got "
                f"{tuple(int(s) for s in self.v_mean.shape[:2])}"
            )
        for name in ("q_gamma", "k_gamma", "v_rscale"):
            buf = getattr(self, name)
            if tuple(int(s) for s in buf.shape[:2]) != (1, hd // PWORD):
                raise ValueError(
                    f"{name} must be (1, {hd // PWORD}), got "
                    f"{tuple(int(s) for s in buf.shape[:2])}"
                )
        if not 1 <= int(self.qmax) <= 127:
            raise ValueError(f"qmax must be in 1..127 for int8, got {self.qmax}")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        seq, _w, hd, _rot = self._dims()
        hb, nq, nkv = hd // PWORD, int(self.num_q), int(self.num_kv)
        scope = self.qkv.scope()
        i8 = lambda h: BufferInfo(shape=(h, seq, hb), dtype="int8x64", scope=scope)
        sc = lambda h: BufferInfo(shape=(h, seq, 1), dtype="float32x64", scope=scope)
        return {
            "query": i8(nq),
            "query_scale": sc(nq),
            "key": i8(nkv),
            "key_scale": sc(nkv),
            "value": i8(nkv),
        }

    def implementation(self) -> None:
        shard_bands(self.cores, int(self.num_q) + int(self.num_kv), self.core, self._emit_heads)

    def _emit_heads(self, lo: int, hi: int, core) -> None:
        """Query heads [lo, hi) and key/value heads [lo - nq, hi - nq), on ``core``."""
        seq, w, hd, rot = self._dims()
        nq, nkv = int(self.num_q), int(self.num_kv)
        qa, qb = min(lo, nq), min(hi, nq)
        ka, kb = max(lo, nq) - nq, max(hi, nq) - nq
        cq, ck = qb - qa, kb - ka
        # A band without query (or key/value) heads still hands the kernel a buffer of one.
        l1_q = A.alloc_buffer((max(cq, 1), seq, hd), "int8", scope=A.L1)
        l1_qs = A.alloc_buffer((max(cq, 1), seq, PWORD), "float32", scope=A.L1)
        l1_k = A.alloc_buffer((max(ck, 1), seq, hd), "int8", scope=A.L1)
        l1_ks = A.alloc_buffer((max(ck, 1), seq, PWORD), "float32", scope=A.L1)
        l1_v = A.alloc_buffer((max(ck, 1), seq, hd), "int8", scope=A.L1)
        # Four rows of gamma-multiplied-and-roped fp32, which the butterfly's scratch
        # overlays from +64, then their sums of squares halved to 128. Reused by every four.
        l1_tmp = A.alloc_buffer((1, 6 * hd + 64), "float32", scope=A.L1)

        # Everything the kernel reads is staged in L1 by a bulk DMA first. Letting it read
        # the projection straight out of DDR was tried and is 7.9x SLOWER (14.4 ms against
        # 1.8 ms at chunk 128): the RVV core's vector loads stream DDR a 32 B line at a
        # time, unprefetched, and the kernel reads each row twice -- once for the
        # sum of squares, once for the gamma multiply. One wide DMA beats it comfortably.
        # This is what bounds the chunk length, since the staged projection is seq * W * 4
        # bytes; see the class docstring.
        # Only this band's q/k/v heads: q_proj's other half is the gate (axq_gate_quant_rvv).
        w_used = (cq + 2 * ck) * hd
        l1_in = A.alloc_buffer((seq, w_used), "float32", scope=A.L1)
        l1_cos = A.alloc_buffer((seq, rot), "float32", scope=A.L1)
        l1_sin = A.alloc_buffer((seq, rot), "float32", scope=A.L1)
        l1_vec = {}
        for name in ("q_gamma", "k_gamma", "v_rscale"):
            l1_vec[name] = A.alloc_buffer((1, hd), "float32", scope=A.L1)
            axol.atomic.copy(A.unpack(getattr(self, name), (1, hd)), output=l1_vec[name])
        l1_vmu = A.alloc_buffer((max(ck, 1), hd), "float32", scope=A.L1)
        qkv_s = A.unpack(self.qkv, (seq, w))
        k0, v0 = 2 * nq * hd, 2 * nq * hd + nkv * hd
        if cq:
            axol.atomic.copy(qkv_s[:, qa * hd : qb * hd], output=l1_in[:, 0 : cq * hd])
        if ck:
            axol.atomic.copy(A.unpack(self.v_mean, (nkv, hd))[ka:kb, :], output=l1_vmu)
            axol.atomic.copy(
                qkv_s[:, k0 + ka * hd : k0 + kb * hd], output=l1_in[:, cq * hd : (cq + ck) * hd]
            )
            axol.atomic.copy(
                qkv_s[:, v0 + ka * hd : v0 + kb * hd], output=l1_in[:, (cq + ck) * hd : w_used]
            )
        axol.atomic.copy(A.unpack(self.cos, (seq, rot)), output=l1_cos)
        axol.atomic.copy(A.unpack(self.sin, (seq, rot)), output=l1_sin)

        # sk also folds the Hadamard's 1/_BLOCK: Q@K^T has no weight side to absorb it.
        kfold = float(self.scale) * math.log2(math.e) / _BLOCK
        with A.Invoke(core=core):
            A.extern(
                _INTRINSIC_NAME,
                l1_in,
                l1_vec["q_gamma"],
                l1_vec["k_gamma"],
                l1_cos,
                l1_sin,
                l1_vec["v_rscale"],
                l1_vmu,
                l1_q,
                l1_qs,
                l1_k,
                l1_ks,
                l1_v,
                l1_tmp,
                cq,
                ck,
                rot,
                int(self.qmax),
                _f32_bits(self.eps),
                _f32_bits(kfold),
            )
        if cq:
            axol.atomic.copy(l1_q, output=A.unpack(self.query, (nq, seq, hd))[qa:qb, :, :])
            axol.atomic.copy(
                l1_qs, output=A.unpack(self.query_scale, (nq, seq, PWORD))[qa:qb, :, :]
            )
        if ck:
            axol.atomic.copy(l1_k, output=A.unpack(self.key, (nkv, seq, hd))[ka:kb, :, :])
            axol.atomic.copy(
                l1_ks, output=A.unpack(self.key_scale, (nkv, seq, PWORD))[ka:kb, :, :]
            )
            axol.atomic.copy(l1_v, output=A.unpack(self.value, (nkv, seq, hd))[ka:kb, :, :])

    def emulate(self) -> None:  # type: ignore[override]
        """Numpy mirror. The q/k path reuses act_had_quant's own bit-exact reference for
        the butterfly and the narrowing, so only the parts this op adds are modelled here.
        """
        seq, w, hd, rot = self._dims()
        nq, nkv = int(self.num_q), int(self.num_kv)
        qmax, half = float(int(self.qmax)), rot // 2
        qkv = np.asarray(self.qkv, np.float32).reshape(seq, w)
        cos = np.asarray(self.cos, np.float32).reshape(seq, rot)
        sin = np.asarray(self.sin, np.float32).reshape(seq, rot)
        vec = {
            n: np.asarray(getattr(self, n), np.float32).reshape(hd)
            for n in ("q_gamma", "k_gamma", "v_rscale")
        }
        out = {
            n: np.asarray(getattr(self, n))
            for n in ("query", "query_scale", "key", "key_scale", "value")
        }
        kfold = float(self.scale) * math.log2(math.e) / _BLOCK
        k_base = 2 * nq * hd

        for t in range(seq):
            row = qkv[t]
            for h in range(nq + nkv):
                is_q = h < nq
                hi = h if is_q else h - nq
                off = h * hd if is_q else k_base + hi * hd
                x = row[off : off + hd]
                y = (x * vec["q_gamma" if is_q else "k_gamma"]).astype(np.float32)
                r = y[:rot].copy()
                rh = np.concatenate([-r[half:], r[:half]])
                y[:rot] = r * cos[t] + rh * sin[t]
                codes, base = _had_quant_reference(y.reshape(1, hd), int(self.qmax))
                sx = float(base[0]) / np.sqrt(
                    np.float32((x.astype(np.float64) ** 2).mean()) + np.float32(float(self.eps))
                )
                out["query" if is_q else "key"][hi, t] = codes.reshape(hd // PWORD, PWORD)
                out["query_scale" if is_q else "key_scale"][hi, t] = sx if is_q else sx * kfold
            for h in range(nkv):
                v = row[k_base + (nkv + h) * hd : k_base + (nkv + h + 1) * hd]
                q = np.clip(
                    np.rint((v - np.asarray(self.v_mean).reshape(-1, hd)[h]) * vec["v_rscale"]),
                    -qmax - 1,
                    qmax,
                )
                out["value"][h, t] = q.astype(np.int8).reshape(hd // PWORD, PWORD)


axq_attn_prep_rvv = register_op(
    AxQAttnPrepRvv,
    "llm.axq_attn_prep_rvv",
    generation=HardwareGeneration.EUROPA,
    atomic=False,
)
