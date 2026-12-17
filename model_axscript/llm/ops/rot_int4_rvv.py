#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Rotated symmetric int4 weights: host encoder for the ``q4k_unpack_i8_rvv`` kernel.

A weight format that replaces Q4_K at the same bit budget and needs NO device code of its
own. Per 256-weight block of K the weights are rotated by a Hadamard, then quantised
symmetrically to int4 with one 4-bit scale code per 8 weights and one fp16 scale per
output channel::

    w  ~=  S[n] * (q * c)          q in -8..7 (4 bits/weight), c in 1..15 (4 bits per 8)

**4 + 4/8 = 4.5 bpw**, against Q4_K's 4.5. Measured on real Qwen3.5-9B weights against
the bf16 original: **6.7%** here, 7.37-7.40% for shipped Q4_K -- and unlike Q4_K it is
symmetric, so there is no min term, no activation-side correction, and no offset fold.

WHY THERE IS NO NEW KERNEL
==========================
``q4k_unpack_i8_rvv`` computes ``floor((q-8) * scf / 16)`` from nibbles pre-XORed with
0x88. Ship ``scf = 16*c`` and the device product is ``(q-8)*16 * 16c = (q-8)*c*256``,
whose low byte is identically zero -- so the high byte the kernel keeps is ``(q-8)*c``
EXACTLY, with no truncation and no half-LSB bias. Verified bit-exact against the kernel's
own reference. This is why the code is capped at 4 bits: ``scf`` is u8, so ``16*c <= 255``
forces ``c <= 15``.

Call the op with ``group = scale_block // 2`` (4 for the 8-weight scale block), since each
chunk carries two weights per lane. Everything else -- the N-major layout, the plane size,
the padding rules -- is the contract in ``q4k_unpack_rvv``'s docstring, unchanged.

NORMALISATION: THE PIPELINE CARRIES A FACTOR OF 16
==================================================
``rotate`` here is ORTHONORMAL (H/16 per 256-block), while ``act_had_quant_i8_rvv`` emits
the UNNORMALISED H256 on device. Each side's scale absorbs its own convention, but the
product overshoots by 16, so the combined dequant is
``y[n] = sx * S[n] / 16 * sum_k xq * wq``. Fold the 1/16 into ``S`` at pack time or into
the DPU's row scale.

WHAT THE ENCODING COSTS, AND WHY IT IS SHAPED THIS WAY
======================================================
All measured on real weights; see ``claude-scratch/OFFSET_KERNEL_HANDOVER.md``.

* **Rotation block 256, not 16.** Weights alone prefer 16 (7.45% vs 7.47%), but the SAME
  rotation must be applied to the activations, and there the block must span the
  activation scale block or an outlier is not suppressed at all: with a 100x outlier a
  16-point rotation leaves activation error at 0.615% against 0.232% for a 256-point one.
* **Scale block 8.** The dominant lever by far: 32 -> 8 takes 8.83% -> 6.71%. Block 16 is
  4.25 bpw / 7.86%, which LOSES to Q4_K; block 8 is 4.50 bpw / 6.71%, which beats it.
* **Uniform codebook.** The nibble extract is affine, so the only free codebooks are the
  uniform ones. The MSE-optimal codebook is worth 0.2 pts but needs a compare plus a
  masked add, measured at +70 cycles/chunk -- that drops the unpack below the DDR bound
  and makes it the bottleneck. Not worth it.
* **The step must be chosen MSE-optimally and THEN encoded**, not by rounding the absmax:
  the naive order costs 0.4 pts. And ``S`` is one value per channel, so it is picked by
  total error over the channel, never per sub-block.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from axelera.compiler.alto import script as A
import axelera.compiler.alto.axol as axol
from axelera.compiler.alto.axol import intrinsic_registry
from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgumentType
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
import numpy as np
from tvm import tir

from ._rvv import kernel_source
from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgument as _FA
from .q4k_unpack_i8_rvv import q4k_unpack_i8_rvv

_UNPACK = "rvv_rot_int4_unpack"
intrinsic_registry.set(
    name=_UNPACK,
    arguments=[_FA(name=n, type=FunctionArgumentType.DLTENSOR) for n in ("src", "code", "dst")]
    + [_FA(name=n, type=FunctionArgumentType.UINT64) for n in ("plane", "group")],
    implementation=kernel_source("rot_int4_unpack_rvv"),
)

_CODE_MAX = 15  # 4-bit code; scf = 16*c must fit u8
_ALPHAS = np.linspace(0.55, 1.0, 19)  # clip search for the per-sub-block step
_S_MULT = np.linspace(0.88, 1.06, 10)  # alignment search for the per-channel scale


def hadamard(n: int) -> np.ndarray:
    """Orthonormal Hadamard of order ``n``: Sylvester, or H_(q+1) (x) H_2^k via Paley."""

    def sylvester(m):
        h = np.array([[1.0]])
        while h.shape[0] < m:
            h = np.block([[h, h], [h, -h]])
        return h / np.sqrt(m)

    def paley(q):
        res = {(i * i) % q for i in range(1, q)}
        chi = np.array([0.0] + [1.0 if a in res else -1.0 for a in range(1, q)])
        s = np.zeros((q + 1, q + 1))
        s[0, 1:], s[1:, 0] = 1.0, -1.0
        for i in range(q):
            s[i + 1, 1:] = chi[(i - np.arange(q)) % q]
        return (np.eye(q + 1) + s) / np.sqrt(q + 1)

    if n & (n - 1) == 0:
        return sylvester(n)
    for q in (3, 7, 11, 19, 23, 31, 43, 47, 59, 67, 71, 79, 83):
        rest = n // (q + 1)
        if n % (q + 1) == 0 and rest & (rest - 1) == 0:
            return np.kron(paley(q), sylvester(rest))
    raise ValueError(f"no Hadamard construction wired up for order {n}")


def rotate(w: np.ndarray, block: int = 256) -> np.ndarray:
    """Rotate along the reduction axis in blocks. The activations must carry the same."""
    if w.shape[-1] % block:
        raise ValueError(f"K={w.shape[-1]} must be a multiple of the rotation block {block}")
    return (w.reshape(-1, block) @ hadamard(block).T).reshape(w.shape)


def derive_codes(w_rot: np.ndarray, scale_block: int = 8):
    """Rotated fp weights (rows, K) -> (q uint8 nibbles, code uint8 = 16*c, S float32).

    ``q`` is the quant plus 8, so it is the unsigned nibble the packer wants. ``code`` is
    what the op takes as its scale stream. ``S`` is one fp32 per output channel.
    """
    w = np.asarray(w_rot, np.float64)
    rows, k = w.shape
    if k % scale_block:
        raise ValueError(f"K={k} must be a multiple of the scale block {scale_block}")
    x = w.reshape(rows, -1, scale_block)

    amax = np.abs(x).max(2)
    step = np.empty_like(amax)
    err = np.full(amax.shape, np.inf)
    for a in _ALPHAS:
        s = np.maximum(amax * a / 7.0, 1e-30)
        e = ((np.clip(np.rint(x / s[..., None]), -8, 7) * s[..., None] - x) ** 2).sum(2)
        step = np.where(e < err, s, step)
        err = np.minimum(e, err)

    # One S per channel: pick the alignment minimising that channel's TOTAL error. The
    # code c absorbs the per-sub-block variation; S cannot vary within a channel.
    best_c = np.empty(amax.shape, np.int64)
    best_S = np.empty(rows)
    best_tot = np.full(rows, np.inf)
    for sm in _S_MULT:
        s0 = np.maximum(step.max(1) / _CODE_MAX * sm, 1e-30)
        c0 = np.rint(step / s0[:, None])
        c_try = np.empty(amax.shape, np.int64)
        e_try = np.full(amax.shape, np.inf)
        for dc in (-2, -1, 0, 1, 2):  # search achievable steps, not the rounded optimum
            c = np.clip(c0 + dc, 1, _CODE_MAX)
            st = (s0[:, None] * c)[..., None]
            e = ((np.clip(np.rint(x / st), -8, 7) * st - x) ** 2).sum(2)
            c_try = np.where(e < e_try, c.astype(np.int64), c_try)
            e_try = np.minimum(e, e_try)
        tot = e_try.sum(1)
        take = tot < best_tot
        best_c = np.where(take[:, None], c_try, best_c)
        best_S = np.where(take, s0, best_S)
        best_tot = np.minimum(tot, best_tot)

    st = (best_S[:, None] * best_c)[..., None]
    q = np.clip(np.rint(x / st), -8, 7).astype(np.int64).reshape(rows, k)
    return (q + 8).astype(np.uint8), (16 * best_c).astype(np.uint8), best_S.astype(np.float32)


def dequantize(q: np.ndarray, code: np.ndarray, s: np.ndarray, scale_block: int = 8):
    """Reference inverse: what the device plus the DPU's per-channel scale reconstruct.

    This is the ROTATED weight, i.e. it approximates ``rotate(w)``, not ``w``. Scoring it
    against the original needs either ``rotate(w)`` on the other side or an inverse
    rotation on this one; the two are equal because the Hadamard is orthonormal.
    """
    w = (np.asarray(q, np.int64) - 8) * np.repeat(
        np.asarray(code, np.int64) // 16, scale_block, axis=1
    )
    return w * np.asarray(s, np.float64)[:, None]


def pack(q: np.ndarray, code: np.ndarray, plane_bytes: int = 2048, scale_block: int = 8):
    """(channels, K) quants + (channels, K/scale_block) codes -> (packed, scale) streams.

    Builds the N-major layout of ``q4k_unpack_rvv`` directly rather than validating a
    caller-supplied permutation, since this format fixes it completely: a lane is an
    output channel, chunk k carries K positions 2k (high nibble) and 2k+1 (low), and the
    ``scale_block//2`` chunks of a group cover one scale block of K. The 0x88 XOR that
    makes the extract yield the centred quant is applied here. ``channels`` is one tile's
    worth of output channels; the caller tiles N over that.

    The unpacked result reads back as ``(K, channels)`` int8, which is what ``load_imc``
    consumes with no repack.
    """
    q = np.asarray(q, np.uint8)
    code = np.asarray(code, np.uint8)
    chan, k = q.shape
    if chan != plane_bytes:
        raise ValueError(f"expected {plane_bytes} channels per tile, got {chan}")
    if k % scale_block:
        raise ValueError(f"K={k} must be a multiple of the scale block {scale_block}")
    if code.shape != (chan, k // scale_block):
        raise ValueError(f"code must be {(chan, k // scale_block)}, got {code.shape}")
    if q.max(initial=0) > 15:
        raise ValueError("q must be 4-bit (the quant plus 8)")
    chunks = q.T.reshape(k // 2, 2, chan)
    packed = (((chunks[:, 0] << 4) | chunks[:, 1]) ^ 0x88).reshape(-1)
    return packed, code.T.reshape(-1).copy()


def rot_int4_unpack(x, code, *, scale_block: int = 8, **kwargs):
    """Unpack to int8 ``q*c``. Thin over ``q4k_unpack_i8_rvv``; fixes the group relation."""
    return q4k_unpack_i8_rvv(x, code, group=scale_block // 2, **kwargs)


def pack_codes(code: np.ndarray) -> np.ndarray:
    """(channels, ngroups) codes as 16*c -> packed nibble planes, two groups per byte.

    Halves the scale stream: 4 bits per group instead of 8, which is what takes the format
    from 5.0 to 4.5 bpw. The device recovers 16*c with a single nibble extract, so the
    x16 the multiply needs comes free.
    """
    c = (np.asarray(code, np.uint8) // 16).astype(np.uint8)
    chan, ng = c.shape
    if ng % 2:
        raise ValueError(f"need an even number of groups to pair, got {ng}")
    if c.max(initial=0) > 15:
        raise ValueError("code must be 4-bit")
    pairs = c.T.reshape(ng // 2, 2, chan)
    return ((pairs[:, 0] << 4) | pairs[:, 1]).reshape(-1)


class RotInt4Unpack(ScriptOp):
    """Packed-code rotated int4 unpack: (q-8)*c into int8. 4.5 bpw."""

    x = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, blocks) int8x64 nibbles.")
    codes = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(rows, blocks//(2*group)) int8x64 packed 4-bit codes.",
    )
    output = Arg(MetisTypes[tir.Buffer, "..."] | BufferInfo, default=None, is_output=True, kw=True)
    plane_bytes = Arg(int, default=2048, kw=True)
    group = Arg(int, default=4, kw=True)
    reps = Arg(int, default=1, kw=True)
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        pass

    def infer_outputs(self):
        rows, blocks = (int(s) for s in self.x.shape)
        return {
            "output": BufferInfo(shape=(rows, 2 * blocks), dtype="int8x64", scope=self.x.scope())
        }

    def implementation(self) -> None:
        rows, blocks = (int(s) for s in self.x.shape)
        nb = blocks * PWORD
        nc = nb // (2 * int(self.group))
        x_s = A.unpack(self.x, (rows, nb))
        c_s = A.unpack(self.codes, (rows, nc))
        o_s = A.unpack(self.output, (rows, 2 * nb))
        l1_x = A.alloc_buffer((rows, nb), "int8", scope=A.L1)
        l1_c = A.alloc_buffer((rows, nc), "int8", scope=A.L1)
        l1_o = A.alloc_buffer((rows, 2 * nb), "int8", scope=A.L1)
        axol.atomic.copy(x_s, output=l1_x)
        axol.atomic.copy(c_s, output=l1_c)
        for _ in range(int(self.reps)):
            with A.Invoke(core=self.core):
                A.extern(_UNPACK, l1_x, l1_c, l1_o, int(self.plane_bytes), int(self.group))
        axol.atomic.copy(l1_o, output=o_s)

    def emulate(self) -> None:  # type: ignore[override]
        pass


rot_int4_unpack_op = register_op(
    RotInt4Unpack, "llm.rot_int4_unpack_rvv", generation=HardwareGeneration.EUROPA, atomic=False
)


_INT5 = "rvv_int5_unpack"
intrinsic_registry.set(
    name=_INT5,
    arguments=[
        _FA(name=n, type=FunctionArgumentType.DLTENSOR) for n in ("src", "code", "msk", "dst")
    ]
    + [_FA(name=n, type=FunctionArgumentType.UINT64) for n in ("plane", "group")],
    implementation=kernel_source("int5_unpack_rvv"),
)


def derive_int5(w_rot, scale_block=4):
    """Rotated fp weights -> (nibbles, fifth-bit mask planes, packed codes, S).

    q = ql - 16*s with ql in [0,15] and s in {0,1}, so q spans [-16,15]; c is capped at 7
    because q*c must fit int8.
    """
    w = np.asarray(w_rot, np.float64)
    rows, k = w.shape
    x = w.reshape(rows, -1, scale_block)
    amax = np.abs(x).max(2)
    step, err = np.empty_like(amax), np.full(amax.shape, np.inf)
    for a in _ALPHAS:
        st = np.maximum(amax * a / 15.0, 1e-30)
        e = ((np.clip(np.rint(x / st[..., None]), -16, 15) * st[..., None] - x) ** 2).sum(2)
        step = np.where(e < err, st, step)
        err = np.minimum(e, err)
    best_c, best_S, best_tot = None, None, np.full(rows, np.inf)
    for sm in _S_MULT:
        s0 = np.maximum(step.max(1) / 7.0 * sm, 1e-30)
        c0 = np.rint(step / s0[:, None])
        ct, et = None, np.full(amax.shape, np.inf)
        for dc in (-2, -1, 0, 1, 2):
            cq = np.clip(c0 + dc, 1, 7)
            st = (s0[:, None] * cq)[..., None]
            e = ((np.clip(np.rint(x / st), -16, 15) * st - x) ** 2).sum(2)
            ct = (
                np.where(e < et, cq.astype(np.int64), ct)
                if ct is not None
                else cq.astype(np.int64)
            )
            et = np.minimum(e, et)
        tot = et.sum(1)
        take = tot < best_tot
        best_c = np.where(take[:, None], ct, best_c) if best_c is not None else ct
        best_S = np.where(take, s0, best_S) if best_S is not None else s0
        best_tot = np.minimum(tot, best_tot)
    st = (best_S[:, None] * best_c)[..., None]
    q = np.clip(np.rint(x / st), -16, 15).astype(np.int64).reshape(rows, k)
    return q, (16 * best_c).astype(np.uint8), best_S.astype(np.float32)


def pack_int5(q, code, plane_bytes=2048, scale_block=4):
    """(channels, K) int5 quants -> (nibble plane, mask planes, packed codes)."""
    q = np.asarray(q, np.int64)
    chan, k = q.shape
    ql = (q + 16) & 0x0F  # low nibble of q - (-16)
    s = ((q + 16) >> 4) ^ 1  # 1 where the fifth bit clears, i.e. q < 0
    s = (q < 0).astype(np.uint8)
    ql = (q + 16 * s).astype(np.uint8)  # q = ql - 16 s, ql in [0,15]
    ch = ql.T.reshape(k // 2, 2, chan)
    nib = ((ch[:, 0] << 4) | ch[:, 1]).astype(np.uint8).reshape(-1)
    sb = s.T.reshape(k // 2, 2, chan)  # (chunk, hi/lo, lane)
    msk = np.packbits(sb.reshape(-1, chan), axis=-1, bitorder="little").reshape(-1)
    return nib, msk, pack_codes(code)


class Int5Unpack(ScriptOp):
    """int5 quants + 3-bit-valued code + mask-plane fifth bit -> int8 q*c."""

    x = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, blocks) int8x64 nibbles.")
    codes = Arg(MetisTypes[tir.Buffer, "..."], description="packed 4-bit codes.")
    msk = Arg(MetisTypes[tir.Buffer, "..."], description="fifth-bit mask planes.")
    output = Arg(MetisTypes[tir.Buffer, "..."] | BufferInfo, default=None, is_output=True, kw=True)
    plane_bytes = Arg(int, default=2048, kw=True)
    group = Arg(int, default=2, kw=True)
    reps = Arg(int, default=1, kw=True)
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        pass

    def infer_outputs(self):
        rows, blocks = (int(s) for s in self.x.shape)
        return {
            "output": BufferInfo(shape=(rows, 2 * blocks), dtype="int8x64", scope=self.x.scope())
        }

    def implementation(self) -> None:
        rows, blocks = (int(s) for s in self.x.shape)
        nb = blocks * PWORD
        # keep every unpacked extent under TVM's int16 Ramp lane field (32768)
        cr, cc = (int(v) for v in self.codes.shape)
        mr, mc = (int(v) for v in self.msk.shape)
        x_s = A.unpack(self.x, (rows, nb))
        c_s = A.unpack(self.codes, (cr, cc * PWORD))
        m_s = A.unpack(self.msk, (mr, mc * PWORD))
        o_s = A.unpack(self.output, (rows, 2 * nb))
        l1_x = A.alloc_buffer((rows, nb), "int8", scope=A.L1)
        l1_c = A.alloc_buffer((cr, cc * PWORD), "int8", scope=A.L1)
        l1_m = A.alloc_buffer((mr, mc * PWORD), "int8", scope=A.L1)
        l1_o = A.alloc_buffer((rows, 2 * nb), "int8", scope=A.L1)
        axol.atomic.copy(x_s, output=l1_x)
        axol.atomic.copy(c_s, output=l1_c)
        axol.atomic.copy(m_s, output=l1_m)
        for _ in range(int(self.reps)):
            with A.Invoke(core=self.core):
                A.extern(_INT5, l1_x, l1_c, l1_m, l1_o, int(self.plane_bytes), int(self.group))
        axol.atomic.copy(l1_o, output=o_s)

    def emulate(self) -> None:  # type: ignore[override]
        pass


int5_unpack_op = register_op(
    Int5Unpack, "llm.int5_unpack_rvv", generation=HardwareGeneration.EUROPA, atomic=False
)
