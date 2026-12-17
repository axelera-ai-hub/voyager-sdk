#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Fused blockwise-Hadamard rotate + per-256 int16 quantize (llm.act_had_quant_rvv).

For each 256-element block b of each fp32 activation row:

    y      = H256 @ x_b                      (unnormalised Walsh-Hadamard, +-1 entries)
    s_b    = max(|y|) / qmax
    q_b    = round_ne(y / s_b)               (int16)

The rotation spreads channel outliers inside each scale block, so the per-block absmax
scale stops being hostage to a single channel; per-block variation is what the scales
are for. This pairs with the Q4_K weight path (llm.q4k_unpack_rvv) and a 256x256 int16
MVM: each 256-deep block partial gets one fused multiplier ``scales[m, b] * d[n, b]``.

HOST CONTRACT
=============
* Weights must carry the inverse rotation offline, per 256-block of K:
  ``W' = W @ H256.T / 256`` (the device transform is unnormalised, so the 1/256 lives
  here), applied BEFORE Q4_K quantisation -- rotating W also makes it quantise better.
  A randomised-sign variant (H @ D, D = diag(+-1)) folds D into W' the same way; on
  device it would be one extra sign-flip op, not currently emitted.
* K must be a multiple of 256. The per-row scales output has K/256 valid lanes, padded
  to one float32x64 block (K <= 16384 supported by the single-register scale
  accumulator; validate() enforces it).
* ``qmax`` = 32767 uses full int16; ``qmax = 2047`` (recommended) keeps a 256-deep
  int16 x int16 dot product exactly representable in int32 (2047 * 945 * 256 < 2^30)
  and is still ~lossless after rotation.

Decode-shaped: rows are processed independently and the whole row stays register
resident; the kernel is VSLD-bound at ~2 slides x row-bytes per butterfly stage
(~3.5 us for a 2048-wide row). A batched (lane = token) formulation is the known
follow-up if prefill-scale throughput is ever needed.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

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

from ._rvv import kernel_source

_INTRINSIC_NAME = "rvv_act_had_quant"
_BLOCK = 256

intrinsic_registry.set(
    name=_INTRINSIC_NAME,
    arguments=[
        FunctionArgument(name="x", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="q", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="scales", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="qmax", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="sc_stride", type=FunctionArgumentType.UINT64),
    ],
    implementation=kernel_source("act_had_quant_rvv"),
)


def reference(x: np.ndarray, qmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Numpy mirror, bit-exact: same stage order, fp32 throughout, RNE rounding."""
    rows, k = x.shape
    y = x.astype(np.float32).reshape(rows, k // _BLOCK, _BLOCK).copy()
    d = 1
    while d < _BLOCK:
        lo = y.reshape(rows, k // _BLOCK, _BLOCK // (2 * d), 2, d)
        a, b = lo[..., 0, :].copy(), lo[..., 1, :].copy()
        lo[..., 0, :] = a + b
        lo[..., 1, :] = a - b
        d *= 2
    amax = np.maximum(np.abs(y).max(axis=-1), np.float32(1e-30)).astype(np.float32)
    r = (np.float32(qmax) / amax).astype(np.float32)
    q = np.rint((y * r[..., None]).astype(np.float32)).astype(np.int64)
    q = np.clip(q, -32768, 32767).astype(np.int16)
    return q.reshape(rows, k), (amax / np.float32(qmax)).astype(np.float32)


class ActHadQuantRvv(ScriptOp):
    """Blockwise H256 rotate + per-256 absmax int16 quantize. See module docstring."""

    x = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, kblocks) float32x64.")
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(rows, kblocks) int16 carried as (rows, 2*kblocks) int8x64.",
    )
    scales = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(rows, 1) float32x64; first K/256 lanes valid per row.",
    )
    qmax = Arg(int, default=2047, kw=True, description="Quantization ceiling; see docstring.")
    reps = Arg(int, default=1, kw=True, description="Profiling aid (reps-delta timing).")
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def _dims(self) -> tuple[int, int]:
        rows, kblocks = (int(s) for s in self.x.shape)
        return rows, kblocks * PWORD

    def validate(self) -> None:
        if len(self.x.shape) != 2 or self.x.dtype != "float32x64":
            raise ValueError(f"x must be (rows, kblocks) float32x64, got {self.x.dtype}")
        rows, k = self._dims()
        if k % _BLOCK:
            raise ValueError(f"K={k} must be a multiple of {_BLOCK}")
        if k // _BLOCK > 128:
            raise ValueError(f"K={k} exceeds the single-register scale accumulator (K<=32768)")
        if not 1 <= int(self.qmax) <= 32767:
            raise ValueError(f"qmax={self.qmax} out of range")
        if 2 * k >= 32768:
            raise ValueError(f"K={k} overflows the int16 lane field; split rows")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        rows, kblocks = (int(s) for s in self.x.shape)
        return {
            "output": BufferInfo(shape=(rows, 2 * kblocks), dtype="int8x64", scope=self.x.scope()),
            "scales": BufferInfo(shape=(rows, 1), dtype="float32x64", scope=self.x.scope()),
        }

    def implementation(self) -> None:
        rows, k = self._dims()
        x_s = A.unpack(self.x, (rows, k))
        q_s = A.unpack(self.output, (rows, 2 * k))
        sc_s = A.unpack(self.scales, (rows, PWORD))
        l1_x = A.alloc_buffer((rows, k), "float32", scope=A.L1)
        l1_q = A.alloc_buffer((rows, 2 * k), "int8", scope=A.L1)
        l1_sc = A.alloc_buffer((rows, PWORD), "float32", scope=A.L1)

        axol.atomic.copy(x_s, output=l1_x)
        for _ in range(int(self.reps)):
            with A.Invoke(core=self.core):
                A.extern(_INTRINSIC_NAME, l1_x, l1_q, l1_sc, int(self.qmax), PWORD)
        axol.atomic.copy(l1_q, output=q_s)
        axol.atomic.copy(l1_sc, output=sc_s)

    def emulate(self) -> None:  # type: ignore[override]
        rows, k = self._dims()
        x = np.asarray(self.x).reshape(rows, k).astype(np.float32)
        q, sc = reference(x, int(self.qmax))
        np.copyto(np.asarray(self.output).reshape(rows, -1).view(np.int16)[:, :k], q)
        out_sc = np.asarray(self.scales).reshape(rows, PWORD).view(np.float32)
        out_sc[:, : k // _BLOCK] = sc


act_had_quant_rvv = register_op(
    ActHadQuantRvv, "llm.act_had_quant_rvv", generation=HardwareGeneration.EUROPA, atomic=False
)
