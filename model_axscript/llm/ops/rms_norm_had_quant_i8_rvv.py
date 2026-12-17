#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Fused RMSNorm + blockwise-Hadamard rotate + per-ROW int8 quantize
(llm.rms_norm_had_quant_i8_rvv).

``act_had_quant_i8_rvv`` with an RMSNorm over K folded into it, so an unnormalised hidden
state becomes an AxQ8 activation in one op::

    y     = weight * x * rsqrt(mean(x^2) + eps)   RMSNorm over the last axis
    Y     = H256(y_block)                         unnormalised Walsh-Hadamard
    sx    = max|Y| / qmax                         one fp32 per row
    q     = round_ne(Y / sx)                      int8

THE NORMALISATION NEVER TOUCHES THE DATA
========================================
``1/rms`` is a per-ROW scalar and the Hadamard is linear, so
``H256(x*w/rms) = H256(x*w)/rms``, and the quantizer divides by ``max|.|`` over that same
row. The ``1/rms`` therefore cancels out of the int8 codes exactly and survives only in
the emitted scale::

    q  = round(H256(x*w) * qmax / max|H256(x*w)|)     <- independent of rms
    sx = max|H256(x*w)| / (qmax * sqrt(mean(x^2) + eps))

The codes are bit-identical to normalising first -- verified on device for K in
{256..4096} x rows {1,4,8} x input scales {1e-3, 1, 1e3} with a 500x outlier channel --
and ``scales`` agrees with the numpy reference to ~1e-7 (the device sums x^2 in
vector-lane order, so its rms differs in the last fp32 ulp).

``mean(x^2)`` is over the RAW row, before ``weight``: RMSNorm normalises x, not x*gamma.

WEIGHT AND SMOOTHING ARE SEPARATE BUFFERS
=========================================
``weight`` is the norm's affine gamma, shaped ``(1, K//64)`` like every other norm in the
tree. ``rsmooth`` is the optional reciprocal SmoothQuant scale from
``act_had_quant_i8_rvv``. Both are per-channel multipliers applied BEFORE the rotation
(the Hadamard mixes channels, so neither can go after), and the kernel applies them as two
vectors rather than taking a host-side product, so each keeps its own buffer and its own
provenance. The second costs one load and one full-rate multiply per chunk.

That is the opposite choice from ``multicore_layer.NormFold``, which folds a hidden
RMSNorm's weight into the quantize scale that follows it and ships no weight buffer at
all; do that instead and this op needs no ``weight`` -- but then the norm's weight has no
buffer of its own, which is what that mechanism exists to arrange and this one does not.

PERFORMANCE: 3.44 us per 2048-wide row, rows=8, 1 core -- **+15%** over the unfused
rotate-and-quantize's 2.99 (SmoothQuant on, so likewise one per-channel multiply). Those
545 cycles are the sum-of-squares sweep and its horizontal reduction. Two device-level traps shape it, both recorded in
``_had_quant_common.c``: fp DIVIDE and SQRT cost hundreds of cycles each here (two divides
and an fsqrt per row were 1600 cycles before ``1/K`` was hoisted and ``1/rms`` moved to
``vfrsqrt7`` + two Newton steps), and ``vfredusum`` walks its lanes, so the tail folds by
halving instead.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

import struct

import axelera.compiler.alto.axol as axol
import numpy as np
from axelera.compiler.alto import script as A
from axelera.compiler.alto.axol import intrinsic_registry
from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgument, FunctionArgumentType
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
from tvm import tir

from ._rvv import kernel_source
from .act_had_quant_i8_rvv import _BLOCK, _SCRATCH

_INTRINSIC_NAME = "rvv_rms_norm_had_quant_i8"

intrinsic_registry.set(
    name=_INTRINSIC_NAME,
    arguments=[
        FunctionArgument(name=n, type=FunctionArgumentType.DLTENSOR)
        for n in ("x", "weight", "q", "scales", "tmp", "rsmooth")
    ]
    + [
        FunctionArgument(name=n, type=FunctionArgumentType.UINT64)
        for n in ("qmax", "sc_stride", "smooth", "eps_bits")
    ],
    implementation=kernel_source("rms_norm_had_quant_i8_rvv", "_had_quant_common"),
)


def reference(
    x: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
    qmax: int = 127,
    rsmooth: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Numpy mirror. The int8 codes are bit-exact -- same stage order, fp32 throughout,
    RNE rounding. The SCALE is not: the device sums x^2 in vector-lane order and takes its
    rsqrt by Newton iteration, so it agrees to ~1e-7 rather than exactly.
    """
    rows, k = x.shape
    x = x.astype(np.float32)
    # over the RAW row: RMSNorm normalises x, not x*gamma
    ssq = (x**2).sum(1, dtype=np.float32)
    y = (x * np.asarray(weight, np.float32)[None, :]).astype(np.float32)
    if rsmooth is not None:
        y = (y * np.asarray(rsmooth, np.float32)[None, :]).astype(np.float32)
    y = y.reshape(rows, k // _BLOCK, _BLOCK).copy()
    d = 1
    while d < _BLOCK:
        lo = y.reshape(rows, k // _BLOCK, _BLOCK // (2 * d), 2, d)
        a, b = lo[..., 0, :].copy(), lo[..., 1, :].copy()
        lo[..., 0, :] = a + b
        lo[..., 1, :] = a - b
        d *= 2
    y = y.reshape(rows, k)
    amax = np.maximum(np.abs(y).max(axis=1), np.float32(1e-30)).astype(np.float32)
    q = np.rint((y * (np.float32(qmax) / amax)[:, None]).astype(np.float32)).astype(np.int64)
    rms = np.sqrt((ssq / np.float32(k) + np.float32(eps)).astype(np.float32))
    sx = (amax / np.float32(qmax) / rms.astype(np.float32)).astype(np.float32)
    return np.clip(q, -128, 127).astype(np.int8), sx


class RmsNormHadQuantI8Rvv(ScriptOp):
    """RMSNorm + H256 rotate + per-row absmax int8 quantize. See the module docstring."""

    x = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, kblocks) float32x64.")
    weight = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(1, kblocks) float32x64 RMSNorm weight, the affine gamma.",
    )
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(rows, kblocks//4) int8x64.",
    )
    scales = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(rows, 1) float32x64, the row scale BROADCAST across the PWORD so it "
        "can feed llm.matmul_dpu_chain's row_params directly.",
    )
    rsmooth = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(1, kblocks) float32x64: reciprocal per-input-channel SmoothQuant "
        "scale, applied with the weight before the rotation. None to skip.",
    )
    eps = Arg(float, default=1e-6, kw=True, description="Added to mean(x^2).")
    qmax = Arg(int, default=127, kw=True, description="Quantization ceiling.")
    reps = Arg(int, default=1, kw=True, description="Profiling aid (reps-delta timing).")
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def _dims(self) -> tuple[int, int]:
        shape = [int(s) for s in self.x.shape]
        return shape[0], shape[1] * PWORD

    def validate(self) -> None:
        rows, k = self._dims()
        if self.x.dtype != "float32x64":
            raise ValueError(f"x must be float32x64, got {self.x.dtype}")
        if k % _BLOCK:
            raise ValueError(f"K={k} must be a multiple of {_BLOCK}")
        if not 1 <= int(self.qmax) <= 127:
            raise ValueError(f"qmax must be in 1..127 for int8, got {self.qmax}")
        want = (1, k // PWORD)
        for name in ("weight", "rsmooth"):
            buf = getattr(self, name)
            if buf is None:
                continue
            if tuple(int(s) for s in buf.shape) != want:
                raise ValueError(f"{name} must be {want}, got {tuple(int(s) for s in buf.shape)}")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        rows, k = self._dims()
        return {
            "output": BufferInfo(shape=(rows, k // PWORD), dtype="int8x64", scope=self.x.scope()),
            "scales": BufferInfo(shape=(rows, 1), dtype="float32x64", scope=self.x.scope()),
        }

    def implementation(self) -> None:
        rows, k = self._dims()
        x_s = A.unpack(self.x, (rows, k))
        q_s = A.unpack(self.output, (rows, k))
        sc_s = A.unpack(self.scales, (rows, PWORD))
        l1_x = A.alloc_buffer((rows, k), "float32", scope=A.L1)
        l1_q = A.alloc_buffer((rows, k), "int8", scope=A.L1)
        l1_sc = A.alloc_buffer((rows, PWORD), "float32", scope=A.L1)
        # One row's worth of rotated fp32, reused across rows: the row absmax is not known
        # until every block of it is rotated. The tail past K is the butterfly's scratch.
        l1_tmp = A.alloc_buffer((1, k + _SCRATCH), "float32", scope=A.L1)
        l1_w = A.alloc_buffer((1, k), "float32", scope=A.L1)

        axol.atomic.copy(x_s, output=l1_x)
        axol.atomic.copy(A.unpack(self.weight, (1, k)), output=l1_w)
        use = 1 if self.rsmooth is not None else 0
        # tmp stands in as the placeholder operand when there is no smoothing vector
        l1_rs = l1_tmp
        if use:
            l1_rs = A.alloc_buffer((1, k), "float32", scope=A.L1)
            axol.atomic.copy(A.unpack(self.rsmooth, (1, k)), output=l1_rs)
        eps_bits = struct.unpack("<I", struct.pack("<f", float(self.eps)))[0]
        for _ in range(int(self.reps)):
            with A.Invoke(core=self.core):
                A.extern(
                    _INTRINSIC_NAME,
                    l1_x,
                    l1_w,
                    l1_q,
                    l1_sc,
                    l1_tmp,
                    l1_rs,
                    int(self.qmax),
                    PWORD,
                    use,
                    eps_bits,
                )
        axol.atomic.copy(l1_q, output=q_s)
        axol.atomic.copy(l1_sc, output=sc_s)

    def emulate(self) -> None:  # type: ignore[override]
        rows, k = self._dims()
        rs = (
            np.asarray(self.rsmooth).reshape(-1).view(np.float32)[:k]
            if self.rsmooth is not None
            else None
        )
        q, sc = reference(
            np.asarray(self.x).reshape(rows, k).astype(np.float32),
            np.asarray(self.weight).reshape(-1).view(np.float32)[:k],
            float(self.eps),
            int(self.qmax),
            rs,
        )
        np.copyto(np.asarray(self.output).reshape(rows, -1).view(np.int8)[:, :k], q)
        np.asarray(self.scales).reshape(rows, PWORD).view(np.float32)[:, :] = sc[:, None]


rms_norm_had_quant_i8_rvv = register_op(
    RmsNormHadQuantI8Rvv,
    "llm.rms_norm_had_quant_i8_rvv",
    generation=HardwareGeneration.EUROPA,
    atomic=False,
)
