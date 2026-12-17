#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Blockwise-Hadamard rotate + per-ROW int8 quantize (llm.act_had_quant_i8_rvv).

The activation partner of ``rot_int4_rvv``. Per row: rotate each 256-element block by the
unnormalised H256, take ONE absmax over the whole row, and emit int8::

    y     = H256(x_block)                    (the host folds 1/256 into the weights)
    sx    = max|y| / qmax                    one fp32 per row
    q     = round_ne(y / sx)                 int8

WHY ONE SCALE PER ROW
=====================
With weights carrying one fp32 per output channel (``rot_int4_rvv``), a per-row activation
scale collapses the matmul to a single int32 accumulation over all of K::

    y[n] = S[n] * sx * sum_k xq[k] * wq[n][k]

A per-256 activation scale instead forces the MVM to push a partial every 256 inputs and
the DPU to multiply and accumulate each -- K/256 = 16x the stream and DPU traffic at
K=4096. Removing that is the entire point; the scale granularity is what does it.

**The rotation block is independent of the scale granularity.** Rotating the full row
would let the single scale fit slightly better (0.793% vs 0.889% activation error, or
0.331% vs 0.464% under 100x outliers) but removes no further partials. It would cost 12
butterfly stages against 8, a cross-chunk Hadamard, spilling the whole register file at
K=4096, and re-rotating every weight -- and end to end against the rot_int4 weight format
the two measure 6.85% and 6.88%. So the block stays at 256.

``qmax`` defaults to 127. Accumulator headroom is ample: |xq| <= 127 and rot_int4's
|wq| <= 120, so K=12288 peaks at 1.9e8, well inside int32.

NORMALISATION: THE PIPELINE CARRIES A FACTOR OF 16
==================================================
The device emits the UNNORMALISED H256 (entries +-1), while ``rot_int4_rvv.rotate`` uses
the ORTHONORMAL one (H/16). Both are fine on their own -- the activation scale ``sx`` and
the weight scale ``S[n]`` are each derived from whatever their side produced -- but the
product then overshoots by 16, since ``(H_u x).(H_u w / 16) = 256 (x.w) / 16``. So the
combined dequant is::

    y[n] = sx * S[n] / 16 * sum_k xq[k] * wq[n][k]

Fold the 1/16 into ``S`` at pack time or into the DPU's row scale; just do not drop it.
(``act_had_quant_rvv``'s contract states the equivalent as W' = W H^T / 256.)

Two passes, since a row's absmax is unknown until all its blocks are rotated -- pass 1
rotates and spills to a K-float scratch while tracking the absmax, pass 2 rescales and
narrows.

PERFORMANCE: 2.91 us per 2048-wide row, rows=8, 1 core (3487 cycles), against 4.18 for
the slide-only butterfly it replaces -- 1.44x, bit-exact. A two-K measurement (K=6144 and
17408, 16 rows) splits it into 1474 cycles per 1024-float chunk (1295 of them the seven
butterfly stages) and ~420 per row, both on the modelled floor for this algorithm. With
SmoothQuant on it is 2.99 us/row. ``llm.rms_norm_had_quant_i8_rvv`` is the variant that also
folds an RMSNorm in.

The pass-1 butterfly is hand-written assembly. What it is shaped around, and the measured
per-instruction costs behind every choice, are documented in ``act_had_quant_i8_rvv.c``;
the one-line version is that a stage has to fetch 8 KiB of partners per 4 KiB chunk, the
VSLD and VLSU cost independently and do not overlap each other, so the fetch is split
between them (slide one direction, store-and-masked-load the other) with the slide placed
where it covers the store-to-load stall, and the chunk's two halves run as interleaved m4
chains so each one's arithmetic hides under the other's slide.

``act_had_quant_rvv`` is the older int16/per-256 sibling; its butterfly is the
slide-only one this op no longer uses.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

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

_INTRINSIC_NAME = "rvv_act_had_quant_i8"
_BLOCK = 256
_SCRATCH = 1152  # AX_AHQ8_SCRATCH: slack for the butterfly's k-D partner loads

intrinsic_registry.set(
    name=_INTRINSIC_NAME,
    arguments=[
        FunctionArgument(name=n, type=FunctionArgumentType.DLTENSOR)
        for n in ("x", "q", "scales", "tmp", "rsmooth")
    ]
    + [
        FunctionArgument(name=n, type=FunctionArgumentType.UINT64)
        for n in ("qmax", "sc_stride", "smooth")
    ],
    implementation=kernel_source("act_had_quant_i8_rvv", "_had_quant_common"),
)


def reference(
    x: np.ndarray, qmax: int = 127, rsmooth: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Numpy mirror, bit-exact: same stage order, fp32 throughout, RNE rounding."""
    rows, k = x.shape
    x = x.astype(np.float32)
    if rsmooth is not None:
        x = (x * np.asarray(rsmooth, np.float32)[None, :]).astype(np.float32)
    y = x.reshape(rows, k // _BLOCK, _BLOCK).copy()
    d = 1
    while d < _BLOCK:
        lo = y.reshape(rows, k // _BLOCK, _BLOCK // (2 * d), 2, d)
        a, b = lo[..., 0, :].copy(), lo[..., 1, :].copy()
        lo[..., 0, :] = a + b
        lo[..., 1, :] = a - b
        d *= 2
    y = y.reshape(rows, k)
    amax = np.maximum(np.abs(y).max(axis=1), np.float32(1e-30)).astype(np.float32)
    r = (np.float32(qmax) / amax).astype(np.float32)
    q = np.rint((y * r[:, None]).astype(np.float32)).astype(np.int64)
    return np.clip(q, -128, 127).astype(np.int8), (amax / np.float32(qmax)).astype(np.float32)


class ActHadQuantI8Rvv(ScriptOp):
    """H256 rotate + per-row absmax int8 quantize. See the module docstring."""

    x = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, kblocks) float32x64.")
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
        description="(rows, 1) float32x64, the row scale BROADCAST across the PWORD "
        "so it can feed llm.matmul_dpu_chain's row_params directly (a DPU "
        "elementwise op multiplies a whole PWORD).",
    )
    rsmooth = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(1, K//64) float32x64: reciprocal per-input-channel SmoothQuant "
        "scale, applied before the rotation. None to skip.",
    )
    qmax = Arg(int, default=127, kw=True, description="Quantization ceiling.")
    reps = Arg(int, default=1, kw=True, description="Profiling aid (reps-delta timing).")
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def _dims(self) -> tuple[int, int]:
        # Take the first two axes rather than unpacking: at trace time x is a TIR buffer of
        # shape (rows, kblocks), but emulate() sees the same buffer as numpy WITH the PWORD
        # lane as a trailing axis. Unpacking exactly two worked on device and made the op
        # unusable under interpret.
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
        # until every block of it is rotated, so pass 1 has to land somewhere. The tail
        # past K is the butterfly's partner scratch.
        l1_tmp = A.alloc_buffer((1, k + _SCRATCH), "float32", scope=A.L1)

        axol.atomic.copy(x_s, output=l1_x)
        use = 1 if self.rsmooth is not None else 0
        # only allocate the smoothing vector when it is actually used; tmp stands in as
        # the placeholder argument otherwise (the kernel ignores it when use == 0)
        l1_rs = l1_tmp
        if use:
            l1_rs = A.alloc_buffer((1, k), "float32", scope=A.L1)
            axol.atomic.copy(A.unpack(self.rsmooth, (1, k)), output=l1_rs)
        for _ in range(int(self.reps)):
            with A.Invoke(core=self.core):
                A.extern(
                    _INTRINSIC_NAME, l1_x, l1_q, l1_sc, l1_tmp, l1_rs, int(self.qmax), PWORD, use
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
            np.asarray(self.x).reshape(rows, k).astype(np.float32), int(self.qmax), rs
        )
        np.copyto(np.asarray(self.output).reshape(rows, -1).view(np.int8)[:, :k], q)
        np.asarray(self.scales).reshape(rows, PWORD).view(np.float32)[:, :] = sc[:, None]


act_had_quant_i8_rvv = register_op(
    ActHadQuantI8Rvv,
    "llm.act_had_quant_i8_rvv",
    generation=HardwareGeneration.EUROPA,
    atomic=False,
)
