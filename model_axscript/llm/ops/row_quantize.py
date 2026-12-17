#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Per-row symmetric int8 quantize (llm.row_scale and llm.row_quantize).

A dynamic, per-token activation quantize for Metis, where the scale is each row's own
absolute maximum over the WHOLE row:

    s[n] = max_k |x[n, k]| / 127                     (llm.row_scale)
    q[n, k] = clip(round(x[n, k] * (1 / s[n])), -127, 127)  (llm.row_quantize)

so a matmul over q is dequantized per row by ``s`` after accumulation. Two ops, because the
absmax is a reduction over every block of the row before any of it can be scaled, and an
op writes one output stream: the first reads each row once and writes its scale, the second
reads the row again with its scale and writes the codes.

The input may be in the split-N layout ``(T, N, B)`` that fused_gate_up_swiglu writes (T
N-tiles of B blocks each; a row's K = T*B blocks are spread over the tiles), or plain
``(1, N, B)``. The output keeps the input's layout, so a matmul that reads the split layout
reads the codes unchanged.

1 / s is the DPU's: ``s`` is scaled by ``K = 1 / s_lo`` onto ``[1, s_hi / s_lo]``, where the
reciprocal LUT is accurate (it is not below 1), looked up in a chained LUT, refined by one
Newton step ``y = y0 * (2 - u * y0)`` and scaled back by K. The dequant multiplies by ``s``
itself, so the round trip carries the reciprocal's residual error, about 1e-3 relative.
"""

from axelera.compiler.alto.axol import atomic
from axelera.compiler.alto.axol.common import ramp
from axelera.compiler.alto.axol.utils.lut_chain import ChainedLUTMethod, chained_lut_dpu
from axelera.compiler.alto.compiler.config import HardwareGeneration
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import Int8x64, MetisFloats
from axelera.compiler.alto.compiler.interpreter import emulation as emu
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
import axelera.compiler.alto.script as A
import numpy as np
from tvm import tir

# mypy: disable-error-code="attr-defined, index, arg-type"

#: The int8 grid's positive level count.
QMAX = 127.0


def _dims(x) -> tuple[int, int, int]:
    t, n, b = (int(d) for d in x.shape[:3])
    return t, n, b


class RowScale(ScriptOp):
    """s[n] = max over the row of |x| / 127, as an (N, 1) float32 buffer (the value in every
    lane). See the module docstring."""

    x = Arg(MetisFloats[tir.Buffer, "..."], description="(T, N, B) activation, T*B blocks a row.")
    out = Arg(MetisFloats[tir.Buffer, "..."] | BufferInfo, default=None, is_output=True, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        if len(self.x.shape) != 3:
            raise ValueError(f"x must be (T, N, B), got {tuple(self.x.shape)}")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        _, n, _ = _dims(self.x)
        return {"out": BufferInfo(shape=(n, 1), dtype="float32x64", scope=A.DDR)}

    def implementation(self) -> None:
        t, n, b = _dims(self.x)
        f18, f32 = "float18x64", "float32x64"
        consts = np.stack([np.full(PWORD, 1.0 / QMAX), np.full(PWORD, -1.0)]).astype(np.float32)
        xin = A.alloc_buffer((t, n, b), self.x.dtype, scope=A.L1)
        sout = A.alloc_buffer((n, 1), f32, scope=A.L1)
        c_l1 = atomic.copy(A.alloc_constant(consts, dtype="float32x64"), scope=A.L1)
        with A.tiles(n) as rows:
            xt = xin.tile(rows, dim=1)
            st = sout.tile(rows, dim=0)
            atomic.copy(self.x[ramp(self.x.shape[0]), rows, ramp(self.x.shape[2])], output=xt)
            m = rows.lanes
            with A.script():
                with A.Datapath(core=None):
                    fx = A.decl_stream(self.x.dtype)
                    fc = A.decl_stream(f32)
                    o = A.decl_stream(f32)
                    for i in A.serial(m):
                        for tt in A.serial(t):
                            for j in A.serial(b):
                                with A.IFD(num=0):
                                    fx.push(xt[tt, i, j])
                    for k in A.serial(2):
                        with A.IFD(num=1):
                            fc.push(c_l1[k])
                    with A.DPU():
                        cregs = A.array(f18, 2)
                        hi = A.var(f18)
                        lo = A.var(f18)
                        v = A.var(f18)
                        with A.init():
                            with A.unroll(0, 2) as k:
                                A.buffer_store(cregs, A.cast(fc.pop(), f18), (k,))
                        for i in A.serial(m):
                            hi = A.cast(fx.pop(), f18)
                            lo = hi
                            for k in A.serial(t * b - 1):
                                v = A.cast(fx.pop(), f18)
                                hi = A.max(hi, v)
                                lo = A.min(lo, v)
                            hi = A.dpu.ops.max_reduce(hi)
                            lo = A.dpu.ops.min_reduce(lo)
                            lo = lo * cregs[1]
                            hi = A.max(hi, lo)
                            hi = hi * cregs[0]
                            o.push(A.cast(hi, f32))
                    for i in A.serial(m):
                        with A.ODR():
                            st[i, 0] = o.pop()
            atomic.copy(st, output=self.out[rows, ramp(self.out.shape[1])])

    def emulate(self) -> None:  # type: ignore[override]
        np.copyto(self.out, row_scale_reference(self.x))


def row_scale_reference(x: np.ndarray) -> np.ndarray:
    """The (N, 1, PWORD) scales llm.row_scale writes for a (T, N, B, PWORD) input."""
    xr = emu.rf18(np.asarray(x, np.float32))
    amax = np.maximum(xr.max(axis=(0, 2, 3)), -xr.min(axis=(0, 2, 3)))
    s = emu.rf18(amax * emu.rf18(1.0 / QMAX))
    return np.broadcast_to(s[:, None, None], (s.size, 1, PWORD)).astype(np.float32)


class RowQuantize(ScriptOp):
    """q = clip(round(x / s), -127, 127) per row, x in (T, N, B), s from llm.row_scale.
    ``consts`` holds the reciprocal LUT rows (``n_luts``), the Newton constant 2.0, K and
    -127, as row_quantize_consts packs them. The symmetric grid stops at -127: the int8 cast
    alone would let a reciprocal a little high put the row's negative absmax on -128."""

    x = Arg(MetisFloats[tir.Buffer, "..."], description="(T, N, B) activation.")
    row_scales = Arg(
        MetisFloats[tir.Buffer, "..."], description="(N, 1) row scales (llm.row_scale)."
    )
    consts = Arg(
        MetisFloats[tir.Buffer, "..."],
        description="(n_luts + 3,) float32x64: reciprocal LUT rows over [1, s_hi/s_lo], 2.0, K, -127.",
    )
    out = Arg(Int8x64[tir.Buffer, "..."] | BufferInfo, default=None, is_output=True, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        if len(self.x.shape) != 3:
            raise ValueError(f"x must be (T, N, B), got {tuple(self.x.shape)}")
        if tuple(int(d) for d in self.row_scales.shape) != (_dims(self.x)[1], 1):
            raise ValueError(f"scale must be (N, 1), got {tuple(self.row_scales.shape)}")
        if int(self.consts.shape[0]) < 4:
            raise ValueError("consts needs a LUT row, the Newton constant, K and -127")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        t, n, b = _dims(self.x)
        return {"out": BufferInfo(shape=(t, n, b), dtype="int8x64", scope=A.DDR)}

    def implementation(self) -> None:
        t, n, b = _dims(self.x)
        f18 = "float18x64"
        n_luts = int(self.consts.shape[0]) - 3
        xin = A.alloc_buffer((t, n, b), self.x.dtype, scope=A.L1)
        sin = A.alloc_buffer((n, 1), self.row_scales.dtype, scope=A.L1)
        qout = A.alloc_buffer((t, n, b), "int8x64", scope=A.L1)
        c_l1 = A.alloc_buffer((n_luts + 3,), self.consts.dtype, scope=A.L1)
        atomic.copy(self.consts, output=c_l1)
        with A.tiles(n) as rows:
            xt = xin.tile(rows, dim=1)
            stl = sin.tile(rows, dim=0)
            qt = qout.tile(rows, dim=1)
            atomic.copy(self.x[ramp(self.x.shape[0]), rows, ramp(self.x.shape[2])], output=xt)
            atomic.copy(self.row_scales[rows, ramp(self.row_scales.shape[1])], output=stl)
            m = rows.lanes
            with A.script():
                with A.Datapath(core=None):
                    fx = A.decl_stream(self.x.dtype)
                    fs = A.decl_stream(self.row_scales.dtype)
                    fc = A.decl_stream(self.consts.dtype)
                    o = A.decl_stream("int8x64")
                    for i in A.serial(m):
                        for tt in A.serial(t):
                            for j in A.serial(b):
                                with A.IFD(num=0):
                                    fx.push(xt[tt, i, j])
                    for k in A.serial(n_luts + 3):
                        with A.IFD(num=1):
                            fc.push(c_l1[k])
                    for i in A.serial(m):
                        with A.IFD(num=1):
                            fs.push(stl[i, 0])
                    with A.DPU():
                        lut_regs = A.array(f18, n_luts)
                        two = A.array(f18, 1)
                        kreg = A.array(f18, 1)
                        floor = A.array(f18, 1)
                        s = A.var(f18)
                        r = A.var(f18)
                        tmp = A.var(f18)
                        acc = A.var(f18)
                        v = A.var(f18)
                        with A.init():
                            with A.unroll(0, n_luts) as k:
                                A.buffer_store(lut_regs, A.cast(fc.pop(), f18), (k,))
                            A.buffer_store(two, A.cast(fc.pop(), f18), (0,))
                            A.buffer_store(kreg, A.cast(fc.pop(), f18), (0,))
                            A.buffer_store(floor, A.cast(fc.pop(), f18), (0,))
                        for i in A.serial(m):
                            s = A.cast(fs.pop(), f18)
                            s = s * kreg[0]
                            r = chained_lut_dpu(
                                value=s,
                                lut_buf=lut_regs,
                                n_luts=n_luts,
                                method=ChainedLUTMethod.ADDITIVE,
                                tmp=tmp,
                                acc=acc,
                            )
                            tmp = s * r
                            tmp = two[0] - tmp
                            r = r * tmp
                            r = r * kreg[0]
                            for k in A.serial(t * b):
                                v = A.cast(fx.pop(), f18)
                                v = v * r
                                v = A.max(v, floor[0])
                                o.push(A.cast(v, "int8x64"))
                    for i in A.serial(m):
                        for tt in A.serial(t):
                            for j in A.serial(b):
                                with A.ODR():
                                    qt[tt, i, j] = o.pop()
            atomic.copy(qt, output=self.out[ramp(self.x.shape[0]), rows, ramp(self.x.shape[2])])

    def emulate(self) -> None:  # type: ignore[override]
        t, n, b = _dims(self.x)
        n_luts = int(self.consts.shape[0]) - 3
        luts = np.asarray(self.consts, np.float32).reshape(-1, PWORD)
        two, kk = emu.rf18(float(luts[n_luts, 0])), emu.rf18(float(luts[n_luts + 1, 0]))
        u = emu.rf18(emu.rf18(np.asarray(self.row_scales, np.float32)[:, 0, :1]) * kk)  # (N, 1)
        r = emu.apply_lut(u, luts[0:1])
        for k in range(1, n_luts):
            r = emu.rf18(r + emu.apply_lut(u, luts[k : k + 1]))
        r = emu.rf18(r * emu.rf18(two - emu.rf18(u * r)))
        r = emu.rf18(r * kk)
        x = emu.rf18(np.asarray(self.x, np.float32))  # (T, N, B, PWORD)
        q = np.maximum(emu.rf18(x * r[None, :, :, None]), -QMAX)
        np.copyto(self.out, np.clip(np.round(q), -128, 127).astype(np.int8))


def row_quantize_consts(scale_lo: float, scale_hi: float, n_luts: int = 2) -> np.ndarray:
    """The (n_luts + 3, PWORD) consts llm.row_quantize reads for row scales in
    [scale_lo, scale_hi]: a chained reciprocal LUT over [1, scale_hi / scale_lo], the Newton
    constant 2.0, K = 1 / scale_lo and the grid floor -127."""
    from ..luts import generate_lut_table

    if not 0 < scale_lo < scale_hi:
        raise ValueError(f"need 0 < scale_lo < scale_hi, got {scale_lo}, {scale_hi}")
    table = generate_lut_table("reciprocal", 1.0, scale_hi / scale_lo, n_luts)
    tail = np.stack([np.full(PWORD, 2.0), np.full(PWORD, 1.0 / scale_lo), np.full(PWORD, -QMAX)])
    return np.concatenate([table.reshape(-1, PWORD), tail]).astype(np.float32)


row_scale = register_op(
    RowScale, "llm.row_scale", generation=[HardwareGeneration.OMEGA], atomic=False
)
row_quantize = register_op(
    RowQuantize, "llm.row_quantize", generation=[HardwareGeneration.OMEGA], atomic=False
)


def quantize_rows(x, consts, cores: int | None = None):
    """(codes, row scales) of a (T, N, B) activation: llm.row_scale then llm.row_quantize, with
    the N rows split into one band per core when ``cores`` > 1 divides N (prefill), each core
    reading and writing only its band, between a barrier pair. Runs during tracing (called from
    a prim_func body)."""
    from .quantized_matmul_activation import slice_n

    t, n, b = (int(d) for d in x.shape)
    if not cores or cores <= 1 or n % cores:
        s = row_scale(x)
        return row_quantize(x, s, consts), s
    core_ids = tuple(range(cores))
    band = n // cores
    s = A.alloc_buffer((n, 1), "float32x64", scope=A.DDR)
    q = A.alloc_buffer((t, n, b), "int8x64", scope=A.DDR)
    for idx, core in enumerate(core_ids):
        lo, hi = idx * band, (idx + 1) * band
        with A.AICore(core=core):
            A.barrier(*core_ids)
            xb = slice_n(x, 1, lo, hi)
            sb = slice_n(s, 0, lo, hi)
            row_scale(xb, out=sb)
            row_quantize(xb, sb, consts, out=slice_n(q, 1, lo, hi))
            A.barrier(*core_ids)
    return q, s


def scale_rows(x, s, cores: int | None = None):
    """x * s per row, x (N, C) and s (N, 1), banded over the cores like quantize_rows."""
    from .elementwise_mul import elementwise_mul
    from .quantized_matmul_activation import slice_n

    n, c = (int(d) for d in x.shape)
    if not cores or cores <= 1 or n % cores:
        return elementwise_mul(x, s)
    core_ids = tuple(range(cores))
    band = n // cores
    out = A.alloc_buffer((n, c), "float32x64", scope=A.DDR)
    for idx, core in enumerate(core_ids):
        lo, hi = idx * band, (idx + 1) * band
        with A.AICore(core=core):
            A.barrier(*core_ids)
            elementwise_mul(
                slice_n(x, 0, lo, hi), slice_n(s, 0, lo, hi), out=slice_n(out, 0, lo, hi)
            )
            A.barrier(*core_ids)
    return out
