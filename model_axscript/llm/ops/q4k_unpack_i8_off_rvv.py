#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""GGUF Q4_K unpack to a SYMMETRIC int8 tensor (llm.q4k_unpack_i8_off_rvv).

Emits ``floor(q*scf/16) - off`` as int8 spanning -127..127, so the Q4_K min is folded
into the weight and the whole dequant collapses to one per-super-block scale ``D``.
Shares the N-major host packing contract with ``q4k_unpack_rvv``; see that module.

WHEN TO USE IT -- READ THIS FIRST
=================================
``q4k_unpack_i8_rvv`` is faster (29.7 vs 43.6 ns/KiB) AND more accurate (0.70% vs 1.24%
against the exact dequant), because its centring is free while this op's per-lane
subtract costs 1.47x. The ONE thing this op buys is that it needs no activation-side
correction at all. Take it only if that correction -- a ``(M, K/32) x (K/32, N)`` matmul
whose per-32 activation sums can only come from the RVV unit, since the 64-lane datapath
has no cross-lane reduction -- is worth the slower unpack. At 47 Gweight/s/core against
a 35.6 Gweight/s/core DDR bound (20 GB/s/core, 4.5 bpw) it is still DDR-bound.

WHY THIS EXISTS
===============
Q4_K is asymmetric: ``w = d*sc[j]*q - dmin*m[j]``. ``q4k_unpack_i8_rvv`` carries only the
``sc*q`` part, leaving ``-dmin*m[j]`` to an activation-side correction -- a
``(M, K/32) x (K/32, N)`` matmul driven by per-32 activation sums. On this machine that
correction is awkward: the 64-lane datapath has no cross-lane reduction, so the sums can
only come from the RVV unit. Folding the offset into the weight here removes the
correction entirely.

AND IT IS MORE ACCURATE, which is not the obvious direction. Without the offset the
output is non-negative (0..126), so the sign bit is dead and a 32-weight sub-block gets a
measured mean of 97 int8 levels; re-centring uses both halves and gets 163. Measured on
real unsloth Q4_K (Qwen3.5-9B, ffn_down/gate/up, 5.1M weights):

    ============================  ==================  ===============
    encoding                      vs exact dequant    vs fp32
    ============================  ==================  ===============
    Q4_K exact dequant                          --    7.37 - 7.40%
    int8, min on the activations             1.40%    7.51 - 7.54%
    int8, offset folded (this op)            1.24%    7.48 - 7.52%
    ============================  ==================  ===============

HOST ENCODING
=============
Per super-block, with ``D`` the signed scale replacing the fp16 ``d``::

    scf[lane, sub-block] = round(16 * d * sc[j] / D)        # u8, <= 255
    off[lane, sub-block] = round(dmin * m[j] / D - 0.5)     # s8

The ``-0.5`` is the ``vmulhu`` truncation bias, folded in at pack time so it costs
nothing at runtime. ``|D|`` must be large enough that ``floor(q*scf/16) - off`` stays
inside -127..127 for every ``q``: the device subtract WRAPS rather than saturates, so an
out-of-range encoding corrupts a weight by 256 instead of clipping it.
``derive_scales_offset`` enforces this and raises if it cannot.

COST
====
6 vector ops per chunk against the uncentred variant's 4, ~16 cycles each: 105 vs 71
cycles per 2048-byte chunk. The subtract is ``vnmsac.vx th, 1, off`` rather than
``vsub.vv``: on Raptor a two-vector-source op on the plain ALU costs double, while the
multiplier reads two or three vector sources for the price of one (measured 137 vs 105
cycles, same operands). DDR is 4 + 0.25 + 0.25 = **4.5 bpw**, exactly Q4_K's native
size, and the same total as the uncentred variant -- whose min table has to reach the
correction path over the same bus anyway.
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

_INTRINSIC_NAME = "rvv_q4k_unpack_i8_off"
_LIM = 126.0  # int8 headroom left for scf/off rounding; the device wraps, it cannot clip

intrinsic_registry.set(
    name=_INTRINSIC_NAME,
    arguments=[
        FunctionArgument(name=n, type=FunctionArgumentType.DLTENSOR)
        for n in ("src", "scf", "off", "dst")
    ]
    + [
        FunctionArgument(name="plane", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="group", type=FunctionArgumentType.UINT64),
    ],
    implementation=kernel_source("q4k_unpack_i8_off_rvv"),
)


def derive_scales_offset(sc, mins, d, dmin):
    """Q4_K super-block metadata -> (scf u8, off s8, D fp32), all shaped (blocks, 8)/(blocks,).

    ``sc`` and ``mins`` are the 6-bit sub-block scales and mins, ``d``/``dmin`` the fp16
    super-block multipliers. ``D`` carries the sign of ``d`` so ``scf`` stays unsigned.
    """
    sc = np.asarray(sc, np.float64)
    mins = np.asarray(mins, np.float64)
    d = np.asarray(d, np.float64)
    dmin = np.asarray(dmin, np.float64)

    a = np.abs(d)[:, None] * sc  # |d*sc[j]|
    b = dmin[:, None] * mins  # dmin*m[j]
    sgn = np.where(d >= 0, 1.0, -1.0)
    mag = np.maximum.reduce(
        [
            np.abs(b).max(1) / _LIM,  # q=0 end: -off must fit
            np.abs(15.0 * a - b * sgn[:, None]).max(1) / _LIM,  # q=15 end must fit
            16.0 * a.max(1) / 255.0,  # scf must fit in u8
            np.full(d.shape, 1e-30),
        ]
    )
    dd = sgn * mag
    scf = np.clip(np.rint(16.0 * (d[:, None] * sc) / dd[:, None]), 0, 255).astype(np.uint8)
    off = np.clip(np.rint(b / dd[:, None] - 0.5), -128, 127).astype(np.int64)

    lo = -off  # kernel value at q=0
    hi = ((15 * scf.astype(np.int64)) >> 4) - off  # and at q=15
    if lo.min() < -127 or hi.max() > 127 or hi.min() < -127 or lo.max() > 127:
        raise ValueError("scf/off rounding escaped int8; the device subtract wraps")
    return scf, off.astype(np.int8), dd.astype(np.float32)


def unpack_reference(packed, scf, off, plane_bytes, group=16):
    """Numpy mirror of the kernel, truncation and 8-bit wraparound included."""
    p = np.asarray(packed, np.uint8).reshape(-1)
    s = np.asarray(scf, np.uint8).reshape(-1).astype(np.uint16)
    o = np.asarray(off).reshape(-1).view(np.uint8).astype(np.uint16)
    out = np.empty(2 * p.size, np.uint8)
    for chunk in range(p.size // plane_bytes):
        base = chunk * plane_bytes
        g = (chunk // group) * plane_bytes
        v = p[base : base + plane_bytes].astype(np.uint16)
        sb = s[g : g + plane_bytes]
        ob = o[g : g + plane_bytes]
        out[2 * base : 2 * base + plane_bytes] = (((v >> 4) * sb >> 4) - ob) & 0xFF
        out[2 * base + plane_bytes : 2 * base + 2 * plane_bytes] = (
            ((v & 0x0F) * sb >> 4) - ob
        ) & 0xFF
    return out.view(np.int8)


class Q4KUnpackI8OffRvv(ScriptOp):
    """floor(scf*q/16) - off -> symmetric int8. See the module docstring."""

    x = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, blocks) int8x64 nibbles.")
    scales = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, blocks//group) int8x64 scf.")
    offsets = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, blocks//group) int8x64 off.")
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(rows, 2*blocks) int8x64.",
    )
    plane_bytes = Arg(int, default=2048, kw=True)
    group = Arg(int, default=16, kw=True, description="Chunks per scale vector; 16 for Q4_K.")
    reps = Arg(int, default=1, kw=True, description="Profiling aid; see q4k_unpack_rvv.")
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        shape = tuple(int(s) for s in self.x.shape)
        if len(shape) != 2 or self.x.dtype != "int8x64":
            raise ValueError(f"x must be (rows, blocks) int8x64, got {shape}")
        g = int(self.group)
        if g < 1 or shape[1] % g:
            raise ValueError(f"group={g} must divide blocks={shape[1]}")
        want = (shape[0], shape[1] // g)
        for name in ("scales", "offsets"):
            got = tuple(int(s) for s in getattr(self, name).shape)
            if got != want:
                raise ValueError(f"{name} must be {want}, got {got}")
        plane = int(self.plane_bytes)
        if plane <= 0 or plane % PWORD:
            raise ValueError(f"plane_bytes must be a positive multiple of {PWORD}")
        total = shape[0] * shape[1] * PWORD
        if total % (g * plane):
            raise ValueError(f"{total} packed bytes must be a multiple of {g * plane}")
        # TVM's Ramp lane field is int16; the unpacked views below stay under it per dim.
        if shape[1] * PWORD * 2 >= 32768:
            raise ValueError(f"blocks={shape[1]} overflows the int16 lane field; add rows")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        rows, blocks = (int(s) for s in self.x.shape)
        return {
            "output": BufferInfo(shape=(rows, 2 * blocks), dtype="int8x64", scope=self.x.scope())
        }

    def implementation(self) -> None:
        rows, blocks = (int(s) for s in self.x.shape)
        nb = blocks * PWORD
        nsc = nb // int(self.group)

        x_s = A.unpack(self.x, (rows, nb))
        sc_s = A.unpack(self.scales, (rows, nsc))
        of_s = A.unpack(self.offsets, (rows, nsc))
        out_s = A.unpack(self.output, (rows, 2 * nb))
        l1_x = A.alloc_buffer((rows, nb), "int8", scope=A.L1)
        l1_sc = A.alloc_buffer((rows, nsc), "int8", scope=A.L1)
        l1_of = A.alloc_buffer((rows, nsc), "int8", scope=A.L1)
        l1_out = A.alloc_buffer((rows, 2 * nb), "int8", scope=A.L1)

        axol.atomic.copy(x_s, output=l1_x)
        axol.atomic.copy(sc_s, output=l1_sc)
        axol.atomic.copy(of_s, output=l1_of)
        for _ in range(int(self.reps)):
            with A.Invoke(core=self.core):
                A.extern(
                    _INTRINSIC_NAME,
                    l1_x,
                    l1_sc,
                    l1_of,
                    l1_out,
                    int(self.plane_bytes),
                    int(self.group),
                )
        axol.atomic.copy(l1_out, output=out_s)

    def emulate(self) -> None:  # type: ignore[override]
        ref = unpack_reference(
            np.asarray(self.x).reshape(-1).view(np.uint8),
            np.asarray(self.scales).reshape(-1).view(np.uint8),
            np.asarray(self.offsets).reshape(-1).view(np.int8),
            int(self.plane_bytes),
            int(self.group),
        )
        np.copyto(np.asarray(self.output).reshape(-1).view(np.int8), ref)


q4k_unpack_i8_off_rvv = register_op(
    Q4KUnpackI8OffRvv,
    "llm.q4k_unpack_i8_off_rvv",
    generation=HardwareGeneration.EUROPA,
    atomic=False,
)
