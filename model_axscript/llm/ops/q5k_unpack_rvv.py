#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""GGUF Q5_K weight unpack with the per-sub-block scale folded in (llm.q5k_unpack_rvv).

Emits ``out = sc * q`` as int16, where ``q`` is the unsigned 5-bit Q5_K quant (0..31)
and ``sc`` its 6-bit sub-block scale (0..63), so values span 0..1953.

Q5_K is structurally Q4_K plus a bit-plane: same 6-bit scales and mins (the gguf
reference literally calls ``Q4_K.get_scale_min``), same 32-weight sub-blocks, same
``w = d*sc[j]*q - dmin*m[j]``; only ``q`` widens via a ``qh`` bit. So ``d``/``dmin``
still ride past the MVM, the per-32 min still becomes an activation-side correction,
and only ``sc[j]`` must be folded in here -- see q4k_unpack_rvv for that reasoning.

HOST PACKING CONTRACT
=====================
Identical to q4k_unpack_rvv (N-major: a lane is an output channel, successive chunks
walk positions within one sub-block, a group of G chunks shares one scale vector), plus
a third stream:

3. **High-bit stream** (uint8, one byte per lane per 4 chunks = 1/4 of the packed
   stream). Byte ``i`` of the k-th vector carries, for chunk ``4k+c`` of lane ``i``:
   bit ``c`` = the high bit of that chunk's HIGH-nibble weight, bit ``c+4`` = the high
   bit of its LOW-nibble weight. One byte therefore serves 4 chunks and both planes,
   which is exactly 1 bit per weight -- native density -- while keeping extraction a
   uniform shift-and-compare with no per-lane shift amounts.

DDR FOOTPRINT: 4 bits of nibbles + 1 bit of high bits + 0.25 of scales = **5.25 bpw**,
plus ~0.25 for the min-correction table = 5.5, exactly Q5_K's native size.

COST: ~1.64x the Q4_K kernel (two mask generations and two masked ORs per chunk). At
20 GB/s/core that makes Q5_K unpack-bound where Q4_K is DDR-bound, so the measured
end-to-end premium is larger than the 1.22x bandwidth ratio alone. What it buys is
roughly half the weight error (measured 8.06% -> 3.93% RTN on a real Qwen3-8B
down_proj). The `vmulhu` trick that made the Q4_K int8 kernel 1.57x faster has not been
applied here yet; since Q5_K is unpack-bound, it would convert 1:1 into layer time.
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

_INTRINSIC_NAME = "rvv_q5k_unpack"

intrinsic_registry.set(
    name=_INTRINSIC_NAME,
    arguments=[
        FunctionArgument(name=n, type=FunctionArgumentType.DLTENSOR)
        for n in ("src", "sc", "hb", "dst")
    ]
    + [
        FunctionArgument(name="plane", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="group", type=FunctionArgumentType.UINT64),
    ],
    implementation=kernel_source("q5k_unpack_rvv"),
)


def unpack_reference(
    packed: np.ndarray,
    scales: np.ndarray,
    highbits: np.ndarray,
    plane_bytes: int,
    group: int = 16,
) -> np.ndarray:
    """Numpy mirror of the kernel. Returns int16."""
    p = np.asarray(packed, np.uint8).reshape(-1)
    s = np.asarray(scales, np.uint8).reshape(-1)
    h = np.asarray(highbits, np.uint8).reshape(-1)
    out = np.empty(2 * p.size, np.uint16)
    for chunk in range(p.size // plane_bytes):
        off = chunk * plane_bytes
        sb = (chunk // group) * plane_bytes
        hbse = (chunk // 4) * plane_bytes
        cc = chunk & 3
        v = p[off : off + plane_bytes].astype(np.uint16)
        sc = s[sb : sb + plane_bytes].astype(np.uint16)
        hb = h[hbse : hbse + plane_bytes].astype(np.uint16)
        hi = (v >> 4) | (((hb >> cc) & 1) << 4)
        lo = (v & 0x0F) | (((hb >> (cc + 4)) & 1) << 4)
        out[2 * off : 2 * off + plane_bytes] = hi * sc
        out[2 * off + plane_bytes : 2 * off + 2 * plane_bytes] = lo * sc
    return out.view(np.int16)


class Q5KUnpackRvv(ScriptOp):
    """sc * q -> int16 for Q5_K. See the module docstring for the host contract."""

    x = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, blocks) int8x64 nibbles.")
    scales = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(rows, blocks // group) int8x64: one 6-bit scale per lane per group.",
    )
    highbits = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(rows, blocks // 4) int8x64: 4 chunks x 2 planes of 5th bits per byte.",
    )
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(rows, 4*blocks) int8x64 carrying the int16 products.",
    )
    plane_bytes = Arg(int, default=2048, kw=True)
    group = Arg(int, default=16, kw=True, description="Chunks per scale vector; 16 for Q5_K.")
    reps = Arg(int, default=1, kw=True, description="Profiling aid; see q4k_unpack_rvv.")
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        shape = tuple(int(s) for s in self.x.shape)
        if len(shape) != 2 or self.x.dtype != "int8x64":
            raise ValueError(f"x must be (rows, blocks) int8x64, got {shape} {self.x.dtype}")
        g = int(self.group)
        if g % 4 or shape[1] % g:
            raise ValueError(f"group={g} must be a multiple of 4 and divide blocks={shape[1]}")
        for name, buf, want in (
            ("scales", self.scales, (shape[0], shape[1] // g)),
            ("highbits", self.highbits, (shape[0], shape[1] // 4)),
        ):
            if tuple(int(s) for s in buf.shape) != want:
                raise ValueError(f"{name} must be {want}, got {tuple(buf.shape)}")
        plane = int(self.plane_bytes)
        if plane <= 0 or plane % PWORD:
            raise ValueError(f"plane_bytes must be a positive multiple of {PWORD}")
        total = shape[0] * shape[1] * PWORD
        if total % (g * plane):
            raise ValueError(f"{total} packed bytes must be a multiple of {g * plane}")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        rows, blocks = (int(s) for s in self.x.shape)
        return {
            "output": BufferInfo(shape=(rows, 4 * blocks), dtype="int8x64", scope=self.x.scope())
        }

    def implementation(self) -> None:
        rows, blocks = (int(s) for s in self.x.shape)
        nb = blocks * PWORD
        nsc = nb // int(self.group)
        nhb = nb // 4

        x_s = A.unpack(self.x, (rows, nb))
        sc_s = A.unpack(self.scales, (rows, nsc))
        hb_s = A.unpack(self.highbits, (rows, nhb))
        out_s = A.unpack(self.output, (rows, 4 * nb))
        l1_x = A.alloc_buffer((rows, nb), "int8", scope=A.L1)
        l1_sc = A.alloc_buffer((rows, nsc), "int8", scope=A.L1)
        l1_hb = A.alloc_buffer((rows, nhb), "int8", scope=A.L1)
        l1_out = A.alloc_buffer((rows, 4 * nb), "int8", scope=A.L1)

        axol.atomic.copy(x_s, output=l1_x)
        axol.atomic.copy(sc_s, output=l1_sc)
        axol.atomic.copy(hb_s, output=l1_hb)
        for _ in range(int(self.reps)):
            with A.Invoke(core=self.core):
                A.extern(
                    _INTRINSIC_NAME,
                    l1_x,
                    l1_sc,
                    l1_hb,
                    l1_out,
                    int(self.plane_bytes),
                    int(self.group),
                )
        axol.atomic.copy(l1_out, output=out_s)

    def emulate(self) -> None:  # type: ignore[override]
        ref = unpack_reference(
            np.asarray(self.x).reshape(-1).view(np.uint8),
            np.asarray(self.scales).reshape(-1).view(np.uint8),
            np.asarray(self.highbits).reshape(-1).view(np.uint8),
            int(self.plane_bytes),
            int(self.group),
        )
        np.copyto(np.asarray(self.output).reshape(-1).view(np.int16), ref)


q5k_unpack_rvv = register_op(
    Q5KUnpackRvv, "llm.q5k_unpack_rvv", generation=HardwareGeneration.EUROPA, atomic=False
)
