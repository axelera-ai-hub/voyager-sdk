#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""GGUF Q4_K weight unpack with the per-sub-block scale folded in (llm.q4k_unpack_rvv).

Emits ``out = sc * q`` as int16 per weight, where ``q`` is the unsigned 4-bit Q4_K quant
(0..15) and ``sc`` its 6-bit sub-block scale (0..63), so values span 0..945. Runs at
21.7 GB/s of packed input per core, L1 -> L1, on Europa (see the .c file for how).
``q4k_unpack_i8_rvv`` emits centred int8 from the same packed stream at 34.5 GB/s for
0.04 pp more weight error; prefer it unless the MVM needs int16 weights.

Q4_K background (verified against gguf 0.19.0, ``quants.py::Q4_K``): a 144-byte
super-block holds 256 weights as ``d`` (fp16), ``dmin`` (fp16), ``scales[12]`` (8x 6-bit
scale + 8x 6-bit min), ``qs[128]``, dequantising to ``w = d*sc[j]*q - dmin*m[j]`` over 8
sub-blocks of 32. Of those terms, this op folds ONLY ``sc[j]*q``:

* ``d`` and ``dmin`` are per-256 multipliers on whole K runs; they ride past the MVM and
  are resolved in its dequant, like every per-channel scale today.
* ``m[j]`` is additive: its contribution to output n is
  ``-dmin[n] * sum_j m[n,j] * S[j]`` with ``S[j] = sum_{k in sub-block j} a[k]`` -- per-32
  activation sums, an (N x K/32) correction matvec on the activation side.
* ``sc[j]`` is multiplicative INSIDE the K reduction and varies per output channel, so it
  can ride along with neither the activations nor the post-MVM dequant. It must be folded
  into the weight, which is why the output is int16: 0..945 needs 10 bits.

HOST PACKING CONTRACT
=====================
The op does not read raw Q4_K super-blocks -- they interleave 16 metadata bytes into
every 144, which no flat vector loop can skip. The host packer (which already owns the
weight layout for the MVM) must produce two DDR streams per weight tile, in an N-MAJOR
("transposed") layout: **a lane is an output channel**, and successive chunks walk
positions within one 32-weight sub-block.

1. **Packed stream** (uint8, one byte per two weights): decode each super-block's
   ``qs`` nibbles and ``scales`` field (the 6-bit EEAAAAAA packing; see
   ``gguf.quants.Q4_K.get_scale_min``). With plane size P bytes and group size G, chunk
   k byte i carries the weights whose products land at output elements ``k*2P + i``
   (its HIGH nibble) and ``k*2P + P + i`` (its LOW nibble). Lane i is output channel i;
   the G chunks of a group cover the 2G = 32 positions of one sub-block.
2. **Scale stream** (uint8, one byte per lane per group = 1/G of the packed stream):
   byte i of a group's vector is the 6-bit ``sc`` of channel i for that group's
   sub-block, shared by every weight the group unpacks for that channel. Two
   constraints follow: the two weights of a packed byte share a sub-block, and all G
   chunks of a group belong to one sub-block. ``pack_planar()`` enforces both.
3. **Padding**: for the fast path, pad both streams to a multiple of ``G * plane_bytes``
   (zeros are fine; the padded products are garbage the consumer never reads). Unpadded
   or small tiles still work, ~10% slower, through the generic path.
4. **Alignment**: both streams and the output are DMA'd into L1 by the caller as usual;
   no additional alignment beyond the framework's PWORD blocking is needed.

DDR FOOTPRINT: 4 bits per weight of nibbles plus 0.25 bits of scales = **4.25 bpw**,
against Q4_K's native 4.5. The N-major layout is what makes that possible: because the
scale is constant across a group, it is loaded once per G chunks instead of once per
chunk, so it can be shipped at native density with no on-device expansion. (A K-major
layout needs a per-lane scale every chunk; replicating it in DDR costs 4 bits/weight --
8.125 bpw total, no better than int8 weights -- and expanding it on device instead
costs ~54% kernel time, both measured. Hoisting it is strictly better than either: it
is also ~9% FASTER than the replicated form, since the inner loop loses a load.)

``group`` is fixed by the format (16 for Q4_K). ``plane_bytes`` defaults to 2048 = Europa's e8m4 VLMAX (VLEN/2). It is a LAYOUT
parameter baked into the packed artifact: the kernel requests exactly this vector
length, so artifacts stay valid (via the generic path) on hardware with a different
VLMAX, but repacking to the native plane is what restores the fast path.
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

_INTRINSIC_NAME = "rvv_q4k_unpack"

intrinsic_registry.set(
    name=_INTRINSIC_NAME,
    arguments=[
        FunctionArgument(name="src", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="sc", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="dst", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="plane", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="group", type=FunctionArgumentType.UINT64),
    ],
    implementation=kernel_source("q4k_unpack_rvv"),
)


def pack_planar(
    q: np.ndarray, sc_per_weight: np.ndarray, plane_bytes: int = 2048, group: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Host-side packer: weights in OUTPUT order -> (packed bytes, scale bytes).

    ``q``: uint8 array of 4-bit quants (0..15), flat, in the order the unpacked int16
    tile must come out in, padded by the caller to a multiple of ``2 * group *
    plane_bytes`` weights. ``sc_per_weight``: the 6-bit sub-block scale of each weight,
    same shape. Enforces both constraints that let one scale vector serve a whole group.
    """
    q = np.asarray(q, dtype=np.uint8).reshape(-1)
    sc = np.asarray(sc_per_weight, dtype=np.uint8).reshape(-1)
    if q.shape != sc.shape:
        raise ValueError(f"q {q.shape} and sc_per_weight {sc.shape} must match")
    span = 2 * group * plane_bytes
    if q.size % span:
        raise ValueError(f"pad to a multiple of {span} weights (one scale group)")
    if q.max(initial=0) > 15 or sc.max(initial=0) > 63:
        raise ValueError("q must be 4-bit and sc 6-bit")
    # (groups, chunks, plane) per nibble: axis 2 is the hi/lo plane split.
    qg = q.reshape(-1, group, 2, plane_bytes)
    sg = sc.reshape(-1, group, 2, plane_bytes)
    packed = ((qg[:, :, 0, :] << 4) | qg[:, :, 1, :]).reshape(-1)
    if not np.array_equal(sg[:, :, 0, :], sg[:, :, 1, :]):
        raise ValueError(
            "pairing constraint violated: output positions o and o+plane must share a "
            "sub-block scale -- adjust the layout permutation"
        )
    vec = sg[:, 0, 0, :]
    if not np.array_equal(np.broadcast_to(vec[:, None, :], sg[:, :, 0, :].shape), sg[:, :, 0, :]):
        raise ValueError(
            f"group constraint violated: all {group} chunks of a group must share one "
            "sub-block per lane -- adjust the layout permutation"
        )
    return packed, vec.reshape(-1)


def unpack_reference(
    packed: np.ndarray, scales: np.ndarray, plane_bytes: int, group: int = 16
) -> np.ndarray:
    """Numpy mirror of the kernel, tail behaviour included. Returns int16."""
    p = np.asarray(packed, dtype=np.uint8).reshape(-1)
    s = np.asarray(scales, dtype=np.uint8).reshape(-1)
    out = np.empty(2 * p.size, np.uint16)
    for chunk, off in enumerate(range(0, p.size, plane_bytes)):
        n = plane_bytes  # whole groups are guaranteed by the contract, so every chunk is full
        base = (chunk // group) * plane_bytes
        c = p[off : off + n].astype(np.uint16)
        csc = s[base : base + n].astype(np.uint16)
        out[2 * off : 2 * off + n] = (c >> 4) * csc
        out[2 * off + n : 2 * off + 2 * n] = (c & 0x0F) * csc
    return out.view(np.int16)


class Q4KUnpackRvv(ScriptOp):
    """sc * q -> int16, per-chunk planar. See the module docstring for the contract."""

    x = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(rows, blocks) int8x64: packed nibbles, host contract above.",
    )
    scales = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(rows, blocks // group) int8x64: one 6-bit scale per lane per group.",
    )
    output = Arg(
        tir.Buffer | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(rows, 4*blocks) int8x64 carrying the int16 products (int16x64 is "
        "not a legal buffer dtype; same bytes).",
    )
    plane_bytes = Arg(
        int,
        default=2048,
        kw=True,
        description="Planar layout granularity in bytes; must match the host packing.",
    )
    group = Arg(
        int,
        default=16,
        kw=True,
        description="Chunks sharing one scale vector. 16 for Q4_K (32-weight sub-blocks "
        "at 2 weights per byte); it is a property of the format, not a tuning knob.",
    )
    reps = Arg(
        int,
        default=1,
        kw=True,
        description="Profiling aid: emit the extern this many times over the same L1 "
        "buffers. (reps=n+1)-(reps=n) is one kernel call with no DMA in it, which is "
        "the only unbiased way to time this op -- an empty-kernel control lets the "
        "input and output DMAs overlap and overstates the kernel by ~1.5x. Leave at 1.",
    )
    core = Arg(int | None, default=None, kw=True, description="AI core to run on.")
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        shape = tuple(int(s) for s in self.x.shape)
        if len(shape) != 2:
            raise ValueError(f"x must be (rows, blocks), got {shape}")
        if self.x.dtype != "int8x64" or self.scales.dtype != "int8x64":
            raise ValueError("x and scales must be int8x64")
        g = int(self.group)
        if g < 2 or g % 2 or shape[1] % g:
            raise ValueError(f"group={g} must be even and divide blocks={shape[1]}")
        want = (shape[0], shape[1] // g)
        if tuple(int(s) for s in self.scales.shape) != want:
            raise ValueError(f"scales must be {want}, got {tuple(self.scales.shape)}")
        plane = int(self.plane_bytes)
        if plane <= 0 or plane % PWORD:
            raise ValueError(f"plane_bytes must be a positive multiple of {PWORD}")
        # A group's scale vector covers `plane` lanes, so a partial group would leave it
        # short; the host contract requires padding to whole groups.
        total = shape[0] * shape[1] * PWORD
        if total % (g * plane):
            raise ValueError(
                f"{total} packed bytes must be a multiple of group*plane_bytes "
                f"({g * plane}); pad the tile"
            )
        # TVM's Ramp lane field is int16; the unpacked views below stay under it per dim.
        if shape[1] * PWORD * 4 >= 32768:
            raise ValueError(f"blocks={shape[1]} overflows the int16 lane field; add rows")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        rows, blocks = (int(s) for s in self.x.shape)
        return {
            "output": BufferInfo(shape=(rows, 4 * blocks), dtype="int8x64", scope=self.x.scope())
        }

    def implementation(self) -> None:
        rows, blocks = (int(s) for s in self.x.shape)
        nbytes = blocks * PWORD
        nsc = nbytes // int(self.group)

        x_s = A.unpack(self.x, (rows, nbytes))
        sc_s = A.unpack(self.scales, (rows, nsc))
        out_s = A.unpack(self.output, (rows, 4 * nbytes))
        l1_x = A.alloc_buffer((rows, nbytes), "int8", scope=A.L1)
        l1_sc = A.alloc_buffer((rows, nsc), "int8", scope=A.L1)
        l1_out = A.alloc_buffer((rows, 4 * nbytes), "int8", scope=A.L1)

        # One invoke over the whole tile: the kernel is a flat pass whose software
        # pipeline works best uninterrupted, and per-tile sharding across cores is the
        # caller's job (a tile lives inside one core's matmul pipeline).
        axol.atomic.copy(x_s, output=l1_x)
        axol.atomic.copy(sc_s, output=l1_sc)
        for _ in range(int(self.reps)):
            with A.Invoke(core=self.core):
                A.extern(
                    _INTRINSIC_NAME,
                    l1_x,
                    l1_sc,
                    l1_out,
                    int(self.plane_bytes),
                    int(self.group),
                )
        axol.atomic.copy(l1_out, output=out_s)

    def emulate(self) -> None:  # type: ignore[override]
        packed = np.asarray(self.x).reshape(-1).view(np.uint8)
        scales = np.asarray(self.scales).reshape(-1).view(np.uint8)
        ref = unpack_reference(packed, scales, int(self.plane_bytes), int(self.group))
        np.copyto(np.asarray(self.output).reshape(-1).view(np.int16), ref)


q4k_unpack_rvv = register_op(
    Q4KUnpackRvv, "llm.q4k_unpack_rvv", generation=HardwareGeneration.EUROPA, atomic=False
)
