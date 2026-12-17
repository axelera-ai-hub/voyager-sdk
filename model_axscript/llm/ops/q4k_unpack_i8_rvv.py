#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""GGUF Q4_K weight unpack to INT8 (llm.q4k_unpack_i8_rvv).

Emits ``floor((q - 8) * scf / 16)`` as int8 (-127..111) for the NATIVE int8 IMC, so no
int16 MVM support is required. Shares the N-major host packing contract with
``q4k_unpack_rvv`` -- see that module for the layout and why it is what keeps Q4_K at
4.25 bpw in DDR; only the output width and the scale encoding differ here.

THE CENTRING IS FREE. Pass the quants through ``pack_nibbles_centred`` (a XOR with 8)
before ``pack_planar``, and the kernel's existing ``& 0xF0`` / ``<< 4`` extracts yield
``(q - 8) * 16`` in two's complement; the only device change from an uncentred unpack is
``vmulhu`` -> ``vmulhsu``. Same instruction count, same operand count, same speed. It
matters because an uncentred unpack emits 0..126 and never uses the sign bit: a
32-weight sub-block gets a measured mean of 97 of the 254 int8 levels, against 183
centred.

CHOOSING BETWEEN THIS AND THE INT16 VARIANT
===========================================
* Speed: this one, by 1.59x -- 29.7 against 47.3 ns per KiB of packed input, i.e. 69.0
  against 43.3 Gweight/s per core. Half the output bytes for less VRF write traffic,
  and the VRF write port is what binds this machine.
* Accuracy: measured on real unsloth Q4_K (Qwen3.5-9B, ffn_down/gate/up, 5.1M weights)
  against a bf16 safetensors baseline, the centred int8 costs 0.04 pp -- 7.41% where the
  exact dequant gives 7.37%. Against the exact dequant alone it is 0.70%, exactly half
  the 1.40% an uncentred unpack gives, for the same instructions.
* At 20 GB/s/core of DDR, the op's own 4.25 bpw arrives at 37.6 Gweight/s, so the
  int16 kernel has 1.15x headroom over DDR and this one has 1.83x (1.94x once the
  activation-side min table pushes the stream to Q4_K's full 4.5 bpw). That spare RVV
  time is what lets other work co-schedule inside the DDR -> L1 -> unpack -> MVM
  pipeline.

HOST SCALE ENCODING
===================
For each super-block, let ``M`` be the max of its 8 six-bit sub-block scales. Ship

    scf[lane, sub-block] = round(sc * 254 / M)      # u8, <= 254
    D                    = d * 16 * M / 254         # replaces the fp16 super-block d

which ``derive_scales`` implements. A group (16 chunks) covers ONE sub-block per lane
and a super-block spans 8 consecutive groups, so ``M`` is a max over 8 groups for the
same lane. 254 is the largest multiplier keeping the output inside int8: the q=0 end is
-8 * 254 / 16 = -127.

The reconstruction is ``D*(W + 0.5) + (8*d*sc[j] - dmin*m[j])``. That second term is the
same per-(channel, sub-block) activation-side correction the Q4_K min already required;
centring changes its coefficient, not its shape or its cost.

The kernel truncates rather than rounds, so the weights carry a systematic -0.5 LSB
bias. It is a per-(channel, sub-block) constant times an activation sub-block sum --
the same shape as the per-32 min correction already in the design -- so the host folds
+0.5 LSB into that coefficient and only the unchanged rounding variance is left.

TWO FORMATS USE THIS OP
=======================
It emits ``floor((q-8) * scf / 16)`` from nibbles pre-XORed with 0x88, which serves both
GGUF Q4_K (``scf`` an approximate fixed-point scale, ``group=16``, still needs the
activation-side min correction) and the rotated symmetric int4 format (``scf = 16*c``,
``group=4``, exact and correction-free -- see ``rot_int4_rvv.py``, which is the host
encoder for it and carries the format's rationale).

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

_INTRINSIC_NAME = "rvv_q4k_unpack_i8"
_SCF_MAX = 254  # q=0 end is -8*254/16 = -127, the int8 floor

intrinsic_registry.set(
    name=_INTRINSIC_NAME,
    arguments=[
        FunctionArgument(name=n, type=FunctionArgumentType.DLTENSOR) for n in ("src", "scf", "dst")
    ]
    + [
        FunctionArgument(name="plane", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="group", type=FunctionArgumentType.UINT64),
    ],
    implementation=kernel_source("q4k_unpack_i8_rvv"),
)


def derive_scales(sc: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Q4_K 6-bit scales + fp16 d -> (scf u8, D fp32). ``sc`` is (super_blocks, 8)."""
    sc = np.asarray(sc, np.int32)
    m = np.maximum(sc.max(1, keepdims=True), 1)
    scf = np.rint(sc * float(_SCF_MAX) / m).astype(np.uint8)
    dd = np.asarray(d, np.float32) * 16.0 * m.ravel() / float(_SCF_MAX)
    return scf, dd.astype(np.float32)


def pack_nibbles_centred(q: np.ndarray) -> np.ndarray:
    """Q4_K quants 0..15 -> the biased form this kernel wants. Apply BEFORE pack_planar.

    XORing each nibble with 8 is what makes the centring free: the kernel's existing
    ``& 0xF0`` and ``<< 4`` then yield ``(q - 8) * 16`` directly in two's complement.
    """
    return np.asarray(q, np.uint8) ^ 8


def unpack_reference(
    packed: np.ndarray, scf: np.ndarray, plane_bytes: int, group: int = 16
) -> np.ndarray:
    """Numpy mirror: floor(signed(nibble*16) * scf / 256), the truncation included.

    ``packed`` is the XORed stream the device sees, so the two nibble extracts are
    already the centred quant; the multiply is signed-by-unsigned and the shift rounds
    toward -inf, which numpy's ``>>`` on signed integers also does.
    """
    p = np.asarray(packed, np.uint8).reshape(-1)
    s = np.asarray(scf, np.uint8).reshape(-1).astype(np.int32)
    out = np.empty(2 * p.size, np.int8)
    for chunk in range(p.size // plane_bytes):
        off = chunk * plane_bytes
        base = (chunk // group) * plane_bytes
        v = np.ascontiguousarray(p[off : off + plane_bytes])
        sb = s[base : base + plane_bytes]
        hi = (v & 0xF0).view(np.int8).astype(np.int32)
        lo = np.left_shift(v, 4, dtype=np.uint8).view(np.int8).astype(np.int32)
        out[2 * off : 2 * off + plane_bytes] = (hi * sb) >> 8
        out[2 * off + plane_bytes : 2 * off + 2 * plane_bytes] = (lo * sb) >> 8
    return out


class Q4KUnpackI8Rvv(ScriptOp):
    """floor(scf*q/16) -> int8. See the module docstring for the host contract."""

    x = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, blocks) int8x64 nibbles.")
    scales = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(rows, blocks // group) int8x64: u8 fixed-point scale, 4 frac bits.",
    )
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
        if tuple(int(s) for s in self.scales.shape) != want:
            raise ValueError(f"scales must be {want}, got {tuple(self.scales.shape)}")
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
        out_s = A.unpack(self.output, (rows, 2 * nb))
        l1_x = A.alloc_buffer((rows, nb), "int8", scope=A.L1)
        l1_sc = A.alloc_buffer((rows, nsc), "int8", scope=A.L1)
        l1_out = A.alloc_buffer((rows, 2 * nb), "int8", scope=A.L1)

        axol.atomic.copy(x_s, output=l1_x)
        axol.atomic.copy(sc_s, output=l1_sc)
        for _ in range(int(self.reps)):
            with A.Invoke(core=self.core):
                A.extern(
                    _INTRINSIC_NAME, l1_x, l1_sc, l1_out, int(self.plane_bytes), int(self.group)
                )
        axol.atomic.copy(l1_out, output=out_s)

    def emulate(self) -> None:  # type: ignore[override]
        ref = unpack_reference(
            np.asarray(self.x).reshape(-1).view(np.uint8),
            np.asarray(self.scales).reshape(-1).view(np.uint8),
            int(self.plane_bytes),
            int(self.group),
        )
        np.copyto(np.asarray(self.output).reshape(-1).view(np.int8), ref)


q4k_unpack_i8_rvv = register_op(
    Q4KUnpackI8Rvv,
    "llm.q4k_unpack_i8_rvv",
    generation=HardwareGeneration.EUROPA,
    atomic=False,
)
