#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Blockwise orthonormal Hadamard rotation on RVV (llm.had_rotate_rvv).

    y = H_block x / sqrt(block), independently per block along the last axis

The bare rotation, with nothing fused to it. Every other rotate on the device is welded to
a quantize -- ``act_had_quant_i8_rvv``, ``rms_norm_had_quant_i8_rvv``,
``axq_attn_prep_rvv`` -- because that is where AxQ needs it. This one exists for the case
where the rotation is worth applying to a tensor whose quantizer belongs to somebody else.

WHY THE LINEAR-ATTENTION LAYER NEEDS IT
=======================================
The gated-DeltaNet chunk algebra sends its two Gram matmuls (K@K^T and Q@K^T) through the
int8 IMC, and ``imc_mm_int8`` quantizes with a plain per-row/per-column absmax. Measured
against fp on real Qwen3.5-2B activations, that single step is the LARGEST error term in
the whole layer -- larger than the four AxQ8 projections' weights and activations together
(1.7-2.5% of the layer's contribution against 1.9-2.3%), because the recurrence it feeds
accumulates rather than averages.

A Hadamard along the head dim fixes what an absmax cannot: it equalises the rows, so the
absmax stops being set by one dominant component. And it is FREE, in the exact sense the
Q/K rotation is free in full attention -- the head dim is the reduction axis of both Grams,
so ``(QH)(KH)^T = QK^T``, and the recurrent state is built from K and read by Q, so a
rotation applied to both cancels there too. Nothing downstream un-rotates, and the state
may be carried rotated across chunks and between prefill and decode. Host-measured at
55-67% off the Gram's own error and 23-27% off the whole layer's.

It goes in BEFORE the L2-norm, which is where the unnormalised-Hadamard bookkeeping that
the AxQ weight path carries (``axq_mlp.NORM``) disappears entirely: whatever constant the
rotation scales the row by, the norm that follows divides it straight back out.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from axelera.compiler.alto import script as A
import axelera.compiler.alto.axol as axol
from axelera.compiler.alto.axol import intrinsic_registry
from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgument, FunctionArgumentType
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
import numpy as np
from tvm import tir

from ._rvv import kernel_source, shard_bands, to_scalar, unpacked_shape

_INTRINSIC_NAME = "rvv_had_rotate"

intrinsic_registry.set(
    name=_INTRINSIC_NAME,
    arguments=[
        FunctionArgument(name="x", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="y", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="block", type=FunctionArgumentType.UINT64),
    ],
    implementation=kernel_source("had_rotate_rvv", "_had_quant_common"),
)


class HadRotateRvv(ScriptOp):
    """Orthonormal Hadamard along the last axis, in blocks. See the module docstring."""

    x = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, kblocks) float32x64.")
    block = Arg(
        int,
        default=256,
        kw=True,
        description="Rotation block, a power of two dividing the row width.",
    )
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(rows, kblocks) float32x64.",
    )
    core = Arg(int | None, default=None, kw=True, description="Optional AI core to run on.")
    cores = Arg(
        int | tuple[int, ...] | None,
        default=None,
        kw=True,
        description="AI cores to distribute the ROWS across (int -> 0..n-1, tuple -> ids, "
        "None/<=1 -> single core). Rows are independent here, so each core owns a "
        "contiguous band and there is nothing to exchange between them.",
    )
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        shape = tuple(int(s) for s in self.x.shape)
        if len(shape) != 2:
            raise ValueError(f"x must be (rows, blocks) lane-packed, got {shape}")
        if self.x.dtype != "float32x64":
            raise ValueError(f"x dtype must be 'float32x64', got '{self.x.dtype}'")
        b = int(self.block)
        if b < 2 or b & (b - 1):
            raise ValueError(f"block must be a power of two, got {b}")
        _, k = unpacked_shape(shape)
        if k % b:
            raise ValueError(f"row width {k} must be a multiple of the block {b}")
        if b > 1024:
            raise ValueError(
                f"block {b} exceeds the 1024-lane vector; the butterfly's "
                "partners would leave the register"
            )

    def infer_outputs(self) -> dict[str, BufferInfo]:
        return {
            "output": BufferInfo(
                shape=tuple(int(s) for s in self.x.shape), dtype=self.x.dtype, scope=self.x.scope()
            )
        }

    def implementation(self) -> None:
        rows, _ = unpacked_shape(tuple(int(s) for s in self.x.shape))
        shard_bands(self.cores, rows, self.core, self._emit_rows)

    def _emit_rows(self, lo: int, hi: int, core) -> None:
        """Emit rows [lo, hi) on ``core``."""
        rows, k = unpacked_shape(tuple(int(s) for s in self.x.shape))
        band = hi - lo
        x_s = A.unpack(self.x, (rows, k))
        out_s = A.unpack(self.output, (rows, k))
        # ONE staging buffer, rotated in place: the kernel loads a vector, rotates it and
        # stores it back at the same offset, so aliasing input and output is safe. It is
        # also what makes the op correct -- with two L1 buffers the allocator overlapped
        # them, and a chunk written through the output view clobbered input a later chunk
        # had not read yet (the leading three quarters of each row came out right and the
        # last quarter was the output's own first quarter).
        l1_x = A.alloc_buffer((band, k), "float32", scope=A.L1)

        # Every block is rotated independently and a row tile spans whole rows, so every
        # tile is contiguous -- required, as cfunc_dltensor_t has no strides. A.tiles()'s
        # Ramp is 0-based whatever the band, so the band-sized L1 buffer takes it directly
        # and the full-height sources take one shifted by lo -- see deltanet_step_rvv.
        with A.tiles(band) as tile:
            src = tir.Ramp(tile.base + lo, tile.stride, tile.lanes)
            axol.atomic.copy(x_s.tile(src, dim=0), output=l1_x.tile(tile, dim=0))
            with A.Invoke(core=core):
                A.extern(
                    _INTRINSIC_NAME,
                    l1_x.tile(tile, dim=0),
                    l1_x.tile(tile, dim=0),
                    int(self.block),
                )
            axol.atomic.copy(l1_x.tile(tile, dim=0), output=out_s.tile(src, dim=0))

    def emulate(self) -> None:  # type: ignore[override]
        from .rot_int4_rvv import rotate

        x = to_scalar(self.x).astype(np.float64)
        np.copyto(to_scalar(self.output), rotate(x, int(self.block)).astype(np.float32))


had_rotate_rvv = register_op(
    HadRotateRvv, "llm.had_rotate_rvv", generation=HardwareGeneration.EUROPA, atomic=False
)
