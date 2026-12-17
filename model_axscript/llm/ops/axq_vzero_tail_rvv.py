#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Zero the V cache past the live length, to the end of the KV tile this call wrote into, or
of the context at a sequence start (slot 0).

``axq_sdpa`` stores P on the unsigned 255 grid as ``q - 128``, so a masked key contributes
``-128*V[r]`` to the P@V matmul regardless of the mask, and ``_flash_vsum``'s
``+128*sum_j V[j]`` cancels it. The cancellation is evaluated in float18, so it only holds
where the masked rows are ZERO: **V must be zero beyond the live length**.

A tile wholly beyond the live length has every key masked, so ``beta = exp2(tile_max -
m_new)`` underflows and annihilates its contribution: only the tile straddling the live end
matters. Decode never clears, so a sequence start clears what an earlier sequence wrote.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload"

from axelera.compiler.alto.axol import intrinsic_registry
from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgument, FunctionArgumentType
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, ScriptOp, register_op
from axelera.config import HardwareGeneration
import numpy as np
import axelera.compiler.alto.script as A
from tvm import tir

from ._rvv import kernel_source

_INTRINSIC_NAME = "rvv_axq_vzero_tail"
#: Rows of the zeros constant the DMA copies from, 128 KiB at head_dim 256.
_ZERO_ROWS = 512

intrinsic_registry.set(
    name=_INTRINSIC_NAME,
    arguments=[
        # ADDRESS, not DLTENSOR: the kernel writes DDR in place and does its own pointer
        # arithmetic, exactly as axol.core.update_kv_cache's `update_cache` does. seq_pos is
        # ADDRESS for the usual reason -- a RUNTIME value in a buffer, not a baked constant.
        FunctionArgument(name="v_full", type=FunctionArgumentType.ADDRESS),
        FunctionArgument(name="pos", type=FunctionArgumentType.ADDRESS),
        FunctionArgument(name="mask", type=FunctionArgumentType.ADDRESS),
        FunctionArgument(name="bh", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="head_dim", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="ctx_len", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="n_upd", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="tile_len", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="zero", type=FunctionArgumentType.ADDRESS),
        FunctionArgument(name="zero_bytes", type=FunctionArgumentType.UINT64),
    ],
    implementation=kernel_source("axq_vzero_tail_rvv", "_dma_common"),
)


class AxQVZeroTailRvv(ScriptOp):
    """Zero ``v_cache[live : end_of_tile)``. Mutates in place; declares no output."""

    v_cache = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(batch, kv_heads, ctx, head_dim/64) int8x64 V cache, IN PLACE.",
    )
    seq_pos = Arg(
        tir.Buffer,
        description="(1,) uint64x64, this call's 0-indexed cache write offset. Lane 0 is read.",
    )
    token_mask = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(1, ceil(update_len/64)) float32x64, 1.0 per REAL token slot. A padded "
        "final prefill chunk writes its pad rows into the cache like any other, "
        "so the live end is seq_pos + popcount(mask), not seq_pos + update_len.",
    )
    update_len = Arg(int, kw=True, description="Token SLOTS this call wrote (compile-time).")
    tile_len = Arg(
        int,
        kw=True,
        description="Consumer KV tile in TOKENS (kv_tile_blocks * 64). The zeroed run ends at "
        "the next multiple of this past the live length; at seq_pos 0, at the end of the "
        "context.",
    )
    core = Arg(int | None, default=None, kw=True, description="Optional AI core to run on.")
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        # 4-D at trace time -- the PWORD lane axis lives in the int8x64 dtype, not the
        # shape. emulate() sees the unpacked 5-D numpy view instead.
        shape = tuple(int(s) for s in self.v_cache.shape)
        if len(shape) != 4:
            raise ValueError(f"v_cache must be (b, kv, ctx, head_dim/{PWORD}), got {shape}")
        ctx_len = int(self.v_cache.shape[2])
        if self.tile_len <= 0 or ctx_len % self.tile_len:
            raise ValueError(f"tile_len {self.tile_len} must divide ctx {ctx_len}")
        if self.update_len <= 0 or self.update_len > ctx_len:
            raise ValueError(f"update_len {self.update_len} out of range for ctx {ctx_len}")
        if self.token_mask.dtype != "float32x64":
            raise ValueError(
                f"token_mask dtype must be 'float32x64', got '{self.token_mask.dtype}'"
            )
        if int(np.prod([int(d) for d in self.token_mask.shape])) * PWORD < self.update_len:
            raise ValueError(f"token_mask holds fewer than update_len={self.update_len} slots")

    def infer_outputs(self) -> dict:
        """No output: the cache is mutated in place. The wrapper re-returns it so the graph
        has something to order the DDR write against."""
        return {}

    def implementation(self) -> None:
        b, kv, ctx_len = (int(self.v_cache.shape[i]) for i in range(3))
        head_dim = int(self.v_cache.shape[3]) * PWORD
        zero = A.alloc_constant(
            np.zeros((_ZERO_ROWS, head_dim // PWORD, PWORD), np.int8), "int8x64", scope=A.DDR
        )
        with A.script():
            with A.Invoke(core=self.core):
                # call_extern with the buffer as a named kwarg, like update_kv_cache: that is
                # what lets the DDR write be seen, and the wrapper re-returning v_cache is
                # what orders it. A bare positional A.extern would have the write dropped.
                A.call_extern(
                    "void",
                    _INTRINSIC_NAME,
                    v_full=self.v_cache,
                    pos=self.seq_pos,
                    mask=self.token_mask,
                    bh=b * kv,
                    head_dim=head_dim,
                    ctx_len=ctx_len,
                    n_upd=self.update_len,
                    tile_len=self.tile_len,
                    zero=zero[0, 0],
                    zero_bytes=_ZERO_ROWS * head_dim,
                )

    def emulate(self) -> None:  # type: ignore[override]
        v = np.asarray(self.v_cache)
        pos = int(np.asarray(self.seq_pos).reshape(-1)[0])
        ctx_len = v.shape[2]
        n_upd = int(self.update_len)
        n_real = min(int(np.count_nonzero(np.asarray(self.token_mask).reshape(-1)[:n_upd])), n_upd)
        live = min(pos + n_real, ctx_len)
        # Up to the tile end of what this call WROTE, not of the live end: the pad rows sit
        # between the two, and a tile holding one live key is not beta-annihilated.
        end = min(-(-(pos + n_upd) // int(self.tile_len)) * int(self.tile_len), ctx_len)
        end = end if pos else ctx_len  # a sequence start: the whole context
        if end > live:
            v[:, :, live:end] = 0


_axq_vzero_tail_rvv = register_op(
    AxQVZeroTailRvv,
    "llm.axq_vzero_tail_rvv",
    generation=HardwareGeneration.EUROPA,
    atomic=False,
)


def axq_vzero_tail_rvv(v_cache, seq_pos, token_mask, **kwargs):
    """Zero V past the live length; returns ``v_cache`` so the graph orders the write."""
    from .call_liveness import keep_live_after_call

    _axq_vzero_tail_rvv(v_cache, seq_pos, token_mask, **kwargs)
    keep_live_after_call(token_mask)
    return v_cache
