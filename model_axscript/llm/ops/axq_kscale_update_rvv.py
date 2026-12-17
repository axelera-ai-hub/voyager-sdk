#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Append this chunk's per-token K scales to the KV cache's scale slab (llm.axq_kscale_update_rvv).

``llm.axq_sdpa`` dequantizes the attention scores with a PER-CACHED-TOKEN K scale. A
per-CHANNEL scale cannot factor out of ``Q@K^T`` -- head_dim is the reduction axis -- but a
per-token one can, since ``S[i,j] *= sq[i]*sk[j]`` is an outer product over the two free
axes. That scale is a by-product of quantizing K per row and is unrecoverable from the int8
cache afterwards, so it has to live exactly as long as the K it belongs to.

Nothing in the existing cache can hold it. ``axol.core.update_kv_cache`` rejects any dtype
but int8x64, and its extern's argument list is positional and registered per hardware
generation in a SEPARATELY PACKAGED registry (installed into site-packages, so the source
tree is not even what runs) -- widening it would break every artifact already calling it.

So the K/V bulk keeps using ``update_kv_cache`` unchanged and this op writes the slab beside
it. It is an RVV kernel rather than a second DMA extern for three reasons, all of which the
kernel's own header records: the write offset is a RUNTIME value that
``atomic.strided_write`` cannot express; one scale is 4 bytes, so a decode write is 64-byte
aligned only 1 step in 16 and update_cache's DMA alignment assert would reject it; and
``dma_start`` is declared only in the OMEGA headers anyway.

The slab's layout is exactly what ``axq_sdpa``'s ``key_token_scale`` already reads: one f32
per token, packed PWORD per element, so the op's reshape to
``(batch, kv_heads, n_kv_tiles, kv_tile_blocks)`` is an identity view over this memory and
lane *j* of element *i* is token ``i*PWORD + j``. The values carry ``sk[token] * scale *
log2(e)`` -- the qk scale and the exp base folded in at quantize time, so axq_sdpa consumes
them with no further scaling.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from axelera.compiler.alto import script as A
from axelera.compiler.alto.axol import intrinsic_registry
from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgument, FunctionArgumentType
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
import numpy as np
from tvm import tir

from ._rvv import kernel_source, to_scalar

_INTRINSIC_NAME = "rvv_axq_kscale_update"
#: A batch of independent rows: slab h writes at lane h // per_lane of seq_pos.
_ROWS = "rvv_axq_kscale_update_rows"

_ARGUMENTS = [
    # ADDRESS, not DLTENSOR, for both slabs. A DLTENSOR carries its shape, which is
    # convenient, but it forced the whole slab through L1: the extern's DDR write is
    # only seen by the graph when the buffer is a NAMED kwarg of call_extern, and the
    # positional A.extern this used meant the write had to be an atomic.copy instead.
    # Those copies were whole-buffer, and a slab's per-head region is exactly ctx
    # float32s, so compact buffer allocation flattened them into an access of `ctx`
    # lanes, which wraps the int16 lane field at ctx 32768 and fails the build with
    # "lanes > 1 (-32768 vs. 1)". Passing addresses and the two extents explicitly is
    # what axq_vzero_tail_rvv already does, and it removes the round trip as well:
    # 512 KB of L1 and two 512 KB copies per layer per step at ctx 32k.
    FunctionArgument(name="upd", type=FunctionArgumentType.ADDRESS),
    FunctionArgument(name="full", type=FunctionArgumentType.ADDRESS),
    # ADDRESS, not DLTENSOR (uint64 is not a DLTENSOR dtype) and not UINT64 (that is a
    # baked compile-time constant): seq_pos is a RUNTIME value in a buffer.
    FunctionArgument(name="pos", type=FunctionArgumentType.ADDRESS),
    FunctionArgument(name="bh", type=FunctionArgumentType.UINT64),
    FunctionArgument(name="ctx_len", type=FunctionArgumentType.UINT64),
    FunctionArgument(name="cap", type=FunctionArgumentType.UINT64),
    FunctionArgument(name="lanes", type=FunctionArgumentType.UINT64),
    FunctionArgument(name="n_upd", type=FunctionArgumentType.UINT64),
]
for _name, _extra in (
    (_INTRINSIC_NAME, []),
    (_ROWS, [FunctionArgument(name="per_lane", type=FunctionArgumentType.UINT64)]),
):
    intrinsic_registry.set(
        name=_name,
        arguments=_ARGUMENTS + _extra,
        implementation=kernel_source(_name[4:] + "_rvv", "_had_quant_common", "_axq_kscale"),
    )


class AxQKScaleUpdateRvv(ScriptOp):
    """Write ``update_len`` per-token K scales into the slab at a runtime ``seq_pos``.

    ``ks_full`` is mutated IN PLACE and the op declares no output, so ``register_op`` returns
    None; the thin wrapper below returns it. That return is load-bearing rather than
    cosmetic: TVMScript names a buffer from its assignment target, and it is that name the
    kernel's ``state=frozenset({...})`` and ``graph_descriptor``'s ``"cache"`` classification
    key on.
    """

    ks_update = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(batch, kv_heads, cap) float32x64 -- act_had_quant_i8_rvv's `scales` "
        "output reshaped, i.e. ONE broadcast PWORD PER TOKEN. Lane 0 of the first "
        "`update_len` rows per (batch, kv_head) is what is written; the rest is slack. The "
        "two layouts deliberately differ -- the producer broadcasts so its scales can feed "
        "matmul_dpu_chain's row_params directly, the slab packs 64 tokens per PWORD so "
        "axq_sdpa's view is an identity reshape -- and the kernel bridges them with a "
        "strided gather of lane 0.",
    )
    ks_full = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(batch, kv_heads, ctx_blocks) float32x64 scale slab, mutated in place.",
    )
    seq_pos = Arg(
        tir.Buffer,
        description="Single-element uint64x64 buffer: the 0-indexed cache write offset. "
        "Same unified decode/prefill meaning as update_kv_cache's -- a single-token decode "
        "is just update_len == 1 at slot seq_pos. With a batch of rows, lane b is row b's "
        "own offset (as update_kv_cache reads it).",
    )
    update_len = Arg(
        int,
        kw=True,
        description="Tokens in this chunk. Must match the seq extent of the k_update that "
        "update_kv_cache is writing in the same step, or the slab desynchronises from the "
        "int8 K it describes.",
    )
    core = Arg(int | None, default=None, kw=True, description="Optional AI core to run on.")
    generation = Arg(
        HardwareGeneration | None, default=None, kw=True, description="Optional generation."
    )

    def validate(self) -> None:
        for name in ("ks_update", "ks_full"):
            buf = getattr(self, name)
            if buf.dtype != "float32x64":
                raise ValueError(f"{name} dtype must be 'float32x64', got '{buf.dtype}'")
            if len(buf.shape) < 2:
                raise ValueError(f"{name} must be at least 2-D, got {tuple(buf.shape)}")
        if len(self.ks_update.shape) != len(self.ks_full.shape) + 1:
            raise ValueError(
                f"ks_update must be one axis deeper than ks_full (the per-token PWORD): "
                f"{tuple(self.ks_update.shape)} vs {tuple(self.ks_full.shape)}"
            )
        if len(self.seq_pos.shape) != 1 or int(self.seq_pos.shape[0]) != 1:
            raise ValueError("seq_pos must be a single-element buffer")
        if self.seq_pos.dtype != "uint64x64":
            raise ValueError(f"seq_pos dtype must be 'uint64x64', got '{self.seq_pos.dtype}'")

        # ks_update is (batch, kv_heads, cap, PWORD) -- one broadcast row per token -- and
        # ks_full is (batch, kv_heads, ctx_blocks), so their leading axes sit at different
        # depths.
        lead_u = tuple(int(d) for d in self.ks_update.shape[:-2])
        lead_f = tuple(int(d) for d in self.ks_full.shape[:-1])
        if lead_u != lead_f:
            raise ValueError(
                f"ks_update and ks_full must agree on (batch, kv_heads): {lead_u} vs {lead_f}"
            )
        if int(self.ks_update.shape[-1]) != 1:
            raise ValueError(
                "ks_update's last axis must be 1 float32x64 -- act_had_quant_i8_rvv's "
                f"broadcast row scale, got {int(self.ks_update.shape[-1])}"
            )
        if self.update_len < 1:
            raise ValueError(f"update_len must be >= 1, got {self.update_len}")
        cap = int(self.ks_update.shape[-2])
        if self.update_len > cap:
            raise ValueError(
                f"update_len={self.update_len} exceeds ks_update's capacity of {cap} tokens"
            )
        if self.update_len > int(self.ks_full.shape[-1]) * PWORD:
            raise ValueError("update_len exceeds the slab's context length")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        return {}

    def implementation(self) -> None:
        # No L1 staging and no copies: the kernel writes the slab in DDR directly. That is
        # legal because `full` is a NAMED kwarg of call_extern -- which is what makes the
        # write visible to the graph, exactly as in axq_vzero_tail_rvv and update_kv_cache;
        # a bare positional A.extern would have it silently dropped, which is what forced
        # the round trip this replaces. The wrapper re-returning ks_full is what orders it.
        #
        # The extents the kernel used to read off the DLTENSOR shapes are passed explicitly
        # now, since an ADDRESS carries none.
        full_shape = tuple(int(s) for s in self.ks_full.shape)
        bh = int(np.prod(full_shape[:-1]))
        # A batch of one keeps the single-position intrinsic every shipped artifact calls.
        rows = {} if self._rows() == 1 else {"per_lane": full_shape[-2]}
        with A.script():
            with A.Invoke(core=self.core):
                A.call_extern(
                    "void",
                    _ROWS if rows else _INTRINSIC_NAME,
                    upd=self.ks_update,
                    full=self.ks_full,
                    pos=self.seq_pos,
                    bh=bh,
                    ctx_len=full_shape[-1] * PWORD,
                    cap=int(self.ks_update.shape[-2]),
                    lanes=PWORD,
                    n_upd=int(self.update_len),
                    **rows,
                )

    def _rows(self) -> int:
        """The batch: rows of independent sequences, each at its own lane of seq_pos."""
        return int(np.prod([int(d) for d in self.ks_full.shape[:-2]]))

    def emulate(self) -> None:  # type: ignore[override]
        """Mirror of the kernel: a flat per-token run into the slab at seq_pos.

        Flattens the leading (batch, kv_head) axes and the PWORD packing the same way the
        kernel does, because the slab is indexed by TOKEN -- a chunk may start and end
        mid-block, so the packing carries no meaning here.
        """
        # Emulation sees the lane axis materialized: the batch is what to_scalar leads with.
        rows = int(np.prod(to_scalar(self.ks_full).shape[:-2]))
        pos_lanes = np.asarray(self.seq_pos).reshape(-1)
        if rows == 1 and not np.all(pos_lanes == pos_lanes[0]):
            raise ValueError("All lanes of seq_pos must carry the same value")

        # As a numpy view the packed ks_update is (batch, kv_heads, cap, 1, PWORD): a
        # per-token row whose PWORD carries the same value in every lane. Take lane 0, which
        # is what the kernel's strided gather reads.
        upd = np.asarray(self.ks_update).astype(np.float32)
        full = to_scalar(self.ks_full)
        n = int(self.update_len)
        bh = int(np.prod(upd.shape[:-3]))
        flat_u = upd.reshape(bh, upd.shape[-3], -1)[:, :, 0]
        flat_f = full.reshape(bh, -1)
        per_lane = bh // rows
        for h in range(bh):  # slab h is row h // per_lane, at that row's lane
            pos = int(pos_lanes[h // per_lane])
            if pos < 0 or pos + n > flat_f.shape[-1]:
                raise ValueError(
                    f"Write of {n} scale(s) at offset {pos} overflows ctx={flat_f.shape[-1]}"
                )
            flat_f[h, pos : pos + n] = flat_u[h, :n]


_axq_kscale_update_rvv = register_op(
    AxQKScaleUpdateRvv,
    "llm.axq_kscale_update_rvv",
    generation=HardwareGeneration.EUROPA,
    atomic=False,
)


def axq_kscale_update_rvv(
    ks_update: tir.Buffer,
    ks_full: tir.Buffer,
    seq_pos: tir.Buffer,
    *,
    update_len: int,
    core: int | None = None,
    generation: HardwareGeneration | None = None,
) -> tir.Buffer:
    """Write the chunk's per-token K scales into the slab; returns the mutated slab.

    The op allocates no output, so ``register_op`` returns None. Returning ``ks_full`` here
    is what lets a caller write ``ks_out = axq_kscale_update_rvv(...)`` in ``main`` and have
    the parser name the buffer ``ks_out`` -- the name the kernel's ``state`` contract and the
    graph descriptor's persistent-cache classification both key on.
    """
    from .call_liveness import keep_live_after_call

    _axq_kscale_update_rvv(
        ks_update, ks_full, seq_pos, update_len=update_len, core=core, generation=generation
    )
    keep_live_after_call(ks_update)
    return ks_full
