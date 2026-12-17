#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Per-KV-tile column sums of the V cache (llm.axq_vsum_update_rvv).

``axq_sdpa``'s 255-level P needs each KV tile's own V column sums; the kernel header says why
they are accumulated in a pass of their own from the rows on their way into the cache.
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

from ._rvv import kernel_source, to_scalar, unpacked_shape

#: Tokens per state slot. FIXED, and one PWORD because kv_tile is always
#: kv_tile_blocks * PWORD -- so 64 divides every tiling the auto-tiler can pick.
SLOT_TOKENS = PWORD

#: Europa L1 per core: the peak live set the compiler holds one graph to.
L1_BYTES = 4 * 1024 * 1024


def vsum_head_groups(
    *,
    kv_heads: int,
    n_slots: int,
    hd_blocks: int,
    update_len: int,
    out_blocks_per_head: int,
    undo_rows: int,
    budget: int = L1_BYTES,
    batch: int = 1,
    cap: int | None = None,
) -> int:
    """How many kv-head groups the op streams its L1 working set in; 1 while all of it fits.

    The single pass holds the whole slab (``batch x kv_heads x n_slots`` int32 rows), the
    per-tile means, a verify's undo rows and, past one row, every one of the ``cap`` V rows it
    is given (``update_len`` by default) in L1 at once. That grows with the context: at 4 kv
    heads of head_dim 256 it is 2 MiB of slab at 32768 and 4 MiB at 65536. Where it fits it
    stays one pass, so a graph that compiled before compiles to the same program. Otherwise the
    fewest groups (a divisor of ``kv_heads``) whose own set fits, only the ``update_len`` new
    rows then copied per group. Counts are in PWORD blocks: ``out_blocks_per_head`` is one
    head's float32 means, ``undo_rows`` the verify's undo rows (0 outside a verify).
    """
    word = 4 * PWORD  # bytes in one int32x64 / float32x64 block
    state = word * (n_slots * hd_blocks + out_blocks_per_head + undo_rows * hd_blocks)
    rows = update_len * hd_blocks * PWORD  # int8 update rows, per head
    given = (update_len if cap is None else cap) * hd_blocks * PWORD
    heads = batch * kv_heads  # (sequence, kv head) pairs, each with its own slab
    if heads * state + (heads * given if update_len > 1 else 0) <= budget:
        return 1
    for groups in range(2, kv_heads + 1):
        if kv_heads % groups == 0 and batch * (kv_heads // groups) * (state + rows) <= budget:
            return groups
    raise ValueError(
        f"axq_vsum_update_rvv: the column-sum slab of one kv head ({n_slots} slots of "
        f"{hd_blocks * PWORD} channels, {state + rows} bytes with its means, undo and update "
        f"rows) does not fit the {budget} bytes of L1, even one kv head at a time"
    )


_INTRINSIC_NAME = "rvv_axq_vsum_update"
_VERIFY = "rvv_axq_vsum_verify"
#: One row of a batch of independent sequences, at its own lane of seq_pos.
_LANE = "rvv_axq_vsum_update_lane"

_ARGUMENTS = [
    FunctionArgument(name="upd", type=FunctionArgumentType.DLTENSOR),
    FunctionArgument(name="full", type=FunctionArgumentType.DLTENSOR),
    # ADDRESS, not DLTENSOR (uint64 is not a DLTENSOR dtype) and not UINT64 (that is a
    # baked compile-time constant): seq_pos is a RUNTIME value in a buffer.
    FunctionArgument(name="pos", type=FunctionArgumentType.ADDRESS),
    FunctionArgument(name="mask", type=FunctionArgumentType.ADDRESS),
    FunctionArgument(name="vscale", type=FunctionArgumentType.DLTENSOR),
    FunctionArgument(name="vmean", type=FunctionArgumentType.DLTENSOR),
    FunctionArgument(name="n_upd", type=FunctionArgumentType.UINT64),
    FunctionArgument(name="tlen", type=FunctionArgumentType.UINT64),
]
for _name, _extra in (
    (_INTRINSIC_NAME, []),
    (
        _VERIFY,
        [
            FunctionArgument(name="undo", type=FunctionArgumentType.DLTENSOR),
            FunctionArgument(name="slot", type=FunctionArgumentType.ADDRESS),
        ],
    ),
    (_LANE, [FunctionArgument(name="lane", type=FunctionArgumentType.UINT64)]),
):
    intrinsic_registry.set(
        name=_name,
        arguments=_ARGUMENTS + _extra,
        implementation=kernel_source(_name[4:] + "_rvv", "_had_quant_common", "_axq_vsum"),
    )


class AxQVSumUpdateRvv(ScriptOp):
    """Accumulate ``update_len`` new V rows into their KV tiles' column sums.

    ``vsum`` is mutated IN PLACE and the op declares no output, so ``register_op`` returns
    None and the thin wrapper below returns the buffer. That return is load-bearing:
    TVMScript names a buffer from its assignment target, and it is that name the kernel's
    ``state=frozenset({...})`` and the descriptor's cache classification key on.
    """

    v_update = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(batch, kv_heads, cap, hd_blocks) int8x64, this step's V.",
    )
    vsum = Arg(
        tir.Buffer,
        description="(batch, kv_heads, n_slots, hd_blocks) int32x64, in place. "
        "One slot is SLOT_TOKENS tokens, independent of the consumer.",
    )
    v_scale = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(hd_blocks,) float32x64 per-channel V dequant scale.",
    )
    seq_pos = Arg(
        tir.Buffer,
        description="(1,) uint64x64: tokens already cached; with a batch of rows, lane b is "
        "row b's (as update_kv_cache reads it).",
    )
    token_mask = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(1, ceil(update_len/64)) float32x64, 1.0 per REAL token "
        "slot. A padded chunk's pad rows must enter neither the "
        "sums nor the counts they are divided by.",
    )
    update_len = Arg(int, kw=True, description="New row SLOTS this step, pad included.")
    tile_len = Arg(int, kw=True, description="Tokens per KV tile; axq_sdpa's own tiling.")
    n_tiles = Arg(int, kw=True, description="Tiles the consumer reads; ceil(ctx / tile_len).")
    undo = Arg(
        tir.Buffer | None,
        default=None,
        kw=True,
        description="A verify's (rows >= update_len, batch, kv_heads, hd_blocks) "
        "int32x64, in place: row r is the V of rows r.. in r's slot. The "
        "next call starts at the previous one's row undo_slot and takes "
        "that row's out of the slab first, which drops the rows it rejected.",
    )
    undo_slot = Arg(
        tir.Buffer | None,
        default=None,
        kw=True,
        description="(1,) int32x64: the previous call's first dropped row, -1 none.",
    )
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(batch, kv_heads, n_tiles, hd_blocks) float32x64. A "
        "verify's (batch, kv_heads, n_tiles, update_len, 2 * "
        "hd_blocks): each row's own, then its column sum itself.",
    )
    core = Arg(int | None, default=None, kw=True, description="Optional AI core to run on.")
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        if self.v_update.dtype != "int8x64":
            raise ValueError(f"v_update dtype must be 'int8x64', got '{self.v_update.dtype}'")
        if self.vsum.dtype != "int32x64":
            raise ValueError(f"vsum dtype must be 'int32x64', got '{self.vsum.dtype}'")
        if self.v_scale.dtype != "float32x64":
            raise ValueError(f"v_scale dtype must be 'float32x64', got '{self.v_scale.dtype}'")
        if len(self.v_update.shape) != len(self.vsum.shape):
            raise ValueError(
                f"v_update {tuple(self.v_update.shape)} and vsum "
                f"{tuple(self.vsum.shape)} must have the same rank"
            )
        lead_u = tuple(int(d) for d in self.v_update.shape[:-2])
        lead_v = tuple(int(d) for d in self.vsum.shape[:-2])
        if lead_u != lead_v:
            raise ValueError(
                f"v_update and vsum must agree on (batch, kv_heads): " f"{lead_u} vs {lead_v}"
            )
        if int(self.v_update.shape[-1]) != int(self.vsum.shape[-1]):
            raise ValueError(
                "v_update and vsum must agree on hd_blocks: "
                f"{int(self.v_update.shape[-1])} vs {int(self.vsum.shape[-1])}"
            )
        if len(self.seq_pos.shape) != 1 or int(self.seq_pos.shape[0]) != 1:
            raise ValueError("seq_pos must be a single-element buffer")
        if self.seq_pos.dtype != "uint64x64":
            raise ValueError(f"seq_pos dtype must be 'uint64x64', got '{self.seq_pos.dtype}'")
        if self.token_mask.dtype != "float32x64":
            raise ValueError(
                f"token_mask dtype must be 'float32x64', got '{self.token_mask.dtype}'"
            )
        if int(np.prod([int(d) for d in self.token_mask.shape])) * PWORD < self.update_len:
            raise ValueError(f"token_mask holds fewer than update_len={self.update_len} slots")
        if (self.undo is None) != (self.undo_slot is None):
            raise ValueError("undo and undo_slot come together (a verify)")
        if self.undo is not None and int(self.undo.shape[0]) < self.update_len:
            raise ValueError(f"undo needs a row per update row ({self.update_len})")
        if self.update_len < 1:
            raise ValueError(f"update_len must be >= 1, got {self.update_len}")
        if self.update_len > int(self.v_update.shape[-2]):
            raise ValueError(
                f"update_len={self.update_len} exceeds v_update's capacity "
                f"of {int(self.v_update.shape[-2])} tokens"
            )
        if self.tile_len < 1 or self.tile_len % SLOT_TOKENS:
            raise ValueError(
                f"tile_len must be a positive multiple of {SLOT_TOKENS} "
                f"(the state's slot), got {self.tile_len}"
            )
        if self.n_tiles < 1:
            raise ValueError(f"n_tiles must be >= 1, got {self.n_tiles}")
        if self._rows() > 1:
            if self.undo is not None:
                raise ValueError(
                    f"a verify's undo belongs to one sequence; a batch of {self._rows()} "
                    "independent rows has none"
                )
            if len(self.vsum.shape) != 4 or int(self.v_update.shape[-2]) != self.update_len:
                raise ValueError(
                    "a batch of rows takes (batch, kv_heads, update_len, hd_blocks) V rows "
                    f"and a 4-D slab, got {tuple(self.v_update.shape)} and "
                    f"{tuple(self.vsum.shape)}"
                )

    def _rows(self) -> int:
        """The batch: independent sequences, each at its own lane of seq_pos."""
        heads_axis = len(self.vsum.shape) - 3  # (batch, kv_heads, n_slots, hd_blocks)
        return int(np.prod([int(d) for d in self.vsum.shape[:heads_axis]]))

    def infer_outputs(self) -> dict[str, BufferInfo]:
        verify = self.undo is not None
        rows = (int(self.update_len),) * verify
        shape = tuple(int(d) for d in self.vsum.shape[:-2]) + (
            int(self.n_tiles),
            *rows,
            int(self.vsum.shape[-1]) * (1 + verify),
        )
        return {"output": BufferInfo(shape=shape, dtype="float32x64", scope=self.vsum.scope())}

    def implementation(self) -> None:
        # The slab round-trips through L1 rather than being written in DDR by the kernel:
        # a DDR write from the extern is silently DROPPED, because FunctionArgument carries
        # no direction and A.extern is a bare void call, so nothing tells the graph the
        # buffer was written. Every in-place-state RVV op here works the same way -- the
        # extern mutates L1 and an atomic.copy carries it back, and it is that copy the
        # graph orders against. Both copies are WHOLE-buffer, so neither needs the runtime
        # offset atomic.strided_write cannot express; only the kernel's own pointer
        # arithmetic does, and that is interior to the invoke.
        if self._rows() > 1:
            self._per_row()
            return
        groups = self._head_groups()
        if groups > 1:
            self._grouped(groups)
            return
        upd_shape = unpacked_shape(tuple(int(s) for s in self.v_update.shape))
        sum_shape = unpacked_shape(tuple(int(s) for s in self.vsum.shape))
        mean_shape = unpacked_shape(tuple(int(s) for s in self.output.shape))
        upd = A.unpack(self.v_update, upd_shape)
        if self.update_len > 1:  # a chunk's rows into L1: the kernel's DDR loads miss per line
            l1_upd = A.alloc_buffer(upd_shape, "int8", scope=A.L1)
            axol.atomic.copy(upd, output=l1_upd, core=self.core)
            upd = l1_upd
        full = A.unpack(self.vsum, sum_shape)
        out = A.unpack(self.output, mean_shape)
        l1_full = A.alloc_buffer(sum_shape, "int32", scope=A.L1)
        l1_mean = A.alloc_buffer(mean_shape, "float32", scope=A.L1)
        axol.atomic.copy(full, output=l1_full, core=self.core)
        verify = ()
        if self.undo is not None:
            undo = A.unpack(self.undo, unpacked_shape(tuple(int(s) for s in self.undo.shape)))
            l1_undo = A.alloc_buffer(tuple(undo.shape), "int32", scope=A.L1)
            axol.atomic.copy(undo, output=l1_undo, core=self.core)
            verify = (l1_undo, self.undo_slot)
        with A.Invoke(core=self.core):
            A.extern(
                _VERIFY if verify else _INTRINSIC_NAME,
                upd,
                l1_full,
                self.seq_pos,
                self.token_mask,
                A.unpack(self.v_scale, unpacked_shape(tuple(int(s) for s in self.v_scale.shape))),
                l1_mean,
                int(self.update_len),
                int(self.tile_len),
                *verify,
            )
        if verify:
            axol.atomic.copy(l1_undo, output=undo, core=self.core)
        axol.atomic.copy(l1_full, output=full, core=self.core)
        axol.atomic.copy(l1_mean, output=out, core=self.core)

    def _per_row(self) -> None:
        """A batch of independent rows: row b alone, at lane b of seq_pos.

        Each row's slab goes through L1 on its own, in the kv-head groups a single sequence of
        this shape would take: at 65536 one kv head's slab is 1 MiB, so the rows of a batch
        cannot share L1 the way the single pass holds a whole slab. Every buffer handed to the
        kernel is a WHOLE buffer (an extern argument is always its whole buffer): the row's V
        update, sums and means are L1 buffers filled by region copies, and seq_pos, the token
        mask and the V scale are the caller's own (the kernel reads lane ``b`` of seq_pos).
        """
        batch, kv_heads = (int(d) for d in self.vsum.shape[:2])
        n, hdb = int(self.update_len), int(self.vsum.shape[-1])
        n_tiles = int(self.output.shape[2])
        groups = vsum_head_groups(
            kv_heads=kv_heads,
            n_slots=int(self.vsum.shape[-2]),
            hd_blocks=hdb,
            update_len=n,
            out_blocks_per_head=n_tiles * hdb,
            undo_rows=0,
        )
        per = kv_heads // groups
        unpacked = lambda buf: A.unpack(  # noqa: E731
            buf, unpacked_shape(tuple(int(s) for s in buf.shape))
        )
        upd, full, out, v_scale = (
            unpacked(b) for b in (self.v_update, self.vsum, self.output, self.v_scale)
        )

        def region(view, b, heads):
            return view.tile(slice(b, b + 1), dim=0).tile(heads, dim=1)

        def l1(view, dtype):
            return A.alloc_buffer((1, per, *(int(d) for d in view.shape[2:])), dtype, scope=A.L1)

        for b in range(batch):
            for g in range(groups):
                heads = slice(g * per, (g + 1) * per)
                l1_upd, l1_full, l1_mean = l1(upd, "int8"), l1(full, "int32"), l1(out, "float32")
                axol.atomic.copy(region(upd, b, heads), output=l1_upd, core=self.core)
                axol.atomic.copy(region(full, b, heads), output=l1_full, core=self.core)
                with A.Invoke(core=self.core):
                    A.extern(
                        _LANE,
                        l1_upd,
                        l1_full,
                        self.seq_pos,
                        self.token_mask,
                        v_scale,
                        l1_mean,
                        n,
                        int(self.tile_len),
                        b,
                    )
                axol.atomic.copy(l1_full, output=region(full, b, heads), core=self.core)
                axol.atomic.copy(l1_mean, output=region(out, b, heads), core=self.core)

    def _head_groups(self) -> int:
        """`vsum_head_groups` for this call's shapes."""
        heads_axis = len(self.vsum.shape) - 3  # (batch, kv_heads, n_slots, hd_blocks)
        kv_heads = int(self.vsum.shape[heads_axis])
        per_head = int(np.prod([int(d) for d in self.output.shape])) // (
            int(np.prod([int(d) for d in self.vsum.shape[: heads_axis + 1]]))
        )
        return vsum_head_groups(
            kv_heads=kv_heads,
            n_slots=int(self.vsum.shape[-2]),
            hd_blocks=int(self.vsum.shape[-1]),
            update_len=int(self.update_len),
            out_blocks_per_head=per_head,
            undo_rows=0 if self.undo is None else int(self.undo.shape[0]),
            batch=int(np.prod([int(d) for d in self.vsum.shape[:heads_axis]])),
            cap=int(self.v_update.shape[heads_axis + 1]),
        )

    def _grouped(self, groups: int) -> None:
        """The single pass, one kv-head group at a time, for a slab L1 cannot hold whole.

        The kernel walks its leading axes flat and reads each extent off the DLTENSOR it is
        given, so a group is the same call on smaller buffers. Each group's are WHOLE L1
        buffers filled by static region copies: an extern argument is always its whole buffer
        (address and shape of the parent), so a view of a larger one would read the wrong
        head. Only the ``update_len`` rows the kernel reads are copied per head: the commit
        graph passes the whole V cache, of which it reads one row.
        """
        heads_axis = len(self.vsum.shape) - 3  # also the axis in v_update and the output
        per = int(self.vsum.shape[heads_axis]) // groups
        n = int(self.update_len)
        upd_view = A.unpack(
            self.v_update, unpacked_shape(tuple(int(s) for s in self.v_update.shape))
        )
        full = A.unpack(self.vsum, unpacked_shape(tuple(int(s) for s in self.vsum.shape)))
        out = A.unpack(self.output, unpacked_shape(tuple(int(s) for s in self.output.shape)))
        undo = None
        if self.undo is not None:  # (rows, batch, kv_heads, hd): the heads one axis further in
            undo = A.unpack(self.undo, unpacked_shape(tuple(int(s) for s in self.undo.shape)))
        v_scale = A.unpack(self.v_scale, unpacked_shape(tuple(int(s) for s in self.v_scale.shape)))

        def group_shape(view, axis, rows_axis=None):
            shape = list(view.shape)
            shape[axis] = per
            if rows_axis is not None:
                shape[rows_axis] = n
            return tuple(int(d) for d in shape)

        cap = int(upd_view.shape[heads_axis + 1])
        lead = int(np.prod([int(d) for d in upd_view.shape[:heads_axis]]))  # batch
        kv_heads = int(upd_view.shape[heads_axis])
        for g in range(groups):
            heads = slice(g * per, (g + 1) * per)
            upd_group = group_shape(upd_view, heads_axis, heads_axis + 1)
            if cap == n:
                l1_upd = A.alloc_buffer(upd_group, "int8", scope=A.L1)
                axol.atomic.copy(
                    upd_view.tile(heads, dim=heads_axis), output=l1_upd, core=self.core
                )
            else:
                # The commit graph's whole V cache, of which the kernel reads the first n rows
                # per head: a region over two axes is not one copy, so each head's rows are a
                # contiguous run of a flat view, landed in a flat L1 buffer the kernel then
                # reads at the group's shape.
                # Reshaped in the packed form (the only one `atomic.reshape` takes), unpacked
                # for the kernel last.
                hdb = int(self.v_update.shape[-1])
                flat = axol.atomic.reshape(self.v_update, shape=(lead * kv_heads * cap, hdb))
                l1_flat = A.alloc_buffer((lead * per * n, hdb), "int8x64", scope=A.L1)
                for b in range(lead):
                    for j in range(per):
                        row = (b * kv_heads + g * per + j) * cap
                        dst = (b * per + j) * n
                        axol.atomic.copy(
                            flat.tile(slice(row, row + n), dim=0),
                            output=l1_flat.tile(slice(dst, dst + n), dim=0),
                            core=self.core,
                        )
                packed_group = upd_group[:-1] + (hdb,)
                l1_upd = A.unpack(axol.atomic.reshape(l1_flat, shape=packed_group), upd_group)
            l1_full = A.alloc_buffer(group_shape(full, heads_axis), "int32", scope=A.L1)
            l1_mean = A.alloc_buffer(group_shape(out, heads_axis), "float32", scope=A.L1)
            axol.atomic.copy(full.tile(heads, dim=heads_axis), output=l1_full, core=self.core)
            verify = ()
            if undo is not None:
                l1_undo = A.alloc_buffer(group_shape(undo, heads_axis + 1), "int32", scope=A.L1)
                axol.atomic.copy(
                    undo.tile(heads, dim=heads_axis + 1), output=l1_undo, core=self.core
                )
                verify = (l1_undo, self.undo_slot)
            with A.Invoke(core=self.core):
                A.extern(
                    _VERIFY if verify else _INTRINSIC_NAME,
                    l1_upd,
                    l1_full,
                    self.seq_pos,
                    self.token_mask,
                    v_scale,
                    l1_mean,
                    n,
                    int(self.tile_len),
                    *verify,
                )
            if verify:
                axol.atomic.copy(
                    l1_undo, output=undo.tile(heads, dim=heads_axis + 1), core=self.core
                )
            axol.atomic.copy(l1_full, output=full.tile(heads, dim=heads_axis), core=self.core)
            axol.atomic.copy(l1_mean, output=out.tile(heads, dim=heads_axis), core=self.core)

    def emulate(self) -> None:  # type: ignore[override]
        pos_lanes = np.asarray(self.seq_pos).reshape(-1)
        # Emulation sees the lane axis materialized: the batch is what to_scalar leads with.
        sums = to_scalar(self.vsum)
        rows = int(np.prod(sums.shape[: sums.ndim - 3]))
        if rows > 1:  # each row a sequence of its own, at its own lane
            self._emulate_rows(pos_lanes, rows)
            return
        if not np.all(pos_lanes == pos_lanes[0]):
            raise ValueError("All lanes of seq_pos must carry the same value")
        self._emulate_one(
            int(pos_lanes[0]),
            to_scalar(self.v_update),
            to_scalar(self.vsum),
            to_scalar(self.output),
        )

    def _emulate_rows(self, pos_lanes, rows: int) -> None:
        upd, full, out = (to_scalar(b) for b in (self.v_update, self.vsum, self.output))
        for b in range(rows):
            row_full, row_out = full[b : b + 1], out[b : b + 1]  # views: written in place
            self._emulate_one(int(pos_lanes[b]), upd[b : b + 1], row_full, row_out)

    def _emulate_one(self, pos: int, upd, full, out) -> None:
        """One sequence at ``pos``: ``full`` and ``out`` (numpy views) are written in place."""
        n = int(self.update_len)
        # Pad slots of a padded final prefill chunk: neither summed nor counted.
        n = min(int(np.count_nonzero(np.asarray(self.token_mask).reshape(-1)[:n])), n)
        tlen, n_tiles = int(self.tile_len), int(self.n_tiles)

        upd = upd.astype(np.int32)
        vs = to_scalar(self.v_scale).reshape(-1)
        hd = upd.shape[-1]
        bh = int(np.prod(upd.shape[:-2]))
        u = upd.reshape(bh, -1, hd)[:, :n]
        f = full.reshape(bh, -1, hd)
        verify = self.undo is not None
        m = out.reshape(bh, n_tiles, -1, hd * (1 + verify))
        if verify:
            undo = to_scalar(self.undo).reshape(-1, bh, hd)
            drop = int(np.asarray(self.undo_slot).flat[0])
            if drop >= 0:
                f[:, pos // SLOT_TOKENS] -= undo[drop]
            for r in range(n):
                end = min(n, (pos + r) // SLOT_TOKENS * SLOT_TOKENS + SLOT_TOKENS - pos)
                undo[r] = u[:, r:end].sum(axis=1)
        for t in range(n):
            slot = (pos + t) // SLOT_TOKENS
            if slot < f.shape[1]:
                # Overwrite at a slot's FIRST token, accumulate after: the slab outlives a
                # sequence, so += throughout would inherit the previous one's sums.
                if (pos + t) % SLOT_TOKENS == 0:
                    f[:, slot] = u[:, t].astype(f.dtype)
                else:
                    f[:, slot] += u[:, t]
        spt = tlen // SLOT_TOKENS
        for r in range(m.shape[2]):
            # A verify's row r sees the cache through its own token, as its decode step would.
            seq_len = pos + (r + 1 if verify else n)
            later = [t for t in range(r + 1, n) if verify]
            for tile in range(n_tiles):
                lo = tile * spt
                # Slots past the live sequence still hold the PREVIOUS one's sums.
                hi = min(lo + spt, -(-seq_len // SLOT_TOKENS), f.shape[1])
                acc = f[:, lo : max(hi, lo)].astype(np.int32).sum(axis=1)
                acc -= sum(
                    (u[:, t] for t in later if lo <= (pos + t) // SLOT_TOKENS < hi),
                    np.zeros_like(acc),
                )
                count = min(max(seq_len - tile * tlen, 0), tlen)
                mean = acc * vs / count if count else 0 * acc
                m[:, tile, r] = np.concatenate([mean, acc], -1) if verify else mean


_axq_vsum_update_rvv = register_op(
    AxQVSumUpdateRvv,
    "llm.axq_vsum_update_rvv",
    generation=HardwareGeneration.EUROPA,
    atomic=False,
)


def axq_vsum_update_rvv(v_update, vsum, seq_pos, v_scale, token_mask, **kwargs):
    """Accumulate this step's V rows; returns ``(vsum, per-tile column means)``."""
    # Arg declaration order is (v_update, vsum, v_scale, seq_pos, token_mask), not the
    # reading order this wrapper takes.
    vmean = _axq_vsum_update_rvv(v_update, vsum, v_scale, seq_pos, token_mask, **kwargs)
    return vsum, vmean
