# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The token embedding on the device: rows of a bf16 DDR table gathered by id (llm.axq_embed)."""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

import axelera.compiler.alto.axol as axol
from axelera.compiler.alto import script as A
from axelera.compiler.alto.axol import intrinsic_registry
from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgument, FunctionArgumentType
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
import numpy as np
from tvm import tir

from ._rvv import bf16_bits, kernel_source, shape_of, shard_bands

_NAME = "rvv_axq_embed"
_ADDR, _DLT, _U64 = (
    FunctionArgumentType.ADDRESS,
    FunctionArgumentType.DLTENSOR,
    FunctionArgumentType.UINT64,
)
intrinsic_registry.set(
    name=_NAME,
    arguments=[
        FunctionArgument(name="table", type=_ADDR),
        FunctionArgument(name="ids", type=_ADDR),
        FunctionArgument(name="out", type=_DLT),
    ]
    + [FunctionArgument(name=n, type=_U64) for n in ("rows", "cols", "row_bytes", "off", "vocab")],
    implementation=kernel_source("axq_embed_rvv"),
)


def pack_embedding(weight: np.ndarray) -> np.ndarray:
    """(vocab, H) bf16-representable weights -> the (vocab, 2H/64) int8x64 table of bf16 bits."""
    bits = bf16_bits(weight)
    return np.ascontiguousarray(bits.view(np.int8).reshape(bits.shape[0], -1, PWORD))


class AxQEmbedRvv(ScriptOp):
    """``rows`` embeddings (token ids ``ids``) over the channel PWORDs [lo, hi)."""

    table = Arg(tir.Buffer, description="(vocab, 2H/64) int8x64 bf16 table (DDR).")
    ids = Arg(tir.Buffer, description="(1, ceil(rows/64)) int32x64 token ids (DDR), <0 = zero.")
    rows = Arg(int, kw=True, description="Rows gathered.")
    lo = Arg(int, kw=True, description="First channel PWORD.")
    hi = Arg(int, kw=True, description="End channel PWORD.")
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(1, rows, hi - lo) float32x64.",
    )

    def validate(self) -> None:
        if self.table.dtype != "int8x64" or str(self.ids.dtype) != "int32x64":
            raise ValueError("table must be int8x64 (bf16 bits), ids int32x64")
        if not 0 <= int(self.lo) < int(self.hi) <= shape_of(self.table)[1] // 2:
            raise ValueError(f"channels [{self.lo}, {self.hi}) outside the table")
        if int(self.rows) > int(np.prod(shape_of(self.ids))) * PWORD:
            raise ValueError(f"{self.rows} rows but ids {shape_of(self.ids)}")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        shape = (1, int(self.rows), int(self.hi) - int(self.lo))
        return {"output": BufferInfo(shape=shape, dtype="float32x64", scope=A.DDR)}

    def implementation(self) -> None:
        rows, n = int(self.rows), int(self.hi) - int(self.lo)
        l1_o = A.alloc_buffer((1, rows, n), "float32x64", scope=A.L1)
        with A.Invoke(core=self.core):
            A.extern(
                _NAME,
                self.table,
                self.ids,
                l1_o,
                rows,
                n * PWORD,
                shape_of(self.table)[1] * PWORD,
                int(self.lo) * 2 * PWORD,
                shape_of(self.table)[0],
            )
        axol.atomic.copy(l1_o, output=self.output, core=self.core)

    def emulate(self) -> None:  # type: ignore[override]
        rows, lo, hi = int(self.rows), int(self.lo) * PWORD, int(self.hi) * PWORD
        ids = np.asarray(self.ids).reshape(-1).view(np.int32)[:rows]
        table = np.asarray(self.table).reshape(shape_of(self.table)[0], -1).view(np.uint16)
        rows_f = (table[np.maximum(ids, 0), lo:hi].astype(np.uint32) << 16).view(np.float32)
        rows_f[ids < 0] = 0
        out = np.asarray(self.output)  # a strided column band of the caller's rows
        out[...] = rows_f.reshape(out.shape)


axq_embed_rvv = register_op(
    AxQEmbedRvv, "llm.axq_embed_rvv", generation=HardwareGeneration.EUROPA, atomic=False
)


def embed(table, ids, rows: int, cores: int = 8, generation=None):
    """(1, rows, H/64) float32x64 embeddings of ``ids`` (id < 0: zeros), a channel band per core."""
    hb = shape_of(table)[1] // 2
    out = A.alloc_buffer((1, rows, hb), "float32x64", scope=A.DDR)
    shard_bands(
        cores,
        hb,
        None,
        lambda lo, hi, core: axq_embed_rvv(
            table,
            ids,
            rows=rows,
            lo=lo,
            hi=hi,
            core=core,
            generation=generation,
            output=out.tile(slice(lo, hi), dim=2),
        ),
    )
    return out
