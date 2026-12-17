# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The 64 largest logits of each row and their token ids, on the device (llm.axq_topk)."""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

import axelera.compiler.alto.axol as axol
from axelera.compiler.alto import script as A
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
import numpy as np
from tvm import tir

from ._rvv import core_ids, rvv_intrinsic, shape_of, shard_bands

#: Candidates per row: one PWORD of values, then one of their ids (int32 bits).
TOPK = PWORD

_BAND, _MERGE = "rvv_axq_topk", "rvv_axq_topk_merge"
rvv_intrinsic(_BAND, "axq_topk_rvv", ("logits", "v", "i", "out"), ("base",), ("_topk_common",))
rvv_intrinsic(
    _MERGE, "axq_topk_merge_rvv", ("cands", "xv", "xi", "v", "i", "out"), shared=("_topk_common",)
)


def topk_reference(values: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
    """(2, TOPK): the TOPK largest of ``values`` (ties to the earlier), then their int32 ids."""
    values = np.asarray(values, np.float32).reshape(-1)
    order = np.argsort(-values, kind="stable")[:TOPK]
    ids = order if ids is None else np.asarray(ids).reshape(-1)[order]
    return np.stack([values[order], ids.astype(np.int32).view(np.float32)])


class AxQTopkRvv(ScriptOp):
    """Each row's TOPK largest logits of one vocabulary band, and their ids."""

    logits = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, n) float32x64 band.")
    base = Arg(int, kw=True, description="Token id of the band's first logit.")
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(rows, 2) float32x64: values, then ids.",
    )

    def validate(self) -> None:
        if self.logits.dtype != "float32x64" or len(shape_of(self.logits)) != 2:
            raise ValueError("logits must be a (rows, n) float32x64 band")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        rows = shape_of(self.logits)[0]
        return {"output": BufferInfo(shape=(rows, 2), dtype="float32x64", scope=A.DDR)}

    def implementation(self) -> None:
        rows, n = shape_of(self.logits)[0], shape_of(self.logits)[1] * PWORD
        l1_x = A.alloc_buffer((rows, n), "float32", scope=A.L1)
        l1_v = A.alloc_buffer((1, n), "float32", scope=A.L1)
        l1_i = A.alloc_buffer((1, n), "int32", scope=A.L1)
        l1_o = A.alloc_buffer((rows, 2 * PWORD), "float32", scope=A.L1)
        axol.atomic.copy(A.unpack(self.logits, (rows, n)), output=l1_x, core=self.core)
        with A.Invoke(core=self.core):
            A.extern(_BAND, l1_x, l1_v, l1_i, l1_o, int(self.base))
        axol.atomic.copy(l1_o, output=A.unpack(self.output, (rows, 2 * PWORD)), core=self.core)

    def emulate(self) -> None:  # type: ignore[override]
        rows = shape_of(self.logits)[0]
        lg = np.asarray(self.logits).reshape(rows, -1).view(np.float32)
        out = np.asarray(self.output).reshape(rows, 2 * PWORD).view(np.float32)
        for r in range(rows):
            out[r] = topk_reference(lg[r], int(self.base) + np.arange(lg.shape[1])).reshape(-1)


class AxQTopkMergeRvv(ScriptOp):
    """Each row's TOPK largest of every band's candidates (bands in token id order)."""

    cands = Arg(MetisTypes[tir.Buffer, "..."], description="(bands, rows, 2) float32x64.")
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(rows, 2) float32x64: values, then ids.",
    )

    def validate(self) -> None:
        if self.cands.dtype != "float32x64" or shape_of(self.cands)[2:] != (2,):
            raise ValueError("cands must be (bands, rows, 2) float32x64")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        rows = shape_of(self.cands)[1]
        return {"output": BufferInfo(shape=(rows, 2), dtype="float32x64", scope=A.DDR)}

    def implementation(self) -> None:
        bands, rows, _ = shape_of(self.cands)
        l1_c = A.alloc_buffer((bands, rows, 2 * PWORD), "float32", scope=A.L1)
        scratch = [
            A.alloc_buffer((1, bands * PWORD), dt, scope=A.L1) for dt in ("float32", "int32") * 2
        ]
        l1_o = A.alloc_buffer((rows, 2 * PWORD), "float32", scope=A.L1)
        axol.atomic.copy(
            A.unpack(self.cands, (bands, rows, 2 * PWORD)), output=l1_c, core=self.core
        )
        with A.Invoke(core=self.core):
            A.extern(_MERGE, l1_c, *scratch, l1_o)
        axol.atomic.copy(l1_o, output=A.unpack(self.output, (rows, 2 * PWORD)), core=self.core)

    def emulate(self) -> None:  # type: ignore[override]
        bands, rows = np.asarray(self.cands).shape[:2]
        c = np.asarray(self.cands).reshape(bands, rows, 2, PWORD).view(np.float32)
        out = np.asarray(self.output).reshape(rows, 2 * PWORD).view(np.float32)
        for r in range(rows):
            out[r] = topk_reference(c[:, r, 0], c[:, r, 1].view(np.int32)).reshape(-1)


axq_topk_rvv = register_op(
    AxQTopkRvv, "llm.axq_topk_rvv", generation=HardwareGeneration.EUROPA, atomic=False
)
axq_topk_merge_rvv = register_op(
    AxQTopkMergeRvv, "llm.axq_topk_merge_rvv", generation=HardwareGeneration.EUROPA, atomic=False
)


def vocab_topk(logits, cores: int = 8, generation=None):
    """(rows, vocab/64) logits -> (rows, 2): each row's TOPK largest and ids, a band per core."""
    rows, vb = shape_of(logits)
    # One candidate row per band shard_bands emits: a core's, or a single unsharded one.
    ids = core_ids(cores)[:vb]
    bands = ids if len(ids) > 1 else (None,)
    cands = A.alloc_buffer((len(bands), rows, 2), "float32x64", scope=A.DDR)
    shard_bands(
        cores,
        vb,
        None,
        lambda lo, hi, core: axq_topk_rvv(
            logits.tile(slice(lo, hi), dim=1),
            base=lo * PWORD,
            core=core,
            output=cands.tile(slice(bands.index(core), bands.index(core) + 1), dim=0),
            generation=generation,
        ),
    )
    with A.AICore(core=0):
        return axq_topk_merge_rvv(cands, core=0, generation=generation)
