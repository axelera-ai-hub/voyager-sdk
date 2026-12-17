# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The DeltaNet sub-chunk Grams K K^T and Q K^T on the int8 IMC, K^T quantized and loaded once."""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from axelera.compiler.alto import script as A
import axelera.compiler.alto.axol as axol
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
import numpy as np
from tvm import tir

from ._rvv import rvv_intrinsic, shard_bands, to_scalar
from .imc_mm_int8 import _imc_matmul, reference

_INTRINSIC_NAME = "rvv_imc_grams_quant"
_F32 = "float32x64"

rvv_intrinsic(
    _INTRINSIC_NAME,
    "_imc_grams_quant",
    ("q", "k", "qq", "qk", "qkt", "sq", "sk"),
    shared=("_imc_row_quant",),
)


class ImcGramsInt8(ScriptOp):
    """Per batch entry ``(k @ k^T, q @ k^T)``, int8 on the IMC."""

    q = Arg(MetisTypes[tir.Buffer, "..."], description="(G, M, K/64) float32x64 query rows.")
    k = Arg(MetisTypes[tir.Buffer, "..."], description="(G, M, K/64) float32x64 key rows.")
    kk = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(G, M, M/64) float32x64 K K^T.",
    )
    qk = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(G, M, M/64) float32x64 Q K^T.",
    )
    cores = Arg(
        int | tuple[int, ...] | None,
        default=None,
        kw=True,
        description="AI cores to split the batch over.",
    )
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        if tuple(self.q.shape) != tuple(self.k.shape):
            raise ValueError(f"q {tuple(self.q.shape)} and k {tuple(self.k.shape)} must agree")
        if int(self.k.shape[1]) % PWORD:
            raise ValueError(f"rows {int(self.k.shape[1])} must be a multiple of {PWORD}")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        g, m, _ = (int(s) for s in self.k.shape)
        info = BufferInfo(shape=(g, m, m // PWORD), dtype=_F32, scope=self.k.scope())
        return {"kk": info, "qk": info}

    def implementation(self) -> None:
        shard_bands(self.cores, int(self.k.shape[0]), None, self._emit_batch)

    def _emit_batch(self, lo: int, hi: int, core) -> None:
        g, m, kb = (int(s) for s in self.k.shape)
        k, mb, band = kb * PWORD, m // PWORD, hi - lo
        q_s, k_s = A.unpack(self.q, (g, m, k)), A.unpack(self.k, (g, m, k))
        outs = A.unpack(self.kk, (g, m, m)), A.unpack(self.qk, (g, m, m))

        with A.tiles(band, num_tiles=band) as tile:
            src = tir.Ramp(tile.base + lo, tile.stride, tile.lanes)
            l1_q = A.alloc_buffer((band, m, k), "float32", scope=A.L1)
            l1_k = A.alloc_buffer((band, m, k), "float32", scope=A.L1)
            qq_p, qk_p = (A.alloc_buffer((m, kb), "int8x64", scope=A.L1) for _ in range(2))
            qkt_p = A.alloc_buffer((k, mb), "int8x64", scope=A.L1)
            sq_p, sk_p = (A.alloc_buffer((m, 1 + mb), _F32, scope=A.L1) for _ in range(2))
            kk_p, qkm_p = (A.alloc_buffer((band, m, mb), _F32, scope=A.L1) for _ in range(2))

            axol.atomic.copy(q_s.tile(src, dim=0), output=l1_q.tile(tile, dim=0))
            axol.atomic.copy(k_s.tile(src, dim=0), output=l1_k.tile(tile, dim=0))
            with A.Invoke(core=core):
                A.extern(
                    _INTRINSIC_NAME,
                    l1_q.tile(tile, dim=0),
                    l1_k.tile(tile, dim=0),
                    A.unpack(qq_p, (m, k)),
                    A.unpack(qk_p, (m, k)),
                    A.unpack(qkt_p, (k, m)),
                    A.unpack(sq_p, (m, (1 + mb) * PWORD)),
                    A.unpack(sk_p, (m, (1 + mb) * PWORD)),
                )
            imc = A.alloc_imc((kb, mb))
            axol.atomic.load_imc(qkt_p, imc)
            for qa, sc, o, out in ((qk_p, sk_p, kk_p, outs[0]), (qq_p, sq_p, qkm_p, outs[1])):
                _imc_matmul(qa=qa, imc_b=imc, sc=sc, out=o.tile(tile, dim=0))
                axol.atomic.copy(
                    A.unpack(o, (band, m, m)).tile(tile, dim=0), output=out.tile(src, dim=0)
                )

    def emulate(self) -> None:  # type: ignore[override]
        q, k = (to_scalar(x).astype(np.float64) for x in (self.q, self.k))
        for out, a in ((self.kk, k), (self.qk, q)):
            to_scalar(out)[...] = [reference(ai, ki.T) for ai, ki in zip(a, k)]


imc_grams_int8 = register_op(
    ImcGramsInt8, "llm.imc_grams_int8", generation=HardwareGeneration.EUROPA, atomic=False
)
