# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Two per-head fp32 matmuls sharing a right operand, on the IMC as two-limb int8 (llm.imc_limb_mm).

``a @ (b ss)`` and ``a2 @ (b ss)`` with one IMC load of each head's b: the DeltaNet prefill
sub-chunk's K S0 / Q S0 and its readout / state update P Vnew / Kd^T Vnew. Both operands are
split into two int8 limbs, x ~ s (hi + lo / 254), per row of a and per column of b; the
lo x lo product is dropped (~2e-4 relative before the DPU's float18 dequant).
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from axelera.compiler.alto import script as A
import axelera.compiler.alto.axol as axol
from axelera.compiler.alto.axol.common import sliced
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
import numpy as np
from tvm import tir

from ._rvv import rvv_intrinsic, shard_bands, to_scalar

_INTRINSIC_NAME = "rvv_imc_limb_quant"
_F18 = "float18x64"
_F32 = "float32x64"

rvv_intrinsic(
    _INTRINSIC_NAME,
    "_imc_limb_quant",
    ("a", "b", "ss", "a2", "b2", "sc"),
    shared=("_imc_row_quant",),
)


@sliced
def _limb_matmul(
    a2: tir.BufferSlice, imc: tir.BufferSlice, sc: tir.BufferSlice, out: tir.BufferSlice
) -> None:
    """Per row ``s_row (acc[:N] sb + acc[N:] sb / 254)`` of ``acc = a2[m] @ imc``."""
    m_rows, kb2, nb2 = a2.shape[0], imc.shape[0], imc.shape[1]
    nb = nb2 // 2
    with A.script():
        for mi in A.serial(m_rows):
            with A.Datapath(kind=A.DP_MVMEXE, id="imc_limb"):
                ifd = A.decl_stream("int8x64")
                scale_stream = A.decl_stream(_F32)
                matmul_stream = A.decl_stream("int32x64")
                dpu_stream = A.decl_stream(_F32)
                for n, r in A.grid(nb2, kb2):
                    with A.IFD(num=0):
                        ifd.push(a2[mi, r])
                for n in A.serial(nb2):
                    with A.pseudo.MatMul():
                        acc = A.mvm_accumulator()
                        A.reset_accumulator(acc)
                        for r in A.serial(0, kb2):
                            acc += A.mvm_1x1(ifd.pop(), imc[r, n])
                        matmul_stream.push(acc)
                for c in A.serial(1 + nb2):
                    with A.IFD(num=1):
                        scale_stream.push(sc[mi, c])
                with A.DPU():
                    row = A.var(_F18)
                    val = A.var(_F18)
                    hi = A.array(_F18, nb)
                    lo = A.array(_F18, nb)
                    row = A.cast(scale_stream.pop(), _F18)
                    for n in A.serial(nb):
                        hi[n] = A.cast(matmul_stream.pop(), _F18)
                    for n in A.serial(nb):
                        lo[n] = A.cast(matmul_stream.pop(), _F18)
                    for n in A.serial(nb):
                        hi[n] = hi[n] * A.cast(scale_stream.pop(), _F18)
                    for n in A.serial(nb):
                        val = lo[n] * A.cast(scale_stream.pop(), _F18)
                        val = val + hi[n]
                        dpu_stream.push(A.cast(val * row, _F32))
                for n in A.serial(nb):
                    with A.ODR():
                        out[0, mi, n] = dpu_stream.pop()


class ImcLimbMm(ScriptOp):
    """Per head ``a @ (b ss)`` and ``a2 @ (b ss)``."""

    a = Arg(MetisTypes[tir.Buffer, "..."], description="(BH, M, K/64) float32x64.")
    b = Arg(MetisTypes[tir.Buffer, "..."], description="(BH, K, N/64) float32x64.")
    b_scale = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(1, 1, 1) float32x64 scalar applied to b (0 drops a stale state).",
    )
    a2 = Arg(MetisTypes[tir.Buffer, "..."], kw=True, description="(BH, M2, K/64) float32x64.")
    out = Arg(MetisTypes[tir.Buffer, "..."] | BufferInfo, default=None, is_output=True, kw=True)
    out2 = Arg(MetisTypes[tir.Buffer, "..."] | BufferInfo, default=None, is_output=True, kw=True)
    cores = Arg(int | tuple[int, ...] | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def _lhs(self):
        return (self.a, self.a2)

    def _outs(self):
        return (self.out, self.out2)

    def validate(self) -> None:
        heads, kd = int(self.b.shape[0]), int(self.b.shape[1])
        for x in self._lhs():
            if (int(x.shape[0]), int(x.shape[2]) * PWORD) != (heads, kd):
                raise ValueError(f"a {tuple(x.shape)} and b {tuple(self.b.shape)} do not chain")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        bh, nb = int(self.b.shape[0]), int(self.b.shape[2])
        outs = {}
        for name, x in zip(("out", "out2"), self._lhs()):
            outs[name] = BufferInfo(shape=(bh, int(x.shape[1]), nb), dtype=_F32, scope=x.scope())
        return outs

    def implementation(self) -> None:
        shard_bands(self.cores, int(self.b.shape[0]), None, self._emit_heads)

    def _emit_heads(self, lo: int, hi: int, core) -> None:
        bh, kd, nb = (int(s) for s in self.b.shape)
        kb, dv, band = kd // PWORD, nb * PWORD, hi - lo
        lhs = self._lhs()
        rows = [int(x.shape[1]) for x in lhs]
        m = sum(rows)
        srcs = [A.unpack(x, (bh, r, kd)) for x, r in zip(lhs, rows)]
        b_s = A.unpack(self.b, (bh, kd, dv))
        outs = [A.unpack(o, (bh, r, dv)) for o, r in zip(self._outs(), rows)]
        l1_ss = A.alloc_buffer((1, PWORD), "float32", scope=A.L1)
        ss = self.b_scale
        if ss is None:
            ss = A.alloc_constant(np.ones((1, 1, PWORD), np.float32), _F32, scope=A.DDR)
        axol.atomic.copy(A.unpack(ss, (1, PWORD)), output=l1_ss, core=core)

        with A.tiles(band, num_tiles=band) as tile:
            src = tir.Ramp(tile.base + lo, tile.stride, tile.lanes)
            l1_a = A.alloc_buffer((band, m, kd), "float32", scope=A.L1)
            l1_b = A.alloc_buffer((band, kd, dv), "float32", scope=A.L1)
            a2_p = A.alloc_buffer((m, 2 * kb), "int8x64", scope=A.L1)
            b2_p = A.alloc_buffer((2 * kd, 2 * nb), "int8x64", scope=A.L1)
            sc_p = A.alloc_buffer((m, 1 + 2 * nb), _F32, scope=A.L1)
            out_p = A.alloc_buffer((band, m, nb), _F32, scope=A.L1)
            r0 = 0
            for s, r in zip(srcs, rows):
                axol.atomic.copy(
                    s.tile(src, dim=0),
                    output=l1_a.tile(tile, dim=0).tile(slice(r0, r0 + r), dim=1),
                )
                r0 += r
            axol.atomic.copy(b_s.tile(src, dim=0), output=l1_b.tile(tile, dim=0))
            with A.Invoke(core=core):
                A.extern(
                    _INTRINSIC_NAME,
                    l1_a.tile(tile, dim=0),
                    l1_b.tile(tile, dim=0),
                    l1_ss,
                    A.unpack(a2_p, (m, 2 * kd)),
                    A.unpack(b2_p, (2 * kd, 2 * dv)),
                    A.unpack(sc_p, (m, (1 + 2 * nb) * PWORD)),
                )
            imc = A.alloc_imc((2 * kb, 2 * nb))
            axol.atomic.load_imc(b2_p, imc)
            _limb_matmul(a2=a2_p, imc=imc, sc=sc_p, out=out_p.tile(tile, dim=0))
            res = A.unpack(out_p, (band, m, dv))
            r0 = 0
            for out, r in zip(outs, rows):
                axol.atomic.copy(
                    res.tile(tile, dim=0).tile(slice(r0, r0 + r), dim=1),
                    output=out.tile(src, dim=0),
                )
                r0 += r

    def emulate(self) -> None:  # type: ignore[override]
        b = to_scalar(self.b).astype(np.float64)
        if self.b_scale is not None:
            b = b * float(np.asarray(to_scalar(self.b_scale)).reshape(-1)[0])
        for out, x in zip(self._outs(), self._lhs()):
            to_scalar(out)[...] = np.einsum("hmk,hkn->hmn", to_scalar(x).astype(np.float64), b)


imc_limb_mm = register_op(
    ImcLimbMm, "llm.imc_limb_mm", generation=HardwareGeneration.EUROPA, atomic=False
)
