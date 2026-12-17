#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""AxQ4 weights x AxQ8 activations -> fp16 (llm.axq4_matmul).

    y[m][n] = sx[m] * S[n] * sum_k xq[m][k] * wq[k][n]

ONE int32 accumulation over the whole of K, scaled once. That is the point of the format
pair: the activation scale is per ROW and the weight scale per output CHANNEL, so both
factor out of the reduction and the MVM never has to hand the DPU a partial. A per-256
activation scale instead forces K/256 partials -- 16x the stream and DPU traffic at
K=4096.

OPERANDS
========
* ``x`` / ``codes`` -- AxQ4: rotated symmetric int4 with a 4-bit code per 8 weights,
  packed two codes per byte, **4.5 bpw**. Unpacked on the RVV unit by
  ``rot_int4_unpack_rvv`` into int8 ``q*c`` in [-120,105], then straight into the IMC with
  no repack: the N-major layout the packer emits IS what ``load_imc`` consumes.
* ``act`` -- AxQ8: int8 activations, rotated by the SAME Hadamard block as the weights and
  quantised with one scale per row (``act_had_quant_i8_rvv``).
* ``scales`` -- ONE contiguous run per row: the row scale, then the N column scales. Port 1
  delivers a single stream per row and splitting this across two buffers misaligns it
  (``imc_mm_int8`` measured 2.2e-1 against an expected 9.1e-3). Carried as float32x64
  even though the format stores fp16, because that is the proven stream type; the host
  widens when it builds the run.

NORMALISATION: the device Hadamard is UNNORMALISED while the host rotation is orthonormal,
so the caller must fold the resulting 1/16 into the row scale or into S. See
``rot_int4_rvv``.

ACCURACY, measured end to end on device against the fp32 matmul of the unrotated operands:
6.57% with benign operands, of which the device itself contributes 0.05% (float18 on the
int32 accumulator); the rest is the format. With a 300x activation outlier in a channel
the weights barely read it degrades to 32%, which SmoothQuant returns to 1.7% at no
runtime cost -- enable it via ``act_had_quant_i8_rvv``'s ``rsmooth``.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from axelera.compiler.alto import script as A
import axelera.compiler.alto.axol as axol
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
from tvm import tir

from .rot_int4_rvv import _UNPACK

_F18, _F32, _F16, _I8, _I32 = ("float18x64", "float32x64", "float16x64", "int8x64", "int32x64")


class AxQ4Matmul(ScriptOp):
    """AxQ4 weights against AxQ8 activations, dequantised on the DPU to fp16."""

    x = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, blocks) int8x64 nibbles.")
    codes = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(rows, blocks//(2*group)) int8x64 packed 4-bit codes.",
    )
    act = Arg(MetisTypes[tir.Buffer, "..."], description="(M, K//64) int8x64 activations.")
    scales = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(M, 1+N//64) float32x64: row scale then N column scales.",
    )
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(M, N//64) float16x64.",
    )
    k = Arg(int, kw=True, description="Reduction depth.")
    n = Arg(int, kw=True, description="Output channels (= the unpack plane).")
    group = Arg(
        int,
        default=4,
        kw=True,
        description="Chunks per code vector; 4 for an 8-weight scale block.",
    )
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def _dims(self):
        m = int(self.act.shape[0])
        k, n = int(self.k), int(self.n)
        return m, k, n, k // PWORD, n // PWORD

    def validate(self) -> None:
        m, k, n, kb, nb = self._dims()
        packed = int(self.x.shape[0]) * int(self.x.shape[1]) * PWORD
        if 2 * packed != k * n:
            raise ValueError(f"{packed} packed bytes unpack to {2*packed}, need K*N={k*n}")
        if int(self.act.shape[1]) != kb:
            raise ValueError(f"act must be (M, {kb}), got {tuple(self.act.shape)}")
        if tuple(int(s) for s in self.scales.shape) != (m, 1 + nb):
            raise ValueError(f"scales must be {(m, 1+nb)}, got {tuple(self.scales.shape)}")
        if self.act.dtype != _I8:
            raise ValueError(f"act must be {_I8}, got {self.act.dtype}")
        g = int(self.group)
        if g < 2 or g % 2:
            raise ValueError(f"group must be even and >= 2, got {g}")
        if k % (2 * g) or n % PWORD:
            raise ValueError(f"K={k} must be a multiple of {2*g}, N={n} of {PWORD}")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        m, _, _, _, nb = self._dims()
        return {"output": BufferInfo(shape=(m, nb), dtype=_F16, scope=self.x.scope())}

    def implementation(self) -> None:
        m, k, n, kb, nb = self._dims()
        g = int(self.group)
        rows, blocks = (int(s) for s in self.x.shape)
        cr, cc = (int(s) for s in self.codes.shape)

        l1_x = A.alloc_buffer((rows, blocks * PWORD), "int8", scope=A.L1)
        l1_c = A.alloc_buffer((cr, cc * PWORD), "int8", scope=A.L1)
        qa_p = A.alloc_buffer((m, kb), _I8, scope=A.L1)
        sc_p = A.alloc_buffer((m, 1 + nb), _F32, scope=A.L1)
        w_p = A.alloc_buffer((k, nb), _I8, scope=A.L1)
        out_p = A.alloc_buffer((m, nb), _F16, scope=A.L1)

        axol.atomic.copy(A.unpack(self.x, (rows, blocks * PWORD)), output=l1_x)
        axol.atomic.copy(A.unpack(self.codes, (cr, cc * PWORD)), output=l1_c)
        axol.atomic.copy(A.unpack(self.act, (m, k)), output=A.unpack(qa_p, (m, k)))
        axol.atomic.copy(
            A.unpack(self.scales, (m, (1 + nb) * PWORD)),
            output=A.unpack(sc_p, (m, (1 + nb) * PWORD)),
        )

        with A.Invoke(core=self.core):
            A.extern(_UNPACK, l1_x, l1_c, A.unpack(w_p, (k, n)), n, g)

        imc = A.alloc_imc((kb, nb))
        axol.atomic.load_imc(buffer=w_p, imc=imc)

        with A.script():
            for mi in A.serial(m):
                with A.Datapath(kind=A.DP_MVMEXE, id="axq4_mm"):
                    ifd = A.decl_stream(_I8)
                    scs = A.decl_stream(_F32)
                    ms = A.decl_stream(_I32)
                    do = A.decl_stream(_F16)
                    for _n, r in A.grid(nb, kb):
                        with A.IFD(num=0):
                            ifd.push(qa_p[mi, r])
                    for _n in A.serial(nb):
                        with A.pseudo.MatMul():
                            acc = A.mvm_accumulator()
                            A.reset_accumulator(acc)
                            for r in A.serial(kb):
                                acc += A.mvm_1x1(ifd.pop(), imc[r, _n])
                            ms.push(acc)
                    for c in A.serial(nb + 1):
                        with A.IFD(num=1):
                            scs.push(sc_p[mi, c])
                    with A.DPU():
                        row = A.var(_F18)
                        v = A.var(_F18)
                        row = A.cast(scs.pop(), _F18)
                        for _n in A.serial(nb):
                            v = A.cast(ms.pop(), _F18)
                            v = v * row
                            v = v * A.cast(scs.pop(), _F18)
                            do.push(A.cast(v, _F16))
                    for _n in A.serial(nb):
                        with A.ODR():
                            out_p[mi, _n] = do.pop()

        axol.atomic.copy(out_p, output=self.output)

    def emulate(self) -> None:  # type: ignore[override]
        pass


axq4_matmul = register_op(
    AxQ4Matmul, "llm.axq4_matmul", generation=HardwareGeneration.EUROPA, atomic=False
)
