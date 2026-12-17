#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""The attention output gate and o_proj's activation quantize, in one op
(llm.axq_gate_quant_rvv) -- the sigmoid and multiply on the DPU, the rotate-and-quantize on
RVV, and the intermediate never leaving L1.

    out, scale = int8_rotate( attn * sigmoid(gate) )

Five nodes become one: the transpose of ``axq_sdpa``'s head-major output into token-major, a
reshape, a ``pointwise_lut`` for the sigmoid, an ``elementwise_mul``, and
``act_had_quant_i8_rvv``.

THE SPLIT IS THE POINT
======================
An all-RVV version of this was built first and measured 2.3x SLOWER than the five ops
(1514 us against 655 at a 96-token chunk). The sigmoid was 59% of it: ~1200 cycles per
1024-lane group is what ``ax_vsigmoid_f32m8`` costs, the core runs at ~258 MHz, and the DPU
does the same work through a hardware LUT while streaming. Ablating the sigmoid entirely
still only reached 620 -- so no approximation, however crude, could win: the budget was
~1.6 vector ops of arithmetic per group.

What was left over from that experiment is the part that IS worth having. Run as separate
ops, the stretch round-trips DDR four times -- transpose out, sigmoid out, multiply out, then
``act_had_quant`` reads it all back in -- about 6.2 MB at a 96-token chunk, and the DPU trio
measures 223 us moving it, which is roughly DDR bandwidth. Inside one op the DPU datapath
writes its result straight into the L1 buffer the RVV extern reads, so only the two inputs
come in and only the int8 goes out.

The transpose comes for free with it: the IFD that streams attn indexes it head-major while
the output is written token-major, so it is addressing rather than data movement.

NO NEW KERNEL. The RVV half is ``act_had_quant_i8_rvv``'s existing extern, called on an L1
buffer the DPU just filled -- which is also why the dcache guard still applies to that buffer
(the DPU is no more coherent with the core's cache than DMA is).
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from axelera.compiler.alto import script as A
import axelera.compiler.alto.axol as axol
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.interpreter import emulation as emu
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
import axelera.compiler.backend.tir.ops as tir_ops
import numpy as np
from tvm import tir

from .act_had_quant_i8_rvv import _BLOCK, _INTRINSIC_NAME as _AHQ_INTRINSIC, _SCRATCH
from .act_had_quant_i8_rvv import reference as _had_quant_reference


class AxQGateQuantRvv(ScriptOp):
    """``attn * sigmoid(gate)`` then H256 rotate and per-row int8. See the module docstring."""

    attn = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(batch, num_q, seq, head_blocks) float32x64, axq_sdpa's output as it "
        "comes -- HEAD-major. The transpose into token-major is done by the IFD's "
        "indexing, not by moving the data.",
    )
    gate = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(seq, num_q*head_blocks) float32x64, the RAW pre-sigmoid gate: q_proj's "
        "second half, which pack_axq_attention leaves as one contiguous slice.",
    )
    lut = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(n_luts,) chained additive LUT fitting the sigmoid.",
    )
    post = Arg(MetisTypes[tir.Buffer, "..."], description="(1,) post-multiply scalar.")
    qmax = Arg(int, default=127, kw=True, description="Quantization ceiling.")
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(seq, num_q*head_blocks) int8x64.",
    )
    scales = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(seq, 1) float32x64, broadcast across the PWORD.",
    )
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def _dims(self) -> tuple[int, int, int]:
        """(num_q, seq, head_dim). Positive axis indices only -- emulate() sees the PWORD
        lane as a trailing axis, so the last axis means different things in the two
        contexts."""
        d = [int(x) for x in self.attn.shape]
        return d[1], d[2], d[3] * PWORD

    def validate(self) -> None:
        nq, seq, hd = self._dims()
        if len(self.attn.shape) < 4 or int(self.attn.shape[0]) != 1:
            raise ValueError("attn must be (1, num_q, seq, head_blocks)")
        for name in ("attn", "gate"):
            if getattr(self, name).dtype != "float32x64":
                raise ValueError(f"{name} must be float32x64, got {getattr(self, name).dtype}")
        if (nq * hd) % _BLOCK:
            raise ValueError(
                f"o_proj's input width {nq * hd} must be a multiple of the "
                f"rotation block {_BLOCK}"
            )
        want = (seq, nq * hd // PWORD)
        if tuple(int(d) for d in self.gate.shape[:2]) != want:
            raise ValueError(
                f"gate must be {want}, got " f"{tuple(int(d) for d in self.gate.shape[:2])}"
            )
        if not 1 <= int(self.qmax) <= 127:
            raise ValueError(f"qmax must be in 1..127 for int8, got {self.qmax}")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        nq, seq, hd = self._dims()
        scope = self.attn.scope()
        return {
            "output": BufferInfo(shape=(seq, nq * hd // PWORD), dtype="int8x64", scope=scope),
            "scales": BufferInfo(shape=(seq, 1), dtype="float32x64", scope=scope),
        }

    def implementation(self) -> None:
        nq, seq, hd = self._dims()
        hb, kb = hd // PWORD, nq * hd // PWORD
        k = nq * hd
        f32, f18 = "float32x64", "float18x64"
        n_luts = int(self.lut.shape[0])

        # attn and gate are staged a TILE at a time -- A.tiles gives the memory pass a
        # real loop to size, so neither scales with the chunk length. l1_y cannot be tiled
        # with them: the extern reads it whole, and an extern's reads are invisible to the
        # graph, so a pass that shrank it would be silently wrong.
        l1_attn = A.alloc_buffer((1, nq, seq, hb), f32, scope=A.L1)
        l1_gate = A.alloc_buffer((seq, kb), f32, scope=A.L1)
        l1_y = A.alloc_buffer((seq, kb), f32, scope=A.L1)
        l1_lut = A.alloc_buffer((n_luts,), f32, scope=A.L1)
        l1_post = A.alloc_buffer((1,), f32, scope=A.L1)
        axol.atomic.copy(self.lut, output=l1_lut, core=self.core)
        axol.atomic.copy(self.post, output=l1_post, core=self.core)

        with A.tiles(seq) as tile:
            at = l1_attn.tile(tile, dim=2)
            gt = l1_gate.tile(tile, dim=0)
            yt = l1_y.tile(tile, dim=0)
            axol.atomic.copy(self.attn.tile(tile, dim=2), output=at, core=self.core)
            axol.atomic.copy(self.gate.tile(tile, dim=0), output=gt, core=self.core)
            m = tile.lanes
            # y[t, h*hb + jj] = attn[0, h, t, jj] * sigmoid(gate[t, h*hb + jj]).
            # Two IFD ports, one buffer each -- a port drains one buffer over the whole
            # nest, so gate and attn cannot share one. There is no port 2, which is also
            # why the sigmoid's additive bias is dropped rather than streamed: it was
            # always a full-size buffer of zeros.
            with A.script():
                with A.Datapath(core=self.core):
                    fg = A.decl_stream(f32)
                    fa = A.decl_stream(f32)
                    o = A.decl_stream(f32)
                    for i in A.serial(m):
                        for h in A.serial(nq):
                            for jj in A.serial(hb):
                                with A.IFD(num=0):
                                    fg.push(gt[i, h * hb + jj])
                    for i in A.serial(m):
                        for h in A.serial(nq):
                            for jj in A.serial(hb):
                                with A.IFD(num=1):
                                    fa.push(at[0, h, i, jj])
                    with A.DPU():
                        la = A.var(f18)
                        g = A.var(f18)
                        r = A.var(f18)
                        for i in A.serial(m):
                            for h in A.serial(nq):
                                for jj in A.serial(hb):
                                    g = A.cast(fg.pop(), f18)
                                    r = tir_ops.lut(g, A.cast(l1_lut[0], f18))
                                    for kk in A.serial(1, n_luts):
                                        la = tir_ops.lut(g, A.cast(l1_lut[kk], f18))
                                        r = r + la
                                    r = r * A.cast(l1_post[0], f18)
                                    o.push(A.cast(r * A.cast(fa.pop(), f18), f32))
                    for i in A.serial(m):
                        for h in A.serial(nq):
                            for jj in A.serial(hb):
                                with A.ODR():
                                    yt[i, h * hb + jj] = o.pop()

        # The RVV half is act_had_quant's own extern, on the buffer the DPU just filled.
        l1_q = A.alloc_buffer((seq, k), "int8", scope=A.L1)
        l1_sc = A.alloc_buffer((seq, PWORD), "float32", scope=A.L1)
        l1_tmp = A.alloc_buffer((1, k + _SCRATCH), "float32", scope=A.L1)
        with A.Invoke(core=self.core):
            A.extern(
                _AHQ_INTRINSIC,
                A.unpack(l1_y, (seq, k)),
                l1_q,
                l1_sc,
                l1_tmp,
                l1_tmp,
                int(self.qmax),
                PWORD,
                0,
            )
        axol.atomic.copy(l1_q, output=A.unpack(self.output, (seq, k)), core=self.core)
        axol.atomic.copy(l1_sc, output=A.unpack(self.scales, (seq, PWORD)), core=self.core)

    def emulate(self) -> None:  # type: ignore[override]
        """Mirror of the DPU datapath then act_had_quant's own reference.

        The sigmoid is the chained LUT, not exp: the DPU's table has ~1e-3 error of its own,
        and the multiply lands in float18, so modelling either with fp64 leaves a scatter of
        +-1 codes that looks like a bug and is not.
        """
        nq, seq, hd = self._dims()
        k = nq * hd
        attn = np.asarray(self.attn, np.float32).reshape(nq, seq, hd)
        gate = np.asarray(self.gate, np.float32).reshape(seq, k)
        lut = np.asarray(self.lut, np.float32).reshape(int(self.lut.shape[0]), PWORD)
        post = float(np.asarray(self.post, np.float32).reshape(-1)[0])

        g = emu.rf18(emu.rf18(gate) + emu.rf18(np.float32(0.0))).reshape(1, -1)
        acc = emu.apply_lut(g, lut[0:1])
        for kk in range(1, lut.shape[0]):
            acc = acc + emu.apply_lut(g, lut[kk : kk + 1])
        sig = emu.rf18(acc.reshape(seq, k) * emu.rf18(np.float32(post)))
        # The gather IS the transpose: (num_q, seq, hd) read per token -> one row of k.
        y = emu.rf18(sig * emu.rf18(attn.transpose(1, 0, 2).reshape(seq, k)))

        codes, base = _had_quant_reference(y.astype(np.float32), int(self.qmax))
        np.asarray(self.output)[...] = codes.reshape(seq, k // PWORD, PWORD)
        np.asarray(self.scales)[...] = base.reshape(seq, 1, 1)


axq_gate_quant_rvv = register_op(
    AxQGateQuantRvv,
    "llm.axq_gate_quant_rvv",
    generation=HardwareGeneration.EUROPA,
    atomic=False,
)
