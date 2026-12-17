# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""One gated-DeltaNet decode step per core on its own heads (llm.deltanet_decode_rvv)."""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from axelera.compiler.alto import script as A
import axelera.compiler.alto.axol as axol
from axelera.compiler.alto.axol.core.matmul._common import shards
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.interpreter import emulation as emu
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
import numpy as np
from tvm import tir

from ._rvv import core_ids, rvv_intrinsic, sigmoid, to_scalar, unique_id
from .act_had_quant_i8_rvv import _BLOCK, _SCRATCH, reference
from .causal_conv1d import fir_datapath
from .deltanet_mixer_core_rvv import emit_mixer, head_rows, mixer_buffers
from .deltanet_mixer_core_rvv import reference as mixer_reference
from .rot_int4_rvv import rotate

_INTRINSIC_NAME = "rvv_deltanet_front"
_AMAX, _APPLY = "rvv_had_amax_i8", "rvv_had_quant_apply_i8"

rvv_intrinsic(_INTRINSIC_NAME, "deltanet_front_rvv", ("x", "q", "k", "v"), ("block", "rep"))
rvv_intrinsic(_AMAX, "had_amax_i8_rvv", ("x", "tmp", "amax"), shared=("_had_quant_common",))
rvv_intrinsic(
    _APPLY,
    "had_quant_apply_i8_rvv",
    ("tmp", "amaxes", "q", "sc"),
    ("qmax",),
    shared=("_had_quant_common",),
)

_F32 = "float32x64"


class DeltaNetDecodeRvv(ScriptOp):
    """conv + silu + q/k rotation + the mixer over R tokens, row r continuing row r-1's state."""

    proj = Arg(MetisTypes[tir.Buffer, "..."], description="(R, n) float32x64 in_proj output.")
    conv_weight = Arg(MetisTypes[tir.Buffer, "..."], description="(K, conv_pw) float32x64.")
    conv_state = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(1, K-1, conv_pw) float32x64 conv window, updated IN PLACE.",
    )
    state_scale = Arg(
        MetisTypes[tir.Buffer, "..."], description="(1, 1, 1) float32x64: 1 continues, 0 resets."
    )
    pos_a = Arg(MetisTypes[tir.Buffer, "..."], description="(1, 1) float32x64 exp(A_log).")
    dt_bias = Arg(MetisTypes[tir.Buffer, "..."], description="(1, 1) float32x64 softplus bias.")
    gnorm_weight = Arg(MetisTypes[tir.Buffer, "..."], description="(1, dv/64) float32x64.")
    state = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(bh, dk, dv/64) float32x64 recurrent state, updated IN PLACE.",
    )
    state_out = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(R, bh, dk, dv/64): row r's state in slot r instead of in place.",
    )
    conv_out = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(R, 1, K-1, conv_pw): row r's conv window in slot r instead of in place.",
    )
    row = Arg(
        int | None,
        default=None,
        kw=True,
        description="A batch's row: state is a (rows, bh, dk, dv/64) and conv_state a (rows, 1, "
        "K-1, conv_pw) table, and this one-token step reads and writes row `row` of each IN "
        "PLACE (a split build's decode, one call per sequence).",
    )
    num_key_heads = Arg(int, kw=True, description="Key heads; bh / num_key_heads per key head.")
    q_eps = Arg(float, default=1e-6, kw=True, description="L2-norm eps, shared by q and k.")
    q_scale = Arg(float, default=1.0, kw=True, description="Applied after normalising q.")
    k_scale = Arg(float, default=1.0, kw=True, description="Applied after normalising k.")
    gnorm_eps = Arg(float, default=1e-6, kw=True, description="Gated-RMSNorm eps.")
    qmax = Arg(int, default=127, kw=True, description="Quantization ceiling.")
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(R, bh*dv/64) int8x64 rotated, quantized gated-RMSNorm output.",
    )
    scales = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(R, 1) float32x64 the rows' scales, broadcast.",
    )
    cores = Arg(
        int | tuple[int, ...] | None, default=None, kw=True, description="AI cores for the heads."
    )
    generation = Arg(
        HardwareGeneration | None,
        default=None,
        kw=True,
        description="Optional hardware generation.",
    )

    def _dims(self):
        lead = 0 if self.row is None else 1  # a row table's leading axis
        bh, dk, nbv = (int(s) for s in self.state.shape[lead : lead + 3])  # emulation: + lanes
        nk = int(self.num_key_heads)
        return bh, nk, dk, nbv * PWORD, int(self.conv_weight.shape[0])

    def _rows(self) -> int:
        return int(self.proj.shape[0])

    def _check_row(self) -> None:
        """``row`` addresses a batch's state tables, one token in place."""
        if self.row is None:
            return
        if self.state_out is not None:
            raise ValueError(
                "row= steps a batch row in place; state_out writes one sequence's verify slots"
            )
        if len(self.state.shape) != 4 or len(self.conv_state.shape) != 4:
            raise ValueError(
                f"row= needs (rows, bh, dk, dv/64) and (rows, 1, K-1, conv_pw) tables, got "
                f"{tuple(self.state.shape)} and {tuple(self.conv_state.shape)}"
            )
        rows = int(self.state.shape[0])
        if not 0 <= int(self.row) < rows or int(self.conv_state.shape[0]) != rows:
            raise ValueError(
                f"row {self.row} of a {rows}-row state table (conv table "
                f"{int(self.conv_state.shape[0])} rows)"
            )

    def validate(self) -> None:
        self._check_row()
        bh, nk, dk, dv, ck = self._dims()
        conv_pw = (2 * nk * dk + bh * dv) // PWORD
        if bh % nk or dk % PWORD:
            raise ValueError(f"{bh} value heads must group {nk} key heads of dk {dk}")
        if tuple(int(s) for s in self.conv_weight.shape) != (ck, conv_pw):
            raise ValueError(
                f"conv_weight must be ({ck}, {conv_pw}), got {self.conv_weight.shape}"
            )
        n = int(self.proj.shape[-1])
        if n < conv_pw + bh * dv // PWORD + 2 or n % (dv // PWORD) or conv_pw % (dv // PWORD):
            raise ValueError(f"proj {self.proj.shape} is too short for q|k|v|z|b|a")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        bh, _, _, dv, _ = self._dims()
        return {
            "output": BufferInfo(
                shape=(self._rows(), bh * dv // PWORD), dtype="int8x64", scope=self.proj.scope()
            ),
            "scales": BufferInfo(shape=(self._rows(), 1), dtype=_F32, scope=self.proj.scope()),
        }

    def implementation(self) -> None:
        bh, nk, _, _, _ = self._dims()
        rep = bh // nk
        ids = core_ids(self.cores)
        # Bands of whole key-head groups, so each core's q/k channels are its own.
        bands = list(shards(nk, ids)) if ids else [(None, 0, nk)]
        cores = [c for c, _, _ in bands]

        def sync():
            if len(cores) > 1:
                A.barrier(*cores)

        amaxes = A.alloc_buffer((self._rows() * len(bands), PWORD), "float32", scope=A.DDR)
        for i, (core, lo, hi) in enumerate(bands):
            with A.AICore(core=core):
                sync()
                self._emit(lo * rep, hi * rep, core, i, sync, amaxes)
                sync()

    def _emit(self, lo: int, hi: int, core, i: int, sync, amaxes) -> None:
        bh, nk, dk, dv, ck = self._dims()
        rep, band, km1, R = bh // nk, hi - lo, ck - 1, self._rows()
        nbk, nbv = dk // PWORD, dv // PWORD
        key_pw, conv_pw = nk * nbk, (2 * nk * dk + bh * dv) // PWORD
        z_off = conv_pw
        b_off = z_off + bh * nbv
        if band * dv % _BLOCK:
            raise ValueError(f"{band} heads of dv {dv} are not whole {_BLOCK}-rotation blocks")
        uid = unique_id()

        # This band's conv channels [q | k | v]: (source block, L1 block, width).
        kw = band // rep * nbk
        spans = list(
            zip(
                (lo // rep * nbk, key_pw + lo // rep * nbk, 2 * key_pw + lo * nbv),
                (0, kw, 2 * kw),
                (kw, kw, band * nbv),
            )
        )
        nb = 2 * kw + band * nbv
        x_l1 = A.alloc_buffer((ck, nb), _F32, scope=A.L1)
        w_l1 = A.alloc_buffer((ck, nb), _F32, scope=A.L1)
        o_l1 = A.alloc_buffer((ck, nb), _F32, scope=A.L1)
        s_l1 = A.alloc_buffer((1, 1), _F32, scope=A.L1)
        l1 = mixer_buffers(band, dk, dv)
        n_amax = int(amaxes.shape[0]) // R
        tmp, amax, all_l1 = (
            [A.alloc_buffer(shape, "float32", scope=A.L1) for _ in range(R)]
            for shape in ((1, band * dv + _SCRATCH), (1, PWORD), (n_amax, PWORD))
        )
        q_l1 = A.alloc_buffer((1, band * dv), "int8", scope=A.L1)
        sc_l1 = A.alloc_buffer((1, PWORD), "float32", scope=A.L1)

        n_pw = int(self.proj.shape[-1])
        proj_s = A.unpack(self.proj, (R, n_pw * PWORD))
        proj_z = A.unpack(
            axol.atomic.reshape(self.proj, shape=(R * n_pw // nbv, nbv)), (R * n_pw // nbv, dv)
        )
        slots = self.state_out is not None
        if self.row is None:
            state_s = A.unpack(self.state, (bh, dk, dv))
        else:  # row `row` of the batch's table, as a region of the whole buffer
            b = int(self.row)
            table = A.unpack(self.state, (int(self.state.shape[0]) * bh, dk, dv))
            state_s = table.tile(slice(b * bh, (b + 1) * bh), dim=0)
        state_d = A.unpack(self.state_out, (R * bh, dk, dv)) if slots else state_s

        def window(r, so, n):  # the conv window row r leaves (r = -1: the input one)
            if self.row is not None:
                return self.conv_state[int(self.row), 0, :, so : so + n]
            if r < 0 or not slots:
                return self.conv_state[0, :, so : so + n]
            return self.conv_out[r, 0, :, so : so + n]

        def slot(buf, r):  # slot r of a (slots*bh, dk, dv) state view
            return buf.tile(slice(r * bh, (r + 1) * bh), dim=0) if slots else buf

        def sid(r, *parts):
            return "_".join(map(str, ("dndec", uid, core, r, *parts)))

        for r in range(R):

            small = (
                []
                if r
                else [
                    (A.unpack(self.gnorm_weight, (1, dv)), l1["gnorm"]),
                    *zip(
                        (A.unpack(self.pos_a, (1, PWORD)), A.unpack(self.dt_bias, (1, PWORD))),
                        l1["gates"][2:],
                    ),
                    (self.state_scale[0, :, :], s_l1),
                ]
            )
            small += [
                *zip(
                    (
                        proj_s[r : r + 1, (b_off + 1) * PWORD : (b_off + 2) * PWORD],
                        proj_s[r : r + 1, b_off * PWORD : (b_off + 1) * PWORD],
                    ),
                    l1["gates"][:2],
                ),
                (head_rows(proj_z, r * n_pw // nbv + z_off // nbv + lo, band), l1["z"]),
            ]
            for so, d, n in spans:
                small += [
                    (o_l1[1:ck, d : d + n] if r else window(-1, so, n), x_l1[0:km1, d : d + n]),
                    (self.proj[r : r + 1, so : so + n], x_l1[km1:ck, d : d + n]),
                ] + ([] if r else [(self.conv_weight[:, so : so + n], w_l1[:, d : d + n])])

            def front():
                fir_datapath(x_l1, w_l1, o_l1, ck, 1, core, scale_l1=s_l1, window=True)
                with A.Invoke(core=core):
                    A.extern(
                        _INTRINSIC_NAME,
                        A.unpack(o_l1, (ck, nb * PWORD)),
                        l1["q"],
                        l1["k"],
                        l1["v"],
                        dk,
                        rep,
                    )

            # Row r > 0 steps the state row r - 1 left in L1 (and stored to its slot).
            emit_mixer(
                self,
                core,
                lo,
                l1,
                small,
                None if r else state_s,
                None,
                lambda *p, r=r: sid(r, *p),
                front,
                state_d=slot(state_d, r),
            )
            with A.Invoke(core=core):
                A.extern(_AMAX, l1["out"], tmp[r], amax[r])
            axol.atomic.copy(
                amax[r],
                output=amaxes[r * n_amax + i : r * n_amax + i + 1, :],
                channel=0,
                id=sid(r, "amax"),
                core=core,
            )
            A.waits(sid(r, "amax"))
            # The new window [scaled state[1:], input], rows 1.. of the FIR's output.
            for so, d, n in spans:
                axol.atomic.copy(o_l1[1:ck, d : d + n], output=window(r, so, n), core=core)
        # act_had_quant_i8_rvv of each row, each core its slice at the amax of all of them.
        sync()
        for r in range(R):
            axol.atomic.copy(
                amaxes[r * n_amax : (r + 1) * n_amax, :],
                output=all_l1[r],
                channel=0,
                id=sid(r, "amaxes"),
                core=core,
            )
        for r in range(R):
            A.waits(sid(r, "amaxes"))
            with A.Invoke(core=core):
                A.extern(_APPLY, tmp[r], all_l1[r], q_l1, sc_l1, int(self.qmax))
            axol.atomic.copy(
                q_l1,
                output=A.unpack(self.output, (R, bh * dv))[r : r + 1, lo * dv : hi * dv],
                core=core,
            )
            if i == 0:
                axol.atomic.copy(
                    sc_l1, output=A.unpack(self.scales, (R, PWORD))[r : r + 1, :], core=core
                )

    def emulate(self) -> None:  # type: ignore[override]
        bh, nk, dk, dv, ck = self._dims()
        rep, km1, R = bh // nk, ck - 1, self._rows()
        cw = 2 * nk * dk + bh * dv
        w = emu.rf18(to_scalar(self.conv_weight).astype(np.float32).reshape(ck, cw))
        s = float(np.asarray(self.state_scale).reshape(-1)[0])
        # A batch row's step reads and writes row `row` of each table (numpy views).
        conv_view, state_view = to_scalar(self.conv_state), to_scalar(self.state)
        if self.row is not None:
            conv_view, state_view = conv_view[int(self.row)], state_view[int(self.row)]
        cstate = conv_view.reshape(km1, cw).copy()
        state = state_view.copy()
        out_q = np.asarray(self.output).reshape(R, -1).view(np.int8)
        out_s = np.asarray(self.scales).reshape(R, PWORD).view(np.float32)
        for r in range(R):
            proj = to_scalar(self.proj).astype(np.float32).reshape(R, -1)[r]
            xe = emu.rf18(np.concatenate([cstate * s, proj[None, :cw]]))
            acc = emu.rf18(w[km1] * xe[km1])
            for j in range(km1):
                acc = emu.rf18(acc + emu.rf18(w[j] * xe[j]))
            cstate = xe[1:]
            x = acc * sigmoid(acc)
            qk = rotate(x[None, : 2 * nk * dk].astype(np.float64), dk).astype(np.float32)[0]
            q = np.repeat(qk[: nk * dk].reshape(nk, dk), rep, axis=0)
            k = np.repeat(qk[nk * dk :].reshape(nk, dk), rep, axis=0)
            v = x[2 * nk * dk : cw].reshape(bh, dv)
            z = proj[cw : cw + bh * dv].reshape(bh, dv)
            b_off = cw + bh * dv
            a, b = proj[b_off + PWORD : b_off + 2 * PWORD], proj[b_off : b_off + PWORD]
            out = mixer_reference(
                q,
                k,
                v,
                z,
                to_scalar(self.gnorm_weight).reshape(-1),
                a,
                b,
                to_scalar(self.pos_a).reshape(-1),
                to_scalar(self.dt_bias).reshape(-1),
                state,
                float(self.q_scale),
                float(self.k_scale),
                float(self.q_eps),
                float(self.gnorm_eps),
            )
            q, sc = reference(out.reshape(1, -1), int(self.qmax))
            out_q[r], out_s[r] = q[0], sc[0]
            if self.state_out is not None:
                np.copyto(to_scalar(self.state_out)[r], state)
                np.copyto(to_scalar(self.conv_out)[r, 0], cstate.reshape(km1, -1))
        if self.state_out is None:
            np.copyto(state_view, state)
            np.copyto(conv_view, cstate.reshape(conv_view.shape))


deltanet_decode_rvv = register_op(
    DeltaNetDecodeRvv,
    "llm.deltanet_decode_rvv",
    generation=HardwareGeneration.EUROPA,
    atomic=False,
)
