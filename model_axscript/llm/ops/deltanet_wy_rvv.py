# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The RVV halves of the WY/UT DeltaNet sub-chunk (llm.deltanet_wy_front / llm.deltanet_wy_back).

One sub-chunk per call (seq = T). The front solves for Vnew and builds P, the decayed K^T and
A_t from the IMC Grams and K S0; the IMC then forms [P; Kd^T] Vnew (llm.imc_limb_mm), the
readout and the state update in one load of Vnew; the back adds A_t Q S0 to the readout
and folds the state. See deltanet_chunk_rvv.c for the chunk algebra.
"""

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

_F32 = "float32x64"
_BUF = MetisTypes[tir.Buffer, "..."]
_FRONT, _BACK = "rvv_deltanet_wy_front", "rvv_deltanet_wy_back"
rvv_intrinsic(
    _FRONT,
    "deltanet_wy_front_rvv",
    ("k", "v", "ks0", "g", "beta", "kk", "qk", "vnew", "pm", "kdt", "av"),
)
rvv_intrinsic(_BACK, "deltanet_wy_back_rvv", ("qs0", "oi", "u", "av", "ss", "state", "out"))


def _per_head(cores, bh, emit):
    """Run ``emit(core, band, tile, src)`` once per core over its band of heads, one head per tile."""

    def band(lo, hi, core):
        with A.tiles(hi - lo, num_tiles=hi - lo) as tile:
            emit(core, hi - lo, tile, tir.Ramp(tile.base + lo, tile.stride, tile.lanes))

    shard_bands(cores, bh, None, band)


def _stage(srcs, outs, band, tile, src, core, name, extra=()):
    """DMA the head's operands into L1, run the extern on them + ``extra``, DMA its results out."""
    l1_in = []
    for s in srcs:
        b = A.alloc_buffer((band, *s.shape[1:]), "float32", scope=A.L1)
        axol.atomic.copy(s.tile(src, dim=0), output=b.tile(tile, dim=0))
        l1_in.append(b.tile(tile, dim=0))
    l1_out = [A.alloc_buffer((band, *o.shape[1:]), "float32", scope=A.L1) for o in outs]
    with A.Invoke(core=core):
        A.extern(name, *l1_in, *extra, *(b.tile(tile, dim=0) for b in l1_out))
    for b, o in zip(l1_out, outs):
        axol.atomic.copy(b.tile(tile, dim=0), output=o.tile(src, dim=0))


class DeltaNetWyFront(ScriptOp):
    """(vnew, pm, kdt, av) of one sub-chunk per head."""

    k = Arg(_BUF, description="(bh, T, dk/64) key rows.")
    v = Arg(_BUF, description="(bh, T, dv/64) value rows.")
    ks0 = Arg(_BUF, description="(bh, T, dv/64) K S0.")
    g = Arg(_BUF, description="(bh, T/64) LOG decay.")
    beta = Arg(_BUF, description="(bh, T/64) beta.")
    kk = Arg(_BUF, description="(bh, T, T/64) RAW Gram K K^T.")
    qk = Arg(_BUF, description="(bh, T, T/64) RAW Gram Q K^T.")
    vnew = Arg(_BUF | BufferInfo, default=None, is_output=True, kw=True)
    pm = Arg(_BUF | BufferInfo, default=None, is_output=True, kw=True)
    kdt = Arg(_BUF | BufferInfo, default=None, is_output=True, kw=True)
    av = Arg(_BUF | BufferInfo, default=None, is_output=True, kw=True)
    cores = Arg(int | tuple[int, ...] | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        bh, n, _ = (int(s) for s in self.k.shape)
        if n % PWORD or n > 2 * PWORD:
            raise ValueError(f"k {tuple(self.k.shape)} must be one or two {PWORD}-row chunks")
        if tuple(int(s) for s in self.kk.shape) != (bh, n, n // PWORD):
            raise ValueError(
                f"Grams {tuple(self.kk.shape)} must be one chunk of k {tuple(self.k.shape)}"
            )

    def infer_outputs(self) -> dict[str, BufferInfo]:
        bh, n, kb = (int(s) for s in self.k.shape)
        nb, sc = int(self.v.shape[2]), self.k.scope()
        shapes = {
            "vnew": (bh, n, nb),
            "pm": (bh, n, n // PWORD),
            "kdt": (bh, kb * PWORD, n // PWORD),
            "av": (bh, n // PWORD),
        }
        return {k: BufferInfo(shape=s, dtype=_F32, scope=sc) for k, s in shapes.items()}

    def implementation(self) -> None:
        bh, n, kb = (int(s) for s in self.k.shape)
        dk, dv = kb * PWORD, int(self.v.shape[2]) * PWORD
        u = A.unpack
        srcs = (
            u(self.k, (bh, n, dk)),
            u(self.v, (bh, n, dv)),
            u(self.ks0, (bh, n, dv)),
            u(self.g, (bh, n)),
            u(self.beta, (bh, n)),
            u(self.kk, (bh, n, n)),
            u(self.qk, (bh, n, n)),
        )
        outs = (
            u(self.vnew, (bh, n, dv)),
            u(self.pm, (bh, n, n)),
            u(self.kdt, (bh, dk, n)),
            u(self.av, (bh, n)),
        )
        _per_head(
            self.cores,
            bh,
            lambda core, band, tile, src: _stage(srcs, outs, band, tile, src, core, _FRONT),
        )

    def emulate(self) -> None:  # type: ignore[override]
        k, v, ks0 = (to_scalar(x).astype(np.float64) for x in (self.k, self.v, self.ks0))
        g, beta = (to_scalar(x).astype(np.float64) for x in (self.g, self.beta))
        kk, qk = (to_scalar(x).astype(np.float64) for x in (self.kk, self.qk))
        gc = np.cumsum(g, axis=1)
        ratio = np.tril(np.exp(np.minimum(gc[:, :, None] - gc[:, None, :], 0)))
        n = gc.shape[1]
        lm = np.tril(beta[:, :, None] * ratio * kk, -1)
        rhs = beta[..., None] * (v - np.exp(gc)[..., None] * ks0)
        to_scalar(self.vnew)[...] = np.linalg.solve(np.eye(n) + lm, rhs)
        to_scalar(self.pm)[...] = ratio * qk
        to_scalar(self.kdt)[...] = np.swapaxes(ratio[:, -1, :, None] * k, 1, 2)
        to_scalar(self.av)[...] = np.exp(gc)


class DeltaNetWyBack(ScriptOp):
    """out = A_t Q S0 + P Vnew; state <- A_T ss state + Kd^T Vnew (in place)."""

    qs0 = Arg(_BUF, description="(bh, T, dv/64) Q S0.")
    oi = Arg(_BUF, description="(bh, T, dv/64) P Vnew.")
    u = Arg(_BUF, description="(bh, dk, dv/64) Kd^T Vnew.")
    av = Arg(_BUF, description="(bh, T/64) A_t.")
    state_scale = Arg(_BUF, description="(1, 1, 1) state scale.")
    state = Arg(_BUF, description="(bh, dk, dv/64) recurrent state, updated IN PLACE.")
    output = Arg(_BUF | BufferInfo, default=None, is_output=True, kw=True)
    cores = Arg(int | tuple[int, ...] | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        if tuple(self.oi.shape) != tuple(self.qs0.shape):
            raise ValueError(f"oi {tuple(self.oi.shape)} must match qs0 {tuple(self.qs0.shape)}")
        if int(self.qs0.shape[1]) % PWORD:
            raise ValueError(f"qs0 {tuple(self.qs0.shape)} must hold whole {PWORD}-row chunks")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        return {
            "output": BufferInfo(
                shape=tuple(int(s) for s in self.qs0.shape), dtype=_F32, scope=self.qs0.scope()
            )
        }

    def implementation(self) -> None:
        bh, n, nb = (int(s) for s in self.qs0.shape)
        dk, dv = int(self.u.shape[1]), nb * PWORD
        un = A.unpack
        state = un(self.state, (bh, dk, dv))
        srcs = (
            un(self.qs0, (bh, n, dv)),
            un(self.oi, (bh, n, dv)),
            un(self.u, (bh, dk, dv)),
            un(self.av, (bh, n)),
        )
        out = un(self.output, (bh, n, dv))

        def emit(core, band, tile, src):
            ss = A.alloc_buffer((1, PWORD), "float32", scope=A.L1)
            axol.atomic.copy(un(self.state_scale, (1, PWORD)), output=ss, core=core)
            l1_s = A.alloc_buffer((band, dk, dv), "float32", scope=A.L1)
            axol.atomic.copy(state.tile(src, dim=0), output=l1_s.tile(tile, dim=0))
            _stage(srcs, (out,), band, tile, src, core, _BACK, (ss, l1_s.tile(tile, dim=0)))
            axol.atomic.copy(l1_s.tile(tile, dim=0), output=state.tile(src, dim=0))

        _per_head(self.cores, bh, emit)

    def emulate(self) -> None:  # type: ignore[override]
        av = to_scalar(self.av).astype(np.float64)
        ss = float(np.asarray(to_scalar(self.state_scale)).reshape(-1)[0])
        to_scalar(self.output)[...] = av[..., None] * to_scalar(self.qs0) + to_scalar(self.oi)
        st = to_scalar(self.state)
        st[...] = (av[:, -1] * ss)[:, None, None] * st + to_scalar(self.u)


deltanet_wy_front = register_op(
    DeltaNetWyFront, "llm.deltanet_wy_front", generation=HardwareGeneration.EUROPA, atomic=False
)
deltanet_wy_back = register_op(
    DeltaNetWyBack, "llm.deltanet_wy_back", generation=HardwareGeneration.EUROPA, atomic=False
)
