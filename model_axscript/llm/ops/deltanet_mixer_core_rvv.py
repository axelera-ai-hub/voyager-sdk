#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Fused L2-norm(q) + L2-norm(k) + gated-delta step + gated RMSNorm (llm.deltanet_mixer_core_rvv).

The mixer chains these four RVV ops 1:1 -- L2-norm(q)/L2-norm(k) feed the recurrence,
whose readout feeds the gated RMSNorm -- and none of the three intermediates
(normalized q, normalized k, the step readout) are needed for anything else. Run
separately, each is its own kernel launch: its own DDR round trip in and out, its own
dcache_invalidate_buffer pass, and (deltanet_l2norm_rvv / deltanet_gated_rmsnorm_rvv
specifically) no multicore sharding at all -- only deltanet_step_rvv shards today.

Fusing them keeps the three intermediates in L1 scratch (never touching DDR) and lets
one head-band multicore partition cover all four computations' work, not just the
step's. See deltanet_step_rvv.c for the algebra this reuses unchanged, and
deltanet_l2norm_rvv.c / deltanet_gated_rmsnorm_rvv.c for the two norms'.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from axelera.compiler.alto import script as A
import axelera.compiler.alto.axol as axol
from axelera.compiler.alto.axol import intrinsic_registry
from axelera.compiler.alto.axol.core.matmul._common import shards
from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgument, FunctionArgumentType
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
import numpy as np
from tvm import tir

from ._rvv import core_ids, kernel_source, shard_bands, sigmoid, to_scalar, unique_id

_INTRINSIC_NAME = "rvv_deltanet_mixer_core"
_CALL_HEADS = 2  # per RVV call: its D$ eviction against the state DMA it overlaps

intrinsic_registry.set(
    name=_INTRINSIC_NAME,
    arguments=[
        FunctionArgument(name="q", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="k", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="v", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="a", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="b", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="pos_a", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="dt_bias", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="z", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="gnorm_weight", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="state", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="qn", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="kn", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="ot", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="out", type=FunctionArgumentType.DLTENSOR),
        FunctionArgument(name="q_scale", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="k_scale", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="l2norm_eps", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="gnorm_eps", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="gate_lo", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="head", type=FunctionArgumentType.UINT64),
    ],
    implementation=kernel_source("deltanet_mixer_core_rvv"),
)


def _float_bits(value: float) -> int:
    import struct

    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def max_band(heads: int, cores) -> int:
    """The most of ``heads`` one of ``cores`` gets, as the ops shard them."""
    ids = core_ids(cores)
    return max(hi - lo for _, lo, hi in shards(heads, ids)) if ids else heads


def head_rows(buf, h, n=1):
    """Rows [h, h + n): row tiles slice DMAs only; an extern gets the whole buffer."""
    return buf.tile(tir.Ramp(h, 1, n), dim=0)


def mixer_buffers(band: int, dk: int, dv: int) -> dict:
    """One core's L1 staging for ``band`` heads (the state in parts of _CALL_HEADS)."""
    l1 = {n: A.alloc_buffer((band, dk), "float32", scope=A.L1) for n in ("q", "k", "qn", "kn")}
    l1.update(
        {n: A.alloc_buffer((band, dv), "float32", scope=A.L1) for n in ("v", "z", "ot", "out")}
    )
    l1["gates"] = [A.alloc_buffer((1, PWORD), "float32", scope=A.L1) for _ in range(4)]
    l1["gnorm"] = A.alloc_buffer((1, dv), "float32", scope=A.L1)
    l1["parts"] = [(h, min(_CALL_HEADS, band - h)) for h in range(0, band, _CALL_HEADS)]
    l1["state"] = [A.alloc_buffer((n, dk, dv), "float32", scope=A.L1) for _, n in l1["parts"]]
    return l1


def emit_mixer(
    op, core, lo: int, l1: dict, small, state_s, out_rows, sid, front=None, state_d=None
) -> None:
    """Heads [lo, lo + band) on ``core``, channel 0 only; ``state_s=None`` steps ``l1``'s state."""
    state_d = state_s if state_d is None else state_d
    for i, (src, dst) in enumerate(small):
        axol.atomic.copy(src, output=dst, channel=0, id=sid("in", i), core=core)
    parts = l1["parts"]

    def load(j):
        if state_s is not None and j < len(parts):
            h, n = parts[j]
            axol.atomic.copy(
                head_rows(state_s, lo + h, n),
                output=l1["state"][j],
                channel=0,
                id=sid("s", j),
                core=core,
            )

    load(0)
    for i in range(len(small)):
        A.waits(sid("in", i))
    if front is not None:
        front()
    for j, (h, n) in enumerate(parts):
        if j >= 2:
            A.waits(sid("o", j - 2))
        if state_s is not None:
            A.waits(sid("s", j))
        load(j + 1)
        with A.Invoke(core=core):
            A.extern(
                _INTRINSIC_NAME,
                l1["q"],
                l1["k"],
                l1["v"],
                *l1["gates"],
                l1["z"],
                l1["gnorm"],
                l1["state"][j],
                l1["qn"],
                l1["kn"],
                l1["ot"],
                l1["out"],
                _float_bits(op.q_scale),
                _float_bits(op.k_scale),
                _float_bits(op.q_eps),
                _float_bits(op.gnorm_eps),
                lo + h,
                h,
            )
        axol.atomic.copy(
            l1["state"][j],
            output=head_rows(state_d, lo + h, n),
            channel=0,
            id=sid("o", j),
            core=core,
        )
    for j in range(max(len(parts) - 2, 0), len(parts)):
        A.waits(sid("o", j))
    if out_rows is not None:
        axol.atomic.copy(l1["out"], output=out_rows, core=core)


class DeltaNetMixerCoreRvv(ScriptOp):
    """One decode step's q/k L2-norm + gated-delta recurrence + gated RMSNorm, fused."""

    q = Arg(MetisTypes[tir.Buffer, "..."], description="(bh, dk/64) float32x64 raw query.")
    k = Arg(MetisTypes[tir.Buffer, "..."], description="(bh, dk/64) float32x64 raw key.")
    v = Arg(MetisTypes[tir.Buffer, "..."], description="(bh, dv/64) float32x64 value.")
    a = Arg(
        MetisTypes[tir.Buffer, "..."], description="(1, 1) float32x64 in_proj_a, head in lane."
    )
    b = Arg(
        MetisTypes[tir.Buffer, "..."], description="(1, 1) float32x64 in_proj_b, head in lane."
    )
    pos_a = Arg(
        MetisTypes[tir.Buffer, "..."], description="(1, 1) float32x64 exp(A_log), head in lane."
    )
    dt_bias = Arg(
        MetisTypes[tir.Buffer, "..."], description="(1, 1) float32x64 softplus bias, head in lane."
    )
    z = Arg(
        MetisTypes[tir.Buffer, "..."], description="(bh, dv/64) float32x64 gated-RMSNorm gate."
    )
    gnorm_weight = Arg(
        MetisTypes[tir.Buffer, "..."], description="(1, dv/64) float32x64, shared across heads."
    )
    state = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(bh, dk, dv/64) float32x64 recurrent state, updated IN PLACE.",
    )
    q_eps = Arg(float, default=1e-6, kw=True, description="L2-norm eps, shared by q and k.")
    q_scale = Arg(float, default=1.0, kw=True, description="Applied after normalising q.")
    k_scale = Arg(float, default=1.0, kw=True, description="Applied after normalising k.")
    gnorm_eps = Arg(float, default=1e-6, kw=True, description="Gated-RMSNorm eps.")
    num_heads = Arg(int, kw=True, description="Number of valid head lanes.")
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(bh, dv/64) float32x64 gated-RMSNorm output, or None to auto-allocate.",
    )
    core = Arg(int | None, default=None, kw=True, description="Optional AI core to run on.")
    cores = Arg(
        int | tuple[int, ...] | None,
        default=None,
        kw=True,
        description="AI cores to distribute the heads across, as deltanet_step_rvv.",
    )
    generation = Arg(
        HardwareGeneration | None,
        default=None,
        kw=True,
        description="Optional hardware generation.",
    )

    def validate(self) -> None:
        q_shape = tuple(int(s) for s in self.q.shape)
        if len(q_shape) != 2:
            raise ValueError(f"q must be (bh, blocks) lane-packed, got {q_shape}")
        for name in ("k", "v", "z"):
            shape = tuple(int(s) for s in getattr(self, name).shape)
            if shape[0] != q_shape[0]:
                raise ValueError(f"{name} shape {shape} must agree with q {q_shape} on bh")
        for name in ("q", "k", "v", "a", "b", "pos_a", "dt_bias", "z", "gnorm_weight", "state"):
            dtype = getattr(self, name).dtype
            if dtype != "float32x64":
                raise ValueError(f"{name} dtype must be 'float32x64', got '{dtype}'")
        for name in ("a", "b", "pos_a", "dt_bias"):
            shape = tuple(int(s) for s in getattr(self, name).shape)
            if shape != (1, 1):
                raise ValueError(f"{name} must be (1, 1) lane-packed, got {shape}")
        bh = q_shape[0]
        dk, dv = self._dims()
        if tuple(int(s) for s in self.gnorm_weight.shape) != (1, dv // PWORD):
            raise ValueError(
                f"gnorm_weight must be (1, {dv // PWORD}), got {tuple(self.gnorm_weight.shape)}"
            )
        state_shape = tuple(int(s) for s in self.state.shape)
        if state_shape != (bh, dk, dv // PWORD):
            raise ValueError(
                f"state must be ({bh}, {dk}, {dv // PWORD}) for dk={dk} dv={dv}, "
                f"got {state_shape}"
            )
        if not 0 < int(self.num_heads) <= min(bh, PWORD):
            raise ValueError(f"num_heads must be in [1, {min(bh, PWORD)}], got {self.num_heads}")
        # state + qn/kn/ot scratch, staged in L1 for the whole call, per core's band of heads.
        band = max_band(bh, self.cores)
        l1_bytes = (band * dk * dv + band * (2 * dk + 2 * dv) + 4 * band * dv) * 4
        if l1_bytes > 3 * 1024 * 1024:
            raise ValueError(
                f"bh={bh} (band={band}) dk={dk} dv={dv} needs {l1_bytes / 2**20:.1f} MB of L1"
            )

    def _dims(self) -> tuple[int, int]:
        return int(self.q.shape[1]) * PWORD, int(self.v.shape[1]) * PWORD

    def infer_outputs(self) -> dict[str, BufferInfo]:
        return {
            "output": BufferInfo(
                shape=tuple(int(s) for s in self.v.shape),
                dtype=self.v.dtype,
                scope=self.v.scope(),
            )
        }

    def implementation(self) -> None:
        shard_bands(self.cores, int(self.q.shape[0]), self.core, self._emit_heads)

    def _emit_heads(self, lo: int, hi: int, core) -> None:
        """Emit the fused computation for heads [lo, hi) on ``core``."""
        bh = int(self.q.shape[0])
        dk, dv = self._dims()

        q_s = A.unpack(self.q, (bh, dk))
        k_s = A.unpack(self.k, (bh, dk))
        v_s = A.unpack(self.v, (bh, dv))
        z_s = A.unpack(self.z, (bh, dv))
        state_s = A.unpack(self.state, (bh, dk, dv))
        out_s = A.unpack(self.output, (bh, dv))
        # The per-head gates stay lane-packed; the kernel reads lane gate_lo + h.
        gates_s = [A.unpack(getattr(self, n), (1, PWORD)) for n in ("a", "b", "pos_a", "dt_bias")]
        gnorm_weight_s = A.unpack(self.gnorm_weight, (1, dv))

        band = hi - lo
        uid = unique_id()

        def sid(*parts):
            return "_".join(map(str, ("dnmix", uid, core, *parts)))

        l1 = mixer_buffers(band, dk, dv)
        small = [
            (gnorm_weight_s, l1["gnorm"]),
            *zip(gates_s, l1["gates"]),
            *(
                (head_rows(src, lo, band), l1[n])
                for src, n in zip((q_s, k_s, v_s, z_s), ("q", "k", "v", "z"))
            ),
        ]
        emit_mixer(self, core, lo, l1, small, state_s, head_rows(out_s, lo, band), sid)

    def emulate(self) -> None:  # type: ignore[override]
        q = to_scalar(self.q).astype(np.float32)
        k = to_scalar(self.k).astype(np.float32)
        v = to_scalar(self.v).astype(np.float32)
        z = to_scalar(self.z).astype(np.float32)
        gnorm_weight = to_scalar(self.gnorm_weight).astype(np.float32)[0]
        a, b, pos_a, dt_bias = (
            to_scalar(getattr(self, n))[0].astype(np.float32)
            for n in ("a", "b", "pos_a", "dt_bias")
        )
        state = to_scalar(self.state)
        out = to_scalar(self.output)

        # The scalar Args arrive as TVM FloatImm under interpret(), not Python floats,
        # and numpy ufuncs reject them ("FloatImm has no attribute sqrt"). Coerce once
        # here so the op is usable in host-side interpret() validation, not just on device.
        n = int(self.num_heads)
        out[:n] = reference(
            q[:n],
            k[:n],
            v[:n],
            z[:n],
            gnorm_weight,
            a,
            b,
            pos_a,
            dt_bias,
            state[:n],
            float(self.q_scale),
            float(self.k_scale),
            float(self.q_eps),
            float(self.gnorm_eps),
        )


def reference(
    q, k, v, z, gnorm_weight, a, b, pos_a, dt_bias, state, q_scale, k_scale, q_eps, gnorm_eps
) -> np.ndarray:
    """The mixer's numpy mirror over ``len(state)`` heads; updates ``state`` in place."""
    x = a + dt_bias
    softplus = np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
    alpha = np.exp(-pos_a * softplus)
    beta = sigmoid(b)
    out = np.zeros((len(state), v.shape[-1]), np.float32)
    for h in range(len(state)):
        qn = q[h] * q_scale / np.sqrt((q[h] * q[h]).sum() + q_eps)
        kn = k[h] * k_scale / np.sqrt((k[h] * k[h]).sum() + q_eps)

        s = state[h].astype(np.float32)
        vnew = beta[h] * (v[h] - alpha[h] * (kn @ s))
        ot = alpha[h] * (qn @ s) + (qn @ kn) * vnew
        state[h] = alpha[h] * s + np.outer(kn, vnew)

        gscale = 1.0 / np.sqrt((ot * ot).mean() + gnorm_eps)
        silu = z[h] * sigmoid(z[h])
        out[h] = gnorm_weight * ot * gscale * silu
    return out


deltanet_mixer_core_rvv = register_op(
    DeltaNetMixerCoreRvv,
    "llm.deltanet_mixer_core_rvv",
    generation=HardwareGeneration.EUROPA,
    atomic=False,
)
