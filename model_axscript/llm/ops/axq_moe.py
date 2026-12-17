# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The AxQ8 sparse-MoE channel mixer for one decode token: one routed expert per core."""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

import axelera.compiler.alto.axol as axol
import numpy as np
from axelera.compiler.alto import script as A
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
from tvm import tir

from ._rvv import bf16_bits, f32_bits, rvv_intrinsic, shape_of, shard_bands
from .act_had_quant_i8_rvv import _INTRINSIC_NAME as _AHQ
from .act_had_quant_i8_rvv import _SCRATCH
from .axq_mlp import axq_mlp
from .matmul import _tile_at
from .matmul_dpu_chain import matmul_dpu_chain
from .moe_pool_rebase import pool_rebase
from .quantized_matmul_activation import caller_buffer

_ROUTER, _TOPK, _COMBINE = "rvv_axq_moe_router", "rvv_axq_moe_topk", "rvv_axq_moe_combine"
rvv_intrinsic(
    _ROUTER,
    "axq_moe_router_rvv",
    ("x", "w", "wr", "xw", "out"),
    ("eps", "rows"),
    shared=("_had_quant_common",),
)
rvv_intrinsic(
    _TOPK,
    "axq_moe_topk_rvv",
    ("logits", "route"),
    ("per_band", "k"),
    shared=("_topk_common", "_moe_topk_common"),
)
rvv_intrinsic(_COMBINE, "axq_moe_combine_rvv", ("res", "ys", "shared", "route", "out"), ("k",))


def pack_router_bands(router_w: np.ndarray, gate_w: np.ndarray, bands: int) -> np.ndarray:
    """(E, H) router + (1, H) shared gate -> banded bf16 table; the last band carries the gate."""
    e, h = router_w.shape
    if e % bands:
        raise ValueError(f"{e} experts do not split into {bands} bands")
    per = e // bands
    out = np.zeros((bands, per + 1, h), np.uint16)
    out[:, :per] = bf16_bits(router_w).reshape(bands, per, h)
    out[-1, per] = bf16_bits(gate_w).reshape(h)
    return out.view(np.int8).reshape(bands * (per + 1), 2 * h // PWORD, PWORD)


def _bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


class AxQMoeRouterRvv(ScriptOp):
    """One core's band of router logits, fp32: ``out[t][r] = wr[r] . rmsnorm(x[t]) * w``."""

    x = Arg(MetisTypes[tir.Buffer, "..."], description="(T, H/64) float32x64 residual rows.")
    weight = Arg(MetisTypes[tir.Buffer, "..."], description="(1, H/64) float32x64 norm weight.")
    table = Arg(MetisTypes[tir.Buffer, "..."], description="(rows, 2H/64) int8x64 bf16 rows.")
    rows = Arg(int, kw=True, description="Valid rows in the band (<= 64).")
    eps = Arg(float, default=1e-6, kw=True, description="RMSNorm epsilon.")
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(T, 1) float32x64: lane r = logit of row r.",
    )

    def validate(self) -> None:
        if self.x.dtype != "float32x64" or self.table.dtype != "int8x64":
            raise ValueError("x must be float32x64 and table int8x64 (bf16 bits)")
        if not 0 < int(self.rows) <= min(64, shape_of(self.table)[0]):
            raise ValueError(f"rows {self.rows} vs table {shape_of(self.table)}")
        if shape_of(self.table)[-1] != 2 * shape_of(self.x)[-1]:
            raise ValueError(
                f"table {shape_of(self.table)} is not bf16 rows of x {shape_of(self.x)}"
            )

    def infer_outputs(self) -> dict[str, BufferInfo]:
        return {
            "output": BufferInfo(shape=(shape_of(self.x)[0], 1), dtype="float32x64", scope=A.DDR)
        }

    def implementation(self) -> None:
        t, k = shape_of(self.x)[0], shape_of(self.x)[-1] * PWORD
        n = shape_of(self.table)[0]
        l1_x = A.alloc_buffer((t, k), "float32", scope=A.L1)
        l1_w = A.alloc_buffer((1, k), "float32", scope=A.L1)
        l1_t = A.alloc_buffer((n, 2 * k), "int8", scope=A.L1)
        l1_xw = A.alloc_buffer((1, k), "float32", scope=A.L1)
        l1_o = A.alloc_buffer((t, PWORD), "float32", scope=A.L1)
        axol.atomic.copy(A.unpack(self.x, (t, k)), output=l1_x, core=self.core)
        axol.atomic.copy(A.unpack(self.weight, (1, k)), output=l1_w, core=self.core)
        axol.atomic.copy(A.unpack(self.table, (n, 2 * k)), output=l1_t, core=self.core)
        with A.Invoke(core=self.core):
            A.extern(_ROUTER, l1_x, l1_w, l1_t, l1_xw, l1_o, f32_bits(self.eps), int(self.rows))
        axol.atomic.copy(l1_o, output=A.unpack(self.output, (t, PWORD)), core=self.core)

    def emulate(self) -> None:  # type: ignore[override]
        t = shape_of(self.x)[0]  # numpy here carries the lane axis
        x = np.asarray(self.x).reshape(t, -1).view(np.float32).astype(np.float64)
        w = np.asarray(self.weight).reshape(-1).view(np.float32).astype(np.float64)
        rows = int(self.rows)
        tab = np.asarray(self.table).reshape(-1).view(np.uint16).reshape(-1, x.shape[1])[:rows]
        xn = x * w / np.sqrt(np.mean(x * x, -1, keepdims=True) + float(self.eps))
        out = np.zeros((t, PWORD), np.float32)
        out[:, :rows] = xn @ _bf16_to_f32(tab).astype(np.float64).T
        np.asarray(self.output).reshape(-1).view(np.float32)[:] = out.reshape(-1)


def route_reference(logits: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Expert ids (lowest id on ties) and renormalised softmax weights of one token."""
    order = np.argsort(-logits.astype(np.float64), kind="stable")[:k]
    top = logits[order].astype(np.float64)
    e = np.exp(top - top[0])
    return order, (e / e.sum()).astype(np.float32)


class AxQMoeTopkRvv(ScriptOp):
    """Top-k + renormalised softmax over banded logits, and the shared-expert sigmoid gate."""

    logits = Arg(MetisTypes[tir.Buffer, "..."], description="(bands, 1) float32x64 logits.")
    per_band = Arg(int, kw=True, description="Experts per band.")
    k = Arg(int, kw=True, description="Experts per token.")
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)
    output = Arg(
        tir.Buffer | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(2,) int32x64 route (L1 of the calling core).",
    )

    def validate(self) -> None:
        bands = shape_of(self.logits)[0]
        if self.logits.dtype != "float32x64" or not 0 < int(self.per_band) < PWORD:
            raise ValueError("logits must be (bands, 1) float32x64 with per_band < 64")
        if not 0 < int(self.k) <= min(16, bands * int(self.per_band)):
            raise ValueError(f"k={self.k}")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        return {"output": BufferInfo(shape=(2,), dtype="int32x64", scope=A.L1)}

    def implementation(self) -> None:
        bands = shape_of(self.logits)[0]
        l1_l = A.alloc_buffer((bands, PWORD), "float32", scope=A.L1)
        axol.atomic.copy(A.unpack(self.logits, (bands, PWORD)), output=l1_l, core=self.core)
        out = A.unpack(self.output, (2, PWORD))
        with A.Invoke(core=self.core):
            A.extern(_TOPK, l1_l, out, int(self.per_band), int(self.k))

    def emulate(self) -> None:  # type: ignore[override]
        bands, per = np.asarray(self.logits).size // PWORD, int(self.per_band)
        lg = np.asarray(self.logits).reshape(bands, PWORD).view(np.float32)
        ids, w = route_reference(lg[:, :per].reshape(-1), int(self.k))
        out = np.asarray(self.output).reshape(2, PWORD)
        out[...] = 0
        out[0, : len(ids)] = ids
        wrow = np.zeros(PWORD, np.float32)
        wrow[: len(ids)] = w
        wrow[len(ids)] = 1.0 / (1.0 + np.exp(-float(lg[bands - 1, per])))
        out[1] = wrow.view(np.int32)


class AxQMoeCombineRvv(ScriptOp):
    """``out = res + sum_j w_j ys[j] + g * shared`` with the route's weights and gate."""

    res = Arg(MetisTypes[tir.Buffer, "..."], description="(1, H/64) float32x64 residual.")
    ys = Arg(MetisTypes[tir.Buffer, "..."], description="(k, H/64) float32x64 expert outputs.")
    shared = Arg(MetisTypes[tir.Buffer, "..."], description="(1, H/64) float32x64 shared out.")
    route = Arg(tir.Buffer, description="(2,) int32x64 axq_moe_topk route.")
    core = Arg(int | None, default=None, kw=True)
    generation = Arg(HardwareGeneration | None, default=None, kw=True)
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(1, H/64) float32x64.",
    )

    def validate(self) -> None:
        if shape_of(self.ys)[-1] != shape_of(self.res)[-1]:
            raise ValueError(f"ys {shape_of(self.ys)} vs res {shape_of(self.res)}")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        return {
            "output": BufferInfo(
                shape=shape_of(self.res), dtype="float32x64", scope=self.res.scope()
            )
        }

    def implementation(self) -> None:
        h = shape_of(self.res)[-1] * PWORD
        k = shape_of(self.ys)[0]
        l1 = {
            n: A.alloc_buffer(s, dt, scope=A.L1)
            for n, s, dt in (
                ("res", (1, h), "float32"),
                ("ys", (k, h), "float32"),
                ("sh", (1, h), "float32"),
                ("rt", (2, PWORD), "int32"),
                ("out", (1, h), "float32"),
            )
        }
        axol.atomic.copy(A.unpack(self.res, (1, h)), output=l1["res"], core=self.core)
        axol.atomic.copy(A.unpack(self.ys, (k, h)), output=l1["ys"], core=self.core)
        axol.atomic.copy(A.unpack(self.shared, (1, h)), output=l1["sh"], core=self.core)
        axol.atomic.copy(A.unpack(self.route, (2, PWORD)), output=l1["rt"], core=self.core)
        with A.Invoke(core=self.core):
            A.extern(_COMBINE, l1["res"], l1["ys"], l1["sh"], l1["rt"], l1["out"], k)
        axol.atomic.copy(l1["out"], output=A.unpack(self.output, (1, h)), core=self.core)

    def emulate(self) -> None:  # type: ignore[override]
        h = np.asarray(self.res).size
        k = np.asarray(self.ys).size // h
        w = np.asarray(self.route).reshape(2, PWORD)[1].copy().view(np.float32)
        acc = np.asarray(self.res).reshape(-1).view(np.float32)[:h].astype(np.float32).copy()
        acc += w[k] * np.asarray(self.shared).reshape(-1).view(np.float32)[:h]
        ys = np.asarray(self.ys).reshape(-1).view(np.float32)[: k * h].reshape(k, h)
        for j in range(k):
            acc += w[j] * ys[j]
        np.asarray(self.output).reshape(-1).view(np.float32)[:h] = acc


axq_moe_router_rvv = register_op(
    AxQMoeRouterRvv, "llm.axq_moe_router_rvv", generation=HardwareGeneration.EUROPA, atomic=False
)
axq_moe_topk_rvv = register_op(
    AxQMoeTopkRvv, "llm.axq_moe_topk_rvv", generation=HardwareGeneration.EUROPA, atomic=False
)
axq_moe_combine_rvv = register_op(
    AxQMoeCombineRvv, "llm.axq_moe_combine_rvv", generation=HardwareGeneration.EUROPA, atomic=False
)


def shared_expert(xq, sx, shared, gu_chain, dn_chain, cores, pipeline_weights, **kw):
    """The shared expert, N-sharded; it does not depend on the routing."""
    return axq_mlp(
        shared["gu"],
        shared["gu_p"],
        shared["dn"],
        shared["dn_p"],
        xq=xq,
        sx=sx,
        gate_up_hi=shared["gu1"],
        down_hi=shared["dn1"],
        gate_up_chain=gu_chain,
        down_chain=dn_chain,
        cores=cores,
        pipeline_weights=pipeline_weights,
        **kw,
    )


def router_logits(residual, rms2_w, router_tab, logits, rows, cores, eps, **kw):
    """Core c's ``rows`` router rows (its band of experts) into ``logits[c]``."""
    shard_bands(
        cores,
        cores,
        None,
        lambda lo, hi, c: axq_moe_router_rvv(
            residual,
            rms2_w,
            router_tab.tile(slice(lo * rows, hi * rows), dim=0),
            rows=rows,
            eps=eps,
            output=logits.tile(slice(lo, hi), dim=0),
            core=c,
            **kw,
        ),
    )


def axq_moe_block(
    residual,
    rms2_w,
    xq,
    sx,
    router_tab,
    shared,
    slots,
    tables,
    *,
    gu_chain,
    dn_chain,
    se_gu_chain,
    se_dn_chain,
    num_experts: int,
    top_k: int,
    expert_lay: dict,
    cores: int = 8,
    eps: float = 1e-6,
    generation=None,
):
    """The decode MoE mixer for one token; returns ``residual + moe(rmsnorm(residual))``."""
    if top_k != cores:
        raise NotImplementedError(f"one routed expert per core: top_k {top_k} != cores {cores}")
    per_band = num_experts // cores
    rows = per_band + 1
    hb = shape_of(residual)[-1]
    all_cores = tuple(range(cores))
    kw = {"generation": generation}

    d_shared = shared_expert(xq, sx, shared, se_gu_chain, se_dn_chain, cores, True, **kw)
    logits = A.alloc_buffer((cores, 1), "float32x64", scope=A.DDR)
    router_logits(residual, rms2_w, router_tab, logits, rows, cores, eps, **kw)
    # Every core routes redundantly, rebases its slots and runs its expert.
    ys = A.alloc_buffer((cores, hb), "float32x64", scope=A.DDR)
    for c in all_cores:
        with A.AICore(core=c):
            A.barrier(*all_cores)
            route = axq_moe_topk_rvv(logits, per_band=per_band, k=top_k, core=c, **kw)
            if c == 0:
                route0 = route
            s = pool_rebase(route, slots, tables, pos=c, core=c)
            axq_expert(
                xq,
                sx,
                s[0],
                s[1],
                lay=expert_lay,
                gu_chain=gu_chain,
                dn_chain=dn_chain,
                core=c,
                output=ys.tile(slice(c, c + 1), dim=0),
                **kw,
            )
            A.barrier(*all_cores)
    with A.AICore(core=0):
        return axq_moe_combine_rvv(residual, ys, d_shared, route0, core=0, **kw)


# --- one routed AxQ8 expert per core, as one unrolled stream (the moe_expert schedule) -------


def axq_expert_slab_layout(h: int, i: int, gu_pn: int, dn_pn: int) -> dict:
    """Two int8x64 slabs per expert, one per DDR region, so a rebase touches two pool entries."""
    hp, ip = h // PWORD, i // PWORD
    k0, i0 = h // 2, i // 2
    lcm = int(np.lcm.reduce([k0, i0, 4]))
    up = lambda n, m: -(-n // m) * m  # noqa: E731
    dn0 = up(2 * ip * k0, i0)
    gp0 = up(dn0 + hp * i0, 4)
    dp0 = gp0 + 4 * gu_pn
    s0 = up(dp0 + 4 * dn_pn, lcm)
    dn1 = dn0  # each slab's down half follows an equally long gate_up half
    s1 = up(dn1 + hp * i0, lcm)
    return dict(
        hp=hp,
        ip=ip,
        k0=k0,
        i0=i0,
        dn0=dn0,
        gp0=gp0,
        dp0=dp0,
        s0=s0,
        dn1=dn1,
        s1=s1,
        gu_pn=gu_pn,
        dn_pn=dn_pn,
    )


def pack_axq_expert_slabs(m, lay: dict):
    """One ``pack_axq_mlp`` expert -> (slab0 (S0, 64), slab1 (S1, 64)) int8."""
    s0 = np.zeros((lay["s0"], PWORD), np.int8)
    s1 = np.zeros((lay["s1"], PWORD), np.int8)
    k0, i0 = lay["k0"], lay["i0"]
    gu, dn = np.asarray(m.gate_up), np.asarray(m.down)
    s0[: gu.shape[0] * k0] = gu[:, :k0].reshape(-1, PWORD)
    s1[: gu.shape[0] * k0] = gu[:, k0:].reshape(-1, PWORD)
    s0[lay["dn0"] : lay["dn0"] + dn.shape[0] * i0] = dn[:, :i0].reshape(-1, PWORD)
    s1[lay["dn1"] : lay["dn1"] + dn.shape[0] * i0] = dn[:, i0:].reshape(-1, PWORD)
    gp = np.ascontiguousarray(np.asarray(m.gate_up_params, np.float32).reshape(-1, PWORD))
    dp = np.ascontiguousarray(np.asarray(m.down_params, np.float32).reshape(-1, PWORD))
    s0[lay["gp0"] : lay["gp0"] + 4 * gp.shape[0]] = gp.view(np.int8).reshape(-1, PWORD)
    s0[lay["dp0"] : lay["dp0"] + 4 * dp.shape[0]] = dp.view(np.int8).reshape(-1, PWORD)
    return s0, s1


def rows_view(buf, cols: int, dtype: str = "int8x64"):
    """``buf`` (..., S) as (..., S / cols, cols) rows of ``dtype``; cols 0 keeps it flat."""
    whole = caller_buffer(buf)
    if whole is None:
        raise ValueError("axq_moe: expert slabs and tables must be whole buffers")
    *lead, n = shape_of(whole)
    n //= 4 if dtype == "float32x64" else 1
    shape = (*lead, n // cols, cols) if cols else (*lead, n)
    return A.alloc_buffer(shape, dtype=dtype, scope=whole.scope(), data=whole.data)


def requant_scratch(h):
    """The L1 scratch ``requant_l1`` of ``h`` needs."""
    return A.alloc_buffer(
        (1, -(-(shape_of(h)[1] * PWORD + _SCRATCH) // PWORD)), "float32x64", scope=A.L1
    )


def requant_l1(h, hq, sh, tmp, core: int) -> None:
    """One bare RVV call: a staging DMA between a channel's launch and its wait retires wrong."""
    rows, k = shape_of(h)[0], shape_of(h)[1] * PWORD
    with A.Invoke(core=core):
        A.extern(
            _AHQ,
            A.unpack(h, (rows, k)),
            A.unpack(hq, (rows, k)),
            A.unpack(sh, (rows, PWORD)),
            A.unpack(tmp, (1, k + _SCRATCH)),
            A.unpack(tmp, (1, k + _SCRATCH)),
            127,
            PWORD,
            0,
        )


#: gate_up tile in (gate, up) block pairs, down tile in output blocks.
_GU_PAIRS, _DN_ROWS = 4, 8


class AxQExpert(ScriptOp):
    """One AxQ8 SwiGLU expert; as an op, alto orders its weight DMAs after the slabs' rebase."""

    xq = Arg(MetisTypes[tir.Buffer, "..."], description="(1, H/64) int8x64 AxQ activation.")
    sx = Arg(MetisTypes[tir.Buffer, "..."], description="(1, 1) float32x64 row scale.")
    slab0 = Arg(MetisTypes[tir.Buffer, "..."], description="(S0,) int8x64 DDR slab.")
    slab1 = Arg(MetisTypes[tir.Buffer, "..."], description="(S1,) int8x64 DDR1 slab.")
    lay = Arg(dict, kw=True, description="axq_expert_slab_layout.")
    gu_chain = Arg(object, kw=True, description="gate_up chain.")
    dn_chain = Arg(object, kw=True, description="down chain.")
    core = Arg(int, kw=True, description="AI core.")
    generation = Arg(HardwareGeneration | None, default=None, kw=True)
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(1, H/64) float32x64.",
    )

    def validate(self) -> None:
        ip, hp = (int(dict(self.lay)[k]) for k in ("ip", "hp"))
        if ip % _GU_PAIRS or hp % _DN_ROWS:
            raise ValueError(
                f"tiling {_GU_PAIRS} pairs / {_DN_ROWS} rows does not divide {ip}/{hp}"
            )

    def infer_outputs(self) -> dict[str, BufferInfo]:
        return {
            "output": BufferInfo(
                shape=(1, int(dict(self.lay)["hp"])), dtype="float32x64", scope=A.DDR
            )
        }

    def implementation(self) -> None:
        lay = {k: int(v) for k, v in dict(self.lay).items()}
        core, kw = int(self.core), {"generation": self.generation}
        hp, ip, k0, i0 = lay["hp"], lay["ip"], lay["k0"], lay["i0"]
        gu_rows = 2 * _GU_PAIRS
        gu_tiles, dn_tiles = ip // _GU_PAIRS, hp // _DN_ROWS
        gu_src = (rows_view(self.slab0, k0), rows_view(self.slab1, k0))
        dn_src = (rows_view(self.slab0, i0), rows_view(self.slab1, i0))
        dq = rows_view(self.slab0, 0, "float32x64")
        dn_row0 = (lay["dn0"] // i0, lay["dn1"] // i0)

        def sid(name, *idx):
            return "_".join(["axqe", name, str(core), *map(str, idx)])

        # Own L1 hand-offs: the planner would overlap them with the quant scratch.
        def l1(shape, dtype="int8x64"):
            return A.alloc_buffer(shape, dtype, scope=A.L1)

        x_l1 = l1(shape_of(self.xq))
        sx_l1 = l1(shape_of(self.sx), "float32x64")
        gp_l1 = l1((lay["gu_pn"],), "float32x64")
        dp_l1 = l1((lay["dn_pn"],), "float32x64")
        slots = [l1((gu_rows, 2 * k0)) for _ in range(gu_tiles)]
        dn_band = l1((hp, 2 * i0))
        h_l1 = l1((1, ip), "float32x64")
        hq_l1 = l1((1, ip))
        sh_l1 = l1((1, 1), "float32x64")
        tmp_l1 = requant_scratch(h_l1)
        y_l1 = l1((1, hp), "float32x64")
        imc_gu = A.alloc_imc((hp, gu_rows), dtype="int8x4096")
        imc_dn = A.alloc_imc((ip, _DN_ROWS), dtype="int8x4096")

        def launch_gu(t):
            for sh in range(2):
                axol.atomic.copy(
                    gu_src[sh][(tir.Ramp(t * gu_rows, 1, gu_rows), tir.Ramp(0, 1, k0))],
                    scope=A.L1,
                    output=slots[t].tile(tir.Ramp(sh * k0, 1, k0), dim=1),
                    core=core,
                    channel=sh,
                    id=sid("gu", t, sh),
                    **kw,
                )

        def launch_dn(t):
            for sh in range(2):
                rows = tir.Ramp(dn_row0[sh] + t * _DN_ROWS, 1, _DN_ROWS)
                axol.atomic.copy(
                    dn_src[sh][(rows, tir.Ramp(0, 1, i0))],
                    scope=A.L1,
                    output=dn_band.tile(tir.Ramp(t * _DN_ROWS, 1, _DN_ROWS), dim=0).tile(
                        tir.Ramp(sh * i0, 1, i0), dim=1
                    ),
                    core=core,
                    channel=sh,
                    id=sid("dn", t, sh),
                    **kw,
                )

        small = [
            (self.xq, x_l1),
            (self.sx, sx_l1),
            (tir.BufferSlice(dq[tir.Ramp(lay["gp0"] // 4, 1, lay["gu_pn"])]), gp_l1),
            (tir.BufferSlice(dq[tir.Ramp(lay["dp0"] // 4, 1, lay["dn_pn"])]), dp_l1),
        ]

        launch_gu(0)
        for i, (src, dst) in enumerate(small):
            axol.atomic.copy(
                src, scope=A.L1, output=dst, core=core, channel=0, id=sid("small", i), **kw
            )
        for t in range(1, gu_tiles):
            launch_gu(t)
        for t in range(dn_tiles):
            launch_dn(t)

        for t in range(gu_tiles):
            A.waits(sid("gu", t, 0), sid("gu", t, 1))
            axol.atomic.load_imc(
                slots[t], imc_gu, input_is_transposed=True, core=core, id=sid("gu_imc", t), **kw
            )
            A.waits(sid("gu_imc", t))
            if t == 0:
                # One wait per id: a wait retires its channel's OLDEST launch (moe_expert).
                for i in range(len(small)):
                    A.waits(sid("small", i))
            matmul_dpu_chain(
                x_l1,
                imc_gu,
                chain=self.gu_chain,
                lanes=2,
                chain_params=gp_l1,
                chain_params_base=t * _GU_PAIRS,
                row_params=sx_l1,
                output=h_l1.tile(_tile_at(t, _GU_PAIRS), dim=1),
                core=core,
                **kw,
            )
        requant_l1(h_l1, hq_l1, sh_l1, tmp_l1, core)
        for t in range(dn_tiles):
            A.waits(sid("dn", t, 0), sid("dn", t, 1))
            axol.atomic.load_imc(
                dn_band.tile(tir.Ramp(t * _DN_ROWS, 1, _DN_ROWS), dim=0),
                imc_dn,
                input_is_transposed=True,
                core=core,
                id=sid("dn_imc", t),
                **kw,
            )
            A.waits(sid("dn_imc", t))
            matmul_dpu_chain(
                hq_l1,
                imc_dn,
                chain=self.dn_chain,
                lanes=1,
                chain_params=dp_l1,
                chain_params_base=t * _DN_ROWS,
                row_params=sh_l1,
                output=y_l1.tile(_tile_at(t, _DN_ROWS), dim=1),
                core=core,
                **kw,
            )
        axol.atomic.copy(y_l1, output=self.output, core=core, **kw)

    def emulate(self) -> None:  # type: ignore[override]
        raise NotImplementedError("axq_expert is device-only (explicit DMA/IMC waits)")


axq_expert = register_op(
    AxQExpert, "llm.axq_expert", generation=HardwareGeneration.EUROPA, atomic=False
)
