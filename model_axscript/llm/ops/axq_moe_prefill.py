# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The AxQ8 sparse-MoE mixer over a prefill chunk: every expert over every row, fully static."""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

import axelera.compiler.alto.axol as axol
from axelera.compiler.alto import script as A
from axelera.compiler.alto.compiler.device import PWORD
from tvm import tir

from ._rvv import rvv_intrinsic, shape_of
from .axq_moe import requant_l1, requant_scratch, router_logits, rows_view, shared_expert
from .matmul import _tile_at
from .matmul_dpu_chain import matmul_dpu_chain

_TOPK = "rvv_axq_moe_topk_rows"
_FMA = "rvv_axq_moe_row_fma"
_COMBINE = "rvv_axq_moe_prefill_combine"
rvv_intrinsic(
    _TOPK,
    "axq_moe_topk_rows_rvv",
    ("logits", "wband", "gates"),
    ("per_band", "k", "band"),
    shared=("_topk_common", "_moe_topk_common"),
)
rvv_intrinsic(_FMA, "axq_moe_row_fma_rvv", ("acc", "y", "wt"), ("c0", "row"))
rvv_intrinsic(
    _COMBINE, "axq_moe_prefill_combine_rvv", ("res", "accs", "shared", "gates", "out"), ("lo",)
)

#: Both 256 KiB at H=2048, I=512, so the two rings hold equal slots.
GU_PAIRS, DN_ROWS = 1, 8
#: Ring depth (slots) per kind; the DMA lookahead is bounded by it.
GU_RING, DN_RING = 3, 2


def _expert_band(
    core, xq, sx, tables, wband, lay, first: int, count: int, *, gu_chain, dn_chain, acc, T, **kw
):
    """acc = sum_i wband[i] * expert_{first+i}(x) on ``core``; one ``A.serial`` step per expert."""
    hp, ip, k0, i0 = lay["hp"], lay["ip"], lay["k0"], lay["i0"]
    gu_rows = 2 * GU_PAIRS
    gu_tiles, dn_tiles = ip // GU_PAIRS, hp // DN_ROWS
    if ip % GU_PAIRS or hp % DN_ROWS:
        raise ValueError(f"tiling {GU_PAIRS}/{DN_ROWS} does not divide {ip}/{hp}")
    gu_src = tuple(rows_view(t, k0) for t in tables)
    dn_src = tuple(rows_view(t, i0) for t in tables)
    dq = rows_view(tables[0], 0, "float32x64")
    dn_row0 = (lay["dn0"] // i0, lay["dn1"] // i0)

    def sid(name, *idx):
        return "_".join(["axqp", name, str(core), *map(str, idx)])

    def l1(shape, dtype="int8x64"):
        return A.alloc_buffer(shape, dtype, scope=A.L1)

    x_l1 = l1((T, hp))
    sx_l1 = l1((T, 1), "float32x64")
    gp_l1 = l1((lay["gu_pn"],), "float32x64")
    dp_l1 = l1((lay["dn_pn"],), "float32x64")
    gu_ring = [l1((gu_rows, 2 * k0)) for _ in range(GU_RING)]
    dn_ring = [l1((DN_ROWS, 2 * i0)) for _ in range(DN_RING)]
    h_l1 = l1((T, ip), "float32x64")
    hq_l1 = l1((T, ip))
    sh_l1 = l1((T, 1), "float32x64")
    tmp_l1 = requant_scratch(h_l1)
    y_l1 = [l1((T, DN_ROWS), "float32x64") for _ in range(2)]
    imc_gu = A.alloc_imc((hp, gu_rows), dtype="int8x4096")
    imc_dn = A.alloc_imc((ip, DN_ROWS), dtype="int8x4096")

    for i, (src, dst) in enumerate(((xq, x_l1), (sx, sx_l1))):
        axol.atomic.copy(src, scope=A.L1, output=dst, core=core, channel=0, id=sid("in", i), **kw)
    for i in range(2):
        A.waits(sid("in", i))

    # One expert's stream, in consumption order: params, gu tiles, dn tiles.
    items = (
        [("p", None)] + [("gu", t) for t in range(gu_tiles)] + [("dn", t) for t in range(dn_tiles)]
    )
    slot_of, prev_user, last = {}, {}, {}
    for j, (kind, _) in enumerate(items):
        if kind == "p":
            slot = ("p", 0)
        else:
            cnt = last.get(kind, -1) + 1
            last[kind] = cnt
            slot = (kind, cnt % (GU_RING if kind == "gu" else DN_RING))
        slot_of[j] = slot
        prev_user[j] = last.get(slot)
        last[slot] = j

    with A.serial(count) as n:
        e = first + n

        def launch(j):
            kind, t = items[j]
            if kind == "p":
                for c, (off, cnt, dst) in enumerate(
                    ((lay["gp0"], lay["gu_pn"], gp_l1), (lay["dp0"], lay["dn_pn"], dp_l1))
                ):
                    axol.atomic.copy(
                        tir.BufferSlice(dq[(e, tir.Ramp(off // 4, 1, cnt))]),
                        scope=A.L1,
                        output=dst,
                        core=core,
                        channel=0,
                        id=sid("p", c),
                        **kw,
                    )
                return
            slot = (gu_ring if kind == "gu" else dn_ring)[slot_of[j][1]]
            for sh in range(2):
                if kind == "gu":
                    rows = tir.Ramp(t * gu_rows, 1, gu_rows)
                    src = gu_src[sh][(e, rows, tir.Ramp(0, 1, k0))]
                    dst = slot.tile(tir.Ramp(sh * k0, 1, k0), dim=1)
                else:
                    rows = tir.Ramp(dn_row0[sh] + t * DN_ROWS, 1, DN_ROWS)
                    src = dn_src[sh][(e, rows, tir.Ramp(0, 1, i0))]
                    dst = slot.tile(tir.Ramp(sh * i0, 1, i0), dim=1)
                axol.atomic.copy(
                    tir.BufferSlice(src),
                    scope=A.L1,
                    output=dst,
                    core=core,
                    channel=sh,
                    id=sid(kind, t, sh),
                    **kw,
                )

        # Refill a slot only after its occupant's IMC load waited; launches stay in item order.
        state = {"launched": 0}
        done = set()

        def pump():
            while state["launched"] < len(items):
                p = prev_user[state["launched"]]
                if p is not None and p not in done:
                    return
                launch(state["launched"])
                state["launched"] += 1

        pump()
        for j, (kind, t) in enumerate(items):
            if kind == "p":
                A.waits(sid("p", 0))
                A.waits(sid("p", 1))
                done.add(j)
                pump()
                continue
            ring = gu_ring if kind == "gu" else dn_ring
            imc = imc_gu if kind == "gu" else imc_dn
            A.waits(sid(kind, t, 0), sid(kind, t, 1))
            axol.atomic.load_imc(
                ring[slot_of[j][1]],
                imc,
                input_is_transposed=True,
                core=core,
                id=sid(kind + "_imc", t),
                **kw,
            )
            A.waits(sid(kind + "_imc", t))
            done.add(j)
            pump()
            if kind == "gu":
                matmul_dpu_chain(
                    x_l1,
                    imc_gu,
                    chain=gu_chain,
                    lanes=2,
                    chain_params=gp_l1.tile(
                        tir.Ramp(t * GU_PAIRS * gu_chain.width, 1, GU_PAIRS * gu_chain.width),
                        dim=0,
                    ),
                    row_params=sx_l1,
                    output=h_l1.tile(_tile_at(t, GU_PAIRS), dim=1),
                    core=core,
                    **kw,
                )
                if t == gu_tiles - 1:
                    requant_l1(h_l1, hq_l1, sh_l1, tmp_l1, core)
            else:
                y = y_l1[t % 2]
                matmul_dpu_chain(
                    hq_l1,
                    imc_dn,
                    chain=dn_chain,
                    lanes=1,
                    chain_params=dp_l1.tile(
                        tir.Ramp(t * DN_ROWS * dn_chain.width, 1, DN_ROWS * dn_chain.width), dim=0
                    ),
                    row_params=sh_l1,
                    output=y,
                    core=core,
                    **kw,
                )
                with A.Invoke(core=core):
                    A.extern(
                        _FMA,
                        A.unpack(acc, (T, hp * PWORD)),
                        A.unpack(y, (T, DN_ROWS * PWORD)),
                        wband,
                        t * DN_ROWS * PWORD,
                        n,
                    )
        if state["launched"] != len(items):
            raise RuntimeError("axq_moe_prefill: stream did not drain")
    return acc


def axq_moe_prefill(
    residual,
    rms2_w,
    xq,
    sx,
    router_tab,
    shared,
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
    """``residual + moe(rmsnorm(residual))`` over the T rows of a prefill chunk."""
    kw = {"generation": generation}
    T, hb = shape_of(residual)
    per_band = num_experts // cores
    rows = per_band + 1
    if num_experts % cores or T % cores:
        raise ValueError(f"{num_experts} experts / {T} rows do not split over {cores} cores")
    all_cores = tuple(range(cores))
    k = hb * PWORD

    d_shared = shared_expert(xq, sx, shared, se_gu_chain, se_dn_chain, cores, False, **kw)
    logits = A.alloc_buffer((cores, T, 1), "float32x64", scope=A.DDR)
    accs = A.alloc_buffer((cores, T, hb), "float32x64", scope=A.DDR)
    out = A.alloc_buffer((T, hb), "float32x64", scope=A.DDR)
    router_logits(residual, rms2_w, router_tab, logits, rows, cores, eps, **kw)
    for c in all_cores:
        with A.AICore(core=c):
            A.barrier(*all_cores)
            l1_l = A.alloc_buffer((cores, T, PWORD), "float32", scope=A.L1)
            axol.atomic.copy(A.unpack(logits, (cores, T, PWORD)), output=l1_l, core=c, **kw)
            wband = A.alloc_buffer((per_band, T), "float32", scope=A.L1)
            gates = A.alloc_buffer((T, PWORD), "float32", scope=A.L1)
            with A.Invoke(core=c):
                A.extern(_TOPK, l1_l, wband, gates, per_band, top_k, c)
            acc = A.alloc_buffer((T, hb), "float32x64", scope=A.L1)
            _expert_band(
                c,
                xq,
                sx,
                tables,
                wband,
                expert_lay,
                c * per_band,
                per_band,
                gu_chain=gu_chain,
                dn_chain=dn_chain,
                acc=acc,
                T=T,
                **kw,
            )
            axol.atomic.copy(
                A.unpack(acc, (T, k)),
                output=A.unpack(accs.tile(slice(c, c + 1), dim=0), (T, k)),
                core=c,
                **kw,
            )
            A.barrier(*all_cores)
            n = T // cores
            lo = c * n
            r_l1 = A.alloc_buffer((n, k), "float32", scope=A.L1)
            a_l1 = A.alloc_buffer((cores, n, k), "float32", scope=A.L1)
            s_l1 = A.alloc_buffer((n, k), "float32", scope=A.L1)
            o_l1 = A.alloc_buffer((n, k), "float32", scope=A.L1)

            def rows_of(b):
                return tir.BufferSlice(b[(tir.Ramp(lo, 1, n), tir.Ramp(0, 1, hb))])

            axol.atomic.copy(A.unpack(rows_of(residual), (n, k)), output=r_l1, core=c, **kw)
            axol.atomic.copy(A.unpack(rows_of(d_shared), (n, k)), output=s_l1, core=c, **kw)
            axol.atomic.copy(
                A.unpack(
                    tir.BufferSlice(
                        accs[(tir.Ramp(0, 1, cores), tir.Ramp(lo, 1, n), tir.Ramp(0, 1, hb))]
                    ),
                    (cores, n, k),
                ),
                output=a_l1,
                core=c,
                **kw,
            )
            with A.Invoke(core=c):
                A.extern(_COMBINE, r_l1, a_l1, s_l1, gates, o_l1, lo)
            axol.atomic.copy(o_l1, output=A.unpack(rows_of(out), (n, k)), core=c, **kw)
            A.barrier(*all_cores)
    return out
