# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3 layer's SwiGLU MLP in AxQ8, as Qwen3.8 runs it on Europa."""

from functools import lru_cache

from ..multicore_layer import PWORD


@lru_cache
def _plan(hidden: int, inter: int):
    """A packed MLP of the right shapes and chains, from zero weights."""
    import numpy as np

    from ...ops.axq_mlp import pack_axq_mlp

    up, down = np.zeros((inter, hidden), np.float32), np.zeros((hidden, inter), np.float32)
    return pack_axq_mlp(up, up, down)


def layer_params(d, cores: int) -> tuple[list, list]:
    """(DDR, DDR1) per-layer buffers: the norm weight, then each weight's lower and upper rows."""
    from ...ops._rvv import core_ids
    from ...ops.axq_mlp import ddr1_split

    plan = _plan(d.hidden_dim, d.intermediate_dim)
    gu_nb, dn_nb = int(plan.gate_up.shape[0]), int(plan.down.shape[0])
    gu_lo, dn_lo = ddr1_split(gu_nb, core_ids(cores), 2), ddr1_split(dn_nb, core_ids(cores))
    lower = [
        ("rms2_w", (1, d.hidden_dim_pw), "float32x64", "A.DDR"),
        ("gate_up_w", (gu_lo, d.hidden_dim), "int8x64", "A.DDR"),
        ("gate_up_p", (int(plan.gate_up_params.shape[0]),), "float32x64", "A.DDR"),
        ("down_w", (dn_lo, d.intermediate_dim), "int8x64", "A.DDR"),
        ("down_p", (int(plan.down_params.shape[0]),), "float32x64", "A.DDR"),
    ]
    upper = [
        ("gate_up_w1", (gu_nb - gu_lo, d.hidden_dim), "int8x64", "_ddr1"),
        ("down_w1", (dn_nb - dn_lo, d.intermediate_dim), "int8x64", "_ddr1"),
    ]
    return lower, upper


def body(x, p, d, cores: int, eps: float):
    """The MLP of ``x`` (1, rows, hidden_pw) fp32, before the post-MLP norm; same shape out."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto.compiler.config import HardwareGeneration

    from ...ops._rvv import core_ids
    from ...ops.axq_mlp import mlp_sharded, prefetch_sharded, rows_sharded
    from ...ops.rms_norm_had_quant_i8_rvv import rms_norm_had_quant_i8_rvv

    plan, ids, europa = (
        _plan(d.hidden_dim, d.intermediate_dim),
        core_ids(cores),
        HardwareGeneration.EUROPA,
    )
    rows = (d.rows, d.hidden_dim_pw)
    inter_nb = int(plan.gate_up.shape[0]) // 2
    pre = (
        prefetch_sharded(
            p.gate_up_w, plan.gate_up_chain, 2, inter_nb, ids, weights_hi=p.gate_up_w1
        )
        if d.rows <= 8
        else None
    )
    xq, sx = rows_sharded(
        rms_norm_had_quant_i8_rvv,
        axol.atomic.reshape(x, shape=rows),
        p.rms2_w,
        core_ids=ids,
        eps=eps,
        generation=europa,
    )
    y = mlp_sharded(
        xq,
        sx,
        p.gate_up_w,
        p.gate_up_p,
        plan.gate_up_chain,
        inter_nb,
        p.down_w,
        p.down_p,
        plan.down_chain,
        d.hidden_dim_pw,
        ids,
        gate_up_hi=p.gate_up_w1,
        down_hi=p.down_w1,
        pipeline_weights=True,
        pre=pre,
        generation=europa,
    )
    return axol.atomic.reshape(y, shape=(1, *rows))


def layer_buffers(bundle, spec, layer) -> dict:
    """The MLP's buffers from the bundle's AxQ-encoded gate/up/down."""
    import numpy as np

    from ...layout import layer_linears, layer_subset
    from ...ops.axq_mlp import pack_axq_mlp

    lin = layer_linears(bundle.linear, layer)
    packed = pack_axq_mlp(*(axq_encoded(lin[n]) for n in ("gate_proj", "up_proj", "down_proj")))
    norm = np.asarray(layer_subset(bundle.norm, layer)["post_attention_layernorm"], np.float32)
    out = {
        "rms2_w": norm.reshape(1, -1, PWORD),
        **_ddr1_halves("gate_up_w", packed.gate_up, spec),
        "gate_up_p": packed.gate_up_params,
        **_ddr1_halves("down_w", packed.down, spec),
        "down_p": packed.down_params,
    }
    return {k: v for k, v in out.items() if k in spec}


def axq_encoded(entry):
    """A bundle's linear entry as the ``AxQEncoded`` its quantizer chose."""
    import numpy as np

    from ...ops.axq_mlp import AxQEncoded

    # np.asarray FIRST: np.size on a torch tensor is a bound method, which is truthy.
    code = np.asarray(entry["axq_code"])
    return AxQEncoded(
        q=np.asarray(entry["axq_q"]),
        scale=np.asarray(entry["axq_scale"]),
        code=code if code.size else None,
        fmt=str(entry["axq_fmt"]),
    )


def _ddr1_halves(name: str, packed, spec) -> dict:
    """Cut a packed projection into its two DDR-region shards, ``<name>`` and ``<name>1``."""
    import numpy as np

    # From the SPEC, so the cut matches the shard-aligned one the kernel declared.
    lo = int(spec[name][0][0]) if name in spec else int(packed.shape[0])
    return {name: np.ascontiguousarray(packed[:lo]), f"{name}1": np.ascontiguousarray(packed[lo:])}
