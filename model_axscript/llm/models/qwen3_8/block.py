# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Several decoder layers in ONE kernel; ``main`` is generated (TVMScript parses its source)."""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from typing import NamedTuple

from ..multicore_layer import PWORD

O_L1 = 3 << 20  # o_proj's decode slot budget

LA, FA, MTP = "linear_attention", "full_attention", "mtp"

#: Up to this many rows a layer runs the weight-streamed decode schedule (a verify's rows).
VERIFY_ROWS = 8
#: Query rows x query heads per core whose SDPA state fits L1 beside a 2048-slot KV tile.
SDPA_ROWS = 256

#: Host inputs a block may read, in declaration order; each kind reads a subset.
SHARED = (
    "seq_pos",
    "hidden_states",
    "residual_in",
    "q_rope_cos",
    "q_rope_sin",
    "attn_mask_positions",
    "token_mask",
    "state_scale",
    "state_slot",
    "undo_slot",
    "token_embeds",
)
DTYPES = {"seq_pos": "uint64x64", "state_slot": "int32x64", "undo_slot": "int32x64"}


class Part(NamedTuple):
    """One layer kind: its host inputs' shapes, params, body and decode ``prefetch_first``."""

    shared: dict
    params: list
    body: object
    prefetch_first: object


def _norm(x, w, config, cores):
    """RMSNorm + H256 + int8 of ``x``'s rows, split over the cores."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto.compiler.config import HardwareGeneration

    from ...ops._rvv import core_ids
    from ...ops.axq_mlp import rows_sharded
    from ...ops.rms_norm_had_quant_i8_rvv import rms_norm_had_quant_i8_rvv

    return rows_sharded(
        rms_norm_had_quant_i8_rvv,
        axol.atomic.reshape(x, shape=tuple(int(d) for d in x.shape[1:])),
        w,
        core_ids=core_ids(cores),
        eps=config.rms_norm_eps,
        generation=HardwareGeneration.EUROPA,
    )


def _spread(n, cores, fn):
    """``fn(items, core)`` for each core's contiguous share of ``n`` independent items."""
    from ...ops._rvv import shard_bands

    shard_bands(cores, n, None, lambda lo, hi, core: fn(slice(lo, hi), core))


def _add(x, y, cores):
    """``x + y`` of shape (1, seq, hp), a chunk's rows split over the cores."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A

    shape = tuple(int(d) for d in x.shape)
    y = axol.atomic.reshape(y, shape=shape)
    if shape[1] == 1:
        return axol.core.add(x, y)
    out = A.alloc_buffer(shape, x.dtype, scope=x.scope())
    _spread(
        shape[1],
        cores,
        lambda r, c: axol.core.add(
            x.tile(r, dim=1), y.tile(r, dim=1), output=out.tile(r, dim=1), core=c
        ),
    )
    return out


def _transpose(x, dims, cores, dim):
    """``transpose(x, dims)`` of the outer axes, its output axis ``dim`` split over the cores."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A

    shape = tuple(int(x.shape[d]) for d in dims)
    out = A.alloc_buffer(shape, x.dtype, scope=A.DDR)
    _spread(
        shape[dim],
        cores,
        lambda s, c: axol.core.transpose(
            x.tile(s, dim=dims[dim]), dims=dims, output=out.tile(s, dim=dim), core=c
        ),
    )
    return out


def _barrier(cores):
    """Every core of the kernel waits for every other. A band op barriers only the cores it
    runs on (`shard_bands` caps them at its item count: 4 rows use cores 0-3), so a consumer on
    a core outside the band (a decode's KV, K-scale, V-sum or gate core) needs this to read
    what the band wrote."""
    from axelera.compiler.alto import script as A

    from ...ops._rvv import core_ids

    ids = core_ids(cores)
    if len(ids) <= 1:
        return
    for c in ids:
        with A.AICore(core=c):
            A.barrier(*ids)


def _rows_first(x, heads, rows, last, cores):
    """A head-major ``(heads, rows, last)`` buffer as ``(rows, heads, last)``, visible to every
    core when it returns (see `_barrier`)."""
    from axelera.compiler.alto import axol

    out = _transpose(axol.atomic.reshape(x, shape=(heads, rows, last)), (1, 0, 2), cores, 0)
    _barrier(cores)
    return out


def _columns(x, lo, n, cores):
    """``x[:, lo:lo + n]`` as its own buffer, rows split over the cores."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A

    rows = int(x.shape[0])
    out = A.alloc_buffer((rows, n), x.dtype, scope=A.DDR)
    _spread(
        rows,
        cores,
        lambda r, c: axol.atomic.copy(
            x.tile(r, dim=0).tile(slice(lo, lo + n), dim=1), output=out.tile(r, dim=0), core=c
        ),
    )
    return out


def _proj(xq, sx, p, w, chain, nb, cores, pre=None):
    """The N-sharded projection ``p[w_w]`` / ``p[w_w1]``, weight-pipelined (behind ``pre``)."""
    from axelera.compiler.alto.compiler.config import HardwareGeneration

    from ...ops._rvv import core_ids
    from ...ops.axq_mlp import project_sharded

    return project_sharded(
        xq,
        sx,
        p[f"{w}_w"],
        p[f"{w}_p"],
        chain,
        1,
        nb,
        core_ids(cores),
        weights_hi=p[f"{w}_w1"],
        pipeline_weights=True,
        pre=pre,
        generation=HardwareGeneration.EUROPA,
    )


def _prefetch(p, w, chain, nb, cores, lanes=1, **kw):
    from ...ops._rvv import core_ids
    from ...ops.axq_mlp import prefetch_sharded

    return prefetch_sharded(
        p[f"{w}_w"], chain, lanes, nb, core_ids(cores), weights_hi=p[f"{w}_w1"], **kw
    )


class DenseMLP:
    """A block layer's channel mixer: post-attention norm + the AxQ8 SwiGLU + residual."""

    def view(self, config):
        """The config the Qwen3.5 layer packers see."""
        return config

    def params(self, config, packed, cores):
        from ...ops.axq_mlp import ddr1_split

        gu_nb, dn_nb = int(packed.gate_up.shape[0]), int(packed.down.shape[0])
        gu_lo, dn_lo = ddr1_split(gu_nb, cores, 2), ddr1_split(dn_nb, cores)
        H, inter = config.hidden_size, int(packed.down.shape[1])
        return [
            ("rms2_w", (1, H // PWORD), "float32x64", "A.DDR"),
            ("gate_up_w", (gu_lo, H), "int8x64", "A.DDR"),
            ("gate_up_p", (int(packed.gate_up_params.shape[0]),), "float32x64", "A.DDR"),
            ("down_w", (dn_lo, inter), "int8x64", "A.DDR"),
            ("down_p", (int(packed.down_params.shape[0]),), "float32x64", "A.DDR"),
            ("gate_up_w1", (gu_nb - gu_lo, H), "int8x64", "A.DDR1"),
            ("down_w1", (dn_nb - dn_lo, inter), "int8x64", "A.DDR1"),
        ]

    def tail(self, config, packed, residual, p, seq, cores, prefetch_next=None):
        from axelera.compiler.alto.compiler.config import HardwareGeneration

        from ...ops._rvv import core_ids
        from ...ops.axq_mlp import mlp_sharded

        EUROPA = HardwareGeneration.EUROPA
        hp = config.hidden_size // PWORD
        inter_nb = int(packed.gate_up.shape[0]) // 2
        pre = (
            _prefetch(p, "gate_up", packed.gate_up_chain, inter_nb, cores, 2)
            if seq <= VERIFY_ROWS
            else None
        )
        mq, msx = _norm(residual, p["rms2_w"], config, cores)
        d = mlp_sharded(
            mq,
            msx,
            p["gate_up_w"],
            p["gate_up_p"],
            packed.gate_up_chain,
            inter_nb,
            p["down_w"],
            p["down_p"],
            packed.down_chain,
            hp,
            core_ids(cores),
            gate_up_hi=p["gate_up_w1"],
            down_hi=p["down_w1"],
            pipeline_weights=True,
            pre=pre,
            prefetch_next=prefetch_next,
            generation=EUROPA,
        )
        return _add(residual, d, cores)


def _slotted(shape, slots, lead=False):
    """A DeltaNet state's buffer shape: ``slots`` of ``shape`` when a verify keeps its rows
    beside the live state (an MTP build) or a batch keeps a row per sequence (``lead``: a
    batched build's caches lead with their row axis, one row deep in its prefill), else the one
    state itself."""
    return (slots, *shape) if slots > 1 or lead else tuple(shape)


def _slot0(buf, slots, lead=False):
    """Slot 0 of a state cache bound whole (the live state), as the ops' own shape: the
    codegen binds a cache argument whole, so a kernel picks its slots on device."""
    if slots == 1 and not lead:
        return buf
    from tvm import tir

    # A plain index drops its axis from a BufferSlice (a ``buf[0, ...]`` region keeps it).
    rest = [tir.Ramp(0, 1, int(n)) for n in buf.shape[1:]]
    return tir.BufferSlice(tir.BufferLoad(buf, [tir.IntImm("int32", 0), *rest]))


def _rows(buf, n):
    """The first ``n`` slots of a slot table: a verify's rows."""
    return buf if int(buf.shape[0]) == n else buf.tile(slice(0, n), dim=0)


def _started(streams):
    """``streams``, each started (the slots not yet queued behind the previous layer)."""
    for s in streams.values():
        s.start()
    return streams


def _la(config, cores, mlp, seq=1, slots=1, batch=1, lead=False):
    """One gated-DeltaNet layer; a verify reads slot ``state_slot`` and writes row r's to slot r
    of its layer's ``slots``-slot state caches (prefill and decode use slot 0). In a batched
    build (``lead``) the caches are ``batch``-row tables, a sequence per row: a decode of
    ``batch`` rows steps row b's token on row b, a prefill (one row) on its own row."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.compiler.config import HardwareGeneration

    from ...ops.act_had_quant_i8_rvv import act_had_quant_i8_rvv
    from ...ops._rvv import core_ids
    from ...ops.axq_mlp import ddr1_split, rows_sharded
    from ...ops.causal_conv1d import causal_conv1d
    from ...ops.deltanet_decode_rvv import deltanet_decode_rvv
    from ...ops.had_rotate_rvv import had_rotate_rvv
    from ...ops.moe_pool_rebase import pool_rebase
    from ...ops.silu_rvv import silu_rvv
    from .axq_linear_attention_impl import plan_axq_linear_attention_layer

    packed = plan_axq_linear_attention_layer(mlp.view(config))
    EUROPA = HardwareGeneration.EUROPA
    eps = config.rms_norm_eps
    H = config.hidden_size
    BH, BHK = config.linear_num_value_heads, config.linear_num_key_heads
    REP = BH // BHK
    DK, DV = config.linear_key_head_dim, config.linear_value_head_dim
    NBK, NBV = DK // PWORD, DV // PWORD
    ck = config.linear_conv_kernel_dim
    key_dim, val_dim = BHK * DK, BH * DV
    hp, conv_pw = H // PWORD, (2 * key_dim + val_dim) // PWORD
    key_pw, val_pw = key_dim // PWORD, val_dim // PWORD
    in_nb, o_nb = int(packed.in_proj.shape[0]), int(packed.o.shape[0])
    in_lo, o_lo = ddr1_split(in_nb, cores), ddr1_split(o_nb, cores)
    z_off, b_off = conv_pw, conv_pw + val_pw
    a_off = b_off + 1

    verify = 1 < seq <= VERIFY_ROWS
    if verify and seq > slots:
        raise ValueError(
            f"a verify of {seq} rows needs {seq} state slots, the caches hold {slots}"
        )
    if lead:  # a batched build: a table row per sequence (MTP slots have no place in it)
        slots = batch
    state_shape = _slotted((BH, DK, NBV), slots, lead)
    conv_shape = _slotted((1, ck - 1, conv_pw), slots, lead)
    shared = {
        "hidden_states": (batch, seq, hp),
        "residual_in": (batch, seq, hp),
        "token_mask": (1, max(1, seq // PWORD)),
        "state_scale": (1, 1, 1),
    } | ({"state_slot": (1,)} if verify else {})
    params = [
        ("rms1_w", (1, hp), "float32x64", "A.DDR"),
        ("in_w", (in_lo, H), "int8x64", "A.DDR"),
        ("in_p", (int(packed.in_proj_params.shape[0]),), "float32x64", "A.DDR"),
        ("conv_w", (ck, conv_pw), "float32x64", "A.DDR"),
        ("conv_state", conv_shape, "float32x64", "A.DDR"),
        ("pos_a_w", (1, 1), "float32x64", "A.DDR"),
        ("dt_bias_w", (1, 1), "float32x64", "A.DDR"),
        ("gnorm_w", (1, NBV), "float32x64", "A.DDR"),
        ("recurrent_state", state_shape, "float32x64", "A.DDR"),
        ("o_w", (o_lo, val_dim), "int8x64", "A.DDR"),
        ("o_p", (int(packed.o_params.shape[0]),), "float32x64", "A.DDR"),
        ("in_w1", (in_nb - in_lo, H), "int8x64", "A.DDR1"),
        ("o_w1", (o_nb - o_lo, val_dim), "int8x64", "A.DDR1"),
    ] + mlp.params(config, packed, cores)
    if verify:
        params += [
            ("state_slots", state_shape, "float32x64", "A.DDR"),
            ("conv_slots", conv_shape, "float32x64", "A.DDR"),
        ]

    if seq > VERIFY_ROWS:
        import numpy as np

        from ...ops.deltanet_gated_rmsnorm_rvv import deltanet_gated_rmsnorm_rvv
        from ...ops.deltanet_gates_rvv import deltanet_gates_rvv
        from ...ops.deltanet_l2norm_rvv import deltanet_l2norm_rvv
        from ...ops.deltanet_wy_rvv import deltanet_wy_back, deltanet_wy_front
        from ...ops.imc_grams_int8 import imc_grams_int8
        from ...ops.imc_limb_mm import imc_limb_mm
        from .axq_linear_attention_impl import RVV_CHUNK

        if seq % RVV_CHUNK:
            raise ValueError(f"prefill chunk {seq} must be a multiple of {RVV_CHUNK}")
        BHS = BH * seq
        gram_a_shape = (BH * (seq // RVV_CHUNK), RVV_CHUNK, NBK)
        gram_out_shape = (BH, seq, RVV_CHUNK // PWORD)

        def to_heads(x, lo, heads, nb):  # heads lo.. of (seq, *, nb) -> (heads * seq, nb)
            r = axol.atomic.reshape(x, shape=(1, seq, int(x.shape[1]) // nb, nb))
            t = _transpose(r.tile(slice(lo, lo + heads), dim=2), (0, 2, 1, 3), cores, 1)
            return axol.atomic.reshape(t, shape=(heads * seq, nb))

        def repeat_rows(x, nb):  # (BHK, seq, nb) -> (BH, seq, nb)
            if REP == 1:
                return x
            src = axol.atomic.reshape(x, shape=(BHK, 1, seq, nb))
            t = A.alloc_buffer((BHK, REP, seq, nb), x.dtype, scope=A.DDR)
            _spread(
                BHK,
                cores,
                lambda k, c: axol.core.repeat(
                    src.tile(k, dim=0), nb_repetitions=(1, REP, 1, 1), output=t.tile(k, dim=0)
                ),
            )
            return axol.atomic.reshape(t, shape=(BH, seq, nb))

        def l2(x, **kw):  # (BHK * seq, NBK) -> L2-normed (BHS, NBK)
            n = deltanet_l2norm_rvv(x, eps=eps, cores=cores, generation=EUROPA, **kw)
            return axol.atomic.reshape(
                repeat_rows(axol.atomic.reshape(n, shape=(BHK, seq, NBK)), NBK), shape=(BHS, NBK)
            )

        def grams(q, k):  # each sub-chunk's IMC int8 K K^T and Q K^T
            kk, qk = imc_grams_int8(
                axol.atomic.reshape(q, shape=gram_a_shape),
                axol.atomic.reshape(k, shape=gram_a_shape),
                cores=cores,
                generation=EUROPA,
            )
            return tuple(axol.atomic.reshape(g, shape=gram_out_shape) for g in (kk, qk))

        def prefill_body(hidden, residual_in, token_mask, state_scale, p, **_):
            state = _slot0(p["recurrent_state"], slots, lead)
            xq, sx = _norm(hidden, p["rms1_w"], config, cores)
            proj = _proj(xq, sx, p, "in", packed.in_proj_chain, in_nb, cores)
            conv = causal_conv1d(
                axol.atomic.reshape(_columns(proj, 0, conv_pw, cores), shape=(1, seq, conv_pw)),
                p["conv_w"],
                _slot0(p["conv_state"], slots, lead),
                state_scale=state_scale,
                token_mask=token_mask,
                cores=cores,
            )
            cs = silu_rvv(
                axol.atomic.reshape(conv, shape=(seq, conv_pw)), cores=cores, generation=EUROPA
            )
            qk = had_rotate_rvv(
                _columns(cs, 0, 2 * key_pw, cores), block=DK, cores=cores, generation=EUROPA
            )
            z_hm = to_heads(_columns(proj, z_off, val_pw, cores), 0, BH, NBV)
            v_km = axol.atomic.reshape(
                to_heads(_columns(cs, 2 * key_pw, val_pw, cores), 0, BH, NBV), shape=(BH, seq, NBV)
            )
            ql = l2(to_heads(qk, 0, BHK, NBK), scale=float(DK) ** -0.5)
            kl = l2(to_heads(qk, BHK, BHK, NBK))
            g_all, beta_all = deltanet_gates_rvv(
                _columns(proj, a_off, 1, cores),
                _columns(proj, b_off, 1, cores),
                p["pos_a_w"],
                p["dt_bias_w"],
                token_mask,
                num_heads=BH,
                generation=EUROPA,
            )
            kkm, qkm = grams(ql, kl)
            q_h, k_h = (axol.atomic.reshape(x, shape=(BH, seq, NBK)) for x in (ql, kl))
            # The WY/UT form per RVV_CHUNK sub-chunk, its four matmuls on the IMC; each
            # sub-chunk continues from the state the previous one wrote.
            o = A.alloc_buffer((BH, seq, NBV), "float32x64", scope=A.DDR)
            one = A.alloc_constant(np.ones((1, 1, PWORD), np.float32), "float32x64", scope=A.DDR)
            for c in range(seq // RVV_CHUNK):
                rows = slice(c * RVV_CHUNK, (c + 1) * RVV_CHUNK)
                k_c, q_c, v_c, kk_c, qk_c = (
                    x.tile(rows, dim=1) for x in (k_h, q_h, v_km, kkm, qkm)
                )
                blocks = slice(rows.start // PWORD, rows.stop // PWORD)
                g_c, beta_c = (x.tile(blocks, dim=1) for x in (g_all, beta_all))
                ss = one if c else state_scale
                ks0, qs0 = imc_limb_mm(
                    k_c,
                    state,
                    a2=q_c,
                    b_scale=ss,
                    cores=cores,
                    generation=EUROPA,
                )
                vnew, pm, kdt, av = deltanet_wy_front(
                    k_c, v_c, ks0, g_c, beta_c, kk_c, qk_c, cores=cores, generation=EUROPA
                )
                oi, u = imc_limb_mm(pm, vnew, a2=kdt, cores=cores, generation=EUROPA)
                deltanet_wy_back(
                    qs0,
                    oi,
                    u,
                    av,
                    ss,
                    state,
                    output=o.tile(rows, dim=1),
                    cores=cores,
                    generation=EUROPA,
                )
            core3 = deltanet_gated_rmsnorm_rvv(
                axol.atomic.reshape(o, shape=(BHS, NBV)),
                z_hm,
                p["gnorm_w"],
                eps=eps,
                cores=cores,
                generation=EUROPA,
            )
            core3 = axol.atomic.reshape(
                _transpose(
                    axol.atomic.reshape(core3, shape=(1, BH, seq, NBV)), (0, 2, 1, 3), cores, 2
                ),
                shape=(seq, val_pw),
            )
            oq, o_sc = rows_sharded(
                act_had_quant_i8_rvv, core3, core_ids=core_ids(cores), generation=EUROPA
            )
            o = _proj(oq, o_sc, p, "o", packed.o_chain, o_nb, cores)
            residual = _add(residual_in, o, cores)
            return mlp.tail(config, packed, residual, p, seq, cores)

        return Part(shared, params, prefill_body, None)

    def prefetch_first(p, after=None):
        return _prefetch(p, "in", packed.in_proj_chain, in_nb, cores, after=after)

    def batch_body(hidden, residual_in, state_scale, p, pre=None, prefetch_next=None, **_):
        """``batch`` sequences' tokens: one weight stream for the rows, each row's mixer step on
        its own row of the state tables."""
        x = axol.atomic.reshape(hidden, shape=(1, batch, hp))
        in_pre = _started(prefetch_first(p) if pre is None else pre)
        xq, sx = _norm(x, p["rms1_w"], config, cores)
        proj = _proj(xq, sx, p, "in", packed.in_proj_chain, in_nb, cores, in_pre)
        o_pre = _prefetch(p, "o", packed.o_chain, o_nb, cores, l1=O_L1)
        n_pw = int(proj.shape[-1])
        oq = A.alloc_buffer((batch, val_pw), "int8x64", scope=A.DDR)
        o_sc = A.alloc_buffer((batch, 1), "float32x64", scope=A.DDR)
        for b in range(batch):
            row = slice(b, b + 1)
            proj_b = A.alloc_buffer((1, n_pw), proj.dtype, scope=A.DDR)
            axol.atomic.copy(proj.tile(row, dim=0), output=proj_b)
            q_b, s_b = deltanet_decode_rvv(
                proj_b,
                p["conv_w"],
                p["conv_state"],
                state_scale,
                p["pos_a_w"],
                p["dt_bias_w"],
                p["gnorm_w"],
                p["recurrent_state"],
                row=b,
                num_key_heads=BHK,
                q_eps=eps,
                q_scale=float(DK) ** -0.5,
                gnorm_eps=eps,
                cores=cores,
                generation=EUROPA,
            )
            axol.atomic.copy(q_b, output=oq.tile(row, dim=0))
            axol.atomic.copy(s_b, output=o_sc.tile(row, dim=0))
        o = _proj(oq, o_sc, p, "o", packed.o_chain, o_nb, cores, o_pre)
        residual = _add(axol.atomic.reshape(residual_in, shape=(1, batch, hp)), o, cores)
        out = mlp.tail(config, packed, residual, p, batch, cores, prefetch_next=prefetch_next)
        return axol.atomic.reshape(out, shape=(batch, 1, hp))

    if batch > 1:
        return Part(shared, params, batch_body, prefetch_first)

    def body(
        hidden,
        residual_in,
        token_mask,
        state_scale,
        p,
        state_slot=None,
        pre=None,
        prefetch_next=None,
        **_,
    ):
        if verify:  # slot 0 of the caches' own pools moves to slot state_slot of the tables
            for c in core_ids(cores):
                with A.AICore(core=c):
                    pool_rebase(
                        state_slot,
                        [p["recurrent_state"], p["conv_state"]],
                        [p["state_slots"], p["conv_slots"]],
                        pos=0,
                        core=c,
                    )
        state, conv = (_slot0(p[n], slots, lead) for n in ("recurrent_state", "conv_state"))
        in_pre = _started(prefetch_first(p) if pre is None else pre)
        xq, sx = _norm(hidden, p["rms1_w"], config, cores)
        proj = _proj(xq, sx, p, "in", packed.in_proj_chain, in_nb, cores, in_pre)
        o_pre = _prefetch(p, "o", packed.o_chain, o_nb, cores, l1=O_L1)
        oq, o_sc = deltanet_decode_rvv(
            proj,
            p["conv_w"],
            conv,
            state_scale,
            p["pos_a_w"],
            p["dt_bias_w"],
            p["gnorm_w"],
            state,
            state_out=_rows(p["state_slots"], seq) if verify else None,
            conv_out=_rows(p["conv_slots"], seq) if verify else None,
            num_key_heads=BHK,
            q_eps=eps,
            q_scale=float(DK) ** -0.5,
            gnorm_eps=eps,
            cores=cores,
            generation=EUROPA,
        )
        o = _proj(oq, o_sc, p, "o", packed.o_chain, o_nb, cores, o_pre)
        residual = axol.core.add(residual_in, axol.atomic.reshape(o, shape=(1, seq, hp)))
        return mlp.tail(config, packed, residual, p, seq, cores, prefetch_next=prefetch_next)

    return Part(shared, params, body, prefetch_first)


def _fa(config, ctx, cores, mlp, seq=1, batch=1, lead=False):
    """One gated full-attention layer of ``seq`` rows. In a batched build (``lead``) the caches
    are ``batch``-row tables, a sequence per row; a decode of ``batch`` rows writes and attends
    row b's KV at row b's own position (lane b of seq_pos, row b of attn_mask_positions)."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.compiler.config import HardwareGeneration

    from ...ops.axq_attn_prep_rvv import axq_attn_prep_rvv
    from ...ops.axq_gate_quant_rvv import axq_gate_quant_rvv
    from ...ops.axq_kscale_update_rvv import axq_kscale_update_rvv
    from ...ops._rvv import core_ids
    from ...ops.axq_mlp import ddr1_split
    from ...ops.axq_sdpa import axq_sdpa, choose_tiles
    from ...ops.axq_vsum_update_rvv import SLOT_TOKENS, axq_vsum_update_rvv
    from ...ops.axq_vzero_tail_rvv import axq_vzero_tail_rvv
    from ...ops.call_liveness import update_kv_cache as update_kv_cache_live
    from .axq_full_attention_impl import plan_axq_full_attention_layer

    packed = plan_axq_full_attention_layer(mlp.view(config))
    EUROPA = HardwareGeneration.EUROPA
    eps = config.rms_norm_eps
    H, hd = config.hidden_size, config.head_dim
    nq, nkv = config.num_attention_heads, config.num_key_value_heads
    hp, hdp = H // PWORD, hd // PWORD
    rot_pw = config.rotary_dim // PWORD
    q_out = nq * hd
    q_out_pw = q_out // PWORD
    verify = 1 < seq <= VERIFY_ROWS
    kvt = choose_tiles(seq, ctx, head_dim_blocks=hdp, dv_blocks=hdp)[1]
    # The SDPA's query rows per pass (0: all), a divisor of seq; the rows are independent.
    rows = SDPA_ROWS // -(-nq // cores)
    seq_tile = 0 if seq <= rows else next(t for t in range(rows, 0, -1) if seq % t == 0)
    n_kv_tiles = -(-ctx // (kvt * PWORD))
    qkv_nb, o_nb = int(packed.qkv.shape[0]), int(packed.o.shape[0])
    qkv_lo, o_lo = ddr1_split(qkv_nb, cores), ddr1_split(o_nb, cores)
    scale = 1.0 / hd**0.5

    shared = {
        "seq_pos": (1,),
        "hidden_states": (batch, seq, hp),
        "residual_in": (batch, seq, hp),
        "q_rope_cos": (batch, seq, rot_pw),
        "q_rope_sin": (batch, seq, rot_pw),
        "attn_mask_positions": (batch, seq, 2),
        "token_mask": (1, max(1, seq // PWORD)),
    } | ({"undo_slot": (1,)} if verify else {})
    cache = (batch, nkv, ctx, hdp)
    params = [
        ("rms1_w", (1, hp), "float32x64", "A.DDR"),
        ("qkv_w", (qkv_lo, H), "int8x64", "A.DDR"),
        ("qkv_p", (int(packed.qkv_params.shape[0]),), "float32x64", "A.DDR"),
        ("q_norm_w", (1, hdp), "float32x64", "A.DDR"),
        ("k_norm_w", (1, hdp), "float32x64", "A.DDR"),
        ("v_rscale", (1, hdp), "float32x64", "A.DDR"),
        ("v_scale", (1, hdp), "float32x64", "A.DDR"),
        ("v_mean", (nkv, hdp), "float32x64", "A.DDR"),
        ("k_out", cache, "int8x64", "A.DDR"),
        ("v_out", cache, "int8x64", "A.DDR"),
        ("ks_out", (batch, nkv, ctx // PWORD), "float32x64", "A.DDR"),
        ("sdpa_weights_q_scale", (1, 1), "float32x64", "A.DDR"),
        ("sdpa_output_dq_scale", (1, hdp), "float32x64", "A.DDR"),
        ("sdpa_denominator_scale", (1, 1), "float32x64", "A.DDR"),
        ("vsum_out", (batch, nkv, ctx // SLOT_TOKENS, hdp), "int32x64", "A.DDR"),
        ("gate_sig_lut", (2,), "float32x64", "A.DDR"),
        ("one", (1,), "float32x64", "A.DDR"),
        ("o_w", (o_lo, q_out), "int8x64", "A.DDR"),
        ("o_p", (int(packed.o_params.shape[0]),), "float32x64", "A.DDR"),
        ("qkv_w1", (qkv_nb - qkv_lo, H), "int8x64", "A.DDR1"),
        ("o_w1", (o_nb - o_lo, q_out), "int8x64", "A.DDR1"),
    ] + mlp.params(config, packed, cores)
    if verify:
        params.append(("vsum_undo", (VERIFY_ROWS, 1, nkv, hdp), "int32x64", "A.DDR"))

    def prefetch_first(p, after=None):
        return _prefetch(p, "qkv", packed.qkv_chain, qkv_nb, cores, after=after)

    # An SDPA core's channel 1 must be clear across SDPA: o_proj tiles land before it (two, none
    # at a large KV tile) and the rest launch after.
    streamed, ids = seq <= VERIFY_ROWS, core_ids(cores)
    attn_cores, spare = ids[:nkv], ids[nkv:]
    kv_core, ks_core, vs_core, gq_core = (spare + (None,) * 4)[:4] if streamed else (None,) * 4
    late = kvt >= 32

    def by_row(x, heads, last):
        """A head-major ``(heads, batch, last)`` prep output as ``(batch, heads, last)``: the
        per-sequence ops index the batch row first. The reorder splits the rows over the first
        cores, one band each, and its consumers (the kv, ks and vs cores) may run outside that
        band, hence the barrier `_rows_first` ends with."""
        return _rows_first(x, heads, batch, last, cores)

    def batch_body(
        hidden,
        residual_in,
        seq_pos,
        q_rope_cos,
        q_rope_sin,
        attn_mask_positions,
        token_mask,
        p,
        pre=None,
        prefetch_next=None,
        **_,
    ):
        """``batch`` sequences' tokens: one weight stream for the rows (norms, projections,
        gate, MLP take them as a verify takes its tokens), each row's KV write, K scale, V sum
        and attention on its own row of the caches at its own position."""

        def o_prefetch(only, first=None, l1=O_L1):
            return _prefetch(p, "o", packed.o_chain, o_nb, cores, l1=l1, only=only, first=first)

        x = axol.atomic.reshape(hidden, shape=(1, batch, hp))
        qkv_pre = _started(prefetch_first(p) if pre is None else pre)
        xq, sx = _norm(x, p["rms1_w"], config, cores)
        qkv = _proj(xq, sx, p, "qkv", packed.qkv_chain, qkv_nb, cores, qkv_pre)
        o_pre = o_prefetch(spare[3:]) | ({} if late else o_prefetch(attn_cores, first=2))
        q_i8, q_sc, k_i8, k_sc, v_i8 = axq_attn_prep_rvv(
            qkv,
            p["q_norm_w"],
            p["k_norm_w"],
            axol.atomic.reshape(q_rope_cos, shape=(batch, rot_pw)),
            axol.atomic.reshape(q_rope_sin, shape=(batch, rot_pw)),
            p["v_rscale"],
            p["v_mean"],
            num_q=nq,
            num_kv=nkv,
            scale=scale,
            eps=eps,
            cores=cores,
            generation=EUROPA,
        )
        k_b = axol.atomic.reshape(by_row(k_i8, nkv, hdp), shape=(batch, nkv, 1, hdp))
        v_b = axol.atomic.reshape(by_row(v_i8, nkv, hdp), shape=(batch, nkv, 1, hdp))
        k_out, v_out = update_kv_cache_live(
            k_b, v_b, p["k_out"], p["v_out"], seq_pos, core=kv_core
        )
        ks = axq_kscale_update_rvv(
            axol.atomic.reshape(by_row(k_sc, nkv, 1), shape=(batch, nkv, 1, 1)),
            p["ks_out"],
            seq_pos,
            update_len=1,
            core=ks_core,
            generation=EUROPA,
        )
        _, vbar = axq_vsum_update_rvv(
            v_b,
            p["vsum_out"],
            seq_pos,
            p["v_scale"],
            token_mask,
            update_len=1,
            tile_len=kvt * PWORD,
            n_tiles=n_kv_tiles,
            core=vs_core,
            generation=EUROPA,
        )
        for c in attn_cores:
            if c in o_pre:
                o_pre[c].land()
        o_pre |= o_prefetch(spare[:3])
        attn = axq_sdpa(
            axol.atomic.reshape(by_row(q_i8, nq, hdp), shape=(batch, nq, 1, hdp)),
            k_out,
            v_out,
            axol.atomic.reshape(by_row(q_sc, nq, 1), shape=(batch, nq, 1)),
            p["sdpa_weights_q_scale"],
            p["sdpa_output_dq_scale"],
            denominator_scale=p["sdpa_denominator_scale"],
            value_column_mean=vbar,
            v_mean=p["v_mean"],
            kv_tile_blocks=kvt,
            seq_tile=seq_tile,
            key_token_scale=ks,
            enable_gqa=True,
            scale=scale,
            mask_query_positions=attn_mask_positions,
            cores=cores,
            generation=EUROPA,
        )
        if late:
            o_pre |= o_prefetch(attn_cores, l1=None)
        for c in attn_cores:
            if c in o_pre:
                o_pre[c].start()
        # Back to the rows of one call (1, heads, batch, d), the layout the gate takes (on
        # gq_core, outside the reorder's band).
        attn = axol.atomic.reshape(
            _rows_first(attn, batch, nq, hdp, cores), shape=(1, nq, batch, hdp)
        )
        gate = qkv[:, q_out_pw : 2 * q_out_pw]
        gq = (p["gate_sig_lut"], p["one"])
        oq, o_sc = axq_gate_quant_rvv(attn, gate, *gq, core=gq_core, generation=EUROPA)
        o = _proj(oq, o_sc, p, "o", packed.o_chain, o_nb, cores, o_pre)
        residual = _add(axol.atomic.reshape(residual_in, shape=(1, batch, hp)), o, cores)
        out = mlp.tail(config, packed, residual, p, batch, cores, prefetch_next=prefetch_next)
        return axol.atomic.reshape(out, shape=(batch, 1, hp))

    if batch > 1:
        return Part(shared, params, batch_body, prefetch_first)

    def body(
        hidden,
        residual_in,
        seq_pos,
        q_rope_cos,
        q_rope_sin,
        attn_mask_positions,
        token_mask,
        p,
        undo_slot=None,
        pre=None,
        prefetch_next=None,
        **_,
    ):
        def o_prefetch(only, first=None, l1=O_L1):
            return _prefetch(p, "o", packed.o_chain, o_nb, cores, l1=l1, only=only, first=first)

        qkv_pre = _started(prefetch_first(p) if pre is None else pre) if streamed else None
        xq, sx = _norm(hidden, p["rms1_w"], config, cores)
        qkv = _proj(xq, sx, p, "qkv", packed.qkv_chain, qkv_nb, cores, qkv_pre)
        o_pre = None
        if streamed:
            o_pre = o_prefetch(spare[3:]) | ({} if late else o_prefetch(attn_cores, first=2))
        q_i8, q_sc, k_i8, k_sc, v_i8 = axq_attn_prep_rvv(
            qkv,
            p["q_norm_w"],
            p["k_norm_w"],
            axol.atomic.reshape(q_rope_cos, shape=(seq, rot_pw)),
            axol.atomic.reshape(q_rope_sin, shape=(seq, rot_pw)),
            p["v_rscale"],
            p["v_mean"],
            num_q=nq,
            num_kv=nkv,
            scale=scale,
            eps=eps,
            cores=cores,
            generation=EUROPA,
        )
        k_out, v_out = update_kv_cache_live(
            axol.atomic.reshape(k_i8, shape=(1, nkv, seq, hdp)),
            axol.atomic.reshape(v_i8, shape=(1, nkv, seq, hdp)),
            p["k_out"],
            p["v_out"],
            seq_pos,
            core=kv_core,
        )
        if not streamed:  # a prefill chunk zeroes V past the live length (K there is masked)
            tail = dict(update_len=seq, tile_len=kvt * PWORD, generation=EUROPA)
            v_out = axq_vzero_tail_rvv(v_out, seq_pos, token_mask, **tail)
        ks = axq_kscale_update_rvv(
            axol.atomic.reshape(k_sc, shape=(1, nkv, seq, 1)),
            p["ks_out"],
            seq_pos,
            update_len=seq,
            core=ks_core,
            generation=EUROPA,
        )
        _, vbar = axq_vsum_update_rvv(
            axol.atomic.reshape(v_i8, shape=(1, nkv, seq, hdp)),
            p["vsum_out"],
            seq_pos,
            p["v_scale"],
            token_mask,
            update_len=seq,
            tile_len=kvt * PWORD,
            n_tiles=n_kv_tiles,
            undo=p.get("vsum_undo"),
            undo_slot=undo_slot,
            core=vs_core,
            generation=EUROPA,
        )
        if streamed:
            for c in attn_cores:
                if c in o_pre:
                    o_pre[c].land()
            o_pre |= o_prefetch(spare[:3])
        attn = axq_sdpa(
            axol.atomic.reshape(q_i8, shape=(1, nq, seq, hdp)),
            k_out,
            v_out,
            axol.atomic.reshape(q_sc, shape=(1, nq, seq)),
            p["sdpa_weights_q_scale"],
            p["sdpa_output_dq_scale"],
            denominator_scale=p["sdpa_denominator_scale"],
            value_column_mean=vbar,
            v_mean=p["v_mean"],
            kv_tile_blocks=kvt,
            seq_tile=seq_tile,
            key_token_scale=ks,
            enable_gqa=True,
            scale=scale,
            mask_query_positions=attn_mask_positions,
            cores=cores,
            generation=EUROPA,
        )
        if streamed:
            if late:
                o_pre |= o_prefetch(attn_cores, l1=None)
            for c in attn_cores:
                if c in o_pre:
                    o_pre[c].start()
        gq = (p["gate_sig_lut"], p["one"])
        if streamed:
            gate = qkv[:, q_out_pw : 2 * q_out_pw]
            oq, o_sc = axq_gate_quant_rvv(attn, gate, *gq, core=gq_core, generation=EUROPA)
        else:  # a chunk's rows over the cores
            oq = A.alloc_buffer((seq, q_out_pw), "int8x64", scope=A.DDR)
            o_sc = A.alloc_buffer((seq, 1), "float32x64", scope=A.DDR)
            _spread(
                seq,
                cores,
                lambda r, c: axq_gate_quant_rvv(
                    attn.tile(r, dim=2),
                    qkv.tile(r, dim=0).tile(slice(q_out_pw, 2 * q_out_pw), dim=1),
                    *gq,
                    output=oq.tile(r, dim=0),
                    scales=o_sc.tile(r, dim=0),
                    core=c,
                    generation=EUROPA,
                ),
            )
        o = _proj(oq, o_sc, p, "o", packed.o_chain, o_nb, cores, o_pre)
        residual = _add(residual_in, o, cores)
        return mlp.tail(config, packed, residual, p, seq, cores, prefetch_next=prefetch_next)

    return Part(shared, params, body, prefetch_first if streamed else None)


def _mtp(config, ctx, cores, mlp, seq=1):
    """The MTP module: ``fc`` of normed [embedding; hidden], an attention layer, the draft head."""
    import numpy as np

    from axelera.compiler.alto import axol

    from ...ops.axq_mlp import ddr1_split
    from .axq_head import _head_chain, draft_config, head_body

    draft = draft_config(config)
    H, hp, vb = config.hidden_size, config.hidden_size // PWORD, draft.vocab_size // PWORD
    fc_chain, fc_p = _head_chain(np.zeros(H, np.float32))
    head_p = _head_chain(np.zeros(draft.vocab_size, np.float32))[1]
    fc_lo, head_lo = ddr1_split(hp, cores), ddr1_split(vb, cores)
    fa = _fa(config, ctx, cores, mlp, seq)
    shared = {k: v for k, v in fa.shared.items() if k != "residual_in"}
    params = [
        *(
            p
            for half in ("e", "h")
            for p in (
                (f"pre_{half}_w", (1, hp), "float32x64", "A.DDR"),
                (f"fc_{half}_w", (fc_lo, H), "int8x64", "A.DDR"),
                (f"fc_{half}_p", (int(fc_p.shape[0]),), "float32x64", "A.DDR"),
                (f"fc_{half}_w1", (hp - fc_lo, H), "int8x64", "A.DDR1"),
            )
        ),
        *fa.params,
        ("mtp_norm_w", (1, hp), "float32x64", "A.DDR"),
        ("draft_head_w", (head_lo, H), "int8x64", "A.DDR"),
        ("draft_head_p", (int(head_p.shape[0]),), "float32x64", "A.DDR"),
        ("draft_head_w1", (vb - head_lo, H), "int8x64", "A.DDR1"),
    ]
    head = head_body(draft, 1, cores)

    def body(hidden, token_embeds, p, **kw):
        halves = [
            _proj(
                *_norm(x, p[f"pre_{half}_w"], config, cores), p, f"fc_{half}", fc_chain, hp, cores
            )
            for half, x in (("e", token_embeds), ("h", hidden))
        ]
        x = axol.atomic.reshape(axol.core.add(*halves), shape=(1, seq, hp))
        out = fa.body(x, x, p=p, **kw)
        last = axol.atomic.copy(out[:, seq - 1 : seq, :])
        logits = head(
            last, p["mtp_norm_w"], p["draft_head_w"], p["draft_head_w1"], p["draft_head_p"]
        )
        return logits, last

    return Part(shared | {"token_embeds": (1, seq, hp)}, params, body, None)


def _la_commit(config, cores, slots):
    """A DeltaNet layer's states from slot ``state_slot`` to slot 0, where decode reads them;
    every argument binds its layer's ``slots``-slot caches whole."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.core.matmul._common import shards

    from ...ops._rvv import core_ids
    from ...ops.moe_pool_rebase import pool_rebase

    BH, DK = config.linear_num_value_heads, config.linear_key_head_dim
    NBV = config.linear_value_head_dim // PWORD
    conv_pw = (2 * config.linear_num_key_heads * DK + BH * config.linear_value_head_dim) // PWORD
    if slots < 2:
        raise ValueError(f"a commit moves a verify's row into slot 0, the caches hold {slots}")
    state = _slotted((BH, DK, NBV), slots)
    conv = _slotted((1, config.linear_conv_kernel_dim - 1, conv_pw), slots)
    hp = config.hidden_size // PWORD
    shared = {"hidden_states": (1, 1, hp), "residual_in": (1, 1, hp), "state_slot": (1,)}
    params = [
        (name, shape, "float32x64", "A.DDR")
        for name, shape in (
            ("recurrent_state", state),
            ("conv_state", conv),
            ("state_src", state),
            ("conv_src", conv),
            ("state_slots", state),
            ("conv_slots", conv),
        )
    ]

    def body(hidden, residual_in, state_slot, p, **_):
        for c, lo, hi in shards(BH, core_ids(cores)):
            with A.AICore(core=c):
                pool_rebase(
                    state_slot,
                    [p["state_src"], p["conv_src"]],
                    [p["state_slots"], p["conv_slots"]],
                    pos=0,
                    core=c,
                )
                src, conv_src, dst, conv_dst = (
                    _slot0(p[n], slots)
                    for n in ("state_src", "conv_src", "recurrent_state", "conv_state")
                )
                axol.atomic.copy(src[lo:hi, :, :], output=dst[lo:hi, :, :], core=c)
                if lo == 0:
                    axol.atomic.copy(conv_src, output=conv_dst, core=c)
        return axol.atomic.reshape(hidden, shape=tuple(hidden.shape))  # a view: the spine passes

    return Part(shared, params, body, None)


def _fa_commit(config, ctx):
    """An attention layer's V sums less the verify rows dropped from ``undo_slot`` on."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto.compiler.config import HardwareGeneration

    from ...ops.axq_vsum_update_rvv import SLOT_TOKENS, axq_vsum_update_rvv

    nkv, hdp = config.num_key_value_heads, config.head_dim // PWORD
    hp = config.hidden_size // PWORD
    shared = {
        "seq_pos": (1,),
        "hidden_states": (1, 1, hp),
        "residual_in": (1, 1, hp),
        "token_mask": (1, 1),
        "undo_slot": (1,),
    }
    params = [
        ("v_scale", (1, hdp), "float32x64", "A.DDR"),
        ("v_out", (1, nkv, ctx, hdp), "int8x64", "A.DDR"),
        ("vsum_out", (1, nkv, ctx // SLOT_TOKENS, hdp), "int32x64", "A.DDR"),
        ("vsum_undo", (VERIFY_ROWS, 1, nkv, hdp), "int32x64", "A.DDR"),
    ]

    def body(hidden, residual_in, seq_pos, token_mask, undo_slot, p, **_):
        axq_vsum_update_rvv(
            p["v_out"],
            p["vsum_out"],
            seq_pos,
            p["v_scale"],
            token_mask,
            update_len=1,
            tile_len=ctx,
            n_tiles=1,
            undo=p["vsum_undo"],
            undo_slot=undo_slot,
            core=0,
            generation=HardwareGeneration.EUROPA,
        )
        return axol.atomic.copy(hidden)  # the block's output: a commit passes its spine through

    return Part(shared, params, body, None)


def make_block_kernel(
    config,
    ctx_len: int,
    phase: str,
    chunk_len=None,
    cores: int = 8,
    *,
    kinds: tuple,
    mlp=DenseMLP(),
    state_slots: int = 1,
    batch_size: int = 1,
    cache_rows: int = 1,
):
    """The IRModule of the consecutive layers ``kinds`` in one kernel; ``state_slots``: the
    slots of each DeltaNet state cache (a verify's rows beside the live state).

    ``cache_rows`` > 1 is a batched (split) build: every cache is a table with a row per
    sequence. Its decode runs ``batch_size`` rows, its prefill one row (a ``prefill_slot{r}``
    graph binds row r), and it has no MTP phases: a verify, a draft and a commit belong to one
    sequence, so ``state_slots`` gives way to the rows."""
    from tvm.runtime import String
    from tvm.script.parser import parse
    from tvm.script.parser.core.entry import _default_globals

    from axelera.compiler.alto import script as A

    from ...graph_descriptor import sublayer_tag

    SPINE = ("hidden_states", "residual_in")
    batched = cache_rows > 1
    if batched and phase in ("verify", "mtp", "commit"):
        raise ValueError(
            f"a batched build ({cache_rows} cache rows) has no {phase!r} graph: a verify, a "
            "draft and a commit are one sequence's MTP turn"
        )
    if batch_size > 1 and phase != "decode":
        raise ValueError(
            f"a split build prefills one row at a time (prefill_slot{{r}}); a {phase!r} of "
            f"{batch_size} rows is not built"
        )
    if batch_size > max(cache_rows, 1) or (batch_size > 1 and not batched):
        raise ValueError(
            f"a decode of {batch_size} rows needs {batch_size} cache rows, the caches hold "
            f"{cache_rows}"
        )
    if batch_size > VERIFY_ROWS:
        # Past it a decode's rows read as a prefill's: the MoE takes its every-expert mixer.
        raise ValueError(
            f"a decode of {batch_size} rows is not built: a batched decode takes at most "
            f"{VERIFY_ROWS} rows"
        )
    rows = batch_size if phase == "decode" else 1
    if phase == "decode":
        seq = 1
    elif phase in ("prefill", "verify", "mtp", "commit") and chunk_len:
        seq = int(chunk_len)
    else:
        raise NotImplementedError(
            f"block phase {phase!r} (prefill/verify/mtp/commit need a chunk_len)"
        )
    make = (
        {
            LA: lambda: _la(config, cores, mlp, seq, state_slots, rows, batched),
            FA: lambda: _fa(config, ctx_len, cores, mlp, seq, rows, batched),
            MTP: lambda: _mtp(config, ctx_len, cores, mlp, seq),
        }
        if phase != "commit"
        else {
            LA: lambda: _la_commit(config, cores, state_slots),
            FA: lambda: _fa_commit(config, ctx_len),
        }
    )
    parts = {k: make[k]() for k in dict.fromkeys(kinds)}
    shapes = {}
    for k in dict.fromkeys(kinds):
        shapes.update(parts[k].shared)
    lower, upper = [], []
    for j, k in enumerate(kinds):
        for name, shape, dtype, scope in parts[k].params:
            (upper if scope == "A.DDR1" else lower).append(
                (name + sublayer_tag(j), shape, dtype, scope)
            )

    def decl(name, shape, dtype, scope):
        return f"        {name}: A.Buffer({tuple(shape)!r}, {dtype!r}, scope={scope}),\n"

    src = "@A.ir_module\nclass AxQBlock:\n    @A.prim_func\n    def main(\n"
    for name in SHARED:
        if name in shapes:
            dtype = DTYPES.get(name, "float32x64")
            src += decl(name, shapes[name], dtype, "A.DDR")
    for p in lower + upper:
        src += decl(*p)
    src += "    ):\n"
    pds = [
        "dict(" + ", ".join(f"{n}={n}{sublayer_tag(j)}" for n, *_ in parts[k].params) + ")"
        for j, k in enumerate(kinds)
    ]
    for j, k in enumerate(kinds):
        spine = (
            (f"out{j - 1}", f"out{j - 1}")
            if j
            else (("hidden_states", "token_embeds") if k == MTP else SPINE)
        )
        linked_next = j + 1 < len(kinds) and seq <= VERIFY_ROWS
        pd = pds[j] + (f", p_next={pds[j + 1]}" if linked_next else "")
        extra = ", ".join(f"{n}={n}" for n in parts[k].shared if n not in SPINE + spine)
        src += f"        out{j} = _body_{j}({', '.join(spine)}, {extra}, p={pd})\n"
    src += f"        A.output(*_outs(out{len(kinds) - 1}))\n"
    # Each decode layer's first weight slots launch behind the previous layer's down.
    carry = {}

    def linked(j, k):
        def call(*args, p, p_next=None, **kw):
            nxt = p_next and (
                lambda after: carry.update(
                    {j + 1: parts[kinds[j + 1]].prefetch_first(p_next, after)}
                )
            )
            return parts[k].body(*args, p=p, pre=carry.pop(j, None), prefetch_next=nxt, **kw)

        return call

    env = {
        **_default_globals(),
        "A": A,
        "dict": dict,
        "_outs": lambda o: o if isinstance(o, tuple) else (o,),
        **{f"_body_{j}": linked(j, k) for j, k in enumerate(kinds)},
    }
    mod = parse(src, env)
    mod = mod.with_attr("dialect", String("axelerascript"))
    mod.__name__ = "AxQBlock"
    return mod
