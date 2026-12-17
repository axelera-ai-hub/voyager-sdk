# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Optimized LFM3 Metis implementation (registered as lfm3-metis-opt).

LFM3 is LFM2's hybrid decoder with a third layer kind and three per-block additions (see
lfm3.py), so this module reuses the LFM2 implementation's projections, packers and MLP tail
and adds only what differs:

* full_attention: LFM2's attention layer plus a sigmoid output gate per query head and a
  post_operator_norm before the residual add; RoPE is LFM3's zero-tail partial table.
* sliding_attention: the SAME kernel as full_attention. Only two host inputs differ: a
  band mask (query i sees keys i - sliding_window < j <= i) and a full-rotation RoPE table
  at its own theta. The kind binds them under their own names (LayerKernel.input_aliases),
  so no second kernel is written.
* conv: LFM2's short-conv layer (here at conv width 7) plus a post_operator_norm.

Every kind ends in the shared SwiGLU tail with LFM3's post_ffn_norm.

Both builders take a batch_size, as LFM2's do: the per-sequence IO, the KV cache and the conv
window lead with the row axis, and the norms and projections see batch*seq rows. A uniform
build runs the rows in lockstep (ragged prompts left-padded, the pad zeroed before the conv by
pad_mask and hidden from attention by the causal and band masks); a split build decodes every
row at its own position, each with its own causal and band mask (_rows_mask_inputs).

The head gate is a (num_heads, hidden) projection. The kernel runs it as a (num_heads *
head_dim, hidden) projection whose rows repeat each head's row head_dim times, so its output
already has the attention output's layout and the gate is one elementwise multiply. Per-row
weight scales repeat with the rows, so the result is the same number per head.
shortcut: the repeated rows stream head_dim times more gate weight (one extra q_proj-sized
matmul per attention layer, ~3% of the decode weight stream); a per-head scalar broadcast
across a head's lanes would remove it once an op does that broadcast.
"""

# flake8: noqa: F821  (A.Buffer dtype-string annotations look like F821 names)

import math
from typing import TYPE_CHECKING

import numpy as np

from ...host_inputs import BatchLayout, make_rope_cos_sin
from ...implementation import DecoderLayerImplementation, LayerKernel, register_implementation
from ..batching_helpers import batch_view, rows_view, swap_rows_axes
from ..lfm2.optimized_impl import (
    _NORM_CONSTS_SHAPE,
    ATTN_NORM_FOLD,
    CONV_NORM_FOLD,
    FFN_NORM_FOLD,
    Lfm2OptimizedImplementation,
    _batch_dims,
    _dq_table,
    _head_projections,
    _hidden_norm_dims,
    _nk,
    _stream_projections,
    _swiglu_mlp_tail,
    post_norm,
)
from ..lfm2.optimized_impl import attention_layer_buffers as lfm2_attention_layer_buffers
from ..lfm2.optimized_impl import conv_layer_buffers as lfm2_conv_layer_buffers
from ..row_bands import RowBands

if TYPE_CHECKING:
    from .lfm3 import LFM3Config

#: The host tensors a sliding_attention layer reads in place of the full-attention ones.
SWA_INPUT_ALIASES = {
    "attn_mask": "swa_attn_mask",
    "q_rope_cos": "swa_q_rope_cos",
    "q_rope_sin": "swa_q_rope_sin",
    "k_rope_cos": "swa_k_rope_cos",
    "k_rope_sin": "swa_k_rope_sin",
}

# Prefill row bands (models/row_bands.py): a batch-1 prefill at several cores runs the conv
# layer's per-token work (input norm, the chain after the short conv, the MLP input norm and
# the MLP tail) as one row band per core instead of on core 0.

#: Rows per band tile of the conv mixer and MLP tail: four bands of intermediates fit on chip.
_CONV_BAND_TILE = 64


def _post_norm_banded(x, consts, weight, hidden_dim, output=None):
    """post_norm over one row band: the tiled datapath, whose tile fits a band."""
    from ...ops.rms_norm_dpu_reduce import rms_norm_dpu_reduce

    kwargs = {} if output is None else {"output": output}
    return rms_norm_dpu_reduce(
        x,
        consts,
        normalized_shape=(hidden_dim,),
        weight_buffer=weight,
        invsqrt_method="additive",
        force_tiled=True,
        **kwargs,
    )


def _input_norm_quant_banded(bands, x, consts, qparams, norm_dims, fold):
    """The layer's input RMSNorm + int8 quantize as row bands."""
    from ..multicore_layer import hidden_norm_quant

    out = bands.output(tuple(int(s) for s in x.shape), "int8x64")

    def body(lo, hi, core):
        hidden_norm_quant(
            bands.rows_of(x, lo, hi),
            consts,
            qparams,
            norm_dims,
            fold,
            output=bands.rows_of(out, lo, hi),
            force_tiled=True,
        )

    bands.run(body)
    bands.keep_alive(x)
    return out


def _conv_mixer_banded(
    bands, conv_raw, c_gate, conv_ds, out_proj, post_op_norm, residual_in, hidden_dim, ffn, done=()
):
    """conv output, C gate, out_proj quant, out_proj (M-sharded from an L2 copy of the weight),
    post norm, residual add and the MLP input norm + quant, one row band per core in 64-row
    tiles. Returns (residual, gu_q), gu_q being the MLP input."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from tvm import tir

    from ...ops.quantized_matmul_activation import quantized_matmul_activation
    from ..multicore_layer import hidden_norm_quant

    out_proj_qs, out_proj_qz, out_proj_w, out_proj_dq = out_proj
    post_op_norm_consts, post_op_norm_w = post_op_norm
    rms2_consts, gate_proj_qparams, norm_dims = ffn
    bands.release(*done)
    shape = tuple(int(s) for s in residual_in.shape)
    residual = bands.output(shape, "float32x64")
    gu_q = bands.output(shape, "int8x64")
    rb, gb = tir.BufferSlice(residual), tir.BufferSlice(gu_q)
    w_l2 = bands.l2_buffer(out_proj_w)
    n = bands.tile_rows(_CONV_BAND_TILE)
    f32 = ((1, n, shape[-1]), "float32x64")

    def body(lo, hi, core):
        x, t, pj, oq = bands.scratch(
            core, "conv", (f32, f32, f32, ((1, n, shape[-1]), "int8x64")), A.L1
        )
        # The broadcast multiply reads its own copy of the rows: on the device a broadcast
        # elementwise op over a row slice of a larger buffer computes the wrong rows.
        axol.atomic.copy(bands.rows_of(conv_raw, lo, hi), output=x)
        axol.atomic.mul(x, conv_ds, output=t)
        axol.atomic.mul(bands.rows_of(c_gate, lo, hi), t, output=x)
        axol.atomic.mul(x, out_proj_qs, output=t)
        axol.atomic.add(t, out_proj_qz, output=x)
        axol.atomic.dpu_cast(x, output=oq)
        quantized_matmul_activation(
            oq, w_l2, out_proj_dq, output=pj, core=core, stage_weight_l2=False
        )
        _post_norm_banded(pj, post_op_norm_consts, post_op_norm_w, hidden_dim, output=x)
        band = bands.rows_of(rb, lo, hi)
        axol.atomic.add(bands.rows_of(residual_in, lo, hi), x, output=band)
        hidden_norm_quant(
            band,
            rms2_consts,
            gate_proj_qparams,
            norm_dims,
            FFN_NORM_FOLD,
            output=bands.rows_of(gb, lo, hi),
            force_tiled=True,
        )

    bands.run(body, _CONV_BAND_TILE, prologue=lambda core: bands.stage_l2(core, out_proj_w, w_l2))
    bands.keep_alive(conv_raw, c_gate, residual_in)
    return residual, gu_q


def _mlp_tail_banded(
    bands,
    residual,
    gu_q,
    hidden_dim,
    gate_up_proj_w,
    mlp_dq_params,
    silu_lut,
    down,
    post_ffn,
    tile=_CONV_BAND_TILE,
):
    """The SwiGLU MLP on the banded input ``gu_q``: matmuls N-sharded as before, then the
    post_ffn_norm + residual add as row bands."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto.axol.common import BufferInfo
    from tvm import tir

    from ...ops.fused_gate_up_swiglu import fused_gate_up_swiglu
    from ...ops.quantized_matmul_activation import quantized_matmul_activation_multicore

    down_proj_w, down_dq_params = down
    post_ffn_norm_consts, post_ffn_norm_w = post_ffn
    cores = bands.ids
    # No pin on mlp_split (read only in the down projection's regions) or d6 (written only in
    # them): the hazard check (evaluation.l2_hazard) finds no write over either at the shipped
    # sizes while it is live.
    mlp_split = fused_gate_up_swiglu(
        gu_q, gate_up_proj_w, mlp_dq_params, matrix_b1=None, luts=silu_lut, cores=cores
    )
    bands.release(gu_q)
    d6 = quantized_matmul_activation_multicore(
        mlp_split,
        down_proj_w,
        down_dq_params,
        cores=cores,
        matrix_a_is_split=True,
        matrix_b1=None,
        output=BufferInfo(dtype="float32x64"),
    )
    out = bands.output(tuple(int(s) for s in residual.shape), "float32x64")
    ob = tir.BufferSlice(out)

    def body(lo, hi, core):
        dn = _post_norm_banded(
            bands.rows_of(d6, lo, hi), post_ffn_norm_consts, post_ffn_norm_w, hidden_dim
        )
        axol.atomic.add(bands.rows_of(residual, lo, hi), dn, output=bands.rows_of(ob, lo, hi))

    bands.run(body, tile)
    bands.keep_alive(d6)
    bands.release(residual, out)
    return out


#: Rows per band tile of the attention tail and its MLP tail: 128 overflows L1.
_ATTN_BAND_TILE = 64

#: Most bytes of attention output one core gathers into L2 at a time. Four cores' gathers sit in
#: L2 beside the staged head-gate and o_proj weights, so a whole band of an 8192-row prefill
#: (8 MiB per core at 2048 channels) overflows it; a longer band gathers in blocks of this size.
_ATTN_GATHER_BYTES = 4 << 20


def _gather_rows(band: int, tile: int, row_bytes: int) -> int:
    """Rows of attention output one core gathers into L2 at a time: its whole band when that
    fits `_ATTN_GATHER_BYTES`, so the program is the one-block gather; else the largest divisor
    of the band that is a multiple of `tile` within the budget (at least one tile)."""
    if band * row_bytes <= _ATTN_GATHER_BYTES:
        return band
    return math.gcd(max(_ATTN_GATHER_BYTES // row_bytes // tile, 1) * tile, band)


def _head_prep_in_core_regions(cores, batch, num_q_heads, num_kv_heads) -> bool:
    """Whether :func:`_attn_head_prep` reads q/k/v inside core regions (a head group per core)."""
    q_bands, kv_bands = RowBands(cores, num_q_heads), RowBands(cores, num_kv_heads)
    return batch == 1 and bool(q_bands and kv_bands and q_bands.ids == kv_bands.ids)


def _attn_input_norm(bands, x, consts, qparams, norm_dims):
    """The attention layer's input RMSNorm + int8 quantize, as row bands when ``bands``."""
    from ..multicore_layer import hidden_norm_quant

    if bands:
        return _input_norm_quant_banded(bands, x, consts, qparams, norm_dims, ATTN_NORM_FOLD)
    return hidden_norm_quant(x, consts, qparams, norm_dims, ATTN_NORM_FOLD)


def _attn_head_prep(cores, q_heads, k_heads, v_heads, norms, ropes, qparams, caches, head_dim):
    """q/k RMSNorm, RoPE, int8 quantize, v's quantize and the KV-cache write:
    (q_attn, k_out, v_out).

    ``cores`` (batch-1 prefill, both head counts divisible by the core count) gives every core
    a contiguous group of q heads and of kv heads, which are contiguous slabs of the
    head-major buffers, so a core reads and writes one block per buffer. Otherwise the
    one-core op sequence, over every batch row.
    """
    from axelera.compiler.alto import axol
    from tvm import tir

    from ...ops.call_liveness import update_kv_cache as update_kv_cache_live
    from ...ops.quantize import quantize
    from ...ops.rms_norm_dpu_reduce import rms_norm_dpu_reduce
    from ..multicore_layer import quantize_activation

    (q_norm_consts, q_norm_w), (k_norm_consts, k_norm_w) = norms
    (q_sin, q_cos), (k_sin, k_cos) = ropes
    q_qp, k_qp, v_qp = qparams
    k_cache, v_cache, seq_pos = caches
    batch, num_q_heads, seq_len, head_dim_pw = (int(s) for s in q_heads.shape)
    num_kv_heads = int(k_heads.shape[1])
    q_bands, kv_bands = RowBands(cores, num_q_heads), RowBands(cores, num_kv_heads)

    def norm(x, consts, weight, **kw):
        return rms_norm_dpu_reduce(
            x,
            consts,
            normalized_shape=(head_dim,),
            weight_buffer=weight,
            invsqrt_method="additive",
            **kw,
        )

    if not _head_prep_in_core_regions(cores, batch, num_q_heads, num_kv_heads):
        rows = batch * seq_len
        q_norm = axol.atomic.reshape(
            norm(
                axol.atomic.reshape(q_heads, shape=(1, num_q_heads * rows, head_dim_pw)),
                q_norm_consts,
                q_norm_w,
            ),
            shape=(batch, num_q_heads, seq_len, head_dim_pw),
        )
        k_norm = axol.atomic.reshape(
            norm(
                axol.atomic.reshape(k_heads, shape=(1, num_kv_heads * rows, head_dim_pw)),
                k_norm_consts,
                k_norm_w,
            ),
            shape=(batch, num_kv_heads, seq_len, head_dim_pw),
        )
        trig_k = axol.core.concat(k_sin, k_cos, dim=2)
        k_rope = axol.core.rope(k_norm, trig_k)
        trig_q = axol.core.concat(q_sin, q_cos, dim=2)
        q_rope = axol.core.rope(q_norm, trig_q)
        k_update = quantize_activation(
            k_rope, k_qp, (num_kv_heads, seq_len), head_dim_pw, batch=batch
        )
        v_update = quantize_activation(
            v_heads, v_qp, (num_kv_heads, seq_len), head_dim_pw, batch=batch
        )
        k_out, v_out = update_kv_cache_live(k_update, v_update, k_cache, v_cache, seq_pos)
        q_attn = quantize_activation(
            q_rope, q_qp, (num_q_heads, seq_len), head_dim_pw, batch=batch
        )
        return q_attn, k_out, v_out

    # Read only by the bands, with no root read after them: no keep_alive, since the hazard
    # check (evaluation.l2_hazard) finds no write over them at the shipped sizes while the
    # bands read them.
    trig_k = axol.core.concat(k_sin, k_cos, dim=2)
    trig_q = axol.core.concat(q_sin, q_cos, dim=2)

    def rows2d(heads):
        return q_bands.output((heads * seq_len, head_dim_pw), "int8x64")

    q2, k2, v2 = rows2d(num_q_heads), rows2d(num_kv_heads), rows2d(num_kv_heads)
    q2s, k2s, v2s = tir.BufferSlice(q2), tir.BufferSlice(k2), tir.BufferSlice(v2)
    kv_of = {core: (lo, hi) for core, lo, hi in kv_bands.bands()}
    # A band of v goes straight to the quantize, whose 2D input cannot be a reshaped slice:
    # slice the 2D view of the whole buffer instead.
    v_rows = tir.BufferSlice(
        axol.atomic.reshape(v_heads, shape=(num_kv_heads * seq_len, head_dim_pw))
    )

    def quant(x, qp, out, lo, hi):
        n = (hi - lo) * seq_len
        quantize(
            x if len(x.shape) == 2 else axol.atomic.reshape(x, shape=(n, head_dim_pw)),
            axol.atomic.reshape(qp, shape=(2 * head_dim_pw,)),
            out=q_bands.rows_of(out, lo * seq_len, hi * seq_len, axis=0),
        )

    def body(lo, hi, core):
        klo, khi = kv_of[core]
        q = norm(q_bands.rows_of(q_heads, lo, hi), q_norm_consts, q_norm_w, force_tiled=True)
        k = norm(q_bands.rows_of(k_heads, klo, khi), k_norm_consts, k_norm_w, force_tiled=True)
        quant(axol.core.rope(k, trig_k), k_qp, k2s, klo, khi)
        quant(q_bands.rows_of(v_rows, klo * seq_len, khi * seq_len, axis=0), v_qp, v2s, klo, khi)
        quant(axol.core.rope(q, trig_q), q_qp, q2s, lo, hi)

    q_bands.run(body)
    q_bands.keep_alive(q_heads, k_heads, v_heads)

    def heads4(buf, heads):
        return axol.atomic.reshape(buf, shape=(1, heads, seq_len, head_dim_pw))

    k_out, v_out = update_kv_cache_live(
        heads4(k2, num_kv_heads), heads4(v2, num_kv_heads), k_cache, v_cache, seq_pos
    )
    q_bands.release(k2, v2)
    # q2 needs no release: the SDPA reads it at root scope, which ends its range there.
    return heads4(q2, num_q_heads), k_out, v_out


def _attn_out(
    bands, phase, attn_out, gate, head_gate, gate_sig, o_proj, post_op_norm, residual_in, mlp
):
    """Attention output, head gate, o quant, o_proj, post norm, residual add and the SwiGLU
    MLP: the layer's output rows (1, batch*seq, hidden_pw).

    ``head_gate`` is (the stacked q/k/v/gate weight, its splits, the gate's dequant). With
    ``bands`` ``gate`` is the normed attention input (see :func:`_head_and_gate_projections`):
    each core projects its tile's gate rows from the stack's gate slice, gathers its rows of
    the head-major attention output with one 2D copy per head (the transpose), runs the rest
    of the chain and the MLP's input norm on them; the MLP's matmuls stay N-sharded and its
    tail is banded again.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.common import BufferInfo
    from tvm import tir

    from ...ops.elementwise_mul import elementwise_mul
    from ...ops.fused_gate_up_swiglu import fused_gate_up_swiglu
    from ...ops.pointwise_lut import pointwise_lut
    from ...ops.quantize import quantize
    from ...ops.quantized_matmul_activation import _split_n, bs, quantized_matmul_activation
    from ...ops.rms_norm_dpu_reduce import rms_norm_dpu_reduce
    from ..multicore_layer import hidden_norm_quant, quantize_activation

    qkvg_w, qkvg_splits, head_gate_dq = head_gate
    gate_zero, gate_sig_lut, one = gate_sig
    o_qparams, o_proj_w, o_proj_dq = o_proj
    post_op_norm_consts, post_op_norm_w = post_op_norm
    (
        hidden_dim,
        cores,
        norm_dims,
        gate_proj_qparams,
        rms2_consts,
        silu_lut,
        gate_up_proj_w,
        mlp_dq_params,
        down_proj_w,
        down_dq_params,
        post_ffn_norm_consts,
        post_ffn_norm_w,
    ) = mlp
    batch, heads, seq_len, head_dim_pw = (int(s) for s in attn_out.shape)
    q_out_dim_pw = heads * head_dim_pw
    rows = batch * seq_len

    if not bands:
        # Per batch row in a batched prefill chunk (see swap_rows_axes).
        attn_t = swap_rows_axes(attn_out)
        attn_flat = axol.atomic.reshape(
            axol.core.dpu_cast(attn_t, output=BufferInfo(dtype="float32x64")),
            shape=(rows, q_out_dim_pw),
        )
        sig = pointwise_lut(
            axol.atomic.reshape(gate, shape=(rows, q_out_dim_pw)), gate_zero, gate_sig_lut, one
        )
        gated = axol.atomic.reshape(elementwise_mul(attn_flat, sig), shape=(1, rows, q_out_dim_pw))
        o3 = quantize_activation(gated, o_qparams, (rows,), q_out_dim_pw)
        o6 = _mixer_out_proj(o3, o_proj_w, o_proj_dq, phase, cores)
        o6n = post_norm(o6, post_op_norm_consts, post_op_norm_w, hidden_dim)
        residual = axol.core.add(residual_in, o6n)
        return _swiglu_mlp_tail(
            axol,
            BufferInfo,
            fused_gate_up_swiglu,
            quantized_matmul_activation,
            residual,
            None,
            None,
            None,
            hidden_dim,
            None,
            None,
            gate_up_proj_w,
            mlp_dq_params,
            silu_lut,
            down_proj_w,
            down_dq_params,
            cores=cores,
            gate_proj_qparams=gate_proj_qparams,
            rms2_consts=rms2_consts,
            norm_dims=norm_dims,
            post_ffn_norm_consts=post_ffn_norm_consts,
            post_ffn_norm_w=post_ffn_norm_w,
        )

    shape = tuple(int(s) for s in residual_in.shape)
    hidden_dim_pw = shape[-1]
    residual = bands.output(shape, "float32x64")
    gu_q = bands.output(shape, "int8x64")
    rb, gb = tir.BufferSlice(residual), tir.BufferSlice(gu_q)
    head_gate_w = _split_n(qkvg_w, qkvg_splits)[-1]
    gate_l2 = bands.l2_buffer(head_gate_w)
    o_l2 = bands.l2_buffer(o_proj_w)
    # A tile never crosses a batch row: it divides the band and the sequence.
    n = math.gcd(bands.tile_rows(_ATTN_BAND_TILE), seq_len)
    band_zero = A.alloc_constant(np.zeros((n, q_out_dim_pw, 64)), "float32x64", scope=A.DDR)
    d_all = tir.Ramp(0, 1, head_dim_pw)

    def tile_buffers(core):
        """Per-core tile buffers, reused by every tile (see RowBands.scratch). The post norm's
        output reuses the fp32 attention buffer when the widths agree."""
        f32_q = ((1, n, q_out_dim_pw), "float32x64")
        bufs = bands.scratch(
            core,
            "attn",
            (
                f32_q,
                f32_q,
                ((n, q_out_dim_pw), "float32x64"),
                ((n, q_out_dim_pw), "int8x64"),
                ((1, n, hidden_dim_pw), "float32x64"),
            )
            + (() if q_out_dim_pw == hidden_dim_pw else (((1, n, hidden_dim_pw), "float32x64"),)),
            A.L1,
        )
        return bufs if len(bufs) == 6 else [*bufs, bufs[1]]

    band_of = {core: (lo, hi) for core, lo, hi in bands.bands()}
    row_bytes = q_out_dim_pw * 64 * np.dtype(str(attn_out.dtype).split("x")[0]).itemsize
    block = _gather_rows(bands.tile_rows(None), n, row_bytes)

    def band_rows(core):
        """This core's current block of attention output rows, gathered from the head-major
        (batch, heads, seq, head_dim_pw) buffer with one copy per head and batch row: the tiles
        then read their rows with one op instead of a copy per head each."""
        (buf,) = bands.scratch(
            core, "attn_band", (((1, block, q_out_dim_pw), attn_out.dtype),), A.L2
        )
        return buf

    def gather(core, lo):
        hi = lo + block
        dst = band_rows(core)
        r = lo
        while r < hi:
            b, s0 = divmod(r, seq_len)
            m = min(hi - r, seq_len - s0)
            for h in range(heads):
                axol.atomic.copy(
                    bs(attn_out, b, h, tir.Ramp(s0, 1, m), d_all),
                    output=bs(
                        dst,
                        0,
                        tir.Ramp(r - lo, 1, m),
                        tir.Ramp(h * head_dim_pw, 1, head_dim_pw),
                    ),
                )
            r += m

    def flat(buf):
        return axol.atomic.reshape(buf, shape=(n, int(buf.shape[-1])))

    def body(lo, hi, core):
        g, a32, sg, o3, pj, normed = tile_buffers(core)
        quantized_matmul_activation(
            bands.rows_of(gate, lo, hi),
            gate_l2,
            head_gate_dq,
            output=g,
            core=core,
            stage_weight_l2=False,
        )
        block_lo = lo - (lo - band_of[core][0]) % block
        if lo == block_lo and lo != band_of[core][0]:
            gather(core, lo)
        axol.atomic.dpu_cast(
            bands.rows_of(band_rows(core), lo - block_lo, hi - block_lo), output=a32
        )
        pointwise_lut(flat(g), band_zero, gate_sig_lut, one, out=sg)
        elementwise_mul(flat(a32), sg, out=flat(g))
        quantize(flat(g), axol.atomic.reshape(o_qparams, shape=(2 * q_out_dim_pw,)), out=o3)
        quantized_matmul_activation(
            axol.atomic.reshape(o3, shape=(1, n, q_out_dim_pw)),
            o_l2,
            o_proj_dq,
            output=pj,
            core=core,
            stage_weight_l2=False,
        )
        rms_norm_dpu_reduce(
            pj,
            post_op_norm_consts,
            normalized_shape=(hidden_dim,),
            weight_buffer=post_op_norm_w,
            invsqrt_method="additive",
            output=normed,
            force_tiled=True,
        )
        band = bands.rows_of(rb, lo, hi)
        axol.atomic.add(bands.rows_of(residual_in, lo, hi), normed, output=band)
        hidden_norm_quant(
            band,
            rms2_consts,
            gate_proj_qparams,
            norm_dims,
            FFN_NORM_FOLD,
            output=bands.rows_of(gb, lo, hi),
            force_tiled=True,
        )

    def stage(core):
        gather(core, band_of[core][0])
        bands.stage_l2(core, head_gate_w, gate_l2)
        bands.stage_l2(core, o_proj_w, o_l2)

    bands.run(body, n, prologue=stage)
    bands.keep_alive(attn_out, residual_in)
    bands.release(gate)
    return _mlp_tail_banded(
        bands,
        residual,
        gu_q,
        hidden_dim,
        gate_up_proj_w,
        mlp_dq_params,
        silu_lut,
        (down_proj_w, down_dq_params),
        (post_ffn_norm_consts, post_ffn_norm_w),
        tile=_ATTN_BAND_TILE,
    )


def _head_and_gate_projections(
    qkv_q, qkvg_w, splits, dequants, reshapes, cores, phase, bands=None, pin_outputs=False
):
    """(q, k, v) head-major as _head_projections gives them, and the head gate (fp32 rows).

    ``qkvg_w`` stacks the q, k, v and head-gate weights on N (``splits`` blocks each), so a
    decode step N-shards the four as one weight stream over every core. Elsewhere four cores
    run q/k/v/gate as a group, one projection per core; a batched prefill chunk and fewer
    cores keep the q/k/v group (or sequence) and a separate gate matmul.

    With prefill row ``bands`` the gate slot is ``qkv_q`` unchanged: the banded tail projects
    each tile's gate rows itself (M-sharded, see :func:`_attn_out`), so the gate leaves core 0
    and never round-trips through a full-size buffer. ``pin_outputs`` goes to every projection
    group: set it when a consumer reads the outputs only inside core regions.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto.axol.common import BufferInfo

    from ...ops.parallel_matmul_group import parallel_matmul_group
    from ...ops.quantized_matmul_activation import (
        _split_n,
        quantized_matmul_activation,
        quantized_matmul_activation_multicore_fused,
    )

    four = int(cores or 1) >= 4
    if four and phase == "decode":
        *heads, gate = quantized_matmul_activation_multicore_fused(
            qkv_q,
            qkvg_w,
            dequants,
            cores=cores,
            splits=splits,
            outputs=(BufferInfo(dtype="float16x64"),) * 3 + (BufferInfo(dtype="float32x64"),),
        )
        # One query row per sequence: (batch, 1, heads, d) is already head-major in memory.
        return (
            *(
                axol.atomic.reshape(h, shape=(b, n, s, d))
                for h, (b, s, n, d) in zip(heads, reshapes)
            ),
            gate,
        )
    weights = _split_n(qkvg_w, splits)
    group_cores = tuple(range(3)) if int(cores or 1) >= 3 else None
    if bands:
        heads = _head_projections(
            qkv_q, weights[:3], dequants[:3], reshapes, group_cores, pin_outputs=pin_outputs
        )
        return (*heads, qkv_q)
    batched_chunk = reshapes[0][0] > 1 and reshapes[0][1] > 1
    if four and not batched_chunk:
        return parallel_matmul_group(
            qkv_q,
            weights,
            dequants,
            cores=(0, 1, 2, 3),
            output_dtype=["float16x64"] * 3 + ["float32x64"],
            reshape_shape=[*reshapes, None],
            transpose_dims=[(0, 2, 1, 3)] * 3 + [None],
            pin_outputs=pin_outputs,
        )
    heads = _head_projections(
        qkv_q, weights[:3], dequants[:3], reshapes, group_cores, pin_outputs=pin_outputs
    )
    gate = quantized_matmul_activation(
        qkv_q, weights[3], dequants[3], output=BufferInfo(dtype="float32x64")
    )
    return (*heads, gate)


def _mixer_out_proj(x, weight, dequant, phase, cores):
    """The mixer's output projection (o_proj, out_proj), fp32 out.

    At decode it is N-sharded over the cores: one token's projection is a single weight
    stream, and the other cores would otherwise wait for core 0 to read all of it.
    """
    from axelera.compiler.alto.axol.common import BufferInfo

    from ...ops.quantized_matmul_activation import quantized_matmul_activation_multicore

    shard = cores if phase == "decode" and int(cores or 1) > 1 else None
    return quantized_matmul_activation_multicore(
        x, weight, dequant, cores=shard, output=BufferInfo(dtype="float32x64")
    )


def make_attention_layer_kernel_multicore(
    config: "LFM3Config",
    ctx_len: int,
    phase: str,
    chunk_len: int | None = None,
    cores: int = 1,
    batch_size: int = 1,
):
    """An LFM3 attention layer (full or sliding: the host inputs tell them apart).

    LFM2's attention layer (QK-Norm, RoPE, GQA int8 SDPA over the KV cache) plus the head
    gate on the attention output, post_operator_norm on o_proj's output and post_ffn_norm in
    the MLP tail. head_dim is 128, so the design-P padding LFM2 needs at 64 is a no-op.

    batch_size > 1 processes that many sequences per call, as LFM2's layer does (see
    lfm2.optimized_impl._batch_dims): the per-sequence IO, the RoPE tables, attn_mask and the
    KV cache lead with the row axis, seq_pos packs row b's write index into lane b, and the
    norms, the projections (head gate included) and the MLP see batch_size*seq_len rows.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.utils.lut_chain import ChainedLUTMethod

    hidden_dim = config.hidden_size
    num_q_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    head_dim = config.head_dim
    if head_dim % 128:
        raise ValueError(f"lfm3-metis-opt needs head_dim a multiple of 128, got {head_dim}")
    intermediate_dim = config.mlp_intermediate_size
    head_dim_pw = head_dim // 64
    rope_dim_pw = head_dim_pw // 2
    hidden_dim_pw = hidden_dim // 64
    q_out_dim_pw = num_q_heads * head_dim_pw
    q_out_dim = q_out_dim_pw * 64
    kv_out_dim_pw = num_kv_heads * head_dim_pw
    intermediate_dim_pw = intermediate_dim // 64

    context_len = ctx_len
    seq_len = 1 if phase == "decode" else (chunk_len or ctx_len)
    batch, rows, seq_pos_pw = _batch_dims(batch_size, seq_len)

    multicore = bool(cores and cores > 1)
    sdpa_cores_kw = {"cores": cores} if multicore else {}
    norm_dims = _hidden_norm_dims(hidden_dim, rows)
    qkvg_splits = (q_out_dim_pw, kv_out_dim_pw, kv_out_dim_pw, q_out_dim_pw)
    qkv_reshapes = [
        (batch, seq_len, num_q_heads, head_dim_pw),
        (batch, seq_len, num_kv_heads, head_dim_pw),
        (batch, seq_len, num_kv_heads, head_dim_pw),
    ]
    # Prefill row bands (see the conv layer); the head prep splits by head group at batch 1.
    bands = RowBands(cores if phase == "prefill" else None, rows)
    head_cores = cores if phase == "prefill" and batch == 1 else None
    # A per-core head prep reads q/k/v only inside core regions: pin them, or they share L2
    # with the projection group's other buffers (banded or not).
    pin_qkv = _head_prep_in_core_regions(head_cores, batch, num_q_heads, num_kv_heads)

    @A.ir_module
    class Lfm3AttentionLayer:
        @A.prim_func
        def main(
            seq_pos: A.Buffer((seq_pos_pw,), "uint64x64", scope=A.DDR),
            hidden_states: A.Buffer((batch, seq_len, hidden_dim_pw), "float32x64", scope=A.DDR),
            rms1_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            q_proj_qparams: A.Buffer((2 * hidden_dim_pw,), "float32x64", scope=A.DDR),
            # q, k, v and the head gate (each head's row repeated head_dim times, module
            # docstring) stacked on N in that order (QKVG_WEIGHTS).
            qkvg_proj_w: A.Buffer((sum(qkvg_splits), hidden_dim), "int8x64", scope=A.DDR),
            q_proj_dq: A.Buffer((1, 1, 2 * q_out_dim_pw), "float32x64", scope=A.DDR),
            k_proj_dq: A.Buffer((1, 1, 2 * kv_out_dim_pw), "float32x64", scope=A.DDR),
            v_proj_dq: A.Buffer((1, 1, 2 * kv_out_dim_pw), "float32x64", scope=A.DDR),
            head_gate_dq: A.Buffer((1, 1, 2 * q_out_dim_pw), "float32x64", scope=A.DDR),
            gate_sig_lut: A.Buffer((2,), "float32x64", scope=A.DDR),
            # pointwise_lut's post-scale (1.0), a runtime input as in qwen3.5's gate.
            one: A.Buffer((1,), "float32x64", scope=A.DDR),
            q_norm_w: A.Buffer((head_dim_pw,), "float32x64", scope=A.DDR),
            q_norm_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            k_norm_w: A.Buffer((head_dim_pw,), "float32x64", scope=A.DDR),
            k_norm_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            k_rope_sin: A.Buffer((batch, seq_len, rope_dim_pw), "float32x64", scope=A.DDR),
            k_rope_cos: A.Buffer((batch, seq_len, rope_dim_pw), "float32x64", scope=A.DDR),
            q_rope_sin: A.Buffer((batch, seq_len, rope_dim_pw), "float32x64", scope=A.DDR),
            q_rope_cos: A.Buffer((batch, seq_len, rope_dim_pw), "float32x64", scope=A.DDR),
            k_cache_qparams: A.Buffer((2 * head_dim_pw,), "float32x64", scope=A.DDR),
            v_qparams: A.Buffer((2 * head_dim_pw,), "float16x64", scope=A.DDR),
            k_cache: A.Buffer(
                (batch, num_kv_heads, context_len, head_dim_pw), "int8x64", scope=A.DDR
            ),
            v_cache: A.Buffer(
                (batch, num_kv_heads, context_len, head_dim_pw), "int8x64", scope=A.DDR
            ),
            q_attn_qparams: A.Buffer((2 * head_dim_pw,), "float32x64", scope=A.DDR),
            sdpa_exp_lut: A.Buffer((2,), "float32x64", scope=A.DDR),
            sdpa_inv_lut: A.Buffer((2,), "float32x64", scope=A.DDR),
            sdpa_scores_dq_scale: A.Buffer((1, 1, 1, 1), "float32x64", scope=A.DDR),
            sdpa_weights_q_scale: A.Buffer((1, 1, 1, 1), "float32x64", scope=A.DDR),
            sdpa_output_dq_scale: A.Buffer((1, 1, 1, 1), "float32x64", scope=A.DDR),
            # Head-broadcast int8 mask: causal for full_attention, the band for
            # sliding_attention (bound to swa_attn_mask through the kind's aliases).
            attn_mask: A.Buffer((batch, 1, seq_len, context_len // 64), "int8x64", scope=A.DDR),
            o_qparams: A.Buffer((2 * q_out_dim_pw,), "float16x64", scope=A.DDR),
            o_proj_w: A.Buffer((hidden_dim_pw, q_out_dim), "int8x64", scope=A.DDR),
            o_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            post_op_norm_w: A.Buffer((hidden_dim_pw,), "float32x64", scope=A.DDR),
            post_op_norm_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            residual_in: A.Buffer((batch, seq_len, hidden_dim_pw), "float32x64", scope=A.DDR),
            rms2_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            gate_proj_qparams: A.Buffer((2 * hidden_dim_pw,), "float32x64", scope=A.DDR),
            silu_lut: A.Buffer((2,), "float32x64", scope=A.DDR),
            gate_up_proj_w: A.Buffer(
                (2 * intermediate_dim_pw, hidden_dim), "int8x64", scope=A.DDR
            ),
            mlp_dq_params: A.Buffer((1, 1, 6 * intermediate_dim_pw), "float32x64", scope=A.DDR),
            down_proj_w: A.Buffer((hidden_dim_pw, intermediate_dim), "int8x64", scope=A.DDR),
            down_dq_params: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            post_ffn_norm_w: A.Buffer((hidden_dim_pw,), "float32x64", scope=A.DDR),
            post_ffn_norm_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
        ):  # noqa: F821
            sdpa_weights_q_zp = A.alloc_constant(
                np.array([0] * 64).reshape((1, 1, 1, 1, 64)), "float32x64", scope=A.DDR
            )
            sdpa_weights_q_qmin = A.alloc_constant(
                np.array([-128] * 64).reshape((1, 1, 1, 1, 64)), "float32x64", scope=A.DDR
            )
            sdpa_weights_q_qmax = A.alloc_constant(
                np.array([127] * 64).reshape((1, 1, 1, 1, 64)), "float32x64", scope=A.DDR
            )
            sdpa_query_q_zp = A.alloc_constant(
                np.array([0] * 64).reshape((1, 1, 1, 1, 64)), "float32x64", scope=A.DDR
            )
            sdpa_value_q_zp = A.alloc_constant(
                np.array([0] * 64).reshape((1, 1, 1, 1, 64)), "float32x64", scope=A.DDR
            )
            gate_zero = A.alloc_constant(
                np.zeros((rows, q_out_dim_pw, 64)), "float32x64", scope=A.DDR
            )

            qkv_q = _attn_input_norm(
                bands,
                rows_view(hidden_states, rows, hidden_dim_pw),
                rms1_consts,
                q_proj_qparams,
                norm_dims,
            )
            # The head gate reads the same normed int8 input as q/k/v (one SmoothQuant group).
            q_heads, k_heads, v_heads, gate = _head_and_gate_projections(
                qkv_q,
                qkvg_proj_w,
                qkvg_splits,
                [q_proj_dq, k_proj_dq, v_proj_dq, head_gate_dq],
                qkv_reshapes,
                cores,
                phase,
                bands,
                pin_outputs=pin_qkv,
            )
            q_attn, k_out, v_out = _attn_head_prep(
                head_cores,
                q_heads,
                k_heads,
                v_heads,
                ((q_norm_consts, q_norm_w), (k_norm_consts, k_norm_w)),
                ((q_rope_sin, q_rope_cos), (k_rope_sin, k_rope_cos)),
                (q_attn_qparams, k_cache_qparams, v_qparams),
                (k_cache, v_cache, seq_pos),
                head_dim,
            )
            attn_out = axol.core.scaled_dot_product_attention(
                q_attn,
                k_out,
                v_out,
                sdpa_scores_dq_scale,
                sdpa_exp_lut,
                sdpa_inv_lut,
                sdpa_weights_q_scale,
                sdpa_weights_q_zp,
                sdpa_weights_q_qmin,
                sdpa_weights_q_qmax,
                sdpa_output_dq_scale,
                sdpa_query_q_zp,
                sdpa_value_q_zp,
                attn_mask,
                enable_gqa=True,
                use_newton_raphson=False,
                scale=1.0 / (head_dim**0.5),
                neg_exp_method=ChainedLUTMethod.ADDITIVE,
                inv_method=ChainedLUTMethod.ADDITIVE,
                **sdpa_cores_kw,
            )
            layer_out = _attn_out(
                bands,
                phase,
                attn_out,
                gate,
                (qkvg_proj_w, qkvg_splits, head_gate_dq),
                (gate_zero, gate_sig_lut, one),
                (o_qparams, o_proj_w, o_proj_dq),
                (post_op_norm_consts, post_op_norm_w),
                rows_view(residual_in, rows, hidden_dim_pw),
                (
                    hidden_dim,
                    cores,
                    norm_dims,
                    gate_proj_qparams,
                    rms2_consts,
                    silu_lut,
                    gate_up_proj_w,
                    mlp_dq_params,
                    down_proj_w,
                    down_dq_params,
                    post_ffn_norm_consts,
                    post_ffn_norm_w,
                ),
            )
            A.output(batch_view(layer_out, batch, seq_len, hidden_dim_pw))

    return Lfm3AttentionLayer


def make_conv_layer_kernel_multicore(
    config: "LFM3Config",
    ctx_len: int,
    phase: str,
    chunk_len: int | None = None,
    cores: int = 1,
    batch_size: int = 1,
):
    """An LFM3 conv layer: LFM2's short-conv mixer plus the two sandwich norms.

    batch_size > 1 processes that many sequences per call, as LFM2's conv layer does:
    hidden_states / residual_in and the K-1 conv window lead with the row axis, and the norms
    and matmuls see batch_size*seq_len rows. state_scale and valid_len stay one value per call.
    Only the batched graph takes pad_mask: a left-padded lockstep row's pad slots are zeroed
    before the conv reads them (see Lfm2OptimizedImplementation._pad_inputs); a batch-1 graph
    keeps exactly its unbatched parameters.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.common import BufferInfo

    from ...ops.causal_conv1d import causal_conv1d
    from ...ops.fused_gate_up_swiglu import fused_gate_up_swiglu
    from ...ops.quantized_matmul_activation import quantized_matmul_activation
    from ..multicore_layer import hidden_norm_quant

    hidden_dim = config.hidden_size
    intermediate_dim = config.mlp_intermediate_size
    k = config.conv_L_cache
    hidden_dim_pw = hidden_dim // 64
    intermediate_dim_pw = intermediate_dim // 64
    seq_len = 1 if phase == "decode" else (chunk_len or ctx_len)
    batch, rows, _ = _batch_dims(batch_size, seq_len)
    norm_dims = _hidden_norm_dims(hidden_dim, rows)
    bcx_group_cores = tuple(range(3)) if int(cores or 1) >= 3 else None
    # A decode step's conv splits its channel blocks over the cores (one DWPU band each).
    conv_cores_kw = {"cores": cores} if phase == "decode" and int(cores or 1) > 1 else {}

    def _conv_body(
        hidden_states,
        rms1_consts,
        in_proj_qparams,
        b_proj_w,
        b_proj_dq,
        c_proj_w,
        c_proj_dq,
        x_proj_w,
        x_proj_dq,
        conv_qs,
        conv_weight,
        conv_state,
        conv_ds,
        state_scale,
        valid_len,
        out_proj_qs,
        out_proj_qz,
        out_proj_w,
        out_proj_dq,
        post_op_norm_w,
        post_op_norm_consts,
        residual_in,
        rms2_consts,
        gate_proj_qparams,
        silu_lut,
        gate_up_proj_w,
        mlp_dq_params,
        down_proj_w,
        down_dq_params,
        post_ffn_norm_w,
        post_ffn_norm_consts,
        pad_mask=None,
    ):
        """The layer, traced from either signature below; returns its output.

        Each ``main`` declares the output itself: ``A.output`` registers only from the parsed
        body (see the LFM2 conv layer).
        """
        # One RowBands per trace: each main below traces this body, and the bands keep state.
        # The bands split the batch-folded rows, so a batched prefill splits too.
        bands = RowBands(cores if phase == "prefill" else None, rows)
        if bands:
            iq = _input_norm_quant_banded(
                bands,
                rows_view(hidden_states, rows, hidden_dim_pw),
                rms1_consts,
                in_proj_qparams,
                norm_dims,
                CONV_NORM_FOLD,
            )
        else:
            iq = hidden_norm_quant(
                rows_view(hidden_states, rows, hidden_dim_pw),
                rms1_consts,
                in_proj_qparams,
                norm_dims,
                CONV_NORM_FOLD,
            )
        b_gate, c_gate, x_in = _stream_projections(
            iq,
            [b_proj_w, c_proj_w, x_proj_w],
            [b_proj_dq, c_proj_dq, x_proj_dq],
            bcx_group_cores,
            # The bands read c_gate after the group: pin the outputs, or c_gate shares L2 with
            # the group's staged weights.
            pin_outputs=bool(bands),
        )
        # Prefill gates the whole (rows, hidden) activation with core ops, which tile it through
        # L1. As atomic ops the compiler stages each operand whole into L1 instead: a 4-core
        # prefill at chunk 1024 needs 18 MiB of 4, and LFM3-VL's 512-row width 9 MiB. A decode
        # step's few rows fit, so it keeps the atomic ops (no per-tile staging).
        gate_ops = axol.atomic if phase == "decode" else axol.core
        bx = gate_ops.mul(b_gate, x_in)
        if pad_mask is not None:
            # Zero a left-padded row's pad slots before the conv reads them, so its window
            # holds the zeros a fresh sequence's halo holds; no mask covers the conv otherwise.
            bx = axol.core.mul(bx, rows_view(pad_mask, rows, 1))
        bxq = gate_ops.mul(bx, conv_qs)
        bx_q = gate_ops.dpu_cast(bxq, output=BufferInfo(dtype="int8x64"))
        # The conv walks each row's own timesteps against its own window: (batch, seq, C).
        conv_raw = causal_conv1d(
            batch_view(bx_q, batch, seq_len, hidden_dim_pw),
            conv_weight,
            conv_state,
            state_scale=state_scale,
            valid_len=valid_len,
            **conv_cores_kw,
        )
        if bands:
            residual, gu_q = _conv_mixer_banded(
                bands,
                rows_view(conv_raw, rows, hidden_dim_pw),
                c_gate,
                conv_ds,
                (out_proj_qs, out_proj_qz, out_proj_w, out_proj_dq),
                (post_op_norm_consts, post_op_norm_w),
                rows_view(residual_in, rows, hidden_dim_pw),
                hidden_dim,
                (rms2_consts, gate_proj_qparams, norm_dims),
                done=(iq,),
            )
            layer_out = _mlp_tail_banded(
                bands,
                residual,
                gu_q,
                hidden_dim,
                gate_up_proj_w,
                mlp_dq_params,
                silu_lut,
                (down_proj_w, down_dq_params),
                (post_ffn_norm_consts, post_ffn_norm_w),
            )
            return batch_view(layer_out, batch, seq_len, hidden_dim_pw)
        conv_out = rows_view(axol.core.mul(conv_raw, conv_ds), rows, hidden_dim_pw)
        y = axol.core.mul(c_gate, conv_out)
        o0 = axol.core.mul(y, out_proj_qs)
        o1 = axol.core.add(o0, out_proj_qz)
        oq = axol.core.dpu_cast(o1, output=BufferInfo(dtype="int8x64"))
        o6 = _mixer_out_proj(oq, out_proj_w, out_proj_dq, phase, cores)
        o6n = post_norm(o6, post_op_norm_consts, post_op_norm_w, hidden_dim)
        residual = axol.core.add(rows_view(residual_in, rows, hidden_dim_pw), o6n)
        layer_out = _swiglu_mlp_tail(
            axol,
            BufferInfo,
            fused_gate_up_swiglu,
            quantized_matmul_activation,
            residual,
            None,
            None,
            None,
            hidden_dim,
            None,
            None,
            gate_up_proj_w,
            mlp_dq_params,
            silu_lut,
            down_proj_w,
            down_dq_params,
            cores=cores,
            gate_proj_qparams=gate_proj_qparams,
            rms2_consts=rms2_consts,
            norm_dims=norm_dims,
            post_ffn_norm_consts=post_ffn_norm_consts,
            post_ffn_norm_w=post_ffn_norm_w,
        )
        return batch_view(layer_out, batch, seq_len, hidden_dim_pw)

    @A.ir_module
    class Lfm3ConvLayer:
        @A.prim_func
        def main(
            hidden_states: A.Buffer((batch, seq_len, hidden_dim_pw), "float32x64", scope=A.DDR),
            rms1_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            in_proj_qparams: A.Buffer((2 * hidden_dim_pw,), "float32x64", scope=A.DDR),
            b_proj_w: A.Buffer((hidden_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            b_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            c_proj_w: A.Buffer((hidden_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            c_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            x_proj_w: A.Buffer((hidden_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            x_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            conv_qs: A.Buffer((1, 1, hidden_dim_pw), "float32x64", scope=A.DDR),
            conv_weight: A.Buffer((hidden_dim_pw, k, 1, 1), "int8x64", scope=A.DDR),
            conv_state: A.Buffer((batch, k - 1, hidden_dim_pw), "int8x64", scope=A.DDR),
            conv_ds: A.Buffer((1, 1, hidden_dim_pw), "float32x64", scope=A.DDR),
            state_scale: A.Buffer((1, 1, 1), "float32x64", scope=A.DDR),
            valid_len: A.Buffer((1,), "uint64x64", scope=A.DDR),
            out_proj_qs: A.Buffer((1, 1, hidden_dim_pw), "float32x64", scope=A.DDR),
            out_proj_qz: A.Buffer((1, 1, hidden_dim_pw), "float32x64", scope=A.DDR),
            out_proj_w: A.Buffer((hidden_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            out_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            post_op_norm_w: A.Buffer((hidden_dim_pw,), "float32x64", scope=A.DDR),
            post_op_norm_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            residual_in: A.Buffer((batch, seq_len, hidden_dim_pw), "float32x64", scope=A.DDR),
            rms2_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            gate_proj_qparams: A.Buffer((2 * hidden_dim_pw,), "float32x64", scope=A.DDR),
            silu_lut: A.Buffer((2,), "float32x64", scope=A.DDR),
            gate_up_proj_w: A.Buffer(
                (2 * intermediate_dim_pw, hidden_dim), "int8x64", scope=A.DDR
            ),
            mlp_dq_params: A.Buffer((1, 1, 6 * intermediate_dim_pw), "float32x64", scope=A.DDR),
            down_proj_w: A.Buffer((hidden_dim_pw, intermediate_dim), "int8x64", scope=A.DDR),
            down_dq_params: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            post_ffn_norm_w: A.Buffer((hidden_dim_pw,), "float32x64", scope=A.DDR),
            post_ffn_norm_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
        ):  # noqa: F821
            A.output(
                _conv_body(
                    hidden_states=hidden_states,
                    rms1_consts=rms1_consts,
                    in_proj_qparams=in_proj_qparams,
                    b_proj_w=b_proj_w,
                    b_proj_dq=b_proj_dq,
                    c_proj_w=c_proj_w,
                    c_proj_dq=c_proj_dq,
                    x_proj_w=x_proj_w,
                    x_proj_dq=x_proj_dq,
                    conv_qs=conv_qs,
                    conv_weight=conv_weight,
                    conv_state=conv_state,
                    conv_ds=conv_ds,
                    state_scale=state_scale,
                    valid_len=valid_len,
                    out_proj_qs=out_proj_qs,
                    out_proj_qz=out_proj_qz,
                    out_proj_w=out_proj_w,
                    out_proj_dq=out_proj_dq,
                    post_op_norm_w=post_op_norm_w,
                    post_op_norm_consts=post_op_norm_consts,
                    residual_in=residual_in,
                    rms2_consts=rms2_consts,
                    gate_proj_qparams=gate_proj_qparams,
                    silu_lut=silu_lut,
                    gate_up_proj_w=gate_up_proj_w,
                    mlp_dq_params=mlp_dq_params,
                    down_proj_w=down_proj_w,
                    down_dq_params=down_dq_params,
                    post_ffn_norm_w=post_ffn_norm_w,
                    post_ffn_norm_consts=post_ffn_norm_consts,
                )
            )

    @A.ir_module
    class Lfm3BatchedConvLayer:
        @A.prim_func
        def main(
            hidden_states: A.Buffer((batch, seq_len, hidden_dim_pw), "float32x64", scope=A.DDR),
            rms1_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            in_proj_qparams: A.Buffer((2 * hidden_dim_pw,), "float32x64", scope=A.DDR),
            b_proj_w: A.Buffer((hidden_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            b_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            c_proj_w: A.Buffer((hidden_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            c_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            x_proj_w: A.Buffer((hidden_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            x_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            conv_qs: A.Buffer((1, 1, hidden_dim_pw), "float32x64", scope=A.DDR),
            conv_weight: A.Buffer((hidden_dim_pw, k, 1, 1), "int8x64", scope=A.DDR),
            conv_state: A.Buffer((batch, k - 1, hidden_dim_pw), "int8x64", scope=A.DDR),
            conv_ds: A.Buffer((1, 1, hidden_dim_pw), "float32x64", scope=A.DDR),
            state_scale: A.Buffer((1, 1, 1), "float32x64", scope=A.DDR),
            valid_len: A.Buffer((1,), "uint64x64", scope=A.DDR),
            out_proj_qs: A.Buffer((1, 1, hidden_dim_pw), "float32x64", scope=A.DDR),
            out_proj_qz: A.Buffer((1, 1, hidden_dim_pw), "float32x64", scope=A.DDR),
            out_proj_w: A.Buffer((hidden_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            out_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            post_op_norm_w: A.Buffer((hidden_dim_pw,), "float32x64", scope=A.DDR),
            post_op_norm_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            residual_in: A.Buffer((batch, seq_len, hidden_dim_pw), "float32x64", scope=A.DDR),
            rms2_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            gate_proj_qparams: A.Buffer((2 * hidden_dim_pw,), "float32x64", scope=A.DDR),
            silu_lut: A.Buffer((2,), "float32x64", scope=A.DDR),
            gate_up_proj_w: A.Buffer(
                (2 * intermediate_dim_pw, hidden_dim), "int8x64", scope=A.DDR
            ),
            mlp_dq_params: A.Buffer((1, 1, 6 * intermediate_dim_pw), "float32x64", scope=A.DDR),
            down_proj_w: A.Buffer((hidden_dim_pw, intermediate_dim), "int8x64", scope=A.DDR),
            down_dq_params: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            post_ffn_norm_w: A.Buffer((hidden_dim_pw,), "float32x64", scope=A.DDR),
            post_ffn_norm_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            # 1.0 for a real token, 0.0 for a left-pad slot of a ragged lockstep batch (every
            # PWORD lane equal). Batched graphs only.
            pad_mask: A.Buffer((batch, seq_len, 1), "float32x64", scope=A.DDR),
        ):  # noqa: F821
            A.output(
                _conv_body(
                    hidden_states=hidden_states,
                    rms1_consts=rms1_consts,
                    in_proj_qparams=in_proj_qparams,
                    b_proj_w=b_proj_w,
                    b_proj_dq=b_proj_dq,
                    c_proj_w=c_proj_w,
                    c_proj_dq=c_proj_dq,
                    x_proj_w=x_proj_w,
                    x_proj_dq=x_proj_dq,
                    conv_qs=conv_qs,
                    conv_weight=conv_weight,
                    conv_state=conv_state,
                    conv_ds=conv_ds,
                    state_scale=state_scale,
                    valid_len=valid_len,
                    out_proj_qs=out_proj_qs,
                    out_proj_qz=out_proj_qz,
                    out_proj_w=out_proj_w,
                    out_proj_dq=out_proj_dq,
                    post_op_norm_w=post_op_norm_w,
                    post_op_norm_consts=post_op_norm_consts,
                    residual_in=residual_in,
                    rms2_consts=rms2_consts,
                    gate_proj_qparams=gate_proj_qparams,
                    silu_lut=silu_lut,
                    gate_up_proj_w=gate_up_proj_w,
                    mlp_dq_params=mlp_dq_params,
                    down_proj_w=down_proj_w,
                    down_dq_params=down_dq_params,
                    post_ffn_norm_w=post_ffn_norm_w,
                    post_ffn_norm_consts=post_ffn_norm_consts,
                    pad_mask=pad_mask,
                )
            )

    return Lfm3ConvLayer if batch == 1 else Lfm3BatchedConvLayer


# Buffer packing


def _put_post_norms(buffers, spec, bundle, layer):
    """Bind the two sandwich norms: D-major weight + [LUT rows, 1/D, eps] consts."""
    from ...layout import layer_subset, pack

    from ..multicore_layer import add_norm_consts

    norm = layer_subset(bundle.norm, layer)
    hidden = int(bundle.config["hidden_size"])
    for prefix, site in (
        ("post_op_norm", "post_operator_norm"),
        ("post_ffn_norm", "post_ffn_norm"),
    ):
        if f"{prefix}_w" in spec:
            buffers[f"{prefix}_w"] = pack(norm[site], spec[f"{prefix}_w"])
    add_norm_consts(
        buffers,
        spec,
        bundle,
        layer,
        {
            "post_op_norm_consts": ("post_operator_norm.inv_sqrt_range", hidden),
            "post_ffn_norm_consts": ("post_ffn_norm.inv_sqrt_range", hidden),
        },
    )


def _put_head_gate(buffers, spec, lin, head_dim):
    """Bind the head gate as the row-repeated projection plus its sigmoid LUT."""
    import torch

    from ...layout import pack
    from ..qwen3_5.deltanet_impl import _SIG_RANGE, _chained_lut, _sigmoid

    gate, q = lin["head_gate"], lin["q_proj"]
    # The kernel quantizes the gate's input with q_proj's qparams; one SmoothQuant group
    # makes the two identical, and a mismatch would silently mis-scale every gate.
    for field in ("qs", "qz"):
        if not torch.allclose(gate[field], q[field]):
            raise ValueError(f"head_gate.{field} differs from q_proj.{field}: not one group")
    rep = {f: gate[f].repeat_interleave(head_dim, dim=0) for f in ("w", "dz", "ds")}
    if "head_gate_w" in spec:
        buffers["head_gate_w"] = _nk(rep["w"])
    if "head_gate_dq" in spec:
        buffers["head_gate_dq"] = _dq_table(rep)
    if "gate_sig_lut" in spec:
        n_luts = spec["gate_sig_lut"][0][0]
        buffers["gate_sig_lut"] = pack(
            torch.from_numpy(_chained_lut(_sigmoid, *_SIG_RANGE, n_luts)), spec["gate_sig_lut"]
        )
    if "one" in spec:
        buffers["one"] = pack(torch.tensor(1.0), spec["one"])


#: The projections the attention kernel reads as one N-stacked weight, in stacking order.
QKVG_WEIGHTS = ("q_proj_w", "k_proj_w", "v_proj_w", "head_gate_w")


def attention_layer_buffers(bundle, spec, layer):
    """LFM2's attention packing plus the head gate and the sandwich norms.

    q, k, v and the head gate are packed as LFM2 packs them, then stacked on N into
    ``qkvg_proj_w`` (NK blocks concatenate on their leading axis).
    """
    import torch

    from ...layout import layer_linears

    stacked = "qkvg_proj_w" in spec
    parts_spec = {**spec, **dict.fromkeys(QKVG_WEIGHTS)} if stacked else spec
    buffers = lfm2_attention_layer_buffers(bundle, parts_spec, layer)
    lin = layer_linears(bundle.linear, layer)
    _put_head_gate(buffers, parts_spec, lin, int(bundle.host_scalars["head_dim"]))
    if stacked:
        buffers["qkvg_proj_w"] = torch.cat([buffers.pop(n) for n in QKVG_WEIGHTS], dim=0)
    _put_post_norms(buffers, spec, bundle, layer)
    return buffers


def conv_layer_buffers(bundle, spec, layer):
    """LFM2's conv packing plus the sandwich norms."""
    buffers = lfm2_conv_layer_buffers(bundle, spec, layer)
    _put_post_norms(buffers, spec, bundle, layer)
    return buffers


class Lfm3OptimizedImplementation(Lfm2OptimizedImplementation):
    """Optimized hybrid Metis implementation of LFM3: host embed -> per-layer conv /
    full_attention / sliding_attention device kernels -> host lm_head."""

    name = "lfm3-metis-opt"
    architecture = "lfm3"

    #: Both builders take a batch_size, as LFM2's do: a uniform build drives them in lockstep
    #: (ragged prompts left-padded, the pad masked out of the conv and out of both attention
    #: masks), a split build decodes every row at its own position (decode_rows_inputs, with
    #: each row's own band mask; SplitBatchDriver).
    supports_batching = True
    #: seq_pos carries one write index per row in both phases, so a padded row's KV is written
    #: lane-aligned with its batch-1 run and computes what it computes alone.
    kv_write_per_row = True

    shared_inputs = Lfm2OptimizedImplementation.shared_inputs | frozenset(
        SWA_INPUT_ALIASES.values()
    )

    #: conv_L_cache is 7 for LFM3, so a padded chunk must hold its K-1 = 6 window rows.
    min_padded_remainder = 6

    #: Measured at context 2048 on 4 Metis cores: a prefill call of 64 rows takes 110 ms, 256
    #: rows 196 ms, 1024 rows 623 ms, so about 77 ms plus 0.53 ms a row; a replayed prompt token
    #: (one decode step) about 80 ms. In rows of 0.53 ms, for `plan_prefill_width`:
    prefill_call_overhead_rows = 144
    decode_step_rows = 150

    def layer_kernels(self, model_config):
        if model_config.conv_L_cache - 1 != self.min_padded_remainder:
            raise ValueError(
                f"a padded chunk must hold conv_L_cache - 1 = {model_config.conv_L_cache - 1} "
                f"window rows, the kernels hold {self.min_padded_remainder}"
            )
        attn = dict(
            build=make_attention_layer_kernel_multicore,
            layer_buffers=attention_layer_buffers,
            phases=("prefill", "decode"),
            shared_inputs=DecoderLayerImplementation.shared_inputs,
            state=frozenset({"k_out", "v_out"}),
            enable_buffer_promotion=True,
            enable_datapath_fusion=False,
        )
        return {
            "full_attention": LayerKernel("full_attention", **attn),
            "sliding_attention": LayerKernel(
                "sliding_attention", **attn, input_aliases=SWA_INPUT_ALIASES
            ),
            "conv": LayerKernel(
                "conv",
                build=make_conv_layer_kernel_multicore,
                layer_buffers=conv_layer_buffers,
                phases=("prefill", "decode"),
                # pad_mask: a ragged lockstep batch zeroes its left pad before the short conv.
                shared_inputs=frozenset({"state_scale", "valid_len", "pad_mask"}),
                state=frozenset({"conv_state"}),
                # LFM2's conv kind opts out for an AnnotatePromotion assertion; this one builds
                enable_buffer_promotion=True,
                enable_datapath_fusion=True,
            ),
        }

    def layer_kinds(self, model_config):
        return [model_config.layer_type(i) for i in range(model_config.num_hidden_layers)]

    def _rope_inputs(self, positions, host_params):
        head_dim = int(host_params["head_dim"])
        full = make_rope_cos_sin(
            positions,
            head_dim,
            float(host_params["rope_theta"]),
            float(host_params["partial_rotary_factor"]),
        )
        swa = make_rope_cos_sin(positions, head_dim, float(host_params["swa_rope_theta"]))
        out = {}
        for prefix, (cos, sin) in (("", full), ("swa_", swa)):
            for side in ("q", "k"):
                out[f"{prefix}{side}_rope_cos"] = cos
                out[f"{prefix}{side}_rope_sin"] = sin
        return out

    def _mask_inputs(self, query_slots, layout, host_params, context_len):
        window = int(host_params["sliding_window"])
        return {
            "attn_mask": self.causal_mask(query_slots, layout, host_params, context_len),
            "swa_attn_mask": self.causal_mask(
                query_slots, layout, host_params, context_len, window=window
            ),
        }

    def _rows_mask_inputs(self, positions, host_params, context_len):
        # One decode query per row at its own slot, no left pad: row b's causal mask and band
        # are what a batch of one at positions[b] gets.
        alone = BatchLayout.from_prompts([[0]], 1)
        rows = [
            self._mask_inputs(np.array([p]), alone, host_params, context_len)
            for p in np.asarray(positions).reshape(-1)
        ]
        return {name: np.concatenate([r[name] for r in rows]) for name in rows[0]}


register_implementation(Lfm3OptimizedImplementation())
