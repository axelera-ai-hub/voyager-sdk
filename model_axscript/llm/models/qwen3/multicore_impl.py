# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Qwen3 Metis multicore implementation (registered as qwen3-metis-multicore).

The optimized, multicore-capable Qwen3 decoder layer. The host-side contract, the
fused norm/quantize helpers, and the buffer-size resolution are shared via
``models.multicore_layer``; this file supplies the Qwen3 kernel op sequence (Qwen3 has
per-head q/k RMSNorm) and buffer packer. Standard RoPE (the backbone default).

cores>1 decode on Europa runs one fused region per core: attention glue, KV write, band
SDPA, o_proj, MLP and the next layer's norm+qkv (ops/attn_block.py),
``default_layers_per_kernel`` layers per kernel (stacked_kernel.py). Prefill on Europa
row-shards the glue over the cores. Omega and single-core builds run the segment-per-op
body.
"""

# flake8: noqa: F821  -- A.Buffer dtype-string annotations look like F821 names

from types import SimpleNamespace
from typing import TYPE_CHECKING

from ...implementation import register_implementation
from ..batching_helpers import batch_view, rows_view, swap_rows_axes
from ..multicore_layer import (
    PWORD,
    HIDDEN_NORM_FOLDS,
    INPUT_NORM_FOLD,
    POST_ATTN_NORM_FOLD,
    ModelSpec,
    MulticoreDecoderImplementation,
    add_norm_consts,
    check_norm_folds,
    ddr1_split_shards,
    ddr1_unsharded_spec,
    hidden_norm_quant,
    interleave_qparams,
    layer_dims,
    quantize_activation,
    upper_shard_scope,
)
from . import axq_mlp
from .optimized_impl import optimized_decode_layer_buffers
from .stacked_kernel import (
    SDPA_LUT_ROWS,
    default_layers_per_kernel,
    grouped_module,
    layer_params,
    shared_params,
)

if TYPE_CHECKING:
    from axelera.compiler.alto.compiler.config import HardwareGeneration

    from .qwen3 import Qwen3Config

QWEN3_SPEC = ModelSpec(has_qk_norm=True, has_lm_head=False)


def _qkv_band_spans_three(num_q_heads: int, num_kv_heads: int, cores: int) -> bool:
    """Whether a core's equal share of q||k||v holds q, ALL of k and v (head units):
    ``FusedQkvPlan`` emits a band over at most two projections, so such a geometry (32 q /
    8 kv heads on 2 cores) keeps the segment-per-op body."""
    total = num_q_heads + 2 * num_kv_heads
    if total % cores:
        return False
    band = total // cores
    q_end, k_end = num_q_heads, num_q_heads + num_kv_heads
    return any(c * band < q_end and k_end < (c + 1) * band for c in range(cores))


def make_qwen3_layer_kernel(
    config: "Qwen3Config",
    ctx_len: int,
    phase: str,
    chunk_len: int | None = None,
    cores: int = 1,
    layers_per_kernel: int | None = None,
    generation: "HardwareGeneration | None" = None,
    batch_size: int = 1,
    spec: ModelSpec = QWEN3_SPEC,
    input_names: dict | None = None,
    kv_span: int | None = None,
    two_plane_softmax: bool = False,
    per_token_down_proj: bool = False,
):
    """Build the QwenLayerFunctional IRModule of one or more Qwen3 decoder layers.

    ctx_len sizes the KV cache; phase is "decode" (seq_len 1) or "prefill"
    (seq_len = chunk_len or ctx_len). Chunked prefill builds the query side for
    chunk_len positions while the KV cache stays full ctx_len; the host threads the
    cache via seq_pos. cores>1 distributes SDPA heads + MLP matmuls across AI cores.

    kv_span is used for context length bucketing when one can execute a prefill or decode
    step on a sequence that is known to be shorter than the full context length that was
    allocated for. It should be a length shorter than `ctx_len`, which will result in
    speedups. When unspecified, defaults to the full `ctx_len`.

    layers_per_kernel (decode only) stacks that many consecutive layers into the kernel
    (see stacked_kernel.grouped_module); the default is ``default_layers_per_kernel`` for
    the fused multicore schedule and for batched multicore Europa decode, and 1 otherwise.

    batch_size>1 processes that many sequences per call: the per-sequence IO
    (hidden_states / residual_in, rope_trig, attn_mask) and the KV cache carry a
    batch axis, while the norms and the projection / MLP matmuls see batch_size*seq_len
    rows (see layer_dims) so their weights stream once per call rather than once per
    sequence. The fused decode schedule (``_fused_decode``) takes batch_size>1 in that
    rows layout.

    FIXME: the row-sharded Europa prefill glue (``_prefill_glue``) only supports batch=1;
    batched prefill takes the single-core glue ops.

    two_plane_softmax (Omega only) runs the core SDPA in its two_plane_weights mode: the
    softmax weights as two int8 planes, each multiplied by V in its own accumulation. The
    packed weights scale must be 127 (export_sdpa_quant_params writes it so).

    per_token_down_proj (Omega only) quantizes the down_proj input per row (token) instead of
    with the static scale: the gate/up SwiGLU writes its product in float16, llm.row_scale
    and llm.row_quantize take each row's absmax over the whole intermediate dim and quantize
    by it, and the down_proj output is multiplied by that row's scale.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.common import BufferInfo
    from axelera.compiler.alto.axol.utils.lut_chain import ChainedLUTMethod
    from axelera.compiler.alto.compiler.config import HardwareGeneration, get_alto_config
    import numpy as np
    from tvm import tir

    from ...ops.add3 import add3
    from ...ops.attn_block import MlpOperands, fused_attn_oproj_multicore, gate_up_output_info
    from ...ops.call_liveness import update_kv_cache as update_kv_cache_live
    from ...ops.fused_gate_up_swiglu import fused_gate_up_swiglu
    from ...ops.quantize import quantize
    from ...ops.row_quantize import quantize_rows, scale_rows
    from ...ops.quantized_matmul_activation import (
        FusedQkvPlan,
        bs,
        caller_buffer,
        quantized_matmul_activation_multicore,
        quantized_matmul_activation_multicore_fused,
        slice_n,
    )
    from ...ops.rms_norm_dpu_reduce import rms_norm_dpu_reduce
    from ...ops.sdpa_band import PACKED_MAX_BLOCKS, packed_rows

    d = layer_dims(
        config,
        head_dim_pw=max(2, config.head_dim // PWORD),
        logical_head_dim=config.head_dim,
        ctx_len=ctx_len,
        phase=phase,
        chunk_len=chunk_len,
        spec=spec,
        batch_size=batch_size,
        kv_span=kv_span,
    )
    seq_len, hidden_dim_pw = d.seq_len, d.hidden_dim_pw
    batch, rows = d.batch_size, d.rows
    head_dim, head_dim_pw = d.padded_head_dim, d.head_dim_pw
    scale = 1.0 / d.logical_head_dim**0.5
    num_q_heads, num_kv_heads, context_len = d.num_q_heads, d.num_kv_heads, d.context_len
    kv_span = int(d.kv_span)
    q_out_dim_pw, kv_out_dim_pw = d.q_out_dim_pw, d.kv_out_dim_pw
    generation = generation or get_alto_config().generation
    # Omega has one DDR region, so the upper shards fall back into it (see upper_shard_scope).
    _ddr1 = upper_shard_scope(generation)
    _multicore = cores > 1
    _europa = generation == HardwareGeneration.EUROPA
    if two_plane_softmax and _europa:
        raise ValueError("two_plane_softmax runs on Omega only")
    if per_token_down_proj and (_europa or spec.axq_mlp):
        raise ValueError("per_token_down_proj runs on Omega with the dense MLP only")
    _sandwich = spec.sandwich_norms
    assert spec.axq_mlp or not _sandwich, "sandwich norms run with the AxQ MLP only"
    # The N-tile / head sharding of the ops that take one; the projections take ``cores``
    # outright (a one-core shard is the plain op).
    _cores_kw = {"cores": cores} if _multicore else {}
    # Every core owns exactly one KV group: the attention region's channel discipline
    # (ops/attn_block.py) holds for a one-head band, and a second head's copies retire the
    # o_proj parts' tokens ahead of its own K/V. Its fused q||k||v band may straddle at most
    # two projections. Omega and other core counts keep the segment-per-op body.
    _fused_decode = (
        not spec.axq_mlp
        and _multicore
        and phase == "decode"
        and _europa
        and d.use_dpu_hidden_norm
        and num_kv_heads == cores
        and num_q_heads % num_kv_heads == 0
        and not _qkv_band_spans_three(num_q_heads, num_kv_heads, cores)
    )
    # Prefetch tile i+1's weights under tile i's datapath. Decode only: at tiled M the
    # per-M-tile A reload contends for the token line the prefetch holds open.
    _pipeline_weights = phase == "decode"
    # N-shard q/k/v and o into a unified output. At M > 1 the band write is one DMA
    # descriptor per row, which Omega pays for (so it shards at decode only) but Europa's 2D
    # DMA takes in one transfer.
    _proj_cores = cores if _multicore and (phase == "decode" or _europa) else 1
    _qkv_splits = (q_out_dim_pw, kv_out_dim_pw, kv_out_dim_pw)
    # Europa prefill glue (hidden norms, head chains, transposes, v quant, residual adds)
    # row-sharded over the cores; Omega keeps the single-core ops (its per-row DMA
    # descriptors would eat the gain).
    # FIXME: not yet extended to batch>1
    _prefill_glue = (
        _multicore and _europa and phase == "prefill" and seq_len % cores == 0 and batch == 1
    )
    _core_ids = tuple(range(cores))
    _band = seq_len // cores

    def _qkv_args(p):
        """The qkv projection's operands: q||k||v stacked on N, so sharding the concatenated
        N gives every core one weight stream, one dequant copy and one IMC program."""
        return {
            "matrix_b": p.qkv_proj_w,
            "dequant_params": (p.q_proj_dq, p.k_proj_dq, p.v_proj_dq),
            "cores": _proj_cores,
            "splits": _qkv_splits,
            "matrix_b1": p.qkv_proj_w1,
            "pipeline_weights": _pipeline_weights,
        }

    def _project_qkv(activation, p, prologue=None):
        """(q5, k5, v5) from the normed activation, as ONE N-concatenated matmul; at cores=1
        three unsharded matmuls over N-slices of the same weight."""
        # pinned: region-written.
        outputs = (
            tuple(_region_output((1, seq_len, n), "float16x64") for n in _qkv_splits)
            if _prefill_glue
            else (BufferInfo(dtype="float16x64"),) * 3
        )
        return quantized_matmul_activation_multicore_fused(
            activation, outputs=outputs, prologue=prologue, **_qkv_args(p)
        )

    def _sharded_proj_output():
        """The output of a sharded projection whose consumer is the sharded residual add:
        region-written and region-read, so pinned."""
        if _prefill_glue:
            return _region_output((1, seq_len, hidden_dim_pw), "float32x64")
        return BufferInfo(dtype="float32x64")

    def _final_residual(residual, x):
        """A residual add: row-sharded over the cores at prefill, one op otherwise.

        ``x`` (an o_proj/down_proj output) is in the rows layout; ``residual`` keeps the
        (batch, seq, hidden) IO shape, so the non-sharded arm views ``x`` back out of rows.
        """
        if not _prefill_glue:
            return axol.core.add(residual, batch_view(x, batch, seq_len, hidden_dim_pw))
        out = _region_output((1, seq_len, hidden_dim_pw), "float32x64")
        ob = tir.BufferSlice(out)
        _row_sharded(
            lambda lo, hi: axol.core.add(
                slice_n(residual, 1, lo, hi),
                slice_n(x, 1, lo, hi),
                output=slice_n(ob, 1, lo, hi),
            )
        )
        return out

    def _row_sharded(body):
        """Run ``body(lo, hi)`` on every core's band of positions, between one barrier pair."""
        for idx, core in enumerate(_core_ids):
            with A.AICore(core=core):
                A.barrier(*_core_ids)
                body(idx * _band, (idx + 1) * _band)
                A.barrier(*_core_ids)

    def _shape_only(shape, dtype):
        """A buffer that carries a shape for an op's inference and is never touched."""
        return tir.decl_buffer(shape, dtype, name="shape_only", scope=A.DDR)

    def _post_norm(x, consts, affine, output, **kw):
        """A sandwich norm into ``output``, fp32, its weight an affine epilogue."""
        kw |= dict(normalized_shape=(d.hidden_dim,), invsqrt_method="additive")
        rms_norm_dpu_reduce(
            x, consts, quant_params=affine, affine_output=True, output=output, **kw
        )
        return output

    def _post_norm_rows(x, consts, affine):
        """_post_norm over the rows layout, row-sharded at prefill; releases ``x``."""
        if not _prefill_glue:
            out = A.alloc_buffer((1, rows, hidden_dim_pw), "float32x64", scope=A.DDR)
            _post_norm(x, consts, affine, out)
        else:
            out = _region_output((1, seq_len, hidden_dim_pw), "float32x64")
            ob = tir.BufferSlice(out)
            _row_sharded(
                lambda lo, hi: _post_norm(
                    slice_n(x, 1, lo, hi), consts, affine, slice_n(ob, 1, lo, hi), force_tiled=True
                )
            )
        _release(x)
        return out

    def _norm_quant_l1(x, consts, qparams, fold):
        """The hidden norm+quant into an L1 buffer of the core whose region this runs in."""
        out = A.alloc_buffer((1, rows, hidden_dim_pw), "int8x64", scope=A.L1)
        hidden_norm_quant(rows_view(x, rows, hidden_dim_pw), consts, qparams, d, fold, output=out)
        return out

    # A buffer written and read only inside core regions is pinned so the memory analyzer
    # sees its live range: one PWORD written at root scope on allocation and read again at
    # root scope right after its last consumer (`_release`).
    _pinned: dict = {}

    def _region_output(shape, dtype, marker_src=None):
        """``marker_src``: a same-dtype buffer whose first PWORD is copied in as the pin
        write (one DMA) instead of the datapath fill."""
        out = A.alloc_buffer(shape, dtype, scope=A.DDR)
        first = tir.BufferSlice(tir.BufferLoad(out, [0] * (len(shape) - 1) + [tir.Ramp(0, 1, 1)]))
        if marker_src is None:
            axol.atomic.full((1,), 0, output=first)
        else:
            src = tir.BufferSlice(
                tir.BufferLoad(marker_src, [0] * (len(marker_src.shape) - 1) + [tir.Ramp(0, 1, 1)])
            )
            axol.atomic.copy(src, output=first)
        _pinned[id(out)] = first
        return out

    def _release(*bufs):
        """End the live range of pinned buffers (no-op for anything else)."""
        for buf in bufs:
            first = _pinned.pop(id(buf), None)
            if first is not None:
                axol.atomic.copy(first, scope=A.L1)

    def _pin_region_outputs():
        for first in list(_pinned.values()):
            axol.atomic.copy(first, scope=A.L1)
        _pinned.clear()

    def _hidden_norm_quant(x, consts, qparams, fold):
        """hidden_norm_quant, row-sharded at prefill (dpu_reduce path only).

        ``x`` is (batch, seq, hidden); the non-sharded arm folds batch into the rows layout
        the norm + matmuls consume (see rows_view)."""
        if not (_prefill_glue and d.use_dpu_hidden_norm):
            return hidden_norm_quant(rows_view(x, rows, hidden_dim_pw), consts, qparams, d, fold)
        out = _region_output((1, seq_len, hidden_dim_pw), "int8x64")
        ob = tir.BufferSlice(out)
        _row_sharded(
            lambda lo, hi: hidden_norm_quant(
                slice_n(x, 1, lo, hi),
                consts,
                qparams,
                d,
                fold,
                output=slice_n(ob, 1, lo, hi),
                force_tiled=True,
            )
        )
        return out

    def _heads_dma(x, heads, split):
        """(1, seq, heads*D) -> (1, heads, seq, D) (``split``) or back, at prefill: on each
        core's band, one 2D DMA per head between the two real buffers (slicing a reshape
        VIEW would drop the view's offset)."""
        shape3, shape4 = (1, seq_len, heads * head_dim_pw), (1, heads, seq_len, head_dim_pw)
        out = _region_output(shape4 if split else shape3, x.dtype)
        x3, x4 = (x, out) if split else (out, x)

        def body(lo, hi):
            rows = tir.Ramp(lo, 1, hi - lo)
            for h in range(heads):
                row_view = bs(x3, 0, rows, tir.Ramp(h * head_dim_pw, 1, head_dim_pw))
                head_view = bs(x4, 0, h, rows, tir.Ramp(0, 1, head_dim_pw))
                src, dst = (row_view, head_view) if split else (head_view, row_view)
                axol.atomic.copy(src, output=dst)

        _row_sharded(body)
        return out

    def _to_heads(x3, heads):
        """The (batch, heads, seq, D) view of a projection output.

        ``x3`` is a rows-layout projection output ((1, rows, heads*D)); the non-sharded arm
        (batch==1 whenever _prefill_glue) unflattens rows back into (batch, seq, ...) first.
        """
        if _prefill_glue:
            return _heads_dma(x3, heads, split=True)
        x4 = axol.atomic.reshape(x3, shape=(batch, seq_len, heads, head_dim_pw))
        return _swap_seq_heads(x4, (batch, heads, seq_len, head_dim_pw))

    def _from_heads(x4, heads):
        """(batch, heads, seq, D) -> (1, rows, heads*D) for the o projection (token-parallel
        rows layout: batch folded into rows, see rows_view)."""
        if _prefill_glue:
            return _heads_dma(x4, heads, split=False)
        x = _swap_seq_heads(x4, (batch, seq_len, heads, head_dim_pw))
        return axol.atomic.reshape(x, shape=(1, rows, heads * head_dim_pw))

    def _quant_heads_sharded(x, qparams, heads):
        """quantize_activation over (1, heads, seq, D), row-sharded: per core and head, one
        contiguous (band, D) slab in and out."""
        out = _region_output((1, heads, seq_len, head_dim_pw), "int8x64")
        qp1 = axol.atomic.reshape(qparams, shape=(2 * head_dim_pw,))
        x_buf = caller_buffer(x)
        d_all = tir.Ramp(0, 1, head_dim_pw)

        def body(lo, hi):
            rows = tir.Ramp(lo, 1, hi - lo)
            for h in range(heads):
                quantize(bs(x_buf, 0, h, rows, d_all), qp1, out=bs(out, 0, h, rows, d_all))

        _row_sharded(body)
        return out

    def _norm_rope_quant(x, consts, weight_buffer, quant_params, trig, heads):
        """RMSNorm -> RoPE -> quantize for one head path: one fused dpu_reduce datapath at
        decode, where every extra op costs a barrier-delimited segment; three ops at prefill,
        whose trig would overflow L1 in the fused form."""
        if seq_len == 1 and batch == 1:
            # FIXME: not yet extended to batch>1: a batched decode step goes through the
            # three ops below (the form the batched graphs were verified with).
            return rms_norm_dpu_reduce(
                x,
                consts,
                normalized_shape=(head_dim,),
                weight_buffer=weight_buffer,
                rope_trig=trig,
                quant_params=quant_params,
                invsqrt_method="additive",
                output=BufferInfo(dtype="int8x64"),
            )
        if _prefill_glue:
            # Per band the trig slice is small, so the fused datapath fits L1 here too.
            out = _region_output((1, heads, seq_len, head_dim_pw), "int8x64")
            ob = tir.BufferSlice(out)

            def body(lo, hi):
                rms_norm_dpu_reduce(
                    slice_n(x, 2, lo, hi),
                    consts,
                    normalized_shape=(head_dim,),
                    weight_buffer=weight_buffer,
                    rope_trig=slice_n(trig, 1, lo, hi),
                    quant_params=quant_params,
                    invsqrt_method="additive",
                    output=slice_n(ob, 2, lo, hi),
                    force_tiled=True,
                )

            _row_sharded(body)
            return out
        normed = rms_norm_dpu_reduce(
            x,
            consts,
            normalized_shape=(head_dim,),
            weight_buffer=weight_buffer,
            invsqrt_method="additive",
        )
        return quantize_activation(
            axol.core.rope(normed, trig), quant_params, (heads, seq_len), head_dim_pw, batch=batch
        )

    def _cache_update(k_update, v_update, k_cache, v_cache, seq_pos):
        """The KV-cache write; with row-sharded glue it runs in a core-0 region of its own,
        between barriers, so the allocator sees the region-written updates consumed."""
        if not _prefill_glue:
            return update_kv_cache_live(k_update, v_update, k_cache, v_cache, seq_pos)
        for core in _core_ids:
            with A.AICore(core=core):
                A.barrier(*_core_ids)
                if core == _core_ids[0]:
                    # A read here is in the region, which the planner does not see: the
                    # caller's root `_release` of the pinned updates keeps them live instead.
                    axol.core.update_kv_cache(
                        k_update, v_update, k_cache, v_cache, seq_pos, core=core
                    )
                A.barrier(*_core_ids)
        return k_cache, v_cache

    def _swap_seq_heads(x, shape):
        """(B, S, H, D) <-> (B, H, S, D), as a free view whenever S is 1.

        Swapping a length-1 axis leaves every element at the same flat offset, so at decode
        the reshape moves no data, where the transpose would still cost its own
        barrier-delimited segment. Prefill keeps the real transpose, one batch row at a time
        (swap_rows_axes): a whole-buffer one tiles only along the batch axis, which overflows
        L1 at a batched 1024-wide chunk.
        """
        if seq_len == 1:
            return axol.atomic.reshape(x, shape=shape)
        return swap_rows_axes(x)

    def _quantize_rows(h, consts):
        """The split-N float16 SwiGLU product -> (its per-row int8 codes, the (rows, 1) row
        scales), both in the layout the down_proj and the row multiply read."""
        tiles, m, nbt = (int(x) for x in h.shape[-3:])
        h3 = axol.atomic.reshape(h, shape=(tiles, m, nbt))
        q, s = quantize_rows(h3, consts, cores=cores if _multicore else None)
        return axol.atomic.reshape(q, shape=tuple(int(x) for x in h.shape)), s

    def _scale_rows(x, s):
        """x * s per row: the per-token dequant of the down_proj output."""
        shape = tuple(int(v) for v in x.shape)
        rows2 = axol.atomic.reshape(x, shape=(int(np.prod(shape[:-1])), shape[-1]))
        out = scale_rows(rows2, s, cores=cores if _multicore else None)
        return axol.atomic.reshape(out, shape=shape)

    _zp_consts: list = []

    def _sdpa_zp_consts():
        """(wq_zp, wq_qmin, wq_qmax, q_zp, v_zp): read-only, so one set per kernel serves
        every sub-layer."""
        if not _zp_consts:
            _zp_consts.extend(
                A.alloc_constant(np.full((1, 1, 1, 1, PWORD), v), "float32x64", scope=A.DDR)
                for v in (0, -128, 127, 0, 0)
            )
        return _zp_consts

    def _layer_fused(q5, k5, v5, residual_in, seq_pos, rope_trig, sdpa_consts, p, next_layer):
        """`_layer` from the projections on as the fused decode schedule: the attention
        glue, the KV write, SDPA, o_proj, gate_up and down_proj as one region per core
        (ops/attn_block.py), then the layer's residual add per core on its down band and,
        with ``next_layer``, that layer's input norm and qkv band in the same region, its
        qkv tile 0 streamed across the layer boundary.

        The region's hidden-state buffers are (1, rows, hidden), rows = batch * seq_len (see
        layer_dims): every token is one row of the norms' and matmuls' M dimension. The layer's
        IO is (batch, seq_len, hidden) so ``rows_view``
        reshapes residual_in to (1, rows, hidden) on the way in, and ``batch_view`` reshapes
        the last layer's output back to (batch, seq_len, hidden).
        """
        residual_in = rows_view(residual_in, rows, hidden_dim_pw)
        # Read by the norm2 prologue and the add3 band inside the fused region: pinned.
        o6 = _region_output((1, rows, hidden_dim_pw), "float32x64")
        q_heads = _to_heads(q5, num_q_heads)
        k_heads = _to_heads(k5, num_kv_heads)
        v_heads = _to_heads(v5, num_kv_heads)

        def _scratch(shape, fill):
            """A pinned int8 DDR scratch buffer the cores fill bands of; its pin write copies
            one PWORD from a constant of its own (one DMA, no datapath fill)."""
            marker = A.alloc_constant(
                np.full((*shape, PWORD), fill, dtype=np.int8), "int8x64", scope=A.DDR
            )
            return _region_output(shape, "int8x64", marker_src=marker)

        # SDPA's output, and the roped/quantized q with the k/v updates packed into one
        # scratch: axis 1 is three num_q_heads-row planes, q at [0, nq), k at [nq, 2nq) and
        # v at [2nq, 3nq); k/v fill only the first num_kv_heads rows of theirs (GQA), the
        # rest is padding so plane p starts at p * num_q_heads. In DDR so SDPA's query
        # staging and the cache-write intrinsic read DDR, not a core's L1.
        attn_out = _scratch((batch, num_q_heads, seq_len, head_dim_pw), 1)
        kvq = _scratch((batch, 3 * num_q_heads, seq_len, head_dim_pw), 2)

        def prologue(core):
            """The attention residual add and post-attn norm+quant, per core in its region."""
            res = A.alloc_buffer((1, rows, hidden_dim_pw), "float32x64", scope=A.L1)
            axol.core.add(residual_in, o6, output=res)
            return _norm_quant_l1(res, p.rms2_consts, p.gate_proj_qparams, POST_ATTN_NORM_FOLD)

        gu_q = _shape_only((1, rows, hidden_dim_pw), "int8x64")
        mlp_split = _region_output(
            *gate_up_output_info(
                gu_q, p.gate_up_proj_w, p.mlp_dq_params, p.silu_lut, p.gate_up_proj_w1
            )
        )
        mlp_ops = MlpOperands(
            matrix_a=gu_q,
            gate_up_w=p.gate_up_proj_w,
            gate_up_dq=p.mlp_dq_params,
            silu_lut=p.silu_lut,
            gate_up_w1=p.gate_up_proj_w1,
            down_w=p.down_proj_w,
            down_dq=p.down_dq_params,
            down_w1=p.down_proj_w1,
            gate_up_output=mlp_split,
            output=BufferInfo(dtype="float32x64"),
            a_prologue=prologue,
        )
        # The layer tail: this layer's residual add per core on its down band, then the next
        # layer's input norm and qkv band, its tile 0 streamed on channel 1 across the
        # down->add3 barrier. layer_out is region-written and region-read: pinned.
        layer_out = _region_output((1, rows, hidden_dim_pw), "float32x64")
        next_plan = None
        if next_layer is not None:
            n = SimpleNamespace(**next_layer)
            next_plan = FusedQkvPlan(
                _shape_only((1, rows, hidden_dim_pw), "int8x64"),
                outputs=(BufferInfo(dtype="float16x64"),) * 3,
                **_qkv_args(n),
            )
        # The tile-0 slot each core's tail launch streamed into, for its body.
        tail_slots: dict = {}

        def tail_launch(core, part_idx):
            """After the down band, before its closing barrier: the next qkv tile 0."""
            if next_plan is None:
                return
            _, lo, hi = next_plan.partition[part_idx]
            slot = next_plan.alloc_tile0_slot(core, lo, hi)
            if slot is not None:
                next_plan.launch_tile0(core, lo, hi, slot)
            tail_slots[core] = slot

        def tail_body(core, part_idx, n_lo, n_hi, d6):
            """After that barrier: the residual add on this core's band, then the next
            layer's input norm and qkv band."""
            out_bs = tir.BufferSlice(layer_out)
            add3(
                slice_n(residual_in, 2, n_lo, n_hi),
                slice_n(o6, 2, n_lo, n_hi),
                slice_n(d6, 2, n_lo, n_hi),
                output=slice_n(out_bs, 2, n_lo, n_hi),
            )
            if next_plan is None:
                return
            A.barrier(*_core_ids)
            _, lo, hi = next_plan.partition[part_idx]
            core_a = _norm_quant_l1(layer_out, n.rms1_consts, n.q_proj_qparams, INPUT_NORM_FOLD)
            slot = tail_slots.get(core)
            next_plan.emit(core, lo, hi, core_a, pre_slot=slot)
            A.barrier(*_core_ids)

        fused_attn_oproj_multicore(
            q_heads,
            k_heads,
            v_heads,
            p.k_out,
            p.v_out,
            seq_pos,
            rope_trig,
            sdpa_consts,
            p.o_qparams,
            kvq,
            attn_out,
            p.o_proj_w,
            p.o_proj_dq,
            o_w1=p.o_proj_w1,
            cores=cores,
            output=o6,
            k_norm_consts=p.k_norm_consts,
            k_norm_w=p.k_norm_w,
            k_cache_qparams=p.k_cache_qparams,
            v_qparams=p.v_qparams,
            q_norm_consts=p.q_norm_consts,
            q_norm_w=p.q_norm_w,
            q_attn_qparams=p.q_attn_qparams,
            head_dim=head_dim,
            scale=scale,
            packed_consts=p.sdpa_packed,
            kv_span=kv_span,
            mlp=mlp_ops,
            tail_launch=tail_launch,
            tail_body=tail_body,
        )
        _release(mlp_split)
        # The add3 band is o6's region read, so its pin needs no release copy.
        _pinned.pop(id(o6))
        _pin_region_outputs()
        if next_plan is None:
            return batch_view(layer_out, batch, seq_len, hidden_dim_pw)
        return (layer_out, *next_plan.outs)

    def _layer(
        hidden_states,
        residual_in,
        seq_pos,
        attn_mask,
        rope_trig,
        *,
        sdpa_packed=None,
        next_layer=None,
        prev_qkv=None,
        **per_layer,
    ):
        """One decoder layer, hidden_states/residual_in -> layer_out; the caches (k_out,
        v_out) are updated in place.

        Fused decode: ``prev_qkv`` is this layer's (q5, k5, v5), which the previous
        sub-layer's region tail computed; ``next_layer`` is the next sub-layer's buffers,
        whose norm+qkv this layer's tail computes, returning its (q5, k5, v5) after
        layer_out."""
        wq_zp, wq_qmin, wq_qmax, q_zp, v_zp = _sdpa_zp_consts()
        p = SimpleNamespace(sdpa_packed=sdpa_packed, **per_layer)
        # The SDPA op's constant operands, in its order.
        sdpa_consts = (
            p.sdpa_scores_dq_scale,
            p.sdpa_exp_lut,
            p.sdpa_inv_lut,
            p.sdpa_weights_q_scale,
            wq_zp,
            wq_qmin,
            wq_qmax,
            p.sdpa_output_dq_scale,
            q_zp,
            v_zp,
            attn_mask,
        )

        if prev_qkv is not None:
            q5, k5, v5 = prev_qkv
        elif _fused_decode:
            # The input norm repeated per core inside the projection's region.
            q5, k5, v5 = _project_qkv(
                _shape_only((1, rows, hidden_dim_pw), "int8x64"),
                p,
                prologue=lambda core: _norm_quant_l1(
                    hidden_states, p.rms1_consts, p.q_proj_qparams, INPUT_NORM_FOLD
                ),
            )
        else:
            qkv_q = _hidden_norm_quant(
                hidden_states, p.rms1_consts, p.q_proj_qparams, INPUT_NORM_FOLD
            )
            q5, k5, v5 = _project_qkv(qkv_q, p)
            _release(qkv_q)

        if _fused_decode:
            return _layer_fused(
                q5, k5, v5, residual_in, seq_pos, rope_trig, sdpa_consts, p, next_layer
            )

        q_heads = _to_heads(q5, num_q_heads)
        k_heads = _to_heads(k5, num_kv_heads)
        # Both head chains are authored AFTER all three projections: k_heads still live
        # across the V projection overflows L1 (4.01 MiB against 4 MiB) at chunk 512.
        v_heads = _to_heads(v5, num_kv_heads)
        _release(q5, k5, v5)

        k_update = _norm_rope_quant(
            k_heads, p.k_norm_consts, p.k_norm_w, p.k_cache_qparams, rope_trig, num_kv_heads
        )
        v_update = (
            _quant_heads_sharded(v_heads, p.v_qparams, num_kv_heads)
            if _prefill_glue
            else quantize_activation(
                v_heads, p.v_qparams, (num_kv_heads, seq_len), head_dim_pw, batch=batch
            )
        )
        q_attn = _norm_rope_quant(
            q_heads, p.q_norm_consts, p.q_norm_w, p.q_attn_qparams, rope_trig, num_q_heads
        )
        _release(q_heads, k_heads, v_heads)

        k_out, v_out = _cache_update(k_update, v_update, p.k_out, p.v_out, seq_pos)
        _release(k_update, v_update)

        k_attn = k_out if kv_span == context_len else slice_n(k_out, 2, 0, kv_span)
        v_attn = v_out if kv_span == context_len else slice_n(v_out, 2, 0, kv_span)
        attn_out = axol.core.scaled_dot_product_attention(
            q_attn,
            k_attn,
            v_attn,
            *sdpa_consts,
            enable_gqa=True,
            use_newton_raphson=False,
            scale=scale,
            neg_exp_method=ChainedLUTMethod.ADDITIVE,
            inv_method=ChainedLUTMethod.ADDITIVE,
            # The o_proj-input quantize fused into SDPA's P@V write: int8 out, int8 transpose.
            attention_output_quantizer=p.o_qparams,
            **({"two_plane_weights": True} if two_plane_softmax else {}),
            **_cores_kw,
        )
        _release(q_attn)

        attn_flat = _from_heads(attn_out, num_q_heads)
        _release(attn_out)
        o6 = quantized_matmul_activation_multicore(
            attn_flat,
            p.o_proj_w,
            p.o_proj_dq,
            cores=_proj_cores,
            matrix_b1=p.o_proj_w1,
            pipeline_weights=_pipeline_weights,
            output=_sharded_proj_output(),
        )
        _release(attn_flat)

        if _sandwich:
            o6 = _post_norm_rows(o6, p.pa_consts, p.pa_affine)
        residual = _final_residual(residual_in, o6)
        _release(o6)
        if spec.axq_mlp:
            d6 = axq_mlp.body(residual, p, d, cores, config.rms_norm_eps)
            if _sandwich:
                d6 = _post_norm_rows(d6, p.pf_consts, p.pf_affine)
            layer_out = _final_residual(residual, d6)
            _release(residual)
            _pin_region_outputs()
            return layer_out
        gu_q = _hidden_norm_quant(
            residual, p.rms2_consts, p.gate_proj_qparams, POST_ATTN_NORM_FOLD
        )
        mlp_split = fused_gate_up_swiglu(
            gu_q,
            p.gate_up_proj_w,
            p.mlp_dq_params,
            matrix_b1=p.gate_up_proj_w1,
            luts=p.silu_lut,
            pipeline_weights=_pipeline_weights,
            **({"output_fp16": True} if per_token_down_proj else {}),
            **_cores_kw,
        )
        _release(gu_q)
        row_s = None
        if per_token_down_proj:
            mlp_split, row_s = _quantize_rows(mlp_split, p.down_row_consts)
        d6 = quantized_matmul_activation_multicore(
            mlp_split,
            p.down_proj_w,
            p.down_dq_params,
            cores=cores,
            matrix_b1=p.down_proj_w1,
            matrix_a_is_split=True,
            pipeline_weights=_pipeline_weights,
            output=_sharded_proj_output(),
        )
        if row_s is not None:
            d6 = _scale_rows(d6, row_s)
        layer_out = _final_residual(residual, d6)
        _release(residual, d6)
        _pin_region_outputs()
        return layer_out

    # The band SDPA reads its eleven scalar constants and LUT rows from ONE packed buffer
    # while its softmax program has a DPU register to spare for it; a longer context stages
    # the separate constants, so the packed buffer is declared only where it is read.
    # Decided by the compiled context_len, not this bucket's kv_span: bind_and_author packs a
    # phase's constants from the widest bucket's spec alone, so every bucket of a build has to
    # declare the same constants. A narrower bucket that went packed on its own would declare
    # an sdpa_packed nothing binds.
    _sdpa_packed_rows = (
        packed_rows(SDPA_LUT_ROWS, SDPA_LUT_ROWS)
        if _fused_decode and context_len // PWORD <= PACKED_MAX_BLOCKS
        else None
    )
    n_layers = 1
    if phase == "decode":
        if layers_per_kernel:
            n_layers = layers_per_kernel
        elif _fused_decode or (_multicore and _europa and batch > 1):
            # Batched decode stacks layers too: each call pays the cores' launch stagger once.
            n_layers = default_layers_per_kernel(config.num_hidden_layers)
    params = layer_params(
        d,
        sdpa_packed_rows=_sdpa_packed_rows,
        sandwich=_sandwich,
        per_token_down_proj=per_token_down_proj,
    )
    if spec.axq_mlp:
        lower, upper = axq_mlp.layer_params(d, cores)
        params = [q for q in params if q[0] not in _DENSE_MLP]
        cut = next(i for i, q in enumerate(params) if q[3] == "_ddr1")
        params = params[:cut] + lower + params[cut:] + upper
    return grouped_module(
        n_layers,
        _layer,
        shared_params(d),
        params,
        {"A": A, "_ddr1": _ddr1},
        chain=_fused_decode,
        input_names=input_names,
    )


_DENSE_MLP = frozenset(
    {
        "rms2_consts",
        "gate_proj_qparams",
        "silu_lut",
        "gate_up_proj_w",
        "gate_up_proj_w1",
        "mlp_dq_params",
        "down_proj_w",
        "down_proj_w1",
        "down_dq_params",
    }
)

# RMSNorm weights using rms_norm_dpu_reduce (D-major packing).
_DPU_QK_NORM_WEIGHTS = ("q_norm_w", "k_norm_w")

# Weights whose K is split over the two DDR regions: "<name>" holds the lower K
# range in DDR, "<name>1" the upper in DDR1.
_DDR1_SHARDED_WEIGHTS = ("gate_up_proj_w", "down_proj_w", "qkv_proj_w", "o_proj_w")


def qwen3_layer_buffers(bundle, spec, layer):
    """Pack one Qwen3 layer's constants (QK-norm weights D-major for dpu_reduce; interleaved
    per-channel quantize params for the fused ops, with the hidden RMSNorm weights folded
    into the two scales that follow them)."""
    from ...layout import layer_linears, layer_sdpa, layer_subset, pack
    from .naive_impl import _NORM_SITES

    # Hide the dpu_reduce norm names from the optimized packer (its broadcast_to_pword
    # would produce D*PWORD elems and fail to pack into the (D_blocks,) spec).
    base_spec = {
        k: v
        for k, v in ddr1_unsharded_spec(spec, _DDR1_SHARDED_WEIGHTS).items()
        if k not in _DPU_QK_NORM_WEIGHTS and k not in ("sdpa_packed", "rms2_w")
    }
    buffers = optimized_decode_layer_buffers(bundle, base_spec, layer)

    norm = layer_subset(bundle.norm, layer)
    for name in _DPU_QK_NORM_WEIGHTS:
        if name in spec:
            buffers[name] = pack(norm[_NORM_SITES[name]], spec[name])

    _add_qkv_weight(buffers, spec, bundle, layer)
    hidden_dim = int(bundle.config["hidden_size"])
    head_dim = int(bundle.host_scalars["head_dim"])
    add_norm_consts(
        buffers,
        spec,
        bundle,
        layer,
        {
            "rms1_consts": ("input_layernorm.inv_sqrt_range", hidden_dim),
            "rms2_consts": ("post_attention_layernorm.inv_sqrt_range", hidden_dim),
            "q_norm_consts": ("self_attn.q_norm.inv_sqrt_range", head_dim),
            "k_norm_consts": ("self_attn.k_norm.inv_sqrt_range", head_dim),
            "pa_consts": ("post_attn_norm.inv_sqrt_range", hidden_dim),
            "pf_consts": ("post_ffn_norm.inv_sqrt_range", hidden_dim),
        },
    )
    for name, site in (("pa_affine", "post_attn_norm"), ("pf_affine", "post_ffn_norm")):
        if name in spec:
            buffers[name] = interleave_qparams(norm[site], None, spec[name])

    # Interleave per-channel scale/zp into the [scale, zp, ...] qparams buffers. The
    # matmul-input quants carry the SmoothQuant zero-point; the SDPA quants are zero-pinned.
    lin = layer_linears(bundle.linear, layer)
    sdpa = layer_sdpa(bundle.sdpa, layer)
    qparam_sites = {
        "q_proj_qparams": (lin["q_proj"]["qs"], lin["q_proj"]["qz"]),
        **(
            {"gate_proj_qparams": (lin["gate_proj"]["qs"], lin["gate_proj"]["qz"])}
            if "gate_proj_qparams" in spec
            else {}
        ),
        "o_qparams": (lin["o_proj"]["qs"], lin["o_proj"]["qz"]),
        "q_attn_qparams": (sdpa["qs_q"], None),
        "k_cache_qparams": (sdpa["qs_k"], None),
        "v_qparams": (sdpa["qs_v"], None),
    }
    folded = {f.qparams: f.site for f in HIDDEN_NORM_FOLDS}
    for name, (qs, qz) in qparam_sites.items():
        if name in spec:
            site = folded.get(name)
            buffers[name] = interleave_qparams(
                qs, qz, spec[name], norm_weight=norm[site] if site else None
            )
    check_norm_folds(buffers, [INPUT_NORM_FOLD] if "gate_up_p" in spec else HIDDEN_NORM_FOLDS)
    if "gate_up_p" in spec:
        buffers.update(axq_mlp.layer_buffers(bundle, spec, layer))
    if "down_row_consts" in spec:
        _bind_per_token_down_proj(buffers, spec, bundle, layer)
    if "sdpa_packed" in spec:
        buffers["sdpa_packed"] = _pack_sdpa_consts(buffers, spec["sdpa_packed"], head_dim)
    ddr1_split_shards(buffers, spec, _DDR1_SHARDED_WEIGHTS)
    return buffers


#: The lut_ranges site (relative to a layer) of the per-token down_proj row scale: the range
#: of max|h * qs| / 127 over the calibration rows, which the quantize's reciprocal LUT spans.
DOWN_ROW_SCALE_SITE = "mlp.down_proj.row_scale"
#: How far past its calibrated range the per-token reciprocal LUT reaches, above and below.
#: The calibration puts the maximum at the static scale and real text exceeds it; past the
#: table's top the Newton step flips a row's codes, under its bottom the codes shrink. Above,
#: the float16 SwiGLU product (127 at the calibrated maximum) overflows at about 516x, so the
#: table stops at 256x. The chained reciprocal keeps a row within one code of exact over the
#: whole span this binds (at most 256 * 64 / 1e-4, about 1.6e8).
DOWN_ROW_SCALE_HEADROOM = 256.0
DOWN_ROW_SCALE_FLOOR_ROOM = 64.0


def _bind_per_token_down_proj(buffers, spec, bundle, layer) -> None:
    """The per-token down_proj's constants: the reciprocal LUT over the calibrated row-scale
    range, and a down_proj dequant without the static zero point (a symmetric per-row code
    has none)."""
    import torch

    from ...layout import layer_subset, pack
    from ...ops.row_quantize import row_quantize_consts

    rng = layer_subset(bundle.lut_ranges, layer).get(DOWN_ROW_SCALE_SITE)
    if rng is None:
        raise ValueError(
            f"layer {layer}: the kernel quantizes the down_proj input per token, but the bundle "
            f"has no calibrated {DOWN_ROW_SCALE_SITE} range"
        )
    hi = float(rng["max"])
    if not hi > 0:
        raise ValueError(
            f"layer {layer}: the calibrated {DOWN_ROW_SCALE_SITE} range is all zero "
            f"({rng['min']}, {rng['max']}), so the per-token reciprocal LUT has no span"
        )
    lo = max(float(rng["min"]), hi * 1e-4)  # an all-zero row needs no reciprocal
    n_luts = spec["down_row_consts"][0][0] - 3
    consts = row_quantize_consts(
        lo / DOWN_ROW_SCALE_FLOOR_ROOM, hi * DOWN_ROW_SCALE_HEADROOM, n_luts
    )
    buffers["down_row_consts"] = pack(torch.from_numpy(consts), spec["down_row_consts"])
    dq = buffers["down_dq_params"].reshape(-1, PWORD).clone()
    dq[0::2] = 0.0  # [dz, ds] per block
    buffers["down_dq_params"] = dq.reshape(buffers["down_dq_params"].shape)


def _pack_sdpa_consts(buffers, spec_entry, head_dim: int):
    """The band SDPA's packed constant buffer, from the same per-layer scalars and LUT rows the
    separate constant buffers carry (so both paths compute on identical values)."""
    import numpy as np
    import torch

    from ...layout import pack
    from ...ops.sdpa_band import pack_sdpa_consts

    def _np(name):
        return buffers[name].detach().cpu().float().numpy()

    rows = pack_sdpa_consts(
        _np("sdpa_scores_dq_scale"),
        _np("sdpa_weights_q_scale"),
        0.0,
        _np("sdpa_output_dq_scale"),
        1.0 / (head_dim**0.5),
        _np("sdpa_exp_lut"),
        _np("sdpa_inv_lut"),
    )
    if rows.shape[0] != spec_entry[0][0]:
        raise ValueError(f"sdpa_packed rows {rows.shape[0]} != spec {spec_entry[0][0]}")
    return pack(torch.from_numpy(np.ascontiguousarray(rows)), spec_entry)


def _add_qkv_weight(buffers, spec, bundle, layer) -> None:
    """Stack q/k/v into the one N-concatenated weight the fused projection consumes."""
    # Deferred: packing a torch checkpoint onto kernel buffers is BUILD work, and the run
    # path resolves this module by name without torch installed.
    import torch

    from ...layout import layer_linears

    if "qkv_proj_w" not in spec:
        return
    lin = layer_linears(bundle.linear, layer)
    bands = []
    for proj in ("q_proj", "k_proj", "v_proj"):
        w = lin[proj]["w"]  # [out, in] int8 -> NK (out//PWORD, in, PWORD)
        out, inn = w.shape
        bands.append(w.reshape(out // PWORD, PWORD, inn).permute(0, 2, 1).to(torch.int8))
    buffers["qkv_proj_w"] = torch.cat(bands, dim=0).contiguous()


class Qwen3MulticoreImplementation(MulticoreDecoderImplementation):
    """Qwen3 Metis multicore implementation (standard RoPE; per-head q/k RMSNorm)."""

    name = "qwen3-metis-multicore"
    architecture = "qwen3"
    spec = QWEN3_SPEC
    two_plane_softmax_generations = frozenset({"OMEGA"})
    per_token_down_proj_generations = frozenset({"OMEGA"})
    layer_build = staticmethod(make_qwen3_layer_kernel)
    layer_buffers_fn = staticmethod(qwen3_layer_buffers)

    def check_build(self, config) -> None:
        """The base refusals, and per-token down_proj on an AxQ MLP, which has no dense
        down_proj to quantize per row."""
        super().check_build(config)
        from ...shared.config import per_token_down_proj_enabled

        if self.spec.axq_mlp and per_token_down_proj_enabled(config):
            raise ValueError(f"per_token_down_proj: {self.name} runs the AxQ MLP, not a dense one")


register_implementation(Qwen3MulticoreImplementation())
