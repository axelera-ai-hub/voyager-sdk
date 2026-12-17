# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""LFM3-VL vision tower in alto script: embed -> 14 LFM2-style layers -> connector.

One device graph, one dispatch per picture: int8 raster-order patches in, image embeddings
out. The host does the processor's resize and normalization, the patchify, the int8
patch quantize and the RoPE / mask tables (constants of the compiled grid).

What each kind reuses:

* **attention layers** are the LFM2 attention layer kernel, unchanged
  (``lfm2.optimized_impl.make_attention_layer_kernel_multicore``) at a context of exactly the
  patch count. Its KV cache is written whole at slot 0 every call, so attending over the
  cache with an all-zero mask is bidirectional attention; the axial angles ride in its own
  design-P RoPE tables. The LFM2 packer binds it.
* **conv layers** are the LFM2 conv layer with the causal 1-D conv swapped for a zero-padded
  3x3 depthwise ``dw_convolution_2d`` over the (H, W) grid, and no carried window. The LFM2
  packer binds it: the 3x3 taps travel as LFM2's ``[C, 1, 9]`` weight.
* **the connector** is lfm2vl's (LayerNorm, GELU MLP, same packer), its fold done from
  raster order with one 2x2 regroup transpose.
* **the embed** is the patchifier matmul plus the embedding RMSNorm.
"""

# flake8: noqa: F821  (A.Buffer dtype-string annotations look like F821 names)
#
# NB: no `from __future__ import annotations` here (TVMScript reads the annotations).

from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from ..lfm2.optimized_impl import _NORM_CONSTS_SHAPE
from ..lfm2vl.helpers import DEFAULT_GENERATION
from ..lfm2vl.vision_impl import _fit_cores

if TYPE_CHECKING:
    from .lfm3vl import Lfm3VlVisionConfig, Lfm3VlVisionModel

#: The KV-cache slot a tower call writes from: every call fills the whole cache.
_SEQ_POS = 0


# --------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------


def make_embed_kernel(cfg: "Lfm3VlVisionConfig", cores: int = 1):
    """int8 patches -> patchifier matmul -> embedding RMSNorm (fp32 out)."""
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.common import BufferInfo

    from ...ops.quantized_matmul_activation import quantized_matmul_activation_multicore
    from ...ops.rms_norm_dpu_reduce import rms_norm_dpu_reduce

    hidden_pw = cfg.hidden_size // 64
    k_pw = cfg.patch_dim // 64
    n = cfg.num_patches
    proj_cores = _fit_cores(hidden_pw, cores)

    @A.ir_module
    class Lfm3VlEmbed:
        @A.prim_func
        def main(
            patches: A.Buffer((1, n, k_pw), "int8x64", scope=A.DDR),
            patch_w: A.Buffer((hidden_pw, cfg.patch_dim), "int8x64", scope=A.DDR),  # NK
            patch_dq: A.Buffer((1, 1, 2 * hidden_pw), "float32x64", scope=A.DDR),
            embed_norm_w: A.Buffer((hidden_pw,), "float32x64", scope=A.DDR),  # D-major
            embed_norm_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
        ):  # noqa: F821
            embedded = quantized_matmul_activation_multicore(
                patches, patch_w, patch_dq, cores=proj_cores, output=BufferInfo(dtype="float32x64")
            )
            A.output(
                rms_norm_dpu_reduce(
                    embedded,
                    embed_norm_consts,
                    normalized_shape=(cfg.hidden_size,),
                    weight_buffer=embed_norm_w,
                    invsqrt_method="additive",
                )
            )

    return Lfm3VlEmbed


def spatial_conv(bx_q, conv_weight, grid_h: int, grid_w: int, cb: int):
    """3x3 depthwise conv, zero padding 1, over the raster token axis: int8 in, fp32 out.

    ``dw_convolution_2d`` takes no padding, so the input is first padded into an
    ``(H + 2, W + 2, cb)`` image. Zero padding is exact because the conv input is
    symmetric-quantized (code 0 is real zero). Called during tracing.
    """
    from axelera.compiler.alto import axol

    image = axol.atomic.reshape(bx_q, shape=(grid_h, grid_w, cb))
    padded = axol.core.pad(image, pad=((1, 1), (1, 1), (0, 0)), value=0)
    out = axol.core.dw_convolution_2d(
        padded, conv_weight, stride=(1, 1), dilation=(1, 1), padding=(0, 0)
    )
    return axol.atomic.reshape(out, shape=(1, grid_h * grid_w, cb))


def mshard_cores(cores: int, rows: int) -> int | None:
    """The core count a row-band op splits ``rows`` over, or None for the one-core op."""
    if not cores or cores <= 1:
        return None
    if rows % cores:
        raise ValueError(
            f"a row band split needs the rows ({rows}) to divide by the cores ({cores})"
        )
    return int(cores)


def o_proj_residual(o3, o_proj_w, o_proj_dq, residual_in, rows, hidden_dim_pw, cores):
    """``residual_in + o3 @ o_proj``: one core, or a row band per core (``cores`` > 1).

    The output projection and the residual add after it are row-independent, so each core
    takes a band of rows and adds it into its band of the residual. Called during tracing.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto.axol.common import BufferInfo

    from ...ops.mshard_matmul_residual import mshard_matmul_residual
    from ...ops.quantized_matmul_activation import quantized_matmul_activation

    if cores:
        return mshard_matmul_residual(
            o3,
            o_proj_w,
            o_proj_dq,
            residual_in,
            seq=rows,
            n_blocks=hidden_dim_pw,
            cores=cores,
            resid_dtype="float32x64",
            out_dtype="float32x64",
        )
    o6 = quantized_matmul_activation(
        o3, o_proj_w, o_proj_dq, output=BufferInfo(dtype="float32x64")
    )
    return axol.core.add(residual_in, o6)


def mlp_tail(
    residual,
    rms2_consts,
    gate_proj_qparams,
    gate_up_proj_w,
    mlp_dq_params,
    silu_lut,
    down_proj_w,
    down_dq_params,
    norm_dims,
    cores,
):
    """ffn norm -> gate||up + SwiGLU -> down -> residual add, the tower's layer tail.

    On one core it is LFM2's ``_swiglu_mlp_tail``. On several, every step that ran on one
    core takes a row band per core: the fused norm, and the down projection with the
    residual add (``mshard_matmul_residual`` reading gate||up's per-core K split), while
    gate||up stays N-sharded. Called during tracing.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto.axol.common import BufferInfo

    from ...ops.fused_gate_up_swiglu import fused_gate_up_swiglu
    from ...ops.mshard_matmul_residual import mshard_matmul_residual
    from ...ops.quantized_matmul_activation import quantized_matmul_activation
    from ..lfm2.optimized_impl import FFN_NORM_FOLD, _swiglu_mlp_tail
    from ..multicore_layer import hidden_norm_quant

    rows, hidden_dim_pw = int(residual.shape[1]), int(residual.shape[2])
    band = mshard_cores(cores, rows)
    if not band:
        return _swiglu_mlp_tail(
            axol,
            BufferInfo,
            fused_gate_up_swiglu,
            quantized_matmul_activation,
            residual,
            None,
            None,
            None,
            hidden_dim_pw * 64,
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
        )
    gu_q = hidden_norm_quant(
        residual,
        rms2_consts,
        gate_proj_qparams,
        norm_dims,
        FFN_NORM_FOLD,
        cores=tuple(range(band)),
    )
    # Rank-2 rows in, so the split comes out (tiles, rows, width): rows on axis 1, as the
    # row bands slice it.
    mlp_split = fused_gate_up_swiglu(
        axol.atomic.reshape(gu_q, shape=(rows, hidden_dim_pw)),
        gate_up_proj_w,
        mlp_dq_params,
        luts=silu_lut,
        cores=cores,
    )
    return mshard_matmul_residual(
        mlp_split,
        down_proj_w,
        down_dq_params,
        residual,
        seq=rows,
        n_blocks=hidden_dim_pw,
        cores=band,
        matrix_a_is_split=True,
        resid_dtype="float32x64",
        out_dtype="float32x64",
    )


def pin_live(buf) -> None:
    """Write one PWORD of ``buf`` at root scope, starting its live range there.

    A buffer allocated at root and written only inside cores' regions is not live to the
    memory planner until its first root-scope access; before that its L2 can be handed to
    buffers the regions use, and the device result is wrong while the interpreter is right.
    Called during tracing, before the regions that write ``buf``.
    """
    from axelera.compiler.alto import axol
    from tvm import tir

    first = [0] * (len(buf.shape) - 1) + [tir.Ramp(0, 1, 1)]
    axol.atomic.full((1,), 0, output=tir.BufferSlice(tir.BufferLoad(buf, first)))


def bcx_projections(activation, weights, dequants, group_cores, *, pin: bool):
    """LFM2's B/C/x streams (``_stream_projections``), their group outputs pinned when row
    bands read them (``parallel_matmul_group(pin_outputs=True)``). Called during tracing."""
    from ...ops.parallel_matmul_group import parallel_matmul_group
    from ..lfm2.optimized_impl import _stream_projections

    if not (group_cores and pin):
        return _stream_projections(activation, weights, dequants, group_cores)
    return parallel_matmul_group(
        activation,
        weights,
        dequants,
        cores=group_cores,
        output_dtype="float32x64",
        pin_outputs=True,
    )


def row_banded(cores, out_shape, out_dtype: str, emit):
    """Emit a row-independent op chain over the token axis (1), a contiguous band per core.

    ``emit(band, output)`` emits the chain once: ``band(buf)`` slices an operand to the rows
    being computed and ``output`` is where the chain writes. With no ``cores`` it runs once
    over every row into a new buffer, as a plain op chain would. The banded output is written
    only inside the cores' regions, so it is pinned first (``pin_live``). Called during tracing.
    """
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.common import BufferInfo
    from tvm import tir

    from ...ops.quantized_matmul_activation import slice_n

    if not cores:
        return emit(lambda buf: buf, BufferInfo(dtype=out_dtype))
    core_ids = tuple(range(int(cores)))
    band = int(out_shape[1]) // len(core_ids)
    out = A.alloc_buffer(tuple(int(d) for d in out_shape), out_dtype, scope=A.DDR)
    pin_live(out)
    out_slice = tir.BufferSlice(out)
    for i, core in enumerate(core_ids):
        lo, hi = i * band, (i + 1) * band
        with A.AICore(core=core):
            A.barrier(*core_ids)
            emit(lambda buf, lo=lo, hi=hi: slice_n(buf, 1, lo, hi), slice_n(out_slice, 1, lo, hi))
            A.barrier(*core_ids)
    return out


def make_conv_layer_kernel(cfg: "Lfm3VlVisionConfig", cores: int = 1):
    """A conv layer: LFM2's gated conv with the 3x3 spatial conv, then the SwiGLU MLP.

    Same buffer names as ``lfm2.optimized_impl.make_conv_layer_kernel_multicore`` so its
    packer binds this one, less the carried window (``conv_state`` / ``state_scale`` /
    ``valid_len``), which a bidirectional picture has no use for.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A

    from ..lfm2.optimized_impl import CONV_NORM_FOLD, _hidden_norm_dims
    from ..multicore_layer import hidden_norm_quant

    hidden_dim = cfg.hidden_size
    intermediate_dim = cfg.intermediate_size
    k = cfg.conv_kernel_size
    hidden_dim_pw = hidden_dim // 64
    intermediate_dim_pw = intermediate_dim // 64
    seq_len = cfg.num_patches
    norm_dims = _hidden_norm_dims(hidden_dim, seq_len)
    bcx_group_cores = tuple(range(3)) if int(cores or 1) >= 3 else None
    # The hidden norms, the gate chains around the conv, and out_proj with the residual add
    # run as one row band per core.
    band_cores = mshard_cores(cores, seq_len)
    norm_cores = tuple(range(band_cores)) if band_cores else None

    @A.ir_module
    class Lfm3VlConvLayer:
        @A.prim_func
        def main(
            hidden_states: A.Buffer((1, seq_len, hidden_dim_pw), "float32x64", scope=A.DDR),
            rms1_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            in_proj_qparams: A.Buffer((2 * hidden_dim_pw,), "float32x64", scope=A.DDR),
            b_proj_w: A.Buffer((hidden_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            b_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            c_proj_w: A.Buffer((hidden_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            c_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            x_proj_w: A.Buffer((hidden_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            x_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            conv_qs: A.Buffer((1, 1, hidden_dim_pw), "float32x64", scope=A.DDR),
            conv_weight: A.Buffer((hidden_dim_pw, k, k, 1), "int8x64", scope=A.DDR),
            conv_ds: A.Buffer((1, 1, hidden_dim_pw), "float32x64", scope=A.DDR),
            out_proj_qs: A.Buffer((1, 1, hidden_dim_pw), "float32x64", scope=A.DDR),
            out_proj_qz: A.Buffer((1, 1, hidden_dim_pw), "float32x64", scope=A.DDR),
            out_proj_w: A.Buffer((hidden_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            out_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            residual_in: A.Buffer((1, seq_len, hidden_dim_pw), "float32x64", scope=A.DDR),
            rms2_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            gate_proj_qparams: A.Buffer((2 * hidden_dim_pw,), "float32x64", scope=A.DDR),
            silu_lut: A.Buffer((2,), "float32x64", scope=A.DDR),
            gate_up_proj_w: A.Buffer(
                (2 * intermediate_dim_pw, hidden_dim), "int8x64", scope=A.DDR
            ),
            mlp_dq_params: A.Buffer((1, 1, 6 * intermediate_dim_pw), "float32x64", scope=A.DDR),
            down_proj_w: A.Buffer((hidden_dim_pw, intermediate_dim), "int8x64", scope=A.DDR),
            down_dq_params: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
        ):  # noqa: F821
            iq = hidden_norm_quant(
                hidden_states,
                rms1_consts,
                in_proj_qparams,
                norm_dims,
                CONV_NORM_FOLD,
                cores=norm_cores,
            )
            b_gate, c_gate, x_in = bcx_projections(
                iq,
                [b_proj_w, c_proj_w, x_proj_w],
                [b_proj_dq, c_proj_dq, x_proj_dq],
                bcx_group_cores,
                pin=bool(band_cores),
            )
            bx_q = row_banded(
                band_cores,
                (1, seq_len, hidden_dim_pw),
                "int8x64",
                lambda band, out: axol.core.dpu_cast(
                    axol.core.mul(axol.core.mul(band(b_gate), band(x_in)), conv_qs),
                    output=out,
                ),
            )
            conv_raw = spatial_conv(bx_q, conv_weight, cfg.grid_h, cfg.grid_w, hidden_dim_pw)
            oq = row_banded(
                band_cores,
                (1, seq_len, hidden_dim_pw),
                "int8x64",
                lambda band, out: axol.core.dpu_cast(
                    axol.core.add(
                        axol.core.mul(
                            axol.core.mul(band(c_gate), axol.core.mul(band(conv_raw), conv_ds)),
                            out_proj_qs,
                        ),
                        out_proj_qz,
                    ),
                    output=out,
                ),
            )
            residual = o_proj_residual(
                oq, out_proj_w, out_proj_dq, residual_in, seq_len, hidden_dim_pw, band_cores
            )
            A.output(
                mlp_tail(
                    residual,
                    rms2_consts,
                    gate_proj_qparams,
                    gate_up_proj_w,
                    mlp_dq_params,
                    silu_lut,
                    down_proj_w,
                    down_dq_params,
                    norm_dims,
                    cores,
                )
            )

    return Lfm3VlConvLayer


def norm_rope_quant(x, consts, weight, qparams, trig, *, padded_head_dim: int, cores):
    """Per-head RMSNorm -> RoPE -> int8 quantize as ONE fused datapath, a token band per core.

    ``x`` is ``(1, heads, seq, head_dim_pw)``; ``trig`` the ``(1, seq, 2 * rope_dim_pw)``
    sin||cos table. The tokens are independent, so each core takes a contiguous band of them
    with that band's trig rows. The datapath keeps the norm and RoPE results in registers, where
    the three-op chain stored each as fp16, so the device may round differently from that chain;
    the interpreter models both alike. Called during tracing.
    """
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.common import BufferInfo
    from tvm import tir

    from ...ops.quantized_matmul_activation import slice_n
    from ...ops.rms_norm_dpu_reduce import rms_norm_dpu_reduce

    norm = dict(
        normalized_shape=(padded_head_dim,),
        weight_buffer=weight,
        quant_params=qparams,
        invsqrt_method="additive",
    )
    if not cores or cores <= 1:
        return rms_norm_dpu_reduce(
            x, consts, rope_trig=trig, output=BufferInfo(dtype="int8x64"), **norm
        )
    core_ids = tuple(range(int(cores)))
    band = int(x.shape[2]) // len(core_ids)
    out = A.alloc_buffer(tuple(int(s) for s in x.shape), "int8x64", scope=A.DDR)
    pin_live(out)
    out_slice = tir.BufferSlice(out)
    for i, core in enumerate(core_ids):
        lo, hi = i * band, (i + 1) * band
        with A.AICore(core=core):
            A.barrier(*core_ids)
            rms_norm_dpu_reduce(
                slice_n(x, 2, lo, hi),
                consts,
                rope_trig=slice_n(trig, 1, lo, hi),
                output=slice_n(out_slice, 2, lo, hi),
                force_tiled=True,
                **norm,
            )
            A.barrier(*core_ids)
    return out


def make_attention_layer_kernel(cfg: "Lfm3VlVisionConfig", cores: int = 1):
    """An attention layer: LFM2's full-attention layer at a context of exactly the patch count.

    The buffers are the LFM2 attention layer's (its packer binds this kernel), batch 1, one
    call over every token. What differs from the decoder's kernel is what runs on one core
    there: the hidden norms and o_proj with its residual add take a row band per core, and
    each of q and k goes through one fused norm -> RoPE -> quantize datapath, a token band per
    core (``norm_rope_quant``). The KV cache is written whole at slot 0 every call, so the
    all-zero mask makes the attention bidirectional.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.common import BufferInfo
    from axelera.compiler.alto.axol.utils.lut_chain import ChainedLUTMethod

    from ..llama.naive_impl import _design_p_dims
    from ...ops.call_liveness import update_kv_cache
    from ..lfm2.optimized_impl import (
        ATTN_NORM_FOLD,
        _head_projections,
        _hidden_norm_dims,
    )
    from ..multicore_layer import hidden_norm_quant, quantize_activation

    layer = cfg.layer_config()
    hidden_dim = layer.hidden_size
    q_heads_n = layer.num_attention_heads
    kv_heads_n = layer.num_key_value_heads
    d = _design_p_dims(layer.head_dim)
    head_dim_pw, rope_dim_pw, padded_head_dim = (
        d["head_dim_pw"],
        d["rope_dim_pw"],
        d["padded_head_dim"],
    )
    hidden_dim_pw = hidden_dim // 64
    q_out_dim_pw = q_heads_n * padded_head_dim // 64
    kv_out_dim_pw = kv_heads_n * padded_head_dim // 64
    q_out_dim = q_out_dim_pw * 64
    intermediate_dim_pw = layer.mlp_intermediate_size // 64
    seq = cfg.num_patches
    sdpa_cores_kw = {"cores": cores} if cores and cores > 1 else {}
    qkv_group_cores = tuple(range(3)) if int(cores or 1) >= 3 else None
    band_cores = mshard_cores(cores, seq)
    norm_cores = tuple(range(band_cores)) if band_cores else None
    norm_dims = _hidden_norm_dims(hidden_dim, seq)
    qkv_reshapes = [
        (1, seq, q_heads_n, head_dim_pw),
        (1, seq, kv_heads_n, head_dim_pw),
        (1, seq, kv_heads_n, head_dim_pw),
    ]
    nrq = dict(padded_head_dim=padded_head_dim, cores=band_cores)

    @A.ir_module
    class Lfm3VlAttentionLayer:
        @A.prim_func
        def main(
            seq_pos: A.Buffer((1,), "uint64x64", scope=A.DDR),
            hidden_states: A.Buffer((1, seq, hidden_dim_pw), "float32x64", scope=A.DDR),
            rms1_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            q_proj_qparams: A.Buffer((2 * hidden_dim_pw,), "float32x64", scope=A.DDR),
            q_proj_w: A.Buffer((q_out_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            q_proj_dq: A.Buffer((1, 1, 2 * q_out_dim_pw), "float32x64", scope=A.DDR),
            k_proj_w: A.Buffer((kv_out_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            k_proj_dq: A.Buffer((1, 1, 2 * kv_out_dim_pw), "float32x64", scope=A.DDR),
            v_proj_w: A.Buffer((kv_out_dim_pw, hidden_dim), "int8x64", scope=A.DDR),
            v_proj_dq: A.Buffer((1, 1, 2 * kv_out_dim_pw), "float32x64", scope=A.DDR),
            q_norm_w: A.Buffer((head_dim_pw,), "float32x64", scope=A.DDR),
            q_norm_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            k_norm_w: A.Buffer((head_dim_pw,), "float32x64", scope=A.DDR),
            k_norm_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            k_rope_sin: A.Buffer((1, seq, rope_dim_pw), "float32x64", scope=A.DDR),
            k_rope_cos: A.Buffer((1, seq, rope_dim_pw), "float32x64", scope=A.DDR),
            q_rope_sin: A.Buffer((1, seq, rope_dim_pw), "float32x64", scope=A.DDR),
            q_rope_cos: A.Buffer((1, seq, rope_dim_pw), "float32x64", scope=A.DDR),
            k_cache_qparams: A.Buffer((2 * head_dim_pw,), "float32x64", scope=A.DDR),
            v_qparams: A.Buffer((2 * head_dim_pw,), "float16x64", scope=A.DDR),
            k_cache: A.Buffer((1, kv_heads_n, seq, head_dim_pw), "int8x64", scope=A.DDR),
            v_cache: A.Buffer((1, kv_heads_n, seq, head_dim_pw), "int8x64", scope=A.DDR),
            q_attn_qparams: A.Buffer((2 * head_dim_pw,), "float32x64", scope=A.DDR),
            sdpa_exp_lut: A.Buffer((2,), "float32x64", scope=A.DDR),
            sdpa_inv_lut: A.Buffer((2,), "float32x64", scope=A.DDR),
            sdpa_scores_dq_scale: A.Buffer((1, 1, 1, 1), "float32x64", scope=A.DDR),
            sdpa_weights_q_scale: A.Buffer((1, 1, 1, 1), "float32x64", scope=A.DDR),
            sdpa_output_dq_scale: A.Buffer((1, 1, 1, 1), "float32x64", scope=A.DDR),
            attn_mask: A.Buffer((1, 1, seq, seq // 64), "int8x64", scope=A.DDR),
            o_qparams: A.Buffer((2 * q_out_dim_pw,), "float16x64", scope=A.DDR),
            o_proj_w: A.Buffer((hidden_dim_pw, q_out_dim), "int8x64", scope=A.DDR),
            o_proj_dq: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
            residual_in: A.Buffer((1, seq, hidden_dim_pw), "float32x64", scope=A.DDR),
            rms2_consts: A.Buffer(_NORM_CONSTS_SHAPE, "float32x64", scope=A.DDR),
            gate_proj_qparams: A.Buffer((2 * hidden_dim_pw,), "float32x64", scope=A.DDR),
            silu_lut: A.Buffer((2,), "float32x64", scope=A.DDR),
            gate_up_proj_w: A.Buffer(
                (2 * intermediate_dim_pw, hidden_dim), "int8x64", scope=A.DDR
            ),
            mlp_dq_params: A.Buffer((1, 1, 6 * intermediate_dim_pw), "float32x64", scope=A.DDR),
            down_proj_w: A.Buffer(
                (hidden_dim_pw, intermediate_dim_pw * 64), "int8x64", scope=A.DDR
            ),
            down_dq_params: A.Buffer((1, 1, 2 * hidden_dim_pw), "float32x64", scope=A.DDR),
        ):  # noqa: F821
            w_zp = A.alloc_constant(np.zeros((1, 1, 1, 1, 64)), "float32x64", scope=A.DDR)
            q_zp = A.alloc_constant(np.zeros((1, 1, 1, 1, 64)), "float32x64", scope=A.DDR)
            v_zp = A.alloc_constant(np.zeros((1, 1, 1, 1, 64)), "float32x64", scope=A.DDR)
            qmin = A.alloc_constant(np.full((1, 1, 1, 1, 64), -128.0), "float32x64", scope=A.DDR)
            qmax = A.alloc_constant(np.full((1, 1, 1, 1, 64), 127.0), "float32x64", scope=A.DDR)

            qkv_q = hidden_norm_quant(
                hidden_states,
                rms1_consts,
                q_proj_qparams,
                norm_dims,
                ATTN_NORM_FOLD,
                cores=norm_cores,
            )
            q_heads, k_heads, v_heads = _head_projections(
                qkv_q,
                [q_proj_w, k_proj_w, v_proj_w],
                [q_proj_dq, k_proj_dq, v_proj_dq],
                qkv_reshapes,
                qkv_group_cores,
                # The q/k token bands read q/k/v only inside the cores' regions: unpinned, one
                # core's transposed k landed on another core's v before its transpose.
                pin_outputs=True,
            )
            trig_k = axol.core.concat(k_rope_sin, k_rope_cos, dim=2)
            trig_q = axol.core.concat(q_rope_sin, q_rope_cos, dim=2)
            k_update = norm_rope_quant(
                k_heads, k_norm_consts, k_norm_w, k_cache_qparams, trig_k, **nrq
            )
            v_update = quantize_activation(v_heads, v_qparams, (kv_heads_n, seq), head_dim_pw)
            k_out, v_out = update_kv_cache(k_update, v_update, k_cache, v_cache, seq_pos)
            q_attn = norm_rope_quant(
                q_heads, q_norm_consts, q_norm_w, q_attn_qparams, trig_q, **nrq
            )
            attn_out = axol.core.scaled_dot_product_attention(
                q_attn,
                k_out,
                v_out,
                sdpa_scores_dq_scale,
                sdpa_exp_lut,
                sdpa_inv_lut,
                sdpa_weights_q_scale,
                w_zp,
                qmin,
                qmax,
                sdpa_output_dq_scale,
                q_zp,
                v_zp,
                attn_mask,
                enable_gqa=True,
                use_newton_raphson=False,
                scale=1.0 / (layer.head_dim**0.5),
                neg_exp_method=ChainedLUTMethod.ADDITIVE,
                inv_method=ChainedLUTMethod.ADDITIVE,
                **sdpa_cores_kw,
            )
            attn_t = axol.core.transpose(attn_out, dims=(0, 2, 1, 3))
            attn_c = axol.core.dpu_cast(attn_t, output=BufferInfo(dtype="float16x64"))
            attn_flat = axol.atomic.reshape(attn_c, shape=(1, seq, q_out_dim_pw))
            o3 = quantize_activation(attn_flat, o_qparams, (seq,), q_out_dim_pw)
            residual = o_proj_residual(
                o3, o_proj_w, o_proj_dq, residual_in, seq, hidden_dim_pw, band_cores
            )
            A.output(
                mlp_tail(
                    residual,
                    rms2_consts,
                    gate_proj_qparams,
                    gate_up_proj_w,
                    mlp_dq_params,
                    silu_lut,
                    down_proj_w,
                    down_dq_params,
                    norm_dims,
                    cores,
                )
            )

    return Lfm3VlAttentionLayer


def regroup_raster(normed, cfg: "Lfm3VlVisionConfig"):
    """``(1, N, cb)`` raster tokens -> ``(N / 4, 4 cb)``, each 2x2 block one row.

    Row-major within the block, which is the checkpoint's merge order (see
    ``lfm3vl.fold_raster``, the torch twin). Called during tracing.
    """
    from axelera.compiler.alto import axol

    m = cfg.spatial_merge_size
    cb = cfg.hidden_size // 64
    blocks = axol.atomic.reshape(normed, shape=(cfg.grid_h // m, m, cfg.grid_w // m, m * cb))
    swapped = axol.core.transpose(blocks, dims=(0, 2, 1, 3))
    return axol.atomic.reshape(swapped, shape=(cfg.num_merged, cfg.merged_dim // 64))


def make_connector_kernel(cfg: "Lfm3VlVisionConfig", cores: int = 1):
    """LayerNorm -> 2x2 regroup -> GELU MLP: lfm2vl's plain connector, folding raster order."""
    from ..lfm2vl.vision_impl import _make_connector_plain

    return _make_connector_plain(
        cfg, cores, fold=lambda normed: regroup_raster(normed, cfg), hidden_dtype="float32x64"
    )


# --------------------------------------------------------------------------------------
# Parameter binding
# --------------------------------------------------------------------------------------

_VISION_LAYERS = "visual.blocks."


def vision_bundle(bundle, cfg: "Lfm3VlVisionConfig"):
    """The bundle narrowed to the tower's layers, renamed so the LFM2 packers find them.

    The packers select a layer by ``.layers.<i>.`` and read the head counts and the norm
    epsilon off ``host_scalars`` / ``config``; the decoder's own layers are dropped so the
    selection cannot reach them.
    """

    def tower(params: dict) -> dict:
        return {
            k.replace(_VISION_LAYERS, "visual.layers.", 1): v
            for k, v in params.items()
            if k.startswith(_VISION_LAYERS)
        }

    return replace(
        bundle,
        config=asdict(cfg.layer_config()),
        linear=tower(bundle.linear),
        sdpa=tower(bundle.sdpa),
        norm=tower(bundle.norm),
        lut_ranges=tower(bundle.lut_ranges),
        conv=tower(bundle.conv),
        host_scalars={
            "num_q_heads": cfg.num_heads,
            "head_dim": cfg.head_dim,
            "rms_eps": cfg.norm_eps,
        },
    )


def embed_buffers(bundle, cfg: "Lfm3VlVisionConfig", spec: dict) -> dict:
    """Patchifier (NK int8 + dequant table) and the embedding norm (weight + consts)."""
    from ...layout import pack
    from ..lfm2.optimized_impl import _dq_table, _nk
    from ..multicore_layer import norm_consts

    p = bundle.linear["visual.patchifier"]
    scalars = replace(bundle, host_scalars={"rms_eps": cfg.norm_eps})
    return {
        "patch_w": _nk(p["w"]),
        "patch_dq": _dq_table(p),
        "embed_norm_w": pack(bundle.norm["visual.embedding_norm"], spec["embed_norm_w"]),
        "embed_norm_consts": norm_consts(
            scalars,
            bundle.lut_ranges["visual.embedding_norm.inv_sqrt_range"],
            (cfg.hidden_size,),
            spec["embed_norm_consts"],
        ),
    }


# --------------------------------------------------------------------------------------
# Host tables
# --------------------------------------------------------------------------------------


def rope_tables(cfg: "Lfm3VlVisionConfig"):
    """(1, N, rope_dim_pw, 64) cos/sin in the LFM2 attention kernel's design-P layout."""
    from ..llama.naive_impl import _design_p_dims
    from .lfm3vl import axial_angles

    d = _design_p_dims(cfg.head_dim)
    angles = axial_angles(cfg)  # (N, head_dim // 2)
    half = angles.shape[1]
    cos = np.zeros((1, cfg.num_patches, d["rope_dim_pw"], 64), np.float32)
    sin = np.zeros_like(cos)
    flat_cos, flat_sin = np.cos(angles), np.sin(angles)
    for b in range(d["rope_dim_pw"]):
        lo, hi = b * 64, min((b + 1) * 64, half)
        cos[0, :, b, : hi - lo] = flat_cos[:, lo:hi]
        sin[0, :, b, : hi - lo] = flat_sin[:, lo:hi]
    return cos, sin


def host_inputs(cfg: "Lfm3VlVisionConfig", mask_shape) -> dict:
    """The per-call constants of the compiled grid: RoPE tables, the all-zero mask, slot 0."""
    from ...host_inputs import make_seq_pos

    cos, sin = rope_tables(cfg)
    return {
        "q_rope_cos": cos,
        "q_rope_sin": sin,
        "k_rope_cos": cos,
        "k_rope_sin": sin,
        "attn_mask": np.zeros(tuple(mask_shape), np.int8),
        "seq_pos": make_seq_pos(_SEQ_POS, rows=1),
    }


#: The attention kind's host inputs, as the LFM2 attention layer kernel names them.
_ATTN_INPUTS = frozenset(
    {"attn_mask", "seq_pos", "q_rope_cos", "q_rope_sin", "k_rope_cos", "k_rope_sin"}
)


# --------------------------------------------------------------------------------------
# Graph authoring + device driver
# --------------------------------------------------------------------------------------


def build_vision_graph(
    model: "Lfm3VlVisionModel",
    bundle,
    out_dir,
    *,
    target=None,
    cores: int = 1,
    generation: str = DEFAULT_GENERATION,
    target_control_ir: bool = False,
):
    """Author the whole tower as one graph: embed -> layers -> connector.

    ``bundle`` is the joint quantized bundle (the tower's layers are read out of it);
    ``model`` is the calibrated tower, for the connector and the pixel scale.
    Returns (out_dir, specs).
    """
    from ...graph_descriptor import KindContract, author_graph_model, kind_symbol
    from ...layout import extract_layer_buffer_spec
    from ..lfm2.optimized_impl import attention_layer_buffers, conv_layer_buffers
    from ..lfm2vl.vision_impl import compile_kernel, connector_buffers

    out_dir = Path(out_dir)
    cfg = model.config

    def _compile(name, module, promote=True):
        model_json, atex = compile_kernel(
            module,
            out_dir / f"_{name}",
            target=target,
            cores=cores,
            promote=promote,
            generation=generation,
            target_control_ir=target_control_ir,
            kernel_name=kind_symbol("encode", name),
        )
        return atex, extract_layer_buffer_spec(model_json)

    embed_atex, embed_spec = _compile("embed", make_embed_kernel(cfg, cores))
    attn_atex, attn_spec = _compile("attn", make_attention_layer_kernel(cfg, cores))
    conv_atex, conv_spec = _compile("conv", make_conv_layer_kernel(cfg, cores))
    merge_atex, merge_spec = _compile("connector", make_connector_kernel(cfg, cores))
    kernel_atex = {
        ("encode", "embed"): embed_atex,
        ("encode", "attn"): attn_atex,
        ("encode", "conv"): conv_atex,
        ("encode", "connector"): merge_atex,
    }
    contracts = {
        "embed": KindContract(shared_inputs=frozenset({"patches"}), state=frozenset()),
        "attn": KindContract(shared_inputs=_ATTN_INPUTS, state=frozenset({"k_out", "v_out"})),
        "conv": KindContract(shared_inputs=frozenset(), state=frozenset()),
        "connector": KindContract(shared_inputs=frozenset(), state=frozenset()),
    }
    layer_kinds = ["conv" if t == "conv" else "attn" for t in cfg.layer_types]
    kinds = ["embed", *layer_kinds, "connector"]

    tower = vision_bundle(bundle, cfg)
    buffers = {0: embed_buffers(bundle, cfg, embed_spec)}
    for i, kind in enumerate(layer_kinds):
        pack = conv_layer_buffers if kind == "conv" else attention_layer_buffers
        buffers[1 + i] = pack(tower, conv_spec if kind == "conv" else attn_spec, i)
    buffers[len(kinds) - 1] = connector_buffers(model.connector, merge_spec)

    author_graph_model(
        out_dir,
        "lfm3vl_vision",
        kernel_atex,
        kinds,
        contracts,
        buffers,
        threaded_inputs=frozenset({"hidden_states", "residual_in"}),
        generation=str(generation).lower(),
        target_control_ir=target_control_ir,
    )
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "config": asdict(cfg),
                "patch_scale": float(model.patchifier.act_observer.qparams()[0].reshape(-1)[0]),
                "mask_shape": list(attn_spec["attn_mask"][0]),
                "generation": str(generation).upper(),
                "cores": int(cores),
            },
            indent=2,
        )
    )
    return out_dir, {"embed": embed_spec, "attn": attn_spec, "conv": conv_spec}


class Lfm3VlVisionDevice:
    """The compiled tower: raster patches -> image embeddings, one dispatch per picture."""

    @classmethod
    def load(cls, graph_dir, *, share_from=None, generation=DEFAULT_GENERATION):
        """Reload a compiled tower (graph + meta.json) with no torch model."""
        from ...generate import RuntimeModel
        from .lfm3vl import Lfm3VlVisionConfig

        meta = json.loads((Path(graph_dir) / "meta.json").read_text())
        self = cls.__new__(cls)
        self.graph_dir = Path(graph_dir)
        self.config = Lfm3VlVisionConfig(**meta["config"])
        self.generation = str(generation).upper()
        self.patch_scale = float(meta["patch_scale"])
        self._inputs = host_inputs(self.config, meta["mask_shape"])
        self.runtime = RuntimeModel(self.graph_dir / "model.json", share_from=share_from)
        #: (dispatches, seconds) of the last encode; nothing encoded yet.
        self.last_encode = (0, 0.0)
        return self

    def quantize_patches(self, patches) -> np.ndarray:
        """One picture's raster patches -> (1, num_patches, patch_dim / 64, 64) int8."""
        cfg = self.config
        values = np.asarray(patches, dtype=np.float32)
        if values.shape != (cfg.num_patches, cfg.patch_dim):
            raise ValueError(
                f"expected {(cfg.num_patches, cfg.patch_dim)} patches; got {values.shape}"
            )
        # In place in one scratch buffer: a fresh 6 MB temporary per step cost more than the
        # arithmetic, the host running at a low clock right after a device call.
        scratch = np.divide(values, self.patch_scale, out=self._scratch(values.shape))
        np.rint(scratch, out=scratch)
        np.clip(scratch, -127, 127, out=scratch)
        return scratch.astype(np.int8).reshape(1, cfg.num_patches, cfg.patch_dim // 64, 64)

    def _scratch(self, shape) -> np.ndarray:
        buf = getattr(self, "_quant_scratch", None)
        if buf is None or buf.shape != shape:
            buf = self._quant_scratch = np.empty(shape, np.float32)
        return buf

    def encode(self, patches) -> np.ndarray:
        """``(n * num_patches, patch_dim)`` patches -> ``(n * num_merged, out_hidden)``."""
        cfg = self.config
        rows = np.asarray(patches)
        if rows.shape[0] % cfg.num_patches:
            raise ValueError(f"{rows.shape[0]} patch rows is not a whole number of pictures")
        per_image = []
        started = perf_counter()
        for start in range(0, rows.shape[0], cfg.num_patches):
            out = self.runtime.run(
                "encode",
                {
                    **self._inputs,
                    "patches": self.quantize_patches(rows[start : start + cfg.num_patches]),
                },
            )
            out = out[0] if isinstance(out, list) else out
            per_image.append(np.asarray(out).reshape(-1, cfg.out_hidden_size)[: cfg.num_merged])
        self.last_encode = (len(per_image), perf_counter() - started)
        return np.concatenate(per_image, axis=0)
