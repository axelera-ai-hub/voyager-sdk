# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Fused Ministral 3 vision tower in alto script: patch embed -> 24 blocks -> projector.

The whole Pixtral tower is authored as ONE device graph and runs in a single dispatch per
picture: flattened int8 patches in, merged image embeddings out. Only the processor's
normalization, the int8 patch quantize and an output slice stay on the host.

A Pixtral block is a Llama decoder layer with bidirectional attention, so the block kernel
is the decoder's datapath with three substitutions:

  * **2-D RoPE, at lane granularity.** ``axol.core.rope`` rotates on PWORD blocks and so
    needs head_dim >= 128; this tower's head_dim is 64, so the rotation is a lane swizzle::

        y = x * cos + swizzle(x, lane j <- lane (j + 32) % 64) * (sign * sin)

    with ``sign`` (-1 low half, +1 high half) folded into the sin table on the host.
    cos/sin are compile-time constants because the patch grid is pinned by the config.
  * **no KV cache**: the mask is a padding mask over the token axis.
  * **RMSNorm and a SwiGLU MLP**: ``rms_norm_dpu_reduce`` with the next matmul's quantize
    fused in, and the decoder's fused gate||up SwiGLU.

``ln_pre`` runs in the patch-embed kernel. The projector is its own kernel: an RMSNorm at
vision width, the 2x2 merge as a free reshape (the host permuted the patch rows into
merge-block order, see ministral3.merge_block_order), then merging_layer -> linear_1 ->
GELU -> linear_2 into the decoder's hidden size.
"""

# flake8: noqa: F821  # A.Buffer dtype-string annotations look like F821 names
#
# NB: no `from __future__ import annotations` here. TVMScript reads a prim_func's parameter
# annotations at runtime, and PEP 563 would hand it strings instead of the A.Buffer objects
# it parses.

from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from ...export import export_linear_quant_params, export_lut_ranges, export_sdpa_quant_params
from ...layout import extract_layer_buffer_spec, fit_lut, pack

if TYPE_CHECKING:
    from .ministral3 import Ministral3Config, Ministral3VisionConfig, Ministral3VisionModel

PWORD = 64
#: The inter-block residual stream (and the q/k projections feeding RoPE) is fp16; the DPU
#: computes in float18 regardless.
_HIDDEN_DTYPE = "float16x64"
#: `MINISTRAL3_QPARAM_FP16=1` carries the activation-quantize params as fp16 (off by
#: default). Quantize params only: dequant tables and LUT coefficients overflow fp16.
_QPARAM_FP16 = os.environ.get("MINISTRAL3_QPARAM_FP16", "0") == "1"
_QP = "float16x64" if _QPARAM_FP16 else "float32x64"
#: int8 mask fill for padded key columns: exp-negligible after score scaling.
_MASK_NEG = -127
#: Chained-LUT lengths. Must match the torch reference's (QuantSDPA's exp_n_luts /
#: reciprocal_n_luts).
_SDPA_EXP_NLUTS = 2
_SDPA_INV_NLUTS = 2
_NORM_NLUTS = 2
_GELU_NLUTS = 1
_SILU_NLUTS = 2


def _fit_cores(blocks: int, cores: int | None) -> int:
    """The largest core count up to `cores` that divides `blocks` evenly.

    An N-shard writes a contiguous split output, which cannot be ragged.
    """
    return max(c for c in range(1, int(cores or 1) + 1) if blocks % c == 0)


def _mshard_cores(rows: int, cores: int | None) -> int | None:
    """Core count for an M-shard over `rows`, or None when it cannot split evenly."""
    n = int(cores or 1)
    return n if n > 1 and rows >= n and rows % n == 0 else None


def rotate_half_perm(head_dim: int) -> np.ndarray:
    """The swizzle weight for ``out[j] = in[(j + head_dim/2) % head_dim]``.

    Combined with the sign folded into the sin table this is exactly
    ``rotate_half([x1, x2]) = [-x2, x1]`` within one PWORD.
    """
    perm = np.zeros((head_dim, head_dim), dtype=np.int8)
    for j in range(head_dim):
        perm[j, (j + head_dim // 2) % head_dim] = 1
    return perm


def rope_constants(cfg: "Ministral3VisionConfig") -> tuple[np.ndarray, np.ndarray]:
    """(cos, sin*sign) baked into the block kernel, shaped (1, seq, head_dim/64, 64).

    Padded token rows get the identity rotation (cos=1, sin=0), which keeps them finite.
    """
    from .ministral3 import vision_rope_cos_sin

    cos, sin = vision_rope_cos_sin(cfg)  # (num_patches, head_dim)
    head_dim = cfg.head_dim
    sign = np.concatenate([-np.ones(head_dim // 2), np.ones(head_dim // 2)]).astype(np.float32)
    cos_pad = np.ones((cfg.seq_len, head_dim), dtype=np.float32)
    sin_pad = np.zeros((cfg.seq_len, head_dim), dtype=np.float32)
    cos_pad[: cfg.num_patches] = cos.numpy()
    sin_pad[: cfg.num_patches] = sin.numpy() * sign
    blocks = head_dim // PWORD or 1
    return (
        cos_pad.reshape(1, cfg.seq_len, blocks, PWORD),
        sin_pad.reshape(1, cfg.seq_len, blocks, PWORD),
    )


# --------------------------------------------------------------------------------------
# Kernels
#
# The helpers below are plain Python called from a prim_func body, so they run during
# tracing and keep branches and reshape chains out of the TVMScript parser.
# --------------------------------------------------------------------------------------


def _pad_tokens(hidden, n_pad: int, hidden_pw: int, dtype: str = _HIDDEN_DTYPE):
    """Append n_pad zero rows so the token axis is a PWORD multiple (no-op when aligned).

    ``dtype`` must be the activation's own: concat does not mix dtypes.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A

    if not n_pad:
        return hidden
    zpad = A.alloc_constant(np.zeros((1, n_pad, hidden_pw, 64)), dtype, scope=A.DDR)
    return axol.core.concat(hidden, zpad, dim=1)


def _to_heads(x, seq: int, heads: int, head_dim_pw: int):
    """(1, seq, width_pw) -> (1, heads, seq, head_dim_pw), head-major."""
    from axelera.compiler.alto import axol

    return axol.core.transpose(
        axol.atomic.reshape(x, shape=(1, seq, heads, head_dim_pw)), dims=(0, 2, 1, 3)
    )


def _make_rope(cfg: "Ministral3VisionConfig"):
    """This tower's 2-D RoPE as an ``apply(x)`` built at kernel-build time.

    The constants are allocated on first use (inside the prim_func body) and shared by q
    and k.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A

    cos_np, sin_np = rope_constants(cfg)
    perm = rotate_half_perm(cfg.head_dim)
    tables: dict = {}

    def apply(x):
        if not tables:
            tables["cos"] = A.alloc_constant(cos_np, "float32x64", scope=A.DDR)
            tables["sin"] = A.alloc_constant(sin_np, "float32x64", scope=A.DDR)
        rotated = axol.core.swizzle(x, perm)
        return axol.core.add(
            axol.core.mul(x, tables["cos"]), axol.core.mul(rotated, tables["sin"])
        )

    return apply


def _row_bands(rows: int, parts: int) -> list[tuple[int, int]]:
    """Split ``rows`` into ``parts`` contiguous, as-even-as-possible (lo, hi) bands."""
    base, extra = divmod(rows, parts)
    bands, lo = [], 0
    for i in range(parts):
        hi = lo + base + (1 if i < extra else 0)
        bands.append((lo, hi))
        lo = hi
    return bands


def _rms_norm_mshard(
    x,
    consts,
    *,
    normalized_shape,
    cores,
    m_axis=1,
    weight_buffer=None,
    quant_params=None,
    output_dtype=None,
):
    """``rms_norm_dpu_reduce`` with the row axis split across ``cores``.

    The reduction is per row, so each core normalises a contiguous band of ``m_axis`` with
    no cross-core reduction. ``cores`` in {None, one id} is one unpinned call. Kept here
    rather than in ``ops/``, which is the imported compiler-team toolkit.
    """
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.common import BufferInfo

    from ...ops.quantized_matmul_activation import slice_n
    from ...ops.rms_norm_dpu_reduce import rms_norm_dpu_reduce

    core_ids = tuple(int(c) for c in cores) if cores is not None else ()
    out_dtype = output_dtype or ("int8x64" if quant_params is not None else x.dtype)
    kw = dict(
        normalized_shape=normalized_shape,
        weight_buffer=weight_buffer,
        quant_params=quant_params,
        invsqrt_method="additive",
    )
    if len(core_ids) <= 1:
        return rms_norm_dpu_reduce(x, consts, output=BufferInfo(dtype=out_dtype), **kw)

    out = A.alloc_buffer(tuple(int(s) for s in x.shape), dtype=out_dtype, scope=x.scope())
    for i, (lo, hi) in enumerate(_row_bands(int(x.shape[m_axis]), len(core_ids))):
        with A.AICore(core=core_ids[i]):
            A.barrier(*core_ids)
            rms_norm_dpu_reduce(
                slice_n(x, m_axis, lo, hi),
                consts,
                output=slice_n(out, m_axis, lo, hi),
                force_tiled=True,
                **kw,
            )
            A.barrier(*core_ids)
    return out


def _norm_quant(x, consts, weight, qparams, *, width: int, cores):
    """RMSNorm over the vision hidden dim with the next matmul's int8 quantize fused in.

    Vision hidden (1024, 16 D blocks) fits the DPU register file, so this is the
    single-pass dpu_reduce norm. ``consts`` is the op's packed init_consts (LUT rows, 1/D,
    eps; see `_norm_consts`).
    """
    return _rms_norm_mshard(
        x,
        consts,
        normalized_shape=(width,),
        cores=cores,
        weight_buffer=weight,
        quant_params=qparams,
        output_dtype="int8x64",
    )


def make_vision_embed_kernel(cfg: "Ministral3VisionConfig", cores: int = 1):
    """Patch projection + ln_pre: int8 patches -> the tower's initial hidden state.

    The patch convolution has stride == kernel, so it is one dense matmul over each patch's
    C*P*P features (the layout ``ministral3.patch_rows`` produces). The 588-wide feature
    axis is zero-padded to 640 on both sides of the contraction.

    The padding rows are appended after ``ln_pre``, so no row of zeros reaches the
    inverse-sqrt LUT.
    """
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.common import BufferInfo

    from ...ops.quantized_matmul_activation import quantized_matmul_activation_multicore

    hidden, hidden_pw = cfg.hidden_size, cfg.hidden_size // PWORD
    k_pw = cfg.padded_patch_dim // PWORD
    n_patches, seq = cfg.num_patches, cfg.seq_len
    n_pad = seq - n_patches
    # The projection N-shards over its output blocks; the norm M-shards over patch rows.
    proj_cores = _fit_cores(hidden_pw, cores)
    norm_cores = _mshard_cores(n_patches, cores)
    norm_core_ids = tuple(range(norm_cores)) if norm_cores else None

    @A.ir_module
    class Ministral3VisionEmbed:
        @A.prim_func
        def main(
            patches: A.Buffer((1, n_patches, k_pw), "int8x64", scope=A.DDR),
            patch_w: A.Buffer((hidden_pw, cfg.padded_patch_dim), "int8x64", scope=A.DDR),  # NK
            patch_dq: A.Buffer((1, 1, 2 * hidden_pw), "float32x64", scope=A.DDR),  # [dz, ds]
            ln_pre_w: A.Buffer((hidden_pw,), "float32x64", scope=A.DDR),  # D-major
            ln_pre_consts: A.Buffer((_NORM_NLUTS + 2,), "float32x64", scope=A.DDR),
        ):  # noqa: F821
            embedded = quantized_matmul_activation_multicore(
                patches,
                patch_w,
                patch_dq,
                cores=proj_cores,
                output=BufferInfo(dtype="float32x64"),
            )
            normed = _rms_norm_mshard(
                embedded,
                ln_pre_consts,
                normalized_shape=(hidden,),
                cores=norm_core_ids,
                weight_buffer=ln_pre_w,
                output_dtype=_HIDDEN_DTYPE,
            )
            A.output(_pad_tokens(normed, n_pad, hidden_pw))

    return Ministral3VisionEmbed


def make_vision_block_kernel(cfg: "Ministral3VisionConfig", cores: int = 1):
    """One fused Pixtral encoder block (RMSNorm -> 2-D RoPE attention -> SwiGLU).

    The fusions are the decoder layer's: each RMSNorm emits int8, v's SDPA-input quantize
    is fused into its projection, o_proj's into SDPA's P@V write, and the MLP is one
    gate||up matmul with SiLU and down's input quantize fused. q/k reach RoPE in fp16 and
    are quantized after the rotation with the per-head-dim SDPA scales.

    Sharding, when ``cores`` > 1: SDPA head-shards, both norms M-shard, o_proj M-shards
    with the residual add banded into the per-core tail, and the gate||up matmul's split
    output feeds an N-sharded down_proj as split K.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.common import BufferInfo
    from axelera.compiler.alto.axol.utils.lut_chain import ChainedLUTMethod

    from ...ops.fused_gate_up_swiglu import fused_gate_up_swiglu
    from ...ops.mshard_matmul_residual import mshard_matmul_residual
    from ...ops.quantized_matmul_activation import (
        quantized_matmul_activation,
        quantized_matmul_activation_multicore,
    )

    hidden, head_dim = cfg.hidden_size, cfg.head_dim
    heads = cfg.num_attention_heads
    width = cfg.head_count_dim  # heads * head_dim
    inter = cfg.intermediate_size
    hidden_pw, width_pw, inter_pw = hidden // PWORD, width // PWORD, inter // PWORD
    head_dim_pw = head_dim // PWORD or 1
    seq = cfg.seq_len
    ctx_blocks = seq // PWORD
    rope = _make_rope(cfg)

    multicore = bool(cores and cores > 1)
    sdpa_kw = {"cores": cores} if multicore else {}
    norm_cores = tuple(range(int(cores))) if multicore else None
    # The fused SwiGLU tolerates an uneven split, so it takes the raw core count.
    gu_kw = {"cores": int(cores)} if multicore else {}
    # down_proj N-shards over its output blocks (a contiguous band each), which needs an
    # even split; o_proj M-shards its rows with the residual add banded into the tail.
    down_matmul = (
        quantized_matmul_activation_multicore if multicore else quantized_matmul_activation
    )
    down_kw = {"cores": _fit_cores(hidden_pw, cores)} if multicore else {}
    ms_cores = _mshard_cores(seq, cores)

    @A.ir_module
    class Ministral3VisionBlockFused:
        @A.prim_func
        def main(
            hidden_states: A.Buffer((1, seq, hidden_pw), _HIDDEN_DTYPE, scope=A.DDR),
            attn_norm_w: A.Buffer((hidden_pw,), "float32x64", scope=A.DDR),  # D-major
            attn_norm_consts: A.Buffer((_NORM_NLUTS + 2,), "float32x64", scope=A.DDR),
            # q/k/v share one SmoothQuant group, so one interleaved [scale, zp] per channel.
            qkv_qparams: A.Buffer((2 * hidden_pw,), _QP, scope=A.DDR),
            q_proj_w: A.Buffer((width_pw, hidden), "int8x64", scope=A.DDR),  # NK
            q_proj_dq: A.Buffer((1, 1, 2 * width_pw), "float32x64", scope=A.DDR),
            k_proj_w: A.Buffer((width_pw, hidden), "int8x64", scope=A.DDR),
            k_proj_dq: A.Buffer((1, 1, 2 * width_pw), "float32x64", scope=A.DDR),
            v_proj_w: A.Buffer((width_pw, hidden), "int8x64", scope=A.DDR),
            # 4-wide [dz, ds, q_scale, q_zp]: v's SDPA-input quantize is fused into its write.
            v_proj_dq: A.Buffer((1, 1, 4 * width_pw), "float32x64", scope=A.DDR),
            # Post-RoPE SDPA input scales (per head-dim, zero-pinned).
            q_attn_qs: A.Buffer((1, 1, 1, head_dim_pw), "float32x64", scope=A.DDR),
            k_attn_qs: A.Buffer((1, 1, 1, head_dim_pw), "float32x64", scope=A.DDR),
            sdpa_exp_lut: A.Buffer((_SDPA_EXP_NLUTS,), "float32x64", scope=A.DDR),
            sdpa_inv_lut: A.Buffer((_SDPA_INV_NLUTS,), "float32x64", scope=A.DDR),
            sdpa_scores_dq_scale: A.Buffer((1, 1, 1, 1), "float32x64", scope=A.DDR),
            sdpa_weights_q_scale: A.Buffer((1, 1, 1, 1), "float32x64", scope=A.DDR),
            sdpa_output_dq_scale: A.Buffer((1, 1, 1, 1), "float32x64", scope=A.DDR),
            # 1-head-broadcast int8 padding mask ({0, -127}) over the padded token axis.
            attn_mask: A.Buffer((1, 1, seq, ctx_blocks), "int8x64", scope=A.DDR),
            o_proj_qparams: A.Buffer((2 * width_pw,), _QP, scope=A.DDR),
            o_proj_w: A.Buffer((hidden_pw, width), "int8x64", scope=A.DDR),
            o_proj_dq: A.Buffer((1, 1, 2 * hidden_pw), "float32x64", scope=A.DDR),
            ffn_norm_w: A.Buffer((hidden_pw,), "float32x64", scope=A.DDR),
            ffn_norm_consts: A.Buffer((_NORM_NLUTS + 2,), "float32x64", scope=A.DDR),
            gate_qparams: A.Buffer((2 * hidden_pw,), _QP, scope=A.DDR),
            silu_lut: A.Buffer((_SILU_NLUTS,), "float32x64", scope=A.DDR),
            # Composed gate||up weight (NK, block-interleaved) for the fused SwiGLU op.
            gate_up_proj_w: A.Buffer((2 * inter_pw, hidden), "int8x64", scope=A.DDR),
            # [gate_dz, gate_ds, up_dz, up_ds, down_qs, down_qz] per intermediate channel.
            mlp_dq_params: A.Buffer((1, 1, 6 * inter_pw), "float32x64", scope=A.DDR),
            down_proj_w: A.Buffer((hidden_pw, inter), "int8x64", scope=A.DDR),
            down_dq_params: A.Buffer((1, 1, 2 * hidden_pw), "float32x64", scope=A.DDR),
        ):  # noqa: F821
            # SDPA zero points are pinned to 0 (q/k/v and the softmax weights are all
            # symmetric); the int8 range bounds are constants too.
            w_zp = A.alloc_constant(np.zeros((1, 1, 1, 1, 64)), "float32x64", scope=A.DDR)
            q_zp = A.alloc_constant(np.zeros((1, 1, 1, 1, 64)), "float32x64", scope=A.DDR)
            v_zp = A.alloc_constant(np.zeros((1, 1, 1, 1, 64)), "float32x64", scope=A.DDR)
            w_qmin = A.alloc_constant(np.full((1, 1, 1, 1, 64), -128.0), "float32x64", scope=A.DDR)
            w_qmax = A.alloc_constant(np.full((1, 1, 1, 1, 64), 127.0), "float32x64", scope=A.DDR)

            # --- Attention: RMSNorm (+ fused int8 quantize) -> q/k/v -> RoPE -> SDPA.
            qkv_q = _norm_quant(
                hidden_states,
                attn_norm_consts,
                attn_norm_w,
                qkv_qparams,
                width=hidden,
                cores=norm_cores,
            )
            q = quantized_matmul_activation(
                qkv_q, q_proj_w, q_proj_dq, output=BufferInfo(dtype=_HIDDEN_DTYPE)
            )
            k = quantized_matmul_activation(
                qkv_q, k_proj_w, k_proj_dq, output=BufferInfo(dtype=_HIDDEN_DTYPE)
            )
            v8 = quantized_matmul_activation(
                qkv_q,
                v_proj_w,
                v_proj_dq,
                fuse_output_quant=True,
                output=BufferInfo(dtype="int8x64"),
            )

            q_rope = rope(_to_heads(q, seq, heads, head_dim_pw))
            k_rope = rope(_to_heads(k, seq, heads, head_dim_pw))
            # SDPA input quantize (zero-pinned, so a scale only).
            q8 = axol.core.dpu_cast(
                axol.core.mul(q_rope, q_attn_qs), output=BufferInfo(dtype="int8x64")
            )
            k8 = axol.core.dpu_cast(
                axol.core.mul(k_rope, k_attn_qs), output=BufferInfo(dtype="int8x64")
            )

            attn = axol.core.scaled_dot_product_attention(
                q8,
                k8,
                _to_heads(v8, seq, heads, head_dim_pw),
                sdpa_scores_dq_scale,
                sdpa_exp_lut,
                sdpa_inv_lut,
                sdpa_weights_q_scale,
                w_zp,
                w_qmin,
                w_qmax,
                sdpa_output_dq_scale,
                q_zp,
                v_zp,
                attn_mask,
                is_causal=False,  # bidirectional: every patch sees every real patch
                enable_gqa=False,
                use_newton_raphson=False,
                scale=1.0 / (head_dim**0.5),
                neg_exp_method=ChainedLUTMethod.ADDITIVE,
                inv_method=ChainedLUTMethod.ADDITIVE,
                # Fuse o_proj's input quantize into P@V so the head transpose moves int8.
                attention_output_quantizer=o_proj_qparams,
                **sdpa_kw,
            )
            attn_flat = axol.atomic.reshape(
                axol.core.transpose(attn, dims=(0, 2, 1, 3)), shape=(1, seq, width_pw)
            )
            # o_proj + the residual add, M-sharded when multicore (each core does its own
            # row band and its banded add); a plain matmul + add on one core.
            res1 = mshard_matmul_residual(
                attn_flat,
                o_proj_w,
                o_proj_dq,
                hidden_states,
                seq=seq,
                n_blocks=hidden_pw,
                cores=(ms_cores or 1),
                matrix_a_is_split=False,
                resid_dtype=_HIDDEN_DTYPE,
                out_dtype=_HIDDEN_DTYPE,
            )

            # --- MLP: RMSNorm (+ fused quantize) -> gate||up + SwiGLU -> down -> residual.
            gu_q = _norm_quant(
                res1,
                ffn_norm_consts,
                ffn_norm_w,
                gate_qparams,
                width=hidden,
                cores=norm_cores,
            )
            mlp_split = fused_gate_up_swiglu(
                gu_q, gate_up_proj_w, mlp_dq_params, luts=silu_lut, **gu_kw
            )
            # down_proj N-shards and reads the SwiGLU's split output as split K, then a plain
            # residual add. Not M-sharded like o_proj: the split output carries the tile
            # axis inside the batch dims ((1, tiles, M, band)), so a row slice would cut
            # the tiles.
            d6 = down_matmul(
                mlp_split,
                down_proj_w,
                down_dq_params,
                matrix_a_is_split=True,
                output=BufferInfo(dtype=_HIDDEN_DTYPE),
                **down_kw,
            )
            A.output(axol.core.add(res1, d6, output=BufferInfo(dtype=_HIDDEN_DTYPE)))

    return Ministral3VisionBlockFused


def make_vision_project_kernel(config: "Ministral3Config", cores: int = 1):
    """The projector: RMSNorm -> 2x2 merge -> merging_layer -> linear_1 -> GELU -> linear_2.

    The patch rows arrive in merge-block order, so the 2x2 merge is a pure reshape;
    ``merging_layer``'s input columns are permuted to match at load time
    (ministral3.merge_column_order).

    The RMSNorm runs at vision width and writes float; the int8 quantize is a separate pass
    at merged width because merging_layer's per-channel scales span all merged channels.
    All three matmuls N-shard, and linear_1's split output feeds linear_2 as split K.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.common import BufferInfo

    from ...ops.quantize import quantize
    from ...ops.quantized_matmul_activation import quantized_matmul_activation_multicore

    vision, text = config.vision, config.text
    hidden, hidden_pw = vision.hidden_size, vision.hidden_size // PWORD
    merged_dim, merged_pw = vision.merged_dim, vision.merged_dim // PWORD
    out_dim, out_pw = text.hidden_size, text.hidden_size // PWORD
    seq, merged_seq = vision.seq_len, vision.merged_seq
    norm_cores = tuple(range(int(cores))) if cores and cores > 1 else None
    merge_cores = _fit_cores(hidden_pw, cores)
    # linear_2 reads linear_1's split output, so the pair shares one core count.
    fc_cores = _fit_cores(out_pw, cores)
    fc1_split = fc_cores > 1

    @A.ir_module
    class Ministral3VisionProject:
        @A.prim_func
        def main(
            hidden_states: A.Buffer((1, seq, hidden_pw), _HIDDEN_DTYPE, scope=A.DDR),
            pnorm_w: A.Buffer((hidden_pw,), "float32x64", scope=A.DDR),  # D-major
            pnorm_consts: A.Buffer((_NORM_NLUTS + 2,), "float32x64", scope=A.DDR),
            # [scale, zp] per MERGED channel.
            merge_qparams: A.Buffer((2 * merged_pw,), _QP, scope=A.DDR),
            merge_w: A.Buffer((hidden_pw, merged_dim), "int8x64", scope=A.DDR),  # NK
            merge_dq: A.Buffer((1, 1, 2 * hidden_pw), "float32x64", scope=A.DDR),
            fc1_qparams: A.Buffer((2 * hidden_pw,), _QP, scope=A.DDR),
            fc1_w: A.Buffer((out_pw, hidden), "int8x64", scope=A.DDR),
            # 4-wide [dz, ds, fc2_in_scale, fc2_in_zp]: dequant + GELU + linear_2's input
            # quantize fused into linear_1's write.
            fc1_dq: A.Buffer((1, 1, 4 * out_pw), "float32x64", scope=A.DDR),
            gelu_lut: A.Buffer((_GELU_NLUTS,), "float32x64", scope=A.DDR),
            fc2_w: A.Buffer((out_pw, out_dim), "int8x64", scope=A.DDR),
            fc2_dq: A.Buffer((1, 1, 2 * out_pw), "float32x64", scope=A.DDR),
        ):  # noqa: F821
            normed = _rms_norm_mshard(
                hidden_states,
                pnorm_consts,
                normalized_shape=(hidden,),
                cores=norm_cores,
                weight_buffer=pnorm_w,
                output_dtype=_HIDDEN_DTYPE,
            )
            # The 2x2 merge: four adjacent rows become one merged row (a free view).
            merged = axol.atomic.reshape(normed, shape=(merged_seq, merged_pw))
            merged_q = quantize(merged, merge_qparams)
            fused = quantized_matmul_activation_multicore(
                merged_q,
                merge_w,
                merge_dq,
                cores=merge_cores,
                output=BufferInfo(dtype=_HIDDEN_DTYPE),
            )
            fc1_in = quantize(fused, fc1_qparams)
            h1 = quantized_matmul_activation_multicore(
                fc1_in,
                fc1_w,
                fc1_dq,
                cores=fc_cores,
                luts=gelu_lut,
                fuse_output_quant=True,
                split_output=fc1_split,
                output=BufferInfo(dtype="int8x64"),
            )
            A.output(
                quantized_matmul_activation_multicore(
                    h1,
                    fc2_w,
                    fc2_dq,
                    cores=fc_cores,
                    matrix_a_is_split=fc1_split,
                    output=BufferInfo(dtype="float32x64"),
                )
            )

    return Ministral3VisionProject


# --------------------------------------------------------------------------------------
# Parameter binding
# --------------------------------------------------------------------------------------


def _nk(weight: torch.Tensor) -> torch.Tensor:
    """[out, in] int8 -> NK (out//64, in, 64), the layout core.matmul(b_transposed) wants."""
    out, inn = weight.shape
    return weight.reshape(out // PWORD, PWORD, inn).permute(0, 2, 1).contiguous().to(torch.int8)


def _interleave(*channels) -> torch.Tensor:
    """Interleave per-channel vectors on the channel axis: [a0, b0, a1, b1, ...].

    Each is first laid out (C,) -> (C//64, 64): one per-channel value per PWORD lane.
    """
    packed = [
        torch.as_tensor(c).to(torch.float32).reshape(-1, PWORD).contiguous() for c in channels
    ]
    stride = len(packed)
    out = torch.empty((stride * packed[0].shape[0], PWORD), dtype=torch.float32)
    for i, part in enumerate(packed):
        out[i::stride] = part
    return out


def _channels(values, width: int) -> torch.Tensor:
    """A per-output-channel vector, broadcast from a per-tensor scalar if that is what it is."""
    t = torch.as_tensor(values).to(torch.float32).reshape(-1)
    return t if t.numel() == width else t.expand(width).contiguous()


def _pad_axis(t: torch.Tensor, axis: int, width: int) -> torch.Tensor:
    """Zero-pad the tail of `axis` out to `width` (identity if already that wide)."""
    if t.shape[axis] == width:
        return t
    shape = list(t.shape)
    shape[axis] = width - t.shape[axis]
    return torch.cat([t, torch.zeros(shape, dtype=t.dtype, device=t.device)], dim=axis)


def _dequant_table(params: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The interleaved [dz, ds] output-dequant pair of one exported linear.

    Nothing to fold in: every linear in the tower and the projector is bias-free.
    """
    return params["dz"].to(torch.float32), params["ds"].to(torch.float32)


def _norm_consts(norm, rng: dict, spec_entry) -> torch.Tensor:
    """One RMSNorm's packed init_consts: its fitted inv-sqrt LUT, then 1/D, then eps.

    ``spec_entry`` sizes the buffer; eps is read off the norm module (the projector's norm
    takes the TEXT eps).
    """
    from ...ops.rms_norm_dpu_reduce import pack_norm_consts

    (shape, dtype) = spec_entry
    lut = fit_lut(rng, ((shape[0] - 2, *shape[1:]), dtype))
    return pack_norm_consts(lut, (int(norm.weight.numel()),), float(norm.eps))


def embed_buffers(model: "Ministral3VisionModel", spec: dict) -> dict:
    """The patch weight (NK int8, zero-padded K), its dequant table, and ln_pre's."""
    embed = model.patch_embed
    # Export just the patch embed, not the whole tower.
    params = export_linear_quant_params(embed)["proj"]
    ranges = export_lut_ranges(embed)
    cfg = model.config
    hidden_pw = cfg.hidden_size // PWORD
    dz, ds = _dequant_table(params)
    buffers = {
        # The 588-wide contraction is zero-padded to 640 with zero weight.
        "patch_w": pack(_nk(_pad_axis(params["w"], 1, cfg.padded_patch_dim)), spec["patch_w"]),
        "patch_dq": pack(
            _interleave(dz, ds).reshape(1, 1, 2 * hidden_pw, PWORD), spec["patch_dq"]
        ),
        "ln_pre_w": pack(embed.ln_pre.weight.detach(), spec["ln_pre_w"]),
    }
    if "ln_pre_consts" in spec:
        buffers["ln_pre_consts"] = _norm_consts(
            embed.ln_pre, ranges["ln_pre.inv_sqrt_range"], spec["ln_pre_consts"]
        )
    return buffers


def block_buffers(block, spec: dict) -> dict:
    """Bind one Pixtral block: NK weights, dequant tables, quant params, LUT tables.

    Every width in this tower is a PWORD multiple, so there is no padding geometry here.
    """
    lin = export_linear_quant_params(block)
    sdpa = export_sdpa_quant_params(block)["sdpa"]
    ranges = export_lut_ranges(block)
    cfg = block.config
    # Every other shape comes off `spec`, read from the compiled kernel.
    width_pw, inter_pw = cfg.head_count_dim // PWORD, cfg.intermediate_size // PWORD
    buffers: dict = {}

    def put(name, value):
        if name in spec:
            buffers[name] = pack(value, spec[name])

    # RMSNorm gammas are D-major (pack reshapes); an RMSNorm has no beta to fold.
    put("attn_norm_w", block.attention_norm.weight.detach())
    put("ffn_norm_w", block.ffn_norm.weight.detach())

    # The three input quantizers, each shared by its SmoothQuant group.
    for name, proj in (
        ("qkv_qparams", "q_proj"),
        ("o_proj_qparams", "o_proj"),
        ("gate_qparams", "feed_forward.gate_proj"),
    ):
        if name in spec:
            params = lin[proj]
            buffers[name] = pack(
                _interleave(params["qs"].reshape(-1), params["qz"].reshape(-1)), spec[name]
            )

    # q/k emit float (RoPE precedes their quantize): a 2-wide table. v fuses its SDPA-input
    # quantize: a 4-wide one, its per-head-dim scale tiled across heads.
    v_scale = _channels(sdpa["qs_v"], cfg.head_dim).repeat(cfg.num_attention_heads)
    for proj, name in (
        ("q_proj", "q_proj"),
        ("k_proj", "k_proj"),
        ("v_proj", "v_proj"),
        ("o_proj", "o_proj"),
    ):
        params = lin[proj]
        if f"{name}_w" in spec:
            buffers[f"{name}_w"] = _nk(params["w"])
        table_name = f"{name}_dq"
        if table_name not in spec:
            continue
        dz, ds = _dequant_table(params)
        if proj == "v_proj":
            table = _interleave(dz, ds, v_scale, torch.zeros(width_pw * PWORD))
        else:
            table = _interleave(dz, ds)
        buffers[table_name] = pack(table, spec[table_name])

    # The fused MLP: the composed gate||up NK weight, the combined dequant/requant table,
    # and down_proj's own output dequant (identical to the decoder's packer).
    gate, up, down = (
        lin["feed_forward.gate_proj"],
        lin["feed_forward.up_proj"],
        lin["feed_forward.down_proj"],
    )
    if "gate_up_proj_w" in spec:
        gate_nk, up_nk = _nk(gate["w"]), _nk(up["w"])  # (inter_pw, hidden, 64) each
        composed = torch.empty((2 * inter_pw, gate_nk.shape[1], PWORD), dtype=torch.int8)
        composed[0::2] = gate_nk  # block-row 2j = gate row j
        composed[1::2] = up_nk  # block-row 2j+1 = up row j
        buffers["gate_up_proj_w"] = composed.contiguous()
    if "mlp_dq_params" in spec:
        gate_dz, gate_ds = _dequant_table(gate)
        up_dz, up_ds = _dequant_table(up)
        buffers["mlp_dq_params"] = pack(
            _interleave(
                gate_dz, gate_ds, up_dz, up_ds, down["qs"].reshape(-1), down["qz"].reshape(-1)
            ),
            spec["mlp_dq_params"],
        )
    if "down_proj_w" in spec:
        buffers["down_proj_w"] = _nk(down["w"])
    if "down_dq_params" in spec:
        down_dz, down_ds = _dequant_table(down)
        buffers["down_dq_params"] = pack(_interleave(down_dz, down_ds), spec["down_dq_params"])

    # Post-RoPE SDPA scales (per head-dim, zero-pinned) and the per-tensor ones.
    put("q_attn_qs", _channels(sdpa["qs_q"], cfg.head_dim))
    put("k_attn_qs", _channels(sdpa["qs_k"], cfg.head_dim))
    put("sdpa_scores_dq_scale", torch.as_tensor(sdpa["scores_dq_scale"]))
    put("sdpa_weights_q_scale", torch.as_tensor(sdpa["qs_w"]))
    put("sdpa_output_dq_scale", torch.as_tensor(sdpa["output_dq_scale"]))
    for name, norm, site in (
        ("attn_norm_consts", block.attention_norm, "attention_norm.inv_sqrt_range"),
        ("ffn_norm_consts", block.ffn_norm, "ffn_norm.inv_sqrt_range"),
    ):
        if name in spec and site in ranges:
            buffers[name] = _norm_consts(norm, ranges[site], spec[name])
    for name, site in (
        ("silu_lut", "feed_forward.silu_range"),
        ("sdpa_exp_lut", "sdpa.exp_range"),
        ("sdpa_inv_lut", "sdpa.reciprocal_range"),
    ):
        if name in spec and site in ranges:
            buffers[name] = fit_lut(ranges[site], spec[name])
    return buffers


def project_buffers(projector, spec: dict) -> dict:
    """Bind the projector: gamma + LUT, the merged-width input quant, the three matmuls."""
    lin = export_linear_quant_params(projector)
    ranges = export_lut_ranges(projector)
    merge, fc1, fc2 = lin["merging_layer"], lin["linear_1"], lin["linear_2"]
    dz_m, ds_m = _dequant_table(merge)
    dz_1, ds_1 = _dequant_table(fc1)
    dz_2, ds_2 = _dequant_table(fc2)
    buffers = {
        "pnorm_w": pack(projector.norm.weight.detach(), spec["pnorm_w"]),
        "pnorm_consts": _norm_consts(
            projector.norm, ranges["norm.inv_sqrt_range"], spec["pnorm_consts"]
        ),
        "merge_qparams": pack(
            _interleave(merge["qs"].reshape(-1), merge["qz"].reshape(-1)), spec["merge_qparams"]
        ),
        "merge_w": pack(_nk(merge["w"]), spec["merge_w"]),
        "merge_dq": pack(_interleave(dz_m, ds_m), spec["merge_dq"]),
        "fc1_qparams": pack(
            _interleave(fc1["qs"].reshape(-1), fc1["qz"].reshape(-1)), spec["fc1_qparams"]
        ),
        "fc1_w": pack(_nk(fc1["w"]), spec["fc1_w"]),
        # linear_1's write fuses its dequant, the GELU and linear_2's input quantize.
        "fc1_dq": pack(
            _interleave(dz_1, ds_1, fc2["qs"].reshape(-1), fc2["qz"].reshape(-1)), spec["fc1_dq"]
        ),
        "gelu_lut": fit_lut(ranges["gelu_range"], spec["gelu_lut"]),
        "fc2_w": pack(_nk(fc2["w"]), spec["fc2_w"]),
        "fc2_dq": pack(_interleave(dz_2, ds_2), spec["fc2_dq"]),
    }
    return buffers


# --------------------------------------------------------------------------------------
# Graph authoring + device driver
# --------------------------------------------------------------------------------------


def compile_kernel(
    module,
    out_dir: Path,
    *,
    target=None,
    cores: int = 1,
    promote: bool = True,
    generation: str = "EUROPA",
    target_control_ir: bool = False,
    kernel_name: str = "kernel",
):
    """Compile one alto module; returns (model.json, the graph-renderer artifact).

    ``generation`` ("OMEGA" | "EUROPA") changes the core count, the memory sizes and hence
    the schedule, so it must be the same for every kernel of one artifact. Under
    ``target_control_ir`` the artifact is the ControlIR model.json and ``kernel_name`` (the
    graph's kind_symbol) names its C entry points.

    ``resources`` is this kernel's share of device memory (``num_cores / NUM_AI_CORES``):
    a VLM keeps two artifacts loaded on one device.
    """
    from axelera.compiler.alto.compiler.config import AltoConfig, HardwareGeneration, Target
    from axelera.compiler.alto.compiler.device.hw_specs import NUM_AI_CORES

    from ...graph_descriptor import compile_alto_artifact

    hw = HardwareGeneration[str(generation).upper()]
    return compile_alto_artifact(
        module,
        AltoConfig(
            output_dir=Path(out_dir),
            generation=hw,
            target=Target.AICORE_SIM if target is None else target,
            num_cores=cores,
            resources=max(cores, 1) / NUM_AI_CORES[hw],
            enable_buffer_promotion=promote,
            enable_llm_support=True,
            assign_unique_input_pools=True,
            unpack_axm_archive=True,
            clean_output_dir=True,
            emit_atex_artifacts=not target_control_ir,
            target_control_ir=target_control_ir,
            emit_alto_config=True,
        ),
        kernel_name,
    )


def build_vision_graph(
    model,
    out_dir,
    *,
    target=None,
    cores=1,
    promote=True,
    generation: str = "EUROPA",
    target_control_ir: bool = False,
):
    """Author the whole tower as one graph: embed -> depth x block -> project.

    ``model`` is the quantized :class:`Ministral3ForConditionalGeneration` (the projector
    lives beside the tower, as in the checkpoint). The padding mask is a shared input to
    the blocks. Returns (out_dir, specs).
    """
    from ...graph_descriptor import KindContract, author_graph_model, kind_symbol

    out_dir = Path(out_dir)
    config = model.config
    cfg = config.vision

    def _compile(name, module, ncores=1):
        model_json, atex = compile_kernel(
            module,
            out_dir / f"_{name}",
            target=target,
            cores=ncores,
            promote=promote,
            generation=generation,
            target_control_ir=target_control_ir,
            kernel_name=kind_symbol("encode", name),
        )
        return atex, extract_layer_buffer_spec(model_json)

    # Every kernel gets the core count, not just the block.
    embed_atex, embed_spec = _compile("embed", make_vision_embed_kernel(cfg, cores), cores)
    block_atex, block_spec = _compile("block", make_vision_block_kernel(cfg, cores), cores)
    project_atex, project_spec = _compile(
        "project", make_vision_project_kernel(config, cores), cores
    )
    kernel_atex = {
        ("encode", "embed"): embed_atex,
        ("encode", "block"): block_atex,
        ("encode", "project"): project_atex,
    }
    contracts = {
        "embed": KindContract(shared_inputs=frozenset({"patches"}), state=frozenset()),
        "block": KindContract(shared_inputs=frozenset({"attn_mask"}), state=frozenset()),
        "project": KindContract(),
    }

    kinds = ["embed"]
    buffers = {0: embed_buffers(model.vision, embed_spec)}
    for block in model.vision.blocks:
        buffers[len(kinds)] = block_buffers(block, block_spec)
        kinds.append("block")
    buffers[len(kinds)] = project_buffers(model.projector, project_spec)
    kinds.append("project")

    author_graph_model(
        out_dir,
        "ministral3_vision",
        kernel_atex,
        kinds,
        contracts,
        buffers,
        threaded_inputs=frozenset({"hidden_states"}),
        generation=str(generation).lower(),
        target_control_ir=target_control_ir,
    )
    # The scalars a run needs that are not in the graph, so the artifact reloads with no
    # torch model (see Ministral3VisionDevice.load).
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "config": asdict(cfg),
                "text_hidden_size": int(config.text.hidden_size),
                "patch_scale": float(
                    model.vision.patch_embed.proj.act_observer.qparams()[0].reshape(-1)[0]
                ),
                "mask_shape": list(block_spec["attn_mask"][0]),
                "generation": str(generation).upper(),
                "cores": int(cores),
            },
            indent=2,
        )
    )
    return out_dir, {"embed": embed_spec, "block": block_spec, "project": project_spec}


class Ministral3VisionDevice:
    """The compiled Pixtral tower: flattened patches -> merged image embeddings.

    ``encode`` is one device dispatch per picture. The host does the int8 patch quantize
    (one calibrated symmetric scale) and slices the padded rows off the output.
    """

    def _bind(
        self, graph_dir, config, out_hidden, patch_scale, mask_shape, generation, share_from=None
    ):
        """Everything both construction paths set: geometry, padding mask, loaded runtime."""
        from ...generate import RuntimeModel

        self.graph_dir = Path(graph_dir)
        self.config = config
        self.out_hidden = int(out_hidden)
        self.generation = str(generation).upper()
        self.patch_scale = float(patch_scale)
        self.mask_shape = tuple(mask_shape)
        self._mask = self._padding_mask()
        #: (dispatches, seconds) of the last encode: the tower's own cost.
        self.last_encode = (0, 0.0)
        self.runtime = RuntimeModel(self.graph_dir / "model.json", share_from=share_from)

    def __init__(self, model, out_dir, *, target=None, cores=1, generation="EUROPA"):
        graph_dir, specs = build_vision_graph(
            model, out_dir, target=target, cores=cores, generation=generation
        )
        self._bind(
            graph_dir,
            model.config.vision,
            model.config.text.hidden_size,
            model.vision.patch_embed.proj.act_observer.qparams()[0].reshape(-1)[0],
            specs["block"]["attn_mask"][0],
            generation,
        )

    @classmethod
    def load(cls, graph_dir, *, share_from=None, generation="EUROPA"):
        """Reload a compiled tower (graph + meta.json) with no torch model or calibration."""
        from .ministral3 import Ministral3VisionConfig

        meta = json.loads((Path(graph_dir) / "meta.json").read_text())
        self = cls.__new__(cls)
        self._bind(
            graph_dir,
            Ministral3VisionConfig(**meta["config"]),
            meta["text_hidden_size"],
            meta["patch_scale"],
            meta["mask_shape"],
            generation,
            share_from,
        )
        return self

    def _padding_mask(self) -> np.ndarray:
        """int8 1-head-broadcast mask: 0 for real patches, -127 for padding."""
        shape = self.mask_shape  # (1, 1, seq, ctx_blocks, 64)
        keys = np.arange(shape[-2] * PWORD).reshape(shape[-2], PWORD)
        row = np.where(keys < self.config.num_patches, 0, _MASK_NEG).astype(np.int8)
        return np.broadcast_to(row, shape).copy()

    def quantize_patches(self, patches) -> np.ndarray:
        """(num_patches, patch_dim) float -> (1, num_patches, padded_patch_dim/64, 64) int8.

        The 588-wide patch is zero-padded to 640; those columns meet zero weights.
        """
        cfg = self.config
        values = torch.as_tensor(np.asarray(patches)).float()
        if values.shape != (cfg.num_patches, cfg.patch_dim):
            raise ValueError(
                f"expected {(cfg.num_patches, cfg.patch_dim)} patch rows for the compiled "
                f"{cfg.grid_h}x{cfg.grid_w} grid; got {tuple(values.shape)}"
            )
        quantized = torch.clamp(torch.round(values / self.patch_scale), -127, 127).to(torch.int8)
        padded = torch.zeros((cfg.num_patches, cfg.padded_patch_dim), dtype=torch.int8)
        padded[:, : cfg.patch_dim] = quantized
        return padded.numpy().reshape(1, cfg.num_patches, cfg.padded_patch_dim // PWORD, PWORD)

    def encode(self, patches) -> np.ndarray:
        """Patch rows -> (num_image_tokens, text hidden) merged embeddings.

        N images arrive as N * num_patches rows in prompt order; each is one dispatch, since
        the graph is compiled for one image. The results concatenate in image order.
        """
        from time import perf_counter

        cfg = self.config
        rows = np.asarray(patches)
        if rows.shape[0] % cfg.num_patches:
            raise ValueError(
                f"{rows.shape[0]} patch rows is not a whole number of "
                f"{cfg.num_patches}-patch images"
            )
        outputs = []
        self.last_encode = (0, 0.0)
        started = perf_counter()
        for start in range(0, rows.shape[0], cfg.num_patches):
            out = self.runtime.run(
                "encode",
                {
                    "patches": self.quantize_patches(rows[start : start + cfg.num_patches]),
                    "attn_mask": self._mask,
                },
            )
            merged = np.asarray(out).reshape(-1, self.out_hidden)
            outputs.append(merged[: cfg.num_merged])
        self.last_encode = (len(outputs), perf_counter() - started)
        return np.concatenate(outputs, axis=0)
