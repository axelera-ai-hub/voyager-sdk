#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""AxQ8 gated-DeltaNet decoder layer: packing and constant binding (the kernel is ``block.py``).

FOUR PROJECTIONS, ONE MATMUL
============================
in_proj_qkv, z, b and a all read the post-input-layernorm hidden. ``pack_axq_qkv`` fuses
any projections that share an activation -- see its docstring for why that is bit-exact
rather than approximate -- so the four become one. It is worth more here than the q/k/v
fusion is on the attention side: b and a emit ``num_v_heads`` channels EACH, which is 16 on
the 2B, so on their own they are two matmuls streaming a 2048-deep weight for a quarter of
one PWORD of output. They are padded to a whole block and concatenated; a padded row is
all-zero, which ``encode_rows`` clamps to a 1e-30 scale.

The order is ``[qkv | z | b | a]``, and each piece is a contiguous block-aligned slice of
the result -- b and a keep their heads in the low lanes, which is the layout
``deltanet_gates_rvv`` and ``deltanet_mixer_core_rvv`` already read.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from dataclasses import dataclass

import numpy as np

from ..multicore_layer import PWORD
from .axq_full_attention_impl import _ddr1_halves, axq_encoded

#: Rows of a prefill sub-chunk, the WY/UT recurrence's step. A multiple of PWORD: the IMC
#: Gram output is lane-packed.
RVV_CHUNK = 64


@dataclass
class AxQLinearAttentionLayerWeights:
    """Packed AxQ8 weights for one gated-DeltaNet decoder layer, plus its matmul chains."""

    in_proj: np.ndarray
    in_proj_params: np.ndarray
    in_proj_chain: object
    o: np.ndarray
    o_params: np.ndarray
    o_chain: object
    gate_up: np.ndarray
    gate_up_params: np.ndarray
    gate_up_chain: object
    down: np.ndarray
    down_params: np.ndarray
    down_chain: object
    #: Output channel counts of [qkv | z | b | a], for slicing the fusion.
    widths: tuple[int, int, int, int]


def pack_axq_linear_attention_layer(
    w_qkv,
    w_z,
    w_b,
    w_a,
    w_o,
    w_gate,
    w_up,
    w_down,
    *,
    fmt: str = "AxQ8",
    smooth_in=None,
    smooth_o=None,
    smooth_mlp=None,
    hessian_in=None,
    hessian_o=None,
    hessian_mlp_in=None,
    hessian_mlp_out=None,
) -> AxQLinearAttentionLayerWeights:
    """Quantize the layer's weight matrices, in torch ``(out, in)`` order.

    ``w_b`` and ``w_a`` have ``num_v_heads`` rows, fewer than a PWORD, and are zero-padded
    to one output block so they can join the fusion. The padding costs nothing: an all-zero
    row encodes to all-zero codes with a clamped scale, and the device reads only the head
    lanes.

    Weights may be float matrices or already-``AxQEncoded`` ones. Quantization needs the
    model, a format and -- for GPTQ -- calibration statistics, and should run once; packing
    needs a build configuration and runs per artifact, for every phase and chunk length.
    Pass the ``hessian_*`` arguments to choose the integers with GPTQ rather than
    round-to-nearest; the four fused projections share one, since they share an input.
    """
    from ...ops.axq_mlp import AxQEncoded, device_layout, encode, pack_axq_mlp
    from ...ops.axq_qkv import pack_axq_qkv
    from ...ops.matmul_dpu_chain import compile_matmul_chain, mul, mul_per_row

    def enc_of(w, **kw):
        """A weight already chosen by the quantizer passes straight through.

        ``encode`` is the expensive, once-per-model half and is where GPTQ lives; a build
        that is handed ``AxQEncoded`` must not run it again, because re-encoding a weight
        lands on a different (S, c) grid and would ship integers the torch model was never
        measured with. See ``axq.fake_quantize_``.
        """
        return w if isinstance(w, AxQEncoded) else encode(w, fmt=fmt, **kw)

    def pad_block(w):
        """Zero-pad b/a's ``num_v_heads`` rows out to a whole output block.

        Works on either side of the encoder, because it has to: from a checkpoint these
        are float matrices, but from a quantized model they arrive already encoded and
        re-encoding them would not reproduce the same integers. A padded row is all-zero
        either way -- ``encode_rows`` clamps its scale to 1e-30, so padding after the fact
        matches padding before it, and the device reads only the head lanes regardless.
        """
        if isinstance(w, AxQEncoded):
            out = w.q.shape[0]
            if out % PWORD == 0:
                return w
            n = PWORD - out % PWORD
            pad = lambda a, v: np.concatenate([a, np.full((n, *a.shape[1:]), v, a.dtype)])
            return AxQEncoded(
                q=pad(w.q, 0),
                scale=pad(w.scale, 1e-30),
                code=None if w.code is None else pad(w.code, 0),
                fmt=w.fmt,
            )
        w = np.asarray(w)
        out, k = w.shape
        if out % PWORD == 0:
            return w
        p = np.zeros((PWORD - out % PWORD, k), w.dtype)
        return np.concatenate([w, p], axis=0)

    enc = [
        (
            m
            if isinstance(m, AxQEncoded)
            else encode(m, fmt=fmt, smooth=smooth_in, hessian=hessian_in)
        )
        for m in (w_qkv, w_z, pad_block(w_b), pad_block(w_a))
    ]
    fused = pack_axq_qkv(*enc, fmt=fmt, smooth=smooth_in)

    o_q, o_codes, o_s = device_layout(enc_of(w_o, smooth=smooth_o, hessian=hessian_o))
    if o_codes is not None:
        raise NotImplementedError(f"out_proj packing here is raw-tier; {fmt} needs an unpack")
    # The per-row scale arrives at run time from act_had_quant_i8_rvv, so the packed row
    # operand is a placeholder -- hence rows=1, as in axq_mlp's `down` chain.
    o_chain, o_params, _rows, _luts = compile_matmul_chain(
        [mul(o_s, dst=0), mul_per_row(1.0, dst=0)],
        output_channels=int(w_o.q.shape[0] if isinstance(w_o, AxQEncoded) else np.shape(w_o)[0]),
        rows=1,
    )
    # gate and up read one activation so they share a Hessian; down's input is the SwiGLU
    # intermediate, which the fixture derives rather than stores.
    mlp = pack_axq_mlp(
        enc_of(w_gate, smooth=smooth_mlp, hessian=hessian_mlp_in),
        enc_of(w_up, smooth=smooth_mlp, hessian=hessian_mlp_in),
        enc_of(w_down, hessian=hessian_mlp_out),
        gate_up_fmt=fmt,
        down_fmt=fmt,
    )
    return AxQLinearAttentionLayerWeights(
        in_proj=fused.qkv,
        in_proj_params=fused.qkv_params,
        in_proj_chain=fused.qkv_chain,
        widths=fused.widths,
        o=o_q,
        o_params=o_params.reshape(-1, PWORD),
        o_chain=o_chain,
        gate_up=mlp.gate_up,
        gate_up_params=mlp.gate_up_params,
        gate_up_chain=mlp.gate_up_chain,
        down=mlp.down,
        down_params=mlp.down_params,
        down_chain=mlp.down_chain,
    )


def plan_axq_linear_attention_layer(config) -> AxQLinearAttentionLayerWeights:
    """A packed layer of the right SHAPES, with no weights in it. See
    ``axq_full_attention_impl.plan_axq_full_attention_layer`` for why this packs zeros
    rather than recomputing the shapes."""
    import numpy as np

    hidden = config.hidden_size
    key = config.linear_num_key_heads * config.linear_key_head_dim
    val = config.linear_num_value_heads * config.linear_value_head_dim
    z = lambda *shape: np.zeros(shape, np.float32)
    return pack_axq_linear_attention_layer(
        z(2 * key + val, hidden),
        z(val, hidden),
        z(config.linear_num_value_heads, hidden),
        z(config.linear_num_value_heads, hidden),
        z(hidden, val),
        z(config.intermediate_size, hidden),
        z(config.intermediate_size, hidden),
        z(hidden, config.intermediate_size),
    )


def axq_linear_attention_layer_buffers(bundle, spec, layer):
    """Bind one AxQ8 gated-DeltaNet layer's constants from the quantized model.

    The four fused projections and the MLP arrive as ``AxQEncoded`` -- the integers the
    quantizer chose, NOT the fake-quantized float beside them, which is in the rotated
    domain and cannot be re-encoded to the same grid (see ``axq.fake_quantize_``). Packing
    is per build configuration and so happens here rather than at quantization time.

    Only emits what ``spec`` asks for, so it tolerates the kernel growing or losing IO.
    """
    import numpy as np

    from ...layout import layer_conv, layer_linears, layer_subset

    lin = layer_linears(bundle.linear, layer)
    packed = pack_axq_linear_attention_layer(
        *(
            axq_encoded(lin[n])
            for n in (
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_b",
                "in_proj_a",
                "out_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            )
        )
    )

    dn = next(v for k, v in bundle.deltanet.items() if f".layers.{layer}." in k)
    norms = layer_subset(bundle.norm, layer)
    conv_w = np.asarray(layer_conv(bundle.conv, layer)["conv1d"]["weight"], np.float32)
    kc, cpw = conv_w.shape[-1], conv_w.shape[0] // PWORD

    pk = lambda x, *shape: np.ascontiguousarray(np.asarray(x, np.float32).reshape(*shape, PWORD))

    def lanes(v):
        """One per-head scalar per lane, zero-filled to a pword -- the layout the gate ops read."""
        flat = np.asarray(v, np.float32).reshape(-1)
        return np.pad(flat, (0, PWORD - flat.size)).reshape(1, 1, PWORD)

    hpw = np.asarray(norms["input_layernorm"]).size // PWORD
    nbv = np.asarray(dn["norm_weight"]).size // PWORD

    out = {
        "rms1_w": pk(norms["input_layernorm"], 1, hpw),
        "rms2_w": pk(norms["post_attention_layernorm"], 1, hpw),
        **_ddr1_halves("in_w", packed.in_proj, spec),
        "in_p": packed.in_proj_params,
        **_ddr1_halves("o_w", packed.o, spec),
        "o_p": packed.o_params,
        **_ddr1_halves("gate_up_w", packed.gate_up, spec),
        "gate_up_p": packed.gate_up_params,
        **_ddr1_halves("down_w", packed.down, spec),
        "down_p": packed.down_params,
        # Channel-major (K, C_blocks): the conv runs in float on the DPU and takes its taps
        # transposed out of torch's (C, 1, K).
        "conv_w": np.ascontiguousarray(conv_w.reshape(cpw, PWORD, kc).transpose(2, 0, 1)),
        "pos_a_w": lanes(np.exp(np.asarray(dn["A_log"], np.float32))),
        "dt_bias_w": lanes(dn["dt_bias"]),
        "gnorm_w": pk(dn["norm_weight"], 1, nbv),
    }
    return {k: v for k, v in out.items() if k in spec}
