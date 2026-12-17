#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""AxQ8 gated full-attention layer: packing and constant binding (the kernel is ``block.py``).

V keeps a per-channel calibrated scale and is not rotated: ``P@V`` reduces over the sequence,
so only head_dim may carry its scale, and a rotation along head_dim would reach the output.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from dataclasses import dataclass

import numpy as np

from ..multicore_layer import PWORD
from ..qwen3.axq_mlp import _ddr1_halves, axq_encoded


@dataclass
class AxQFullAttentionLayerWeights:
    """Packed AxQ8 weights for one decoder layer, plus its compiled matmul chains."""

    qkv: np.ndarray
    qkv_params: np.ndarray
    qkv_chain: object
    o: np.ndarray
    o_params: np.ndarray
    o_chain: object
    gate_up: np.ndarray
    gate_up_params: np.ndarray
    gate_up_chain: object
    down: np.ndarray
    down_params: np.ndarray
    down_chain: object
    #: Output channel counts of [q_proj (query AND gate) | k | v], for slicing the fusion.
    widths: tuple[int, int, int]


def pack_axq_full_attention_layer(
    w_q,
    w_k,
    w_v,
    w_o,
    w_gate,
    w_up,
    w_down,
    *,
    num_q: int,
    head_dim: int,
    fmt: str = "AxQ8",
    smooth_qkv=None,
    smooth_o=None,
    smooth_mlp=None,
    hessian_qkv=None,
    hessian_o=None,
    hessian_mlp_in=None,
    hessian_mlp_out=None,
) -> AxQFullAttentionLayerWeights:
    """Quantize the block's four weight matrices, in torch ``(out, in)`` order.

    ``w_q`` is q_proj's FULL output -- query and the attention gate, ``2 * num_heads *
    head_dim`` wide, interleaved per head as ``[q_h | gate_h]`` the way the checkpoint stores
    it. It is DE-INTERLEAVED here into ``[every q head | every gate head]``.

    That is a pure permutation of output channels, and the same trick ``axq_mlp`` uses on
    gate/up: every output row is encoded independently, so reordering rows before
    ``_quantize`` reorders the codes and the per-channel scales identically and changes no
    arithmetic. The heads are 256 wide, four whole PWORDs, so the permutation is also
    block-aligned and the packed layout is undisturbed.

    Weights may be float matrices or already-``AxQEncoded`` ones. Quantization needs the
    model, a format and -- for GPTQ -- calibration statistics, and should run once; packing
    needs a build configuration and runs per artifact, for every phase and chunk length. Pass
    ``hessian_qkv`` / ``hessian_o`` to choose the integers with GPTQ rather than
    round-to-nearest.

    It buys two things downstream. The attention gate becomes ONE contiguous slice of the
    fused projection -- ``qkv[:, q_out_pw : 2 * q_out_pw]`` -- instead of a strided per-head
    gather that had to copy the whole 2 MB query+gate block to take half of it, and the
    kernel's query stride drops from ``2 * head_dim`` to ``head_dim``.

    q/k/v fuse into one matmul because they read one activation. That is bit-exact rather
    than approximate -- ``_quantize`` gives one scale per OUTPUT channel from a per-channel
    clipping search, so the packed fused tensor IS the three packed tensors concatenated on
    the output-block axis -- and it matters because under GQA k and v are a fraction of
    q(+gate)'s width and would otherwise shard to a single PWORD per core.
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

    # Encode once, here, then hand the packers integers. q/k/v read one activation so they
    # share a Hessian; o_proj's input is the gated attention output and has its own.
    enc = [enc_of(m, smooth=smooth_qkv, hessian=hessian_qkv) for m in (w_q, w_k, w_v)]
    if int(enc[0].q.shape[0]) != 2 * num_q * head_dim:
        raise ValueError(
            f"w_q must be q_proj's full {2 * num_q * head_dim}-row output "
            f"(query and gate per head), got {int(enc[0].q.shape[0])}"
        )
    # De-interleave AFTER encoding, not before. Every output row is encoded independently,
    # so permuting the codes and the per-channel scales gives the same tensor either way --
    # and it is the only form that works when the quantizer hands over an AxQEncoded, which
    # is what a real build does.
    _rows = np.arange(2 * num_q * head_dim).reshape(num_q, 2, head_dim)
    _order = np.concatenate([_rows[:, 0], _rows[:, 1]], axis=0).reshape(-1)
    enc[0] = AxQEncoded(
        q=enc[0].q[_order],
        scale=np.asarray(enc[0].scale)[_order],
        code=None if enc[0].code is None else enc[0].code[_order],
        fmt=enc[0].fmt,
    )
    qkv = pack_axq_qkv(*enc, fmt=fmt, smooth=smooth_qkv)
    o_q, o_codes, o_s = device_layout(enc_of(w_o, smooth=smooth_o, hessian=hessian_o))
    if o_codes is not None:
        raise NotImplementedError(f"o_proj packing here is raw-tier; {fmt} needs an unpack")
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
    return AxQFullAttentionLayerWeights(
        qkv=qkv.qkv,
        qkv_params=qkv.qkv_params,
        qkv_chain=qkv.qkv_chain,
        o=o_q,
        o_params=o_params.reshape(-1, PWORD),
        o_chain=o_chain,
        widths=qkv.widths,
        gate_up=mlp.gate_up,
        gate_up_params=mlp.gate_up_params,
        gate_up_chain=mlp.gate_up_chain,
        down=mlp.down,
        down_params=mlp.down_params,
        down_chain=mlp.down_chain,
    )


def plan_axq_full_attention_layer(config) -> AxQFullAttentionLayerWeights:
    """A packed layer of the right SHAPES, with no weights in it.

    ``LayerKernel.build`` is handed a model config and a phase, never a checkpoint: the
    quantized tensors arrive later, per layer, as runtime buffers. But tracing the graph
    needs the matmul chains and every operand extent, so it needs a packed layer's shape.
    Packing zeros through the real packer is how that is obtained, rather than a second
    copy of the shape arithmetic that could drift from it -- the chain SPEC carries only
    structure (the scales ride along as separate params buffers), so it comes out identical
    to the one the real weights produce.
    """
    import numpy as np

    hidden, hd = config.hidden_size, config.head_dim
    z = lambda *shape: np.zeros(shape, np.float32)
    return pack_axq_full_attention_layer(
        z(2 * config.num_attention_heads * hd, hidden),
        z(config.num_key_value_heads * hd, hidden),
        z(config.num_key_value_heads * hd, hidden),
        z(hidden, config.num_attention_heads * hd),
        z(config.intermediate_size, hidden),
        z(config.intermediate_size, hidden),
        z(hidden, config.intermediate_size),
        num_q=config.num_attention_heads,
        head_dim=hd,
    )


def axq_full_attention_layer_buffers(bundle, spec, layer):
    """Bind one AxQ8 gated full-attention layer's constants from the quantized model.

    The mirror of ``axq_linear_attention_layer_buffers``: the projections arrive as
    ``AxQEncoded`` -- the integers the quantizer chose, not the fake-quantized float beside
    them, which is in the rotated domain and cannot be re-encoded to the same grid (see
    ``axq.fake_quantize_``) -- and packing runs here because it depends on the build
    configuration rather than on the model.

    The SDPA operands come from the ``QuantSDPA`` observers. ``v_rscale`` and
    ``v_scale`` are reciprocals of each other by construction rather than two independent
    calibrations: the cache stores ``round((V - mu) * v_rscale)`` and the restore term has
    to dequantize the very same codes.

    ``v_mean`` is exported PER QUERY HEAD (V reaches the module already repeat_kv'd), so
    this takes every ``kv_groups``-th row to get the per-KV-head vector the cache is written
    against.

    Only emits what ``spec`` asks for, so it tolerates the kernel growing or losing IO.
    """
    from ...layout import layer_linears, layer_sdpa, layer_subset

    return _attention_buffers(
        bundle.config,
        layer_linears(bundle.linear, layer),
        layer_sdpa(bundle.sdpa, layer),
        layer_subset(bundle.norm, layer),
        spec,
    )


def axq_mtp_buffers(bundle, spec, layer=0):
    """Bind the MTP kernel's constants: the fc halves with their pre-norms, the attention
    layer as any other, and the TARGET's head (the bundle holds one) over the draft
    vocabulary behind the MTP's norm."""
    from ...ops.axq_mlp import device_layout
    from .axq_head import _head_chain

    def sub(params, prefix):
        return {k[len(prefix) :]: v for k, v in params.items() if k.startswith(prefix)}

    lay = "mtp.layer."
    out = _attention_buffers(
        bundle.config,
        {k.rsplit(".", 1)[-1]: v for k, v in sub(bundle.linear, lay).items()},
        next(iter(sub(bundle.sdpa, lay).values())),
        sub(bundle.norm, lay),
        spec,
    )
    pk = lambda x: np.ascontiguousarray(
        np.asarray(x, np.float32).reshape(1, -1, PWORD)
    )  # noqa: E731
    for half, norm in (("e", "embedding"), ("h", "hidden")):
        q, _, s = device_layout(axq_encoded(bundle.linear[f"mtp.fc_{half}"]))
        lo = int(spec[f"fc_{half}_w"][0][0])
        out |= {
            f"pre_{half}_w": pk(bundle.norm[f"mtp.pre_fc_norm_{norm}"]),
            f"fc_{half}_w": q[:lo],
            f"fc_{half}_w1": q[lo:],
            f"fc_{half}_p": np.ascontiguousarray(_head_chain(s)[1]),
        }
    q, _, s = device_layout(axq_encoded(bundle.linear["lm_head"]))
    lo = int(spec["draft_head_w"][0][0])
    hi = lo + int(spec["draft_head_w1"][0][0])
    out |= {
        "mtp_norm_w": pk(bundle.norm["mtp.norm"]),
        "draft_head_w": q[:lo],
        "draft_head_w1": q[lo:hi],
        "draft_head_p": np.ascontiguousarray(_head_chain(s[: hi * PWORD])[1]),
    }
    return {k: v for k, v in out.items() if k in spec}


def _attention_buffers(cfg, lin, sdpa, norms, spec):
    """One gated attention layer's constants from its linears (by leaf name), SDPA
    observers and norms (by path within the layer)."""
    from ..qwen3_5.deltanet_impl import _chained_lut, _sigmoid
    from ..qwen3_5.europa_multicore_impl import _SIG_RANGE

    num_q, num_kv = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    kv_groups, head_pw = num_q // num_kv, head_dim // PWORD

    packed = pack_axq_full_attention_layer(
        *(axq_encoded(lin[f"{n}_proj"]) for n in ("q", "k", "v", "o", "gate", "up", "down")),
        num_q=num_q,
        head_dim=head_dim,
    )

    # Per-LANE values (one per channel) reshape; per-TENSOR scalars have to be splatted
    # across the 64 lanes of their block instead.
    pk = lambda x, *shape: np.ascontiguousarray(np.asarray(x, np.float32).reshape(*shape, PWORD))
    splat = lambda x, *shape: np.ascontiguousarray(
        np.broadcast_to(np.asarray(x, np.float32).reshape(*shape, 1), (*shape, PWORD))
    )
    chan = lambda x: np.broadcast_to(np.asarray(x, np.float32).reshape(-1), (head_dim,))

    # PER KV HEAD, not per query head: V's DC vector differs by head, and a head-shared mean
    # restores the wrong vector (see axq_sdpa's value_column_mean).
    v_mean = np.asarray(sdpa["v_channel_mean"], np.float32).reshape(num_q, head_dim)
    v_mean = v_mean[::kv_groups]
    v_rscale = chan(sdpa["qs_v"])
    hpw = np.asarray(norms["input_layernorm"]).size // PWORD

    out = {
        "rms1_w": pk(norms["input_layernorm"], 1, hpw),
        "rms2_w": pk(norms["post_attention_layernorm"], 1, hpw),
        "q_norm_w": pk(norms["self_attn.q_norm"], 1, head_pw),
        "k_norm_w": pk(norms["self_attn.k_norm"], 1, head_pw),
        **_ddr1_halves("qkv_w", packed.qkv, spec),
        "qkv_p": packed.qkv_params,
        **_ddr1_halves("o_w", packed.o, spec),
        "o_p": packed.o_params,
        **_ddr1_halves("gate_up_w", packed.gate_up, spec),
        "gate_up_p": packed.gate_up_params,
        **_ddr1_halves("down_w", packed.down, spec),
        "down_p": packed.down_params,
        "v_rscale": pk(v_rscale, 1, head_pw),
        "v_scale": pk(1.0 / v_rscale, 1, head_pw),
        "v_mean": pk(v_mean, num_kv, head_pw),
        "sdpa_weights_q_scale": splat(np.asarray(sdpa["qs_w"]).reshape(()), 1, 1),
        "sdpa_denominator_scale": splat(1.0 / np.asarray(sdpa["qs_w"]).reshape(()), 1, 1),
        "sdpa_output_dq_scale": pk(chan(sdpa["output_dq_scale"]), 1, head_pw),
        "gate_sig_lut": np.ascontiguousarray(
            (
                _chained_lut(_sigmoid, *_SIG_RANGE, int(spec["gate_sig_lut"][0][0]))
                if "gate_sig_lut" in spec
                else np.zeros((2, PWORD))
            ),
            dtype=np.float32,
        ),
        "one": splat(1.0, 1),
    }
    return {k: v for k, v in out.items() if k in spec}
