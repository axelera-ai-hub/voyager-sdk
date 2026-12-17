#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""The q/k/v projections as ONE matmul in AxQ8 (llm.axq_qkv).

    q, gate, k, v = split( qkv(x) )

built from ``act_had_quant_i8_rvv`` and ``matmul_dpu_chain``, exactly as ``axq_mlp`` is::

    x --act_had_quant--> xq, sx --matmul_dpu_chain(lanes=1)--> [q | gate | k | v]  (fp32)

WHY ONE MATMUL, AND WHY IT IS FREE
==================================
q, k and v read the SAME activation -- ``smoothquant_groups`` already forces them into one
group so they share a smoothing factor and identical activation quant params -- so the
three weight matrices concatenate along OUTPUT channels into one projection. That argument
never mentions three, or q/k/v: ``pack_axq_qkv`` fuses ANY projections reading one
activation, which is what lets the linear-attention layer put its in_proj_qkv, z, b and a
through a single matmul.

**The fusion is bit-exact, not merely equivalent.** ``_quantize`` gives one scale per
output channel from ``encode_rows``' per-channel MSE clipping search, so quantizing
``[Wq; Wk; Wv]`` concatenated produces the identical int8 and the identical scale vector as
quantizing them separately -- verified against adversarial inputs (k's distribution 4x
wider than q's, v's 20x narrower, plus a 40x outlier row, which is what would expose a
per-TENSOR scale). SmoothQuant multiplies on the INPUT axis and is shared; the rotation
follows on the same axis; GPTQ propagates error along the input axis within each output row
independently. So the packed fused tensor IS the three packed tensors concatenated on the
output-block axis, and ``pack_axq_qkv`` can be handed already-packed weights.

Which makes this purely a THROUGHPUT change. The win is GQA shape asymmetry: with
num_heads = 4 * num_kv_heads, q(+gate) is 8x the width of k or v, so at cores=8 k and v
shard to **64 output channels -- exactly one PWORD** each. Those are degenerate matmuls
paying a full launch and weight stream for a sliver of a 288-block IMC. Fused, the output
is one uniform run.

SIMPLER THAN axq_mlp
====================
gate and up need ``lanes=2`` because the DPU MERGES them (``silu(gate) * up``) between the
accumulator and the ODR. q, k and v have no cross-term -- they go to different consumers --
so this is ONE lane, and the chain is the trivial ``[mul(scale), mul_per_row]`` that
``axq_mlp`` uses for ``down``. There is also no intermediate to re-quantize, so one
``act_had_quant`` and one chain is the whole op.

The output is the CONCATENATION, in ``[q | gate | k | v]`` order; splitting it is the
caller's job. q_proj emits query AND the attention output gate (hence its ``2 * head_dim``
per head on Qwen3.5), so the split has four pieces, not three, and the gate's sigmoid
belongs wherever that split happens.

MIXED PRECISION IS STILL AVAILABLE
==================================
Fusing does NOT commit q, k and v to one tier. Coded tiers pack one plane per OUTPUT BLOCK
and ``_project``'s tiling is always in whole output blocks, and the three matrices occupy
contiguous block-aligned ranges, so a fused tensor can carry a different tier per range.
That matters because the GGUF ecosystem allocates bits per matrix -- llama.cpp's Q4_K_M and
Unsloth's UD-Q4_K_XL both give ``attn_v`` ~1.4 bits more than ``attn_q``/``attn_k`` -- and
our own per-matrix scoring agrees that v is the hardest of the three on every layer but the
last (see the ``axqkv`` op-suite entry). This op takes ONE format today because that is
what is measured; the packer is where a per-range one would go.
"""

from dataclasses import dataclass

import numpy as np
from axelera.compiler.alto.compiler.device import PWORD
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
from tvm import tir

from .act_had_quant_i8_rvv import act_had_quant_i8_rvv
from .axq_mlp import (
    BLOCK,
    AxQEncoded,
    core_ids,
    device_layout,
    project_sharded,
    rows_sharded,
    _reciprocal,
    encode,
)
from ..axq import AxQFormat
from .matmul_dpu_chain import MatMulChain, compile_matmul_chain, mul, mul_per_row


@dataclass
class AxQQKVWeights:
    """The packed projections: exactly the buffers ``axq_qkv`` is handed, plus its chain.

    ``qkv`` is the three matrices concatenated on the output-block axis -- a plain
    concatenation, since each output channel carries its own scale. ``smooth`` is a
    RECIPROCAL per-input-channel scale, already folded into the weights the other way
    round, and there is only one because q/k/v read one activation.
    """

    qkv: np.ndarray
    qkv_params: np.ndarray
    qkv_chain: MatMulChain
    #: Output channels of each matrix, in order, so the caller can split the result.
    widths: tuple[int, ...]
    qkv_codes: np.ndarray | None = None
    qkv_fmt: str = "AxQ8"
    smooth: np.ndarray | None = None

    @property
    def _slots(self) -> list[tuple[str, np.ndarray]]:
        slots = [
            ("qkv", self.qkv),
            ("qkv_codes", self.qkv_codes),
            ("qkv_params", self.qkv_params),
            ("smooth", self.smooth),
        ]
        return [(n, b) for n, b in slots if b is not None]

    @property
    def buffers(self) -> list:
        return [b for _, b in self._slots]

    @property
    def arg_names(self) -> list[str]:
        return [n for n, _ in self._slots]


def pack_axq_qkv(*mats, fmt: str = "AxQ8", smooth=None) -> AxQQKVWeights:
    """Quantize the float weight matrices, in torch ``(out, in)`` order, and fuse them.

    ANY set of projections that read one activation, not only three: the linear-attention
    in-projection fuses four (qkv, z, b, a) and the argument is identical -- one activation
    means one ``_S`` and one rotation, and every output row is encoded independently. b and
    a emit fewer channels than a PWORD, so the caller pads them to a whole block; a padded
    row is all-zero, which ``encode_rows`` clamps to a 1e-30 scale and never divides by.

    One ``smooth`` for all of them: they read one activation, so ``_S`` -- a property of
    that activation -- has to be shared, and ``smoothquant_groups`` already enforces it
    upstream.

    They also take ONE format, unlike ``pack_axq_mlp``'s two. That is a measurement gap
    rather than a limitation: per-matrix scoring says v is ~2.3x q's error and k ~2.1x, at
    every tier, so a per-range tier is worth trying -- but nothing has measured what it buys
    end to end, and Q/K errors reach the output through a softmax that may absorb them.
    """
    if len(mats) < 2:
        raise ValueError("pack_axq_qkv fuses two or more projections; got " f"{len(mats)}.")
    names = list("qkv") if len(mats) == 3 else [f"matrix {i}" for i in range(len(mats))]
    # Either float matrices or already-encoded ones: quantization is a once-per-model step
    # that may have run GPTQ with calibration statistics, and packing has no business
    # repeating it per build configuration. See axq_mlp.AxQEncoded.
    encs = [w if isinstance(w, AxQEncoded) else encode(w, fmt=fmt, smooth=smooth) for w in mats]
    k_in = int(encs[0].q.shape[1])
    for name, e in zip(names[1:], encs[1:]):
        if int(e.q.shape[1]) != k_in:
            raise ValueError(
                f"every projection must share its input width to fuse into one matmul; "
                f"{names[0]} has {k_in}, {name} has {int(e.q.shape[1])}."
            )
    if k_in % BLOCK:
        raise ValueError(f"input width {k_in} must be a multiple of the rotation block {BLOCK}.")
    widths = tuple(int(e.q.shape[0]) for e in encs)
    for name, n in zip(names, widths):
        if n % PWORD:
            raise ValueError(
                f"{name}'s {n} output channels must be a multiple of {PWORD}: the "
                "matrices concatenate on the output-BLOCK axis."
            )

    packed = [device_layout(e) for e in encs]
    # Concatenating on the output-block axis IS the fused packing -- verified bit-exact
    # against quantizing the concatenation, because every output row is encoded
    # independently.
    # A raw tier packs (N_blocks, K) so the output-block axis is 0; a coded tier keeps its
    # K-major stream, where it is 1.
    coded = AxQFormat.parse(fmt).quantiser.code_max != 0
    q_cat = np.concatenate([p[0] for p in packed], axis=1 if coded else 0)
    c_cat = None if packed[0][1] is None else np.concatenate([p[1] for p in packed], axis=1)
    s_cat = np.concatenate([np.asarray(p[2]).reshape(-1) for p in packed])

    # The per-row scale arrives from the device at run time (act_had_quant_i8_rvv's second
    # output), so the packed row operand is a discarded placeholder -- hence rows=1.
    chain, params, _rows, _luts = compile_matmul_chain(
        [mul(s_cat, dst=0), mul_per_row(1.0, dst=0)],
        output_channels=sum(widths),
        rows=1,
    )
    return AxQQKVWeights(
        qkv=q_cat,
        qkv_codes=c_cat,
        qkv_params=params.reshape(-1, PWORD),
        qkv_chain=chain,
        widths=widths,
        qkv_fmt=fmt,
        smooth=_reciprocal(smooth, k_in),
    )


class AxQQKV(ScriptOp):
    """The q/k/v projections as one op, so the graph sees one matmul where there were three.

    Registered ``atomic=False`` like ``axq_mlp``, so ``ExpandOps`` descends into it and
    ``expand_and_interpret`` emulates the two sub-ops rather than needing an ``emulate``
    that would have to invert the packed layout and the compiled chain.
    """

    x = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(rows, hidden_blocks) float32x64 activations, quantized here by "
        "act_had_quant_i8_rvv. Mutually exclusive with xq/sx.",
    )
    xq = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="Pre-quantized activations, when the caller has already rotated "
        "and per-row quantized -- e.g. rms_norm_had_quant_i8_rvv, which "
        "folds the input RMSNorm into the same pass. Requires sx.",
    )
    sx = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(rows, 1) float32x64 per-row scales that go with xq.",
    )
    qkv = Arg(MetisTypes[tir.Buffer, "..."], description="Packed q|k|v weights.")
    qkv_params = Arg(
        MetisTypes[tir.Buffer, "..."], description="The chain's per-output-channel operands."
    )
    qkv_hi = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="Upper output blocks of qkv, in the OTHER DDR region. One "
        "region peaks near 57 GB/s over eight cores and the two are "
        "additive only with traffic on both.",
    )
    pipeline_weights = Arg(
        bool,
        default=False,
        kw=True,
        description="Prefetch tile i+1's weights under tile i's "
        "datapath and split its K over both DMA channels. "
        "Decode only, as in axq_mlp.",
    )
    qkv_codes = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="Coded-tier plane stream, or None for a raw tier.",
    )
    qkv_fmt = Arg(str, default="AxQ8", kw=True, description="AxQ format of the weights.")
    qkv_chain = Arg(MatMulChain, default=None, kw=True, description="From pack_axq_qkv.")
    smooth = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="Reciprocal per-input-channel SmoothQuant scale, or None.",
    )
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(rows, out_blocks) float32x64, [q|gate|k|v].",
    )
    cores = Arg(
        int | None,
        default=None,
        kw=True,
        description="N-shard the projection across this many AI cores. Output "
        "channels are independent, so the bands need no reduction; "
        "single-core the op reaches only ~15% of the card's 165 GB/s.",
    )
    core = Arg(
        int | None,
        default=None,
        kw=True,
        description="Pin the whole projection to one core. Ignored when cores > 1.",
    )
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def validate(self) -> None:
        pre = self.xq is not None
        if pre != (self.sx is not None):
            raise ValueError("xq and sx must be given together")
        if (self.x is None) == (not pre):
            raise ValueError(
                "pass exactly one of x (quantized here) or xq/sx (already "
                "quantized, e.g. by rms_norm_had_quant_i8_rvv)"
            )
        if self.qkv_chain is None:
            raise ValueError(
                "axq_qkv needs the chain pack_axq_qkv compiled beside the "
                "weights; the scales live in it."
            )
        src = self.x if self.x is not None else self.xq
        if int(src.shape[1]) * PWORD % BLOCK:
            raise ValueError(
                f"hidden width {int(src.shape[1]) * PWORD} must be a multiple of the "
                f"rotation block {BLOCK}."
            )

    def _n_blocks(self) -> int:
        """Output blocks: dim 0 for a raw tier's (N_blocks, K), dim 1 for a coded stream.

        Both halves when the weight is split across the DDR regions, since sizing the
        output from the lower one alone silently produces half a projection.
        """
        coded = AxQFormat.parse(self.qkv_fmt).quantiser.code_max != 0
        axis = 1 if coded else 0
        return int(self.qkv.shape[axis]) + (
            0 if self.qkv_hi is None else int(self.qkv_hi.shape[axis])
        )

    def infer_outputs(self) -> dict[str, BufferInfo]:
        src = self.x if self.x is not None else self.xq
        return {
            "output": BufferInfo(
                shape=(int(src.shape[0]), self._n_blocks()), dtype="float32x64", scope=src.scope()
            )
        }

    def implementation(self) -> None:
        kw = {"generation": self.generation, "core": self.core}
        ids = core_ids(self.cores)
        if self.xq is not None:
            xq, sx = self.xq, self.sx
        else:
            xq, sx = rows_sharded(
                act_had_quant_i8_rvv, self.x, rsmooth=self.smooth, core_ids=ids, **kw
            )
        project_sharded(
            xq,
            sx,
            self.qkv,
            self.qkv_params,
            self.qkv_chain,
            1,
            self._n_blocks(),
            ids,
            codes=self.qkv_codes,
            output=self.output,
            weights_hi=self.qkv_hi,
            pipeline_weights=bool(self.pipeline_weights),
            **kw,
        )

    def emulate(self) -> None:  # type: ignore[override]
        raise NotImplementedError(
            "axq_qkv is a composition; run it through expand_and_interpret, which descends "
            "into a non-atomic op and emulates the two sub-ops. Emulating it directly would "
            "mean inverting the packed weight layout and the compiled chain, duplicating "
            "pack_axq_qkv and compile_matmul_chain. For a float mirror, use reference()."
        )


axq_qkv = register_op(AxQQKV, "llm.axq_qkv", generation=HardwareGeneration.EUROPA, atomic=False)


def reference(x, w_q, w_k, w_v) -> np.ndarray:
    """Float mirror, in torch weight order: the concatenation the op computes."""
    x = np.asarray(x, np.float64)
    return np.concatenate([x @ np.asarray(w, np.float64).T for w in (w_q, w_k, w_v)], axis=-1)
