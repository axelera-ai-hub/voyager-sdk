#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""A whole SwiGLU MLP in AxQ8, as four ops (llm.axq_mlp).

    y = down( silu(gate(x)) * up(x) )

built from ``act_had_quant_i8_rvv`` and ``matmul_dpu_chain`` and nothing else::

    x  --act_had_quant--> xq, sx  --matmul_dpu_chain(lanes=2)--> h  (silu(gate)*up, fp32)
    h  --act_had_quant--> hq, sh  --matmul_dpu_chain(lanes=1)--> y

Two matmuls, not three: gate and up share the activation row, so they are two LANES of one
chain and the SiLU and the merge happen on the DPU between the accumulator and the ODR.
Nothing intermediate leaves the datapath, and the only tensor written between the two
stages is ``h`` itself.

WHAT THE FORMAT ASKS OF THE SCHEDULE
====================================
AxQ8 is a rotated per-row activation against a rotated per-output-channel weight, so each
matmul is ONE int32 accumulation over the whole of K (see ``axq4_matmul``). Two
consequences shape everything here:

* **The intermediate has to be re-quantized.** ``h`` is a fresh activation with its own
  distribution, so it goes through ``act_had_quant_i8_rvv`` again -- rotated by the same
  H256 the down-projection's weights carry, with its own per-row scale. This is also where
  SmoothQuant earns its keep: the SwiGLU output is where the massive activation outliers
  are, and ``smooth_down`` folds a per-input-channel scale into the weights at pack time
  and its reciprocal into this quantize at no runtime cost.
* **Gate and up must share a group.** ``_S`` and ``_H`` are properties of the ACTIVATION,
  so two tensors reading one activation must agree on both. Here that is structural rather
  than a rule to remember: they are lanes of a single chain, and there is one
  ``act_had_quant`` in front of them.

The 1/16 in the scales is the normalisation caveat from ``AXQ_FORMAT.md``: the device
Hadamard is unnormalised and ``rotate`` here is orthonormal, so the product overshoots by
the block size' square root. It is folded into the weight scales at pack time.

SCHEDULING, AND WHAT THE NAIVE ONE COSTS
========================================
DDR in, DDR out, no weight pipelining, one core, and the output split only as far as the
arrays force. Correctness first -- the packing and the chain layout are the parts that are
hard to change later, and a schedule is not.

A projection wider than one ``load_imc`` is split over output blocks with ``A.tiles``.
``output_blocks_per_call`` sizes the tile from the tighter of the IMC's 288 pword blocks
and the DPU's 64 per-channel registers, and passes it as ``tile_min`` -- a floor, so the
tiling passes stay free to split further for L1, which a wide layer needs. A Qwen3.5-2B MLP
(hidden 2048, intermediate 6144) is at least 24 tiles for gate_up and 11 for down, and runs
at 2.09% against fp32 at M=1 and 2.20% at M=8. Two limits remain:

* **M is free**, because ``matmul_dpu_chain`` streams the per-row activation scale rather
  than holding it in a register -- see WHAT A PER-ROW OPERAND COSTS there. Measured 1.85%
  at M=4, 1.59% at M=16, 1.58% at M=64, one DPU program throughout.
* **K is not split**, so the reduction has to fit one IMC pass. That is 18432 on Europa
  (though ``AtomicMatMul`` checks against Omega's 16384), which covers every projection up
  to Qwen3.8-27B's down at K=25600. Past that the op needs ``partial``, which
  ``matmul_dpu_chain`` cannot take -- partials and the chain both want IFD1.
* **Weights stream from DDR on every call**, one ``load_imc`` per output tile with no
  pipelining, so a layer moves its whole 38 MB of int8 weights per token. That is the next
  thing to fix, and it is a schedule change rather than an op one.
"""

# mypy: disable-error-code="attr-defined, index, arg-type, type-var, call-overload, assignment"

from dataclasses import dataclass

import numpy as np
import torch
from axelera.compiler.alto import axol
from axelera.compiler.alto import script as A
from axelera.compiler.alto.axol.core.matmul._common import pipeline_dims, shards
from axelera.compiler.alto.compiler.device import MEMORY_SIZES, PWORD, MemoryScope
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
from axelera.config import HardwareGeneration
from tvm import tir

from ..axq import TIERS, AxQEncoded, AxQFormat, encode_rows
from ._rvv import core_ids, shape_of, unique_id
from .act_had_quant_i8_rvv import act_had_quant_i8_rvv
from .matmul import _tile_at
from .matmul_dpu_chain import (
    MatMulChain,
    compile_matmul_chain,
    matmul_dpu_chain,
    mul,
    mul_lane,
    mul_per_row,
    silu,
)
from .rot_int4_rvv import _UNPACK, pack, pack_codes, rotate

#: Europa's IMC, in pword blocks (4 weightsets x 9 x 8), and the DPU's B register file.
IMC_BLOCKS = 288
CHANNEL_REGISTERS = 64

BLOCK = 256
#: The device Hadamard is unnormalised where ``rotate`` is orthonormal; see the docstring.
NORM = 1.0 / np.sqrt(BLOCK)


@dataclass(frozen=True)
class AxQMLPWeights:
    """The packed MLP: exactly the buffers ``axq_mlp`` is handed, plus its two chains.

    ``gate_up`` interleaves the two projections lane-minor in blocks of PWORD, which is
    the layout ``matmul_dpu_chain(lanes=2)`` reads. The smoothing vectors are RECIPROCAL
    per-input-channel scales, already folded into the weights the other way round.
    """

    gate_up: np.ndarray
    gate_up_params: np.ndarray
    gate_up_chain: MatMulChain
    down: np.ndarray
    down_params: np.ndarray
    down_chain: MatMulChain
    gate_up_codes: np.ndarray | None = None
    down_codes: np.ndarray | None = None
    gate_up_fmt: str = "AxQ8"
    down_fmt: str = "AxQ8"
    smooth_gate_up: np.ndarray | None = None
    smooth_down: np.ndarray | None = None

    @property
    def _slots(self) -> list[tuple[str, np.ndarray]]:
        """Every buffer this packing carries, named, in prim_func order. A coded tier adds
        a codes stream beside its weights; a raw one has none, so the arity depends on the
        formats and callers must build the signature from ``arg_names`` rather than assume
        a fixed one."""
        slots = [
            ("gate_up", self.gate_up),
            ("gate_up_codes", self.gate_up_codes),
            ("gate_up_params", self.gate_up_params),
            ("down", self.down),
            ("down_codes", self.down_codes),
            ("down_params", self.down_params),
            ("smooth_gate_up", self.smooth_gate_up),
            ("smooth_down", self.smooth_down),
        ]
        return [(n, b) for n, b in slots if b is not None]

    @property
    def buffers(self) -> list:
        """The runtime inputs, in ``arg_names`` order."""
        return [b for _, b in self._slots]

    @property
    def arg_names(self) -> list[str]:
        """The ``axq_mlp`` argument each of ``buffers`` binds to."""
        return [n for n, _ in self._slots]

    @property
    def formats(self) -> dict:
        return {"gate_up_fmt": self.gate_up_fmt, "down_fmt": self.down_fmt}


def encode(w, *, fmt: str = "AxQ8", smooth=None, hessian=None, gptq_cfg=None) -> AxQEncoded:
    """Choose the integers for one weight matrix. The expensive, once-per-model half.

    SmoothQuant multiplies IN, the rotation follows it (``_S`` before ``_H``), and there is
    one scale per output channel -- the granularity that lets the whole K reduce into a
    single accumulator. The scale comes from ``axq.encode_rows``, which searches for the
    MSE-optimal CLIPPING scale per channel rather than taking a flat absmax: same format,
    same bits, 0.7% less weight error on gate/up and 1.9% on down, for host-side work that
    costs nothing at run time.

    Pass ``hessian`` -- the raw ``X^T X`` a fixture recorded for this matrix's input -- to
    choose the integers with GPTQ instead of round-to-nearest. The scales are NOT re-derived
    from GPTQ's output: they are the RTN grid, which is what ``gptq.solve`` quantizes onto,
    so the result stays bit-compatible with the shipped format -- same ``(q, code, S)``
    streams, different ``q``. Round-tripping GPTQ's dequantized weight back through
    ``encode_rows`` would NOT recover its integers, because the clipping search would see
    different data and pick a different scale.

    ``prepare_hessian`` moves the covariance into the basis the weight is in by the time
    GPTQ sees it -- through the smoothing fold and the rotation both. That is not
    bookkeeping: feeding the raw H inverts the result rather than degrading it, improving
    calibration error while held-out error worsens by the same margin.
    """
    tier = AxQFormat.parse(fmt).tier
    if tier not in (4, 8):
        # The host side is ready -- encode_rows covers every tier and rot_int4_rvv has the
        # packers -- but the DEVICE path is not: a coded tier arrives as sub-byte planes
        # plus a code stream and has to be DMAd to L1 and expanded by rot_int4_unpack_rvv
        # into int8 before load_imc, where AxQ8 feeds load_imc straight from DDR.
        raise NotImplementedError(
            f"{fmt} needs an RVV unpack before load_imc; AxQ8 (raw int8) and AxQ4 "
            "(llm.rot_int4_unpack_rvv) are wired, AxQ6 would need llm.int5_unpack_rvv"
        )
    w = np.asarray(w, np.float64)
    if smooth is not None:
        w = w * np.asarray(smooth, np.float64)[None, :]
    wr = torch.from_numpy(rotate(w, BLOCK)).float()
    q_t, code_t, scale = encode_rows(wr, TIERS[tier])
    if hessian is not None:
        from ..evaluation import gptq as _gptq

        cfg = gptq_cfg or _gptq.GPTQConfig()
        sm = None if smooth is None else torch.as_tensor(np.asarray(smooth), dtype=wr.dtype)
        h = _gptq.prepare_hessian(torch.as_tensor(hessian, dtype=wr.dtype), sm, BLOCK)
        # solve returns the integers as floats (quantize_rotated multiplies them by the
        # scale grid afterwards); the layout wants the same int8 stream encode_rows gives.
        q_t = (
            _gptq.solve(
                wr, h, _gptq.scale_grid(wr, TIERS[tier]), TIERS[tier].qlo, TIERS[tier].qhi, cfg
            )
            .round()
            .to(torch.int8)
        )
    return AxQEncoded(
        q=q_t.numpy(),
        scale=scale.numpy().astype(np.float32),
        code=None if code_t is None or not code_t.numel() else code_t.numpy(),
        fmt=fmt,
    )


def device_layout(enc: AxQEncoded):
    """``AxQEncoded`` -> the buffers the device takes: ``((K, N) int8 blocked, codes, (N,)
    float32 scale)``. Pure layout, and where the unnormalised Hadamard's ``NORM`` is folded
    into the scale."""
    tier = AxQFormat.parse(enc.fmt).tier
    s32 = (enc.scale.astype(np.float64) * NORM).astype(np.float32)
    if tier == 8:
        # (N_blocks, K, PWORD): N on the OUTER axis, so one output tile is a contiguous
        # burst and a K shard of it stays dense. qwen3's orientation; load_imc reads it
        # back with input_is_transposed, so the IMC contents are unchanged.
        n, k = enc.q.shape
        return (
            np.ascontiguousarray(enc.q.reshape(n // PWORD, PWORD, k).transpose(0, 2, 1)),
            None,
            s32,
        )

    # AxQ4. plane_bytes is the FULL output width, which is what makes the packed stream
    # K-major -- [k-chunk][channel], the same axis order as the int8 case -- so a coded
    # tier column-tiles exactly like a raw one and the DMA compacts the slice. The unpack
    # is then told the TILE's width, which is symbolic and legal (verified on device).
    qn, cn = enc.q, enc.code
    n, k = qn.shape
    packed, _ = pack((qn + 8).astype(np.uint8), cn, plane_bytes=n)
    packed = packed.reshape(k // 2, n)
    codes = pack_codes(cn).reshape(k // 16, n)
    return (
        packed.reshape(k // 2, n // PWORD, PWORD).view(np.int8),
        codes.reshape(k // 16, n // PWORD, PWORD).view(np.int8),
        s32,
    )


def _quantize(w: np.ndarray, smooth: np.ndarray | None, fmt: str = "AxQ8"):
    """(N, K) float weights -> ((K, N) int8 blocked, codes, (N,) float32 scale).

    Encode then lay out, for callers that have no reason to hold the two apart.
    """
    return device_layout(encode(w, fmt=fmt, smooth=smooth))


def _reciprocal(smooth: np.ndarray | None, k: int) -> np.ndarray | None:
    """The per-input-channel smoothing scale as the (1, K//PWORD, PWORD) reciprocal buffer
    ``act_had_quant_i8_rvv`` takes."""
    if smooth is None:
        return None
    s = np.asarray(smooth, np.float32).reshape(-1)
    if s.size != k:
        raise ValueError(f"smoothing scale has {s.size} values, expected K={k}.")
    return (1.0 / s).reshape(1, k // PWORD, PWORD).astype(np.float32)


def pack_axq_mlp(
    w_gate,
    w_up,
    w_down,
    *,
    gate_up_fmt="AxQ8",
    down_fmt="AxQ8",
    smooth_gate_up=None,
    smooth_down=None,
):
    """Quantize the three float weight matrices, in torch ``(out, in)`` order.

    The two projections carry INDEPENDENT formats. They are not equally sensitive: on
    Qwen3.5-2B, AxQ6 gate/up with AxQ8 down reaches the same MLP error as AxQ8 gate/up
    with AxQ6 down for 0.75 fewer bits per weight, and AxQ8 gate/up with AxQ4 down is
    beaten outright by uniform AxQ6 while costing 1.08 bits more. ``down`` reads the
    SwiGLU intermediate -- heavy-tailed, and a 3x longer reduction -- so it is where the
    bits belong. gate and up share one format because they share an activation.

    ``smooth_gate_up`` is a per-hidden-channel SmoothQuant scale shared by gate and up
    (they read one activation, so they get one scale); ``smooth_down`` is per intermediate
    channel. Both are optional and neither costs anything at run time.
    """
    _shape = lambda w: (w.q.shape if isinstance(w, AxQEncoded) else np.shape(w))
    inter, hidden = _shape(w_gate)
    if _shape(w_up) != (inter, hidden) or _shape(w_down) != (hidden, inter):
        raise ValueError(
            f"expected gate/up {(inter, hidden)} and down {(hidden, inter)}, got "
            f"{_shape(w_up)} and {_shape(w_down)}."
        )
    for name, size in (("hidden", hidden), ("intermediate", inter)):
        if size % BLOCK:
            raise ValueError(f"{name}={size} must be a multiple of the rotation block {BLOCK}.")

    # Floats or already-encoded, as pack_axq_qkv takes: quantization runs once per model
    # and may have used GPTQ, packing runs per build. See AxQEncoded.
    def _enc(w, sm, f):
        return w if isinstance(w, AxQEncoded) else encode(w, fmt=f, smooth=sm)

    q_gate, c_gate, s_gate = device_layout(_enc(w_gate, smooth_gate_up, gate_up_fmt))
    q_up, c_up, s_up = device_layout(_enc(w_up, smooth_gate_up, gate_up_fmt))
    q_down, c_down, s_down = device_layout(_enc(w_down, smooth_down, down_fmt))

    # The per-row scale comes from the device at run time (act_had_quant_i8_rvv's second
    # output), so the packed row operand is a discarded placeholder -- hence rows=1.
    gate_up_chain, gate_up_params, _rows, _luts = compile_matmul_chain(
        [
            mul(s_gate, dst=0),
            mul_per_row(1.0, dst=0),  # sx BEFORE silu: silu(a*x) != a*silu(x)
            *silu(dst=0, scratch=2),
            mul(s_up, dst=1),
            mul_per_row(dst=1, slot=0),  # the SAME sx, one column of it
            mul_lane(1, dst=0),
        ],
        output_channels=inter,
        rows=1,
    )
    down_chain, down_params, _rows, _luts = compile_matmul_chain(
        [mul(s_down, dst=0), mul_per_row(1.0, dst=0)],
        output_channels=hidden,
        rows=1,
    )

    gate_up_coded = AxQFormat.parse(gate_up_fmt).quantiser.code_max != 0

    def interleave(a, b, k_major):
        """gate and up are two LANES of one chain: block-interleaved, lane-minor.

        A pure permutation of output channels, so it is identical for a packed tier -- but
        the block axis is the outer one for a raw tier and the inner one for a coded tier's
        K-major stream, so the stack axis follows the layout.
        """
        if a is None:
            return None
        return (
            np.stack([a, b], axis=2).reshape(a.shape[0], -1, PWORD)
            if k_major
            else np.stack([a, b], axis=1).reshape(-1, a.shape[1], PWORD)
        )

    return AxQMLPWeights(
        gate_up=interleave(q_gate, q_up, gate_up_coded),
        gate_up_codes=interleave(c_gate, c_up, True),
        gate_up_params=gate_up_params.reshape(-1, PWORD),
        gate_up_chain=gate_up_chain,
        down=q_down,
        down_codes=c_down,
        down_params=down_params.reshape(-1, PWORD),
        down_chain=down_chain,
        gate_up_fmt=gate_up_fmt,
        down_fmt=down_fmt,
        smooth_gate_up=_reciprocal(smooth_gate_up, hidden),
        smooth_down=_reciprocal(smooth_down, inter),
    )


def output_blocks_per_call(k_blocks: int, lanes: int, width: int) -> int:
    """Output blocks one call can cover, from whichever of the two array limits is tighter.

    The IMC holds 288 pword blocks on Europa (4 weightsets x 9 x 8) and the DPU's B file
    holds the chain's per-channel operands, so ``K_BLOCKS * N * lanes <= 288`` and
    ``N * width <= 64``. A wide chain on a short reduction is bounded by the registers,
    everything in a 2B-and-up decoder by the IMC.
    """
    return max(1, min(IMC_BLOCKS // (k_blocks * lanes), CHANNEL_REGISTERS // width))


def _scaled(tile, factor: int):
    """A tile slice scaled by ``factor``, for an operand with several entries per output
    block. ``A.tiles`` yields a Ramp whose lanes ARE the extent, so it has to be rebuilt
    rather than multiplied."""
    return tile if factor == 1 else tir.Ramp(tile.base * factor, tile.stride, tile.lanes * factor)


def _weights_to_imc(weights, codes, k_blocks, wide, imc_slice, max_blocks, core, **kw):
    """Get one tile's weights into the IMC.

    ``plane_bytes`` was the FULL output width at pack time, which makes the stream K-major,
    the same axis order as the int8 case; that is why this is the same column slice. The
    L1 staging buffers are sized to the MAXIMUM tile (a constant the passes can work with)
    and the unpack is told the tile's ACTUAL width, which is symbolic and legal.

    A SECOND DMA CHANNEL DOES NOT PAY *YET*, AND THE REASON MATTERS
    ---------------------------------------------------------------
    ``quantized_matmul_activation`` splits its weight in two along K and gives each half a
    DMA channel, because one HP DMA channel sustains only four outstanding transactions
    where a DDR region needs five or six. A bare copy of the same bytes, GB/s:

        cores        1      2      4      8
        1 channel   33.5   63.6   84.0   83.7    <- saturates at ~84
        2 channels  60.1     -   124.9  165.4    <- reaches the card's ~165

    So the second channel is NOT redundant with cores: one channel tops out at ~84 GB/s
    from four cores on, and only two channels reach ~165. It buys nothing in THIS op today
    (-8% at one core, +0.4% to +3.2% SLOWER at four and eight) for a different reason --
    the projections run at ~40 GB/s, less than half the single-channel ceiling, so DMA
    concurrency is not what binds them and the split only adds a DDR->L1 hop. ``load_imc``
    reads DDR directly while that holds. **Revisit the moment the projections pass ~84
    GB/s**; past that point the split stops being optional.

    A second DDR REGION is a separate question and looks like a dead end: two channels
    split across DDR0 and DDR1 measured 59.9 GB/s against 60.1 for two both in DDR0.
    """
    if codes is None:
        axol.atomic.load_imc(weights.tile(wide, dim=0), imc_slice, input_is_transposed=True)
        return
    k = int(weights.shape[0])
    l1_p = A.alloc_buffer((k, max_blocks), "int8x64", scope=A.L1)
    l1_c = A.alloc_buffer((int(codes.shape[0]), max_blocks), "int8x64", scope=A.L1)
    l1_w = A.alloc_buffer((k * 2, max_blocks), "int8x64", scope=A.L1)
    axol.atomic.copy(weights.tile(wide, dim=1), output=l1_p.tile(wide, dim=1))
    axol.atomic.copy(codes.tile(wide, dim=1), output=l1_c.tile(wide, dim=1))
    with A.Invoke(core=core):
        A.extern(
            _UNPACK,
            l1_p.tile(wide, dim=1),
            l1_c.tile(wide, dim=1),
            l1_w.tile(wide, dim=1),
            wide.lanes * PWORD,
            4,
        )
    axol.atomic.load_imc(l1_w.tile(wide, dim=1), imc_slice)


def ddr1_split(n_rows: int, cores, lanes: int = 1) -> int:
    """Row of a packed (N_blocks, K) projection where its two DDR-region shards meet.

    It MUST fall on a shard boundary: ``project_sharded`` gives each core one contiguous
    band and picks the buffer per band, so a band straddling the cut would read half its
    weights from the wrong buffer. Returns ``n_rows`` (no split) below two cores.
    """
    ids = core_ids(cores)
    if len(ids) < 2:
        # One core owns everything, so there is no band boundary to cut on. Callers pass
        # weights_hi=None here; the shard buffer still has to be declared, so give it one
        # row rather than an empty one.
        return n_rows - lanes
    bands = list(shards(n_rows // lanes, ids))
    return bands[len(bands) // 2][1] * lanes


def rows_sharded(op, x, *args, core_ids=(), **kw):
    """A row-wise quantizer ``op`` (``x`` -> ``(q, scales)``), split over ROWS where it pays.

    Rows are independent (a block-diagonal rotation, a per-row scale), so each core writes a
    contiguous slab of both outputs and holds only its rows in L1.
    """
    bands = [b for b in shards(int(x.shape[0]), core_ids)] if core_ids else []
    if len(bands) <= 1:
        return op(x, *args, **kw)
    kw = {k: v for k, v in kw.items() if k != "core"}
    rows, k_blocks = int(x.shape[0]), int(x.shape[1])
    q = A.alloc_buffer((rows, k_blocks), "int8x64", scope=x.scope())
    sc = A.alloc_buffer((rows, 1), "float32x64", scope=x.scope())
    participants = [core for core, _, _ in bands]
    for core, lo, hi in bands:
        with A.AICore(core=core):
            A.barrier(*participants)
            op(
                x.tile(slice(lo, hi), dim=0),
                *args,
                output=q.tile(slice(lo, hi), dim=0),
                scales=sc.tile(slice(lo, hi), dim=0),
                core=core,
                **kw,
            )
            A.barrier(*participants)
    return q, sc


def project_sharded(
    xq,
    sx,
    weights,
    params,
    chain,
    lanes,
    out_blocks,
    core_ids,
    codes=None,
    output=None,
    pipeline_weights=False,
    weights_hi=None,
    pre=None,
    **kw,
):
    """``_project`` with the OUTPUT CHANNELS split across cores.

    Each core streams only its band of the weight, over its own path to DDR: a projection
    is weight-bandwidth bound. Not M: an M-shard multiplies the weight traffic by the core
    count. The bands write one buffer as a strided last-axis slice, one descriptor per row.

    ``weights_hi`` puts the upper bands in the other DDR region, so each core streams one
    region and the core set drives both; a K split per core would halve each tile's
    contiguous burst for a channel this op cannot use. See ``project_pipelined``.
    """
    bands = [b for b in shards(out_blocks, core_ids)] if core_ids else []
    if len(bands) <= 1:
        return _project(
            xq,
            sx,
            weights,
            params,
            chain,
            lanes,
            out_blocks,
            codes=codes,
            output=output,
            pipeline_weights=pipeline_weights,
            **kw,
        )
    kw = {k: v for k, v in kw.items() if k != "core"}
    out = (
        output
        if output is not None
        else A.alloc_buffer((int(xq.shape[0]), out_blocks), "float32x64", scope=xq.scope())
    )
    participants = [core for core, _, _ in bands]
    # Where the split lands: bands below it read `weights`, above it `weights_hi`. shards()
    # gives equal bands, so an even core count puts the boundary on a band edge.
    # A raw weight is N-major, a coded one keeps its K-major stream, so the band axis
    # follows the layout.
    wdim = 1 if codes is not None else 0
    pre = pre or {}
    for core, lo, hi, w, band in _bands(weights, weights_hi, lanes, out_blocks, bands, wdim):
        with A.AICore(core=core):
            A.barrier(*participants)
            _project(
                xq,
                sx,
                w,
                params.tile(slice(lo * chain.width, hi * chain.width), dim=0),
                chain,
                lanes,
                hi - lo,
                codes=None if codes is None else codes.tile(band, dim=1),  # K-major
                output=out.tile(slice(lo, hi), dim=1),
                core=core,
                pipeline_weights=pipeline_weights,
                stream=pre.get(core),
                **kw,
            )
            A.barrier(*participants)
    return out


def _bands(weights, weights_hi, lanes, out_blocks, bands, wdim=0):
    """(core, lo, hi, weight band, band slice) of each core's output blocks."""
    split = out_blocks if weights_hi is None else int(weights.shape[wdim]) // lanes
    for core, lo, hi in bands:
        src, base = (weights, 0) if hi <= split else (weights_hi, split)
        band = slice((lo - base) * lanes, (hi - base) * lanes)
        yield core, lo, hi, src.tile(band, dim=wdim), band


def prefetch_sharded(
    weights,
    chain,
    lanes,
    out_blocks,
    core_ids,
    weights_hi=None,
    l1=None,
    after=None,
    only=None,
    first=None,
    rows=1,
):
    """Prefetch each core's first slots on channel 1; on channel 0 an RVV staging wait takes it."""
    pre = {}
    bands = list(shards(out_blocks, core_ids)) if core_ids else []
    for core, lo, hi, w, _ in _bands(
        weights, weights_hi, lanes, out_blocks, bands if len(bands) > 1 else []
    ):
        num_tiles = uniform_tiles(int(w.shape[1]) // PWORD, lanes, chain.width, hi - lo)
        if 1 < num_tiles <= _STREAM_MAX_TILES and (only is None or core in only):
            with A.AICore(core=core):
                s = pre[core] = _Stream(
                    w, lanes, hi - lo, num_tiles, core, channel=1, l1=l1, rows=rows
                )
                if after is None:
                    s.start(first)
                elif core in after:
                    after[core].follow.append(s)
    return pre


def _project(
    xq,
    sx,
    weights,
    params,
    chain,
    lanes,
    out_blocks,
    codes=None,
    output=None,
    core=None,
    pipeline_weights=False,
    stream=None,
    **kw,
):
    """One projection, split over output blocks so each call's weights fit the IMC.

    ``output`` writes in place -- the op's declared output for the last projection, rather
    than a fresh allocation that would then have to be copied."""
    rows, k_blocks = xq.shape[0], xq.shape[1]
    per_call = output_blocks_per_call(int(k_blocks), lanes, chain.width)
    kw = {**kw, "core": core}
    if per_call >= out_blocks and codes is None:
        return matmul_dpu_chain(
            xq,
            axol.atomic.load_imc(weights, input_is_transposed=True),
            chain=chain,
            lanes=lanes,
            chain_params=params,
            row_params=sx,
            output=output,
            **kw,
        )

    # Everything is ALLOCATED at full extent and then tiled, the IMC included: a tile's
    # extent is symbolic, and an allocation sized from one breaks any pass that wants a
    # constant shape. The tiling passes size the real regions.
    #
    # tile_min, not num_tiles: the tile must fit the IMC and the DPU's per-channel
    # registers, which the tiling passes do not know about, but they still need to be free
    # to split FURTHER for L1. Forcing the count takes that away and a wide layer then
    # fails to meet the L1 constraint.
    out = (
        output
        if output is not None
        else A.alloc_buffer((rows, out_blocks), "float32x64", scope=xq.scope())
    )
    num_tiles = -(-out_blocks // per_call)
    if pipeline_weights and codes is None and num_tiles > 1:
        num_tiles = uniform_tiles(int(k_blocks), lanes, chain.width, out_blocks)
        if num_tiles <= _STREAM_MAX_TILES:
            return _project_streamed(
                xq,
                sx,
                weights,
                params,
                chain,
                lanes,
                out_blocks,
                num_tiles,
                out,
                stream=stream,
                **kw,
            )
        return project_pipelined(
            xq, sx, weights, params, chain, lanes, out_blocks, num_tiles, out, **kw
        )
    imc = A.alloc_imc((k_blocks, out_blocks * lanes), dtype="int8x4096")
    with A.tiles(out_blocks, tile_min=num_tiles) as tile:
        wide = _scaled(tile, lanes)
        _weights_to_imc(
            weights, codes, k_blocks, wide, imc.tile(wide, dim=1), per_call * lanes, core
        )
        matmul_dpu_chain(
            xq,
            imc.tile(wide, dim=1),
            chain=chain,
            lanes=lanes,
            chain_params=params.tile(_scaled(tile, chain.width), dim=0),
            row_params=sx,
            output=out.tile(tile, dim=1),
            **kw,
        )
    return out


def uniform_tiles(k_blocks, lanes, width, out_blocks) -> int:
    """Fewest tiles that fit the IMC and divide the band, as the pipelined schedules need."""
    t = -(-out_blocks // output_blocks_per_call(k_blocks, lanes, width))
    return next(n for n in range(t, out_blocks + 1) if out_blocks % n == 0)


def _tile_params(params, xq, t, n_per_tile, width) -> dict:
    """Tile ``t``'s chain operands: DPU-direct from the table at one row, else its own slice."""
    if int(xq.shape[0]) == 1:
        return {"chain_params": params, "chain_params_base": t * n_per_tile}
    return {"chain_params": params.tile(_tile_at(t, n_per_tile * width), dim=0)}


#: L1 budget for the streamed schedule's weight slots, and its tile-count ceiling (it unrolls).
_STREAM_L1 = 2 * 1024 * 1024
_STREAM_MAX_TILES = 64
_L1 = MEMORY_SIZES[HardwareGeneration.EUROPA][MemoryScope.L1]


class _Stream:
    """A streamed projection's weight slots; ``follow`` streams launch after its last tile.

    Two slots, or as many as the ``l1`` budget holds, capped by the L1 left beside the
    ``rows`` staged activations and outputs: down at a 128-row chunk gets one, its next
    tile's DMA then overlapping only the datapath.
    """

    def __init__(self, weights, lanes, out_blocks, num_tiles, core, channel=None, l1=None, rows=1):
        self.weights, self.num_tiles, self.core = weights, num_tiles, core
        self.k = k = int(weights.shape[1])
        self.n_per_tile = out_blocks // num_tiles
        self.wide = self.n_per_tile * lanes
        slot = self.wide * k * PWORD
        free = _L1 - rows * (k + out_blocks * PWORD * 4)
        self.n_slots = min(max(2, min(num_tiles, (l1 or _STREAM_L1) // slot)), free // slot)
        if self.n_slots < 1:
            raise ValueError(
                f"a {self.wide}x{k} weight slot ({slot} B) does not fit the "
                f"{free} B of L1 left beside {rows} rows"
            )
        self.uid = unique_id()
        self.slots = [
            A.alloc_buffer((self.wide, k), "int8x64", scope=A.L1) for _ in range(self.n_slots)
        ]
        self.shards = (
            ((0, k // 2, 0), (k // 2, k - k // 2, 1)) if (k // 2) % PWORD == 0 else ((0, k, 0),)
        )
        self.channels, self.channel, self.follow, self.started = {}, channel, [], 0

    def start(self, n=None):
        """Launch the first ``n`` tiles (default one per slot) not yet launched."""
        n = min(n or self.n_slots, self.n_slots, self.num_tiles)
        for t in range(self.started, n):
            self.launch(t, self.channel)
        self.started = max(self.started, n)

    def sid(self, name, *idx):
        return "_".join(["axqs", str(self.uid), name, str(self.core), *map(str, idx)])

    def waits(self, t):
        if t in self.channels:
            A.waits(*(self.sid("w", t, c) for c in self.channels.pop(t)))

    def land(self):
        """Wait every tile in flight, freeing its channel for other waits."""
        with A.AICore(core=self.core):
            for t in list(self.channels):
                self.waits(t)

    def launch(self, t, channel=None):
        """Tile ``t``, K split over both channels, or whole on ``channel``."""
        cols = tir.Ramp(t * self.wide, 1, self.wide)
        shards = self.shards if channel is None else ((0, self.k, channel),)
        self.channels[t] = [c for _, _, c in shards]
        for offset, extent, c in shards:
            band = self.weights.tile(cols, dim=0)
            band = band if extent == self.k else band.tile(tir.Ramp(offset, 1, extent), dim=1)
            axol.atomic.copy(
                band,
                scope=A.L1,
                output=self.slots[t % self.n_slots].tile(tir.Ramp(offset, 1, extent), dim=1),
                channel=c,
                id=self.sid("w", t, c),
                core=self.core,
            )
        if t == self.num_tiles - 1:
            for f in self.follow:
                f.start(1)


def _staged(buf, core):
    """``buf`` copied into a fresh L1 buffer on ``core``."""
    l1 = A.alloc_buffer(shape_of(buf), buf.dtype, scope=A.L1)
    axol.atomic.copy(buf, scope=A.L1, output=l1, core=core)
    return l1


def _project_streamed(
    xq, sx, weights, params, chain, lanes, out_blocks, num_tiles, out, core=None, stream=None, **kw
):
    """``project_pipelined`` refilling each ``_STREAM_L1`` slot once its IMC program is done."""
    k_blocks = int(xq.shape[1])
    params_l1, xq_l1, sx_l1 = (_staged(b, core) for b in (params, xq, sx))
    out_l1 = A.alloc_buffer(shape_of(out), out.dtype, scope=A.L1)
    if stream is not None and stream.num_tiles != num_tiles:
        raise ValueError(f"prefetched stream has {stream.num_tiles} tiles, not {num_tiles}")
    s = stream or _Stream(weights, lanes, out_blocks, num_tiles, core, rows=int(xq.shape[0]))
    s.start()
    imc = A.alloc_imc((k_blocks, s.wide), dtype="int8x4096")
    for t in range(num_tiles):
        s.waits(t)
        axol.atomic.load_imc(
            s.slots[t % s.n_slots], imc, id=s.sid("imc", t), core=core, input_is_transposed=True
        )
        A.waits(s.sid("imc", t))
        if t + s.n_slots < num_tiles:
            s.launch(t + s.n_slots)
        matmul_dpu_chain(
            xq_l1,
            imc,
            chain=chain,
            lanes=lanes,
            row_params=sx_l1,
            output=out_l1.tile(_tile_at(t, s.n_per_tile), dim=1),
            core=core,
            **_tile_params(params_l1, xq, t, s.n_per_tile, chain.width),
            **kw,
        )
    axol.atomic.copy(out_l1, output=out, core=core)
    return out


def project_pipelined(
    xq, sx, weights, params, chain, lanes, out_blocks, num_tiles, out, core=None, **kw
):
    """The tiled projection with tile i+1's weight DMA in flight under tile i's work.

    K is split over the two DMA channels, each half a full K sub-range of the N-major
    ``(N_blocks, K)`` buffer, so both DDR reads stay contiguous and only the L1 write is
    strided. Both halves hold their channel across the datapath, which ``matmul_dpu_chain``
    allows by streaming its per-channel operands off IFD1 from a table staged in L1 once.
    Every other datapath operand is staged once too: one left in L2 gets a stager copy per
    tile.
    """
    k, k_blocks = int(weights.shape[1]), int(xq.shape[1])
    n_per_tile = out_blocks // num_tiles
    wide_per_tile = n_per_tile * lanes
    imc = A.alloc_imc((k_blocks, out_blocks * lanes), dtype="int8x4096")
    # One SEPARATE allocation per slot: a command's hazard region is the whole backing
    # buffer, so two slots carved from one would make the prefetch collide with the IMC
    # load it is meant to overlap.
    slots = [A.alloc_buffer((wide_per_tile, k), "int8x64", scope=A.L1) for _ in range(2)]
    #: (K offset, K extent, DMA channel), as qwen3's _weight_shards.
    shards = ((0, k // 2, 0), (k // 2, k - k // 2, 1)) if (k // 2) % PWORD == 0 else ((0, k, 0),)

    params_l1 = A.alloc_buffer((int(params.shape[0]),), params.dtype, scope=A.L1)
    axol.atomic.copy(params, scope=A.L1, output=params_l1, core=core)
    # One M=1 datapath per row: the tile index is a loop variable, which only the streamed
    # schedule's table read can take, and that reads a row's operands at its buffer base.
    rows = range(int(xq.shape[0]))
    xq_l1, sx_l1 = (
        [A.alloc_buffer((1, int(src.shape[1])), src.dtype, scope=A.L1) for _ in rows]
        for src in (xq, sx)
    )
    for m in rows:
        axol.atomic.copy(xq.tile(slice(m, m + 1), dim=0), scope=A.L1, output=xq_l1[m], core=core)
        axol.atomic.copy(sx.tile(slice(m, m + 1), dim=0), scope=A.L1, output=sx_l1[m], core=core)
    out_l1 = A.alloc_buffer(tuple(int(d) for d in out.shape), out.dtype, scope=A.L1)

    def load_w(index, slot, where=None):
        """Stage output tile ``index`` into ``slot``, one dense DDR burst per K shard."""
        cols = _tile_at(index, wide_per_tile)
        for offset, extent, channel in shards:
            band = weights.tile(cols, dim=0)
            band = band if extent == k else band.tile(tir.Ramp(offset, 1, extent), dim=1)
            axol.atomic.copy(
                band,
                scope=A.L1,
                output=slots[slot].tile(tir.Ramp(offset, 1, extent), dim=1),
                channel=channel,
                id=f"axq_w{channel}_{core}_{slot}",
                core=core,
                where=where,
            )

    # Tile 0 peeled so the datapath is never predicated: a predicated datapath strands an
    # IFD1 descriptor in the FIFO and hangs the board.
    load_w(0, 0)
    with A.tiles(out_blocks, num_tiles=num_tiles) as tile:
        step, _, count = pipeline_dims(tile, out_blocks)
        # A.tiles clamps the last tile; every tile here is uniform and the slots are sized
        # for a full one, so rebuild the ramps from the index.
        t, wide = _tile_at(step, n_per_tile), _tile_at(step, wide_per_tile)
        is_more = step + 1 < count
        # The next tile first: its slot's IMC program was waited for last step.
        for slot in range(2):
            load_w(A.min(step + 1, count - 1), 1 - slot, where=tir.And(is_more, step % 2 == slot))
        for slot in range(2):
            on_slot = step % 2 == slot
            imc_id = f"axq_imc_{core}_{slot}"
            axol.atomic.load_imc(
                slots[slot],
                imc.tile(wide, dim=1),
                id=imc_id,
                core=core,
                input_is_transposed=True,
                where=on_slot,
            )
            with A.when(on_slot):
                A.waits(imc_id)
        for m in rows:
            matmul_dpu_chain(
                xq_l1[m],
                imc.tile(wide, dim=1),
                chain=chain,
                lanes=lanes,
                chain_params=params_l1,
                chain_params_base=step * n_per_tile,
                row_params=sx_l1[m],
                output=out_l1.tile(slice(m, m + 1), dim=0).tile(t, dim=1),
                core=core,
                **kw,
            )
        # After the compute, so every shard stays in flight across it.
        for slot in range(2):
            with A.when(tir.And(is_more, step % 2 == slot)):
                A.waits(*(f"axq_w{c}_{core}_{1 - slot}" for _, _, c in shards))
    axol.atomic.copy(out_l1, output=out, core=core)
    return out


def mlp_sharded(
    xq,
    sx,
    gate_up,
    gate_up_params,
    gate_up_chain,
    inter_blocks,
    down,
    down_params,
    down_chain,
    hidden_blocks,
    core_ids,
    gate_up_hi=None,
    down_hi=None,
    gate_up_codes=None,
    down_codes=None,
    smooth_down=None,
    output=None,
    pipeline_weights=False,
    pre=None,
    prefetch_next=None,
    **kw,
):
    """``AxQMLP``'s body: gate_up, requantize, down (its first slots under the requantize)."""
    dn_pre = (
        prefetch_sharded(
            down,
            down_chain,
            1,
            hidden_blocks,
            core_ids,
            weights_hi=down_hi,
            after=pre or {},
            rows=int(xq.shape[0]),
        )
        if pipeline_weights and down_codes is None
        else {}
    )
    h = project_sharded(
        xq,
        sx,
        gate_up,
        gate_up_params,
        gate_up_chain,
        2,
        inter_blocks,
        core_ids,
        codes=gate_up_codes,
        weights_hi=gate_up_hi,
        pipeline_weights=pipeline_weights,
        pre=pre,
        **kw,
    )
    for s in dn_pre.values():
        s.start()
    if prefetch_next:
        prefetch_next(dn_pre)
    hq, sh = rows_sharded(act_had_quant_i8_rvv, h, rsmooth=smooth_down, core_ids=core_ids, **kw)
    return project_sharded(
        hq,
        sh,
        down,
        down_params,
        down_chain,
        1,
        hidden_blocks,
        core_ids,
        codes=down_codes,
        output=output,
        weights_hi=down_hi,
        pipeline_weights=pipeline_weights,
        pre=dn_pre,
        **kw,
    )


class AxQMLP(ScriptOp):
    """The whole SwiGLU MLP as one op, so it has a boundary the graph can see.

    Registered ``atomic=False``, which is what makes it expandable: ``ExpandOps`` descends
    into a non-atomic op, so ``expand_and_interpret`` replaces this node with the four
    sub-ops and emulates each of THEM. Bare ``interpret`` does not expand, and would demand
    an emulation of the whole MLP from its packed buffers -- see ``emulate``.
    """

    x = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(M, hidden//PWORD) float32x64 activations.",
    )
    xq = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="Pre-quantized activations, when the caller has already rotated "
        "and per-row quantized -- e.g. rms_norm_had_quant_i8_rvv, which "
        "folds the post-attention norm into the same pass. Requires sx.",
    )
    sx = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(rows, 1) float32x64 per-row scales that go with xq.",
    )
    gate_up = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="Packed gate/up weights, lane-interleaved, from pack_axq_mlp.",
    )
    gate_up_params = Arg(
        MetisTypes[tir.Buffer, "..."], description="gate_up chain's per-output-channel operands."
    )
    gate_up_hi = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="Upper output blocks of gate_up, in the OTHER DDR region. "
        "One region peaks near 102 GB/s and the two are additive "
        "only with traffic on both, so this is worth ~2x.",
    )
    down = Arg(MetisTypes[tir.Buffer, "..."], description="Packed down weights.")
    down_hi = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="Upper output blocks of down, in the other DDR region.",
    )
    down_params = Arg(
        MetisTypes[tir.Buffer, "..."], description="down chain's per-output-channel operands."
    )
    gate_up_codes = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="Nibble code stream; required iff gate_up_fmt is coded.",
    )
    down_codes = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="Nibble code stream; required iff down_fmt is coded.",
    )
    gate_up_fmt = Arg(
        str,
        default="AxQ8",
        kw=True,
        description="AxQ format of the gate/up weights; AxQ8 or AxQ4.",
    )
    down_fmt = Arg(
        str, default="AxQ8", kw=True, description="AxQ format of the down weights; AxQ8 or AxQ4."
    )
    gate_up_chain = Arg(
        MatMulChain,
        default=None,
        kw=True,
        description="From pack_axq_mlp: scales, SiLU and the lane merge.",
    )
    down_chain = Arg(MatMulChain, default=None, kw=True, description="From pack_axq_mlp.")
    smooth_gate_up = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="Reciprocal per-hidden-channel SmoothQuant scale.",
    )
    smooth_down = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="Reciprocal per-intermediate-channel SmoothQuant scale.",
    )
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="(M, hidden//PWORD) float32x64, or None to allocate.",
    )
    pipeline_weights = Arg(
        bool,
        default=False,
        kw=True,
        description="Software-pipeline the output-tile loop. Requires chain_params in "
        "DDR1 -- see project_pipelined. Off by default because the predicated "
        "blocks it emits are not something expand_and_interpret models, so it "
        "is validated against the plain schedule ON DEVICE instead.",
    )
    cores = Arg(
        int | None,
        default=None,
        kw=True,
        description="AI cores to spread the work over. The split differs by phase "
        "and is chosen from M: see implementation().",
    )
    core = Arg(
        int | None,
        default=None,
        kw=True,
        description="Pin the whole MLP to one core. Ignored when cores > 1.",
    )
    generation = Arg(HardwareGeneration | None, default=None, kw=True)

    def _src(self):
        return self.x if self.x is not None else self.xq

    def validate(self) -> None:
        pre = self.xq is not None
        if pre != (self.sx is not None):
            raise ValueError("xq and sx must be given together")
        if (self.x is None) == (not pre):
            raise ValueError(
                "pass exactly one of x (quantized here) or xq/sx (already "
                "quantized, e.g. by rms_norm_had_quant_i8_rvv)"
            )
        shape = tuple(int(s) for s in self._src().shape)
        if len(shape) != 2:
            raise ValueError(f"x must be (M, hidden//PWORD) lane-packed, got {shape}")
        if self.x is not None and self.x.dtype != "float32x64":
            raise ValueError(f"x dtype must be 'float32x64', got '{self.x.dtype}'")
        gu_blocks = self._n_blocks(self.gate_up, "gate_up") + (
            0 if self.gate_up_hi is None else self._n_blocks(self.gate_up_hi, "gate_up")
        )
        if gu_blocks % 2:
            raise ValueError(
                f"gate_up carries two lanes so its block count must be even, got {gu_blocks}"
            )
        if self._hidden_blocks() != shape[1]:
            raise ValueError(
                f"down projects back to hidden: expected {shape[1]} blocks, "
                f"got {self._hidden_blocks()}"
            )

        for name in ("gate_up_chain", "down_chain"):
            if getattr(self, name) is None:
                raise ValueError(f"{name} is required; both come from pack_axq_mlp")
        # A codes stream is not optional decoration: it is required exactly when the tier
        # has a code, and meaningless when it does not. Pairing them here is the whole
        # reason the formats are op arguments rather than staying host-side.
        for side in ("gate_up", "down"):
            fmt = getattr(self, f"{side}_fmt")
            coded = AxQFormat.parse(fmt).quantiser.code_max != 0
            has = getattr(self, f"{side}_codes") is not None
            if coded and not has:
                raise ValueError(f"{fmt} weights carry a code, so {side}_codes is required")
            if has and not coded:
                raise ValueError(f"{fmt} has no code, so {side}_codes must be None")

    def infer_outputs(self) -> dict[str, BufferInfo]:
        src = self._src()
        # Both halves: with down split across the DDR regions, down.shape[1] is only the
        # lower one, and sizing the output from it silently produces half a projection.
        return {
            "output": BufferInfo(
                shape=(int(src.shape[0]), self._hidden_blocks()),
                dtype="float32x64",
                scope=src.scope(),
            )
        }

    def _n_blocks(self, buf, side: str) -> int:
        """Output blocks of a packed weight: dim 0 for a raw tier, dim 1 for a coded one."""
        coded = AxQFormat.parse(getattr(self, f"{side}_fmt")).quantiser.code_max != 0
        return int(buf.shape[1 if coded else 0])

    def _hidden_blocks(self) -> int:
        return self._n_blocks(self.down, "down") + (
            0 if self.down_hi is None else self._n_blocks(self.down_hi, "down")
        )

    def implementation(self) -> None:
        """Both projections N-sharded; the quantize passes M-sharded when M allows it.

        There is one schedule, and M picks which half of it does the work -- no phase
        flag, because the phase is only ever a statement about M. Measured per MLP on
        Qwen3.5-0.8B, one core, in us:

            M      quantize x   gate_up   requantize h   down    total
            1        49 (*)       295          41         179     565
            128     277 (*)       564         787         239    1866
            (*) includes the graph's fixed per-call cost, which the prefix
                differences this came from leave in the first stage.

        So decode is weight traffic in the projections and prefill is the RVV quantize,
        and the two levers are the ones that apply: N-shard the projections either way,
        and M-shard the quantize when there is more than a row per core.
        """
        kw = {"generation": self.generation, "core": self.core}
        proj = {**kw, "pipeline_weights": bool(self.pipeline_weights)}
        ids = core_ids(self.cores)
        hidden_blocks = self._hidden_blocks()
        inter_blocks = (
            self._n_blocks(self.gate_up, "gate_up")
            + (0 if self.gate_up_hi is None else self._n_blocks(self.gate_up_hi, "gate_up"))
        ) // 2
        if self.xq is not None:
            xq, sx = self.xq, self.sx
        else:
            xq, sx = rows_sharded(
                act_had_quant_i8_rvv, self.x, rsmooth=self.smooth_gate_up, core_ids=ids, **kw
            )
        mlp_sharded(
            xq,
            sx,
            self.gate_up,
            self.gate_up_params,
            self.gate_up_chain,
            inter_blocks,
            self.down,
            self.down_params,
            self.down_chain,
            hidden_blocks,
            ids,
            gate_up_hi=self.gate_up_hi,
            down_hi=self.down_hi,
            gate_up_codes=self.gate_up_codes,
            down_codes=self.down_codes,
            smooth_down=self.smooth_down,
            output=self.output,
            **proj,
        )

    def emulate(self) -> None:  # type: ignore[override]
        coded = any(
            AxQFormat.parse(f).quantiser.code_max for f in (self.gate_up_fmt, self.down_fmt)
        )
        raise NotImplementedError(
            "a coded tier's RVV unpack sits in this op's own body inside A.Invoke, which is "
            "block script, and ExpandOps refuses to expand a body containing it under "
            "expand_to_blockscript=False -- so a coded tier is DEVICE-ONLY for now. Give "
            "both projections AxQ8 to emulate, or compile for the device."
            if coded
            else "axq_mlp is a composition; run it through expand_and_interpret, which descends "
            "into a non-atomic op and emulates the four sub-ops. Emulating it directly "
            "would mean inverting both the packed weight layout and the compiled chain, "
            "duplicating pack_axq_mlp and compile_matmul_chain. For a float mirror of the "
            "whole op, use reference()."
        )


axq_mlp = register_op(AxQMLP, "llm.axq_mlp", generation=HardwareGeneration.EUROPA, atomic=False)


def reference(x, w_gate, w_up, w_down) -> np.ndarray:
    """Float mirror, in torch weight order. What the quantized path is measured against."""
    x = np.asarray(x, np.float64)
    gate = x @ np.asarray(w_gate, np.float64).T
    up = x @ np.asarray(w_up, np.float64).T
    return (gate / (1.0 + np.exp(-gate)) * up) @ np.asarray(w_down, np.float64).T
