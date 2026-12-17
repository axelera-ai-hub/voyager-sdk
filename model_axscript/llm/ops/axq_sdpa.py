#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""AxQ scaled dot-product attention for Europa (llm.axq_sdpa).

The attention counterpart of llm.axq_mlp: the AxQ quantization scheme baked in, with
no toggles. Everything llm.sdpa_flash_europa exposes as an opt-in flag is UNCONDITIONAL
here, because each was measured to pay for itself on device and a flag that is always on
is just a way to ship the wrong default. On real Qwen3.5-2B layer 23 at 32k decode,
against exact fp32 attention:

    sdpa_flash_europa, all flags off        0.0649
      + quantized denominator               0.0141     4.6x
      + per-channel V dequant               0.0098
      + per-tile P scale                    0.0083     7.8x overall

The three, and why they are not optional:

* **Quantized denominator.** l is summed from the ROUNDED P the matmul actually
  multiplies, not the raw one. The numerator drops every weight below half a quant step
  while a raw denominator still counts it, so the lost mass is a systematic downward
  BIAS -- which is why error tracked lost mass so tightly (17.7% mass, 16.95% error).
  Needs ``denominator_scale``, hence that operand is REQUIRED.
* **Per-tile P scale.** P is quantized against each tile's own row max, not the running
  max, so it spans the full int8 grid in every tile; ``beta = exp(tile_max - m_new)``
  returns the contribution to the global scale. Only the tile holding the global max has
  ``tile_max == m_new``, so otherwise most tiles use a fraction of the grid. Measured at
  -0.01% throughput (0.015% noise floor).
* **Per-channel V dequant.** ``attention_output_dequantizer_scale`` is a PWORD vector per
  output block, and a vector's lanes ARE channels -- so per-channel costs an index, not
  work. A per-tensor operand is REJECTED rather than silently accepted, since it would
  give up ~48% of the V residual. See ``modules.enable_per_channel_v`` for the host side.

Q/K quantization contributes nothing at long context once the denominator is fixed, so
there is deliberately no Q/K rotation here. ``llm.sdpa_flash_europa`` remains the general,
toggleable op; this one is the opinionated AxQ kernel.

Like llm.sdpa_flash_europa it diverges from llm.sdpa_flash (see that module for the full
algorithm description) in one respect: exp(x) and 1/x are computed with Europa's native
DPU unary-function instructions (``tir_ops.dpu_unary``, ``DPU_UNARY_OP.EXP2`` /
``RECIP`` -- see axelera.compiler.alto.script.extensions.dpu_ops) instead of the
LUT-chain approximations sdpa_flash uses on both generations. exp(x) = 2^(x *
log2(e)), so EXP2's argument must be pre-scaled by log2(e). Rather than an
extra DPU multiply per exp call, log2(e) is folded HOST-SIDE into the two
additive terms that make up that argument before it ever reaches the DPU: the
qk dot-product ``scale`` (folded into ``key_token_scale``) and the causal-mask-synthesis
fill value (see ``_step`` in ``implementation()``) -- so ``x`` (the score,
after dequant/scale/mask) and ``m`` (its running max) both live in the
"log2(e)-scaled" domain throughout, and EXP2 can consume ``x - m`` directly,
with zero extra DPU ops. 1/x needs no LUT at all, RECIP is a direct hardware
reciprocal (optionally refined by the existing Newton-Raphson step). This
drops the ``exp_lut``/``inv_lut``/``exp_method``/``inv_method``
operands entirely, so the positional call signature differs from sdpa_flash's --
see ``_bench_sdpa_flash.py``'s ``build_flash_europa_module``. Kept as a separate
op (rather than a generation branch inside sdpa_flash) so the two implementations
can be benchmarked against each other on the same device.

A drop-in alternative to axol.core.scaled_dot_product_attention that tiles BOTH
the **context / KV dimension** and (optionally) the **query / seq dimension**, so
L1 + IMC footprint becomes independent of context length and of seq length. This
is the structural fix for long-context prefill, where the core op (which holds the
FULL K, V and the (seq, context) score row resident per head) overflows L1 / IMC.

Schedule (seq-outer, KV-mid, seq-row-inner)
-------------------------------------------
For each head we loop over query/seq tiles of ``seq_tile`` rows (``seq_tile=0`` ->
the whole seq, no tiling), and within each, over KV tiles of ``kv_tile_blocks``
PWORD-blocks. Per KV tile we DMA only that tile's K, V and mask slice (all
O(kv_tile)) and run an **online softmax**, carrying per-query-row running state in
L1 -- sized to the seq tile, so resident state is O(seq_tile * kv_tile):

    m  running max       (seq_tile, 1) float32
    l  running denom      (seq_tile, 1) float32
    O  output accumulator (seq_tile, dv_blocks) float32

Query blocks are independent (no cross-block state); the cost of seq tiling is
re-streaming K/V per seq block. Tiling either axis trades L1 footprint against
re-loads / datapath count -- e.g. a bigger seq_tile lets kv_tile shrink and vice
versa.

Per KV tile ``j`` (online softmax, cf. Dao et al. FlashAttention) -- 3 datapaths:

    S_j      = Q @ K_jᵀ            (dequant, ·scale, + mask tile)        [1 qk_softmax]
    m_new    = max(m_old, rowmax S_j)
    alpha    = exp(m_old - m_new) = EXP2((m_old - m_new) * log2(e))
    P_j      = exp(S_j - m_new)   = EXP2((S_j - m_new) * log2(e))
    l_new    = alpha·l_old + rowsum P_j
    O_new    = alpha·O_old + (quant(P_j)·V_j)·output_dq                  [2 pv_accumulate]
and after the loop ``O_out = O · (1/l)``                                 [3 normalize]

The KV loop is a single uniform ``A.serial`` runtime loop (constant program
source; the compiler unrolls it). There is NO first-tile special case in the
datapath: the carry is initialised to ``m=-BIG, l=0, O=0`` (``atomic.full`` before
the loop), so the general update handles tile 0 for free -- ``m_new = max(-BIG,
rowmax) = rowmax``; ``alpha = exp(m_old-m_new) ~ 0`` multiplies only the zero
O_old/l_old, so ``l_new = s`` and ``O = contrib``. This is the standard flash-
attention initialisation, and it matters here beyond elegance: an earlier version
branched on the (unrolled) tile index with ``A.Select``/``A.If``, but the compiler
folds that branch to a constant per unrolled copy and there is no intra-DPU scalar
DCE before register allocation, so the folded-away branch's producers became dead
DPU instructions the allocator could not place (compile failed at kv>=4). A branch-
free body has no dead code to begin with.

Keeping the body uniform (one K/V/mask load per iteration) is also what keeps it
correct against ``InjectDMAs``: an earlier peel-first/peel-last version was wrong on
device because ``InjectDMAs`` (which runs on the rolled loop, before unrolling)
hoisted the peeled tile's key load into the shared staging buffer ahead of the
middle tiles, clobbering it. With no peeled block there is nothing to hoist.

The per-row running state (m, l, alpha) is carried in **L1** (cf. the core op's
scores_with_stats), NOT in DPU register banks, so there is no seq-tile cap. That
costs extra IFD inputs, and the IFD has only two ports -- each backed by a SINGLE
physical hardware stream whose address generator runs ONE pattern (a contiguous/
constant-stride run). Two separate IR streams on a port collide on that one channel
(it compiles but silently mis-addresses every row but the first); so does a stream
that advances for one push then reads a fixed offset for the next. But two logical
inputs CAN share a port if they are laid out contiguously in ONE buffer and read as
a single run. That is how the two extra port-1 inputs are folded back in so the
algorithm needs only 3 datapaths/tile, not 5:
  * QK reads ``qk_port1[m, :] = [dq_row, (sk_0, mask_0).., m_old, l_old]`` (one f16
    run; the int8 mask is cast at staging) on port 1, query MVM on port 0. The
    per-token K scales ride this run, interleaved with the mask, rather than being
    read from L1 inside the DPU: registers are banked per ARRAY, an instruction may
    read at most ONE bank-B source, and bank A is only 8 deep -- so ``x[i] * sk[i]``
    off a second kvtb-wide array forces that array wholly into bank A and fails
    allocation from kvtb=8 up. A stream source occupies no bank.
  * P@V runs ONE datapath per query row (re-streaming P per output block, as the QK
    matmul re-streams the query) and reads ``out_state[m, 0:dv+1] = [O_old.., alpha]``
    (alpha in the last column) as one contiguous port-1 run.

``max()`` keeps both EXP2 arguments <= 0, so alpha and P_j are always in (0, 1]
-- not required by the hardware op (EXP2 is not domain-restricted the way the
neg-exp LUT was), but it's what the online-softmax algorithm needs regardless.

K/V/mask are addressed as a leading index into reshaped views (context dim split
as ``(n_tiles, kv_tile_ctx)``) so a runtime-``t`` slice ``view[..., t, ...]``
lowers cleanly; this requires context_len and the mask to be exact multiples of
the tile (else NotImplementedError -- a partial-last-tile path is future work).

Numerics
--------
The online rescale (alpha multiplies + per-tile P re-quantization) adds float18
rounding the one-shot softmax does not have, so -- unlike sdpa_decode -- emulate
does NOT delegate to the core reference; it models the online algorithm in
float18 with the same EXP2/RECIP ops, reductions and accumulation order as the
datapaths (numpy's exact exp2/reciprocal stand in for the hardware ops, each
f18-rounded the same way a LUT lookup's result was). The online recombination
tracks the one-shot schedule to ~1e-2 relative for ctx >= 512 (test_sdpa_flash.py
validates emulation vs the fakequant reference and AICORE_SIM vs emulation).
"""
import logging
import math

from axelera.compiler.alto.axol.common import sliced
from axelera.compiler.alto.axol.core.matmul._common import shards
from axelera.compiler.alto.axol.core.scaled_dot_product_attention import (
    _check_python_args,
    atomic,
    core,
)
from axelera.compiler.alto.compiler import emulation as emu
from axelera.compiler.alto.compiler.config import HardwareGeneration
from axelera.compiler.alto.compiler.dtypes import MetisTypes
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, ScriptOp, register_op
import axelera.compiler.alto.script as A
import axelera.compiler.backend.tir.ops as tir_ops
from axelera.compiler.config import get_compiler_config
import numpy as np
from tvm import tir
from tvm.tir import BufferLoad, BufferSlice, Ramp
from tvm.topi.axelera.softmax import _reduce_add_f18, _reduce_adder_tree

from ._rvv import unique_id

# mypy: disable-error-code="attr-defined, index, arg-type"
# flake8: noqa: C901

PWORD = get_compiler_config().pword_len
_logger = logging.getLogger(__name__)

_F18 = "float18x64"
_F32 = "float32x64"
# Per-row online-softmax state (P/m/l/alpha + the fused mask|m|l run) is stored in L1 as
# float16, not float32, to halve the two dominant L1 buffers (scores_stats, qk_port1). f16
# has the same 10-bit mantissa as the fp18 the DPU computes in (so P, m, alpha are exact and
# the int8 P re-quantization is unaffected); l (the denom, up to ctx) keeps ~3-4 sig figs,
# well inside the op's ~2% tolerance. The O accumulator stays f32 (accumulates across tiles).
_F16 = "float16x64"

# exp(x) = 2**(x * log2(e)); there is no hardware EXP (base-e) instruction, only
# EXP2. Folded host-side into key_token_scale / the mask-synth fill value instead of
# an extra DPU multiply per exp call -- see implementation()'s _step.
_LOG2E = math.log2(math.e)

# Max KV tile, in PWORD-blocks. The OMEGA IMC is (4 weightsets, 8 rows, 8 cols)
# PWORD-blocks: kv_tile_blocks <= 8 fits ONE weightset (no spill), <= 32 the full IMC.
_MAX_KV_TILE_BLOCKS = 32

# Auto-tiling cap on kv_tile_blocks (== the IMC cap). With the datapaths now free of dead
# code (the branch-free softmax update + the mask-synth advance-at-start fix), the whole
# kv in {1..32} range compiles and is bit-exact; MAXLIVE stays well under the 72-register
# A+B budget (kv=32 -> ~35). kv>8 spills across IMC weightsets but the backend handles it.
_AUTOTILE_MAX_KV_BLOCKS = 32

# Omega L1 budget in bytes (cf. the allocator's 'global.l1': 4194304 constraint).
_L1_BYTES = 4 * 1024 * 1024


def _dtype_lane_bytes(dtype: str) -> int:
    """Bytes per buffer element for a 'TxN' dtype (int8x64 -> 64, float32x64 -> 256)."""
    base, _, lanes = dtype.partition("x")
    size = {
        "int8": 1,
        "uint8": 1,
        "float16": 2,
        "bfloat16": 2,
        "int16": 2,
        "int32": 4,
        "uint32": 4,
        "float32": 4,
    }.get(base)
    if size is None:
        raise ValueError(f"unknown dtype {dtype!r}")
    return (int(lanes) if lanes else 1) * size


def estimate_l1_footprint(
    seq_tile: int,
    kv_tile_blocks: int,
    *,
    head_dim_blocks: int = 1,
    dv_blocks: int = 1,
    qkv_dtype: str = "int8x64",
    pword: int = None,  # type: ignore[assignment]
    mask_dtype: str | None = None,
) -> dict:
    """Predicted L1 footprint (bytes) of the axq_sdpa resident buffers.

    Mirrors the ``alloc_buffer(... scope=A.L1)`` calls in ``implementation()`` for a given
    (seq_tile, kv_tile_blocks) choice -- the lever for fitting long-context prefill in L1.
    Returns a per-buffer breakdown plus ``total``, ``budget`` and ``fits``. K/V DDR views and
    the IMC weightsets are NOT L1 and are excluded. The two dominant buffers (qk_port1,
    scores_stats) are f16; the O accumulator stays f32.

    ``mask_dtype`` None models the synthesised-mask path (a tiny per-row coeff tile, no mask
    staging); passing the mask's dtype instead models the streamed path, which stages one
    (seq_tile, kv_tile_blocks) mask window in L1. An int8 mask makes that ~4x cheaper than
    a float32 one, which is why the decoder layers pass int8.

    seq_tile=0 means "no seq tiling" -- pass the full seq_len in that case.
    """
    pword = PWORD if pword is None else pword
    kv_tile_ctx = kv_tile_blocks * pword
    f32 = _dtype_lane_bytes(_F32)
    f16 = _dtype_lane_bytes(_F16)
    qkv = _dtype_lane_bytes(qkv_dtype)

    bd = {
        # Per-KV-tile staging -- O(kv_tile), independent of seq:
        "key_T": head_dim_blocks * pword * kv_tile_blocks * qkv,
        "key_tile": kv_tile_ctx * head_dim_blocks * qkv,
        "value_tile": kv_tile_ctx * head_dim_blocks * qkv,
        # Seq-resident per-row state -- O(seq_tile * kv_tile):
        "qk_port1": seq_tile * (2 * kv_tile_blocks + 3) * f16,  # [dq_row|(sk,mask)*kvtb|m|l]
        "key_scale": kv_tile_blocks * f32,  # per-cached-token K dequant, this tile
        "quantized_scores": seq_tile * kv_tile_blocks * qkv,
        # [P|m|l|alpha|beta|l_drop|s_tile]
        "scores_stats": seq_tile * (kv_tile_blocks + 6) * f16,
        "ml_carry": seq_tile * 2 * f16,
        "query": seq_tile * head_dim_blocks * qkv,
        "out_state": seq_tile * (dv_blocks + 4) * f32,  # [O..|alpha|beta|l_drop|s_tile]
        "vbar": dv_blocks * f32,  # V's DC vector, restaged per KV tile
        "vmu": dv_blocks * f32,  # the write-time centring offset, per KV head
        "vsum": dv_blocks * f32,  # this tile's V column sum, for the 255-level grid
        "ones": kv_tile_blocks * qkv,  # the activation that reads that sum out of imc_v
        "consts": 3 * f32,  # round_const, denominator_scale, p_offset
    }
    if mask_dtype is None:
        # in-DPU causal-mask synth coeffs [seed | qo] per row
        bd["coeff"] = seq_tile * 2 * f32
    else:
        bd["mask_tile"] = seq_tile * kv_tile_blocks * _dtype_lane_bytes(mask_dtype)
    total = sum(bd.values())
    bd["total"] = total
    bd["budget"] = _L1_BYTES
    bd["fits"] = total <= _L1_BYTES
    return bd


def _divisors(n: int) -> list:
    """Sorted divisors of ``n`` (candidate seq_tile values: seq_len % seq_tile == 0)."""
    ds = set()
    i = 1
    while i * i <= n:
        if n % i == 0:
            ds.add(i)
            ds.add(n // i)
        i += 1
    return sorted(ds)


def choose_tiles(
    seq_len: int,
    context_len: int,
    *,
    head_dim_blocks: int = 1,
    dv_blocks: int = 1,
    qkv_dtype: str = "int8x64",
    mask_dtype: str | None = None,
    max_kv_tile_blocks: int = _AUTOTILE_MAX_KV_BLOCKS,
    budget: int = _L1_BYTES,
    pword: int = None,  # type: ignore[assignment]
) -> tuple:
    """Pick ``(seq_tile, kv_tile_blocks)`` that **minimises the total tile count**
    (``n_seq_tiles * n_kv_tiles``) subject to the L1 budget and the op's divisibility
    constraints. Fewer tiles == fewer datapath invocations, IMC reloads and K/V re-streams.

    Total tiles ``= (seq_len/seq_tile) * (context_len/(kv_tile_blocks*PWORD))``, so minimising
    it is the same as maximising the product ``seq_tile * kv_tile_blocks`` -- but the L1
    footprint ``~= seq_tile*(a + b*kv) + c*kv`` couples the two, giving an interior optimum
    (neither "max seq_tile" nor "max kv" alone is right), so we brute-force the (small)
    feasible grid via ``estimate_l1_footprint``.

    Constraints enforced by ``implementation()`` and mirrored here:
      * ``seq_len % seq_tile == 0``       (seq_tile is a divisor of seq_len),
      * ``context_len % (kv_tile_blocks*PWORD) == 0`` (kv tile divides the context in blocks),
      * ``1 <= kv_tile_blocks <= max_kv_tile_blocks`` (<=8 one IMC weightset, <=32 full IMC),
      * the resident buffers fit ``budget`` (via ``estimate_l1_footprint``).

    Ties (equal tile count) are broken toward the BALANCED split -- minimum ``n_seq_tiles +
    n_kv_tiles``. Device profiling (1k-query / 4k-context, all four equal-tile splits) is
    U-shaped in the seq/kv ratio: kv=16/seq_tile=256 (n_seq=n_kv=4) is fastest, beating both
    the seq-heavy kv=4/seq_tile=1024 (-22%) and the kv-heavy kv=32/seq_tile=128 (-3%). A linear
    fit ``cost ~ a*n_seq + b*n_kv`` (a~351, b~427 cycles) puts the optimum where the two tile
    counts are ~equal, i.e. minimum sum at fixed product. Raises ``ValueError`` if nothing fits
    (only for pathologically large head_dim/dv; seq_tile=1, kv_tile_blocks=1 is otherwise tiny).
    """
    pword = PWORD if pword is None else pword
    if context_len % pword != 0:
        raise ValueError(
            f"choose_tiles: context_len ({context_len}) must be a multiple of PWORD ({pword})."
        )
    seq_divs = _divisors(seq_len)
    kv_cands = [kv for kv in range(1, max_kv_tile_blocks + 1) if context_len % (kv * pword) == 0]
    best = None  # ((total_tiles, n_seq + n_kv), seq_tile, kv)
    for kv in kv_cands:
        n_kv = context_len // (kv * pword)
        for st in seq_divs:
            fp = estimate_l1_footprint(
                st,
                kv,
                head_dim_blocks=head_dim_blocks,
                dv_blocks=dv_blocks,
                qkv_dtype=qkv_dtype,
                pword=pword,
                mask_dtype=mask_dtype,
            )
            if fp["total"] > budget:
                continue
            # Minimise tile count; tie-break toward the BALANCED split (min n_seq + n_kv).
            n_seq = seq_len // st
            key = (n_seq * n_kv, n_seq + n_kv)
            if best is None or key < best[0]:
                best = (key, st, kv)
    if best is None:
        raise ValueError(
            f"choose_tiles: no (seq_tile, kv_tile_blocks) fits the {budget / 2**20:.0f} MB L1 "
            f"budget for seq_len={seq_len}, context_len={context_len}, "
            f"head_dim_blocks={head_dim_blocks}, dv_blocks={dv_blocks}."
        )
    return best[1], best[2]


def _mask_fill_value(dtype: str) -> float:
    """Additive sentinel for masked positions, representable in *dtype* (cf. core SDPA).

    int8 can't hold -10000 but -127 is exp-negligible; lets the mask be int8.
    """
    return -127.0 if dtype.split("x")[0] == "int8" else -10000.0


def _flat(buf):
    """A 1-D view of a DDR operand's last axis (DPU constants are staged through one)."""
    return A.alloc_buffer(
        (int(buf.shape[-1]),), buf.dtype, scope=buf.scope(), data=buf.buffer.data
    )


def _head_slice(buf, head, dim0_extent, dim1_extent):
    return BufferSlice(BufferLoad(buf, [head, Ramp(0, 1, dim0_extent), Ramp(0, 1, dim1_extent)]))


# IFD has only TWO ports, each backed by a SINGLE physical hardware stream whose address
# generator does ONE pattern (a contiguous/constant-stride run). Two separate decl_streams
# on one port collide; a fixed-offset second push on a stream that's also advancing does
# too. But two logical inputs CAN share a port if they're laid out contiguously in ONE
# buffer and read as a single run. So each datapath keeps port 1 to one contiguous stream:
# the QK reads [dq_row | sk | mask | m_old | l_old] fused (qk_port1), and the P@V reads
# [O_old.. | alpha]
# fused (out_state's last col). m/l/alpha ride L1 (cf. the core op's scores_with_stats),
# NOT bank B, so there is no seq cap.


# Datapath 0 (optional): in-DPU causal-mask synthesis. Instead of streaming a tile of the
# O(seq*ctx) DDR mask (a strided 2D-slice DMA -- the dominant non-contiguous DMA), generate
# the (seq_tile, kv_tile) additive causal mask tile in the DPU from tiny per-row coords, and
# write it straight into the mask region of qk_port1 (an ODR -- strided is free, no DMA).
# Per (query row m, key block n, lane j): t = keypos - querypos, computed in the fp18-exact
# SPLIT form t = 64*(keyblock - qb) + (lane - qo) [keyblock = tile_base_blocks + n]; the host
# folds the tile base into `seed = 64*(tile_base_blocks - qb)` so the DPU streams only
# (seed, qo) per row. step_lut(t) -> 0 (visible, incl. diagonal) if t<=0 else -10000.
# core=None (DPU-only, no matmul) -- the same envelope as _flash_normalize (direct-const +
# LUT), which sidesteps the MVMEXE const-preload/bypass blockers that stalled this in the
# core op. (cf. memory sdpa-causal-mask-synthesis: synthesis works + is bit-exact; it was
# abandoned for the dense op only because mask bandwidth isn't the latency bottleneck there
# -- but here it kills the dominant non-contiguous mask DMA, a compile + footprint win.)
@sliced
def _flash_mask_synth(
    coeff: tir.BufferSlice,
    lane_ramp: tir.BufferSlice,
    c64_const: tir.BufferSlice,
    step_lut: tir.BufferSlice,
    key_scale: tir.BufferSlice,
    sk_mask_out: tir.BufferSlice,
) -> None:
    # coeff: (seq_tile, 2) f32 = [seed = 64*(tile_base_blocks - qb), qo] per query row.
    # lane_ramp: (1, PWORD) f32, row 0 = [0, 1, ..., PWORD-1] (within-block lane index).
    # c64_const: (1,) f32 = float(PWORD) (the per-block stride of keypos, == 64).
    # step_lut: (1, PWORD) f32 packed [16 delims | 16 slopes | 16 offsets | 16 zeros];
    #   delims[0]=0.5 (t<=0 -> bin 0 -> offset 0 visible), delims[1:]=1e9, offsets[1:]=-10000.
    # key_scale: (kv_tile_blocks,) f32, this KV tile's per-token K dequant. It has nothing
    #   to do with masking, but this datapath's port 1 is idle and it already writes the
    #   run the QK stage reads, so interleaving here costs one stream and no register.
    # sk_mask_out: (seq_tile, 2*kv_tile) f16 = qk_port1's [(sk, mask) * kvtb] band.
    seq_tile = coeff.shape[0]
    kv_tile_blocks = sk_mask_out.shape[1] // 2
    with A.script():
        for m in A.serial(seq_tile):
            with A.Datapath(core=None, id="flash_mask_synth"):
                coeff_stream = A.decl_stream(_F32)
                ks_stream = A.decl_stream(_F32)
                out_stream = A.decl_stream(_F16)  # writes the f16 sk|mask region of qk_port1
                for c in A.serial(2):
                    with A.IFD(num=0):
                        coeff_stream.push(coeff[m, c])
                for c in A.serial(kv_tile_blocks):
                    with A.IFD(num=1):
                        ks_stream.push(key_scale[c])
                with A.DPU():
                    y = A.array(_F18, kv_tile_blocks)
                    seed = A.var(_F18)
                    qo = A.var(_F18)
                    base_v = A.var(_F18)
                    bt = A.var(_F18)
                    t_v = A.var(_F18)
                    seed = A.cast(coeff_stream.pop(), _F18)  # 64*(tile_base_blocks - qb)
                    qo = A.cast(coeff_stream.pop(), _F18)
                    base_v = A.cast(lane_ramp[0], _F18) - qo  # lane - qo (per-lane, small/exact)
                    # Advance bt at the START of each iteration (init seed - 64) rather than the
                    # end, so the final increment is consumed by the last t_v. An end-of-loop
                    # advance leaves a dead `bt += 64` after the last use; with no intra-DPU
                    # scalar DCE before register allocation, that dead dst is left unplaced once
                    # MAXLIVE exceeds bank A (kv>=16) and the bank-B allocator takes over.
                    bt = seed - A.cast(c64_const[0], _F18)  # so bt = seed at n=0 after the advance
                    for n in A.serial(kv_tile_blocks):
                        bt = bt + A.cast(
                            c64_const[0], _F18
                        )  # advance one key block (bt = seed + n*64)
                        t_v = bt + base_v  # = 64*(keyblock - qb) + (lane - qo) = keypos - querypos
                        y[n] = tir_ops.lut(t_v, A.cast(step_lut[0], _F18))
                    # Interleaved so the QK DPU can pop sk and mask in the same iteration.
                    for n in A.serial(kv_tile_blocks):
                        out_stream.push(A.cast(ks_stream.pop(), _F16))
                        out_stream.push(A.cast(y[n], _F16))
                for n in A.serial(2 * kv_tile_blocks):
                    with A.ODR():
                        sk_mask_out[m, n] = out_stream.pop()


# Datapath 0b: the streamed-mask equivalent of the (sk, mask) interleave _flash_mask_synth
# folds into the synthesised path. Both exist so the QK stage can pop a K scale straight
# into its multiply instead of reading it from L1: a `key_scale[i]` read there becomes a
# second kvtb-wide array operand, which the one-bank-B-source rule forces into bank A
# (8 deep), and allocation then fails from kvtb=8 up. This also replaces the streamed
# path's per-element atomic.dpu_cast of the mask window (seq_tile*kvtb datapaths) with
# one datapath per row.
@sliced
def _flash_mask_interleave(
    mask_tile: tir.BufferSlice,
    key_scale: tir.BufferSlice,
    sk_mask_out: tir.BufferSlice,
) -> None:
    # mask_tile: (seq_tile, kv_tile_blocks) additive mask window, the operand's own dtype.
    # key_scale: (kv_tile_blocks,) f32, this KV tile's per-token K dequant.
    # sk_mask_out: (seq_tile, 2*kv_tile) f16 = qk_port1's [(sk, mask) * kvtb] band.
    seq_tile = mask_tile.shape[0]
    kv_tile_blocks = mask_tile.shape[1]
    with A.script():
        for m in A.serial(seq_tile):
            with A.Datapath(core=None, id="flash_mask_interleave"):
                mask_stream = A.decl_stream(mask_tile.dtype)
                ks_stream = A.decl_stream(_F32)
                out_stream = A.decl_stream(_F16)
                for c in A.serial(kv_tile_blocks):
                    with A.IFD(num=0):
                        mask_stream.push(mask_tile[m, c])
                for c in A.serial(kv_tile_blocks):
                    with A.IFD(num=1):
                        ks_stream.push(key_scale[c])
                with A.DPU():
                    for c in A.serial(kv_tile_blocks):
                        out_stream.push(A.cast(ks_stream.pop(), _F16))
                        out_stream.push(A.cast(mask_stream.pop(), _F16))
                for c in A.serial(2 * kv_tile_blocks):
                    with A.ODR():
                        sk_mask_out[m, c] = out_stream.pop()


# Datapath 0c: a verify's per-key P offsets, the 255-level grid's 128 on a visible key and 0 on
# a masked one. A key after a row's own position must contribute exactly nothing, as it does in
# that row's decode step, where its V is zero: its code is 0, not -128, and it stays out of the
# row's column sum (_flash_vsum_rows). The key positions as in _flash_mask_synth.
@sliced
def _flash_p_offsets(
    coeff: tir.BufferSlice,
    lane_ramp: tir.BufferSlice,
    c64_const: tir.BufferSlice,
    offset_lut: tir.BufferSlice,
    offsets_out: tir.BufferSlice,
) -> None:
    rows, kv_tile_blocks = offsets_out.shape
    with A.script():
        for m in A.serial(rows):
            with A.Datapath(core=None, id="flash_p_offsets"):
                coeff_stream = A.decl_stream(_F32)
                out_stream = A.decl_stream(_F16)
                for c in A.serial(2):
                    with A.IFD(num=0):
                        coeff_stream.push(coeff[m, c])
                with A.DPU():
                    seed = A.var(_F18)
                    qo = A.var(_F18)
                    base_v = A.var(_F18)
                    bt = A.var(_F18)
                    t_v = A.var(_F18)
                    seed = A.cast(coeff_stream.pop(), _F18)
                    qo = A.cast(coeff_stream.pop(), _F18)
                    base_v = A.cast(lane_ramp[0], _F18) - qo
                    bt = seed - A.cast(c64_const[0], _F18)
                    for n in A.serial(kv_tile_blocks):
                        bt = bt + A.cast(c64_const[0], _F18)
                        t_v = bt + base_v
                        t_v = tir_ops.lut(t_v, A.cast(offset_lut[0], _F18))
                        out_stream.push(A.cast(t_v, _F16))
                for n in A.serial(kv_tile_blocks):
                    with A.ODR():
                        offsets_out[m, n] = out_stream.pop()


# Datapath 1: QK^T matmul + online-softmax update of (m, l, alpha) + quantized P tile.
# port 0 = query (MVM); port 1 = one contiguous fused stream qk_port1[m, :] holding the
# mask tile then m_old, l_old (the mask cast to f32 at staging so the run is single-dtype).
@sliced
def _flash_qk_softmax(
    query: tir.BufferSlice,
    imc_k: tir.BufferSlice,
    qk_port1: tir.BufferSlice,
    scores_stats: tir.BufferSlice,
    attention_weights_quantizer_scale: tir.BufferSlice,
    round_const: tir.BufferSlice,
    denominator_scale: tir.BufferSlice,
    p_offset: tir.BufferSlice,
) -> None:
    # Branch-free online-softmax update -- no tile_idx (the carry init makes the first tile
    # fall out of the general recurrence; see the update comment below + implementation()).
    # scores_stats is (seq, kv_tile_blocks + 4): [0:kvtb] = scaled (pre-int8) weights P,
    # [kvtb]=m, [kvtb+1]=l, [kvtb+2]=alpha, [kvtb+3]=beta; ONE ODR writes the row, a later
    # dpu_cast quantizes the P cols. qk_port1 = (seq, 2*kvtb+3) f16:
    # [dq_row | (sk_0,mask_0)..(sk_{kvtb-1},mask_{kvtb-1}) | m_old | l_old].
    seq_len = query.shape[0]
    kv_tile_blocks = imc_k.shape[1]
    head_dim_blocks = imc_k.shape[0]
    # Port 0 carries the query straight from L1, so the stream is the query's own dtype.
    # Bound here: `str` is not callable inside the parsed `A.script()` region.
    _qdtype = str(query.dtype)

    w_q_scale = A.alloc_buffer(
        tuple([attention_weights_quantizer_scale.shape[-1]]),
        attention_weights_quantizer_scale.dtype,
        scope=attention_weights_quantizer_scale.scope(),
        data=attention_weights_quantizer_scale.buffer.data,
    )

    with A.script():
        for m in A.serial(seq_len):
            with A.Datapath(kind=A.DP_MVMEXE, id="flash_qk"):
                ifd_stream = A.decl_stream(_qdtype)  # query activations (port 0, MVM)
                port1_stream = A.decl_stream(_F16)  # mask + m_old + l_old (port 1, fused, f16)
                matmul_stream = A.decl_stream("int32x64")
                out_stream = A.decl_stream(_F16)  # packed [P|m|l|alpha] row -> scores_stats (f16)

                for n, r in A.grid(kv_tile_blocks, head_dim_blocks):
                    with A.IFD(num=0):
                        ifd_stream.push(query[m, r])
                for n in A.serial(kv_tile_blocks):
                    with A.pseudo.MatMul():
                        acc = A.mvm_accumulator()
                        A.reset_accumulator(acc)
                        for r in A.serial(0, head_dim_blocks):
                            acc += A.mvm_1x1(ifd_stream.pop(), imc_k[r, n])
                        matmul_stream.push(acc)
                # [dq_row | (sk,mask)*kvtb | m_old | l_old] -- one port-1 run.
                # [dq_row | (sk,mask)*kvtb | m_old | l_old | a verify's per-key P offsets].
                for c in A.serial(qk_port1.shape[1]):
                    with A.IFD(num=1):
                        port1_stream.push(qk_port1[m, c])

                with A.DPU():
                    x = A.array(_F18, kv_tile_blocks)
                    y = A.array(_F18, kv_tile_blocks)
                    aux = A.array(_F18, 1)  # scratch for the alpha LUT argument
                    tile_max = A.var(_F18)
                    m_new = A.var(_F18)
                    m_old = A.var(_F18)
                    l_old = A.var(_F18)
                    alpha = A.var(_F18)
                    beta = A.var(_F18)
                    l_tot = A.var(_F18)
                    l_drop = A.var(_F18)
                    s_tile = A.var(_F18)
                    l_new = A.var(_F18)
                    # Declared up front like alpha/beta: it is read INSIDE the x loop, so it
                    # must live in a register across it, not be a loop temporary.
                    dq_row = A.var(_F18)

                    # Dequantise / scale / mask the score tile. Port-1 order is
                    # [dq_row | (sk, mask) * kvtb | m_old | l_old]; the PER-ROW score
                    # dequant leads because it multiplies the score before the mask add.
                    # Per-row is the AxQ activation convention and Q's free axis here (Q@K^T
                    # reduces over head_dim), so sq[i] factors straight out of the score --
                    # but it does NOT cancel in the softmax: it scales a whole row before the
                    # exponential, i.e. a per-row temperature.
                    dq_row = A.cast(port1_stream.pop(), _F18)
                    for i in A.serial(kv_tile_blocks):
                        x[i] = matmul_stream.pop()
                        x[i] = x[i] * dq_row
                        # No score zero-point add: Q and K are zero-pinned, so it was +0.0
                        # on every element of every tile.
                        # sk carries the qk `scale` and log2(e) folded in host-side, so it
                        # REPLACES the old per-tensor scale_const multiply rather than
                        # adding to it. sk[j] varies along the key axis, which is exactly a
                        # PWORD lane, so 64 tokens pack into one operand element.
                        #
                        # It is popped STRAIGHT INTO the multiply, exactly like the mask
                        # add below, and that is load-bearing: registers are banked per
                        # ARRAY, a DPU instruction may read at most ONE bank-B source, and
                        # bank A is 8 deep. Any `x[i] * <second array>` form therefore
                        # forces that whole kvtb-wide array into bank A, which leaves no
                        # room for the scalars at kvtb=8 and cannot fit at all at kvtb=32.
                        # A stream source occupies no bank, so this form is free. It is
                        # why sk is INTERLEAVED with the mask in qk_port1 rather than
                        # given its own band -- the pair must arrive together.
                        x[i] = x[i] * A.cast(port1_stream.pop(), _F18)
                        x[i] = x[i] + A.cast(port1_stream.pop(), _F18)

                    # Tile row-max.
                    tile_max = x[0]
                    for i in A.serial(1, kv_tile_blocks):
                        tile_max = A.max(tile_max, x[i])
                    tile_max = tir_ops.dpu_reduce(tile_max, operation=tir_ops.DPU_REDUCE_OP.MAX)

                    # Online-softmax update -- UNIFORM across tiles (no tile_idx branch). The
                    # carry is initialised to m_old=-BIG, l_old=0, O_old=0 (see implementation()),
                    # so the first tile falls out of the general recurrence: m_new =
                    # max(-BIG, tile_max) = tile_max; alpha = exp(m_old - m_new) ~ 0, but it only
                    # ever multiplies l_old / O_old (both 0 on tile 0), so l_new = s_tile and
                    # O_new = contrib regardless of alpha's exact value. Keeping the body
                    # branch-free is what avoids dead code: an A.If / A.Select on tile_idx leaves
                    # the folded-away first-tile branch's producers (or its input loads) with no
                    # consumer, and there is no intra-DPU scalar DCE before register allocation,
                    # so the allocator left those dead dsts unplaced (check_allocation / the
                    # scheduler then failed at kv>=4). x and m are ALREADY log2(e)-scaled by
                    # this point (key_token_scale and the mask-synth fill both carry the
                    # log2(e) factor host-side -- see implementation()), so EXP2 can consume
                    # (m_old - m_new) / (x - m_new) directly: no extra DPU multiply per exp
                    # call. Subtraction order is m_old - m_new (NOT m_new - m_old): max() makes
                    # this <= 0, so EXP2(arg) = exp(m_old - m_new) directly, no negation needed.
                    m_old = A.cast(port1_stream.pop(), _F18)
                    l_old = A.cast(port1_stream.pop(), _F18)
                    m_new = A.max(m_old, tile_max)
                    aux[0] = m_old - m_new
                    alpha = tir_ops.dpu_unary(aux[0], op=tir_ops.DPU_UNARY_OP.EXP2)

                    # P_j = exp(x - m_new) = EXP2(x - m_new); x - m_new <= 0.
                    #
                    # P is quantized against the TILE max, not the running max, so it peaks
                    # at exactly 1.0 in every tile and spans the full int8 grid. Only the
                    # tile holding the global max has tile_max == m_new, so quantizing
                    # against m_new would leave every other tile using a fraction of the
                    # grid and losing everything under half a step -- at long context that
                    # is most tiles. beta = exp(tile_max - m_new) puts the contribution back
                    # on the global scale: structurally the same per-row rescale as alpha,
                    # and max() keeps the argument <= 0 so EXP2 needs no negation.
                    aux[0] = tile_max - m_new
                    beta = tir_ops.dpu_unary(aux[0], op=tir_ops.DPU_UNARY_OP.EXP2)
                    for i in A.serial(0, kv_tile_blocks):
                        x[i] = x[i] - tile_max
                        y[i] = tir_ops.dpu_unary(x[i], op=tir_ops.DPU_UNARY_OP.EXP2)

                    # BOTH rowsums are needed: the raw one is the denominator (l carries
                    # the TOTAL mass) and the rounded one gives l_drop, the mass the
                    # numerator lost.
                    l_tot = y[0]
                    for i in A.serial(1, kv_tile_blocks):
                        l_tot = l_tot + y[i]
                    l_tot = tir_ops.dpu_reduce(l_tot, operation=tir_ops.DPU_REDUCE_OP.ADD)

                    # Scale P onto the quant grid (int8 clip still done later by
                    # atomic.dpu_cast). NO zero-point add: P = exp(x - tile_max) is in
                    # [0,1] with zero at zero, so the weights quantizer is zero-PINNED by
                    # construction and the add was +0.0 on every element of every tile.
                    # A non-zero zp would also break the integer-summing denominator, which
                    # relies on the quantized value being exactly what the MVM multiplies.
                    for i in A.serial(kv_tile_blocks):
                        y[i] = y[i] * A.cast(w_q_scale[0], _F18)

                    # ROUND on the DPU, then sum: the denominator must add exactly the
                    # integers the P@V matmul multiplies. The numerator drops every weight
                    # under half a step, and a denominator that keeps them turns that lost
                    # mass into a systematic downward BIAS rather than noise -- which is why
                    # error tracked lost mass so tightly before this (17.7% mass, 16.95%
                    # error at 32k decode). There is deliberately NO raw rowsum before this:
                    # it would be dead, and dead DPU statements are not eliminated before
                    # register allocation (the allocator leaves their dsts unplaced).
                    #
                    # The DPU has no round -- its unary set is
                    # COS/EXP2/LOG2/NEG/RECIP/RSQRT/SIN/SQRT -- so this uses the float
                    # magic-constant identity: adding 1.5*2^m for an m-bit mantissa lands the
                    # value in the binade where ULP is exactly 1, discarding the fraction,
                    # and subtracting restores the magnitude. float18 has 10 explicit
                    # mantissa bits, so the constant is 1.5*2^10 and it is exact over the
                    # [0,127] range P*127 occupies. NOT a multiply by C then 1/C: float
                    # precision is RELATIVE, so that shifts the exponent and rounds nothing
                    # (measured: 4% of values land on integers).
                    for i in A.serial(kv_tile_blocks):
                        y[i] = y[i] + A.cast(round_const[0], _F18)
                        y[i] = y[i] - A.cast(round_const[0], _F18)
                    s_tile = y[0]
                    for i in A.serial(1, kv_tile_blocks):
                        s_tile = s_tile + y[i]
                    s_tile = tir_ops.dpu_reduce(s_tile, operation=tir_ops.DPU_REDUCE_OP.ADD)
                    # One op per ROW: the sum is of integers, so bring it back to P units.
                    s_tile = s_tile * A.cast(denominator_scale[0], _F18)
                    # s_tile is in the TILE's units, so it takes the same beta the numerator
                    # gets -- after the rebuild from the rounded integers, not before.
                    # l_drop must be formed BEFORE beta scales s_tile: both sums are in the
                    # tile's own P units, which is what the PV stage multiplies vbar by.
                    l_drop = l_tot - s_tile
                    l_tot = l_tot * beta

                    # l_new = alpha*l_old + (total mass under restore, survivors otherwise).
                    l_new = alpha * l_old  # one op per DPU statement
                    l_new = l_new + l_tot

                    # 255-LEVEL P. P is zero-pinned in [0,1], so a signed int8 MVM wastes
                    # its whole negative half; the codes go out as q-128 on the unsigned
                    # grid instead, doubling the resolution, and flash_vsum owes the
                    # matching 128*sum_j V_j back. AFTER the reduction above, not before:
                    # the denominator must sum the UNSIGNED q the numerator reconstructs,
                    # and l_drop is the difference between the raw and the rounded mass --
                    # both are quantities of the unsigned grid.
                    for i in A.serial(kv_tile_blocks):
                        y[i] = y[i] - _at(p_offset, port1_stream, 0)
                    for i in A.serial(kv_tile_blocks):
                        out_stream.push(A.cast(y[i], _F16))
                    out_stream.push(A.cast(m_new, _F16))
                    out_stream.push(A.cast(l_new, _F16))
                    out_stream.push(A.cast(alpha, _F16))
                    out_stream.push(A.cast(beta, _F16))
                    out_stream.push(A.cast(l_drop, _F16))
                    # This tile's quantized mass. V is cached CENTRED about mu, so the read
                    # side owes it (sum pq)*mu -- exact for any mu, which is what lets mu be
                    # fixed before the first token. Without this the DC is simply deleted:
                    # measured 0.3208 against 0.0139 on a layer that should be unchanged.
                    out_stream.push(A.cast(s_tile, _F16))

                for n in A.serial(kv_tile_blocks + 6):
                    with A.ODR():
                        scores_stats[m, n] = out_stream.pop()


# 255-LEVEL P: why the OFFSET form and not a bit-plane split
# ---------------------------------------------------------------------
# P is zero-pinned in [0,1], so a signed int8 MVM wastes its whole negative half. Two ways
# to recover it, both measured at +111 to +128% on the isolated P@V against the 127-level
# grid (real 2B, six attention layers, ctx 16384, held-out calibration) and +9 to +44% end
# to end once the online softmax and the Q/K/V quantizers dilute it:
#
#   OFFSET (shipped)   store q-128, owe back 128*s*sum_j V_j       -- one extra MVM row
#   BIT-PLANE          q = 128*h + l, two exact int8 MVMs          -- no correction at all
#
# The bit-plane needs no correction term, which is genuinely simpler, but it emits TWO
# kvtb-wide bands of P from flash_qk where there is one today -- so it DOUBLES the L1
# residency of that output, and scores_stats is already the second-largest resident buffer.
# At the shipped prefill tiling that pushed the footprint to 4.48 MB against a 4.00 MB
# budget, i.e. it would have forced a smaller kv tile and paid the gain back in tile count.
#
# The offset form's two known hazards are both closed:
#  * the correction must cover EXACTLY the rows the MVM summed, masked keys and unwritten
#    slots included (a masked key stores -128, and only a matching +128*V[r] cancels it).
#    Hence _flash_vsum takes the sum from the resident imc_v the accumulate is about to
#    consume, rather than from cache state that a partial tile or a stale slot could skew.
#  * a large correction added to a small signed q@V rounds badly in float18 -- which is why
#    V is CENTRED at write time (see v_mean). Uncentred it gives back about a third of the
#    gain; centred, fp18 matches fp32 on the isolated P@V.


def _at(buf, stream, n):
    """buf[n], DPU-direct, or (``buf`` None) a verify row's own, next on ``stream``."""
    return A.cast(stream.pop() if buf is None else buf[n], _F18)


# Datapath 2: P@V matmul-accumulate -- O_new = alpha*O_old + (P@V)*output_dq, in one
# datapath, ONE per query row (not per dv-block). P feeds the MVM (port 0, re-streamed
# per output block exactly as the QK matmul re-streams the query). The whole O row plus
# the per-row alpha are read on port 1 as a SINGLE contiguous stream out_state[m, 0:dv+1]
# (alpha in the last column) -- a single address-generator run, which is what the one
# physical stream per port supports (a fixed-offset 2nd push does NOT). Folding the alpha
# rescale in here drops both the separate o_rescale datapath AND the per-dv-block grid.
@sliced
def _flash_pv_accumulate(
    quantized_scores: tir.BufferSlice,
    imc_v: tir.BufferSlice,
    out_state: tir.BufferSlice,
    attention_output_dequantizer_scale: tir.BufferSlice,
    value_column_mean: tir.BufferSlice,
    v_mean: tir.BufferSlice,
    vsum_offset: tir.BufferSlice,
) -> None:
    seq_len = quantized_scores.shape[0]
    kv_tile_blocks = quantized_scores.shape[1]
    head_dim_blocks = imc_v.shape[1]  # dv blocks; out_state is (seq, dv+2): [O..|alpha|beta]
    # alpha and beta ride the SAME contiguous port-1 run as O, so this stays one
    # address-generator pass.
    # One dequant PWORD vector per output block: a vector's lanes ARE channels, so indexing
    # it per output block gives PER-CHANNEL V scales for free. V is co-dominant with P once
    # the denominator is fixed, and per-channel is worth ~48% of the residual -- per-HEAD
    # buys nothing (+0.3%), the win is specifically at channel granularity.
    n_state = 4  # [O.. | alpha | beta | l_drop | s_tile]
    vbar = value_column_mean  # already this head's row, staged in L1 by implementation()
    n_ov = int(out_state.shape[1])  # a verify's per-row (voff, vbar) pairs follow s_tile
    vmu = v_mean  # the write-time centring offset, same staging
    voff = vsum_offset  # 128 * output_dq * sum_j Vq[j], from _flash_vsum
    if int(attention_output_dequantizer_scale.shape[-1]) != head_dim_blocks:
        raise ValueError(
            "axq_sdpa needs a PER-CHANNEL output dequant: "
            f"attention_output_dequantizer_scale has {int(attention_output_dequantizer_scale.shape[-1])} "
            f"block(s), expected dv_blocks={head_dim_blocks}. A per-tensor (1-block) operand "
            "would silently give up ~48% of the V residual -- see modules.enable_per_channel_v."
        )
    output_dq = A.alloc_buffer(
        tuple([attention_output_dequantizer_scale.shape[-1]]),
        attention_output_dequantizer_scale.dtype,
        scope=attention_output_dequantizer_scale.scope(),
        data=attention_output_dequantizer_scale.buffer.data,
    )
    with A.script():
        for m in A.serial(seq_len):
            with A.Datapath(kind=A.DP_MVMEXE, id="flash_pv"):
                ifd_stream = A.decl_stream("int8x64")
                ovec_stream = A.decl_stream(_F32)  # O_old[0:dv] + alpha, one contiguous run
                matmul_stream = A.decl_stream("int32x64")
                dpu_stream = A.decl_stream(_F32)
                for n, r in A.grid(head_dim_blocks, kv_tile_blocks):
                    with A.IFD(num=0):
                        ifd_stream.push(quantized_scores[m, r])
                for n in A.serial(head_dim_blocks):
                    with A.pseudo.MatMul():
                        acc = A.mvm_accumulator()
                        A.reset_accumulator(acc)
                        for r in A.serial(kv_tile_blocks):
                            acc += A.mvm_1x1(ifd_stream.pop(), imc_v[r, n])
                        matmul_stream.push(acc)
                for c in A.serial(n_ov):
                    with A.IFD(num=1):
                        ovec_stream.push(out_state[m, c])
                with A.DPU():
                    ov = A.array(_F18, head_dim_blocks + n_state)  # O_old, alpha, beta[, ld]
                    contrib = A.var(_F18)
                    o_new = A.var(_F18)
                    a_f = A.var(_F18)
                    b_f = A.var(_F18)
                    d_f = A.var(_F18)
                    rest = A.var(_F18)
                    s_f = A.var(_F18)
                    for c in A.serial(head_dim_blocks + n_state):
                        ov[c] = A.cast(ovec_stream.pop(), _F18)
                    a_f = ov[head_dim_blocks]  # alpha (=0 on tile 0 -> O = contrib)
                    b_f = ov[head_dim_blocks + 1]  # beta = exp(tile_max - m_new)
                    d_f = ov[head_dim_blocks + 2]  # l_drop, in the TILE's P units
                    s_f = ov[head_dim_blocks + 3]  # this tile's quantized mass
                    # The DC rides the TOTAL mass, not the survivors: the dropped keys get
                    # their centred part back through l_drop*vbar, but their DC only through
                    # here. Using Sum(pq) alone leaves the layer short by l_drop*mu, which
                    # measured 12% WORSE than not centring at all.
                    s_f = s_f + d_f
                    for n in A.serial(head_dim_blocks):
                        contrib = A.cast(matmul_stream.pop(), _F18)
                        contrib = contrib * A.cast(output_dq[n], _F18)
                        # The 255-level grid's offset: the MVM summed q-128 over the
                        # tile's rows, so it owes 128*sum_j V_j over EXACTLY those rows.
                        # Pre-scaled by output_dq in flash_vsum, so this is one statement.
                        contrib = contrib + _at(voff, ovec_stream, n)
                        # Give the dropped mass its contribution back: the dropped keys'
                        # weighted mean V is ~ the plain column mean, so l_drop * vbar
                        # restores what the numerator lost. Same units as contrib, so it
                        # goes in BEFORE the tile rescale.
                        # ONE op per DPU statement: a fused multiply-add does not parse.
                        rest = d_f * _at(vbar, ovec_stream, n)
                        contrib = contrib + rest
                        # The DC that centring removed at write time, returned in float.
                        # Reuses `rest` rather than a second temporary: the DPU block is
                        # register-tight and an extra A.var fails allocation outright.
                        rest = s_f * A.cast(vmu[n], _F18)
                        contrib = contrib + rest
                        contrib = contrib * b_f  # tile units -> global units
                        o_new = a_f * ov[n]  # one op per DPU statement
                        o_new = o_new + contrib
                        dpu_stream.push(A.cast(o_new, _F32))
                for n in A.serial(head_dim_blocks):
                    with A.ODR():
                        out_state[m, n] = dpu_stream.pop()


# Datapath 2b: this KV tile's V COLUMN SUM, for 255-level P's offset reconstruction.
#
# P is zero-pinned in [0,1], so a signed int8 MVM wastes the negative half; storing q-128 on
# an unsigned 255 grid doubles the resolution and owes 128*s*sum_j V_j back. That sum has to
# cover EXACTLY the rows the MVM sums over -- masked keys store -128, and only the matching
# +128*V[r] cancels them -- which is why it is taken here, from the same tile flash_pv is
# about to consume, rather than maintained as cache state where a partial tile or a stale
# slot would silently break the cancellation.
#
# imc_v is indexed [kv_block, dv_block] with the reduction over kv_block, so a ones
# activation through the ALREADY-LOADED weights is the column sum: one extra activation
# stream, no extra weight traffic. A row appended to flash_pv would instead inherit the
# online-softmax rescale and accumulate across tiles, which is the wrong quantity.
@sliced
def _flash_vsum(
    ones_row: tir.BufferSlice,
    imc_v: tir.BufferSlice,
    attention_output_dequantizer_scale: tir.BufferSlice,
    p_offset: tir.BufferSlice,
    vsum_out: tir.BufferSlice,
) -> None:
    kv_tile_blocks = ones_row.shape[0]
    head_dim_blocks = imc_v.shape[1]
    odq = A.alloc_buffer(
        tuple([attention_output_dequantizer_scale.shape[-1]]),
        attention_output_dequantizer_scale.dtype,
        scope=attention_output_dequantizer_scale.scope(),
        data=attention_output_dequantizer_scale.buffer.data,
    )
    with A.script():
        with A.Datapath(kind=A.DP_MVMEXE, id="flash_vsum"):
            ifd_stream = A.decl_stream("int8x64")
            matmul_stream = A.decl_stream("int32x64")
            dpu_stream = A.decl_stream(_F32)
            for n, r in A.grid(head_dim_blocks, kv_tile_blocks):
                with A.IFD(num=0):
                    ifd_stream.push(ones_row[r])
            for n in A.serial(head_dim_blocks):
                with A.pseudo.MatMul():
                    acc = A.mvm_accumulator()
                    A.reset_accumulator(acc)
                    for r in A.serial(kv_tile_blocks):
                        acc += A.mvm_1x1(ifd_stream.pop(), imc_v[r, n])
                    matmul_stream.push(acc)
            # Scaled HERE, not in flash_pv: that DPU block is register-tight (an extra
            # A.var fails allocation outright), so it gets a term it can add in ONE
            # statement. 128 * output_dq[n] * sum_j Vq[j], already in contrib's units.
            with A.DPU():
                col = A.var(_F18)
                for n in A.serial(head_dim_blocks):
                    col = A.cast(matmul_stream.pop(), _F18)
                    col = col * A.cast(odq[n], _F18)
                    col = col * A.cast(p_offset[0], _F18)
                    dpu_stream.push(A.cast(col, _F32))
            for n in A.serial(head_dim_blocks):
                with A.ODR():
                    vsum_out[n] = dpu_stream.pop()


# Datapath 2d: _flash_vsum per verify row, from the row's own visible-key column sum (exact in
# f32, from axq_vsum_update_rvv), with the row's vbar: the (voff, vbar) pairs the P@V datapath
# pops, written to the row of each of the band's heads.
@sliced
def _flash_vsum_rows(
    vbar_sum: tir.BufferSlice,
    attention_output_dequantizer_scale: tir.BufferSlice,
    p_offset: tir.BufferSlice,
    out_state: tir.BufferSlice,
) -> None:
    rows, head_dim_blocks = vbar_sum.shape[0], vbar_sum.shape[1] // 2
    groups = out_state.shape[0] // rows
    odq = _flat(attention_output_dequantizer_scale)
    with A.script():
        for r in A.serial(rows):
            with A.Datapath(core=None, id="flash_vsum_rows"):
                in_stream = A.decl_stream(_F32)
                dpu_stream = A.decl_stream(_F32)
                for c in A.serial(2 * head_dim_blocks):
                    with A.IFD(num=0):
                        in_stream.push(vbar_sum[r, c])
                with A.DPU():
                    vb = A.array(_F18, head_dim_blocks)
                    col = A.array(_F18, head_dim_blocks)
                    for n in A.serial(head_dim_blocks):
                        vb[n] = A.cast(in_stream.pop(), _F18)
                    for n in A.serial(head_dim_blocks):
                        col[n] = A.cast(in_stream.pop(), _F18)
                        col[n] = col[n] * A.cast(odq[n], _F18)
                        col[n] = col[n] * A.cast(p_offset[0], _F18)
                    for g, n in A.grid(groups, head_dim_blocks):
                        dpu_stream.push(A.cast(col[n], _F32))
                        dpu_stream.push(A.cast(vb[n], _F32))
                for g, c in A.grid(groups, 2 * head_dim_blocks):
                    with A.ODR():
                        out_state[g * rows + r, c] = dpu_stream.pop()


# Datapath 3: post-loop normalize O *= 1/l. Per (row, dv-block): reads the running O
# (IFD0) and the final per-row denom l from scores_stats (IFD1) -- 2 streams, no
# matmul, so a plain DPU-only (core=None) datapath. l is in L1 (not a bank), so this
# is readable here regardless of datapath kind.
@sliced
def _flash_normalize(
    out_state: tir.BufferSlice,
    scores_stats: tir.BufferSlice,
    output_buffer: tir.BufferSlice,
    l_col: int | None = None,
) -> None:
    seq_len = out_state.shape[0]
    dv_blocks = out_state.shape[1]
    # Counted back from the END, so it MUST move whenever a stats column is added:
    # [P | m | l | alpha | beta | l_drop | s_tile]. Getting it wrong divides O by
    # alpha instead of the denominator and is not subtle -- 0.4184 against 0.0139.
    l_col = int(scores_stats.shape[1]) - 5 if l_col is None else l_col
    with A.script():
        for m, n in A.grid(seq_len, dv_blocks):
            with A.Datapath(core=None, id="flash_norm"):
                o_stream = A.decl_stream(_F32)  # O from f32 accumulator
                l_stream = A.decl_stream(_F16)  # l from f16 scores_stats
                dpu_stream = A.decl_stream(_F32)  # normalized O written fp32 straight to DDR
                with A.IFD(num=0):
                    o_stream.push(out_state[m, n])
                with A.IFD(num=1):
                    l_stream.push(scores_stats[m, l_col])
                with A.DPU():
                    o_f = A.var(_F18)
                    inv_l = A.var(_F18)
                    sum_l = A.var(_F18)
                    sum_l = A.cast(l_stream.pop(), _F18)
                    # RECIP is a real hardware reciprocal on Europa, not a LUT chain, so
                    # there is nothing for a Newton step to refine.
                    inv_l = tir_ops.dpu_unary(sum_l, op=tir_ops.DPU_UNARY_OP.RECIP)
                    o_f = A.cast(o_stream.pop(), _F18)
                    o_f = o_f * inv_l
                    dpu_stream.push(A.cast(o_f, _F32))
                with A.ODR():
                    output_buffer[m, n] = dpu_stream.pop()


class AxQSDPA(ScriptOp):
    """Flash (KV-tiled) scaled dot-product attention, Europa variant. See module docstring.

    Operands mirror axol.core.scaled_dot_product_attention / sdpa_flash, EXCEPT there
    is no exp_lut / inv_lut / exp_method / inv_method here: exp and 1/x are computed
    with EXP2 / RECIP hardware instructions instead of LUT chains, so no LUT table
    operands or chaining-method knobs exist to pass. Callers sharing a call-builder
    with sdpa_flash (like _bench_sdpa_flash.py) need a separate positional-arg path.
    """

    query = Arg(MetisTypes[tir.Buffer, "..."], description="(batch, head, seq_q, embed_blocks).")
    key = Arg(MetisTypes[tir.Buffer, "..."], description="(batch, kv_heads, ctx, embed_blocks).")
    value = Arg(MetisTypes[tir.Buffer, "..."], description="(batch, kv_heads, ctx, embed_blocks).")
    attention_scores_dequantizer_scale = Arg(
        MetisTypes[tir.Buffer, "..."],
        description="(batch, heads, seq) PER-ROW q*k dequant: sq[i]*sk, one broadcast PWORD "
        "per query row. Q@K^T reduces over head_dim, so a scale on Q's FREE "
        "axis factors straight out of the score -- and per-row is the AxQ "
        "ACTIVATION convention, which the producer already computes when it "
        "quantizes q (cf. act_had_quant_i8_rvv). It does NOT cancel in the "
        "softmax: it scales a whole row before the exponential, i.e. a per-row "
        "temperature. Pass a constant row for the old per-tensor behaviour.",
    )
    attention_weights_quantizer_scale = Arg(
        MetisTypes[tir.Buffer, "..."], description="weight q-scale."
    )
    attention_output_dequantizer_scale = Arg(
        MetisTypes[tir.Buffer, "..."], description="fq*v scale."
    )
    attention_mask = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="KEYWORD-only, because it is optional: emit_axop passes every POSITIONAL "
        "arg straight into the axop TIR node, so a None there segfaults the node constructor "
        "(optional keyword operands like cores/output are fine -- they go through the kwargs "
        "dict). (*leading, seq_q, ctx_blocks) additive mask, streamed per KV tile. "
        "OPTIONAL: required only when synthesise_causal_mask=False. Leaving it out under "
        "synthesis is the point -- a declared-but-unread input is still transferred to the "
        "device, so passing the dense mask anyway would forfeit the bandwidth saving. "
        "Leading dims may broadcast (a (1, 1, seq, ctx_blocks) 1-head int8 mask is the "
        "cheapest form and what the multicore decoder layers pass). With "
        "synthesise_causal_mask=True these values are NOT streamed -- the mask is regenerated "
        "in-DPU from compile-time positions and this operand is used only by emulate(), so a "
        "mask disagreeing with that assumption is silently ignored on device.",
    )

    enable_gqa = Arg(bool, default=False, kw=True, description="Grouped-query attention.")
    v_mean = Arg(
        MetisTypes[tir.Buffer, "..."],
        kw=True,
        description="(batch, kv_heads, dv_blocks) the per-head per-channel mean V was "
        "CENTRED about when it was written to the cache. The read side owes "
        "(sum pq)*mu back; the identity is exact for any mu, so this is a basis "
        "choice rather than an estimate, which is what lets it be fixed before "
        "the first token. NOT optional in practice: the 255-level grid's offset "
        "adds a large 128*sum_j V_j to a signed q@V, and uncentred that "
        "cancellation costs 19% in float18 (0.0165 against 0.0139 on the real "
        "layer 3). Zeros models the uncentred cache, it does not disable the "
        "correction.",
    )
    value_column_mean = Arg(
        MetisTypes[tir.Buffer, "..."],
        kw=True,
        description="(batch, kv_heads, n_kv_tiles, dv_blocks) per-channel column MEAN of V, in "
        "dequantized units. l_drop * this is added back into the numerator: the "
        "dropped keys' weighted mean V is approximately the plain column mean, "
        "since they are the large majority and all carry tiny near-uniform "
        "weights. A verify's is (batch, kv_heads, n_kv_tiles, seq, 2 * dv_blocks): "
        "each row's own, through its own token, then that row's V column sum over "
        "its visible keys (its later keys get code 0 and stay out of it). "
        "PER KV HEAD, not shared: V's DC vector differs by head, and averaging "
        "heads together keeps only 67-84% of its norm (33% short at layer 23), "
        "which makes the restoration ADD a wrong vector and is worse than not "
        "restoring. "
        "PER KV TILE as well, which this used to defer: the mass a tile drops "
        "belongs to THAT tile's keys, so the tile's own column mean is the "
        "estimator -- x0.53 the error on the worst layer at 32k decode (+87.5%) "
        "and +29.5% at prefill against one context-wide constant. It is a "
        "RUNTIME quantity read from the live cache, maintained by "
        "llm.axq_vsum_update_rvv: that op accumulates column sums at a fixed "
        "PWORD granule -- which divides every kv_tile, so the state does not "
        "depend on the auto-tiler -- and reduces them to this build's tiling. "
        "A calibrated constant is also the one SDPA input whose validity depends "
        "on how full the cache is; computed per tile the question does not arise.",
    )
    key_token_scale = Arg(
        MetisTypes[tir.Buffer, "..."],
        kw=True,
        description="(batch, kv_heads, n_kv_tiles, kv_tile_blocks) PER-CACHED-TOKEN K "
        "dequant, with the qk `scale` and log2(e) folded in. A per-CHANNEL K "
        "scale cannot factor out of Q@K^T (head_dim is the reduction axis), but "
        "a per-TOKEN one can: S[i,j] *= sq[i]*sk[j]. It packs densely -- 64 "
        "tokens per PWORD, matching the key axis of the score tile -- and, "
        "because `scale` folds in, it REPLACES the old per-tensor scale_const "
        "multiply instead of adding an op.",
    )
    denominator_scale = Arg(
        MetisTypes[tir.Buffer, "..."],
        kw=True,
        description="1 / attention_weights_quantizer_scale. REQUIRED: the denominator sums "
        "INTEGERS (the rounded P the matmul multiplies), and this brings the row "
        "sum back to the units l carries, so normalize needs no change.",
    )
    scale = Arg(float, default=1.0, kw=True, description="Dot-product scaling factor.")
    kv_tile_blocks = Arg(
        int,
        default=0,
        kw=True,
        description="Context tile size in PWORD-blocks. 0 (default) auto-picks BOTH "
        "kv_tile_blocks and seq_tile via choose_tiles() to minimise the total tile count "
        "within the L1 budget (overriding seq_tile). A non-zero value is used as-is "
        "(<=8 fits one IMC weightset, <=32 fits the full IMC).",
    )
    seq_tile = Arg(
        int,
        default=0,
        kw=True,
        description="Query/seq tile size in rows (0 = full seq, no seq tiling). Tiling the "
        "seq axis bounds the L1 footprint (per-row state is O(seq_tile*kv_tile)) so large "
        "seq fits without shrinking kv_tile_blocks; K/V are re-streamed per seq tile.",
    )
    synthesise_causal_mask = Arg(
        bool,
        default=True,
        kw=True,
        description="Generate the causal mask in-DPU from per-row query positions instead of "
        "streaming the dense attention_mask operand. This is why the op exists for long-context "
        "prefill: the dense mask is the dominant non-contiguous DMA and, at chunk 1024 / ctx "
        "4096 / 8 heads, 64x the DDR traffic of the positions (128 MB vs 2 MB) -- the very "
        "bottleneck the flash schedule is meant to relieve. Pass mask_query_positions to make "
        "those positions a RUNTIME input, which is what lets one compiled kernel serve every "
        "chunk of a chunked prefill and decode; without it they fall back to the compile-time "
        "assumption that queries are the LAST seq_len positions of the context. Set False to "
        "stream the operand instead (needed only for genuinely non-causal / padding masks).",
    )
    mask_query_positions = Arg(
        MetisTypes[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(1 or batch, seq_q, 2) float32 per-query-row causal-mask coefficients "
        "[-PWORD*(querypos//PWORD), querypos%PWORD] -- i.e. the absolute query positions in the "
        "split form the in-DPU synthesis needs. Deliberately INDEPENDENT of the (seq_tile, "
        "kv_tile) choice, so a caller need not mirror the op's auto-tiling: the per-KV-tile part "
        "(PWORD*t*kv_tile_blocks) is a compile-time constant added on device. Supply it from the "
        "same absolute positions the host already builds the mask from (cf. make_causal_mask / "
        "_chunk_inputs) and the kernel becomes position-agnostic; omit it and the positions are "
        "baked in at trace time. A leading batch axis gives each row of a batch of independent "
        "sequences its own positions (a split build's decode); 1 shares them. Ignored when "
        "synthesise_causal_mask=False.",
    )
    output = Arg(
        MetisTypes[tir.Buffer, "..."] | BufferInfo,
        default=None,
        is_output=True,
        kw=True,
        description="Output, auto-inferred (batch, head, seq_q, embed_v_blocks) float32x64 DDR.",
    )
    generation = Arg(
        HardwareGeneration | None,
        default=None,
        kw=True,
        description="Optional hardware generation.",
    )
    cores = Arg(
        int | tuple[int, ...] | None,
        default=None,
        kw=True,
        description="AIPU cores to distribute the query heads over. int -> cores 0..n-1; "
        "tuple -> explicit ids; None (default) -> single core.",
    )

    def validate(self) -> None:
        _check_python_args(
            is_causal=False,  # no Arg: the check only ever rejected True
            enable_gqa=bool(self.enable_gqa),
            num_query_heads=int(self.query.shape[1]),
            num_kv_heads=int(self.key.shape[1]),
        )
        self._check_positions_batch()

    def _check_positions_batch(self) -> None:
        """The positions' leading axis: 1 (shared by every row) or the query's batch."""
        if self.mask_query_positions is None:
            return
        pb, batch = int(self.mask_query_positions.shape[0]), int(self.query.shape[0])
        if pb not in (1, batch):
            raise ValueError(
                f"mask_query_positions batch {pb} must be 1 (shared) or the query's batch "
                f"{batch} (a position row per sequence)"
            )

    def infer_outputs(self) -> dict[str, BufferInfo]:
        batch, head, seq_len_q, _ = self.query.shape
        embed_v_blocks = self.value.shape[-1]
        return {
            "output": BufferInfo(
                shape=(batch, head, seq_len_q, embed_v_blocks),
                dtype="float32x64",
                scope=A.DDR,
            )
        }

    # ------------------------------------------------------------------ #
    def implementation(self) -> None:
        if self.value_column_mean is None:
            raise ValueError(
                "axq_sdpa needs value_column_mean = the per-head, "
                "per-channel column mean of V, in dequantized units: the "
                "dropped mass is restored, not renormalised away"
            )
        if self.denominator_scale is None:
            raise ValueError(
                "axq_sdpa needs denominator_scale = 1 / "
                "attention_weights_quantizer_scale: the denominator sums INTEGERS, and "
                "this brings it back to the units l has always been in"
            )
        query = self.query
        key = self.key
        value = self.value
        output = self.output

        enable_gqa = bool(self.enable_gqa)
        kv_tile_blocks = int(self.kv_tile_blocks)
        synthesise_mask = bool(self.synthesise_causal_mask)

        _check_python_args(
            is_causal=False,
            enable_gqa=enable_gqa,
            num_query_heads=int(query.shape[1]),
            num_kv_heads=int(key.shape[1]),
        )

        batch_size = query.shape[0]
        num_heads = int(query.shape[1])
        num_kv_heads = int(key.shape[1])
        seq_len = int(query.shape[2])
        context_len = int(key.shape[2])
        head_dim_blocks = int(key.shape[3])
        dv_blocks = int(output.shape[-1])
        kv_groups = num_heads // num_kv_heads

        # Cores to distribute the query heads over (empty / single -> single-core path).
        # The ScriptOp arg arrives as a scalar (int / tir IntImm) core *count*, an
        # iterable (tuple / tir Array) of core ids, or None.
        _cores = self.cores
        if _cores is None:
            core_ids: tuple[int, ...] = ()
        else:
            try:
                core_ids = tuple(int(c) for c in _cores)  # iterable of ids
            except TypeError:
                core_ids = tuple(range(int(_cores)))  # scalar count -> 0..n-1

        # kv_tile_blocks == 0 -> auto: pick BOTH tiles (overriding seq_tile) to minimise the
        # total tile count within the L1 budget (see choose_tiles). An explicit kv_tile_blocks
        # keeps caller control (and seq_tile=0 then still means "full seq, no seq tiling").
        if kv_tile_blocks == 0:
            seq_tile, kv_tile_blocks = choose_tiles(
                seq_len,
                context_len,
                head_dim_blocks=head_dim_blocks,
                dv_blocks=dv_blocks,
                qkv_dtype=str(query.dtype),
                mask_dtype=None if synthesise_mask else str(self.attention_mask.dtype),
            )
            _logger.info(
                "axq_sdpa auto-tiled: seq_tile=%d, kv_tile_blocks=%d (seq_len=%d, context_len=%d)",
                seq_tile,
                kv_tile_blocks,
                seq_len,
                context_len,
            )
        else:
            # Seq (query) tiling: process seq_tile query rows at a time so the per-row L1 state
            # is O(seq_tile * kv_tile) instead of O(seq * kv_tile). 0 -> full seq (no tiling).
            seq_tile = int(self.seq_tile) or seq_len

        kv_tile_ctx = kv_tile_blocks * PWORD
        n_kv_tiles = (context_len + kv_tile_ctx - 1) // kv_tile_ctx

        if seq_len % seq_tile != 0:
            raise NotImplementedError(
                f"axq_sdpa requires seq_len ({seq_len}) to be a multiple of seq_tile "
                f"({seq_tile}); a partial-last-seq-tile path is future work."
            )
        n_seq_tiles = seq_len // seq_tile
        from ..models.qwen3_8.block import VERIFY_ROWS

        # Decode GQA: one KV head's query heads (x a verify's rows) are one band, so each K/V
        # tile loads the IMC once.
        pack = kv_groups if seq_tile == seq_len <= VERIFY_ROWS and synthesise_mask else 1
        rows = seq_tile * pack
        prefetch = pack > 1 and n_kv_tiles > 1
        if prefetch and n_kv_tiles % 2:
            raise NotImplementedError(f"axq_sdpa decode streams KV tiles in pairs: {n_kv_tiles}")

        # Mask geometry. The mask's last two dims are (seq_q, ctx_blocks); anything before
        # them is a broadcastable leading run (batch, heads), so a (1, 1, seq, ctx_blocks)
        # 1-head mask serves every batch/head -- the cheapest form, and what the multicore
        # decoder layers pass. Streaming reads one (seq_tile, kv_tile_blocks) window per
        # (seq tile, kv tile), so the mask must tile exactly like the context does.
        mask_leading: tuple = ()
        if not synthesise_mask:
            if self.attention_mask is None:
                raise ValueError(
                    "axq_sdpa: synthesise_causal_mask=False streams the mask, so "
                    "attention_mask is required."
                )
            mask_shape = tuple(int(d) for d in self.attention_mask.shape)
            mask_seq, mask_ctx_blocks = mask_shape[-2], mask_shape[-1]
            mask_leading = mask_shape[:-2]
            if mask_ctx_blocks != context_len // PWORD:
                raise NotImplementedError(
                    f"axq_sdpa streams the mask per KV tile, so it needs exactly "
                    f"{context_len // PWORD} mask context blocks (context_len={context_len}); got "
                    f"{mask_ctx_blocks}. Pad the mask to the full context (masked-out tail) or "
                    "pass synthesise_causal_mask=True to regenerate it in-DPU instead."
                )
            if mask_seq != seq_len:
                raise NotImplementedError(
                    f"axq_sdpa needs one mask row per query ({seq_len}); got {mask_seq}."
                )
            if any(d != 1 and d != n for d, n in zip(mask_leading, (batch_size, num_heads))):
                raise NotImplementedError(
                    f"axq_sdpa mask leading dims {mask_leading} must each be 1 "
                    f"(broadcast) or match (batch, heads) = ({batch_size}, {num_heads})."
                )

        # In-DPU causal-mask synthesis coefficients. The DPU wants, per query row,
        # [seed = PWORD*(t*kv_tile_blocks - qb), qo] where the query's absolute position is
        # querypos, qb = querypos//PWORD, qo = querypos%PWORD. That splits cleanly into a
        # per-ROW part that depends only on the positions and a per-KV-TILE part that is a
        # compile-time constant:
        #
        #     seed = PWORD*t*kv_tile_blocks  +  (-PWORD*qb)
        #            \_____ tile_base ______/    \__ positions __/
        #
        # so the positions can be a RUNTIME operand of tiling-independent shape (seq, 2) while
        # the tile base stays a constant, and the two are summed in L1 per (s, t) -- leaving
        # _flash_mask_synth's arithmetic bit-identical either way. Both terms are multiples of
        # PWORD bounded by the context, so their fp18 sum is exact (which is the whole point of
        # the split form: the residual (lane - qo) stays in (-PWORD, PWORD), so precision only
        # ever matters where |t| is small and both terms are small).
        _positions = _tile_base = _lane_ramp = _c64 = _step = None
        # A batch of independent rows (a split decode) reads row b's positions at its own leading
        # index; a (1, seq, 2) operand is shared by every row, the program it always was.
        per_row_positions = ()
        if self.mask_query_positions is not None and int(self.mask_query_positions.shape[0]) > 1:
            per_row_positions = (int(self.mask_query_positions.shape[0]),)
        if synthesise_mask:
            if self.mask_query_positions is None:
                # No runtime positions: bake in "queries are the last seq_len of the context".
                # Correct for one-shot full prefill and for the FINAL chunk only -- see the
                # synthesise_causal_mask docstring.
                _logger.warning(
                    "axq_sdpa: synthesising the causal mask from COMPILE-TIME query "
                    "positions (querypos = %d + row). This is only correct if the queries are "
                    "the last %d positions of the %d-token context; for chunked prefill or "
                    "decode pass mask_query_positions (or synthesise_causal_mask=False).",
                    context_len - seq_len,
                    seq_len,
                    context_len,
                )
                _qpos = (context_len - seq_len) + np.arange(seq_len, dtype=np.int64)
                _positions = np.zeros((seq_len, 2, PWORD), dtype=np.float32)
                _positions[:, 0, :] = (-PWORD * (_qpos // PWORD)).astype(np.float32)[:, None]
                _positions[:, 1, :] = (_qpos % PWORD).astype(np.float32)[:, None]
                # Split the seq axis so the runtime seq-tile index is a LEADING index (the only
                # form the DMA lowering accepts for a runtime index -- cf. the K/V/mask views).
                _positions = _positions.reshape(n_seq_tiles, seq_tile, 2, PWORD)
            # Per-KV-tile base, replicated down the rows so one contiguous (seq_tile, 2) slice
            # pairs elementwise with the positions slice (col 1 is zero: qo is row-only).
            _tile_base = np.zeros((n_kv_tiles, rows, 2, PWORD), dtype=np.float32)
            for _t in range(n_kv_tiles):
                _tile_base[_t, :, 0, :] = float(PWORD * _t * kv_tile_blocks)
            _lane_ramp = np.arange(PWORD, dtype=np.float32).reshape(1, PWORD)
            _c64 = np.array([[float(PWORD)] * PWORD], dtype=np.float32)
            _step = np.zeros((1, PWORD), dtype=np.float32)
            _step[0, 0:16] = 1e9  # bin delimiters
            _step[0, 0] = 0.5  # t<=0 -> bin 0 (visible, incl. diagonal)
            # Masked offset carries the log2(e) factor: x (the score this gets added to) and m
            # (its running max) are BOTH log2(e)-scaled throughout (via key_token_scale), so
            # EXP2 can consume (x - m) with no extra DPU multiply -- see _flash_qk_softmax.
            _step[0, 32:48] = -10000.0 * _LOG2E  # offsets (masked)
            _step[0, 32] = 0.0  # bin 0 offset: visible
        # NB: the host numpy arrays for the DDR constants are built ONCE here, but the
        # A.alloc_constant() calls live PER CORE inside _run_head_range -- a constant
        # allocated at this (shared) scope is only reachable from core 0, so non-zero
        # cores would read garbage (e.g. a fully-masked tile -> Inf rows).
        # Early, actionable L1 check (the allocator's failure is cryptic + ~60s in).
        _l1 = estimate_l1_footprint(
            rows,
            kv_tile_blocks,
            head_dim_blocks=head_dim_blocks,
            dv_blocks=dv_blocks,
            qkv_dtype=str(query.dtype),
            mask_dtype=None if synthesise_mask else str(self.attention_mask.dtype),
        )
        _logger.info(
            "axq_sdpa L1 footprint: %.2f MB / %.2f MB (seq_tile=%d, kv_tile_blocks=%d)",
            _l1["total"] / 2**20,
            _l1["budget"] / 2**20,
            seq_tile,
            kv_tile_blocks,
        )
        if not _l1["fits"]:
            _big = ", ".join(
                f"{k}={v / 2**20:.2f}MB"
                for k, v in sorted(
                    _l1.items(), key=lambda kv: -kv[1] if isinstance(kv[1], int) else 0
                )
                if k not in ("total", "budget", "fits") and isinstance(v, int) and v > 2**18
            )
            raise ValueError(
                f"axq_sdpa L1 footprint {_l1['total'] / 2**20:.2f} MB exceeds the "
                f"{_l1['budget'] / 2**20:.0f} MB budget for seq_tile={seq_tile}, "
                f"kv_tile_blocks={kv_tile_blocks}. Reduce kv_tile_blocks and/or set a "
                f"smaller seq_tile. Largest buffers: {_big}."
            )
        # A prefill core's query heads of one KV head share each KV tile: it is streamed,
        # transposed and IMC-loaded once for all of them, which carry their own row state.
        group = 1
        if pack == 1 and synthesise_mask and core_ids and num_heads % len(core_ids) == 0:
            group = math.gcd(num_heads // len(core_ids), kv_groups)

        # scale carries the log2(e) factor too (folded in alongside the mask fill value
        # above), so x ends up log2(e)-scaled and EXP2 needs no separate multiply.
        # Carry init for the branch-free recurrence: [m=-BIG, l=0] per row, copied (contiguous)
        # into ml_carry each seq tile. A DDR const + copy (not a strided atomic.full on the m
        # column) so the write is a single contiguous run -- a strided 1-column fill mis-writes.
        # -BIG carries the log2(e) factor too, to stay in the same scaled domain as m/x.
        _ml_init = np.zeros((rows, 2, PWORD), dtype=np.float32)
        _ml_init[:, 0, :] = -30000.0 * _LOG2E

        # Single uniform A.serial loop over KV tiles (no peeled first/last block). The
        # per-tile differences are expressed with A.Select on the loop var inside the
        # datapaths, so every iteration has an identical structure / one load per tile.
        # That is what avoids the InjectDMAs hoist hazard a peeled-last block triggered
        # (it would load the last tile into the shared staging buffer ahead of the
        # middle tiles). Requires context_len and the mask to be exact multiples of the
        # tile so K/V/mask can be addressed as a leading index into reshaped views
        # view[..., t, ...] (the slice form the DMA lowering accepts for a runtime t).
        if context_len % kv_tile_ctx != 0:
            raise NotImplementedError(
                "axq_sdpa currently requires context_len to be an exact multiple of kv_tile "
                f"({kv_tile_ctx} tokens / {kv_tile_blocks} blocks); got context_len={context_len}."
            )

        uid = unique_id()

        def _run_head_range(h_lo, h_hi):
            k_id, v_id, c_id, i_id = (f"axq_sdpa{uid}_{x}_{h_lo}" for x in "kvci")
            # Per-core working set: each core allocates its own L1 / IMC (L1 is per-core)
            # and runs its band of query heads. Single-core (cores=None) calls this once.
            # Per-core DDR constants (built from the shared host numpy arrays above) --
            # each core MUST allocate its own copy or non-zero cores read garbage.
            positions_src = tile_base_const = None
            lane_ramp_const = c64_const = step_lut_const = None
            if synthesise_mask:
                # The runtime operand is shared (read-only) by every core; only the constants
                # must be per-core (see the note above alloc_constant).
                if _positions is None:
                    positions_src = A.alloc_buffer(
                        (*per_row_positions, n_seq_tiles, seq_tile, 2),
                        dtype=self.mask_query_positions.dtype,
                        scope=self.mask_query_positions.scope(),
                        data=self.mask_query_positions.buffer.data,
                    )
                else:
                    positions_src = A.alloc_constant(_positions, dtype=_F32)
                tile_base_const = A.alloc_constant(_tile_base, dtype=_F32)
                lane_ramp_const = A.alloc_constant(_lane_ramp, dtype=_F32)
                c64_const = A.alloc_constant(_c64, dtype=_F32)
                step_lut_const = A.alloc_constant(_step, dtype=_F32)
            ml_init_ddr = A.alloc_constant(_ml_init, dtype=_F16)
            # Reshaped views of the I/O DDR buffers, PER CORE: each core declares its own
            # alias so the multicore DMA dependency tracking treats the per-core (disjoint
            # head-slice) reads/writes as independent. A single shared aliased view written
            # by all cores raced/poisoned the non-zero cores' output channels. The query
            # seq axis is split into (n_seq_tiles, seq_tile) so a runtime-s slice
            # view[..., s, :, ...] lowers cleanly (the same leading-index trick K/V use).
            key_view = A.alloc_buffer(
                (batch_size, num_kv_heads, n_kv_tiles, kv_tile_ctx, head_dim_blocks),
                dtype=key.dtype,
                scope=key.scope(),
                data=key.buffer.data,
            )
            value_view = A.alloc_buffer(
                (batch_size, num_kv_heads, n_kv_tiles, kv_tile_ctx, head_dim_blocks),
                dtype=value.dtype,
                scope=value.scope(),
                data=value.buffer.data,
            )
            # Mask view, split on BOTH tiled axes -- seq into (n_seq_tiles, seq_tile) and
            # ctx_blocks into (n_kv_tiles, kv_tile_blocks) -- so one (s, t) window is the
            # slice [.., s, :, t, :]. Row-major reinterpretation of the same data, no copy.
            mask_view = None
            if not synthesise_mask:
                mask_view = A.alloc_buffer(
                    mask_leading + (n_seq_tiles, seq_tile, n_kv_tiles, kv_tile_blocks),
                    dtype=self.attention_mask.dtype,
                    scope=self.attention_mask.scope(),
                    data=self.attention_mask.buffer.data,
                )
            query_view = A.alloc_buffer(
                (batch_size, num_heads // pack, n_seq_tiles, rows, head_dim_blocks),
                dtype=query.dtype,
                scope=query.scope(),
                data=query.buffer.data,
            )
            output_view = A.alloc_buffer(
                (batch_size, num_heads // pack, n_seq_tiles, rows, dv_blocks),
                dtype=output.dtype,
                scope=output.scope(),
                data=output.buffer.data,
            )
            # Per-tile IMC + staging buffers (sized to one KV tile -> O(kv_tile)).
            coeff_l1 = A.alloc_buffer((rows, 2), _F32, scope=A.L1) if synthesise_mask else None
            mask_tile_l1 = (
                None
                if synthesise_mask
                else A.alloc_buffer(
                    (rows, kv_tile_blocks), dtype=self.attention_mask.dtype, scope=A.L1
                )
            )
            imc_k = A.alloc_imc((head_dim_blocks, kv_tile_blocks))
            imc_v = A.alloc_imc((kv_tile_blocks, head_dim_blocks))
            key_T = A.alloc_buffer(
                (head_dim_blocks * PWORD, kv_tile_blocks), dtype=key.dtype, scope=A.L1
            )
            kv_l1 = [  # (K, V) slots
                tuple(
                    A.alloc_buffer((kv_tile_ctx, head_dim_blocks), dtype=x.dtype, scope=A.L1)
                    for x in (key, value)
                )
                for _ in range(1 + prefetch)
            ]
            per_row = len(self.value_column_mean.shape) == 5  # a verify
            # [dq_row | (sk, mask) * kvtb | m_old | l_old], then a verify's per-key P offsets
            # (_flash_p_offsets). Both score scales lead: they multiply the score BEFORE the
            # mask is added, and the port-1 stream is consumed in column order. Applying either
            # after the add is NOT equivalent -- the mask fill is a finite log2(e)-weighted
            # value, and scaling it by a ~1e-3 dequant would stop it masking.
            qk_port1_tile = A.alloc_buffer(
                (rows, (2 + per_row) * kv_tile_blocks + 3), _F16, scope=A.L1
            )
            quantized_scores_tile = A.alloc_buffer((rows, kv_tile_blocks), "int8x64", scope=A.L1)
            _n_stats = kv_tile_blocks + 6  # [P|m|l|alpha|beta|l_drop|s_tile]
            scores_stats_tile = A.alloc_buffer((rows, _n_stats), _F16, scope=A.L1)
            ml_carry = A.alloc_buffer((rows, 2), _F16, scope=A.L1)
            query_l1 = A.alloc_buffer((rows, head_dim_blocks), dtype=query.dtype, scope=A.L1)
            # [O..|alpha|beta|l_drop|s_tile], then a verify row's own (voff, vbar) pairs.
            _n_ostate = dv_blocks + 4 + 2 * dv_blocks * per_row
            # A verify's rows: [vbar | its visible keys' V column sum] each.
            vbar_l1 = A.alloc_buffer(
                (seq_len,) * per_row + (dv_blocks * (1 + per_row),), _F32, scope=A.L1
            )
            vmu_l1 = A.alloc_buffer((dv_blocks,), _F32, scope=A.L1)
            # This KV tile's V column sum, already scaled to contrib's units by
            # _flash_vsum. Per tile, not per row: it depends only on the resident V.
            voff_l1 = A.alloc_buffer((dv_blocks,), _F32, scope=A.L1)
            # The all-ones activation that reads that column sum out of the ALREADY-LOADED
            # imc_v -- one extra activation pass, no extra weight traffic.
            ones_l1 = A.alloc_buffer((kv_tile_blocks,), "int8x64", scope=A.L1)
            # A reshaped VIEW of the operand, like key_view/value_view -- the Arg itself is
            # a BufferSlice and BufferLoad cannot index it.
            # Per-row score dequant, split on the seq axis like query_view so one (head,
            # seq tile) window is a contiguous slice.
            # Trailing 1 so a (head, seq tile) slice has the SAME RANK as its dpu_cast
            # destination qk_port1_tile[:, 0:1] -- a rank mismatch underflows the stream
            # ("pop from empty list"), it is not reported as a shape error.
            sdq_view = A.alloc_buffer(
                (batch_size, num_heads // pack, n_seq_tiles, rows, 1),
                dtype=self.attention_scores_dequantizer_scale.dtype,
                scope=self.attention_scores_dequantizer_scale.scope(),
                data=self.attention_scores_dequantizer_scale.buffer.data,
            )
            kts_view = A.alloc_buffer(
                (batch_size, num_kv_heads, n_kv_tiles, kv_tile_blocks),
                dtype=self.key_token_scale.dtype,
                scope=self.key_token_scale.scope(),
                data=self.key_token_scale.buffer.data,
            )
            # v_mean is a per-layer constant: (kv_heads, dv) is one row every sequence of a
            # batch shares, a leading batch axis a row per sequence.
            vmu_size = int(np.prod([int(d) for d in self.v_mean.shape]))
            vmu_rows = vmu_size // (num_kv_heads * dv_blocks)
            vmu_view = A.alloc_buffer(
                (vmu_rows, num_kv_heads, dv_blocks),
                dtype=self.v_mean.dtype,
                scope=self.v_mean.scope(),
                data=self.v_mean.buffer.data,
            )
            vcm_view = A.alloc_buffer(
                (batch_size, num_kv_heads, n_kv_tiles)
                + (seq_len,) * per_row
                + (dv_blocks * (1 + per_row),),
                dtype=self.value_column_mean.dtype,
                scope=self.value_column_mean.scope(),
                data=self.value_column_mean.buffer.data,
            )
            out_state = A.alloc_buffer((rows, _n_ostate), _F32, scope=A.L1)
            query_l1s, scores_l1s, out_states, ml_carrys = (
                [b] + [A.alloc_buffer(b.shape, b.dtype, scope=A.L1) for _ in range(group - 1)]
                for b in (query_l1, quantized_scores_tile, out_state, ml_carry)
            )
            key_scale_l1 = A.alloc_buffer((kv_tile_blocks,), _F32, scope=A.L1)
            # 1.5 * 2^10 for float18's 10 explicit mantissa bits -- see _flash_qk_softmax.
            round_const_ddr = A.alloc_constant(
                np.full((1, PWORD), 1.5 * 2.0**10, dtype="float32"), dtype=_F32
            )
            round_const_l1 = A.alloc_buffer((1,), _F32, scope=A.L1)
            # The 255-grid offset, as an L1 operand rather than a DPU immediate: only 0.0
            # is available as a literal source.
            p_offset_ddr = A.alloc_constant(
                np.full((1, PWORD), 128.0, dtype="float32"), dtype=_F32
            )
            p_offset_l1 = A.alloc_buffer((1,), _F32, scope=A.L1)
            ones_ddr = A.alloc_constant(
                np.ones((kv_tile_blocks, PWORD), dtype="int8"), dtype="int8x64"
            )
            offset_lut = None
            if per_row:  # _flash_p_offsets': 128 where key - query position <= 0, else 0
                offset_lut = np.zeros((1, PWORD), dtype=np.float32)
                offset_lut[0, 0:16] = 1e9
                offset_lut[0, 0] = 0.5
                offset_lut[0, 32] = 128.0
                offset_lut = A.alloc_constant(offset_lut, dtype=_F32)
            den_scale_l1 = A.alloc_buffer((1,), _F32, scope=A.L1)
            out_dq_l1 = A.alloc_buffer((dv_blocks,), _F32, scope=A.L1)
            wq_scale_l1 = A.alloc_buffer((1,), _F32, scope=A.L1)

            def stage_consts():
                atomic.copy(round_const_ddr, output=round_const_l1)
                atomic.copy(p_offset_ddr, output=p_offset_l1)
                atomic.copy(ones_ddr, output=ones_l1)
                # DPU constants must come from L1, not straight off a DDR operand -- and
                # through a 1-D view of it.
                atomic.copy(_flat(self.denominator_scale), output=den_scale_l1)
                atomic.copy(_flat(self.attention_weights_quantizer_scale), output=wq_scale_l1)
                atomic.copy(_flat(self.attention_output_dequantizer_scale), output=out_dq_l1)

                pos_l1 = None
                if pack > 1:  # band row r is at query position r % seq_len
                    pos_l1 = A.alloc_buffer((rows, 2), _F32, scope=A.L1)
                    for r in range(rows):
                        atomic.copy(
                            BufferSlice(
                                BufferLoad(
                                    positions_src,
                                    [*pos_row, 0, Ramp(r % seq_len, 1, 1), Ramp(0, 1, 2)],
                                )
                            ),
                            output=pos_l1[r : r + 1, :],
                        )
                return pos_l1

            with A.serial(batch_size) as batch:
                pos_row = [batch] if per_row_positions else []  # read by stage_consts too
                if pack == 1:
                    pos_l1 = stage_consts()
                with A.serial((h_hi - h_lo) // pack // group) as band_local:
                    band = h_lo // pack + band_local * group
                    kv_h = band * pack // kv_groups
                    heads = [band + j for j in range(group)]

                    def sdq_cast(hb):
                        """PER-ROW score dequant into qk_port1 column 0."""
                        atomic.dpu_cast(
                            BufferSlice(
                                BufferLoad(
                                    sdq_view, [batch, hb, s, Ramp(0, 1, rows), Ramp(0, 1, 1)]
                                )
                            ),
                            qk_port1_tile[:, 0:1],
                        )

                    def load_kv(t, slot, channels=(0, 1)):
                        """Stream KV tile ``t`` into ``slot``: K, then V (the wait order)."""
                        for ch, view, out, i in zip(
                            channels, (key_view, value_view), kv_l1[slot], (k_id, v_id)
                        ):
                            atomic.copy(
                                BufferSlice(
                                    BufferLoad(
                                        view,
                                        [
                                            batch,
                                            kv_h,
                                            t,
                                            Ramp(0, 1, kv_tile_ctx),
                                            Ramp(0, 1, head_dim_blocks),
                                        ],
                                    )
                                ),
                                output=out,
                                channel=ch,
                                id=i,
                            )

                    # The write-time centring offset: per HEAD, not per tile, because V was
                    # quantized about it once as it entered the cache.
                    atomic.copy(
                        BufferSlice(
                            BufferLoad(
                                vmu_view,
                                [batch if vmu_rows > 1 else 0, kv_h, Ramp(0, 1, dv_blocks)],
                            )
                        ),
                        output=vmu_l1,
                    )

                    # Outer query/seq-tile loop: each block of seq_tile rows runs its own,
                    # independent online-softmax over all KV tiles (no cross-block state), so
                    # the resident per-row L1 state is bounded by seq_tile. K/V are re-streamed
                    # per seq tile (the cost of seq tiling); the query/mask/output are addressed
                    # via the (n_seq_tiles, seq_tile) split views.
                    with A.serial(n_seq_tiles) as s:
                        if pack > 1:  # decode: tile 0 lands on channel 1 under the serial copies
                            load_kv(0, 0, channels=(1, 1))
                            pos_l1 = stage_consts()
                        for hb, q_l1, o_st, ml in zip(heads, query_l1s, out_states, ml_carrys):
                            q_src = BufferSlice(
                                BufferLoad(
                                    query_view,
                                    [
                                        batch,
                                        hb,
                                        s,
                                        Ramp(0, 1, rows),
                                        Ramp(0, 1, head_dim_blocks),
                                    ],
                                )
                            )
                            atomic.copy(q_src, output=q_l1)

                            # Carry init for the branch-free recurrence (_flash_qk_softmax): O
                            # and l start at 0, m at -BIG (below the -10000 mask fill), so tile 0
                            # falls out of the general update with alpha ~ 0.
                            atomic.full((rows, _n_ostate), 0.0, output=o_st)
                            atomic.copy(ml_init_ddr, output=ml)
                        # ONCE per (head, seq tile) when the head has qk_port1 to itself:
                        # unlike m/l it does not vary across KV tiles.
                        if group == 1:
                            sdq_cast(band)

                        def kv_tile(t, slot):
                            if pack == 1:
                                load_kv(t, 0)
                                A.waits(k_id)
                                A.waits(v_id)
                            # This KV tile's per-token K scales. PER TILE, unlike the
                            # per-row Q scale: sk[j] is indexed by KEY, so it changes every
                            # tile.
                            atomic.copy(
                                BufferSlice(
                                    BufferLoad(
                                        kts_view, [batch, kv_h, t, Ramp(0, 1, kv_tile_blocks)]
                                    )
                                ),
                                output=key_scale_l1,
                            )
                            # This tile's V column mean, for the same reason: the dropped
                            # keys are the ones in THIS tile, so their mean is the tile's,
                            # not the context's. Per head as well as per tile -- V's DC
                            # vector differs by head, and averaging heads keeps only 67-84%
                            # of its norm, which makes the restoration add a wrong vector.
                            atomic.copy(
                                BufferSlice(
                                    BufferLoad(
                                        vcm_view,
                                        [batch, kv_h, t]
                                        + [Ramp(0, 1, seq_len)] * per_row
                                        + [Ramp(0, 1, dv_blocks * (1 + per_row))],
                                    )
                                ),
                                output=vbar_l1,
                                channel=0,
                                id=c_id,
                            )
                            A.waits(c_id)
                            if per_row:
                                _flash_vsum_rows(
                                    vbar_sum=vbar_l1,
                                    attention_output_dequantizer_scale=out_dq_l1,
                                    p_offset=p_offset_l1,
                                    out_state=out_state[:, dv_blocks + 4 :],
                                )

                            # Fill the mask region of qk_port1 (cols 0:kvtb), either by streaming
                            # this (seq tile, kv tile) window of the real mask -- the operand
                            # carries the query positions, which is what lets ONE compiled kernel
                            # serve every chunk of a chunked prefill and decode -- or, when the
                            # caller guarantees queries are the last seq_len positions, by
                            # synthesising it in-DPU from compile-time coords (no mask DMA).
                            if synthesise_mask:
                                # coeff = tile_base[t] + positions[this seq tile's rows]; see
                                # the split-form derivation above. Both operands are contiguous
                                # (seq_tile, 2) slices, so this is one small elementwise add.
                                atomic.add(
                                    BufferSlice(
                                        BufferLoad(
                                            tile_base_const,
                                            [t, Ramp(0, 1, rows), Ramp(0, 1, 2)],
                                        )
                                    ),
                                    (
                                        pos_l1
                                        if pack > 1
                                        else BufferSlice(
                                            BufferLoad(
                                                positions_src,
                                                [*pos_row, s, Ramp(0, 1, rows), Ramp(0, 1, 2)],
                                            )
                                        )
                                    ),
                                    output=coeff_l1,
                                )
                                _flash_mask_synth(
                                    coeff=coeff_l1,
                                    lane_ramp=lane_ramp_const,
                                    c64_const=c64_const,
                                    step_lut=step_lut_const,
                                    key_scale=key_scale_l1,
                                    sk_mask_out=qk_port1_tile[:, 1 : 2 * kv_tile_blocks + 1],
                                )
                                if per_row:
                                    _flash_p_offsets(
                                        coeff=coeff_l1,
                                        lane_ramp=lane_ramp_const,
                                        c64_const=c64_const,
                                        offset_lut=offset_lut,
                                        offsets_out=qk_port1_tile[:, 2 * kv_tile_blocks + 3 :],
                                    )
                            else:
                                # Leading dims of size 1 broadcast over batch/head.
                                mask_idx = [batch if d > 1 else 0 for d in mask_leading[:1]] + [
                                    band if d > 1 else 0 for d in mask_leading[1:2]
                                ]
                                mask_src = BufferSlice(
                                    BufferLoad(
                                        mask_view,
                                        mask_idx
                                        + [s, Ramp(0, 1, rows), t, Ramp(0, 1, kv_tile_blocks)],
                                    )
                                )
                                atomic.copy(mask_src, output=mask_tile_l1)
                                # Interleave with this tile's K scales, casting to the f16 of
                                # the single-dtype port-1 run (an int8 mask has to become f16
                                # to share it) -- one datapath per row, where the atomic
                                # dpu_cast this replaces cost one per element.
                                _flash_mask_interleave(
                                    mask_tile=mask_tile_l1,
                                    key_scale=key_scale_l1,
                                    sk_mask_out=qk_port1_tile[:, 1 : 2 * kv_tile_blocks + 1],
                                )

                            # Carried m/l into qk_port1's trailing 2-column band -- DPU
                            # (dpu_cast), not atomic.copy, so the strided write rides the ODR
                            # iterator (free).
                            def carry_in(ml):
                                atomic.dpu_cast(
                                    ml,
                                    qk_port1_tile[
                                        :, 2 * kv_tile_blocks + 1 : 2 * kv_tile_blocks + 3
                                    ],
                                )

                            def load_v():
                                atomic.load_imc(kv_l1[slot][1], imc_v, id=i_id)
                                A.waits(i_id)
                                # 2a: this tile's V column sum, from the same resident weights
                                # flash_pv is about to consume -- so it covers EXACTLY the rows
                                # the MVM sums over, masked keys and unwritten slots included.
                                if not per_row:
                                    _flash_vsum(
                                        ones_row=ones_l1,
                                        imc_v=imc_v,
                                        attention_output_dequantizer_scale=out_dq_l1,
                                        p_offset=p_offset_l1,
                                        vsum_out=voff_l1,
                                    )

                            if group == 1:
                                carry_in(ml_carry)
                            if prefetch:  # the last tile reloads itself: no predicated stream
                                load_kv(tir.min(t + 1, n_kv_tiles - 1), 1 - slot)
                            core.transpose(kv_l1[slot][0], (1, 0), key_T)

                            def qk(q_l1, scores, o_st):
                                atomic.load_imc(key_T, imc_k, id=i_id)
                                A.waits(i_id)
                                # 1: Q@K + dequant/scale/mask + online-softmax update + P.
                                _flash_qk_softmax(
                                    query=q_l1,
                                    imc_k=imc_k,
                                    qk_port1=qk_port1_tile,
                                    scores_stats=scores_stats_tile,
                                    attention_weights_quantizer_scale=wq_scale_l1,
                                    round_const=round_const_l1,
                                    denominator_scale=den_scale_l1,
                                    p_offset=None if per_row else p_offset_l1,
                                )
                                # Quantize the P columns of the packed stats buffer to int8.
                                atomic.dpu_cast(scores_stats_tile[:, 0:kv_tile_blocks], scores)
                                # Stage this tile's alpha into out_state's last column so the
                                # P@V datapath reads O_old + alpha as one fused port-1 stream.
                                # DPU (dpu_cast), not atomic.copy: it's a strided 1-col write.
                                atomic.dpu_cast(
                                    scores_stats_tile[:, kv_tile_blocks + 2 : _n_stats],
                                    o_st[:, dv_blocks : dv_blocks + 4],
                                )

                            def pv(scores, o_st):
                                # 2: P@V -> O_new = alpha*O_old + (P@V)*output_dq.
                                _flash_pv_accumulate(
                                    quantized_scores=scores,
                                    imc_v=imc_v,
                                    out_state=o_st,
                                    attention_output_dequantizer_scale=out_dq_l1,
                                    value_column_mean=None if per_row else vbar_l1,
                                    v_mean=vmu_l1,
                                    vsum_offset=None if per_row else voff_l1,
                                )

                            def carry_out(ml):
                                # This tile's m/l into the carry buffer for the next tile.
                                # DPU (dpu_cast), not atomic.copy: a strided column-band read.
                                atomic.dpu_cast(
                                    scores_stats_tile[:, kv_tile_blocks : kv_tile_blocks + 2], ml
                                )

                            if group == 1:
                                qk(query_l1, quantized_scores_tile, out_state)
                                load_v()
                                pv(quantized_scores_tile, out_state)
                                carry_out(ml_carry)
                            else:  # K is reloaded per head (it fills the IMC); V once
                                for hb, q_l1, sc, o_st, ml in zip(
                                    heads, query_l1s, scores_l1s, out_states, ml_carrys
                                ):
                                    sdq_cast(hb)
                                    carry_in(ml)
                                    qk(q_l1, sc, o_st)
                                    carry_out(ml)
                                load_v()
                                for sc, o_st in zip(scores_l1s, out_states):
                                    pv(sc, o_st)
                            if prefetch:
                                A.waits(k_id)
                                A.waits(v_id)

                        # A channel retires in issue order, so the stream is waited at its end.
                        if pack > 1:
                            A.waits(k_id)
                            A.waits(v_id)
                        if prefetch:
                            with A.serial(n_kv_tiles // 2) as t:
                                kv_tile(2 * t, 0)
                                kv_tile(2 * t + 1, 1)
                        else:
                            with A.serial(n_kv_tiles) as t:
                                kv_tile(t, 0)

                        # Separate normalize pass: O *= 1/l (final l from scores_stats). Reads the
                        # fp16 O accumulator and writes the normalized result as fp32 STRAIGHT to the
                        # DDR output (folds the old trailing atomic.copy, and bridges fp16->fp32).
                        for hb, o_st, ml in zip(heads, out_states, ml_carrys):
                            out_dst = BufferSlice(
                                BufferLoad(
                                    output_view,
                                    [batch, hb, s, Ramp(0, 1, rows), Ramp(0, 1, dv_blocks)],
                                )
                            )
                            # A head that shares the stats buffer reads its own l carry.
                            _flash_normalize(
                                out_state=o_st[:, 0:dv_blocks],
                                scores_stats=scores_stats_tile if group == 1 else ml,
                                output_buffer=out_dst,
                                l_col=None if group == 1 else 1,
                            )

        if len(core_ids) > 1:
            # Spread query heads (decode: KV bands) over cores; bandless cores only join barriers.
            #
            # Trailing: every shard's output writes must land before a downstream reader
            # sees the full tensor.
            #
            # Leading: query/key/value are OPERANDS, and in a real decoder layer they are
            # produced earlier in the same kernel by ops running on one core (q_proj ->
            # QK-norm -> RoPE -> quantize, and update_kv_cache) -- so cores 1..N-1 would
            # otherwise read them with nothing ordering those reads after that core's
            # writes. An earlier revision dropped this barrier, reasoning that "nothing here
            # is shared across cores" because the op's own CONSTANTS and DDR view aliases are
            # allocated per core. That is true of the constants and false of the operands, and
            # the benchmark it was validated against could not show the difference: there
            # q/k/v were kernel inputs, already resident in DDR before the kernel started.
            # In the qwen3.5 full_attention layer the omission cost rel_l2 0.41 vs 0.033 (the
            # attention math itself is bit-identical between cores=1 and cores=8; see
            # llm/evaluation/layer_vs_torch.py).
            spans = {
                c: (lo * pack, hi * pack) for c, lo, hi in shards(num_heads // pack, core_ids)
            }
            for core_id in core_ids:
                with A.AICore(core=core_id):
                    A.barrier(*core_ids)
                    if core_id in spans:
                        _run_head_range(*spans[core_id])
                    A.barrier(*core_ids)
        else:
            _run_head_range(0, num_heads)

    # ------------------------------------------------------------------ #
    def emulate(self) -> None:  # type: ignore[override]
        """Float18 model of the online algorithm (NOT the core one-shot reference).

        Mirrors the datapaths' EXP2/RECIP ops, reductions and left-to-right
        accumulation so device output matches.
        """
        query = self.query
        key = self.key
        value = self.value
        output = self.output

        kv_tile_blocks = int(self.kv_tile_blocks)
        if kv_tile_blocks == 0:  # auto: resolve kv tile exactly as implementation() does
            # mask_dtype must be passed the same way implementation() passes it, or emulation
            # would tile differently from the device it is meant to model.
            _mask_np = self.attention_mask
            _emu_mask_dtype = (
                None
                if bool(self.synthesise_causal_mask) or _mask_np is None
                else f"{np.dtype(_mask_np.dtype).name}x{int(_mask_np.shape[-1])}"
            )
            _, kv_tile_blocks = choose_tiles(
                int(query.shape[2]),
                int(key.shape[2]),
                head_dim_blocks=int(key.shape[3]),
                dv_blocks=int(output.shape[-1]),
                # Lane-QUALIFIED dtype ("int8x64", not "int8"): here `query` is a numpy array
                # whose lanes are a separate trailing axis, so a bare str(dtype) under-counts
                # every q/k/v buffer by the lane count (64x) and can pick a kv tile the device
                # never uses -- and the online-softmax result depends on the tiling, so
                # emulation would then model a different computation than it is validating.
                qkv_dtype=f"{np.dtype(query.dtype).name}x{int(query.shape[-1])}",
                mask_dtype=_emu_mask_dtype,
            )
        kv_tile_ctx = kv_tile_blocks * PWORD

        pword = query.shape[-1]
        kv_groups = query.shape[1] // key.shape[1]
        q = np.reshape(query, query.shape[0:-2] + (query.shape[-2] * query.shape[-1],))
        k = np.reshape(key, key.shape[0:-2] + (key.shape[-2] * key.shape[-1],)).repeat(
            kv_groups, axis=1
        )
        v = np.reshape(value, value.shape[0:-2] + (value.shape[-2] * value.shape[-1],)).repeat(
            kv_groups, axis=1
        )
        context_len = k.shape[2]

        mask = self.attention_mask
        # When the device SYNTHESISES the mask it ignores this operand, so emulating from it
        # would model a different computation than the device runs (exactly the divergence that
        # let the compile-time-position bug hide). Rebuild the causal mask the device will
        # actually generate: from mask_query_positions when given, else from the same
        # compile-time assumption implementation() falls back to.
        if bool(self.synthesise_causal_mask) or mask is None:
            _seq_q = int(self.query.shape[2])
            if self.mask_query_positions is None:
                _qpos = (context_len - _seq_q) + np.arange(_seq_q)
            else:
                # [-PWORD*(pos//PWORD), pos%PWORD] per row, lanes broadcast -> recover pos.
                _p = np.asarray(self.mask_query_positions).reshape(-1, 2, PWORD)
                _qpos = (-_p[:, 0, 0] + _p[:, 1, 0]).astype(np.int64)
            _keys = np.arange(context_len)
            # -10000 unscaled: emulate applies log2(e) at the exp call (apply_exp), so its
            # scores are in the natural domain, unlike the device's pre-scaled ones.
            mask = np.where(_keys[None, :] <= _qpos[:, None], 0.0, -10000.0).astype(np.float32)
            # Keep the trailing lane axis so this flows through the leading-dim handling below
            # exactly like a real mask operand would.
            # One mask row block per positions row: a leading batch of them is row b's own.
            mask = mask.reshape(_qpos.size // _seq_q, 1, _seq_q, context_len // PWORD, PWORD)
        _n_mask_leading = mask.ndim - 3
        _mask_batch = mask.shape[0] if _n_mask_leading >= 2 else 1
        _mask_heads = mask.shape[_n_mask_leading - 1] if _n_mask_leading >= 1 else 1
        mask = mask.reshape(_mask_batch, _mask_heads, mask.shape[-3], -1)
        _emu_fill = _mask_fill_value(str(mask.dtype))
        if mask.shape[-1] > context_len:
            mask = mask.copy()
            mask[..., context_len:] = _emu_fill
        if mask.shape[-1] < context_len:
            pad = context_len - mask.shape[-1]
            widths = [(0, 0)] * (mask.ndim - 1) + [(0, pad)]
            mask = np.pad(mask, widths, constant_values=_emu_fill)

        def _vec(buf):
            return np.reshape(buf, (-1, int(buf.shape[-2]) * pword))[0]

        # (batch, heads, seq) broadcast PWORDs -> (batch, heads, seq, 1), per query row.
        _sdq = np.asarray(self.attention_scores_dequantizer_scale)
        dq_rows = emu.rf18(_sdq[..., 0][..., None])
        q_scale_f18 = emu.rf18(_vec(self.attention_weights_quantizer_scale)[0])
        _out_dq_vec = _vec(self.attention_output_dequantizer_scale)
        # Per-channel when the operand carries more than one PWORD block; broadcasts over
        # the (seq, dv) contribution either way.
        out_dq_f18 = emu.rf18(_out_dq_vec if _out_dq_vec.size > 1 else _out_dq_vec[0])
        # (batch, kv_heads, n_kv_tiles, kvtb, PWORD) -> (batch, heads, ctx): per cached
        # token, with `scale` and log2(e) folded in host-side FOR THE DEVICE.
        # DIVIDE log2(e) BACK OUT here: this emulation keeps scores in the NATURAL domain
        # and applies log2(e) at the exp call (apply_exp), unlike the device which
        # pre-scales -- the same asymmetry the -10000 mask fill is documented with below.
        # Leaving it in double-applies it and the error goes ~10x.
        _kts = np.asarray(self.key_token_scale)
        _kts = np.reshape(_kts, _kts.shape[0:2] + (-1,))
        key_scales = emu.rf18(_kts.repeat(kv_groups, axis=1) / _LOG2E)
        # (batch, kv_heads, n_kv_tiles, dv_blocks, PWORD) -> (batch, heads, n_kv_tiles, dv),
        # expanded over heads the same way k/v are: V's DC vector is PER HEAD, so a
        # head-shared vbar restores the wrong vector (it keeps only 67-84% of |mu|), and
        # PER TILE because the mass a tile drops belongs to that tile's keys.
        _vcm = np.asarray(self.value_column_mean)
        _vcm = np.reshape(_vcm, _vcm.shape[0:-2] + (_vcm.shape[-2] * _vcm.shape[-1],))
        per_row = _vcm.ndim == 5  # a verify: each row's own [vbar | sum] per tile
        _vcm = _vcm[..., : _vcm.shape[-1] // (1 + per_row)]
        _vbar_all = emu.rf18(_vcm.repeat(kv_groups, axis=1))
        # (batch, kv_heads, dv_blocks, PWORD) -> (batch, heads, dv): the offset V was
        # CENTRED about at write time, owed back as (total mass) * mu. Per head, not per
        # tile -- it is a basis choice fixed before the first token, not an estimate.
        _vm = np.asarray(self.v_mean)
        _vm = np.reshape(_vm, _vm.shape[0:-2] + (_vm.shape[-2] * _vm.shape[-1],))
        # (kv_heads, dv): one row every sequence shares (the device's vmu_rows == 1).
        _vm = _vm.reshape(-1, k.shape[1] // kv_groups, _vm.shape[-1])
        _vmu_all = emu.rf18(_vm.repeat(kv_groups, axis=1))

        def apply_exp(arr):
            # exp(x) = EXP2(x * log2(e)); the hardware pre-scale + EXP2 are each an
            # elementwise op, so round to f18 after each, like a LUT lookup's result.
            return emu.rf18(np.exp2(emu.rf18(arr * _LOG2E)))

        def apply_inv(arr):
            # 1/x via the hardware RECIP instruction -- no LUT, so no chaining knob.
            return emu.rf18(1.0 / arr)

        num_heads = q.shape[1]
        batch_size = q.shape[0]
        out_flat = output.reshape(batch_size, num_heads, q.shape[2], -1)
        for b in range(batch_size):
            for h in range(num_heads):
                q_h = q[b, h]  # (seq, dim)
                k_h = k[b, h]  # (ctx, dim)
                v_h = v[b, h]  # (ctx, dv)
                mask_h = mask[min(b, _mask_batch - 1), h if _mask_heads > 1 else 0]  # (seq, ctx)
                seq = q_h.shape[0]
                dv = v_h.shape[1]

                # Per-row running state as (seq, 1) column vectors (matches the
                # adder-tree reduction's keepdims output); o_run is (seq, dv).
                m_run = None
                l_run = np.zeros((seq, 1), np.float32)
                o_run = np.zeros((seq, dv), np.float32)
                for t in range((context_len + kv_tile_ctx - 1) // kv_tile_ctx):
                    g0 = t * kv_tile_ctx
                    g1 = min(g0 + kv_tile_ctx, context_len)
                    s = emu.rf18(q_h.astype("int32") @ k_h[g0:g1].T.astype("int32"))
                    # PER-ROW dequant: dq_rows[b, h] is (seq, 1), broadcasting over the
                    # score tile's key axis exactly as the device's per-row port-1 value does.
                    # per-ROW Q dequant, then per-TOKEN K dequant (which carries `scale`)
                    s = emu.rf18(emu.rf18(s * dq_rows[b, h]))
                    s = emu.rf18(s * key_scales[b, h][g0:g1])
                    s = emu.rf18(s + emu.rf18(mask_h[:, g0:g1]))  # (seq, tile)
                    tile_max = np.max(s, axis=-1, keepdims=True)  # (seq, 1)
                    if t == 0:
                        m_new = tile_max
                        alpha = None
                    else:
                        m_new = np.maximum(m_run, tile_max)
                        alpha = apply_exp(emu.rf18(m_run - m_new))  # exp(m_old - m_new), (seq,1)
                    # P is quantized against the TILE max so it peaks at 1.0 in every tile,
                    # and beta = exp(tile_max - m_new) puts the contribution back on the
                    # global scale. On tile 0 m_new == tile_max, so beta == 1 -- matching the
                    # device, where the branch-free carry init makes tile 0 fall out of the
                    # same recurrence.
                    p = apply_exp(emu.rf18(s - tile_max))
                    beta = apply_exp(emu.rf18(tile_max - m_new))
                    # Rounded on the UNSIGNED 255 grid (zero-pinned: no zp), which is what
                    # the denominator sums; the signed int8 the MVM sees is that minus 128.
                    pq_u = np.round(np.clip(emu.rf18(p * q_scale_f18), 0.0, 255.0))
                    pq = emu.round_clip_cast(pq_u - 128.0)
                    # A verify row's later keys: code 0 and out of its column sum.
                    visible = mask_h[:, g0:g1] == 0 if per_row else np.ones((1, g1 - g0), bool)
                    pq = np.where(visible, pq, 0).astype(pq.dtype)

                    # The denominator must sum the SAME values the MVM multiplies, or the
                    # mass the numerator rounded away is never renormalised out and shows
                    # up as a systematic downward bias. Mirrors the device exactly: the
                    # adder tree reduces the ROUNDED integers, and one multiply per ROW
                    # brings the sum back to P units.
                    def _rowsum(x):
                        o = _reduce_add_f18(x.reshape(x.shape[0:-1] + (-1, PWORD)), axis=(-2,))
                        return _reduce_adder_tree(o, axis=-1).squeeze(-1)  # (seq, 1)

                    den = pq_u.astype(np.float32)  # the grid the numerator reconstructs
                    s_tile = _rowsum(den)
                    s_tile = emu.rf18(s_tile * emu.rf18(_vec(self.denominator_scale)[0]))
                    contrib = emu.rf18(
                        emu.rf18(pq.astype("int32") @ v_h[g0:g1].astype("int32")) * out_dq_f18
                    )
                    # _flash_vsum: the other half of the unsigned-grid split, over exactly
                    # the rows the MVM summed.
                    voff = emu.rf18(
                        emu.rf18(visible.astype("int32") @ v_h[g0:g1].astype("int32")) * out_dq_f18
                    )
                    contrib = emu.rf18(contrib + emu.rf18(voff * 128.0))
                    # l carries the TOTAL mass; the numerator gets l_drop * vbar back.
                    # l_drop is formed BEFORE beta -- both sums are in the tile's own P
                    # units, which is what vbar is multiplied by.
                    l_tot = _rowsum(p)
                    l_drop = emu.rf18(l_tot - s_tile)
                    # The DC rides the TOTAL mass, and the device rebuilds it as
                    # (quantized mass) + l_drop rather than reusing l_tot -- the f18
                    # rounding of that sum is part of the result.
                    mass = emu.rf18(s_tile + l_drop)
                    s_tile = emu.rf18(l_tot * beta)
                    contrib = emu.rf18(contrib + emu.rf18(l_drop * _vbar_all[b, h, t]))
                    contrib = emu.rf18(
                        contrib + emu.rf18(mass * _vmu_all[b if len(_vmu_all) > 1 else 0, h])
                    )
                    contrib = emu.rf18(contrib * beta)  # device order: dequant, then rescale
                    if t == 0:
                        l_run = s_tile
                        o_run = contrib
                    else:
                        l_run = emu.rf18(emu.rf18(alpha * l_run) + s_tile)
                        o_run = emu.rf18(emu.rf18(alpha * o_run) + contrib)
                    m_run = m_new

                inv_l = apply_inv(l_run)  # (seq, 1); native RECIP, no Newton refinement
                out_flat[b, h] = emu.rf18(o_run * inv_l)
        return None


axq_sdpa = register_op(
    AxQSDPA,
    "llm.axq_sdpa",
    generation=[HardwareGeneration.EUROPA],
    atomic=False,
)
