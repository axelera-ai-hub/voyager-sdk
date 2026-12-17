#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#

# mypy: disable-error-code="attr-defined, index, arg-type, type-var, call-overload, assignment"

"""``atomic.matmul`` with an arbitrary fused DPU elementwise chain (llm.matmul_dpu_chain).

The matmul half is ``axol.atomic.matmul`` verbatim -- same IFD0 walk, same MVM accumulate,
same ODR write; the difference is what happens between the int32 accumulator and the
output. This is the matmul counterpart of ``axten``'s ``convolution_dpu_chain``, and it
imports that module's chain machinery rather than restating it: the op enum, the LUT
chaining, the operand packing and the float18 emulation are all shared, so the two cannot
drift.

WHY, RATHER THAN ANOTHER FUSED OP
=================================
``quantized_matmul_activation`` hard-codes one post-matmul program -- dequantize, optional
LUT, optional requantize -- as several near-identical Datapath bodies, and every new
combination has wanted a new op or a new flag. A chain makes the program a runtime value:
N fused elementwise steps become N chain steps.

THE THIRD OPERAND KIND
======================
``convolution_dpu_chain`` supports two kinds of operand: PER-OUTPUT-CHANNEL, packed by
``compile_chain`` into one table and streamed through IFD1, and PER-TENSOR, read from a
DPU-resident buffer at a constant index. AxQ needs a third, and it is the whole reason
this op exists rather than a thin wrapper.

An AxQ matmul reconstructs::

    y[m][n] = sx[m] * S[n] * sum_k xq[m][k] * wq[k][n]

because the activation carries one scale per ROW and the weight one per output CHANNEL,
and neither depends on k, so both leave the sum. ``S[n]`` is an ordinary per-channel step
(``mul``). ``sx[m]`` is neither per-channel nor per-tensor: it is constant across the
output channels of a row and changes with the row.

It costs nothing extra to supply. ``atomic.matmul``'s loop nest is
``for m, n_blocks in A.grid(...)`` with one Datapath per pair, so a per-row operand is
constant within a Datapath and is read once at index ``m`` -- and because it does not vary
across the lanes the per-channel stream feeds, it needs no IFD port and cannot contend with
that stream. Use ``mul_per_row`` (or ``add_per_row``) to author one; the value comes from
``row_params`` rather than ``chain_params``.

At M=1 a per-row operand is just a per-tensor one, so a decode-only path can use a plain
scalar step and no ``row_params`` at all.

WHAT A PER-ROW OPERAND COSTS
============================
It is free in bandwidth and expensive in INSTRUCTIONS, and the second half is what bounds
M. A DPU-direct read at a loop-varying index cannot be a loop -- the address is an
instruction immediate -- so one per-row step unrolls the whole ``(m, n_blocks)`` nest into
the DPU program. Measured, N_BLOCKS=8, an 11-step SwiGLU chain: 14 M_DPU instructions at
any M without a per-row step, and ~15 * M * N_BLOCKS with one (968 at M=8, 1936 at M=16
against the 1024-instruction M_DPU memory, which is exactly where a compile starts failing
with "can not fit the instructions for task idx ...").

So the op puts the per-row operand on the STREAM and the per-channel operands in
REGISTERS -- the opposite of the obvious assignment, and the whole reason M is free. Only
the output-block loop unrolls, and the IMC bounds that to a handful of blocks per call
anyway (``K_BLOCKS * N_BLOCKS * lanes <= 256``), so the program is a fixed 176 instructions
for an 11-step 2-lane SwiGLU chain at N_BLOCKS=8 -- the same at M=1 and at M=64, where the
register-resident arrangement needed 968 and did not compile at all past M=8.

Measured at a real call shape (K=2048, 4 output blocks x 2 lanes, M=64), against the same
11-step chain with the per-row step replaced by a per-channel one: 64.1 us against 62.2 us.
The per-row scale costs 3%. Getting this backwards cost 34%.

What it costs instead is COLUMNS. The per-channel operands are register-resident, so
``N_BLOCKS * width <= 64``, the B register file -- 4096 output channels per call at width 1,
2048 at width 2, 1024 at width 4 (verified by compiling up to the boundary at each). That
bound and the IMC's are COMPARABLE, so which one binds depends on the chain. Europa's IMC
holds 288 pword blocks (4 weightsets x 9 x 8, i.e. 576 in by 512 out per weightset), so it
allows ``288 / (K_BLOCKS * lanes)`` output blocks; registers bind below
``K_BLOCKS * lanes < 4.5 * width`` -- K under 576 for a 2-lane SwiGLU chain, under 1152 at
one lane, under 288 for a plain dequant. The projections in a 2B-and-up decoder are all
IMC-bound (K >= 2048), but a wide chain on a short reduction is not, and that is the case
to watch. Note ``A.metis.IMC_SHAPE`` is hardcoded to OMEGA's 4x8x8=256, which is where a
256 in any surrounding code comes from; Europa is 288.

EXACTLY ONE SIDE CAN BE UNBOUNDED, AND WHICH ONE IS A CHOICE. There is one ``i1`` stream
and an IFD block is one affine walk, so one operand kind can arrive per Datapath and the
other has to be a one-shot preload -- resident, and therefore bounded. This op spends that
on rows because M is the unbounded axis of a prefill and the IMC already bounds columns.
Swapping it back gives unbounded columns for M <= 64 (with the row loop tiled, ~5 us per
region), which is the arrangement to reach for if a small-K, many-column op ever turns up.
Cheaper first moves if the column bound does bite: implement the per-tensor operand kind
``convolution_dpu_chain`` already has, since two of a SwiGLU chain's four operands are the
per-TENSOR SiLU constants and dropping them takes width 4 to 2 -- which moves the crossover
from K<576 to K<288 and puts it out of reach; or split the output across calls, which the
schedule does for the IMC anyway.

THE HARDWARE HAS A PRIMITIVE FOR THIS, AND THE COMPILER NEVER EMITS IT
----------------------------------------------------------------------
The DPU's binary-op encoding carries ``bcast_offset_mode`` and ``loop_select``
(``dpu_instruction_format_binary_op_t`` in the firmware headers; ``applyOffsetBroadcast``
in the Europa simulator). In OFFSET mode the hardware adds a LOOP COUNTER to ``src1``'s
register index; in BROADCAST mode it splats lane ``counter % 64`` of ``src1`` across the
PWORD. Either one makes ``value * sx[m]`` a single instruction whose operand advances with
the row loop -- no unrolling, no tiling, and with broadcast a single register holds 64
rows' scales. Every emission site hardcodes both fields to 0, and axscript has no way to
ask for them, so none of it is reachable from here. It would let a per-row operand
live in a register without unrolling anything, and that is the way out of the choice above
rather than a nicety: a per-row operand is a SCALAR while a per-channel one is a whole
PWORD, so packed one-per-lane, 64 registers hold 4096 rows against 64 output blocks. Rows
resident and packed, channels streamed, and both axes are effectively unbounded. It would
also mean ``act_had_quant_i8_rvv`` should stop broadcasting its row scale across the PWORD
and pack 64 rows into one instead.

Three other ways to spend the row operand were tried on device and are all worse:

* **Both operands on the stream.** There is one physical IFD1 stream (``i1``), and a port
  runs ONE block's program across the whole nest before the next, so two ``A.IFD(num=1)``
  blocks do not interleave per Datapath -- the DPU sees every row value, then every channel
  value. Measured with 4 rows and one channel operand, the first Datapath popped
  ``r[0], r[1]`` and the third popped the channel constant twice; separate streams and a
  single shared buffer both behave the same way. What DOES work is what this op relies on:
  one side arrives as a preload BURST before the body (``InsertDPUBufferLoading`` hoists
  the register-resident operands into their own IFD1 block, popped in the DPU block init),
  and the other as one pop per Datapath after it. Burst-then-pops matches the port's
  block-at-a-time drain; pops-interleaved-with-pops does not.
* **Both operands in registers, with the row loop tiled** to keep each program under the
  1024-instruction M_DPU memory. Works, and costs 34% at M=64 -- a flat ~5 us per
  ``A.script()`` region, independent of program size.
* **Putting the row loop inside the Datapath and the output-block loop outside**, so one
  unrolled program serves every block. ``lower_virtual_imc`` rejects the resulting IFD0
  walk ("Repeat extent 1 is not divisible by old repeat factor 64") because the row index
  is then live in the pushed address.

LANES
=====
A chain runs over ``lanes`` running values, not one. Each step names a ``dst`` lane, and a
step can take its operand FROM another lane (``mul_lane``), which is what lets two matmul
outputs merge -- SwiGLU is two independent chains that meet at a multiply. With
``lanes=L`` the IMC carries ``L * N_BLOCKS`` output columns, lane-minor, and each Datapath
runs L accumulations before the chain, exactly as ``fused_gate_up_swiglu`` pairs gate and
up in consecutive columns.

What bounds the lane count is the DPU's 8-register bank: the lanes, any scratch lanes a
sub-program needs, and one register for the incoming operand all live there. What a lane
costs at runtime is IFD0 bandwidth, since the activation row is re-streamed once per lane.

SiLU IS NOT A LUT ON EUROPA
===========================
It is ``x * RECIP(1 + EXP2(-x*log2e))`` -- the hardware exponential and reciprocal, no
table and no calibrated range. So the vocabulary carries ``EXP2`` and ``RECIP`` and
``silu()`` is a six-step sub-program over a scratch lane, rather than a LUT step.

NOT EVERYTHING IS A CHAIN STEP
==============================
The per-row activation *quantize* stays outside: the absmax is a REDUCTION and has to see
the whole row before it can scale any of it, so it remains a separate pass
(``act_had_quant_i8_rvv``).
"""

from dataclasses import dataclass
from enum import Enum

import axelera.compiler.alto.script as A
import numpy as np

# The chain machinery is SHARED with axten's convolution_dpu_chain, not copied: the op
# table, LUT chaining and operand packing are the substance, and a second copy would be a
# second thing to keep in step with the DPU.
from axelera.compiler.alto.axol.atomic.matmul import AtomicMatMul
from axelera.compiler.alto.axol.utils.lut_chain import ChainedLUTMethod, chained_lut_dpu
from axelera.compiler.alto.compiler.config import get_alto_config
from axelera.compiler.alto.compiler.device import (
    DPU_REG_BANK_A_DEPTH,
    DPU_REG_BANK_B_DEPTH,
    PWORD,
)
from axelera.compiler.alto.compiler.device.annotatable import JSONDataclass
from axelera.compiler.alto.compiler.dtypes import MetisFloats
from axelera.compiler.alto.compiler.interpreter import emulation as emu
from axelera.compiler.alto.compiler.op_registry import Arg, BufferInfo, register_op
from axelera.compiler.axten.ops.vision.convolution_dpu_chain import (
    _NP_OPS,
    _TIR_OPS,
    _apply_lut_chain,
    _lut_rows,
    _pword_rows,
)
from axelera.config import HardwareGeneration
from tvm import tir

#: log2(e). EXP2 is the hardware exponential, so exp(-x) == EXP2(-x * log2e).
LOG2E = 1.44269504088896340736


class ChainOp(str, Enum):
    """A DPU step. The binary ones take an operand; EXP2/RECIP/COPY do not.

    Extends axten's ElementwiseOp with the two hardware unaries, because SiLU on Europa is
    built from them rather than from a LUT. There is no divide -- the DPU has no divider,
    which is what RECIP is for.
    """

    ADD = "add"
    SUB = "sub"  # value - operand
    RSUB = "rsub"  # operand - value
    MUL = "mul"
    MIN = "min"
    MAX = "max"
    LUT = "lut"
    EXP2 = "exp2"
    RECIP = "recip"
    COPY = "copy"  # dst <- src lane, so a sub-program can keep its input


class OperandSource(str, Enum):
    """Where a binary step's operand comes from.

    ``CHANNEL`` is the IFD1 table indexed by output-channel block, ``ROW`` is ``row_params``
    indexed by the m loop var, ``LANE`` is another running value. Unary and LUT steps use
    none of them.
    """

    CHANNEL = "channel"
    ROW = "row"
    LANE = "lane"


_BINARY = {op: _TIR_OPS[k] for k in _TIR_OPS for op in [ChainOp(k.value)]}
_NP_BINARY = {op: _NP_OPS[k] for k in _NP_OPS for op in [ChainOp(k.value)]}
_UNARY = (ChainOp.EXP2, ChainOp.RECIP)
_NP_UNARY = {ChainOp.EXP2: np.exp2, ChainOp.RECIP: lambda v: 1.0 / v}


@dataclass(frozen=True, repr=False)
class MatMulStep(JSONDataclass):
    """One step. ``dst`` is the lane it writes; ``slot`` locates a binary operand within
    its source (or names the source LANE); ``lut_row``/``n_luts``/``method`` locate a LUT."""

    op: ChainOp = ChainOp.ADD
    dst: int = 0
    source: OperandSource = OperandSource.CHANNEL
    slot: int = 0
    lut_row: int = 0
    n_luts: int = 1
    method: ChainedLUTMethod = ChainedLUTMethod.ADDITIVE


@dataclass(frozen=True, repr=False)
class MatMulChain(JSONDataclass):
    """The elementwise program applied to the lanes, in order."""

    steps: tuple = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", tuple(self.steps))

    def _count(self, source) -> int:
        return sum(1 for s in self.steps if s.source is source and s.op in _BINARY)

    @property
    def width(self) -> int:
        """IFD1 operands per output-channel block."""
        return self._count(OperandSource.CHANNEL)

    @property
    def row_width(self) -> int:
        """Row operand SLOTS, not steps -- several steps can share one (see mul_per_row)."""
        return max((s.slot + 1 for s in self.steps if s.source is OperandSource.ROW), default=0)

    @property
    def n_lut_rows(self) -> int:
        return max((s.lut_row + s.n_luts for s in self.steps if s.op is ChainOp.LUT), default=0)

    @property
    def max_lane(self) -> int:
        """Highest lane index the program touches, as source or destination."""
        touched = [s.dst for s in self.steps]
        touched += [s.slot for s in self.steps if s.source is OperandSource.LANE]
        return max(touched, default=0)


# --------------------------------------------------------------------------- authoring


@dataclass(frozen=True)
class Step:
    """An authoring record: the op, where its operand comes from, and which lane it writes.

    ``slot`` is set only by a per-row step reusing an earlier step's operand.
    """

    op: ChainOp
    const: object = None
    dst: int = 0
    source: OperandSource = OperandSource.CHANNEL
    method: ChainedLUTMethod = ChainedLUTMethod.ADDITIVE
    slot: "int | None" = None


def add(const, dst: int = 0) -> Step:
    return Step(ChainOp.ADD, const, dst)


def sub(const, dst: int = 0) -> Step:
    return Step(ChainOp.SUB, const, dst)


def rsub(const, dst: int = 0) -> Step:
    return Step(ChainOp.RSUB, const, dst)


def mul(const, dst: int = 0) -> Step:
    return Step(ChainOp.MUL, const, dst)


def minimum(const, dst: int = 0) -> Step:
    return Step(ChainOp.MIN, const, dst)


def maximum(const, dst: int = 0) -> Step:
    return Step(ChainOp.MAX, const, dst)


def relu(dst: int = 0) -> Step:
    return Step(ChainOp.MAX, 0.0, dst)


def lut(table, method: ChainedLUTMethod = ChainedLUTMethod.ADDITIVE, dst: int = 0) -> Step:
    return Step(ChainOp.LUT, table, dst, method=method)


def mul_per_row(const=None, dst: int = 0, slot: "int | None" = None) -> Step:
    """Multiply by one value per output row -- an AxQ activation scale ``sx[m]``.

    Pass ``slot`` instead of ``const`` to reuse an earlier per-row operand rather than
    allocate a second. Both lanes of a SwiGLU need the SAME ``sx``, and
    ``act_had_quant_i8_rvv`` emits exactly one column of it, so the second step has to
    share the first's slot or the buffer shapes will not meet.
    """
    return Step(ChainOp.MUL, const, dst, OperandSource.ROW, slot=slot)


def add_per_row(const=None, dst: int = 0, slot: "int | None" = None) -> Step:
    return Step(ChainOp.ADD, const, dst, OperandSource.ROW, slot=slot)


def mul_lane(src: int, dst: int = 0) -> Step:
    """``lane[dst] *= lane[src]`` -- the merge. SwiGLU is two chains meeting here."""
    return Step(ChainOp.MUL, src, dst, OperandSource.LANE)


def copy_lane(src: int, dst: int = 0) -> Step:
    return Step(ChainOp.COPY, src, dst, OperandSource.LANE)


def exp2(dst: int = 0) -> Step:
    return Step(ChainOp.EXP2, None, dst)


def recip(dst: int = 0) -> Step:
    return Step(ChainOp.RECIP, None, dst)


def silu(dst: int, scratch: int) -> list:
    """SiLU(lane[dst]) as ``x * RECIP(1 + EXP2(-x*log2e))``, using ``scratch`` to keep x.

    The hardware exponential and reciprocal, matching what ``fused_gate_up_swiglu`` emits
    on Europa -- no table, no calibrated range. The two constants ride the per-channel
    stream as broadcast scalars, which costs two IFD1 slots; a DPU-resident per-tensor
    source would save them and is not implemented.
    """
    return [
        copy_lane(dst, scratch),
        mul(-LOG2E, scratch),
        exp2(scratch),
        add(1.0, scratch),
        recip(scratch),
        mul_lane(scratch, dst),
    ]


def _try_int(value, scale: int = 1):
    """``int(value) * scale``, or None when the extent is symbolic (a tiled operand)."""
    try:
        return int(value) * scale
    except (TypeError, ValueError):
        return None


def _row_rows(const, rows: int, what: str) -> np.ndarray:
    """A per-row operand as ``(rows, PWORD)`` float32, the value broadcast across lanes."""
    from tvm.relay.backend.contrib.axelera.utils import float18

    values = np.asarray(const, np.float32).reshape(-1)
    if values.size == 1:
        values = np.full((rows,), float(values[0]), np.float32)
    if values.size != rows:
        raise ValueError(f"{what}: per-row operand has {values.size} values, expected {rows}.")
    return np.repeat(float18.np_round_float32_to_float18(values)[:, None], PWORD, axis=1)


def compile_matmul_chain(steps, output_channels: int, rows: int):
    """Pack authoring ``steps`` into ``(spec, chain_params, row_params, lut_params)``.

    ``chain_params`` is ``(n_blocks * width, PWORD)`` interleaved block-major so a Datapath
    reads its ``width`` operands contiguously; ``row_params`` is ``(rows, row_width, PWORD)``,
    the shape ``act_had_quant_i8_rvv`` already emits. Either is None when the chain has no
    step of that kind.
    """
    if output_channels % PWORD:
        raise ValueError(f"output_channels ({output_channels}) must be a multiple of {PWORD}.")

    spec, chan_slots, row_slots, lut_table = [], [], [], []
    for i, step in enumerate(steps):
        if not isinstance(step, Step):
            raise TypeError(f"chain[{i}] must be a Step (see add/mul/silu/...), got {step!r}.")
        what = f"chain[{i}] ({step.op.value} -> lane {step.dst})"
        if step.op is ChainOp.LUT:
            table = _lut_rows(step.const, what)
            spec.append(
                MatMulStep(
                    op=ChainOp.LUT,
                    dst=step.dst,
                    lut_row=len(lut_table),
                    n_luts=len(table),
                    method=step.method,
                )
            )
            lut_table.extend(table)
        elif step.op in _UNARY:
            spec.append(MatMulStep(op=step.op, dst=step.dst))
        elif step.source is OperandSource.LANE:
            # const IS the source lane for a lane-valued operand (and for COPY).
            spec.append(
                MatMulStep(
                    op=step.op, dst=step.dst, source=OperandSource.LANE, slot=int(step.const)
                )
            )
        elif step.source is OperandSource.ROW:
            slot = step.slot
            if slot is None:
                slot = len(row_slots)
                row_slots.append(_row_rows(step.const, rows, what))
            elif not 0 <= slot < len(row_slots):
                raise ValueError(
                    f"{what}: reuses row slot {slot}, which no earlier step "
                    f"allocated ({len(row_slots)} so far)."
                )
            spec.append(MatMulStep(op=step.op, dst=step.dst, source=OperandSource.ROW, slot=slot))
        else:
            if step.const is None:
                raise ValueError(f"{what}: needs a constant operand.")
            spec.append(
                MatMulStep(
                    op=step.op, dst=step.dst, source=OperandSource.CHANNEL, slot=len(chan_slots)
                )
            )
            chan_slots.append(_pword_rows(step.const, output_channels, what))

    chain_params = row_params = lut_params = None
    if chan_slots:
        chain_params = np.stack(chan_slots).transpose(1, 0, 2).reshape(-1, PWORD).copy()
    if row_slots:
        row_params = np.stack(row_slots).transpose(1, 0, 2).copy()
    if lut_table:
        lut_params = np.stack(lut_table)
    return MatMulChain(tuple(spec)), chain_params, row_params, lut_params


# --------------------------------------------------------------------------- emission


def _emit_lane_init(regs, matmul_stream, lanes, n_regs):
    """Pop one accumulation per lane into its register, and zero the scratch above them.

    A trace-time Python helper rather than a loop in the traced body: TVMScript claims
    ``for`` and ``range`` inside ``A.script()`` for its own loop forms.
    """
    for lane in range(n_regs):
        value = (
            A.cast(matmul_stream.pop(), "float18x64")
            if lane < lanes
            # No accumulator behind a scratch lane; a chain must write one before it reads
            # it (silu's copy_lane does), so this is a defined start, not a usable value.
            else A.cast(0.0, "float18x64")
        )
        A.buffer_store(regs, value, [lane])


def _emit_row_operands(regs, row_stream, first, row_width):
    """Pop the per-row operands into registers, once per Datapath.

    Once per SLOT, not once per step: several steps can share a slot (SwiGLU puts the same
    sx on both lanes) and the IFD pushes one value per slot, so popping per step would
    walk off the stream.
    """
    for slot in range(row_width):
        A.buffer_store(regs, A.cast(row_stream.pop(), "float18x64"), [first + slot])


def _emit_operand_pops(regs, stream, first, count):
    """Pop ``count`` operands into consecutive registers, once per use.

    Slot order, not step order: several steps can share a slot and the IFD pushes one
    value per slot, so popping per step would walk off the stream.
    """
    for slot in range(count):
        A.buffer_store(regs, A.cast(stream.pop(), "float18x64"), [first + slot])


def _emit_row_direct(regs, row_flat, base, first, row_width):
    """Read the per-row operands straight into registers, the transport IFD1 gave up.

    A register read is an instruction immediate, so it unrolls whatever loop varies it --
    here only M, which is 1 on the path that uses this. See ``_emit_chain``. The buffer
    must be FLAT: a DPU direct access rejects anything with a second dimension, even the
    (rows, 1) the row scales naturally have.
    """
    for slot in range(row_width):
        A.buffer_store(regs, A.cast(row_flat[base + slot], "float18x64"), [first + slot])


def _emit_chain(
    chain,
    regs,
    temp,
    row_first,
    chan_flat,
    chan_base,
    lut_params,
    lut_tmp,
    lut_acc,
    chan_first=None,
):
    """Emit ``chain`` inside an open ``A.DPU()`` block, over the lane registers ``regs``.

    Plain Python at trace time -- the branch below picks which operand to emit, it does not
    become a TIR ``if``.

    Which operand is streamed and which is register-resident is THE performance decision in
    this op, and it is the opposite way round from the obvious one. A register read is an
    instruction immediate, so it unrolls whatever loop varies it; a stream pop is the same
    instruction every iteration. Per-row operands therefore go on the stream, where M costs
    nothing, and per-channel operands into registers, where they unroll only the
    output-block loop -- which the IMC already bounds to a handful of blocks per call.
    A lane operand is just another register, so a merge costs nothing either way.

    ``chan_first`` INVERTS that, and decode wants it inverted: see ``_emit_streamed``
    for why M=1 makes the row operand the cheap one to unroll.
    """
    for step in chain.steps:
        if step.op is ChainOp.LUT:
            lut_regs = [
                A.cast(lut_params[step.lut_row + k], "float18x64") for k in range(step.n_luts)
            ]
            value = chained_lut_dpu(
                regs[step.dst], lut_regs, method=step.method, tmp=lut_tmp, acc=lut_acc
            )
        elif step.op is ChainOp.COPY:
            value = regs[step.slot]
        elif step.op is ChainOp.EXP2:
            value = A.dpu.ops.exp2(regs[step.dst])
        elif step.op is ChainOp.RECIP:
            value = A.dpu.ops.recip(regs[step.dst])
        elif step.source is OperandSource.LANE:
            value = _BINARY[step.op](regs[step.dst], regs[step.slot])
        elif step.source is OperandSource.ROW:
            value = _BINARY[step.op](regs[step.dst], regs[row_first + step.slot])
        elif chan_first is not None:
            value = _BINARY[step.op](regs[step.dst], regs[chan_first + step.slot])
        else:
            A.buffer_store(regs, A.cast(chan_flat[chan_base + step.slot], "float18x64"), [temp])
            value = _BINARY[step.op](regs[step.dst], regs[temp])
        A.buffer_store(regs, value, [step.dst])


def _emit_implementation(op) -> None:
    """Pick the schedule. Plain Python: a branch in ``implementation`` would be PARSED."""
    if op.chain_params_base is None:
        op._emit_direct()
    else:
        op._emit_streamed()


class MatMulDPUChain(AtomicMatMul):
    """``atomic.matmul`` with a fused DPU elementwise chain. See the module docstring."""

    chain = Arg(
        MatMulChain,
        default=None,
        kw=True,
        description="The elementwise program applied to the lanes, from " "compile_matmul_chain.",
    )
    lanes = Arg(
        int,
        default=1,
        kw=True,
        description="Independent matmuls sharing one activation row. The IMC holds "
        "`lanes` output-channel blocks per output block, lane-minor, and the "
        "chain reduces them to the one value lane 0 holds at the end.",
    )
    chain_params = Arg(
        MetisFloats[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(N_BLOCKS * width,) per-output-channel operands, block-major and "
        "slot-minor, streamed through IFD1.",
    )
    row_params = Arg(
        MetisFloats[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(M, row_width) per-row operands, each value broadcast across the "
        "lanes. Read at the m loop var; uses no IFD port. This is exactly what "
        "act_had_quant_i8_rvv emits, so the two compose directly.",
    )
    chain_params_base = Arg(
        tir.PrimExpr | int | None,
        default=None,
        kw=True,
        description="Output-block offset of this call's operands inside chain_params. "
        "Passing it means the caller staged the WHOLE table in L1 once and hands the same "
        "buffer to every tile, and SELECTS the streamed schedule -- see _emit_streamed.",
    )
    lut_params = Arg(
        MetisFloats[tir.Buffer, "..."] | None,
        default=None,
        kw=True,
        description="(n_lut_rows,) LUT tables, read DPU-direct at a constant index.",
    )

    def _chain(self) -> MatMulChain:
        chain = self.chain
        return chain if isinstance(chain, MatMulChain) else MatMulChain()

    def _shape(self):
        """(M, K_BLOCKS, N_BLOCKS, lanes, n_regs). N_BLOCKS counts OUTPUT blocks, so the
        IMC is `lanes` times wider.

        The three extents are left SYMBOLIC, as ``atomic.matmul`` leaves them: a tiled
        operand's extent is ``min(full_tile, remainder)`` even when the tile count is
        forced, so an ``int()`` here is what stops a caller passing ``A.tiles`` slices.
        Index rather than unpack -- emulate() sees the same buffers as numpy WITH the
        PWORD lane (and the IMC's second one) as trailing axes.
        """
        m, k_blocks = self.matrix_ifd.shape[0], self.matrix_ifd.shape[1]
        lanes = int(self.lanes)
        n_blocks = self.matrix_imc.shape[1] // lanes if lanes > 1 else self.matrix_imc.shape[1]
        n_regs = max(lanes, self._chain().max_lane + 1)
        return m, k_blocks, n_blocks, lanes, n_regs

    def validate(self) -> None:
        lanes = int(self.lanes)
        output = self.output
        try:
            # The base checks output against the FULL IMC width, which with lanes > 1 counts
            # the interleaved columns; the lane-aware check is below.
            if lanes > 1:
                self.output = None
            super().validate()
        finally:
            self.output = output

        chain = self._chain()
        m, _, n_blocks, _, n_regs = self._shape()
        imc_cols = _try_int(self.matrix_imc.shape[1])
        if lanes < 1 or (imc_cols is not None and imc_cols % lanes):
            raise ValueError(
                f"matrix_imc has {imc_cols} column blocks, not a multiple of lanes={lanes}."
            )
        generation = self.generation or get_alto_config().generation
        depth = DPU_REG_BANK_A_DEPTH[generation]
        streamed = self.chain_params_base is not None
        # Streamed, the per-channel operands live in registers too and the scratch the
        # buffer read needed goes away.
        needed = n_regs + chain.row_width + (chain.width if streamed else 1)
        if needed > depth:
            raise ValueError(
                f"the chain needs {n_regs} lanes, {chain.row_width} per-row operands and "
                f"{chain.width if streamed else 1} "
                f"{'per-channel operands' if streamed else 'operand register'} = {needed}, "
                f"over the DPU's {depth}."
            )
        if streamed and _try_int(m) != 1:
            raise ValueError(
                f"chain_params_base selects the streamed schedule, which reads the per-row "
                f"operands DPU-direct and so unrolls M; it is for decode, but M is {m}."
            )
        # Only when the extent is concrete: a tiled operand is symbolic, and the tiling
        # pass sizes it below the value that would have been checked here anyway.
        channels = DPU_REG_BANK_B_DEPTH[generation]
        concrete_blocks = _try_int(n_blocks)
        if concrete_blocks is not None and concrete_blocks * chain.width > channels:
            raise ValueError(
                f"{concrete_blocks} output blocks x {chain.width} per-channel operands = "
                f"{concrete_blocks * chain.width} registers, over the DPU's {channels}. Split the "
                f"output: at this chain width a call covers {channels // chain.width} "
                f"blocks ({channels // chain.width * PWORD} channels)."
            )
        if self.partial is not None:
            # partial streams through IFD1, which is where the per-channel operands go.
            raise ValueError("matmul_dpu_chain does not support `partial`: both want IFD1.")
        if not chain.width:
            raise ValueError(
                "matmul_dpu_chain needs at least one per-channel step -- it always declares "
                "the IFD1 stream. Add a mul(1.0) if the chain is genuinely per-row only."
            )
        if isinstance(output, (tir.Buffer, tir.BufferSlice)) and lanes > 1:
            actual = tuple(_try_int(d) for d in output.shape)
            expect = (_try_int(m), _try_int(n_blocks))
            if None not in actual + expect and actual != expect:
                raise ValueError(f"output must have shape {expect}, got {actual}.")
        for name, buf, expect in (
            # Streamed, chain_params is the whole projection's table, not this call's slice.
            (
                "chain_params",
                self.chain_params,
                (None,) if streamed else (_try_int(n_blocks, chain.width),),
            ),
            ("row_params", self.row_params, (_try_int(m), chain.row_width)),
            ("lut_params", self.lut_params, (chain.n_lut_rows,)),
        ):
            if None in expect or not all(expect):
                continue
            if buf is None:
                raise ValueError(f"chain needs a {name} buffer of shape {expect}.")
            actual = tuple(_try_int(d) for d in buf.shape)
            if None not in actual and actual != expect:
                raise ValueError(f"{name} must have shape {expect}, got {actual}.")

    def infer_outputs(self) -> dict:
        m, _, n_blocks, _, _ = self._shape()
        return {
            "output": BufferInfo(
                shape=(m, n_blocks), dtype="float32x64", scope=self.matrix_ifd.scope()
            )
        }

    def implementation(self) -> None:
        """One of two schedules; ``chain_params_base`` picks. See ``_emit_streamed``."""
        _emit_implementation(self)

    def _emit_direct(self) -> None:
        M, K_BLOCKS, N_BLOCKS, LANES, n_regs = self._shape()
        chain = self._chain()
        width, row_width = chain.width, chain.row_width
        out_dtype = self.output.dtype
        matrix_ifd, matrix_imc = self.matrix_ifd, self.matrix_imc
        chain_params, lut_params = self.chain_params, self.lut_params
        # Bind unconditionally: TVMScript parses a zero-trip loop's body, so the push
        # below is read even when the chain has no per-row step.
        row_params = self.row_params if row_width else self.matrix_ifd
        row_dtype = row_params.dtype
        core, dp_id = self.core, self.id

        # No tiling and no unrolling over M: the per-row operand is STREAMED (one pop per
        # Datapath, the same instruction every time) and the per-channel operands are
        # register-resident. Only the output-block loop unrolls, and the IMC already bounds
        # that to a handful of blocks per call. See WHAT A PER-ROW OPERAND COSTS.
        with A.script():
            for m, n_blocks in A.grid(M, N_BLOCKS):
                with A.Datapath(kind=A.DP_MVMEXE, core=core, id=dp_id):
                    ifd_stream = A.decl_stream("int8x64")
                    row_stream = A.decl_stream(row_dtype)
                    matmul_stream = A.decl_stream("int32x64")
                    dpu_stream = A.decl_stream(out_dtype)

                    # Every lane reduces the SAME activation row against its own columns,
                    # so IFD0 replays the row rather than the row being fetched per lane.
                    for lane, k_blocks in A.grid(LANES, K_BLOCKS):
                        with A.IFD(num=0):
                            ifd_stream.push(matrix_ifd[m, k_blocks])

                    for lane in A.serial(LANES):
                        with A.pseudo.MatMul():
                            acc = A.mvm_accumulator()
                            A.reset_accumulator(acc)
                            for k_blocks in A.serial(K_BLOCKS):
                                acc += A.mvm_1x1(
                                    ifd_stream.pop(), matrix_imc[k_blocks, n_blocks * LANES + lane]
                                )
                            matmul_stream.push(acc)

                    # IFD1 feeds the DPU stage, so it comes AFTER the MVM in the datapath's
                    # pipeline order (IFD0, MVMExe, IAU, IFD1, DPU, ODR). The per-channel
                    # operands ride the same port, hoisted into registers by
                    # InsertDPUBufferLoading, and its preload burst precedes these pops.
                    for slot in A.serial(row_width):
                        with A.IFD(num=1):
                            row_stream.push(row_params[m, slot])

                    with A.DPU():
                        regs = A.array("float18x64", n_regs + 1 + row_width)
                        lut_tmp = A.var("float18x64")
                        lut_acc = A.var("float18x64")
                        _emit_row_operands(regs, row_stream, n_regs + 1, row_width)
                        _emit_lane_init(regs, matmul_stream, LANES, n_regs)
                        _emit_chain(
                            chain,
                            regs,
                            n_regs,
                            n_regs + 1,
                            chain_params,
                            n_blocks * width,
                            lut_params,
                            lut_tmp,
                            lut_acc,
                        )
                        dpu_stream.push(A.cast(regs[0], out_dtype))

                    with A.ODR():
                        self.output[m, n_blocks] = dpu_stream.pop()

    def _emit_streamed(self) -> None:
        """Decode schedule: the per-CHANNEL operands ride IFD1 and the per-ROW ones do not.

        The transports are swapped relative to ``_emit_direct``, and the reason is that at
        M=1 the argument for the usual arrangement evaporates. A DPU-direct read is an
        instruction immediate, so it unrolls the loop that varies it; per-row that loop is
        M, which is 1 here, so the read is free. Per-channel it is the output-block loop,
        which stays ROLLED once the operands come off a stream -- and that is the point.
        The direct read is what makes the datapath stager re-copy chain_params into a
        base-0 buffer at EVERY tile, on a DMA module the weight prefetch then cannot have.
        Streaming it from a table the caller staged in L1 once removes that copy, which is
        the whole reason this schedule exists.

        Only ONE buffer may ride a port: an IFD port runs one buffer's program across the
        entire nest, so two of them do not interleave and the DPU pops all of the first
        before any of the second. That is why the row operands had to leave IFD1 rather
        than join the channel operands on it.

        Shaped after ``fused_gate_up_swiglu`` and ``quantized_matmul_activation``, which
        both stream a once-staged L1 table with a symbolic tile base: the Datapath is per
        M row with the output-block loop INSIDE it, so a datapath's worth of pushes is one
        block program and the pops sit in the DPU body.
        """
        M, K_BLOCKS, N_BLOCKS, LANES, n_regs = self._shape()
        chain = self._chain()
        width, row_width = chain.width, chain.row_width
        out_dtype = self.output.dtype
        matrix_ifd, matrix_imc = self.matrix_ifd, self.matrix_imc
        lut_params = self.lut_params
        row_params = self.row_params if row_width else self.matrix_ifd
        core, dp_id = self.core, self.id
        chan_base = self.chain_params_base
        # A BufferSlice is not a legal stream source ("for a Move, src must be readable"),
        # so re-view the table flat, as qwen3 does with dq_flat. The caller passes the
        # whole buffer and the base, so nothing is lost with the slice.
        params = self.chain_params
        chan = A.alloc_buffer(
            (int(params.shape[0]),),
            params.dtype,
            scope=params.scope(),
            data=getattr(params, "buffer", params).data,
        )
        # Same flattening for the row scales, which a direct access needs 1-D. validate()
        # has pinned their shape to (M, row_width) with M == 1, so the base is row-major.
        row_flat = A.alloc_buffer(
            (max(int(M) * row_width, 1),),
            row_params.dtype,
            scope=row_params.scope(),
            data=getattr(row_params, "buffer", row_params).data,
        )

        with A.script():
            for m in A.serial(M):
                with A.Datapath(kind=A.DP_MVMEXE, core=core, id=dp_id):
                    ifd_stream = A.decl_stream("int8x64")
                    chan_stream = A.decl_stream(chan.dtype)
                    matmul_stream = A.decl_stream("int32x64")
                    dpu_stream = A.decl_stream(out_dtype)

                    # Every lane reduces the SAME activation row against its own columns,
                    # so IFD0 replays the row rather than the row being fetched per lane.
                    for n_blocks, lane, k_blocks in A.grid(N_BLOCKS, LANES, K_BLOCKS):
                        with A.IFD(num=0):
                            ifd_stream.push(matrix_ifd[m, k_blocks])

                    for n_blocks, lane in A.grid(N_BLOCKS, LANES):
                        with A.pseudo.MatMul():
                            acc = A.mvm_accumulator()
                            A.reset_accumulator(acc)
                            for k_blocks in A.serial(K_BLOCKS):
                                acc += A.mvm_1x1(
                                    ifd_stream.pop(),
                                    matrix_imc[k_blocks, n_blocks * LANES + lane],
                                )
                            matmul_stream.push(acc)

                    # One block program for the whole datapath: every output block's
                    # per-channel operands, block-major, from the one staged table.
                    for c in A.serial(N_BLOCKS * width):
                        with A.IFD(num=1):
                            chan_stream.push(chan[chan_base * width + c])

                    with A.DPU():
                        regs = A.array("float18x64", n_regs + row_width + width)
                        lut_tmp = A.var("float18x64")
                        lut_acc = A.var("float18x64")
                        _emit_row_direct(regs, row_flat, m * row_width, n_regs, row_width)
                        for n_blocks in A.serial(N_BLOCKS):
                            _emit_lane_init(regs, matmul_stream, LANES, n_regs)
                            _emit_operand_pops(regs, chan_stream, n_regs + row_width, width)
                            _emit_chain(
                                chain,
                                regs,
                                None,
                                n_regs,
                                None,
                                None,
                                lut_params,
                                lut_tmp,
                                lut_acc,
                                chan_first=n_regs + row_width,
                            )
                            dpu_stream.push(A.cast(regs[0], out_dtype))

                    for n_blocks in A.serial(N_BLOCKS):
                        with A.ODR():
                            self.output[m, n_blocks] = dpu_stream.pop()

    def emulate(self) -> None:  # type: ignore[override]
        """NumPy reference: ``AtomicMatMul.emulate`` into an fp32 scratch -- so the MVM half
        cannot drift from the op this specialises -- then the chain over the de-interleaved
        lanes, one float18 rounding per step, then lane 0 through the output cast."""
        m_sym, _, n_sym, LANES, n_regs = self._shape()
        M, N_BLOCKS = int(m_sym), int(n_sym)
        output_buffer = self.output
        scratch = np.zeros((M, N_BLOCKS * LANES, PWORD), dtype=np.float32)
        self.output = scratch
        try:
            super().emulate()
        finally:
            self.output = output_buffer

        chain = self._chain()
        width = chain.width
        lanes = [scratch[:, lane::LANES] for lane in range(LANES)]
        lanes += [np.zeros_like(lanes[0]) for _ in range(n_regs - LANES)]
        for step in chain.steps:
            if step.op is ChainOp.LUT:
                lanes[step.dst] = _apply_lut_chain(
                    lanes[step.dst], self.lut_params, step.lut_row, step.n_luts, step.method
                )
                continue
            if step.op is ChainOp.COPY:
                lanes[step.dst] = lanes[step.slot].copy()
                continue
            if step.op in _NP_UNARY:
                lanes[step.dst] = emu.rf18(_NP_UNARY[step.op](lanes[step.dst]))
                continue
            if step.source is OperandSource.LANE:
                operand = lanes[step.slot]
            elif step.source is OperandSource.ROW:
                # (M, PWORD) -> (M, 1, PWORD): constant across output-channel blocks.
                operand = emu.rf18(self.row_params[:, step.slot][:, None, :].astype(np.float32))
            else:
                # (N_BLOCKS, PWORD) -> (1, N_BLOCKS, PWORD): constant down the rows.
                operand = emu.rf18(self.chain_params[step.slot :: width][None].astype(np.float32))
            lanes[step.dst] = emu.rf18(_NP_BINARY[step.op](lanes[step.dst], operand))

        value = lanes[0]
        if output_buffer.dtype == np.int8:
            np.copyto(output_buffer, emu.round_clip_cast(value.astype(np.float32)))
        else:
            np.copyto(output_buffer, value.astype(output_buffer.dtype))


matmul_dpu_chain = register_op(
    MatMulDPUChain,
    "llm.matmul_dpu_chain",
    generation=[HardwareGeneration.OMEGA, HardwareGeneration.EUROPA],
    atomic=True,
)
