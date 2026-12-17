# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Per-core row bands for the per-token work of a prefill layer kernel.

Norms reduce over the hidden axis of one token, and casts, quantizes, residual adds and
elementwise gates touch one token at a time, so the token (row) axis of a prefill
activation splits into one contiguous band per core with nothing exchanged between
bands. A chain of such ops runs inside ONE pair of barriers: each core carries its own
band from the first op to the last, so no core reads another's output in between. A
matmul whose input is banded this way runs M-sharded inside the same region: every core
reads the whole weight and writes its own output rows.

The cost of a band is its two barriers over the cores that get one, so the win is the
work a chain would otherwise run on core 0 while the other cores wait.

A buffer written and read only inside core regions is pinned so the memory analyzer sees
its whole live range: one PWORD is written at root scope when it is allocated and read
again at root scope after its last consumer (:meth:`RowBands.release`), as the Qwen3
prefill glue does. The same holds for a buffer the bands read that earlier core regions
wrote: a matmul group's outputs need ``parallel_matmul_group(..., pin_outputs=True)``, or the
memory analyzer shares their L2 with the group's staged weights.
"""

from __future__ import annotations

import math
from typing import Callable


class RowBands:
    """``rows`` split into one contiguous band per core of ``cores`` (a count or ids).

    Inactive (``bool(bands)`` is False) for one core or a row count the cores do not
    divide, so a caller keeps its one-core program by testing it.
    """

    def __init__(self, cores, rows: int):
        from ..ops._rvv import core_ids

        ids = core_ids(cores)
        self.ids: tuple[int, ...] = ids if ids and rows % len(ids) == 0 else ()
        self.rows = rows
        self._pinned: dict = {}
        self._scratch: dict = {}

    def __bool__(self) -> bool:
        return bool(self.ids)

    def bands(self) -> list[tuple[int, int, int]]:
        """(core, lo, hi) per band."""
        band = self.rows // len(self.ids)
        return [(core, i * band, (i + 1) * band) for i, core in enumerate(self.ids)]

    def tile_rows(self, tile: int | None) -> int:
        """Rows per call of a :meth:`run` body: at most ``tile``, and a divisor of the band
        (``gcd(tile, band)``, which is ``tile`` for a power-of-two tile and band)."""
        band = self.rows // len(self.ids)
        return math.gcd(tile, band) if tile else band

    def run(
        self,
        body: Callable[[int, int, int], None],
        tile: int | None = None,
        prologue: Callable[[int], None] | None = None,
    ) -> None:
        """``body(lo, hi, core)`` on every band, in that core's region, between one barrier pair.

        ``tile`` rows (dividing the band) calls ``body`` once per tile of the band, in order,
        inside the same region: each call's intermediates are a tile, not a band, so the
        four bands' working sets fit on chip together. ``prologue(core)`` runs once per
        region before the first tile (to stage a weight the tiles share, say).
        """
        from axelera.compiler.alto import script as A

        step = self.tile_rows(tile)
        for core, lo, hi in self.bands():
            if (hi - lo) % step:
                raise ValueError(f"a {step}-row tile does not divide the {hi - lo}-row band")
            with A.AICore(core=core):
                A.barrier(*self.ids)
                if prologue is not None:
                    prologue(core)
                for t in range(lo, hi, step):
                    body(t, t + step, core)
                A.barrier(*self.ids)

    def scratch(self, core: int, key: str, shapes, scope):
        """Per-core tile buffers ``shapes`` ((shape, dtype), ...) for ``key``, allocated in
        ``core``'s region on its first tile and reused by every later tile.

        The memory analyzer keeps each allocation inside a region live for the whole
        region, so fresh buffers per tile would all be co-live.
        """
        from axelera.compiler.alto import script as A

        slot = (key, core)
        if slot not in self._scratch:
            self._scratch[slot] = [
                A.alloc_buffer(tuple(shape), dtype, scope=scope) for shape, dtype in shapes
            ]
        return self._scratch[slot]

    @staticmethod
    def l2_buffer(weight):
        """An L2 buffer shaped like ``weight``, allocated at root scope before :meth:`run`."""
        from axelera.compiler.alto import script as A

        return A.alloc_buffer(tuple(int(s) for s in weight.shape), dtype=weight.dtype, scope=A.L2)

    def stage_l2(self, core: int, weight, l2) -> None:
        """Inside a band body: the first core copies ``weight`` into ``l2``, then every band
        waits for it, so the whole weight crosses DDR once instead of once per core."""
        from axelera.compiler.alto import script as A
        from axelera.compiler.alto.axol import atomic

        if core == self.ids[0]:
            atomic.copy(weight, scope=A.L2, output=l2)
        A.barrier(*self.ids)

    def output(self, shape, dtype: str):
        """A pinned DDR buffer for band writes; read it back at root scope with :meth:`release`."""
        from axelera.compiler.alto import axol
        from axelera.compiler.alto import script as A
        from tvm import tir

        out = A.alloc_buffer(tuple(shape), dtype, scope=A.DDR)
        first = tir.BufferSlice(tir.BufferLoad(out, [0] * (len(shape) - 1) + [tir.Ramp(0, 1, 1)]))
        axol.atomic.full((1,), 0, output=first)
        self._pinned[id(out)] = first
        return out

    def keep_alive(self, *bufs) -> None:
        """Read one PWORD of each of ``bufs`` at root scope, here.

        Call it right after the last :meth:`run` whose bands read ``bufs``: the memory
        analyzer does not see reads inside core regions, so without it a buffer made before
        the bands looks dead while they still read it, and its memory is handed to a buffer
        the bands write (seen on Metis as stale rows at the band edges).
        """
        from axelera.compiler.alto import axol
        from axelera.compiler.alto import script as A
        from tvm import tir

        for buf in bufs:
            ndim = len(buf.shape)
            first = tir.BufferSlice(tir.BufferLoad(buf, [0] * (ndim - 1) + [tir.Ramp(0, 1, 1)]))
            axol.atomic.copy(first, scope=A.L1)

    def release(self, *bufs) -> None:
        """End the live range of pinned buffers (no-op for anything else)."""
        from axelera.compiler.alto import axol
        from axelera.compiler.alto import script as A

        for buf in bufs:
            first = self._pinned.pop(id(buf), None)
            if first is not None:
                axol.atomic.copy(first, scope=A.L1)

    @staticmethod
    def rows_of(buf, lo: int, hi: int, axis: int = 1):
        """``buf`` narrowed to rows [lo, hi) on ``axis``, rank kept."""
        from ..ops.quantized_matmul_activation import slice_n

        return slice_n(buf, axis, lo, hi)
