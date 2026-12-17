# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Keep a device function call's buffer arguments live through the call.

An op that lowers to ``A.Invoke`` + ``A.call_extern`` (the KV-cache writers, the conv window
copy, the MoE pool rebase) reads its buffer arguments inside a runtime function. When such an
argument is written inside core regions, the memory planner can end its live range before the
call: it anchors each core's last access to an earlier event, which may be one the compiler
moves to the start of the program. A buffer allocated in between can then get the same memory,
and on Metis the function reads the wrong data (``update_kv_cache`` wrote the K cache from V's
bytes) while the interpreter is right.

:func:`keep_live_after_call` reads one PWORD of each argument at the caller's scope right after
the call, which ends the live range there. It costs one small copy per buffer.
"""

from __future__ import annotations


def keep_live_after_call(*bufs) -> None:
    """One read of the first PWORD of each buffer, at the current scope, here."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from tvm import tir

    for b in bufs:
        buf = getattr(b, "buffer", b)
        if buf is None:
            continue
        first = [0] * (len(buf.shape) - 1) + [tir.Ramp(0, 1, 1)]
        axol.atomic.copy(tir.BufferSlice(tir.BufferLoad(buf, first)), scope=A.L1)


def update_kv_cache(k_update, v_update, k_full, v_full, seq_pos, **kwargs):
    """``axol.core.update_kv_cache`` with its update buffers kept live through the call."""
    from axelera.compiler.alto import axol

    out = axol.core.update_kv_cache(k_update, v_update, k_full, v_full, seq_pos, **kwargs)
    keep_live_after_call(k_update, v_update)
    return out
