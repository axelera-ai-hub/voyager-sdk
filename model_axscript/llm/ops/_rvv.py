#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Shared plumbing for the Europa RVV C kernels."""

import itertools
import re
from pathlib import Path

import numpy as np

_HERE = Path(__file__).parent
_UIDS = itertools.count()


def unique_id() -> int:
    """A process-wide unique number, for the DMA/wait ids of one emitted op."""
    return next(_UIDS)


def core_ids(cores) -> tuple[int, ...]:
    """``cores`` (a count, ids or None) as core ids; () when it is at most one core."""
    if cores is None:
        return ()
    try:
        ids = tuple(int(c) for c in cores)
    except TypeError:
        ids = tuple(range(int(cores)))
    return ids if len(ids) > 1 else ()


def shape_of(buf) -> tuple[int, ...]:
    return tuple(int(s) for s in buf.shape)


def f32_bits(x: float) -> int:
    """``x`` as the uint32 bits of a float32, for a UINT64 kernel argument."""
    return int(np.float32(x).view(np.uint32))


def bf16_bits(w: np.ndarray) -> np.ndarray:
    """fp32 weights that came from bf16 -> their exact bf16 bit patterns (uint16)."""
    u = np.ascontiguousarray(np.asarray(w, np.float32)).view(np.uint32)
    if np.any(u & 0xFFFF):
        # Not bf16-representable: round to nearest even rather than truncate.
        u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return (u >> 16).astype(np.uint16)


def rvv_intrinsic(name: str, source: str, tensors, scalars=(), shared=()) -> None:
    """Register kernel ``name`` of ``source``.c: DLTENSOR ``tensors``, then UINT64 ``scalars``."""
    from axelera.compiler.alto.axol import intrinsic_registry
    from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgument
    from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgumentType as T

    intrinsic_registry.set(
        name=name,
        arguments=[FunctionArgument(name=n, type=T.DLTENSOR) for n in tensors]
        + [FunctionArgument(name=n, type=T.UINT64) for n in scalars],
        implementation=kernel_source(source, *shared),
    )


_ENTRY = re.compile(r"^static int\s+(rvv_\w+)\(cfunc_ctx_t\s*\*\s*ctx\)\s*\{$", re.M)


def kernel_source(name: str, *shared: str) -> str:
    """C for one RVV kernel, prefixed with the shared fp32 math prelude and any ``shared``
    sources it names (``_had_quant_common`` and the like).

    Every kernel's source is concatenated into one translation unit per model, so all of
    these are include-guarded and safe to prepend to each kernel that needs them.

    The kernel's entry point is renamed and re-exposed behind a wrapper that invalidates
    the D-cache first. Operands arrive by DMA, which writes L1 without telling the AI
    core's cache, so a kernel that reads one without invalidating can be served lines the
    DMA has since overwritten -- and it fails only below ~128 KiB, where the buffer does
    not evict itself, which is exactly the size a new kernel gets tested at. Doing it here
    rather than in each kernel is the point: there is nothing for an author to remember,
    and the sweep is flat-cost (see ax_dcache_evict_all), so it does not scale with the
    operand the way a per-buffer walk does.
    """
    parts = [(_HERE / f"{n}.c").read_text() for n in ("_rvv_prelude", *shared)]
    body = (_HERE / f"{name}.c").read_text()
    entries = _ENTRY.findall(body)
    if len(entries) != 1:
        raise ValueError(
            f"{name}.c must define exactly one `static int rvv_<name>(cfunc_ctx_t* ctx) {{` "
            f"entry point so the cache guard can wrap it; found {entries}"
        )
    fn = entries[0]
    body = _ENTRY.sub(f"static int {fn}_body(cfunc_ctx_t* ctx) {{", body)
    parts.append(body)
    parts.append(
        f"static int {fn}(cfunc_ctx_t* ctx) {{\n"
        f"    ax_dcache_evict_all();\n"
        f"    return {fn}_body(ctx);\n"
        f"}}\n"
    )
    return "\n".join(parts)


def shard_bands(cores, total, core, emit) -> None:
    """Call ``emit(lo, hi, core)`` once per participating core over ``total`` items.

    The shape every parallel op here has: a leading axis whose entries are independent
    (rows for the elementwise and norm kernels, heads for the recurrence, batch entries
    for the IMC matmul), cut into one contiguous band per core. Each band is emitted
    inside its own ``A.AICore`` and bracketed by the barriers that order the shared
    L1/DDR traffic; nothing is exchanged between bands, so those barriers are all the
    synchronisation there is.

    ``cores`` of None or 1, or a ``total`` of 1, yields a single whole-range band on
    ``core`` and adds no barriers at all, so an unsharded build is unchanged.
    """
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.axol.core.matmul._common import shards

    # More cores than items would hand somebody an empty band, which `shards` drops --
    # but device profiling hard-fails on an allocated core that traced nothing, so cap.
    ids = core_ids(cores)[:total]
    if len(ids) <= 1:
        emit(0, total, core)
        return

    partitions = list(shards(total, ids))
    participants = [c for c, _, _ in partitions]
    for band_core, lo, hi in partitions:
        with A.AICore(core=band_core):
            A.barrier(*participants)
            emit(lo, hi, band_core)
            A.barrier(*participants)


def unpacked_shape(packed_shape: tuple[int, ...]) -> tuple[int, ...]:
    """Packed buffer shape ``(..., d_last)`` -> scalar ``(..., d_last * PWORD)``."""
    from axelera.compiler.alto.compiler.device import PWORD

    return (*packed_shape[:-1], packed_shape[-1] * PWORD)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-free sigmoid, mirroring ax_vsigmoid_f32m8 in _rvv_prelude.c.

    The naive 1/(1+exp(-x)) overflows for very negative x; the kernel keeps the
    exponential bounded by 1 and selects by sign, so emulation must too or it stops
    modelling the code it is meant to check.
    """
    z = np.exp(-np.abs(x))
    return np.where(x < 0, z / (1.0 + z), 1.0 / (1.0 + z))


def to_scalar(array: np.ndarray) -> np.ndarray:
    """Packed array ``(..., blocks, PWORD)`` -> scalar view ``(..., blocks * PWORD)``.

    Used in emulation, where the lane axis is materialized as a trailing dim.
    """
    return array.reshape((*array.shape[:-2], array.shape[-2] * array.shape[-1]))
