# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations


def rows_view(x, rows: int, c_pw: int):
    """View a (batch, seq, c_pw) activation as (1, batch*seq, c_pw) -- the token-parallel
    ("rows") layout the norms + matmuls consume, with the batch folded into M.

    A free reshape, and a no-op when ``x`` already has that shape.
    """
    from axelera.compiler.alto import axol

    if tuple(int(s) for s in x.shape) == (1, rows, c_pw):
        return x
    return axol.atomic.reshape(x, shape=(1, rows, c_pw))


def batch_view(x, batch: int, seq_len: int, c_pw: int):
    """The inverse of :func:`rows_view`: view a (1, batch*seq, c_pw) rows activation as
    (batch, seq, c_pw), the shape the layer's batched IO (hidden_states / residual /
    output) is declared with. A no-op when ``x`` already has that shape.
    """
    from axelera.compiler.alto import axol

    if tuple(int(s) for s in x.shape) == (batch, seq_len, c_pw):
        return x
    return axol.atomic.reshape(x, shape=(batch, seq_len, c_pw))


def swap_rows_axes(x):
    """(B, P, Q, D) -> (B, Q, P, D), one batch row at a time when B > 1 and P, Q > 1.

    A transpose of the whole buffer is tiled along its batch axis only, so one tile holds a
    row's whole (P, Q, D) block and its transposed copy at once: in a batched prefill chunk
    (1024 tokens x 16 heads x 2 blocks of fp16) that is 4 MiB each, past the 4 MiB of L1. Each
    row on its own is the (1, P, Q, D) transpose a batch-1 build already tiles along P.
    """
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A

    from ..ops.quantized_matmul_activation import slice_n

    rows, p, q, width = (int(d) for d in x.shape)
    if rows == 1 or p == 1 or q == 1:
        return axol.core.transpose(x, dims=(0, 2, 1, 3))
    out = A.alloc_buffer((rows, q, p, width), str(x.dtype), scope=A.DDR)
    for b in range(rows):
        axol.core.transpose(
            slice_n(x, 0, b, b + 1), dims=(0, 2, 1, 3), output=slice_n(out, 0, b, b + 1)
        )
    return out
