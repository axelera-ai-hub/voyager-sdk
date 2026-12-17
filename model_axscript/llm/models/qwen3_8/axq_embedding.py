# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The device embedding: token ids -> the stack's input rows, gathered from a bf16 DDR table."""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

import numpy as np

from ..multicore_layer import PWORD


def make_axq_embedding_kernel(
    config, ctx_len: int, phase: str, chunk_len=None, cores: int = 8, batch_size: int = 1
):
    from axelera.compiler.alto import script as A

    from ...ops.axq_embed import embed

    rows = 1 if phase == "decode" else int(chunk_len)
    hb, vocab = config.hidden_size // PWORD, config.vocab_size
    if batch_size > 1:
        return _batched_embedding(config, batch_size, cores)

    @A.ir_module
    class AxQEmbedding:
        @A.prim_func
        def main(
            token_ids: A.Buffer((1, -(-rows // PWORD)), "int32x64", scope=A.DDR),  # noqa: F821
            embed_w: A.Buffer((vocab, 2 * hb), "int8x64", scope=A.DDR),  # noqa: F821
        ):
            A.output(embed(embed_w, token_ids, rows, cores))

    return AxQEmbedding


def _batched_embedding(config, batch: int, cores: int):
    """A decode of ``batch`` independent rows: row b's token id (lane 0 of its own PWORD, as
    the host packs a (batch, 1) token array) embedded into row b of the stack's input."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A

    from ...ops.axq_embed import embed

    hb, vocab = config.hidden_size // PWORD, config.vocab_size

    def rows(embed_w, token_ids):
        out = A.alloc_buffer((batch, 1, hb), "float32x64", scope=A.DDR)
        for b in range(batch):
            # A whole buffer per row: the gather's extern reads its ids argument from offset 0.
            ids = A.alloc_buffer((1, 1), "int32x64", scope=A.DDR)
            axol.atomic.copy(token_ids.tile(slice(b, b + 1), dim=0), output=ids)
            axol.atomic.copy(
                embed(embed_w, ids, 1, cores), output=out.tile(slice(b, b + 1), dim=0)
            )
        return out

    @A.ir_module
    class AxQEmbeddingRows:
        @A.prim_func
        def main(
            token_ids: A.Buffer((batch, 1), "int32x64", scope=A.DDR),  # noqa: F821
            embed_w: A.Buffer((vocab, 2 * hb), "int8x64", scope=A.DDR),  # noqa: F821
        ):
            A.output(rows(embed_w, token_ids))

    return AxQEmbeddingRows


def axq_embedding_buffers(bundle, spec, layer=0):
    from ...ops.axq_embed import pack_embedding

    w = bundle.host_tensors["embed_weight"]
    w = w.detach().float().cpu().numpy() if hasattr(w, "detach") else np.asarray(w, np.float32)
    return {"embed_w": pack_embedding(w)}
