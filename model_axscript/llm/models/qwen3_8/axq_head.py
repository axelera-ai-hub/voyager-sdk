# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""AxQ8 device lm_head: final RMSNorm + int8 rows, then the vocab projection N-sharded."""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

import numpy as np

from ..multicore_layer import PWORD

#: The sampler graph chained onto the head: each row's TOPK largest logits and their ids
#: (ops.axq_topk on the device).
TOPK_KIND, TOPK = "topk", PWORD
#: The MTP drafts over the first 64k token ids, which cover most of a reply: its head
#: streams a quarter of the rows.
DRAFT_VOCAB = 65536


def draft_config(config):
    """``config`` with the vocabulary the MTP's head drafts over."""
    import dataclasses

    return dataclasses.replace(config, vocab_size=min(config.vocab_size, DRAFT_VOCAB))


def _head_chain(scale):
    """(chain, params) of the head's matmul: per-channel ``scale``, then the per-row one."""
    from ...ops.matmul_dpu_chain import compile_matmul_chain, mul, mul_per_row

    chain, params, _, _ = compile_matmul_chain(
        [mul(scale, dst=0), mul_per_row(1.0, dst=0)], output_channels=int(scale.size), rows=1
    )
    return chain, params.reshape(-1, PWORD)


def head_body(config, rows: int = 1, cores: int = 8):
    """``(x, norm_w, w, w1, p) -> (rows, vocab/64) logits``: the head over ``rows`` rows."""
    from axelera.compiler.alto import axol
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.compiler.config import HardwareGeneration

    from ...ops._rvv import shard_bands
    from ...ops.axq_mlp import ddr1_split, project_pipelined, uniform_tiles
    from ...ops.rms_norm_had_quant_i8_rvv import rms_norm_had_quant_i8_rvv

    EUROPA = HardwareGeneration.EUROPA
    hb, vb = config.hidden_size // PWORD, config.vocab_size // PWORD
    chain = _head_chain(np.zeros(config.vocab_size, np.float32))[0]
    lo = ddr1_split(vb, cores)
    eps = config.rms_norm_eps

    def head(x, norm_w, w, w1, p):
        xq, sx = rms_norm_had_quant_i8_rvv(
            axol.atomic.reshape(x, shape=(rows, hb)), norm_w, eps=eps, generation=EUROPA
        )
        out = A.alloc_buffer((rows, vb), "float32x64", scope=A.DDR)

        def band(b_lo, b_hi, core):
            src, base = (w, 0) if b_hi <= lo else (w1, lo)
            n = b_hi - b_lo
            project_pipelined(
                xq,
                sx,
                src.tile(slice(b_lo - base, b_hi - base), dim=0),
                p.tile(slice(b_lo * chain.width, b_hi * chain.width), dim=0),
                chain,
                1,
                n,
                uniform_tiles(hb, 1, chain.width, n),
                out.tile(slice(b_lo, b_hi), dim=1),
                core=core,
                generation=EUROPA,
            )

        shard_bands(cores, vb, None, band)
        return out

    return head


def make_axq_lm_head_kernel(
    config, ctx_len: int, phase: str, chunk_len=None, cores: int = 8, batch_size: int = 1
):
    """The head over a verify's rows, or a decode's: one row, or a batch's ``batch_size`` rows
    (one per sequence, ``head_hidden`` then (batch, 1, H/64))."""
    from axelera.compiler.alto import script as A

    from ...ops.axq_mlp import ddr1_split

    rows = int(chunk_len) if phase == "verify" else batch_size
    lead, seq = (batch_size, 1) if batch_size > 1 else (1, rows)
    hidden, hb = config.hidden_size, config.hidden_size // PWORD
    vb = config.vocab_size // PWORD
    pn = int(_head_chain(np.zeros(config.vocab_size, np.float32))[1].shape[0])
    lo = ddr1_split(vb, cores)
    head = head_body(config, rows, cores)

    @A.ir_module
    class AxQLMHead:
        @A.prim_func
        def main(
            head_hidden: A.Buffer((lead, seq, hb), "float32x64", scope=A.DDR),
            final_norm_w: A.Buffer((1, hb), "float32x64", scope=A.DDR),
            lm_head_w: A.Buffer((lo, hidden), "int8x64", scope=A.DDR),
            lm_head_p: A.Buffer((pn,), "float32x64", scope=A.DDR),
            lm_head_w1: A.Buffer((vb - lo, hidden), "int8x64", scope=A.DDR1),
        ):  # noqa: F821
            A.output(head(head_hidden, final_norm_w, lm_head_w, lm_head_w1, lm_head_p))

    return AxQLMHead


def make_axq_topk_kernel(
    config, ctx_len: int, phase: str, chunk_len=None, cores: int = 8, batch_size: int = 1
):
    """The head's logits -> each row's TOPK largest and their token ids (ops/axq_topk.py); a
    batched decode's rows are its ``batch_size`` sequences."""
    from axelera.compiler.alto import script as A

    from ...ops.axq_topk import vocab_topk

    rows = int(chunk_len) if phase == "verify" else batch_size
    vb = (draft_config(config) if phase == "mtp" else config).vocab_size // PWORD

    @A.ir_module
    class AxQTopK:
        @A.prim_func
        def main(logits: A.Buffer((rows, vb), "float32x64", scope=A.DDR)):  # noqa: F821
            A.output(vocab_topk(logits, cores))

    return AxQTopK


def split_topk(out, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """A top-k graph's output -> (values [rows, TOPK], ids [rows, TOPK])."""
    out = np.asarray(out, np.float32).reshape(rows, 2, TOPK)
    return out[:, 0], out[:, 1].view(np.int32)


def axq_lm_head_buffers(bundle, spec, layer=0):
    from ...ops.axq_mlp import device_layout
    from .axq_full_attention_impl import axq_encoded

    q, _, s = device_layout(axq_encoded(bundle.linear["lm_head"]))
    _, params = _head_chain(s)
    lo = int(spec["lm_head_w"][0][0]) if "lm_head_w" in spec else q.shape[0]
    nw = np.asarray(bundle.host_tensors["final_norm_weight"], np.float32)
    out = {
        "final_norm_w": np.ascontiguousarray(nw.reshape(1, -1, PWORD)),
        "lm_head_w": q[:lo],
        "lm_head_w1": q[lo:],
        "lm_head_p": np.ascontiguousarray(params),
    }
    return {k: v for k, v in out.items() if k in spec}
