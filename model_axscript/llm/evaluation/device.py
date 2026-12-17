#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Score the real op on silicon, through the same fixture and metric as its torch model.

Everything else in this package measures ``sublayer.AxQ`` -- a torch MODEL of what AxQ
does. The op that ships is a different implementation, and nothing tied the two together:
the suite's numbers described a scheme, not an op. This closes that gap by making the
device a swappable backend, so a disagreement shows up as a number in the same table
rather than as a crash or not at all.

``interpret`` is deliberately not offered. It skips an atomic's ``implementation()`` --
only a device compile parses the traced body -- so it exercises host-side packing and op
composition while validating none of the kernels, which is most of what could be wrong.

WHAT A DEVICE BACKEND HAS TO RESPECT
====================================
* **One compile, many runs.** ``M`` is a trace-time constant, so a compile is pinned to a
  token count; the cache below is keyed on the shapes and chain widths so a sweep over
  variants compiles once and re-runs. Weights are ordinary inputs and are re-transferred
  every call, which costs time and no accuracy.
* **Discard the first run.** It returns the PREVIOUS invocation's outputs.
* **Pin the device.** ``europa-0:16:0`` enumerates but fails on connect, and it sorts
  first, so anything picking "the first Europa" gets the broken board.
* **Serialise.** A fault takes the host down, not just the process.

SUBSAMPLING IS SOUND HERE, AND ONLY HERE
========================================
A compile fixes M, and the eval split is 8192 tokens, so the device scores a subsample.
That is legitimate for an MLP because it is POINTWISE in tokens -- no token sees another
-- so a subsample is an unbiased draw rather than a truncation. It would NOT be sound for
attention. Tokens are taken evenly from every eval window so the bootstrap still resamples
the unit that is actually independent.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

import numpy as np

from ..ops.axq_mlp import axq_mlp, pack_axq_mlp

#: Shapes for the prim_func being traced. TVMScript reads buffer declarations out of the
#: annotations and resolves the names in the enclosing module, so they have to be module
#: globals rather than arguments. Set by ``_build`` immediately before tracing.
_M = _HB = _IB = _HIDDEN = _INTER = _GUW = _DNW = 0

_COMPILED: dict[tuple, str] = {}


def _build(chains):
    from axelera.compiler.alto import script as A
    from axelera.compiler.alto.compiler.config import HardwareGeneration

    gu_chain, down_chain = chains

    @A.ir_module
    class Mod:
        @A.prim_func
        def main(
            xf: A.Buffer((_M, _HB), "float32x64", scope=A.DDR),
            gu: A.Buffer((_HIDDEN, _IB * 2), "int8x64", scope=A.DDR),
            gup: A.Buffer((_IB * _GUW,), "float32x64", scope=A.DDR),
            dn: A.Buffer((_INTER, _HB), "int8x64", scope=A.DDR),
            dnp: A.Buffer((_HB * _DNW,), "float32x64", scope=A.DDR),
        ):
            A.output(
                axq_mlp(
                    gu,
                    gup,
                    dn,
                    dnp,
                    x=xf,
                    gate_up_chain=gu_chain,
                    down_chain=down_chain,
                    generation=HardwareGeneration.EUROPA,
                )
            )

    return Mod


def _compile(m: int, hidden: int, inter: int, packed) -> str:
    """Compile for Europa, once per (shape, chain width). Returns the artifact path."""
    from axelera.compiler.alto.compiler import driver
    from axelera.compiler.alto.compiler.config import AltoConfig, HardwareGeneration, Target
    from axelera.compiler.alto.compiler.device import PWORD

    global _M, _HB, _IB, _HIDDEN, _INTER, _GUW, _DNW
    guw, dnw = packed.gate_up_chain.width, packed.down_chain.width
    key = (m, hidden, inter, guw, dnw)
    if key in _COMPILED:
        return _COMPILED[key]

    _M, _HIDDEN, _INTER, _GUW, _DNW = m, hidden, inter, guw, dnw
    _HB, _IB = hidden // PWORD, inter // PWORD
    mod = _build((packed.gate_up_chain, packed.down_chain))
    path = str(
        driver.compile(
            mod,
            AltoConfig(
                output_dir=tempfile.mkdtemp(prefix="axq_mlp_eval_"),
                generation=HardwareGeneration.EUROPA,
                target=Target.DEVICE,
                num_cores=1,
                enable_llm_support=True,
                assign_unique_input_pools=True,
                unpack_axm_archive=True,
                clean_output_dir=True,
                enable_buffer_promotion=False,
                emit_alto_config=True,
                emit_atex_artifacts=True,
            ),
        )
    )
    _COMPILED[key] = path
    return path


@dataclasses.dataclass(frozen=True)
class AxQ8MLP:
    """The shipped ``axq_mlp``, compiled and run on Europa.

    A BLOCK-level scheme: the op computes gate/up, the SwiGLU and down as one thing, so it
    cannot be decomposed into the per-site schemes ``score_block`` composes. It implements
    ``fit_block`` instead, which ``score_block`` prefers when present."""

    #: Tokens to score, spread evenly over the eval windows. A compile is pinned to this.
    tokens: int = 512
    #: ``(artifact_path, inputs) -> outputs``, called twice per run because the first
    #: invocation returns the PREVIOUS one's outputs. Injected rather than resolved here:
    #: the framework's own ``_shared.runtime.RuntimeModel`` takes a device pin and is the
    #: intended production runner, but it binds NAMED graphs (an LLM's prefill/decode) and
    #: wiring a single-op artifact through it is a separate piece of work.
    runner: object = None

    @property
    def name(self) -> str:
        return f"AxQ8_H device({self.tokens}tok)"

    def subsample(self, n_windows: int, total: int) -> np.ndarray:
        """Indices taken evenly from every window, so the bootstrap still resamples
        windows rather than an arbitrary prefix of the token stream."""
        per = self.tokens // n_windows
        win = total // n_windows
        return np.concatenate([w * win + np.arange(per) for w in range(n_windows)])

    def fit_block(self, fx, layer: int, weights: dict):
        from axelera.compiler.alto.compiler.device import PWORD

        w = [
            np.ascontiguousarray(weights[n], np.float32)
            for n in ("gate_proj", "up_proj", "down_proj")
        ]
        hidden, inter = w[0].shape[1], w[0].shape[0]
        packed = pack_axq_mlp(*w)
        path = Path(_compile(self.tokens, hidden, inter, packed))

        if self.runner is None:
            raise ValueError("AxQ8MLP needs a runner: (artifact_path, inputs) -> outputs")

        def run(x):
            xn = np.ascontiguousarray(x.detach().cpu().numpy(), np.float32)
            args = [xn.reshape(self.tokens, hidden // PWORD, PWORD)] + packed.buffers
            self.runner(path, args)  # first run returns stale outputs
            outs = self.runner(path, args)
            return np.asarray(outs[0]).reshape(self.tokens, hidden)

        return run
