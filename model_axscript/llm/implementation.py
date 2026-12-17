# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Implementation interface + registry: how to run a model on Metis.

An Implementation reads a quantized_model.QuantizedModel, produces
a runnable artifact, and drives it (prefill + decode), decoupled from the
architecture (see models.architecture).

DecoderLayerImplementation is a reusable base for the common decoder-LLM
shape (decode layer on a device graph called once per layer; embedding + lm_head on
the host). A concrete implementation supplies only its
kernels.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field, replace
import importlib.util
import inspect
import json
import logging
import math
import os
from pathlib import Path
import threading
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Generator, Mapping, NamedTuple, Sequence

import numpy as np
import numpy.typing as npt

# Stdlib only, by that module's own design, so it costs the run path nothing and stays at
# module scope while the build-side imports below do not.
from ..shared.artifact_contract import (
    bucket_graph_name,
    prefill_slot_graph_name,
    write_artifact_metadata,
)
from .graph_descriptor import (
    KindContract,
    OneCallGraph,
    author_graph_model,
    compile_alto_artifact,
    kernel_tag,
    kind_symbol,
    per_layer_spec,
    rows_phase,
    split_rows_phase,
    width_graph_name,
)
from .shared.config import prefill_rung_widths

# The per-call host inputs and the batch layout they are built from live in host_inputs
# (numpy only). Re-exported here, because this module is where every kernel and test used
# to import them from, and the run-path import boundary is the same either way.
from .host_inputs import (  # noqa: F401  (re-exports)
    BatchLayout,
    is_process_host_params,
    make_batched_causal_mask,
    make_causal_mask,
    make_mask_query_positions,
    make_rope_cos_sin,
    make_seq_pos,
    make_state_scale,
    make_token_ids,
    make_token_mask,
    make_valid_len,
)

_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from axelera.compiler.alto.compiler.config import SyncMode
    from transformers import PreTrainedTokenizerBase

    from .generate import GenerationConfig, RuntimeModel

    # Build-side only. `quantized_model` imports torch at module scope, and the run path
    # must import without it, so the annotation must not become a real import.
    from .quantized_model import QuantizedModel


_PHASE_KEY_FILE = "phase_key.json"


class _HostInputCache:
    """The RoPE tables and masks `DecoderLayerImplementation._reused_host_inputs` keeps: one
    LRU for the process under one byte budget, whatever the implementations and artifacts.

    Keyed on (id(implementation), id(host_params), key). An entry holds its implementation
    and host params, so neither id can be reused for another object while it lives; both are
    objects the process keeps anyway (see `_reused_host_inputs`), so the cache keeps nothing
    alive. An entry's bytes are its arrays' (an aliased array once) plus the position and
    slot bytes its key holds (`_key_nbytes`). The lock covers the dict operations only, never
    a build.
    """

    def __init__(self, budget: int):
        self.budget = budget
        self.entries: OrderedDict = OrderedDict()  # key -> (impl, host_params, arrays, nbytes)
        self.nbytes = 0
        self._lock = threading.Lock()

    def get(self, key) -> tuple[dict, int] | None:
        """(arrays, nbytes) kept under `key`, now the last to be evicted; None: not kept."""
        with self._lock:
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)
        return None if entry is None else entry[2:]

    def put(self, key, impl, host_params, arrays: dict, nbytes: int, found=()) -> None:
        """Keep `arrays` under `key`, evicting the least recently used. `found`: keys the
        same call found, moved behind every other entry first, so that a put from another
        thread since the call's lookup cannot leave one of them first in line."""
        with self._lock:
            if nbytes == 0 or key in self.entries:  # an empty set would never be evicted
                return
            for other in found:
                if other in self.entries:
                    self.entries.move_to_end(other)
            self.entries[key] = (impl, host_params, arrays, nbytes)
            self.nbytes += nbytes
            while self.nbytes > self.budget:
                self.nbytes -= self.entries.popitem(last=False)[1][3]


def _key_nbytes(key) -> int:
    """The bytes a cache key holds in its position and slot arrays (`_host_input_keys`)."""
    if isinstance(key, bytes):
        return len(key)
    return sum(_key_nbytes(part) for part in key) if isinstance(key, tuple) else 0


#: Holds one call's mask and RoPE sets at every width of the shipped batch-1 and batch-4 builds
#: (the largest pair, LFM3 at 1024 rows of a 4096 context, is 9 MiB at batch 1, 36 MiB at
#: batch 4). Not every chunk of a long prompt: one whose chunks' sets exceed the budget
#: together (LFM3 at batch 4 past 3072 tokens of a 4096 context, 4 x 36 = 144 MiB) evicts each
#: chunk's mask before the next prompt reaches it, so only its RoPE tables hit. A larger
#: AXSCRIPT_HOST_INPUT_CACHE_BYTES restores the reuse.
_DEFAULT_HOST_INPUT_CACHE_BYTES = 128 << 20


def _host_input_cache_budget() -> int:
    """The kept RoPE tables' and masks' byte budget, read once, when this module is imported:
    AXSCRIPT_HOST_INPUT_CACHE_BYTES when set (0 keeps nothing), else the default. A value that
    is not a whole number of bytes, or is negative, warns and keeps the default: every LLM
    path imports this module, so a bad value must not stop it."""
    value = os.environ.get("AXSCRIPT_HOST_INPUT_CACHE_BYTES", "").strip()
    if not value:
        return _DEFAULT_HOST_INPUT_CACHE_BYTES
    try:
        budget = int(value)
    except ValueError:
        budget = -1
    if budget < 0:
        _logger.warning(
            "AXSCRIPT_HOST_INPUT_CACHE_BYTES=%r is not a byte count >= 0; using the default "
            "%d bytes",
            value,
            _DEFAULT_HOST_INPUT_CACHE_BYTES,
        )
        return _DEFAULT_HOST_INPUT_CACHE_BYTES
    return budget


_HOST_INPUT_CACHE = _HostInputCache(_host_input_cache_budget())


def phase_key(mod, alto_config, symbol: str, build_kwargs: Mapping[str, Any]) -> dict:
    """What a compiled phase may be reused on (LLM_REUSE_PHASES): the kernel's parameter
    list (names, shapes, dtypes), the build arguments, the compile config and the compiler
    release.

    Not the traced program itself: its text is not stable from one trace to the next (the
    order of hoisted constants and of op keyword arguments varies). So a change that keeps
    every parameter's shape and dtype (a kernel body, a weight packing, an op's lowering) still
    reuses the stale phase. LLM_REUSE_PHASES is a developer convenience for rebuilding with
    unchanged kernels; build without it after a kernel edit and for any measured or shipped
    artifact.
    """
    import importlib.metadata

    main = mod["main"]
    params = [
        [main.buffer_map[p].name, [int(d) for d in main.buffer_map[p].shape]]
        + [str(main.buffer_map[p].dtype)]
        for p in main.params
    ]
    return {
        "params": params,
        "symbol": symbol,
        "build": {k: str(v) for k, v in sorted(build_kwargs.items())},
        "alto_config": json.loads(alto_config.model_dump_json(exclude={"output_dir"})),
        "compiler": importlib.metadata.version("axelera-compiler"),
    }


def _reusable_phase(layer_dir: Path, artifact_name: str, key: dict) -> tuple[Path, Path] | None:
    """(model.json, artifact) of a compiled phase in ``layer_dir`` whose recorded key is
    ``key``; None when there is none (a phase compiled without a key is not trusted)."""
    key_file = layer_dir / _PHASE_KEY_FILE
    if not key_file.exists() or json.loads(key_file.read_text()) != key:
        return None
    model_jsons = sorted(layer_dir.rglob("model.json"))
    artifacts = sorted(layer_dir.rglob(artifact_name))
    return (model_jsons[0], artifacts[0]) if model_jsons and artifacts else None


@dataclass(frozen=True)
class LayerKernel:
    """One decoder-layer kind (e.g. "full_attn" vs "deltanet"): how to build it,
    pack its per-layer constants, what host inputs it consumes, and what
    persistent state it owns. The actual compiled graph is the (phase x kind)
    cross product. A uniform stack is the degenerate single-kind case.

    name is the kind name (also the descriptor kernel-symbol stem);
    build(model_config, ctx_len, phase) -> IRModule produces the alto-script
    module; layer_buffers(bundle, buffer_spec, layer) -> {name: tensor} produces
    that layer's input buffers from the quantized model; phases are the runtime
    graphs to emit (each called once per layer of this kind, sharing the
    weights/state).
    """

    name: str
    build: Callable
    layer_buffers: Callable
    phases: tuple[str, ...] = ("decode",)
    #: Logical host inputs THIS kind's graph consumes each step (a full-attention
    #: layer needs rope + mask + seq_pos; a deltanet layer needs none). A subset of
    #: the implementation's shared_inputs; drives the descriptor's IO classification.
    shared_inputs: frozenset = field(default_factory=frozenset)
    #: This kind's persistent per-layer buffers (a KV cache, or a deltanet
    #: recurrent/conv state) -- codegen-allocated, one instance per layer.
    state: frozenset = field(default_factory=frozenset)
    #: State arguments that view another state buffer from its start: a verify's slot
    #: tables hold the decode state as their slot 0.
    state_views: dict = field(default_factory=dict)
    #: Run the PromoteBuffers pass (promote workspace buffers to L2) for this kind.
    enable_buffer_promotion: bool = False
    #: Run the DatapathFusion pass for this kind. Off by default (as in AltoConfig): a
    #: kind opts in only once fusion is verified on its op chain. A kind whose kernel
    #: hand-builds its datapaths in a specific order (e.g. the deltanet mixer's IMC /
    #: IFD datapaths) must keep it off -- fusion reorders/merges them into device code
    #: that diverges from the interpreter (verified: fused deltanet output is garbage).
    enable_datapath_fusion: bool = False
    #: Logical host inputs supplied PER LAYER instead of once per step: bound to
    #: "<logical>_L<position>", so one kind can appear at several spine positions each
    #: reading its own buffer (Qwen3-VL's DeepStack adds). NOT part of shared_inputs --
    #: the runtime must produce the suffixed names (see KindContract.per_layer_inputs).
    per_layer_inputs: frozenset = field(default_factory=frozenset)
    #: Sync-injection mode for this kind, or None to keep the compiler default
    #: (SyncMode.HARDWARE). SyncMode.SOFTWARE mediates the cross-unit syncs through
    #: the AICore CPU instead of hardware token lines, which skips the ATEX
    #: InjectHWTokens pass -- needed by a kernel that pass gets wrong (see the
    #: qwen3.5 deltanet kernels, which are numerically wrong above cores=4 under
    #: HARDWARE and bit-exact under SOFTWARE, at no measured cost).
    auto_sync_mode: SyncMode | None = None
    #: A pool per output, which a kernel with more than one needs (the MTP's logits and row).
    unique_output_pools: bool = False
    #: Host tensor a shared input binds to when it is not the logical's own name (see
    #: KindContract.input_aliases): lets two kinds run one kernel against different host
    #: tables. The implementation's shared_inputs holds the aliased names.
    input_aliases: dict = field(default_factory=dict)

    def host_inputs(self) -> frozenset:
        """The host tensor names this kind's shared inputs bind to, aliases applied."""
        return frozenset(self.input_aliases.get(n, n) for n in self.shared_inputs)


@dataclass(frozen=True)
class HostKernel:
    """A kernel executed on the host.

    Its behaviour is a method on the implementation (e.g.
    DecoderLayerImplementation.embed_tokens); this record declares the
    stage's name and the host-param keys it reads (params) for the manifest.
    """

    name: str
    params: tuple[str, ...] = field(default_factory=tuple)


Kernel = LayerKernel | HostKernel


class CodegenJob(NamedTuple):
    """One device-codegen unit: the kernel ``kind`` compiled for ``phase`` (one .atex)."""

    kind: str
    phase: str
    # The attention span this unit attends over: one of `config.context_buckets` for a
    # layer kind's prefill/decode, and always `config.context_len` otherwise, so each of the
    # following compiles once regardless of how many buckets the layer stack carries:
    # - an MTP rows phase (verify_r4, commit_r5; see `rows_phase` -- speculative-decoding
    #   rows, not batch rows): it does read the KV cache, but speculative decoding is not
    #   bucketed, so it is compiled at the full span only (see `_kv_spans`);
    # - the MTP drafter and tails: they read the stack's hidden-state output, not the KV
    #   cache, so their graphs do not depend on the span.
    # The front is the exception: it feeds the stack's input, so its prefill is compiled once
    # per distinct prefill chunk width, named after the widest bucket of that width (see
    # `_chain_spans`).
    kv_span: int


class Implementation(ABC):
    """The per-model Step-2 contract: a QuantizedModel -> a runnable artifact."""

    #: registry key.
    name: str
    #: the architecture (registry key) this implementation realises.
    architecture: str
    # Off unless every layer kernel takes a batch_size; recurrent mixers carry per-row state
    # (LFM2's conv window batches, see lfm2-metis-opt; Qwen3.8's DeltaNet stack batches its
    # decode, the Qwen3.5 one does not).
    supports_batching: bool = False
    #: Whether a batched build may prefill its rows together (a uniform build). Off for an
    #: implementation that prefills one row at a time: its batch is a split build (prefill 1,
    #: decode N), and `batch_refusal` names that before calibration.
    batched_prefill: bool = True
    #: The most query rows one prefill call can carry, or None for no stated limit. A uniform
    #: batched build (every graph at batch B) prefills B * chunk_len rows per call, so
    #: `fit_prefill_chunk` narrows its chunk to keep within it (Domyn Edge: its AxQ MLP stages
    #: every row in L1, which holds 128).
    max_prefill_rows: int | None = None

    def export_quantized_model(self, config) -> QuantizedModel | None:
        """This implementation's own quantizer; None calibrates with the generic export."""
        return None

    @abstractmethod
    def compile(self, bundle: QuantizedModel, config) -> Path:
        """Produce the runnable artifact directory from bundle."""

    @abstractmethod
    def generate_batch(
        self,
        runtime: "RuntimeModel",
        tokenizer: "PreTrainedTokenizerBase",
        prompts: Sequence[str | Sequence[int]],
        config: "GenerationConfig",
        *,
        host_params: dict,
        timing=None,
    ) -> Generator[list[str], None, None]:
        """Drive the compiled artifact, yielding decoded text as tokens arrive.

        runtime is a loaded generate.RuntimeModel; host_params is the loaded
        host_params.npz. timing is an optional `shared.run_stats.RunStats` sink for the
        prefill cost; None times nothing.

        Yields one list of cumulative texts per lockstep decode step, one entry per prompt.
        """


class DecoderLayerImplementation(Implementation):
    """Reusable base for 'N x decode-layer (device) + host embedding/lm_head'.

    Subclasses supply kernels; compile compiles + authors the
    artifact, generate drives it through prefill + decode. The runtime hooks
    (embed_tokens, compute_logits, the batched input hooks) default to
    the LLaMA/Qwen-style convention.
    """

    @abstractmethod
    def layer_kernels(self, model_config) -> dict[str, "LayerKernel"]:
        """The layer kinds this implementation realises, keyed by kind name."""

    @abstractmethod
    def layer_kinds(self, model_config) -> list[str]:
        """The kind of each of the num_layers layers (length == num_layers).

        Uniform stacks repeat a single kind; hybrids read the architecture's
        model_config (e.g. config.layer_type(i)) to vary the kind per index.
        """

    def host_kernels(self) -> list[HostKernel]:
        """The host-side kernels (embedding / lm_head). Default: none."""
        return []

    def bundle_layers(self, kinds: list[str]) -> list[int | None]:
        """Which decoder layer each graph position binds its constants from.

        Default: position i IS decoder layer i. An implementation that splices auxiliary
        kernels into the activation spine (Qwen3-VL's DeepStack adds, which sit between
        decoder layers) returns None at those positions: they own no per-layer constants
        and do not consume a decoder layer, so the ones after them keep counting from
        where the trunk left off.
        """
        return list(range(len(kinds)))

    def has_device_head(self, runtime) -> bool:
        """Whether the LOADED ARTIFACT carries the device lm_head graph.

        The artifact decides, not the config: a build without the head graph falls back to
        the host gemv, so the two can never disagree about what was compiled. A caller may
        still force the host gemv for one run by setting ``force_host_head`` on the runtime;
        the artifact keeps its head graph, this run just never dispatches it. The host path
        needs only what host_params already carries (lm_head_weight, final_norm_weight,
        rms_eps), so no rebuild is involved -- which is what makes it usable to halve the
        dispatches per token when bisecting a device fault.
        """
        if getattr(runtime, "force_host_head", False):
            return False
        if not self.provides_device_head:
            return False
        from .models.lm_head_kernel import LM_HEAD_KIND

        return LM_HEAD_KIND in getattr(runtime, "graph_names", ())

    @staticmethod
    def _vocab(host_params) -> int | None:
        """The embedding's vocabulary, which a padded device head is cut back to."""
        return len(host_params["embed_weight"]) if "embed_weight" in host_params else None

    def _device_head_logits(self, rows: np.ndarray, runtime, host_params) -> np.ndarray:
        """Run the device head over every position of ``rows`` (batch, n, hidden_pw, 64).

        Returns [batch, n, vocab]. One call per position, through the head compiled for this
        many rows: decode's is ``lm_head``, a split build's 1-row prefill head ``lm_head_b1``.
        """
        from .models.lm_head_kernel import LM_HEAD_INPUT, LM_HEAD_KIND

        batch = rows.shape[0]
        head = width_graph_name(LM_HEAD_KIND, batch)
        if head not in getattr(runtime, "graph_names", ()):
            head = LM_HEAD_KIND
        return np.stack(
            [
                np.asarray(
                    runtime.run(head, {LM_HEAD_INPUT: np.ascontiguousarray(rows[:, i : i + 1])}),
                    dtype=np.float32,
                ).reshape(batch, -1)
                for i in range(rows.shape[1])
            ],
            axis=1,
        )[..., : self._vocab(host_params)]

    #: Whether this implementation can build the lm_head as a device graph (subclasses that
    #: return one from tail_kernel set it).
    provides_device_head: bool = False

    #: Architecture config flags this implementation's kernels need when its model is loaded
    #: to be quantized, applied by every path that does that (`generate.export_quantized_model`
    #: and `EvalContext.load_reference`). For a kernel that cannot bind the export the
    #: architecture's own default produces; prefer a kernel that binds either, so implementations
    #: of one architecture share a bundle. Read-only; a subclass assigns its own mapping.
    load_overrides: Mapping[str, Any] = MappingProxyType({})

    #: Whether a layer carries a SEQUENTIAL accumulator (a recurrent or conv state that a later
    #: call continues rather than overwrites, unlike the position-indexed KV cache). A check that
    #: runs a second pass over the same tokens on one instance must reset it in between, or the
    #: second pass starts from the first's leftover state.
    sequential_state: bool = False

    #: The hardware generations whose kernels run GenerationConfig.two_plane_softmax.
    two_plane_softmax_generations: frozenset = frozenset()

    #: The hardware generations whose kernels run GenerationConfig.per_token_down_proj.
    per_token_down_proj_generations: frozenset = frozenset()

    def check_build(self, config) -> None:
        """Refuse a build config this implementation's kernels cannot compile.

        Called before calibration, so a refusal costs nothing. The default refuses only a
        two_plane_softmax build on a generation not in ``two_plane_softmax_generations`` or
        with an installed ALTO that cannot run it (alto_runs_two_plane_weights), and a
        per_token_down_proj build on a generation not in ``per_token_down_proj_generations``
        or with the down_proj clip on. An unset generation is OMEGA, as the compile takes it.
        """
        from .shared.config import (
            clip_down_proj_enabled,
            clip_down_proj_setting,
            per_token_down_proj_enabled,
            two_plane_softmax_enabled,
        )

        generation = str(getattr(config, "generation", None) or "OMEGA").upper()
        if two_plane_softmax_enabled(config) and (
            generation not in self.two_plane_softmax_generations
        ):
            raise ValueError(
                f"two_plane_softmax: {self.name} runs it on "
                f"{sorted(self.two_plane_softmax_generations) or 'no generation'}, "
                f"not on {generation}"
            )
        if two_plane_softmax_enabled(config) and not alto_runs_two_plane_weights():
            raise ValueError(
                "two_plane_softmax: the installed ALTO's scaled_dot_product_attention takes no "
                "two_plane_weights; install an ALTO that has it, or build with "
                "--no-two-plane-softmax"
            )
        if per_token_down_proj_enabled(config) and (
            generation not in self.per_token_down_proj_generations
        ):
            raise ValueError(
                f"per_token_down_proj: {self.name} runs it on "
                f"{sorted(self.per_token_down_proj_generations) or 'no generation'}, "
                f"not on {generation}"
            )
        if per_token_down_proj_enabled(config) and clip_down_proj_enabled(
            self.architecture, clip_down_proj_setting(config)
        ):
            raise ValueError(
                "per_token_down_proj with clip_down_proj: the clip narrows the static scale the "
                "float16 SwiGLU product is formed at, so at the strongest clip that product "
                "overflows at about 103x the calibrated row-scale maximum, inside the 256x the "
                "row quantize's reciprocal LUT spans; build with --no-clip-down-proj"
            )

    def option_build_kwargs(self, kernel, config, model_config) -> dict:
        """The quant recipe options ``kernel``'s builder is passed: for a decoder layer kind,
        each one this build runs (two_plane_softmax, per_token_down_proj); for any other device
        graph (the front, the lm_head tail, the sampler), none, as it holds no attention and no
        MLP. A layer builder that does not accept an option is refused: compiled without it,
        the kernel would disagree with the bundle and the key that say it is on."""
        from .shared.config import per_token_down_proj_enabled, two_plane_softmax_enabled

        runs = [
            option
            for option, on in (
                ("two_plane_softmax", two_plane_softmax_enabled(config)),
                ("per_token_down_proj", per_token_down_proj_enabled(config)),
            )
            if on
        ]
        if not runs or not isinstance(kernel, LayerKernel):
            return {}
        if kernel.name not in self.layer_kernels(model_config):
            return {}
        params = inspect.signature(kernel.build).parameters
        kwargs = {}
        for option in runs:
            if option not in params:
                raise ValueError(
                    f"{option}: the {kernel.name!r} layer kernel of {self.name} does not take "
                    f"it, so the build cannot run it"
                )
            kwargs[option] = True
        return kwargs

    def uses_device_head(self, config) -> bool:
        """Whether the build puts the lm_head on the device. Asking for one this
        implementation cannot build is an error rather than a silent host gemv, which would
        quantize the head into the bundle and then not use it."""
        requested = bool(getattr(config, "device_lm_head", False))
        if requested and not self.provides_device_head:
            raise ValueError(f"{self.name} provides no device lm_head")
        return requested

    def tail_kernel(self, config) -> "LayerKernel | None":
        """A standalone device graph run after the layer stack (the lm_head), or None.

        Not a layer kind: it is called once, owns no persistent state, and is fed the stack's
        hidden state rather than the previous layer's. It must declare exactly one phase.
        """
        self.uses_device_head(config)  # rejects a request this implementation cannot serve
        return None

    def sampler_kernel(self, config) -> "LayerKernel | None":
        """A device graph chained onto the tail's logits that returns its candidates, or None."""
        return None

    def front_kernel(self, config) -> "LayerKernel | None":
        """A device kernel run first in every stack graph in place of its host stage, or None."""
        return None

    def mtp_kernel(self, model_config) -> "LayerKernel | None":
        """The checkpoint's MTP drafter, one graph per ``mtp_r<R>`` phase, or None."""
        return None

    def row_phases(self, model_config) -> tuple[str, ...]:
        """The checkpoint's speculative-decoding phases (verify_r<R>, mtp_r<R>), or ()."""
        return ()

    def _with_row_phases(self, model_config, config):
        """``config`` with the MTP rows phases too when it decodes, and the prefill width rungs of
        its `prefill_widths` that are narrower than its prefill graph."""
        phases = config.phases or ()
        rows = self.row_phases(model_config) if "decode" in phases else ()
        rows += tuple(rows_phase("prefill", w) for w in prefill_rung_widths(config))
        if not rows:
            return config
        return replace(config, phases=tuple(dict.fromkeys((*config.phases, *rows))))

    def tail_kernels(self, config) -> list["LayerKernel"]:
        """The tail, then the sampler: the device graphs chained after the layer stack."""
        tail = self.tail_kernel(config)
        return [] if tail is None else [k for k in (tail, self.sampler_kernel(config)) if k]

    #: Host inputs the runtime supplies each decode/prefill step: the union of every
    #: layer kind's shared_inputs (each kind's graph binds only its own subset).
    #: Single source of truth shared with the runtime's batched input hooks.
    shared_inputs: frozenset = frozenset(
        {"attn_mask", "seq_pos", "q_rope_cos", "q_rope_sin", "k_rope_cos", "k_rope_sin"}
    )
    #: Activations threaded layer-to-layer (the previous layer's output). Uniform
    #: across kinds -- the inter-layer interface that lets one kind's output feed the next.
    threaded_inputs: frozenset = frozenset({"hidden_states", "residual_in"})
    #: Chunked prefill: may the final (partial) chunk be ingested as one PADDED prefill
    #: chunk instead of replaying its tokens through the decode graph? Safe for
    #: attention-only models (KV cache is the sole threaded state: padded K/V lands at
    #: positions real tokens never attend to and decode overwrites). A recurrent or conv
    #: model may set it only where its kernel masks the pad rows out of the carried state
    #: (the Metis Qwen3.5 DeltaNet takes pad_mask and valid_len); otherwise padding corrupts
    #: the state decode continues from, so the token-by-token default stays.
    chunked_remainder_via_padded_chunk: bool = False
    #: Shortest remainder that may go through that padded chunk. A mixer carrying a
    #: K-1 window needs at least K-1 real rows in the chunk, or the window it persists
    #: straddles the carried halo; a shorter remainder falls back to decode replay.
    min_padded_remainder: int = 1

    #: A padded remainder chunk costs a FULL chunk however few of its slots are real, so it
    #: beats decode replay only past chunk_len // this: the decode-step rate over the prefill
    #: rate, a quarter of a chunk by default. A model that measured its own rate declares it
    #: here (see the LFM2 implementation); `padded_chunk_breakeven` is the hook for one that
    #: has to key the ratio on the loaded artifact instead.
    padded_chunk_breakeven_ratio: int = 4

    def padded_chunk_breakeven(self, runtime) -> int:
        """`padded_chunk_breakeven_ratio`, resolved against the loaded artifact.

        A method as well as an attribute so an implementation whose ratio is not one number
        can derive it from what only the loaded artifact knows -- its hardware generation,
        core count or compiled chunk width. None needs to today, which is why `runtime` goes
        unread here: every family that measured a figure declares it as the attribute.

        An override must read the attribute, or defer to `super()`, rather than answering
        with a literal. One that answers unconditionally silently drops whatever a subclass
        declared, which is exactly how LFM2's measured ratio became dead code.
        """
        return self.padded_chunk_breakeven_ratio

    #: Must a sequence's first call be a prefill chunk, however short the prompt? Set where
    #: only the prefill graph clears what an earlier sequence left in the carried state, so a
    #: prompt replayed through decode from slot 0 would read it.
    prefill_starts_sequences: bool = False

    #: Chunked prefill: how many of the chunk's trailing slots must repeat the LAST real
    #: tokens' embeddings, so a depthwise conv's carried window (written from the last
    #: K-1 chunk inputs) lands on real data instead of padding. in_proj is a
    #: position-independent per-token map, so a copy produces the identical window.
    #: 0 = no conv window to preserve. Only consulted on the padded-remainder path.
    conv_window_replay: int = 0

    #: Shape/dtype of the attn_mask host input, matching what the layer kernel declares.
    #: The historical form is one fp32 row per query head; a kernel whose attn_mask buffer
    #: is (1, 1, seq, ctx/64) int8x64 sets mask_num_heads=1 / mask_dtype=np.int8 and lets
    #: the SDPA op broadcast across heads, which is 4*num_q_heads less mask to build on
    #: the host, upload, and stream from DDR once per attention layer. None => num_q_heads.
    #: See host_inputs.make_batched_causal_mask for the int8 sentinel.
    mask_num_heads: int | None = None
    mask_dtype: Any = np.float32

    #: Does `_batch_inputs` keep RoPE tables and masks for later calls of the same width (see
    #: `_reused_host_inputs`)? False builds them on every call.
    reuse_host_inputs: bool = True
    #: The `BatchLayout` fields `_mask_inputs` reads: with the query slots and context length
    #: they key a kept mask, so an override that reads another field must add it here.
    mask_layout_fields: tuple[str, ...] = ("pads", "key_shifts")
    #: False where `_rope_tables` reads state its arguments and host params do not carry (a
    #: VLM's per-request MRoPE rows), so the RoPE tables are built on every call.
    reuse_rope_tables: bool = True
    #: False where the mask would rarely repeat (one that ends at the prompt's last slot), so
    #: it is built on every call instead of evicting the sets that do repeat.
    reuse_masks: bool = True
    #: The kernels take one KV write index per row (lane b of seq_pos) in every phase, so a
    #: lockstep batch can write a padded row's KV where its tokens' lanes match an unbatched
    #: run (`lockstep_layout`, `BatchLayout.aligned_keys`).
    kv_write_per_row: bool = False

    def causal_mask(
        self,
        query_slots: np.ndarray,
        layout: BatchLayout,
        host_params: dict,
        context_len: int,
        window: int | None = None,
    ) -> np.ndarray:
        """The attn_mask host input for these query slots, in the kernel's form; ``window``
        narrows it to a sliding window (see make_batched_causal_mask)."""
        heads = self.mask_num_heads or int(host_params["num_q_heads"])
        return make_batched_causal_mask(
            query_slots,
            layout.pads,
            heads,
            context_len,
            dtype=self.mask_dtype,
            window=window,
            key_shifts=layout.key_shifts or None,
        )

    def compile(self, bundle: QuantizedModel, config) -> Path:
        # Lazy import: avoids an architecture <-> implementation import cycle.
        from .models.architecture import get_architecture

        model_config = get_architecture(bundle.architecture).config_from_dict(bundle.config)
        # Codegen (quant-independent) then bind+author (needs the bundle). Split so --parallel
        # can overlap the codegen with calibration (see EvalContext.get_runtime).
        device_atex, specs = self.compile_codegen(model_config, config)
        return self.bind_and_author(bundle, model_config, device_atex, specs, config)

    def codegen_jobs(self, model_config, config) -> list[CodegenJob]:
        """The device-codegen units to compile, one per (kind, phase, kv_span)."""
        config = self._with_row_phases(model_config, config)
        kernels = self.layer_kernels(model_config)
        self._check_shared_inputs(kernels)
        used_kinds = list(dict.fromkeys(self.layer_kinds(model_config)))
        jobs = [
            CodegenJob(kind, phase, kv_span)
            for kind in used_kinds
            for phase in self._phases(kernels[kind], config)
            for kv_span in self._kv_spans(phase, config)
        ]
        for k in self._extra_kernels(model_config, config):
            jobs += [
                CodegenJob(k.name, phase, kv_span)
                for phase in self._phases(k, config)
                for kv_span in self._chain_spans(k, phase, config)
            ]
        # Reported once per build, here, where the buckets are enumerated, not from the
        # config, which is constructed on every `dataclasses.replace`. Only an explicit chunk
        # wider than a bucket is clamped (see GenerationConfig.chunk_len_for_bucket); a ladder
        # already fits, and an unchunked build stated nothing to override.
        if len(config.prefill_context_buckets) > 1 and "prefill" in config.phases:
            clamped = config.clamped_bucket_chunk_lens()
            if clamped:
                logging.getLogger(__name__).warning(
                    "chunk_len=%s is wider than context bucket(s) %s; their prefill graphs "
                    "compile at the bucket's own width instead (%s). The widest bucket "
                    "keeps chunk_len=%s.",
                    config.chunk_len,
                    sorted(clamped),
                    ", ".join(f"prefill_ctx{c}: {w}" for c, w in sorted(clamped.items())),
                    config.chunk_len,
                )
        return jobs

    def _chain_kernels(self, config) -> list["LayerKernel"]:
        """The front and the tails."""
        return [k for k in (self.front_kernel(config),) if k] + self.tail_kernels(config)

    def _extra_kernels(self, model_config, config) -> list["LayerKernel"]:
        """Every device kernel besides the layer kinds: the MTP, the front and the tails."""
        return [k for k in (self.mtp_kernel(model_config),) if k] + self._chain_kernels(config)

    def kernels_by_kind(self, model_config, config) -> dict[str, "LayerKernel"]:
        """Every device kernel by kind: the layer kinds, plus the MTP, front and tails."""
        kernels = dict(self.layer_kernels(model_config))
        for tail in self._extra_kernels(model_config, config):
            if tail.name in kernels:
                raise ValueError(
                    f"tail kernel name {tail.name!r} collides with a layer kind; the two share "
                    "the compiled-artifact namespace"
                )
            kernels[tail.name] = tail
        return kernels

    def _is_front(self, kernel, config) -> bool:
        front = self.front_kernel(config)
        return front is not None and kernel.name == front.name

    def _chain_spans(self, kernel, phase: str, config) -> tuple[int, ...]:
        """The spans a front, tail or MTP kernel compiles ``phase`` at.

        None of them attends over the KV cache, so a span only names which compile this is.
        Only the front's prefill is compiled more than once: it writes the stack's embedding,
        so it is as wide as the prefill chunk, and a narrower prefill bucket may prefill a
        narrower chunk (`chunk_len_for_bucket`). It is compiled once per distinct chunk width,
        at the widest bucket that prefills at it (the full context's bare `prefill` among
        them), and every prefill bucket of that width runs it (see
        `_DescriptorBuilder.add_chain`). Everything else is compiled once at the full span
        and serves every bucket: decode takes one token per row in every bucket, and the head
        reads the stack's output, which a bucket does not change.
        """
        if phase == "prefill" and self._is_front(kernel, config):
            widest: dict[int | None, int] = {}
            for bucket, width in zip(config.prefill_context_buckets, config.bucket_chunk_lens):
                widest[width] = max(bucket, widest.get(width, 0))
            return tuple(sorted(widest.values()))
        return (config.context_len,)

    def _bound_once_graphs(self, kernel, bundle, specs, config) -> list[OneCallGraph]:
        """``kernel``'s graph per compiled (phase, span), its constants bound once (front,
        MTP). A front of a narrower chunk width is named after the widest bucket compiled at
        that width (`prefill_ctx256`)."""
        if kernel is None:
            return []
        phases = self._phases(kernel, config)
        buffers = kernel.layer_buffers(bundle, specs[(phases[0], kernel.name)], 0)
        return [
            OneCallGraph(
                kind=kernel.name,
                phase=bucket_graph_name(phase, kv_span, config.context_len),
                buffers=buffers,
                state=kernel.state,
            )
            for phase in phases
            for kv_span in self._chain_spans(kernel, phase, config)
        ]

    def _tail_graphs(self, bundle, specs, config) -> list[OneCallGraph]:
        """Each tail graph per compiled phase, its constants packed against its spec."""
        return [
            OneCallGraph(
                kind=tail.name,
                phase=phase,
                buffers=tail.layer_buffers(bundle, specs[(phase, tail.name)], 0),
            )
            for tail in self.tail_kernels(config)
            for phase in self._phases(tail, config)
        ]

    def compile_codegen(self, model_config, config) -> tuple[dict, dict]:
        """Device codegen for every (kind, phase, kv_span): returns {(graph_name,kind): atex}
        and {(graph_name,kind): spec}. Note that bucketed artifacts always contain a graph
        named bare "prefill"/"decode" at the largest context length, since `bucket_graph_name`
        drops the kv_span suffix for the widest bucket, so `graph_name == phase` there, and
        any artifact, bucketed or not, can be assumed to contain a graph named plain "prefill"/
        "decode" for the full context length.

        As such, `bind_and_author`'s `specs[(phase, kind)]`/`buffers` lookups (which read the
        widest bucket only: the per-layer constant buffers do not vary by span) keep
        resolving against this dict. Depends only on model_config (shapes/phases), not the
        quantized values, so it can run before/concurrently with calibration;
        `config.parallel` spreads it over processes."""
        from .layout import extract_layer_buffer_spec

        units = self.codegen_jobs(model_config, config)
        if config.parallel and units:
            from concurrent.futures import ProcessPoolExecutor
            from functools import partial
            import multiprocessing

            from .models.architecture import get_architecture

            mc_dict = get_architecture(self.architecture).config_to_dict(model_config)
            with ProcessPoolExecutor(
                max(1, config.codegen_jobs), mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                job = partial(codegen_phase_worker, self.name, self.architecture, mc_dict, config)
                done = list(pool.map(job, *zip(*units)))
        else:
            kernels = self.kernels_by_kind(model_config, config)
            done = [
                (
                    bucket_graph_name(phase, kv_span, config.context_len),
                    kind,
                    *self._compile_phase(kernels[kind], model_config, config, phase, kv_span),
                )
                for kind, phase, kv_span in units
            ]
        device_atex = {(graph, kind): Path(atex) for graph, kind, _, atex in done}
        specs = {
            (graph, kind): extract_layer_buffer_spec(model_json)
            for graph, kind, model_json, _ in done
        }
        return device_atex, specs

    def bind_and_author(self, bundle, model_config, device_atex, specs, config) -> Path:
        """Bind the per-layer quantized constants from the bundle against the codegen specs, author
        model.json + blobs, write host_params + pipeline. The bundle-dependent half of compile().
        """
        config = self._with_row_phases(model_config, config)
        out_dir = Path(config.artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        kernels = self.layer_kernels(model_config)
        kinds = self.layer_kinds(model_config)
        layer_of = self.bundle_layers(kinds)
        if sum(layer is not None for layer in layer_of) != bundle.num_layers:
            raise ValueError(
                f"layer_kinds returned {len(kinds)} kinds covering "
                f"{sum(layer is not None for layer in layer_of)} decoder layers but the "
                f"model has {bundle.num_layers}"
            )
        used_kinds = list(dict.fromkeys(kinds))
        specs = {key: per_layer_spec(spec) for key, spec in specs.items()}
        # A kind's phases can declare different constant IO, so bind+merge every phase's buffers.
        buffers: dict[int, dict] = {}
        for position, kind in enumerate(kinds):
            merged: dict = {}
            for phase in self._phases(kernels[kind], config):
                merged.update(
                    kernels[kind].layer_buffers(bundle, specs[(phase, kind)], layer_of[position])
                )
            buffers[position] = merged

        if device_atex:
            self._author_device_model(
                device_atex,
                buffers,
                bundle,
                kinds,
                kernels,
                out_dir,
                config,
                self._tail_graphs(bundle, specs, config),
                self._bound_once_graphs(self.front_kernel(config), bundle, specs, config),
                self._bound_once_graphs(self.mtp_kernel(model_config), bundle, specs, config),
            )

        # A front replaces its host stage, so the host no longer holds that stage's params.
        front = self.front_kernel(config)
        dropped = {
            p for k in self.host_kernels() if front and k.name == front.name for p in k.params
        }
        host_params = {n: v for n, v in _host_params(bundle).items() if n not in dropped}
        np.savez(out_dir / "host_params.npz", **host_params)
        pipeline = {
            "architecture": bundle.architecture,
            "implementation": self.name,
            # The HF checkpoint this artifact was built from -- recorded so downstream tools
            # (regression / evaluate / chat) can pick up the tokenizer/config without --repo-id.
            "repo_id": config.repo_id,
            # Target hardware generation this artifact was compiled for ("OMEGA"/"EUROPA") --
            # recorded for the same reason: so downstream tools pick the right sub-device count
            # and device without --generation, and RuntimeModel can refuse a mismatched card.
            "generation": config.generation,
            "num_layers": bundle.num_layers,
            "layer_kinds": kinds,
            "context_len": config.context_len,
            # The attention spans compiled into this artifact, sorted, always ending at
            # context_len: (context_len,) for an unbucketed build. Used for optimizing runtime
            # of shorter sequences than the max supported sequenece by context_len
            "context_buckets": list(config.resolved_context_buckets),
            # The spans the prefill graphs are compiled at: `context_buckets`, or just
            # [context_len] for a build that buckets decode only (`bucket_prefill=False`).
            "prefill_context_buckets": list(config.prefill_context_buckets),
            # Chunked prefill: query width of the (widest bucket's, bare) prefill graph.
            "chunk_len": config.chunk_len,
            # Each prefill bucket's own query width, positionally aligned with
            # `prefill_context_buckets` (the card's `chunk_lens` / `supported_context_lens`
            # convention):
            # a narrower bucket prefills at the ladder's width for its size, or at `chunk_len`
            # clamped to it (GenerationConfig.chunk_len_for_bucket).
            "bucket_chunk_lens": list(config.bucket_chunk_lens),
            # The core count is a measurement condition, not a detail: the same model at a
            # different shard width produces different numbers, so a report that does not
            # carry it invites a comparison that fabricates a regression.
            "num_cores": int(getattr(config, "num_cores", 1) or 1),
            # Sequences the prefill / decode graphs each process per call. >1 means that
            # graph carries a batch axis; equal, non-split values mean the host drives both
            # in lockstep (generate_batch_token_ids). Unequal (split_batch) means the two
            # graphs share one decode_batch_size-row KV cache, ingested a row at a time via
            # the per-row `prefill_slot{row}` graphs in model.json
            "prefill_batch_size": config.prefill_batch_size,
            "decode_batch_size": config.decode_batch_size,
            # Deprecated: old readers' single batch axis. Always the decode one, since that
            # is the row count every persistent state tensor is allocated at.
            "batch_size": config.decode_batch_size,
            # Whether the lm_head runs as a device graph (LM_HEAD_KIND) rather than the
            # host gemv
            "device_lm_head": self.uses_device_head(config),
            # Whether the device kernels were lowered via ControlIR rather than ATEX
            "target_control_ir": bool(getattr(config, "target_control_ir", False)),
            "host_params": "host_params.npz",
            "device_model_json": "model.json",
            "stages": self._pipeline_stages(kernels, used_kinds, config),
        }
        (out_dir / "pipeline.json").write_text(json.dumps(pipeline, indent=2))
        # What this directory was COMPILED at, beside the pipeline that describes it. Authored
        # here rather than only in `generate.build_artifact`, because that is one of four
        # callers of `compile()` -- `shared.context_sweep._build_one`, `llm.build` and
        # `EvalContext.get_runtime` are the others, and each mirrors that body without this
        # step. An artifact from any of them is one `llm_runner.axscript_target_for` REFUSES for
        # want of this file, and `axzoo report` then files a perf-only row and still exits 0,
        # so the omission reads as a model that has no accuracy rather than a build that
        # forgot to say what it is. Every path authors its artifact through here, so this is
        # the one place the file cannot go missing. `build_artifact` still writes it too:
        # same keys, same values, and the test that pins its orchestration keeps it honest.
        write_artifact_metadata(
            out_dir,
            compiled_seq_lens=[config.context_len],
            model_name=getattr(config, "repo_id", None) or "",
            target_control_ir=getattr(config, "target_control_ir", False),
        )
        # The artifact becomes a HuggingFace model directory here, once, rather than in each
        # implementation: `AutoModelForCausalLM.from_pretrained(artifact_dir)` is the
        # customer-facing entry point, and it needs a config, a tokenizer and the generation
        # defaults sitting beside model.json. Imported inside the function because this
        # module is on the run path and that one reaches transformers. Last, and best effort:
        # it is the one optional step here, so the artifact's own record is already on disk
        # if a checkpoint the pinned transformers cannot read makes this one give up.
        from .huggingface import save_hf_metadata

        save_hf_metadata(out_dir, getattr(config, "repo_id", None), fallback=model_config)
        return out_dir

    def _pipeline_stages(self, kernels, used_kinds, config) -> list[dict]:
        """The ordered pipeline manifest (informational). Default: host kernels,
        then one device stage per distinct kind. UniformDecoderImplementation
        overrides this to preserve its declared embed -> layer -> lm_head order.
        """
        # A same-named tail graph REPLACES its host stage rather than adding a second one:
        # an implementation declares the host lm_head so a --device-lm-head false build
        # still names it, and the manifest is the only place anyone reads to find out
        # where the head actually runs.
        chain = self._chain_kernels(config)
        host = [
            {"name": k.name, "placement": "host", "params": list(k.params)}
            for k in self.host_kernels()
            if k.name not in {c.name for c in chain}
        ]
        front = self.front_kernel(config)
        device = [
            {"name": k.name, "placement": "device", "graphs": self._stage_graphs(k, config)}
            for k in (front,)
            if k
        ] + [
            {
                "name": kind,
                "placement": "device",
                "graphs": self._stage_graphs(kernels[kind], config),
            }
            for kind in used_kinds
        ]
        return host + device + self._tail_stage(config)

    def _tail_stage(self, config) -> list[dict]:
        """The tail graphs' manifest entries (empty when there is no tail)."""
        return [
            {"name": t.name, "placement": "device", "graphs": [t.name]}
            for t in self.tail_kernels(config)
        ]

    def _check_shared_inputs(self, kernels: dict[str, "LayerKernel"]) -> None:
        """Guard against a kind requesting a host input not in shared_inputs.
        Each kind's graph binds a subset of what the runtime supplies; a mismatch
        would only surface as a missing-input error at run time."""
        union: frozenset = frozenset()
        for kind, kernel in kernels.items():
            stray = kernel.input_aliases.keys() - kernel.shared_inputs
            if stray:
                raise ValueError(f"{kind}: input_aliases {sorted(stray)} name no shared input")
            union |= kernel.host_inputs()
        extra = union - self.shared_inputs
        if extra:
            raise ValueError(
                f"layer kinds consume host inputs {sorted(extra)} not in "
                f"{type(self).__name__}.shared_inputs; override shared_inputs (and "
                f"the batched input hooks to produce them)"
            )

    def _stage_graphs(self, kernel: "LayerKernel", config: "GenerationConfig") -> list[str]:
        """The model.json graphs a kernel's device stage runs: one per (phase, bucket), except
        that a split build's prefill is its per-row `prefill_slot{row}` graphs (per bucket,
        `prefill_ctx{C}_slot{row}`).

        The pipeline manifest's device stage lists these (not the bare phase names), so a
        host loading the artifact learns every `prefill_ctx{C}`/`decode_ctx{C}` graph a
        bucketed build carries. `list(self._phases(...))` alone would only ever name the
        widest bucket.
        """
        graphs = []
        for phase in self._phases(kernel, config):
            for kv_span in self._kv_spans(phase, config):
                if phase == "prefill" and config.split_batch:
                    graphs += [
                        prefill_slot_graph_name(r, kv_span, config.context_len)
                        for r in range(config.decode_batch_size)
                    ]
                else:
                    graphs.append(bucket_graph_name(phase, kv_span, config.context_len))
        return graphs

    def _kv_spans(self, phase: str, config: "GenerationConfig") -> tuple[int, ...]:
        """The attention spans a layer kind's ``phase`` compiles at: every context bucket for
        decode, and for prefill unless the build opts out (`bucket_prefill=False`); only the
        full context_len for an MTP rows phase (verify_r4, mtp_r64; speculative-decoding rows,
        not batch rows), whose graph names carry no bucket suffix: speculative decoding is not
        bucketed."""
        if split_rows_phase(phase)[1] is not None:
            return (config.context_len,)
        if phase == "prefill":
            return config.prefill_context_buckets
        return config.resolved_context_buckets

    def _phases(self, kernel: "LayerKernel", config: "GenerationConfig") -> tuple[str, ...]:
        """The kernel's phases, narrowed to the ones config.phases asks for, plus every
        prefill width rung (`prefill_r<W>`, see `prefill_rungs`) it asks for when the kernel
        has a prefill phase: a rung is that phase's builder at W rows."""
        phases = tuple(p for p in kernel.phases if p in config.phases)
        if "prefill" in kernel.phases:
            rungs = prefill_rungs(config.phases)
            phases += tuple(name for name in rungs.values() if name not in phases)
        if not phases:
            raise ValueError(
                f"no phases to compile for kind {kernel.name!r}: kernel declares "
                f"{kernel.phases}, config.phases={config.phases}"
            )
        return phases

    def _compile_phase(
        self,
        kernel: "LayerKernel",
        model_config: object,
        config: "GenerationConfig",
        phase: str,
        kv_span: int,
    ) -> tuple[Path, Path]:
        """Compile one (phase, kv_span) bucket; return (model.json, graph-renderer artifact)
        paths.

        `model_config` is the architecture's own config (`config_from_dict`'s result, e.g.
        `Qwen3Config`; the architectures share no base), handed to `kernel.build` unread.

        The graph renderer consumes the ATEX archive, or the model.json itself under ControlIR
        (which renders to C at compile time); model.json supplies the per-layer buffer spec
        used to pack the constants. `phase` alone decides the batch_size below (a bucket
        narrows the attended span, not the batch); `kv_span` shapes the kernel's `kv_span`
        argument, the prefill query width (a bucket's own chunk, see
        GenerationConfig.chunk_len_for_bucket: the kernel refuses a chunk wider than its
        span) and this compile's own output directory, so distinct buckets never collide.
        """
        from axelera.compiler.alto.compiler.config import (
            AltoConfig,
            HardwareGeneration,
            Target,
            alto_config_context,
        )

        target_control_ir = config.target_control_ir
        artifact_name = "model.json" if target_control_ir else "model.atex"
        alto_target = Target.DEVICE if config.target == "device" else Target.AICORE_SIM
        suffix = "_ctrl" if target_control_ir else ""
        graph_name = bucket_graph_name(phase, kv_span, config.context_len)
        layer_dir = Path(config.artifact_dir) / f"{kernel.name}_{graph_name}{suffix}"
        build_kwargs = {}
        # Chunked prefill: pass chunk_len to builders that accept it; the prefill graph
        # then processes chunk_len queries against the full context_len KV cache.
        # Note that in the case of context length bucketing, the chunk length
        # may be narrowed such that it fits in the bucket.
        chunk_len = config.chunk_len_for_bucket(kv_span)
        if chunk_len and phase == "prefill":
            if "chunk_len" in inspect.signature(kernel.build).parameters:
                build_kwargs["chunk_len"] = chunk_len
            else:
                import logging

                logging.getLogger(__name__).warning(
                    "chunk_len=%s requested but builder %r does not accept it; compiling "
                    "FULL-context prefill -- chunked prefill is NOT applied (no compile-time "
                    "saving, and the host chunk-loop will mismatch the graph).",
                    chunk_len,
                    getattr(kernel, "name", phase),
                )
        # An MTP rows phase (verify_r4, commit_r5, mtp_r64): the kernel over that many token
        # rows of one sequence -- speculative-decoding rows, not batch rows.
        build_phase, rows = split_rows_phase(phase)
        if rows is not None:
            build_kwargs["chunk_len"] = rows
        # Context-length bucketing: pass this bucket's attended span to builders that accept
        # `kv_span`. Skipped entirely at the widest bucket (kv_span == context_len) so that
        # build stays byte-identical to an unbucketed one.
        # A front reads no cache: a narrower bucket only narrows its chunk (above).
        if kv_span != config.context_len and not self._is_front(kernel, config):
            if "kv_span" not in inspect.signature(kernel.build).parameters:
                raise ValueError(
                    f"context bucket {kv_span} requested but the {kernel.name!r} kernel builder "
                    f"of implementation {self.name!r} does not accept kv_span, so it can only "
                    f"compile the full context_len={config.context_len}. Drop --context-buckets "
                    f"or use an implementation whose builder supports it."
                )
            build_kwargs["kv_span"] = kv_span
        # Multi-core: pass the requested core count to builders that accept a `cores`
        # arg (they distribute the SDPA heads across cores). AltoConfig.num_cores below
        # configures the system for that many cores so the per-core AICore regions are
        # valid; builders that don't take `cores` simply compile single-core.
        num_cores = config.num_cores
        if num_cores > 1 and "cores" in inspect.signature(kernel.build).parameters:
            build_kwargs["cores"] = num_cores
        # Batched build: compile this phase's graph for its own batch_size sequences per
        # call -- prefill and decode may split (see GenerationConfig.split_batch), each
        # graph's own row count baked into its kernel independently.
        batch_size = (
            config.prefill_batch_size if build_phase == "prefill" else config.decode_batch_size
        )
        if batch_size < 1:
            raise ValueError(f"{phase} batch_size must be positive, got {batch_size}")
        if batch_size > 1:
            # supports_batching is the declared contract; the signature check catches a
            # builder that forgot to take the axis the implementation claims to support.
            if not self.supports_batching or (
                "batch_size" not in inspect.signature(kernel.build).parameters
            ):
                batch_aware = sorted(n for n, i in _REGISTRY.items() if i.supports_batching)
                raise ValueError(
                    f"{phase} batch_size={batch_size} requested but the {kernel.name!r} kernel "
                    f"builder of implementation {self.name!r} cannot carry a batch axis, so it "
                    f"can only compile batch-1 graphs. Batch-aware implementations: "
                    f"{batch_aware}. Otherwise drop --batch-size/--prefill-batch-size/"
                    f"--decode-batch-size."
                )
            build_kwargs["batch_size"] = batch_size
        # A batched build's caches hold a row per sequence in EVERY phase's graph (a split
        # build's one-row prefill binds row r of them, prefill_slot{r}), so a builder whose
        # caches are not batch-led at batch 1 (Qwen3.8's DeltaNet state) is told their rows.
        cache_rows = int(getattr(config, "decode_batch_size", 1))
        if cache_rows > 1 and "cache_rows" in inspect.signature(kernel.build).parameters:
            build_kwargs["cache_rows"] = cache_rows

        # Compiler pass flags a kind opts in/out of: the kernel declares the default (a
        # pass may assert on, or miscompile, a hand-built op chain), and the same-named
        # config field overrides it globally when set (None => keep the kernel default).
        def pass_flag(name: str) -> bool:
            override = getattr(config, name, None)
            return getattr(kernel, name) if override is None else bool(override)

        # Only forwarded when the kernel asks for a mode: AltoConfig's own None means
        # "inject no syncs at all", which is not the default (SyncMode.HARDWARE).
        sync_kw = (
            {} if kernel.auto_sync_mode is None else {"auto_sync_mode": kernel.auto_sync_mode}
        )
        alto_config = AltoConfig(
            output_dir=layer_dir,
            generation=HardwareGeneration[getattr(config, "generation", "OMEGA") or "OMEGA"],
            target=alto_target,
            num_cores=num_cores,
            # See GenerationConfig.resources: scales the compile's L2 budget to the
            # share the runtime will actually be given for this artifact.
            resources=float(getattr(config, "resources", 1.0) or 1.0),
            enable_buffer_promotion=pass_flag("enable_buffer_promotion"),
            enable_llm_support=True,
            assign_unique_input_pools=True,
            assign_unique_output_pools=kernel.unique_output_pools,
            unpack_axm_archive=True,
            clean_output_dir=True,
            emit_atex_artifacts=not target_control_ir,
            target_control_ir=target_control_ir,
            emit_compilation_profile=getattr(config, "emit_compilation_profile", False),
            enable_datapath_fusion=pass_flag("enable_datapath_fusion"),
            **sync_kw,
        )
        # Same as `cores`: a builder that places a buffer in a specific DDR region has to be
        # told the target explicitly, because the trace is an ARGUMENT to alto_compile and so
        # runs before AltoConfig is consulted (see upper_shard_scope).
        if "generation" in inspect.signature(kernel.build).parameters:
            build_kwargs["generation"] = alto_config.generation
        build_kwargs.update(self.option_build_kwargs(kernel, config, model_config))
        # NB the ambient config makes an op's own unset `generation` Arg resolve to THIS
        # generation rather than to the OMEGA default, so it is not cosmetic. The qwen3.5
        # Europa branch dropped this wrap deliberately, reporting that its decode MLP tail
        # faulted ATEX's InjectHWTokens under generation=EUROPA at cores=8; it is restored
        # here because the shipped Europa VL artifacts are built through it, and because the
        # op that report named (fused_gate_up_swiglu) is passed generation=EUROPA explicitly
        # at both call sites, so the wrap cannot be what changes it. What the wrap DOES move
        # is the _nshard_qma projections, which pass no generation of their own. If that
        # fault returns, the per-kernel escape hatch is auto_sync_mode=SyncMode.SOFTWARE,
        # which models/qwen3_5/europa_multicore_impl.py already sets on three kernels.
        # Tag the kernel's C functions (MoE pool rebase) so they stay unique once merged.
        # Named after the graph, not the bare phase: a narrower bucket is its own kernel in the
        # merged unit, and the descriptor looks it up as kind_symbol(graph_name, kind).
        symbol = kind_symbol(graph_name, kernel.name)
        with kernel_tag(symbol):
            with alto_config_context(generation=alto_config.generation):
                mod = kernel.build(model_config, config.context_len, build_phase, **build_kwargs)
            key = phase_key(mod, alto_config, symbol, build_kwargs)
            # LLM_REUSE_PHASES=1: reuse an already-compiled phase in layer_dir whose key
            # matches. Still safe only when the ops' lowering is unchanged: see phase_key.
            if os.environ.get("LLM_REUSE_PHASES", "") != "":
                reused = _reusable_phase(layer_dir, artifact_name, key)
                if reused is not None:
                    return reused
            compiled = compile_alto_artifact(mod, alto_config, symbol)
            layer_dir.mkdir(parents=True, exist_ok=True)
            (layer_dir / _PHASE_KEY_FILE).write_text(json.dumps(key, indent=2, sort_keys=True))
            return compiled

    def _author_device_model(
        self,
        device_atex: dict,
        buffers: dict,
        bundle: QuantizedModel,
        kinds: list[str],
        kernels: dict[str, "LayerKernel"],
        out_dir: Path,
        config,
        tails: Sequence[OneCallGraph] = (),
        fronts: Sequence[OneCallGraph] = (),
        drafts: Sequence[OneCallGraph] = (),
    ) -> dict:
        """Author model.json (+ merged source/ELF + blobs) via the graph renderer.

        Delegates to graph_descriptor.author_graph_model, passing the per-layer
        kind list and each kind's IO contract (shared inputs + persistent state).
        Every persistent state tensor is declared at config.decode_batch_size rows
        (see graph_descriptor._DescriptorBuilder.cache_rows) even when this stack's
        prefill compiles a smaller batch (a split build). Returns the emitted model.json.
        """
        contracts = {
            kind: KindContract(
                shared_inputs=k.shared_inputs,
                state=k.state,
                state_views=k.state_views,
                per_layer_inputs=k.per_layer_inputs,
                input_aliases=k.input_aliases,
            )
            for kind, k in kernels.items()
        }
        return author_graph_model(
            out_dir,
            bundle.architecture,
            device_atex,
            kinds,
            contracts,
            buffers,
            threaded_inputs=self.threaded_inputs,
            generation=(getattr(config, "generation", "OMEGA") or "OMEGA").lower(),
            tails=tails,
            fronts=fronts,
            drafts=drafts,
            cache_rows=config.decode_batch_size,
            slot_graphs=config.split_batch,
            target_control_ir=config.target_control_ir,
        )

    # Runtime hooks: drive the compiled artifact through prefill + decode.
    # The hooks below default to the LLaMA/Qwen-style convention. Every one of them takes a
    # BatchLayout rather than a token list: the sequences of a batch share their query slots
    # and advance in lockstep, and a single sequence is driven as a batch of one (see
    # host_inputs.BatchLayout).

    def select_prefill(
        self, n_tokens, chunk_len, context_len, available=(), batch_size=1, **layout
    ) -> int | None:
        """How to ingest a prompt of this length: the chunk length, or None for one call.

        The default plans among the artifact's prefill width rungs (`prefill_rungs`) by cost
        (`plan_prefill_width`): the returned width names its graph (`_prefill_graph_for`), so
        no choice is recorded. ``batch_size`` is the sequences one call carries, since a call
        costs its rows for every one of them. ``layout`` is the window's ``base_slot`` and
        whether it is ``padded``, passed on to `plan_prefill_width`. An artifact with no rungs
        has one prefill graph, and gets `chunk_len` back.

        A build that compiles a second prefill graph that is not a width rung overrides this
        and `_prefill_graph_name` together, so the two always name the same graph (see
        models.lfm2vl.text_impl). That is why the call order is part of the contract: an
        override records its choice here, and `ingest_prompt` reads it back through
        `_prefill_graph_name`, so every caller that ingests a prompt asks this first.
        `generate_batch_token_ids` below, `forward` in `huggingface.py`, and the two vision
        adapters are the four of them.

        `prefill_hidden` deliberately does NOT ask, and is the one reader of
        `_prefill_graph_name` that does not. It is the per-window primitive behind
        teacher-forced scoring: its caller has already decided which graph and which chunk
        width the window is being scored through, and re-planning here would silently score
        a different graph than the one asked for.
        """
        rungs = prefill_rungs(available)
        if not rungs:
            return chunk_len
        # A chunked artifact's own prefill graph is a chunk of chunk_len rows; an unchunked
        # one's is the whole context, which only a prompt from slot 0 can take in one call.
        widths = (*rungs, chunk_len or None)
        return self.plan_prefill_width(n_tokens, widths, context_len, batch_size, **layout)

    #: What a prefill call costs beyond its rows, in rows: the weight stream, the per-op launch
    #: and the host IO every call pays whatever its width. A call of W rows is costed as
    #: `prefill_call_overhead_rows + W`; only the ratio to `decode_step_rows` and to the widths
    #: matters, so each model that carries width rungs declares its own measured figure.
    prefill_call_overhead_rows: int = 64
    #: What replaying one prompt token through the decode graph costs, in prefill rows.
    decode_step_rows: int = 128

    def plan_prefill_width(
        self, n_tokens, widths, context_len, batch_size=1, base_slot=0, padded=False
    ) -> int | None:
        """The width in ``widths`` that ingests an ``n_tokens`` window from ``base_slot`` cheapest.

        None in ``widths`` is one call over the whole context, which only a window from slot 0
        can take; a continuation replays through decode instead. Each width is costed by the
        route `ingest_prompt` takes with it: whole chunks, then the remainder as one padded chunk
        where that is allowed and else replayed through decode. A ``padded`` (ragged) batch
        cannot replay: `lockstep_layout` widens its short remainder to the floor against the
        width chosen here, and a width whose remainder still cannot pad is never chosen. A call
        of a ``batch_size`` batch carries ``batch_size`` x width rows. Ties go to the narrower
        width.

        A padded fresh window of a `kv_write_per_row` implementation moves each row's KV by up
        to 63 slots (`BatchLayout.aligned_keys`), which `_aligned` allows only when the last call
        of the chosen width ends that far before the context. Where some width allows it, a width
        that does not is never chosen, however cheap: its padded rows would keep the shared KV
        slots and round differently from their batch-1 runs.
        """
        overhead, n, b = self.prefill_call_overhead_rows, int(n_tokens), int(batch_size)

        def cost(width):
            if width is None:
                return overhead + b * context_len if not base_slot else n * self.decode_step_rows
            calls, remainder = divmod(n, width)
            slot = base_slot + calls * width
            total = calls * (overhead + b * width)
            if remainder and padded:
                remainder = max(remainder, self.min_padded_remainder)
            if remainder and self._pads_remainder(
                remainder, slot, width, context_len, padded=padded
            ):
                total += overhead + b * width
            elif remainder and padded:
                return math.inf
            else:
                total += remainder * self.decode_step_rows
            return total

        def keeps_shift(width):
            written = context_len if width is None else -(-n // width) * width
            return written + 63 <= context_len

        if self.kv_write_per_row and padded and not base_slot:
            widths = [w for w in widths if keeps_shift(w) and cost(w) < math.inf] or widths
        return min(widths, key=lambda w: (cost(w), context_len if w is None else w))

    def _pads_remainder(self, remainder, slot, chunk_len, context_len, runtime=None, padded=False):
        """Does `ingest_prompt` take a chunked prompt's remainder as one padded chunk?"""
        return (
            self.chunked_remainder_via_padded_chunk
            and slot + chunk_len <= context_len
            # Two independent floors: enough real rows for the mixer to be correct,
            # and enough of them for a full-cost padded chunk to beat decode replay.
            # The second is a cost question, and only an unpadded batch has the
            # choice: a ragged batch cannot replay (see `replay`), so for it the
            # padded chunk is taken whenever it is legal, however short (a remainder
            # under the first floor is widened away by `lockstep_layout`). So is a
            # sequence start where only the prefill graph clears the carried state.
            and remainder >= self.min_padded_remainder
            and (
                padded
                or remainder > chunk_len // self.padded_chunk_breakeven(runtime)
                or (slot == 0 and self.prefill_starts_sequences)
            )
        )

    def _batch_inputs(
        self,
        host_params: dict,
        layout: BatchLayout,
        query_slots: np.ndarray,
        context_len: int,
        base_write_slot: int,
        ids: Sequence[int] | Sequence[Sequence[int]] | None = None,
    ) -> dict:
        """The {graph_input_name: array} set for one batched call over cache slots `query_slots`.

        The single builder _batch_prefill_inputs, _batch_chunk_inputs, and _batch_step_inputs all
        share -- and the only host-input path there is, at any batch size. Every per-sequence
        input carries the batch axis: the embeddings hold each sequence's own slot window, the
        RoPE tables its own positions (which the left pad decouples from the cache slot), and the
        mask its own pad slots. The queries share their cache slots, which is what makes the
        batch lockstep; lane b of seq_pos is row b's own write index (`BatchLayout.write_slots`),
        which a row's key shift moves off the shared slot.

        Covers all three call shapes the wrappers below need: `query_slots` is `arange(context_len)`
        for a full prefill, an `arange(base_write_slot, base_write_slot + chunk_len)` window for a
        chunk, or a single `[slot]` for one decode step -- it says which cache rows this call's
        queries read/write. `base_write_slot` is where the shared write pointer sits for this
        call: each row's seq_pos lane is built from it (`BatchLayout.write_slots`), and it is
        passed to _mixer_state_inputs as the first query's absolute position, so a stateful
        mixer (LFM2 conv, Qwen3.5 deltanet) knows whether to reset its carried accumulator
        (base_write_slot 0, a fresh sequence) or keep accumulating.
        It happens to equal `query_slots.min()` in every current caller, but is passed explicitly
        rather than derived: it is a distinct concept (the call's write pointer, not the set of
        rows it touches) that each wrapper already has on hand.

        `ids` overrides the token ids at those slots (a decode step feeds freshly sampled tokens
        rather than prompt tokens -- the token landing at a decode slot was never in the
        prompt, so it can't come from the layout). Without it the ids come from the layout, and a
        slot holding no real token gets a ZEROED embedding; the count of slots that do hold one
        is passed to _mixer_state_inputs and _token_mask_inputs as n_real (see make_valid_len).

        Four hooks let a model vary one input without re-deriving the rest: `_rope_inputs`
        (the RoPE tables), `_mask_inputs` (what carries the causal structure),
        `_mixer_state_inputs` (a recurrent mixer's reset/continue and valid-row inputs) and
        `_token_mask_inputs` (a per-slot validity mask). Their keys together with seq_pos must
        be exactly `shared_inputs`, which the assert at the end pins so the runtime and the
        manifest cannot drift.
        """
        query_slots = np.atleast_1d(np.asarray(query_slots)).reshape(-1)
        if ids is None:
            live = layout.slot_live(query_slots)
            tokens = np.where(live, layout.slot_token_ids(query_slots), -1)
            n_real = int(np.count_nonzero(query_slots < layout.end_slot))
        else:
            tokens = np.asarray(ids).reshape(layout.batch_size, -1)
            n_real = query_slots.size
            live = np.ones(tokens.shape, dtype=bool)  # a step writes a real token in every row
        positions = layout.positions(query_slots)
        rope_key, mask_key = self._host_input_keys(
            query_slots, positions, layout, context_len, ids
        )
        rope, mask = self._reused_host_inputs(
            host_params,
            (rope_key, lambda: self._rope_inputs(positions, host_params)),
            (mask_key, lambda: self._mask_inputs(query_slots, layout, host_params, context_len)),
        )
        inputs = {
            **self._embedding_inputs(tokens, host_params),
            **rope,
            "seq_pos": make_seq_pos(layout.write_slots(base_write_slot), rows=layout.batch_size),
        }
        inputs.update(mask)
        inputs.update(self._mixer_state_inputs(base_write_slot, n_real))
        inputs.update(self._token_mask_inputs(n_real, query_slots.size))
        inputs.update(self._pad_inputs(live))
        assert set(inputs) - {"inputs_embeds", "token_ids"} == set(self.shared_inputs), (
            "_batch_inputs must produce exactly the embeddings + declared shared_inputs; "
            "a model overriding shared_inputs must override the input hooks to match"
        )
        return inputs

    def _host_input_keys(
        self, query_slots, positions, layout: BatchLayout, context_len: int, ids=None
    ):
        """The (RoPE, mask) keys `_reused_host_inputs` keeps this call's tables under: what
        each depends on besides host params. None: built for this call only.

        Only a call that can repeat is kept: a fresh window's prompt slots (a prefill, or a
        chunk of one), never a token step (`ids`: a decode, MTP draft or verify step at a
        moving slot), a continuation turn, whose absolute slots move every turn, nor a ragged
        batch, whose pads follow its prompts' lengths.
        """
        if ids is not None or layout.base_slot or layout.padded or query_slots.size == 1:
            return None, None
        rope = ("rope", positions.dtype.str, positions.shape, positions.tobytes())
        geometry = tuple(getattr(layout, name) for name in self.mask_layout_fields)
        slots = (query_slots.dtype.str, query_slots.tobytes())
        mask = ("mask", slots, layout.batch_size, geometry, context_len)
        return (rope if self.reuse_rope_tables else None), (mask if self.reuse_masks else None)

    def _reused_host_inputs(
        self, host_params: dict, *sets: tuple[Any, Callable[[], dict]]
    ) -> list[dict]:
        """One dict per (key, build) pair of one call: ``build()``, kept for the next call with
        the same key and `host_params` (key None: not kept).

        A prefill or chunk call at one width builds the same RoPE tables and masks whatever the
        prompt, so they are built once. The kept arrays are read-only: every later call shares
        them, so a numpy writer fails instead of corrupting them. A raw-pointer consumer (the
        device runtime takes `ctypes.data`) does not see the flag. One process-wide LRU holds
        them (`_HostInputCache`, budget `_host_input_cache_budget`).

        Every key of the call is looked up before any set is kept, and a set is kept only
        while the call's sets, those found included, fit the budget together, largest first.
        So no set evicts another one the same call needs (a mask near the budget and its RoPE
        tables would otherwise evict each other on every call), and where only one fits, the
        larger, costlier build is the one kept.

        Only for the registered implementation and host params from `load_host_params`, both
        kept for the process already. A caller's own host-params dict or implementation
        instance is built for every call, so the cache never outlives what its caller drops.
        """
        keep = (
            self.reuse_host_inputs
            and _REGISTRY.get(getattr(self, "name", None)) is self
            and is_process_host_params(host_params)
        )
        cache = _HOST_INPUT_CACHE
        keys = [
            (id(self), id(host_params), key) if keep and key is not None else None
            for key, _ in sets
        ]
        found = [None if key is None else cache.get(key) for key in keys]
        out = [None if hit is None else dict(hit[0]) for hit in found]
        built = []
        for i, (key, build) in enumerate(sets):
            if out[i] is None:
                out[i] = build()
                if keys[i] is not None and out[i]:
                    arrays = {id(a): a.nbytes for a in out[i].values()}  # an alias once
                    built.append((sum(arrays.values()) + _key_nbytes(keys[i]), i))
        room = cache.budget - sum(hit[1] for hit in found if hit is not None)
        for nbytes, i in sorted(built, reverse=True):
            if nbytes > room:
                continue
            for array in out[i].values():
                array.setflags(write=False)
            hits = [key for key, hit in zip(keys, found) if hit is not None]
            cache.put(keys[i], self, host_params, dict(out[i]), nbytes, found=hits)
            room -= nbytes
        return out

    def _batch_prefill_inputs(
        self, host_params: dict, layout: BatchLayout, context_len: int
    ) -> dict:
        """Inputs for one full-context prefill call over a left-padded batch.

        The full prefill graph is compiled to start at slot 0, so this is only for a layout
        whose `base_slot` is 0; a continuation goes through the chunk or step inputs.
        """
        return self._batch_inputs(host_params, layout, np.arange(context_len), context_len, 0)

    def _batch_chunk_inputs(
        self,
        host_params: dict,
        layout: BatchLayout,
        base_write_slot: int,
        context_len: int,
        chunk_len: int,
    ) -> dict:
        """Inputs for one chunk_len-wide prefill chunk starting at cache slot base_write_slot.

        A chunk whose window runs past the prompt (the padded remainder) has its trailing
        slots' embeddings zeroed by `_batch_inputs`; `conv_window_replay` then repeats the
        last real embeddings into them, for a mixer whose carried window would otherwise be
        written from padding (see `_replay_conv_window`).
        """
        query_slots = np.arange(base_write_slot, base_write_slot + chunk_len)
        inputs = self._batch_inputs(host_params, layout, query_slots, context_len, base_write_slot)
        if self.conv_window_replay:
            inputs["inputs_embeds"] = self._replay_conv_window(
                inputs["inputs_embeds"], layout.slot_live(query_slots)
            )
        return inputs

    def _replay_conv_window(self, embeds: np.ndarray, live: np.ndarray) -> np.ndarray:
        """Repeat each row's LAST real embeddings into its trailing pad slots, in place.

        A depthwise conv's carried window is written from the last K-1 inputs of the chunk.
        In a right-padded remainder chunk those are padding, so the window the mixer persists
        (and every decode step continues from) would be computed from zeros. in_proj is a
        position-independent per-token map, so copying the last `conv_window_replay` real
        embeddings into the final slots produces the identical window the unpadded chunk
        would have left. Clipped to the pad width: the destination is the last `w` slots, so
        a window wider than the padding would reach back over REAL tokens and overwrite them
        with earlier ones, and neither floor on the remainder bounds the pad from below.
        Only consulted on the padded-remainder path (see `conv_window_replay`).
        """
        width = embeds.shape[1]
        for b in range(embeds.shape[0]):
            real = np.flatnonzero(live[b])
            if real.size == 0:
                continue
            end = int(real[-1]) + 1  # one past the row's last real slot in this window
            w = min(self.conv_window_replay, real.size, width - end)
            if w:
                embeds[b, width - w :] = embeds[b, end - w : end]
        return embeds

    def _batch_step_inputs(
        self,
        host_params: dict,
        token_ids: Sequence[int] | Sequence[Sequence[int]],
        slot: int,
        layout: BatchLayout,
        context_len: int,
    ) -> dict:
        """Inputs for one lockstep decode step: token_ids[b] lands at cache slot `slot`.

        One id per batch lane, flat ([id, ...]) or nested ([[id], ...]) -- both reshape to
        the (batch, 1) the embedding lookup wants.
        """
        return self._batch_inputs(
            host_params, layout, np.array([slot]), context_len, slot, ids=token_ids
        )

    def decode_rows_inputs(
        self,
        host_params: dict,
        token_ids: Sequence[int],
        positions: Sequence[int],
        context_len: int,
    ) -> dict:
        """Inputs for one continuous-batching decode step: row b decodes token_ids[b] at
        positions[b].

        Unlike the lockstep `_batch_step_inputs`, every row sits at its OWN position -- its own
        KV write index (lane b of seq_pos), RoPE position and causal prefix -- which is what
        lets a split build's rows be refilled one at a time through prefill_slot{r} while the
        rest keep decoding. There is no left pad: each row was prefilled on its own from slot
        0, so a row's cache slot is its position.

        A recurrent mixer's state CONTINUES in every row (`_mixer_state_inputs` at a non-zero
        slot): a decode step never starts a sequence, and a free row -- which a host parks at
        position 0 -- must not reset the others, as a per-call gate would. The per-row mask is
        `_rows_mask_inputs`, the one hook without a lockstep equivalent.
        """
        pos = np.asarray(positions, dtype=np.int64).reshape(-1)
        rows = pos.size
        self._check_batch_size(rows)
        inputs = {
            **self._embedding_inputs(np.asarray(token_ids).reshape(rows, 1), host_params),
            **self._rope_inputs(pos.reshape(rows, 1), host_params),
            "seq_pos": make_seq_pos(pos.tolist(), rows=rows),
        }
        inputs.update(self._rows_mask_inputs(pos, host_params, context_len))
        inputs.update(self._mixer_state_inputs(1, 1))
        inputs.update(self._token_mask_inputs(1, 1))
        inputs.update(self._pad_inputs(np.ones((rows, 1), dtype=bool)))
        assert set(inputs) - {"inputs_embeds", "token_ids"} == set(
            self.shared_inputs
        ), "decode_rows_inputs must produce exactly the embeddings + declared shared_inputs"
        return inputs

    def bind_rows(self, rows: Sequence[int]) -> None:
        """Which request rows the lanes of the next calls carry: lane b is row ``rows[b]``.

        A model whose host inputs depend on more than the token ids (a VLM's per-row image
        rows) keeps one context per request row and reads the bound rows in its builders. A
        lockstep batch binds every row; a split build binds row r alone for its
        `prefill_slot{r}` call (lane 0 of a batch of one) and every row for the decode call
        (see `SplitBatchDriver`). A text model has nothing per row, so the default ignores it.
        """

    def has_rows_decode(self) -> bool:
        """Whether `decode_rows_inputs` can drive this implementation (it provides
        `_rows_mask_inputs`)."""
        return type(self)._rows_mask_inputs is not DecoderLayerImplementation._rows_mask_inputs

    def _rows_mask_inputs(
        self, positions: np.ndarray, host_params: dict, context_len: int
    ) -> dict:
        """The mask input(s) for one decode query per row, row b at positions[b].

        The mask-related subset of ``shared_inputs``, as `_mask_inputs` is for a lockstep call.
        No default: the dense mask's per-row form depends on how the kernel declares it (see
        causal_mask), and an implementation opts into continuous batching by providing it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} ({self.name}) has no per-row decode mask; override "
            f"_rows_mask_inputs to drive it with decode_rows_inputs"
        )

    def _check_batch_size(self, batch_size: int) -> None:
        """Reject a batched drive of an implementation whose kernels have no batch axis."""
        if batch_size > 1 and not self.supports_batching:
            batch_aware = sorted(n for n, i in _REGISTRY.items() if i.supports_batching)
            raise NotImplementedError(
                f"{type(self).__name__} ({self.name}) cannot be driven with batch_size "
                f"{batch_size}: its layer kernels carry no batch axis (see "
                f"supports_batching). Batch-aware implementations: {batch_aware}. Rebuild "
                f"without --batch-size to use this one."
            )

    def ingest_prompt(
        self,
        runtime: "RuntimeModel",
        host_params: dict,
        layout: BatchLayout,
        context_len: int,
        chunk_len: int | None,
        timing=None,
        keep_hidden: list | None = None,
    ) -> tuple[np.ndarray, int, int]:
        """Seed the device cache with the prompts in `layout`; returns (hidden, row, slot).

        `row` indexes the returned hidden at the prompts' LAST real token, which is the row a
        next-token logit comes from. The left pad puts that token at the same slot in every
        sequence of the batch, so one row serves the whole batch. It is always a valid index
        into `hidden`: the routes that end on a single decode step return -1, the last row,
        which is what they mean and what `compute_logits` defaults to. Never None: numpy
        would read `[:, None]` as an axis insertion rather than an error, so a null row would
        reshape the logits silently and fail two calls later. `slot` is where the next token
        will be written, which the caller must carry because the host, not the device, tracks
        the write cursor.

        `layout.base_slot` is the absolute cache slot of the FIRST slot of the window. 0 is a
        fresh sequence; a non-zero value continues one the executor has already been fed, so
        the layout's prompts are only that turn's delta. That is what makes multi-turn chat
        linear in the conversation rather than quadratic, and it is the only way a mixer
        carrying a sequential accumulator can serve multi-turn at all, because its state
        cannot be rewound and re-feeding the history would double-count it.

        One method rather than one per caller: the decode loop and the HuggingFace `forward`
        must ingest a prompt identically, or the same artifact answers the same prompt two
        ways. Four routes, and which one applies is a property of the artifact and the model:

        * a prefill graph and no chunking: one call over the whole prompt. A continuation
          cannot take it, because that graph is compiled to start at slot 0.
        * chunked prefill, prompt a multiple of chunk_len: chunk after chunk, state threaded.
        * chunked prefill with a remainder, on an attention-only model: the remainder goes in
          as ONE right-padded chunk. The padding writes K/V past the real tokens, but causal
          masking means the real tokens never attend to it and decode overwrites those slots
          as it advances, so it is safe while the write stays inside the cache. This is the
          large time-to-first-token win when chunk_len does not divide the prompt, and it is
          taken only once the remainder is long enough to pay for a full-cost chunk.
        * chunked prefill with a remainder, on a recurrent or conv model: the remainder is
          replayed token by token through the decode graph, since padding would corrupt the
          threaded state that decode continues from. A model whose kernel masks the pad rows
          out of that state (`chunked_remainder_via_padded_chunk`) pads it as above.

        With no prefill graph at all, the whole prompt is replayed through decode.

        The two replay routes need an UNPADDED batch: replay feeds one shared slot per call,
        which is each sequence's own next token only when they all start at the same slot.
        Ragged prompts on those routes raise, naming the fix (equal-length prompts, a
        chunk-aligned width, or an artifact with a prefill graph).

        A window that does not fit the cache raises before any dispatch, as does an empty
        prompt (`BatchLayout.from_prompts` refuses one): every route reports the hidden state
        of a real position, and there would be none.

        Two optional sinks, for callers that need more than the last position. `timing`
        accumulates the seconds of every dispatch into its `prefill_prep_s` (building the
        inputs, which is host work) and `prefill_device_s` (the dispatch itself); billing
        the accelerator for the host's embedding gather and causal mask is the reason they
        are split rather than timed together. `keep_hidden` collects each dispatch's hidden
        state, sliced to the window slots that dispatch really wrote, so a caller scoring
        EVERY position can concatenate them along axis 1: the chunked routes overwrite
        `hidden` per chunk, and without this every chunk but the last is dropped.
        """
        if layout.end_slot > context_len:
            raise ValueError(
                f"{layout.padded_length} prompt slots from slot {layout.base_slot} run to "
                f"{layout.end_slot}, past the artifact's context_len {context_len}"
            )
        # A fresh sequence (base_slot 0) on a sequential-state model (Qwen3.5's DeltaNet
        # recurrent + conv state) starts from zeroed state. A KV cache is overwritten slot by
        # slot, but an accumulator is CONTINUED. Without this, HF `generate`, `generate_batch`
        # and the benchmark's warmup-then-timed run each started from the previous request's
        # state. A continuation (base_slot > 0, a chat turn) keeps its state by definition.
        # `getattr`: duck-typed impls borrow this method without the dataclass fields.
        sequential = getattr(self, "sequential_state", False)
        if sequential and layout.base_slot == 0 and hasattr(runtime, "reset_state"):
            runtime.reset_state()
        prefill_graph = _prefill_graph_for(self, chunk_len, runtime)
        decode_graph = self._decode_graph_name()
        have_prefill = prefill_graph in getattr(runtime, "graph_names", ())
        base = layout.base_slot
        width = layout.padded_length

        def dispatch(graph, build, written: int, computed: int):
            start = perf_counter()
            inputs = build()
            built = perf_counter()
            out = runtime.run(graph, inputs)
            if timing is not None:
                timing.prefill_prep_s += built - start
                timing.prefill_device_s += perf_counter() - built
                timing.prefill_dispatches += 1
                timing.prefill_query_rows += computed
            if keep_hidden is not None:
                keep_hidden.append(np.asarray(out)[:, :written])
            return out

        def replay(slots: range, why: str):
            if self.prefill_starts_sequences and slots and slots[0] == 0:
                raise ValueError(f"{why}; but only the prefill graph starts a sequence here")
            if layout.padded:
                raise ValueError(
                    f"{why}, and replay needs an unpadded batch -- but these prompts are "
                    f"ragged (pads {layout.pads}). Replay feeds one shared slot per call, which "
                    f"is each sequence's next prompt token only when none is padded; pass "
                    f"equal-length prompts, or rebuild the artifact with a prefill phase."
                )
            hidden = None
            for slot in slots:
                hidden = dispatch(
                    decode_graph,
                    lambda s=slot: self._batch_step_inputs(
                        host_params, layout.slot_token_ids(np.array([s])), s, layout, context_len
                    ),
                    1,
                    1,
                )
            return hidden

        if have_prefill and not chunk_len and base == 0:
            hidden = dispatch(
                prefill_graph,
                lambda: self._batch_prefill_inputs(host_params, layout, context_len),
                width,
                context_len,
            )
            return hidden, width - 1, width

        if have_prefill and chunk_len:
            n_full = (width // chunk_len) * chunk_len  # the chunk-aligned prefix
            hidden = None
            for c0 in range(0, n_full, chunk_len):
                hidden = dispatch(
                    prefill_graph,
                    lambda c=c0: self._batch_chunk_inputs(
                        host_params, layout, base + c, context_len, chunk_len
                    ),
                    chunk_len,
                    chunk_len,
                )
            slot = base + n_full
            remainder = width - n_full
            if not remainder:
                return hidden, chunk_len - 1, slot
            if self._pads_remainder(
                remainder, slot, chunk_len, context_len, runtime, padded=layout.padded
            ):
                hidden = dispatch(
                    prefill_graph,
                    lambda: self._batch_chunk_inputs(
                        host_params, layout, slot, context_len, chunk_len
                    ),
                    remainder,
                    chunk_len,
                )
                return hidden, remainder - 1, slot + remainder
            hidden = replay(
                range(slot, layout.end_slot),
                f"this implementation must replay the {remainder}-token chunked-prefill "
                f"remainder through the decode graph (padding the last chunk would corrupt "
                f"its threaded state)",
            )
            return hidden, -1, layout.end_slot

        hidden = replay(
            range(base, layout.end_slot),
            (
                f"generation needs either the {prefill_graph!r} graph (this artifact exposes "
                f"only {sorted(getattr(runtime, 'graph_names', ()))}) or an unpadded batch, so "
                f"the prompt can be replayed through the decode graph"
                if not have_prefill
                else f"the {prefill_graph!r} graph starts at slot 0, so a continuation from slot "
                f"{base} must be replayed through the decode graph"
            ),
        )
        return hidden, -1, layout.end_slot

    def lockstep_layout(
        self,
        prompts: Sequence[Sequence[int]],
        batch_size: int,
        chunk_len: int | None,
        base_slot: int = 0,
        context_len: int | None = None,
    ) -> BatchLayout:
        """The lockstep layout of `prompts`, widened when its last prefill call would be too short.

        `chunk_len` is the width the prompts are ingested at, the one `select_prefill` chose.

        A ragged (left-padded) batch cannot replay a chunked-prefill remainder through decode
        (see `ingest_prompt`), so its remainder must take the padded chunk, which a mixer with a
        carried window accepts only from `min_padded_remainder` real rows. A remainder of fewer
        slots widens every real row's left pad by the missing ones: the pad is masked out of
        attention and out of the conv (`_pad_inputs`), so each prompt sees what it saw before,
        and the decode steps, which read the pads from this same layout, stay consistent with it.
        An unpadded batch keeps its exact width: it may replay a short remainder,
        bit-identically to batch 1.

        A padded layout of an implementation whose kernels take one KV write index per row
        (`kv_write_per_row`) also gets `BatchLayout.aligned_keys`, so each padded prompt computes
        what it computes alone, when `context_len` holds the shifted writes: every prefill call
        of width `chunk_len` from slot 0, moved by up to 63 slots. A decode loop then has
        `max_key_shift` fewer slots to generate into.
        """
        layout = BatchLayout.from_prompts(prompts, batch_size, base_slot=base_slot)
        floor = int(getattr(self, "min_padded_remainder", 1))
        remainder = layout.padded_length % chunk_len if chunk_len else 0
        if (
            layout.padded
            and getattr(self, "chunked_remainder_via_padded_chunk", False)
            and 0 < remainder < floor
        ):
            layout = BatchLayout.from_prompts(
                prompts,
                batch_size,
                base_slot=base_slot,
                min_length=layout.padded_length + floor - remainder,
            )
        return self._aligned(layout, chunk_len, context_len)

    def _aligned(self, layout: BatchLayout, chunk_len: int | None, context_len: int | None):
        """`layout.aligned_keys()` where this implementation and the context allow it.

        Not where a prefill call, moved by the shift, would write past the context: a
        whole-context call (`chunk_len` None) always would, and so does a batch whose last call
        ends within the shift of the context. That batch keeps the shared slots, and its padded
        rows can round differently from their batch-1 runs; a warning says so, per request.
        """
        if not (self.kv_write_per_row and layout.padded and not layout.base_slot):
            return layout
        if not context_len:
            _logger.warning(
                "%s: padded rows (pads %s) keep the shared KV slots, since no context length "
                "was given to bound the shift; they may round differently from their batch-1 runs",
                self.name,
                layout.pads[: layout.active],
            )
            return layout
        aligned = layout.aligned_keys()
        width = int(chunk_len or context_len)
        written = -(-layout.end_slot // width) * width  # every prefill call's rows
        if written + aligned.max_key_shift <= context_len:
            return aligned
        why = (
            "the prefill is one whole-context call"
            if not chunk_len
            else f"its last {width}-wide prefill call ends at slot {written}"
        )
        _logger.warning(
            "%s: padded rows (pads %s) keep the shared KV slots, since %s and a shift of up to "
            "%d slots would write past the %d-slot cache; they may round differently from "
            "their batch-1 runs",
            self.name,
            layout.pads[: layout.active],
            why,
            aligned.max_key_shift,
            context_len,
        )
        return layout

    def generate_batch_token_ids(
        self,
        runtime: "RuntimeModel",
        tokenizer: "PreTrainedTokenizerBase",
        prompts: Sequence[str | Sequence[int]],
        config: "GenerationConfig",
        *,
        host_params: dict,
        base_position: int = 0,
        timing=None,
    ) -> Generator[list[int | None], None, None]:
        """Lockstep batched decode; yields one list of ``active`` token ids per step.

        The token-level core shared by generate_batch() (text) and the HF shim. Ingests the
        prompts (seeding the executor's persistent KV/recurrent state), then decodes one
        token per sequence per step, tracking the shared KV write slot on the host and
        supplying the embeddings, RoPE tables, and causal mask each step. Stops when every
        sequence has hit the eos set or at config.max_new_tokens (None: whatever still fits).

        All sequences share their query slots, so they advance together (lane b of seq_pos is
        row b's write index, see `BatchLayout.write_slots`); a sequence that hits eos is
        reported as None from then on and keeps decoding harmlessly (its slot is still
        computed) until every sequence has stopped or the token budget runs out. Each token
        is yielded BEFORE it is fed back, so an interrupted consumer never sees a token the
        cache has already been advanced past.

        Yields one entry per input prompt, positionally: entry b is prompts[b]'s new token
        id, or None once that sequence has finished.

        `base_position` is the absolute cache slot of the FIRST prompt token. 0 (the default)
        is a fresh sequence. A non-zero value continues one the executor has already been
        fed, so the prompts are just that turn's delta -- which is what makes multi-turn chat
        linear in the conversation length instead of quadratic, and is the only way a mixer
        carrying a sequential accumulator (not a position-indexed cache) can serve multi-turn
        at all: its state cannot be rewound, so re-feeding the history would double-count it.
        A continuation needs equal-length prompts (see BatchLayout.from_prompts).

        `timing` is the optional `RunStats` sink `ingest_prompt` already accepts, threaded
        through so the TEXT path can report a prefill cost the way the vision-language shims
        already do (`models/qwen3vl/hf_model.py`). None -- the default -- times nothing, so
        every existing caller is unaffected. Only the prefill fields are filled: the decode
        loop below is a generator whose steps are consumed on the caller's clock, and billing
        `step_device_s` from in here would time the caller's own work between `next()` calls.
        """
        batch_size = config.decode_batch_size
        self._check_batch_size(batch_size)
        # A prompt may be text to tokenize, or a pre-tokenized id sequence (e.g. a
        # synthesized fixed-length prompt for benchmarking).
        token_lists = [
            tokenizer(p, return_tensors="np").input_ids[0] if isinstance(p, str) else p
            for p in prompts
        ]
        rows = [np.asarray(t).reshape(-1) for t in token_lists]
        # `select_prefill` runs before `ingest_prompt`: it is where an override records which
        # prefill graph `ingest_prompt` will then name, so this loop and HuggingFace's `forward`
        # cannot ingest a prompt differently. It plans on the prompts as they are; the layout
        # is then widened against the width it chose, which its cost already assumed.
        unwidened = BatchLayout.from_prompts(rows, batch_size, base_slot=base_position)
        chunk_len = self.select_prefill(
            unwidened.padded_length,
            getattr(config, "chunk_len", None),
            config.context_len,
            getattr(runtime, "graph_names", ()),
            batch_size=unwidened.batch_size,
            base_slot=base_position,
            padded=unwidened.padded,
        )
        layout = self.lockstep_layout(
            rows, batch_size, chunk_len, base_slot=base_position, context_len=config.context_len
        )
        eos_ids = stop_token_ids(tokenizer, config)
        ctx = config.context_len
        if layout.end_slot > ctx:
            raise ValueError(
                f"padded_length {layout.padded_length} (from slot {base_position}) exceeds "
                f"context_len {ctx}"
            )
        # Fixed-capacity KV cache; cap generation to fit what is left after the prefix
        # already fed (base_position > 0 on an incremental turn). max_new_tokens None asks
        # for everything that still fits, so the cache is the only limit.
        # A shifted row's KV runs ahead of its slot (`BatchLayout.key_shifts`).
        budget = ctx - layout.end_slot - layout.max_key_shift
        if config.max_new_tokens is not None:
            if layout.max_key_shift and budget < config.max_new_tokens:
                _logger.warning(
                    "%s: %d new tokens instead of %d: the padded rows' KV sits up to %d slots "
                    "past their query slots (aligned keys), and the cache ends there",
                    self.name,
                    budget,
                    min(config.max_new_tokens, budget + layout.max_key_shift),
                    layout.max_key_shift,
                )
            budget = min(budget, config.max_new_tokens)

        # Seed the KV cache and take the first logits. `ingest_prompt` owns every prefill
        # route: the default `select_prefill` takes the cheapest width rung, or `chunk_len`
        # when the artifact has one prefill graph.
        values, ids, slot = self.prefill_candidates(
            runtime, host_params, layout, ctx, chunk_len, timing=timing
        )

        # Decode one token per step; the executor appends to the persistent cache.
        done = [False] * layout.active
        for _ in range(budget):
            step_tokens = [
                sample_next_token(
                    values[b],
                    config.temperature,
                    config.top_p,
                    config.top_k,
                    ids=None if ids is None else ids[b],
                )
                for b in range(layout.batch_size)
            ]
            yield _emit_step(step_tokens, done, eos_ids)
            if all(done):
                break
            values, ids = self.decode_candidates(
                runtime, host_params, step_tokens, slot, layout, ctx
            )
            slot += 1

    def generate_batch(
        self,
        runtime: "RuntimeModel",
        tokenizer: "PreTrainedTokenizerBase",
        prompts: Sequence[str | Sequence[int]],
        config: "GenerationConfig",
        *,
        host_params: dict,
        timing=None,
    ) -> Generator[list[str], None, None]:
        """Batched decode yielding, per step, the cumulative decoded text of each sequence."""
        generated: list[list[int]] = [[] for _ in prompts]
        for step in self.generate_batch_token_ids(
            runtime, tokenizer, prompts, config, host_params=host_params, timing=timing
        ):
            for b, token_id in enumerate(step):
                if token_id is not None:
                    generated[b].append(token_id)
            yield [tokenizer.decode(g, skip_special_tokens=True) for g in generated]

    def decode_step(
        self,
        runtime: "RuntimeModel",
        host_params: dict,
        token_ids: Sequence[int] | Sequence[Sequence[int]],
        slot: int,
        layout: BatchLayout,
        context_len: int,
    ) -> np.ndarray:
        """One lockstep decode step: next-token logits [batch, vocab] for token_ids at `slot`.

        The single-step primitive the decode loop and teacher-forced scoring share.
        """
        hidden = runtime.run(
            self._decode_graph_name(),
            self._batch_step_inputs(host_params, token_ids, slot, layout, context_len),
        )
        return self.compute_logits(hidden, host_params, runtime=runtime)

    def prefill_candidates(
        self, runtime, host_params, layout, context_len, chunk_len, timing=None, keep_hidden=None
    ):
        """Ingest the prompts and take the first token's candidates: (values, ids, slot)."""
        hidden, row, slot = self.ingest_prompt(
            runtime,
            host_params,
            layout,
            context_len,
            chunk_len,
            timing=timing,
            keep_hidden=keep_hidden,
        )
        # The head at the last prompt row turns the prompt into the FIRST token, so it is
        # prefill host work (`prefill_host_s`: "final norm + lm_head at the last position").
        start = perf_counter()
        values, ids = self.prompt_candidates(runtime, host_params, hidden, row)
        if timing is not None:
            timing.prefill_host_s += perf_counter() - start
            # This turn's delta, which is what the prefill ingested.
            timing.prompt_tokens = layout.padded_length
            timing.context_len = context_len
            timing.prefill_generated = True
        return values, ids, slot

    def prompt_candidates(self, runtime, host_params: dict, hidden: np.ndarray, row: int):
        """(values, ids) [batch, n] of the token after ``hidden[:, row]``; ids None: all of it."""
        return self.compute_logits(hidden, host_params, position=row, runtime=runtime), None

    def check_sampling(self, runtime, temperature: float, top_k: int) -> None:
        """Raise for a sampling policy this artifact cannot serve; any policy by default."""

    def decode_candidates(
        self,
        runtime,
        host_params: dict,
        token_ids,
        slot: int,
        layout: BatchLayout,
        context_len: int,
    ):
        """`decode_step`'s next-token candidates, as `prompt_candidates` returns them."""
        return self.decode_step(runtime, host_params, token_ids, slot, layout, context_len), None

    def prefill_hidden(
        self,
        runtime: "RuntimeModel",
        host_params: dict,
        layout: BatchLayout,
        context_len: int,
        chunk_len: int | None = None,
    ) -> np.ndarray:
        """Run the prefill graph over a batch of prompts; returns the hidden state for every
        position. The per-window primitive for teacher-forced scoring.

        Unchunked returns the graph's full (batch, context_len, hidden_pw, 64) output
        (callers slice the positions they score); chunked returns exactly
        (batch, layout.padded_length, ...).

        chunk_len: if set, the prefill graph was compiled for chunk_len query positions; the
        prompts are ingested in chunk_len-token chunks, threading recurrent/conv/KV state across
        chunks (the cache is zero-initialised at instance load, so chunk 0 starts fresh). The
        unchunked graph starts at slot 0, so a continuation (layout.base_slot > 0) can only be
        scored chunked.
        """
        if not chunk_len:
            if layout.base_slot:
                raise ValueError(
                    f"the {self._prefill_graph_name()!r} graph starts at slot 0, so a window at "
                    f"slot {layout.base_slot} can only be scored through chunked prefill"
                )
            return runtime.run(
                self._prefill_graph_name(),
                self._batch_prefill_inputs(host_params, layout, context_len),
            )
        outs = []
        for c0 in range(0, layout.padded_length, chunk_len):
            h = np.asarray(
                runtime.run(
                    _prefill_graph_for(self, chunk_len, runtime),
                    self._batch_chunk_inputs(
                        host_params, layout, layout.base_slot + c0, context_len, chunk_len
                    ),
                )
            )
            outs.append(
                h[:, : min(chunk_len, layout.padded_length - c0)]
            )  # drop the last chunk's pad
        return np.concatenate(outs, axis=1)

    def _decode_graph_name(self) -> str:
        """The device graph the decode loop drives (the decode-phase graph)."""
        return "decode"

    def _prefill_graph_name(self) -> str:
        """The graph that ingests the whole prompt in one call (if compiled)."""
        return "prefill"

    def _mask_inputs(
        self, query_slots: np.ndarray, layout: BatchLayout, host_params: dict, context_len: int
    ) -> dict:
        """The host input(s) carrying causal-mask / query-position info for one call.

        One hook under the single builder, so a model whose attention consumes something
        other than a dense mask overrides this in ONE place instead of reimplementing the
        builder. Must return exactly the mask-related subset of ``shared_inputs``, read nothing
        of ``layout`` beyond `mask_layout_fields` (the result is kept per width, see
        `_reused_host_inputs`) and never per-request state. Default:
        the dense additive causal mask in the form `causal_mask` declares (see mask_num_heads
        / mask_dtype), which also masks each sequence's left-pad slots.
        """
        return {"attn_mask": self.causal_mask(query_slots, layout, host_params, context_len)}

    def _rope_inputs(self, positions: np.ndarray, host_params: dict) -> dict:
        """The RoPE host inputs for a (batch, n) position array.

        Kept per positions and host params (see `_reused_host_inputs`), so an override reads
        nothing else, or sets `reuse_rope_tables` False.

        Default: one table set from `_rope_tables` at the checkpoint's ``rope_theta``, bound
        to both q and k. A model whose layer kinds rotate differently (LFM3's sliding-window
        layers use their own theta) overrides this and returns every RoPE key it declares.
        """
        cos, sin = self._rope_tables_batched(
            positions,
            int(host_params["head_dim"]),
            float(host_params["rope_theta"]),
            host_params.get("rope_inv_freq"),
        )
        return {"q_rope_cos": cos, "q_rope_sin": sin, "k_rope_cos": cos, "k_rope_sin": sin}

    def _token_mask_inputs(self, valid_len: int, width: int) -> dict:
        """Per-call mask marking which of a call's `width` token slots are real.

        Default: none. A mixer whose state is a sequential accumulator (not a
        position-indexed cache) overrides this so a PADDED final prefill chunk can be
        made an exact no-op at the pad positions -- otherwise the padding advances the
        accumulator and the remainder has to be replayed through the decode graph.
        Keys must be a subset of shared_inputs.
        """
        return {}

    def _pad_inputs(self, live: np.ndarray) -> dict:
        """Per-row, per-slot inputs from which of a call's query slots hold a real token.

        ``live`` is (batch, n_slots) bool: False for a left-pad slot of a ragged lockstep batch
        (and for the slots past the prompts in a padded chunk), True everywhere at a decode
        step. Default: none -- attention hides pad through its causal mask. A mixer that no
        mask covers (LFM2's short conv) overrides this to zero its pad slots. Keys must be a
        subset of shared_inputs; a graph that does not declare one simply does not bind it.
        """
        return {}

    def _mixer_state_inputs(self, base_write_slot: int, n_real: int) -> dict:
        """Per-call inputs for stateful token mixers (e.g. LFM2 conv / Qwen3.5 deltanet
        accumulators). Default: none.

        base_write_slot is the absolute position of the first query in this call; 0 means a
        fresh sequence, so a model whose mixer carries a sequential accumulator (not a
        position-indexed cache like the KV cache) uses this to reset that accumulator at a
        sequence start -- which is exactly the multi-prompt reset (each new prompt/window
        prefills from position 0), while an incremental chat turn ingesting at a running
        slot > 0 continues it. n_real is how many of the call's query rows hold real tokens
        (fewer than the graph's query width only for a right-padded prefill chunk), so a
        mixer can persist its window from the last REAL row (see make_valid_len). Keys must
        be a subset of shared_inputs.
        """
        return {}

    # -- public input surface: what a caller driving the graphs itself (SplitBatchDriver) uses --
    # Each forwards to the hook a model overrides, so an override applies to every caller.

    def decode_graph_name(self) -> str:
        """The device graph a decode step runs."""
        return self._decode_graph_name()

    def carries_mixer_state(self) -> bool:
        """Whether a call carries mixer state or a token mask, so rows cannot share a call."""
        return bool(self._mixer_state_inputs(1, 1) or self._token_mask_inputs(1, 1))

    def batch_prefill_inputs(
        self, host_params: dict, layout: BatchLayout, context_len: int
    ) -> dict:
        """Inputs for one full-context prefill call; see `_batch_prefill_inputs`."""
        return self._batch_prefill_inputs(host_params, layout, context_len)

    def batch_chunk_inputs(
        self,
        host_params: dict,
        layout: BatchLayout,
        base_write_slot: int,
        context_len: int,
        chunk_len: int,
    ) -> dict:
        """Inputs for one prefill chunk at `base_write_slot`; see `_batch_chunk_inputs`."""
        return self._batch_chunk_inputs(
            host_params, layout, base_write_slot, context_len, chunk_len
        )

    def batch_step_inputs(
        self,
        host_params: dict,
        token_ids: Sequence[int] | Sequence[Sequence[int]],
        slot: int,
        layout: BatchLayout,
        context_len: int,
    ) -> dict:
        """Inputs for one lockstep decode step at `slot`; see `_batch_step_inputs`."""
        return self._batch_step_inputs(host_params, token_ids, slot, layout, context_len)

    def _rope_tables(
        self,
        positions: npt.ArrayLike,
        head_dim: int,
        rope_theta: float,
        inv_freq: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """RoPE cos/sin for ONE sequence's positions (half-rotation; the LLaMA/Qwen convention).

        The override point for a model with its own head layout or frequency schedule. Reads
        only its arguments and host params, or the model sets `reuse_rope_tables` False (the
        result is kept per positions, see `_reused_host_inputs`).
        ``positions`` is a scalar or a 1-D sequence; the result is (1, n_positions, rope_pw, 64).
        The batched hooks never call this with a (batch, n) array: `_rope_tables_batched`
        splits the batch into rows first, so an override needs only the 1-D form.
        ``inv_freq`` is the export's ``rope_inv_freq`` (None if it has none). Every override
        takes it; one that derives its own frequencies ignores it, as this default does.
        """
        return make_rope_cos_sin(positions, head_dim, rope_theta)

    def _rope_tables_batched(
        self,
        positions: np.ndarray,
        head_dim: int,
        rope_theta: float,
        inv_freq: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """RoPE cos/sin for a (batch, n) position array: `_rope_tables` once per row, stacked.

        Not an override point. A left pad decouples a sequence's cache slot from its RoPE
        position, so each row of a lockstep batch carries its OWN positions. Handing the
        override one row at a time is what makes that impossible to get wrong: an override
        that assumed row 0's positions for every lane (several once did, each with its own
        packed head layout) has no batch axis to get wrong here. The shape check is the rest
        of the contract: one table row per position of one sequence. An override (Qwen3-VL's
        per-lane MRoPE) that reads more than its arguments and host params sets
        `reuse_rope_tables` False: the result is kept per positions (`_reused_host_inputs`).
        """
        positions = np.atleast_2d(np.asarray(positions))
        rows = [self._rope_tables(row, head_dim, rope_theta, inv_freq) for row in positions]
        cos = np.concatenate([c for c, _ in rows], axis=0)
        sin = np.concatenate([s for _, s in rows], axis=0)
        if cos.shape[:2] != positions.shape or sin.shape[:2] != positions.shape:
            raise ValueError(
                f"{type(self).__name__}._rope_tables returned cos {cos.shape} / sin "
                f"{sin.shape} for {positions.shape[1]} positions; expected a leading "
                f"(1, {positions.shape[1]}) per row"
            )
        return cos, sin

    def _embedding_inputs(self, tokens: np.ndarray, host_params) -> dict:
        """The stack's input for token ids [batch, T] (-1: a zero row), embedded or not."""
        if "embed_weight" not in host_params:
            return {"token_ids": make_token_ids(tokens)}
        embeds = self.embed_tokens(np.maximum(tokens, 0), host_params)
        return {"inputs_embeds": np.where(tokens[:, :, None, None] >= 0, embeds, np.float32(0))}

    def embed_tokens(self, token_ids: np.ndarray, host_params: dict) -> np.ndarray:
        """Host-side embedding lookup, returning float32 x64-packed embeddings.

        Gathers the rows of embed_weight for token_ids [batch, T] and
        x64-packs them to the device's inputs_embeds layout (batch, T, hidden_pw, 64).
        """
        ids = np.asarray(token_ids)
        rows = host_params["embed_weight"][ids].astype(np.float32)  # [batch, T, hidden]
        batch, seq, hidden = rows.shape
        return np.ascontiguousarray(rows.reshape(batch, seq, hidden // 64, 64))

    def _cached_cast(self, weight: np.ndarray, slot: str, cast: Callable) -> Any:
        """`cast(weight)`, remembered so a decode step does not redo it.

        The lm_head is [vocab, hidden] and every conversion of it walks the whole matrix, which
        for Qwen3-0.6B is 151936 x 1024. `compute_logits` runs once per token, so a per-call
        cast is the largest host cost in the step rather than a rounding error on it. Keyed by
        the npz array's IDENTITY rather than its contents, so loading a second artifact into
        the same process rebuilds instead of answering with the first one's weights.
        """
        cache = getattr(self, slot, None)
        if cache is None or cache[0] is not weight:
            cache = (weight, cast(weight))
            setattr(self, slot, cache)
        return cache[1]

    def _lm_head_w(self, weight: np.ndarray):
        """The lm_head weight as a cached torch fp16 tensor [vocab, hidden].

        Kept as fp16 so torch's CPU gemv (fp16 in, fp32 accumulation) can be used directly,
        which halves memory bandwidth against an fp32 cast (~14 vs ~29 ms/step) with
        argmax-identical results (max logit error ~2e-3). The tensor is a zero-copy view of
        the npz array.
        """
        import torch

        return self._cached_cast(
            weight, "_lm_head_w_cache", lambda w: torch.from_numpy(np.ascontiguousarray(w))
        )

    def _lm_head_matmul(self, normed: np.ndarray, host_params: dict) -> np.ndarray:
        """`normed` [.., hidden] against the lm_head; logits [.., vocab]. Torch when present.

        The largest host cost per token, and the ONE place the run path wants torch. Torch's
        CPU gemv takes fp16 in with fp32 accumulation, which halves memory bandwidth against an
        fp32 cast: about 14 ms per step rather than about 29, argmax-identical, maximum logit
        error around 2e-3. So torch stays the fast path wherever it is installed.

        It is not a requirement, though. numpy computes the same product in fp32, and an edge
        target with no torch then runs slower rather than not at all, which is the difference
        between a dependency and an accelerator. numpy is not asked to do it in fp16: it has no
        fp16 GEMM and would upcast internally, paying the same bandwidth as fp32 while looking
        like the cheap path. Both paths CACHE their cast of the weight, because the artifact
        ships it as fp16 and neither of the two per-step figures above includes re-materialising
        [vocab, hidden] once per token.

        A 1-D `normed` goes through the gemv, a 2-D one through the gemm. The two accumulate in
        a different order, by about the same margin as the fp16 lm_head itself (~2e-3), which is
        enough to flip an argmax on a near tie -- so a caller that wants a single sequence to
        sample exactly as it did before batching hands over the one row, not a 1-row matrix.

        Untied models (e.g. Llama-3.1-8B) export a separate "lm_head_weight"; tied models reuse
        "embed_weight" (lm_head == embeddings), so the lookup below covers both.
        """
        tied = "lm_head_weight" not in host_params
        weight = host_params["embed_weight" if tied else "lm_head_weight"]
        try:
            import torch
        except ImportError:
            W = self._cached_cast(
                weight, "_lm_head_w32_cache", lambda w: np.asarray(w, dtype=np.float32)
            )
            return np.asarray(normed, dtype=np.float32) @ W.T
        W = self._lm_head_w(weight)  # cached torch fp16 tensor [vocab, hidden]
        normed_t = torch.from_numpy(np.ascontiguousarray(normed, dtype=np.float16))
        if normed_t.ndim == 1:
            return torch.mv(W, normed_t).numpy().astype(np.float32)
        return torch.matmul(normed_t, W.t()).numpy().astype(np.float32)

    def _final_norm(self, rows: np.ndarray, host_params: dict) -> np.ndarray:
        """The model's final norm, on the host, over the last axis of ``rows`` [.., hidden].

        RMSNorm -- no mean subtraction, no bias -- which is what every decoder in this
        tree wanted until Nemotron. An architecture whose final norm is a full LayerNorm
        overrides THIS rather than compute_logits: the two callers below differ only in
        which rows they select and whether the artifact carries a device head, and a
        subclass that re-implemented them would have to re-derive both. Shapes: a single
        row [hidden] and a block [seq, hidden] both work, since the reduction is over the
        last axis.
        """
        eps = float(host_params["rms_eps"])
        norm_weight = host_params["final_norm_weight"].astype(np.float32)
        return rows / np.sqrt((rows**2).mean(-1, keepdims=True) + eps) * norm_weight

    def compute_logits(
        self,
        device_hidden: np.ndarray,
        host_params: dict,
        position: int = -1,
        *,
        runtime=None,
    ) -> np.ndarray:
        """Final norm (see _final_norm) + lm_head at `position` (default: last) for every batch row.

        device_hidden is the graph's (batch, seq, hidden_pw, 64) output; the result is
        [batch, vocab]. One position serves the whole batch because a lockstep batch is
        left-padded (see BatchLayout), so the row of interest sits at the same slot in every
        real sequence (a filler lane's row there is discarded). A single sequence is row 0 of
        a batch of one, and goes through the same gemv the pre-batching implementation used
        (see `_lm_head_matmul`), so its sampling is unchanged.

        Goes through the device head instead whenever the loaded artifact carries one, which
        is what ``runtime`` is for; it is unused on the host path.
        """
        h = np.asarray(device_hidden, dtype=np.float32)
        if self.has_device_head(runtime):
            row = position if position >= 0 else h.shape[1] + position
            return self._device_head_logits(h[:, row : row + 1], runtime, host_params)[:, 0]
        batch, seq, hidden_pw, lane = h.shape
        rows = h.reshape(batch, seq, hidden_pw * lane)[:, position]  # [batch, hidden]
        normed = self._final_norm(rows, host_params)
        if batch == 1:
            return self._lm_head_matmul(normed[0], host_params).reshape(1, -1)
        return self._lm_head_matmul(normed, host_params)  # [batch, vocab]

    def compute_logits_seq(
        self, device_hidden: np.ndarray, host_params: dict, *, runtime=None
    ) -> np.ndarray:
        """Final norm (see _final_norm) + lm_head at every position of every row; [batch, seq, vocab].

        The all-positions form for teacher-forced (prefill) scoring. Call on a slice of the
        prefill hidden to bound the matmul's memory -- which is batch*seq*vocab, so a caller
        batching N windows should divide its position block by N to hold memory flat.

        Goes through the device head when the artifact has one, as compute_logits does, so a
        decode-vs-prefill comparison keeps measuring the decode path rather than the head's
        quantization.
        """
        h = np.asarray(device_hidden, dtype=np.float32)
        if self.has_device_head(runtime):
            return self._device_head_logits(h, runtime, host_params)
        batch, seq, hidden_pw, lane = h.shape
        rows = h.reshape(batch * seq, hidden_pw * lane)  # [batch*seq, hidden]
        normed = self._final_norm(rows, host_params)
        logits = self._lm_head_matmul(normed, host_params)  # [batch*seq, vocab]
        return logits.reshape(batch, seq, -1)


class UniformDecoderImplementation(DecoderLayerImplementation):
    """A stack of identical layers -- the single-kind (non-hybrid) case.

    Subclasses implement kernels() returning the host kernels plus exactly one
    LayerKernel (the decoder layer); every layer uses that one kind, routing
    through the per-kind machinery with a single-entry kind map.
    """

    @abstractmethod
    def kernels(self) -> list[Kernel]:
        """The ordered kernels: host kernels + exactly one LayerKernel."""

    def _layer_kernel(self) -> "LayerKernel":
        layer = [k for k in self.kernels() if isinstance(k, LayerKernel)]
        if len(layer) != 1:
            raise ValueError(
                f"{type(self).__name__}.kernels() must return exactly one LayerKernel "
                f"(a uniform stack); got {len(layer)}. Use layer_kernels/layer_kinds "
                f"directly for a hybrid stack."
            )
        return layer[0]

    def host_kernels(self) -> list[HostKernel]:
        return [k for k in self.kernels() if isinstance(k, HostKernel)]

    def layer_kernels(self, model_config) -> dict[str, "LayerKernel"]:
        k = self._layer_kernel()
        return {k.name: k}

    def layer_kinds(self, model_config) -> list[str]:
        return [self._layer_kernel().name] * model_config.num_hidden_layers

    def _pipeline_stages(self, kernels, used_kinds, config) -> list[dict]:
        # Preserve the declared kernels() order: embed -> device layer -> lm_head.
        stages = []
        tail = self.tail_kernel(config)
        for k in self.kernels():
            if isinstance(k, HostKernel):
                if tail is not None and k.name == tail.name:  # see _pipeline_stages
                    continue
                stages.append({"name": k.name, "placement": "host", "params": list(k.params)})
            else:  # LayerKernel
                stages.append(
                    {
                        "name": k.name,
                        "placement": "device",
                        "graphs": self._stage_graphs(k, config),
                    }
                )
        return stages + self._tail_stage(config)


# Decoder runtime defaults: sampling and emission (pure helpers). The per-step host INPUTS
# and BatchLayout live in host_inputs, re-exported at the top of this module.


def sample_next_token(
    logits: np.ndarray, temperature: float, top_p: float = 1.0, top_k: int = 0, ids=None
) -> int:
    """Greedy (temperature 0) or top-k / top-p sampling; ``ids``: the logits' token ids."""
    order, probs = token_distribution(logits, temperature, top_p, top_k)
    pick = int(order[np.random.choice(order.size, p=probs)] if temperature else order[0])
    return pick if ids is None else int(np.asarray(ids).reshape(-1)[pick])


def token_distribution(
    logits: np.ndarray, temperature: float, top_p: float = 1.0, top_k: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """The (indices, probabilities) ``sample_next_token`` draws from."""
    logits = np.asarray(logits).astype(np.float32).reshape(-1)
    if temperature == 0:
        return np.array([np.argmax(logits)]), np.ones(1)
    top = np.argpartition(logits, -top_k)[-top_k:] if 0 < top_k < logits.size else None
    order = np.arange(logits.size) if top is None else top
    if top_p < 1.0:
        order = order[np.argsort(logits[order])[::-1]]
    probs = np.exp((logits[order] - logits[order].max()) / temperature)
    probs /= probs.sum()
    if top_p < 1.0:
        keep = min(int(np.searchsorted(np.cumsum(probs), top_p)) + 1, probs.size)
        order, probs = order[:keep], probs[:keep] / probs[:keep].sum()
    return order, probs


def stop_token_ids(tokenizer, config) -> set[int]:
    """The token ids that end a sequence, or none when `config.ignore_eos` asks for every one.

    The full eos set: a model may end a turn with any of several tokens (Qwen3 uses
    <|im_end|> and <|endoftext|>), so config.stop_token_ids is honoured in addition to
    tokenizer.eos_token_id, which is only a single id.
    """
    if config.ignore_eos:
        return set()
    eos_ids = {tokenizer.eos_token_id, *config.stop_token_ids}
    eos_ids.discard(None)
    return eos_ids


def _emit_step(
    step_tokens: Sequence[int], done: list[bool], eos_ids: set[int]
) -> list[int | None]:
    """One decode step's emissions: step_tokens[b], or None if sequence b has stopped.

    Covers the real sequences only -- ``done`` is layout.active long, so the trailing filler
    lanes of step_tokens are dropped here. Retires a sequence in place: done[b] flips True on
    the step b samples an eos, and that eos is reported as None rather than emitted.
    """
    emitted: list[int | None] = []
    for b in range(len(done)):
        if not done[b] and step_tokens[b] in eos_ids:
            done[b] = True
        emitted.append(None if done[b] else step_tokens[b])
    return emitted


def _host_params(bundle: QuantizedModel) -> dict:
    """The {name: np.ndarray} host params (embedding / final-norm + scalars)."""
    params = {
        name: (tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor))
        for name, tensor in bundle.host_tensors.items()
    }
    params.update(bundle.host_scalars)
    return params


_REGISTRY: dict[str, Implementation] = {}


def _check_batch_support(impl: Implementation) -> None:
    """Refuse a `supports_batching` declaration the kernel builder cannot honour.

    The flag is what the compile guard and the driver read; the builder's signature is the
    fact. Checked when the implementation is registered -- at import, so every test run
    exercises it for every implementation in the tree -- rather than on the first batch > 1
    compile of that one implementation. Every layer kernel `kernels()` lists is checked, so a
    stack of several kinds (Domyn Edge's sliding and full layers) is held to it too; an
    implementation that lists none resolves them per model config, and `compile` re-checks the
    builder it uses.
    """
    import inspect

    if not impl.supports_batching:
        return
    if hasattr(impl, "kernels"):
        layer = [k for k in impl.kernels() if isinstance(k, LayerKernel)]
    elif hasattr(impl, "_layer_kernel"):
        layer = [impl._layer_kernel()]
    else:
        return
    for kernel in layer:
        if "batch_size" not in inspect.signature(kernel.build).parameters:
            raise TypeError(
                f"{impl.name!r} declares supports_batching, but its {kernel.name!r} kernel "
                f"builder takes no batch_size, so it can only compile batch-1 graphs. Drop the "
                f"declaration or give the builder the axis."
            )


def register_implementation(impl: Implementation) -> Implementation:
    """Register an implementation instance under its name (idempotent).

    Refuses one whose batch-support declaration its kernels cannot honour: see
    `_check_batch_support`.
    """
    _check_batch_support(impl)
    _REGISTRY[impl.name] = impl
    return impl


#: The kernel modules that register an Implementation, named individually because a family
#: package registers nothing (see models.qwen3).
_BUNDLED_KERNELS = (
    "domyn.metis_impl",
    "domyn_edge.multicore_impl",
    "lfm2.optimized_impl",
    "lfm2vl.text_impl",
    "lfm3.optimized_impl",
    "lfm3vl.text_impl",
    "llama.multicore_impl",
    "llama.naive_impl",
    "llama.optimized_impl",
    "ministral3.text_impl",
    "qwen3.multicore_impl",
    "qwen3.naive_impl",
    "qwen3.optimized_impl",
    "qwen3_5.deltanet_impl",
    "qwen3_5.europa_multicore_impl",
    "qwen3_8.axq_impl",
    "qwen3_6.axq_moe_impl",
    "qwen3vl.text_impl",
    "smolvlm2.multicore_impl",
)

_KERNELS_REGISTERED = False


def register_kernels() -> None:
    """Import the bundled device kernels once, so their registrations run. Idempotent.

    The kernel modules only, never their family package and never the torch reference beside
    it: the run path resolves an implementation by name on a machine that may have no torch
    installed, and a build reaches the reference through `architecture.register_architectures`
    instead. `tests/axscript/llm/test_core_import_boundary.py` holds that line.
    """
    global _KERNELS_REGISTERED
    if _KERNELS_REGISTERED:
        return
    _KERNELS_REGISTERED = True
    for module in _BUNDLED_KERNELS:
        # A family the export leaves out (`export-ignore`: an unreleased model) is absent from
        # a Voyager SDK export and the axelera-zoo wheel, so it is skipped rather than failing
        # every other model's lookup. A family that is present still fails loudly.
        family = module.split(".")[0]
        if importlib.util.find_spec(f".models.{family}", __package__) is None:
            continue
        importlib.import_module(f".models.{module}", __package__)


def _prefill_graph_for(impl, chunk_len, runtime) -> str:
    """The graph that ingests chunks of ``chunk_len``: its width rung when the artifact carries
    one (`prefill_rungs`), else ``impl._prefill_graph_name()``. A function rather than a method
    so an implementation that borrows `ingest_prompt` needs no more hooks than before."""
    rung = prefill_rungs(getattr(runtime, "graph_names", ())).get(chunk_len)
    return rung or impl._prefill_graph_name()


def prefill_rungs(names) -> dict[int, str]:
    """The prefill width rungs among graph or phase ``names``, as {width: name}, narrowest first.

    A rung ``prefill_r<W>`` is the prefill builder compiled for W query rows. An artifact may
    carry several beside its ``prefill`` graph, so a short prompt runs a narrow call instead of
    a full-width one (see `DecoderLayerImplementation.select_prefill`).
    """
    rungs = {}
    for name in names:
        base, rows = split_rows_phase(name)
        if base == "prefill" and rows is not None:
            rungs[rows] = name
    return dict(sorted(rungs.items()))


def batch_refusal(impl, prefill_batch_size: int, decode_batch_size: int) -> str | None:
    """Why ``impl`` cannot build these batches, or None.

    For the doors (build, the report's sweep) to call before calibration: the compile would
    refuse the same batches, but only after the model was quantized, once per size."""
    if max(prefill_batch_size, decode_batch_size) > 1 and not impl.supports_batching:
        return (
            f"implementation {impl.name!r} cannot carry a batch axis (supports_batching is "
            f"off), so a batch of {max(prefill_batch_size, decode_batch_size)} cannot be built"
        )
    if prefill_batch_size > 1 and not impl.batched_prefill:
        return (
            f"implementation {impl.name!r} prefills one row at a time, so its batch is a split "
            f"build: --prefill-batch-size 1 --decode-batch-size {decode_batch_size} (axzoo "
            f"report: --batch-size {decode_batch_size} --split-batch)"
        )
    return None


def fit_prefill_chunk(config):
    """`config`, its chunk narrowed in place so one prefill call carries at most the
    implementation's `max_prefill_rows`: `max_prefill_rows // prefill_batch_size` for a batched
    prefill (a uniform build), rounded down to a power of two, the card's chunk otherwise. A split build prefills one sequence a
    call and keeps it. The chunk is a compile parameter recorded in pipeline.json, which the run
    path follows, so the narrowed chunk is the one every reader of the artifact sees."""
    import logging

    # Batch 1 first, without a registry lookup: every door call passes through here, and a
    # door test's stand-in config names no registered implementation.
    batch, chunk = int(getattr(config, "prefill_batch_size", 1)), config.chunk_len
    if batch == 1 or chunk is None:
        return config
    cap = getattr(get_implementation(config.implementation), "max_prefill_rows", None)
    if cap is None or batch * chunk <= cap:
        return config
    # The largest power of two within cap // batch: it divides every power-of-two context a card
    # declares, where cap // batch itself may divide none (128 // 3 = 42).
    fitted = 1 << ((cap // batch).bit_length() - 1) if cap // batch else 0
    if fitted < 1:
        raise ValueError(
            f"a prefill batch of {batch} exceeds the {cap} rows one {config.implementation!r} "
            f"prefill call holds"
        )
    logging.getLogger(__name__).info(
        "prefill chunk %d -> %d: %d sequences per call, at most %d rows (%s)",
        chunk,
        fitted,
        batch,
        cap,
        config.implementation,
    )
    config.chunk_len = fitted
    # A per-size table re-derives chunk_len on every `replace`; drop it as a typed --chunk-len
    # does, or the next replace would undo the narrowing.
    if getattr(config, "chunk_lens", None) is not None:
        config.chunk_lens = None
    return config


def alto_runs_two_plane_weights() -> bool:
    """Whether the installed ALTO's core SDPA takes ``two_plane_weights``: read off the
    function's signature, so it follows the compiler that is installed, whatever its version."""
    try:
        from axelera.compiler.alto import axol
        import axelera.compiler.alto.axol.core  # noqa: F401
    except ImportError:
        return False
    return (
        "two_plane_weights" in inspect.signature(axol.core.scaled_dot_product_attention).parameters
    )


def get_implementation(name: str) -> Implementation:
    register_kernels()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown implementation {name!r}; registered: {sorted(_REGISTRY)}"
        ) from None


def codegen_phase_worker(impl_name, arch_name, model_config_dict, config, kind, phase, kv_span):
    """Process-pool entry point: compile one (kind, phase, kv_span) device kernel in a fresh
    process. TVM codegen is not safe to run concurrently in-process. Args are picklable
    (names, a config dict, the GenerationConfig dataclass); returns (graph_name, kind,
    model.json, model.atex), the two paths as strings. Used by --parallel."""
    # Lazy import: avoids the architecture <-> implementation cycle at module import; relative so
    # it works whatever absolute package name this was launched under.
    from .models.architecture import get_architecture

    # A fresh worker process has an empty registry; the two lookups below fill their own.

    impl = get_implementation(impl_name)
    model_config = get_architecture(arch_name).config_from_dict(model_config_dict)
    kernel = impl.kernels_by_kind(model_config, config)[kind]
    model_json, atex = impl._compile_phase(kernel, model_config, config, phase, kv_span)
    graph_name = bucket_graph_name(phase, kv_span, config.context_len)
    return (graph_name, kind, str(model_json), str(atex))


def codegen_job(inputs, *, impl_name, arch_name, mc_dict, config, kind, phase, kv_span):
    """scheduler.Job adapter for codegen_phase_worker: a picklable callable taking the
    scheduler's (here unused) inputs dict, with everything else bound via functools.partial
    so the spawn process pool can ship it. See evaluation.scheduler / EvalContext.prepare."""
    return codegen_phase_worker(impl_name, arch_name, mc_dict, config, kind, phase, kv_span)
