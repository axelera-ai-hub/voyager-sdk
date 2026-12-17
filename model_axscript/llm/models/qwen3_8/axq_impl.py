# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""AxQ8 implementation of the Qwen3.5 hybrid stack, four layers per kernel (block.py)."""

from dataclasses import dataclass
from weakref import WeakKeyDictionary

import numpy as np

from ...graph_descriptor import OUTPUT_TENSOR, fused_graph_name, rows_phase
from ...host_inputs import (
    BatchLayout,
    make_seq_pos,
    make_state_scale,
    make_state_slot,
    make_token_mask,
)
from ...implementation import LayerKernel, register_implementation
from ..multicore_layer import PWORD
from ..qwen3_5.europa_multicore_impl import Qwen3_5EuropaMulticoreImplementation
from .axq_full_attention_impl import axq_full_attention_layer_buffers
from .axq_linear_attention_impl import axq_linear_attention_layer_buffers
from .block import VERIFY_ROWS, DenseMLP


class Qwen3_8AxQImplementation(Qwen3_5EuropaMulticoreImplementation):
    """Qwen3.5's hybrid spine with AxQ8 layers."""

    name = "qwen3.8-europa-axq"
    architecture = "qwen3.8-axq8"

    #: The AxQ8 device head (axq_head.py).
    provides_device_head = True

    #: A split build (prefill 1, decode N): the block decodes N sequences' rows through one
    #: weight stream, each on its own row of the state tables (block.py, ``cache_rows``). A
    #: batched build has no MTP graphs: a verify, a draft and a commit are one sequence's turn.
    supports_batching = True
    #: The prefill is one row's (``prefill_slot{r}``): a uniform batch is refused at the door.
    batched_prefill = False

    #: The channel mixer of every layer (block.py) and each layer kind's constant binder.
    mlp = DenseMLP()
    kind_buffers = {
        "linear_attention": axq_linear_attention_layer_buffers,
        "full_attention": axq_full_attention_layer_buffers,
    }

    #: Layers per kernel launch: the n x [DeltaNet x3, attention] stack as n calls a token.
    layers_per_kernel = 4

    #: The AxQ deltanet kernel gates its carried state with a per-call state_scale (0.0 at a
    #: sequence start), the way LFM2's conv mixer does -- the W8A8 qwen3.5 stack has no such
    #: input, so this is added to the inherited set rather than inherited.
    #: A verify also reads its DeltaNet state slot and its attention undo row (MTP).
    shared_inputs = Qwen3_5EuropaMulticoreImplementation.shared_inputs | {
        "state_scale",
        "state_slot",
        "undo_slot",
    }
    #: ...which zeroes both carried states on every PREFILL call at position 0 (in decode it
    #: scales only the conv window; recurrent_state is read unscaled). prefill_starts_sequences
    #: keeps generation and ingest_prompt on that path, so the host-side device reset the W8A8
    #: parent needs would only add a round trip (and, where the runtime has no native reset, a
    #: release + reload of a multi-GB artifact). A decode from position 0 with no prefill --
    #: decode_prefill_consistency's decode leg -- resets through prefill_starts_sequences.
    sequential_state = False

    #: No replay: causal_conv1d takes token_mask here and sources its carried window from
    #: the last K-1 REAL timesteps, so the host has nothing to line up. The replay it
    #: replaces was correct for layer 0 alone -- its slots sit past the live length, so the
    #: mixer masks them and every later layer inherited a window of masked outputs (layer 1
    #: measured 1.01e-01 from the decode reference against 7.4e-03 for a full chunk; the
    #: runtime offset gives 6.3e-03). It also could not fix pad < K-1 at all, where the
    #: replay's destination overlaps live tokens.
    conv_window_replay = 0

    #: A padded 128-row chunk costs about as much as 128 // 32 = 4 decode steps.
    padded_chunk_breakeven_ratio = 32
    #: Only a prefill chunk at slot 0 clears the KV cache past the live end
    #: (``axq_vzero_tail_rvv``), and decode reads a previous sequence's V through the 255-grid
    #: offset where it is not zero.
    prefill_starts_sequences = True

    def _rows_mask_inputs(self, positions, host_params, context_len: int) -> dict:
        """Row b's query position, for its own causal prefix (axq_sdpa's per-row positions)."""
        from ...host_inputs import make_mask_query_positions

        pos = np.asarray(positions, dtype=np.int64).reshape(-1)
        return {
            "attn_mask_positions": make_mask_query_positions(pos).reshape(pos.size, 1, 2, PWORD)
        }

    @staticmethod
    def _batched(config) -> bool:
        """A batched build: its decode carries several sequences, and no MTP graphs."""
        return int(getattr(config, "decode_batch_size", 1)) > 1

    def _with_row_phases(self, model_config, config):
        return config if self._batched(config) else super()._with_row_phases(model_config, config)

    def _extra_kernels(self, model_config, config):
        if self._batched(config):  # the front and the tails, no drafter
            return self._chain_kernels(config)
        return super()._extra_kernels(model_config, config)

    def _bound_once_graphs(self, kernel, bundle, specs, config):
        from .block import MTP

        if kernel is not None and kernel.name == MTP and self._batched(config):
            return []
        return super()._bound_once_graphs(kernel, bundle, specs, config)

    def _mixer_state_inputs(self, base_position: int, n_real: int) -> dict:
        # A verify right after a prefill: its state in slot 0, nothing of a previous one to undo.
        return {
            "state_scale": make_state_scale(base_position),
            "state_slot": make_state_slot(0),
            "undo_slot": make_state_slot(-1),
        }

    def tail_kernel(self, config):
        if not self.uses_device_head(config):
            return None
        from axelera.compiler.alto.compiler.config import SyncMode

        from ..lm_head_kernel import LM_HEAD_KIND
        from .axq_head import axq_lm_head_buffers, make_axq_lm_head_kernel

        return LayerKernel(
            LM_HEAD_KIND,
            build=make_axq_lm_head_kernel,
            layer_buffers=axq_lm_head_buffers,
            phases=("decode", *self._verify),
            enable_buffer_promotion=True,
            auto_sync_mode=SyncMode.SOFTWARE,
        )

    def front_kernel(self, config):
        from axelera.compiler.alto.compiler.config import SyncMode

        from .axq_embedding import axq_embedding_buffers, make_axq_embedding_kernel

        return LayerKernel(
            "embedding",
            build=make_axq_embedding_kernel,
            layer_buffers=axq_embedding_buffers,
            phases=("prefill", "decode", *self._verify, *self._drafts, *self._ingest),
            auto_sync_mode=SyncMode.SOFTWARE,
        )

    def sampler_kernel(self, config):
        from axelera.compiler.alto.compiler.config import SyncMode

        from .axq_head import TOPK_KIND, make_axq_topk_kernel

        return LayerKernel(
            TOPK_KIND,
            build=make_axq_topk_kernel,
            layer_buffers=_no_buffers,
            phases=("decode", *self._verify, *self._drafts),
            auto_sync_mode=SyncMode.SOFTWARE,
        )

    def _groups(self, model_config) -> list[tuple]:
        n, g = model_config.num_hidden_layers, self.layers_per_kernel
        if n % g:
            raise ValueError(f"{n} layers do not split into blocks of {g}")
        return [tuple(model_config.layer_type(i) for i in range(b, b + g)) for b in range(0, n, g)]

    @staticmethod
    def _block_kind(kinds) -> str:
        return "blk_" + "".join("a" if k == "full_attention" else "d" for k in kinds)

    def layer_kernels(self, model_config) -> dict[str, LayerKernel]:
        from functools import partial

        from axelera.compiler.alto.compiler.config import SyncMode

        from .block import make_block_kernel

        # One rope table pair serves q and k; the cache also holds K scales and V column sums.
        inputs = {
            "linear_attention": frozenset({"token_mask", "state_scale"}),
            "full_attention": self.shared_inputs - {"state_scale", "k_rope_cos", "k_rope_sin"},
        }
        state = {
            "linear_attention": frozenset({"recurrent_state", "conv_state"}),
            "full_attention": frozenset({"k_out", "v_out", "ks_out", "vsum_out"}),
        }
        verify = self.verify_phases(model_config)
        if verify:  # the DeltaNet slot input and the attention V-sum undo
            inputs["linear_attention"] |= {"state_slot"}
            state["full_attention"] |= {"vsum_undo"}
        out = {}
        for kinds in dict.fromkeys(self._groups(model_config)):
            name = self._block_kind(kinds)
            # SOFTWARE sync: InjectHWTokens mis-orders kernels that mix core participant sets.
            out[name] = LayerKernel(
                name,
                build=partial(
                    make_block_kernel,
                    kinds=kinds,
                    mlp=self.mlp,
                    state_slots=max(self.verify_rows) if verify else 1,
                ),
                layer_buffers=partial(_block_buffers, binders=self.kind_buffers),
                phases=("prefill", "decode", *verify, *(self._commit if verify else ())),
                shared_inputs=frozenset().union(*(inputs[k] for k in kinds)),
                state=frozenset().union(*(state[k] for k in kinds)),
                state_views={
                    "state_slots": "recurrent_state",
                    "conv_slots": "conv_state",
                    "state_src": "recurrent_state",
                    "conv_src": "conv_state",
                },
                enable_buffer_promotion=True,
                auto_sync_mode=SyncMode.SOFTWARE,
            )
        return out

    #: Rows of the verify graphs (k + 1 for k drafts) when the checkpoint ships an MTP.
    verify_rows = (3, 4, 5)
    #: Rows of an MTP prompt chunk.
    chunk_rows = 64

    @property
    def _verify(self) -> tuple[str, ...]:
        return tuple(rows_phase("verify", r) for r in self.verify_rows)

    @property
    def _drafts(self) -> tuple[str, ...]:
        """A draft call rewinds to the last accepted row: 2 .. R + 1 rows."""
        return tuple(rows_phase("mtp", r) for r in range(2, max(self.verify_rows, default=0) + 2))

    @property
    def _commit(self) -> tuple[str, ...]:
        """Moves a verify's kept row into slot 0, where decode and prefill continue."""
        return (rows_phase("commit", max(self.verify_rows)),) if self.verify_rows else ()

    @property
    def _ingest(self) -> tuple[str, ...]:
        """The MTP over a prompt's rows, ``chunk_rows`` at a time."""
        return (rows_phase("mtp", self.chunk_rows),) if self.verify_rows else ()

    def verify_phases(self, model_config) -> tuple[str, ...]:
        return self._verify if model_config.mtp_num_hidden_layers else ()

    def row_phases(self, model_config) -> tuple[str, ...]:
        verify = self.verify_phases(model_config)
        return (*verify, *self._commit, *self._drafts, *self._ingest) if verify else ()

    def mtp_kernel(self, model_config) -> LayerKernel | None:
        """The MTP drafter over 2..R+1 rows: a catch-up rewinds to the last accepted row."""
        from functools import partial

        from axelera.compiler.alto.compiler.config import SyncMode

        from .axq_full_attention_impl import axq_mtp_buffers
        from .block import MTP, make_block_kernel

        if not self.verify_phases(model_config):
            return None
        return LayerKernel(
            MTP,
            build=partial(make_block_kernel, kinds=(MTP,), mlp=self.mlp),
            layer_buffers=axq_mtp_buffers,
            phases=(*self._drafts, *self._ingest),
            state=frozenset({"k_out", "v_out", "ks_out", "vsum_out", "vsum_undo"}),
            enable_buffer_promotion=True,
            auto_sync_mode=SyncMode.SOFTWARE,
            unique_output_pools=True,
        )

    def layer_kinds(self, model_config) -> list[str]:
        return [self._block_kind(g) for g in self._groups(model_config) for _ in g]

    def _chained(self, runtime, graph: str, *tails: str) -> str | None:
        """``graph`` with ``tails`` fused on, if the artifact has it and the head is in use."""
        for tail in tails:
            graph = fused_graph_name(graph, tail)
        found = graph in getattr(runtime, "graph_names", ())
        return graph if found and self.has_device_head(runtime) else None

    def decode_step(self, runtime, host_params, token_ids, slot, layout, context_len):
        """One decode step, fused with the head."""
        from ..lm_head_kernel import LM_HEAD_KIND

        graph = self._decode_graph_name()
        inputs = self._batch_step_inputs(host_params, token_ids, slot, layout, context_len)
        if fused := self._chained(runtime, graph, LM_HEAD_KIND):
            return np.asarray(runtime.run(fused, inputs), dtype=np.float32).reshape(
                layout.batch_size, -1
            )
        return self.compute_logits(runtime.run(graph, inputs), host_params, runtime=runtime)

    def decode_candidates(self, runtime, host_params, token_ids, slot, layout, context_len):
        """The step's TOPK best (logits, ids) from the device sampler (else `decode_step`)."""
        from ..lm_head_kernel import LM_HEAD_KIND
        from .axq_head import TOPK_KIND, split_topk

        graph = self._decode_graph_name()
        if fused := self._chained(runtime, graph, LM_HEAD_KIND, TOPK_KIND):
            inputs = self._batch_step_inputs(host_params, token_ids, slot, layout, context_len)
            return split_topk(runtime.run(fused, inputs), 1)
        return super().decode_candidates(
            runtime, host_params, token_ids, slot, layout, context_len
        )

    def prompt_candidates(self, runtime, host_params, hidden, row):
        from ..lm_head_kernel import LM_HEAD_INPUT, LM_HEAD_KIND
        from .axq_head import TOPK_KIND, split_topk

        if graph := self._chained(runtime, LM_HEAD_KIND, TOPK_KIND):
            h = np.ascontiguousarray(np.asarray(hidden, np.float32)[:, [row]])
            return split_topk(runtime.run(graph, {LM_HEAD_INPUT: h}), 1)
        return super().prompt_candidates(runtime, host_params, hidden, row)

    def check_sampling(self, runtime, temperature, top_k) -> None:
        """The device sampler keeps a step's TOPK best tokens (top_p only trims what top_k
        kept): a turn it serves samples with 1 <= top_k <= TOPK."""
        from ..lm_head_kernel import LM_HEAD_KIND
        from .axq_head import TOPK, TOPK_KIND

        if temperature <= 0 or 0 < top_k <= TOPK:
            return
        sampler = (self._decode_graph_name(), LM_HEAD_KIND, TOPK_KIND), (LM_HEAD_KIND, TOPK_KIND)
        if self.row_graphs(runtime, "verify") or any(self._chained(runtime, *g) for g in sampler):
            raise ValueError(
                f"the device sampler keeps a step's {TOPK} best tokens: sampling "
                f"needs 1 <= top_k <= {TOPK}, got top_k {top_k}"
            )

    def generate_batch_token_ids(
        self, runtime, tokenizer, prompts, config, *, host_params, base_position=0, timing=None
    ):
        """One sequence through the MTP graphs when the artifact has them, else the plain loop."""
        from ...implementation import stop_token_ids
        from ...mtp_speculative import Conversation, Sampling, mtp_generate

        self.check_sampling(runtime, config.temperature, config.top_k)
        ids = None
        if len(prompts) == 1:
            p = prompts[0]
            p = tokenizer(p, return_tensors="np").input_ids[0] if isinstance(p, str) else p
            ids = [int(t) for t in np.asarray(p).reshape(-1)]
        conversation = _CONVERSATIONS.pop(runtime, None) or Conversation()
        art = MTPArtifact(self, runtime, host_params, config.context_len, config.chunk_len, timing)
        if (
            ids is None
            or len(ids) + conversation.resumes(base_position) < 2
            or not all(art.graphs.values())
        ):
            yield from super().generate_batch_token_ids(
                runtime,
                tokenizer,
                prompts,
                config,
                host_params=host_params,
                base_position=base_position,
                timing=timing,
            )
            return
        budget = config.context_len - base_position - len(ids)
        if config.max_new_tokens is not None:
            budget = min(budget, config.max_new_tokens)
        _CONVERSATIONS[runtime] = conversation
        sampling = Sampling(config.temperature, config.top_p, config.top_k)
        try:
            for tok in mtp_generate(
                art,
                art,
                ids,
                max_new_tokens=budget,
                eos=stop_token_ids(tokenizer, config),
                sampling=sampling,
                base=base_position,
                conversation=conversation,
            ):
                yield [tok]
        except BaseException as stop:
            if not isinstance(stop, GeneratorExit):  # the next turn resumes nothing of it
                _CONVERSATIONS.pop(runtime, None)
            raise

    def row_graphs(self, runtime, base: str) -> dict[int, str]:
        """``{R: name}`` of the loaded ``<base>_r<R>`` graphs, fused with their tails:
        ``verify`` the head and the sampler, ``mtp`` the sampler."""
        from ..lm_head_kernel import LM_HEAD_KIND
        from .axq_head import TOPK_KIND

        tails = {"verify": (LM_HEAD_KIND, TOPK_KIND), "mtp": (TOPK_KIND,)}.get(base, ())
        names = set(getattr(runtime, "graph_names", ()))
        found = {}
        for r in range(1, self.chunk_rows + 1):
            name = rows_phase(base, r)
            for tail in tails if r <= VERIFY_ROWS else ():
                name = fused_graph_name(name, tail)
            if name in names:
                found[r] = name
        return found


@dataclass
class MTPArtifact:
    """A Qwen3.8 artifact's graphs as mtp_generate's ``target`` and ``mtp``. A candidate set
    is a row's TOPK best logits and their token ids."""

    impl: Qwen3_8AxQImplementation
    runtime: object
    host_params: dict
    context_len: int
    chunk_len: int | None = None
    timing: object = None  #: the plain loop's RunStats prefill sink
    layout: object = None

    def __post_init__(self):
        self.graphs = {
            b: self.impl.row_graphs(self.runtime, b) for b in ("verify", "mtp", "commit")
        }
        #: The verify and the draft row counts (a draft's widest is a prompt chunk).
        self.rows, self.draft_rows = tuple(self.graphs["verify"]), tuple(self.graphs["mtp"])

    def prefill(self, prompt, base):
        """The prompt at cache slots ``base..``: its candidates and every row's final-normed
        hidden; the recurrent states land in slot 0."""
        self.layout = BatchLayout.from_prompts([prompt], 1, base_slot=base)
        kept = []
        values, ids, _ = self.impl.prefill_candidates(
            self.runtime,
            self.host_params,
            self.layout,
            self.context_len,
            self.chunk_len,
            self.timing,
            keep_hidden=kept,
        )
        rows = np.concatenate(kept, 1).reshape(self.layout.padded_length, -1)
        return (values[0], ids[0]), self.impl._final_norm(rows, self.host_params)

    def verify(self, tokens, pos, state_slot, undo_slot):
        """Rows for ``tokens`` at ``pos..``: each row's candidates and final-normed hidden. The
        recurrent states come from slot ``state_slot`` and row r's go to slot r; the attention
        drops the previous verify's rows from ``undo_slot`` on (-1: none)."""
        (values, ids), rows = self._run(
            self.graphs["verify"][len(tokens)],
            self._inputs(tokens, pos, undo_slot) | {"state_slot": make_state_slot(state_slot)},
        )
        return list(zip(values, ids)), self.impl._final_norm(rows, self.host_params)

    def commit(self, state_slot, undo_slot, pos):
        """Slot ``state_slot`` to slot 0 and the rows from ``undo_slot`` (at ``pos``) dropped,
        where decode and prefill continue."""
        (graph,) = self.graphs["commit"].values()
        hidden = self.host_params["final_norm_weight"].size
        self.runtime.run(
            graph,
            {
                "inputs_embeds": np.zeros((1, 1, hidden // PWORD, PWORD), np.float32),
                "state_slot": make_state_slot(state_slot),
                "undo_slot": make_state_slot(undo_slot),
                "seq_pos": make_seq_pos(pos),
                "token_mask": make_token_mask(0, 1),
            },
        )

    def step(self, token, pos):
        """One plain decode step's candidates (state in slot 0)."""
        values, ids = self.impl.decode_candidates(
            self.runtime, self.host_params, [token], pos, self.layout, self.context_len
        )
        return values[0], ids[0]

    def ingest(self, tokens, hidden, pos):
        """The MTP's KV over a prompt chunk of rows at ``pos..``: no draft, no undo."""
        self.runtime.run(self.graphs["mtp"][len(tokens)], self._inputs(tokens, pos, -1, hidden))

    def draft(self, tokens, hidden, pos, undo_slot):
        """MTP rows (embedding of ``tokens[i]``, ``hidden[i]``) at ``pos..``, the previous
        call's rows from ``undo_slot`` on dropped first: the last row's candidates and normed
        output."""
        (values, ids), out = self._run(
            self.graphs["mtp"][len(tokens)], self._inputs(tokens, pos, undo_slot, hidden)
        )
        norm = out[0] / np.sqrt((out[0] ** 2).mean() + float(self.host_params["rms_eps"]))
        return (values[0], ids[0]), norm * self.host_params["mtp_norm_weight"]

    def _inputs(self, tokens, pos, undo_slot, hidden=None):
        n = len(tokens)
        inputs = self.impl._batch_inputs(
            self.host_params,
            self.layout,
            np.arange(pos, pos + n),
            self.context_len,
            pos,
            ids=[np.asarray(tokens, np.int64)],
        ) | {"undo_slot": make_state_slot(undo_slot)}
        if hidden is not None:
            inputs["hidden_states"] = np.asarray(hidden, np.float32).reshape(1, n, -1, PWORD)
        return inputs

    def _run(self, graph, inputs):
        """(TOPK best values and ids per row, the graph's other output as rows)."""
        from .axq_head import TOPK, split_topk

        outs = dict(zip(self.runtime.output_names(graph), self.runtime.run(graph, inputs)))
        top = outs.pop(OUTPUT_TENSOR)
        (rows,) = outs.values()
        rows = np.asarray(rows, np.float32)
        return split_topk(top, top.size // (2 * TOPK)), rows.reshape(rows.shape[1], -1)


#: Each runtime's MTP side of the conversation its cache holds (mtp_speculative.Conversation).
_CONVERSATIONS: WeakKeyDictionary = WeakKeyDictionary()


def _no_buffers(bundle, spec, layer):
    return {}


def _block_buffers(bundle, spec, layer, *, binders):
    """A block sub-layer's constants, by THAT layer's kind."""
    full = (layer + 1) % int(bundle.config["full_attention_interval"]) == 0
    return binders["full_attention" if full else "linear_attention"](bundle, spec, layer)


register_implementation(Qwen3_8AxQImplementation())
__all__ = ["Qwen3_8AxQImplementation"]
