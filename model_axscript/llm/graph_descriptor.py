# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Author the runtime model.json via the production render_graph_model.

Builds the codegen axelera.codegen.axmodel_graph descriptor (the
MultiGraphFormat schema) and lets render_graph_model render the ATEX,
lay out pools, compile the ELF, and emit the manifest. The LLM is expressed as one
KernelCall per decoder layer (or per group of layers a stacked kernel runs in one
call); each layer names the kernel for its kind (the
structural layer type — e.g. "full_attn" vs "deltanet"). A uniform stack is just
the degenerate case of a single kind. Per-layer constants + each layer's
persistent state are phase-independent shared_tensors.

Two descriptor contracts (validated by the engine):
  * a kernel's arguments must be ordered as axr_model.inputs + outputs and
    match each IO's dtype + byte size (validated positionally), so we render the
    ATEX here to read that canonical order;
  * each per-layer KernelCall binds those IO, in the same order, to the
    layer's concrete tensor names.

The kernel symbol in the descriptor is "{phase}_{kind}" — unique across the
merged source even when one kind appears in several phases (decode + prefill) or
several kinds appear in one phase (a hybrid stack).
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import shutil
from typing import Sequence
import zipfile

from ..shared.artifact_contract import (  # noqa: F401 (re-exports)
    rows_phase,
    split_bucket,
    split_rows_phase,
    width_graph_name,
)

# Logical IO names (_<n> suffix stripped) that are host-supplied each step.
DEFAULT_SHARED_INPUTS = frozenset(
    {"attn_mask", "seq_pos", "q_rope_cos", "q_rope_sin", "k_rope_cos", "k_rope_sin"}
)
# Activations threaded layer-to-layer (the previous layer's output).
DEFAULT_THREADED_INPUTS = frozenset({"hidden_states", "residual_in"})
# Persistent per-layer KV-cache buffers (read + written in place).
DEFAULT_KV_CACHE = frozenset({"k_out", "v_out"})

# The graph-input tensor the host seeds with token embeddings (layer 0's input).
EMBED_TENSOR = "inputs_embeds"
# The graph-output tensor (the final layer's hidden state).
OUTPUT_TENSOR = "output"
# The ping-ponged activation spine. Two slots is both enough at any depth (the buffer is live
# only from L's write to L+1's read) and the minimum (one would alias a call's read and write).
SPINE_TENSORS = ("hidden_a", "hidden_b")

_DESCRIPTOR_VERSION = 1


@dataclass(frozen=True)
class OneCallGraph:
    """A graph of one kernel call beside the layer stack (the head and its sampler, a front, a
    draft), where the stack calls each layer kind's kernel once per group of layers: no spine
    slot, and no ``_L{layer}`` suffix on its constants, there being one of each."""

    kind: str  #: kernel kind, and the graph name the runtime invokes
    phase: str  #: the compiled (phase, kind) whose atex backs this graph
    buffers: dict  #: logical -> packed constant tensor
    #: Persistent buffers of a draft graph (the MTP's own KV), as "<kind>_<logical>".
    state: frozenset = frozenset()


@dataclass(frozen=True)
class KindContract:
    """The per-kind IO contract the descriptor classifies against.

    shared_inputs: logical IO this kind consumes from the host each step (a
    full-attention layer needs rope + mask + seq_pos; a deltanet layer needs
    none of them). state: this kind's persistent per-layer buffers (a KV cache,
    or a deltanet recurrent/conv state) — codegen-allocated, one per layer.
    """

    shared_inputs: frozenset = field(default_factory=frozenset)
    state: frozenset = field(default_factory=frozenset)
    #: State logicals bound to another state tensor (see LayerKernel.state_views).
    state_views: dict = field(default_factory=dict)
    #: Logical IO the host supplies PER LAYER rather than once for the whole stack: the
    #: tensor is named "<logical>_L<layer>", so one kind can sit at several layers, each
    #: reading its own host buffer (Qwen3-VL's DeepStack adds — one vision feature map
    #: per injected layer). Takes precedence over shared_inputs for the same name.
    per_layer_inputs: frozenset = field(default_factory=frozenset)
    #: Host tensor a shared input binds to when it is not the logical's own name, so two
    #: kinds can run one kernel against different host tables (LFM3's sliding-window layers
    #: read their own band mask and RoPE tables). A logical not listed binds by its name.
    input_aliases: dict = field(default_factory=dict)
    #: This kind READS the activation spine without advancing it: its output is a graph
    #: output of its own ("output_L<layer>") and the next layer consumes the same
    #: activation this one did — a branch off the trunk, not a link in it (Qwen3-VL's
    #: DeepStack mergers, which read a mid-tower hidden state and emit an extra
    #: image-feature output).
    tap: bool = False


def fused_graph_name(phase: str, tail_kind: str) -> str:
    """The graph that runs ``phase``'s layer stack and the tail in one device call (graphs
    and kernel symbols are separate namespaces, so it may coincide with kind_symbol)."""
    return f"{phase}_{tail_kind}"


def kind_symbol(phase: str, kind: str) -> str:
    """The kernel symbol for a (phase, kind): unique across the merged source."""
    return f"{phase}_{kind}"


_KERNEL_TAG: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "kernel_tag", default=None
)


@contextlib.contextmanager
def kernel_tag(tag: str | None):
    """Build a kernel under its ``kind_symbol``, for ops whose C names it must suffix."""
    tok = _KERNEL_TAG.set(tag)
    try:
        yield
    finally:
        _KERNEL_TAG.reset(tok)


def current_kernel_tag() -> str | None:
    return _KERNEL_TAG.get()


def compile_alto_artifact(mod, alto_config, kernel_name: str) -> tuple[Path, Path]:
    """Compile with the backend ``alto_config.target_control_ir`` selects.

    Returns (model.json, the artifact author_graph_model consumes): the ATEX archive, or under
    ControlIR the model.json itself. ``kernel_name`` names the ControlIR kernel's C entry
    points, which must stay unique once a graph merges every kernel into one unit, so callers
    pass the kernel's ``kind_symbol``.
    """
    from axelera.compiler.alto.compiler.config import Target
    from axelera.compiler.alto.compiler.conversions.ctrl_outlining import set_ctrl_kernel_name
    from axelera.compiler.alto.compiler.ctrl_driver import compile as ctrl_compile
    from axelera.compiler.alto.compiler.driver import compile as atex_compile

    out_dir = Path(alto_config.output_dir)
    if alto_config.target_control_ir:
        if alto_config.target is not Target.DEVICE:
            raise ValueError(
                "The simulator runs a single-core, single-kernel model, which a ControlIR graph "
                "model is not. Compile the graph with target='device'."
            )
        ctrl_compile(set_ctrl_kernel_name(mod, kernel_name), alto_config)
        artifact_name = "model.json"
    else:
        atex_compile(mod, alto_config)
        artifact_name = "model.atex"
    model_jsons = sorted(out_dir.rglob("model.json"))
    artifacts = sorted(out_dir.rglob(artifact_name))
    if not model_jsons or not artifacts:
        raise RuntimeError(f"compile produced no model.json/{artifact_name} under {out_dir}")
    return model_jsons[0], artifacts[0]


def _strip_index(name: str) -> str:
    return re.sub(r"_\d+$", "", name)


def sublayer_tag(j: int) -> str:
    """The suffix an N-layer kernel gives sub-layer ``j``'s per-layer buffers.

    ``__l`` followed by digits is therefore reserved at the end of a kernel IO name:
    ``split_sublayer`` reads any such name as a tagged sub-layer buffer.
    """
    return f"__l{j}"


def split_sublayer(logical: str) -> tuple[str, int | None]:
    """(base name, sub-layer) of a kernel IO name.

    A kernel that runs N consecutive layers per call (``layers_per_kernel``)
    declares each sub-layer's per-layer buffers as ``<name>`` + ``sublayer_tag(j)``; an
    untagged name is shared by the call (host inputs, the spine).
    """
    m = re.fullmatch(r"(.+)__l(\d+)", logical)
    return (m.group(1), int(m.group(2))) if m else (logical, None)


def per_layer_spec(spec: dict) -> dict:
    """The packer's per-layer view of a kernel's buffer spec: an N-layer kernel declares
    every per-layer buffer once per sub-layer, all with one shape, and the packer binds one
    layer at a time under the base names."""
    by_base: dict[str, dict] = {}
    for name, entry in spec.items():
        by_base.setdefault(split_sublayer(name)[0], {})[name] = entry
    for base, entries in by_base.items():
        if len(set(entries.values())) != 1:
            raise ValueError(f"sub-layers declare {base!r} differently: {entries}")
    return {base: next(iter(entries.values())) for base, entries in by_base.items()}


def group_size(names) -> int:
    """Layers one call of a kernel runs: 1 + the highest sub-layer tag among its IO names."""
    subs = (split_sublayer(name)[1] for name in names)
    return 1 + max((sub for sub in subs if sub is not None), default=0)


# The region a kernel names for a pool it does not pin: the renderer's own default, so the
# descriptor leaves the field out.
_UNPINNED_MEMORY = "ddr"


def _kernel_decl(sym: str, io: list, artifact_name: str = "model.atex") -> dict:
    """A kernel declaration: its arguments are the rendered IO in canonical order.

    The engine validates arguments positionally by dtype + byte size, so the declared
    "input" type is a placeholder the per-call binding overrides.
    """
    return {
        "path": f"compiled_artifacts/{sym}/{artifact_name}",
        "arguments": [
            {"name": logical, "tensor": {"type": "input", "shape": list(shape), "dtype": dtype}}
            for shape, dtype, logical, _ in io
        ],
    }


def _blob_bytes(tensor) -> bytes:
    arr = tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else tensor
    return arr.tobytes()


def _write_blob(path: Path, tensor) -> None:
    path.write_bytes(_blob_bytes(tensor))


def tail_constants(graphs) -> dict:
    """Every tail graph's packed constants by logical name, written once each.

    A tail compiled for two phases (decode's lm_head and a split build's lm_head_b1) packs its
    constants once per phase, against that phase's spec, but one blob serves both graphs: the
    packings must agree byte for byte, or a graph would read another phase's layout.
    """
    out, packed_for = {}, {}
    for g in graphs:
        for name, blob in g.buffers.items():
            if name in out and _blob_bytes(out[name]) != _blob_bytes(blob):
                raise ValueError(
                    f"tail constant {name!r} packs differently for phase {packed_for[name]!r} "
                    f"and phase {g.phase!r}; one blob cannot serve both graphs"
                )
            out.setdefault(name, blob)
            packed_for.setdefault(name, g.phase)
    return out


#: A rendered kernel IO entry: (shape, dtype, logical name, memory region).
_RenderedIO = tuple[tuple[int, ...], str, str, str]


def _render_phase_io(atex_path: Path, kernel_name: str) -> list[_RenderedIO]:
    """Render a compiled (phase, kind)'s ATEX and return its IO in canonical order.

    A ControlIR `model.json` is an already-rendered AxrModel and is read as is.
    Each entry is (shape, dtype, logical_name, memory) for axr_model.inputs then
    axr_model.outputs (outputs use OUTPUT_TENSOR). ``memory`` is the region the kernel's
    own pool for that buffer declares (`ddr0`, `ddr1`, or the unpinned `ddr`); it is
    carried because the graph, not the kernel, allocates the pool, so a region the kernel
    pinned survives only if the descriptor repeats it.
    """
    if atex_path.suffix == ".json":
        from axelera.codegen.axmodel_writer import load_axr_model

        axr = load_axr_model(atex_path)
    else:
        import axelera.aipu.atex as atex_base
        from axelera.codegen.axmodel import AxModelConfig
        from axelera.codegen.axmodel._engine import AxrModelEngine

        atex = atex_base.from_file(str(atex_path))
        atex.name = kernel_name
        axr = AxrModelEngine(AxModelConfig()).render(atex)
    region = {p.name: str(getattr(p.memory, "value", p.memory)) for p in axr.memory_pools}
    # The dtype is an AxrDataType, a str enum: its value is what the descriptor carries.
    io: list[_RenderedIO] = [
        (tuple(i.shape), i.dtype, _strip_index(i.name), region[i.memory_pool]) for i in axr.inputs
    ]
    io += [
        (tuple(o.shape), o.dtype, output_name(i), region[o.memory_pool])
        for i, o in enumerate(axr.outputs)
    ]
    return io


def _stage_artifact(artifact: Path, dst: Path) -> None:
    """Copy one compiled kernel artifact into the render input tree.

    An ATEX archive is self-contained; a ControlIR model.json externalises its kernel sources
    and constant blobs to sibling files, which load_axr_model resolves relative to it.
    """
    shutil.copyfile(artifact, dst)
    if artifact.suffix != ".json":
        return
    model = json.loads(artifact.read_text())
    siblings = [k.get("source_file") for k in model.get("kernels", [])]
    siblings += [p.get("blob_file") for p in model.get("memory_pools", [])]
    for rel in filter(None, siblings):
        target = dst.parent / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(artifact.parent / rel, target)


def output_name(i: int) -> str:
    """A kernel's i-th output: OUTPUT_TENSOR, then ``output_1``.. (a draft's raw last row)."""
    return f"{OUTPUT_TENSOR}_{i}" if i else OUTPUT_TENSOR


class _DescriptorBuilder:
    """Builds the MultiGraphFormat descriptor + the per-layer binary map.

    kinds[layer] is the structural kind of each layer; contracts[kind] gives that
    kind's shared-input / state classification. threaded_inputs (the activation
    spine) is uniform across kinds.
    """

    def __init__(
        self,
        model_name: str,
        kinds: Sequence[str],
        contracts: dict[str, KindContract],
        threaded_inputs: frozenset[str],
        cache_rows: int = 1,
        artifact_name: str = "model.atex",
    ) -> None:
        self.model_name = model_name
        self.artifact_name = artifact_name
        self.kinds = list(kinds)
        self.num_layers = len(self.kinds)
        self.contracts = contracts
        self.threaded_inputs = threaded_inputs
        #: Row count every persistent state ("cache") tensor is declared at, regardless of
        #: which phase's graph is added first. A phase whose own kernel argument carries fewer
        #: rows (a split build's prefill, compiled at prefill_batch_size < cache_rows) binds
        #: to this same N-row tensor a window of rows at a time: its graph is marked
        #: `per_cache_slot` and codegen emits one copy per window (see add_graph).
        self.cache_rows = cache_rows
        self.shared_tensors: dict[str, dict] = {}
        self.graphs: dict[str, dict] = {}
        # tensor_name -> (layer, logical) for every per-layer constant to serialise.
        self.binaries: dict[str, tuple[int, str]] = {}
        # The tail graph's constants, whose tensor name IS their logical name.
        self.tail_binaries: set[str] = set()
        self.tails: dict[tuple[str, str], dict] = {}  # (phase, kind) -> the tail's graph
        self.spine = self._plan_spine({})  # one layer per call until add_graph plans a graph

    def _spine(self, step: int) -> str:
        """The spine slot the trunk step ``step`` writes, and ``step + 1`` reads."""
        return SPINE_TENSORS[step % len(SPINE_TENSORS)]

    def _plan_spine(self, groups: dict[str, int]) -> list[tuple[str, str, str]]:
        """Per layer: (activation read, activation written, written type).

        The trunk threads call to call through the two ping-ponged spine slots: the first
        call reads the graph input, the last writes the graph output, and a tap layer
        (KindContract.tap) reads the live activation into its own output without taking a
        slot. The ping-pong advances once per CALL, not per layer, so an even group cannot
        land its read and its write on one slot; every layer of a call carries its ends.
        """
        trunk = [i for i, kind in enumerate(self.kinds) if not self.contracts[kind].tap]
        if not trunk:
            raise ValueError("every kind is a tap: the stack has no activation spine")
        plan: list[tuple[str, str, str]] = [("", "", "")] * self.num_layers
        step = 0  # trunk CALLS emitted so far == the index of the live activation
        layer = 0
        while layer < self.num_layers:
            kind = self.kinds[layer]
            source = EMBED_TENSOR if step == 0 else self._spine(step - 1)
            if self.contracts[kind].tap:
                plan[layer] = (source, f"{OUTPUT_TENSOR}_L{layer}", "output")
                layer += 1
                continue
            last = min(layer + groups.get(kind, 1) - 1, self.num_layers - 1)
            is_last = last >= trunk[-1]
            sink = OUTPUT_TENSOR if is_last else self._spine(step)
            for at in range(layer, last + 1):
                plan[at] = (source, sink, "output" if is_last else "temporary")
            step += 1
            layer = last + 1
        return plan

    def _tensor(self, logical: str, layer: int) -> tuple[str, str, bool]:
        """(tensor_name, type, needs_binary) for an IO logical at a layer."""
        contract = self.contracts[self.kinds[layer]]
        if logical in contract.per_layer_inputs:
            return f"{logical}_L{layer}", "input", False  # host-supplied, one per layer
        if logical in contract.shared_inputs:
            # host-supplied each step
            return contract.input_aliases.get(logical, logical), "input", False
        if logical in contract.state or logical in contract.state_views:
            name = contract.state_views.get(logical, logical)
            return f"{name}_L{layer}", "cache", False  # persistent, codegen-allocated
        source, sink, sink_type = self.spine[layer]
        if logical in self.threaded_inputs:
            return source, ("input" if source == EMBED_TENSOR else "temporary"), False
        if logical == OUTPUT_TENSOR:
            return sink, sink_type, False
        return f"{logical}_L{layer}", "constant", True  # per-layer constant (has data)

    def add_graph(self, phase: str, io_by_kind: dict[str, list], per_cache_slot=False) -> None:
        """Add one phase's graph: a kernel per kind + one call per group of layers.

        io_by_kind maps each kind appearing in this stack to its rendered IO (in
        canonical order). A call runs ``group_size`` consecutive layers of one kind; it
        names that kind's kernel and binds each sub-layer's tagged IO to its own layer's
        concrete tensors.

        per_cache_slot is used for builds for serving with continuous batching. It marks the graph
        for the codegen to emit separate graphs for each slot in the KV cache where each slot corresponds
        to a batch entry.
        """
        used = list(dict.fromkeys(self.kinds))  # distinct kinds, order-preserving
        # Arguments: IO in canonical order (validated by dtype + byte size).
        kernels_decl = {}
        for kind in used:
            sym = kind_symbol(phase, kind)
            kernels_decl[sym] = _kernel_decl(sym, io_by_kind[kind], self.artifact_name)
        # The grouping is this graph's: decode may stack layers where prefill does not.
        groups = {kind: group_size(e[2] for e in io_by_kind[kind]) for kind in used}
        self.spine = self._plan_spine(groups)
        graph_tensors: dict[str, dict] = {}
        calls = []
        layer = 0
        while layer < self.num_layers:
            kind = self.kinds[layer]
            sym = kind_symbol(phase, kind)
            # A call runs `group` consecutive layers of one kind: sub-layer j's tagged IO
            # binds layer + j's constants and state, the untagged inputs bind the first
            # layer's (spine source, host inputs), the output the last layer's spine sink.
            group = groups[kind]
            last = layer + group - 1
            if last >= self.num_layers or any(k != kind for k in self.kinds[layer : last + 1]):
                raise ValueError(
                    f"kernel {kind!r} runs {group} layers per call, but layers {layer}..{last} "
                    f"are not {group} consecutive layers of that kind"
                )
            arg_values = []
            per_layer_inputs = self.contracts[kind].per_layer_inputs
            for shape, dtype, logical, memory in io_by_kind[kind]:
                base, sub = split_sublayer(logical)
                at = layer + sub if sub is not None else (last if base == OUTPUT_TENSOR else layer)
                tname, ttype, needs_bin = self._tensor(base, at)
                # An untagged per-layer buffer in a stacked kernel would bind the first
                # layer's tensor to every sub-layer, with nothing downstream to notice.
                per_layer = ttype in ("constant", "cache") or base in per_layer_inputs
                if group > 1 and sub is None and per_layer:
                    raise ValueError(
                        f"kernel {kind!r} runs {group} layers per call, but its per-layer "
                        f"{ttype} IO {logical!r} carries no sub-layer tag "
                        f"('{logical}{sublayer_tag(0)}'..'{logical}{sublayer_tag(group - 1)}')"
                    )
                decl = {"type": ttype, "shape": list(shape), "dtype": dtype}
                if ttype == "cache":
                    # A per-slot graph binds a window of rows narrower than the cache; an
                    # argument as wide as the cache has no slot to choose between.
                    if per_cache_slot and shape[0] >= self.cache_rows:
                        raise ValueError(
                            f"{phase!r} is per_cache_slot but its state argument {logical!r} "
                            f"already spans all {self.cache_rows} cache rows (shape {list(shape)})"
                        )
                    # Declared once at cache_rows, whichever phase adds it first: a smaller
                    # (e.g. split-build prefill) argument still binds to this same N-row
                    # tensor, a window of rows in each per-cache-slot copy (see cache_rows).
                    # One row keeps the declared shape: a batch-less state would shrink 16-32x.
                    if self.cache_rows != 1:
                        if int(shape[0]) > self.cache_rows:
                            raise ValueError(
                                f"state tensor {logical!r} {tuple(shape)} has no leading batch "
                                f"axis, so it cannot be declared at {self.cache_rows} rows"
                            )
                        decl["shape"] = [self.cache_rows, *shape[1:]]
                if needs_bin:
                    decl["binary_path"] = f"outlined_weights/{tname}.bin"
                    self.binaries[tname] = (at, base)
                # Constants and state keep the kernel's DDR region: unpinned, the driver
                # scatters a layer's K-shards across DDR0/DDR1 and a matmul then streams from
                # one region's bandwidth. Host IO and the spine stay unpinned.
                if memory != _UNPINNED_MEMORY and ttype in ("constant", "cache"):
                    decl["memory"] = memory
                # Two kinds threading different shapes/dtypes would mis-size one spine slot
                # for the whole stack, and nothing downstream cross-checks the two.
                if ttype == "temporary" and graph_tensors.get(tname, decl) != decl:
                    raise ValueError(
                        f"spine slot {tname!r} declared as {graph_tensors[tname]} and {decl}"
                    )
                # Per-layer KernelCall binds IO (same order) to the layer's tensors.
                # Constants + state are shared across phases; per-graph IO stays local.
                dest = self.shared_tensors if ttype in ("constant", "cache") else graph_tensors
                # A tensor shared across phases must not be claimed by two regions: the
                # graph allocates it once, so the second declaration would silently move
                # the first kernel's buffer out from under it. An unpinned argument (a
                # kernel without DDR1 buffers) binds it wherever it lives.
                regions = [d["memory"] for d in (dest.get(tname, {}), decl) if "memory" in d]
                if len(set(regions)) > 1:
                    raise ValueError(f"{tname!r} is declared in {' and '.join(regions)}")
                # A per-layer constant is one tensor for every phase too, allocated and packed
                # once: a second phase declaring it at another shape used to overwrite the
                # first silently, leaving one phase's kernel reading past the end of it
                # (Qwen3.5 Metis prefill read its per-token gates 128x past a decode-sized one;
                # see "Qwen3.5 Metis fix 4 of 4" in qwen3_5/deltanet_impl.py).
                if (
                    ttype == "constant"
                    and tname in dest
                    and (
                        dest[tname]["shape"] != decl["shape"]
                        or dest[tname]["dtype"] != decl["dtype"]
                    )
                ):
                    raise ValueError(
                        f"constant {tname!r} redeclared as {decl} (was {dest[tname]}); every "
                        f"phase binds the one shared tensor, so the kernels must agree on its "
                        f"shape and dtype -- give a phase-specific constant its own name"
                    )
                if ttype == "cache" and tname in dest:
                    # A view (a verify's slot table) and its state agree on a slot; the
                    # tensor takes the largest, every argument binds it from the start.
                    was = dest[tname]
                    small, big = sorted((was, decl), key=lambda d: math.prod(d["shape"]))
                    one = len(small["shape"]) - len(big["shape"]) + 1  # a slot of the table
                    if was["dtype"] != decl["dtype"] or big["shape"][1:] != small["shape"][one:]:
                        raise ValueError(
                            f"state tensor {tname!r} redeclared as {decl} (was {was}); "
                            f"every phase's state argument for a layer must agree on dtype "
                            f"and the shape of one slot"
                        )
                    decl = big
                dest[tname] = decl | ({"memory": regions[0]} if regions else {})
                arg_values.append({"name": logical, "tensor_name": tname})
            calls.append({"kernel": sym, "argument_values": arg_values})
            layer += group
        self.graphs[phase] = {
            "tensors": graph_tensors,
            "kernels": kernels_decl,
            "graph": calls,
        }
        if per_cache_slot:
            self.graphs[phase]["per_cache_slot"] = True

    def add_tail_graph(self, tail: OneCallGraph, io: list, standalone: bool = True) -> str:
        """Add the tail graph: one call, whose constants are named by their logical name (not
        ``standalone``: only to fuse, as a verify's head).

        Classification is by data, not by name: an IO the tail has a packed buffer for is a
        constant, the kernel's output is the graph output, and the one left over is the
        hidden state the host feeds each step. Returns its name: the kind for decode's tail,
        ``<kind>_b<rows>`` for another phase's (a split build's 1-row prefill head).
        """
        graph, fed = self._one_call(tail, io)
        if len(fed) != 1:
            raise ValueError(
                f"tail graph {tail.kind!r} must take exactly one host-fed input (the hidden "
                f"state); got {fed}. An unexpected name here means its packer did not produce "
                f"a buffer the kernel declares."
            )
        self.tails[(tail.phase, tail.kind)] = graph
        rows = graph["tensors"][fed[0]]["shape"][0]
        name = tail.kind if tail.phase == "decode" else width_graph_name(tail.kind, rows)
        if standalone:
            self.graphs[name] = graph
        return name

    def add_draft_graph(self, draft: OneCallGraph, io: list) -> None:
        """Graph ``draft.phase``: one call of the drafter over its host inputs and own state."""
        self.graphs[draft.phase] = self._one_call(draft, io)[0]

    def front_writes(self, phase: str, io: list, into: str = EMBED_TENSOR) -> bool:
        """Whether a front of rendered IO ``io`` outputs exactly graph ``phase``'s input
        ``into`` (shape and dtype): a front compiled at that graph's prefill chunk width."""
        embeds = {k: v for k, v in self.graphs[phase]["tensors"][into].items() if k != "type"}
        return any(
            split_sublayer(logical)[0] == OUTPUT_TENSOR
            and {"shape": list(shape), "dtype": dtype} == embeds
            for shape, dtype, logical, _ in io
        )

    def add_front(
        self, phase: str, front: OneCallGraph, io: list, into: str = EMBED_TENSOR
    ) -> None:
        """Run ``front`` first in graph ``phase``: its output is the graph's input ``into`` (the
        stack's embedding), its fed inputs (the token ids) become the graph's."""
        if not self.front_writes(phase, io, into):
            raise ValueError(f"front {front.kind!r} does not write the {phase!r} embedding")
        graph = self.graphs[phase]
        embeds = {k: v for k, v in graph["tensors"][into].items() if k != "type"}
        first, _ = self._one_call(front, io)
        del first["tensors"][OUTPUT_TENSOR]
        (call,) = first["graph"]
        for a in call["argument_values"]:
            if a["tensor_name"] == OUTPUT_TENSOR:
                a["tensor_name"] = into
        graph["tensors"][into] = {"type": "temporary", **embeds}
        graph["tensors"].update(first["tensors"])
        graph["kernels"].update(first["kernels"])
        graph["graph"].insert(0, call)

    def add_chain(
        self,
        drafts: Sequence[OneCallGraph],
        fronts: Sequence[OneCallGraph],
        tails: Sequence[OneCallGraph],
        io_of,
    ) -> None:
        """Add the drafts, then run each front first in the graphs of its phase and fuse each tail
        into the graphs ending where it starts.

        Called once the layer-stack graphs are added (one per compiled phase, e.g. "decode" and
        "decode_ctx512"), and before anything else: those are the graphs fronts run first in and
        tails fuse onto. `io_of(t)` is a front's, tail's or draft's rendered IO.

        A context bucket's graph runs its base phase's chain. Its front is the one of its base
        phase that writes its embedding: a front's width is the prefill chunk it was compiled at,
        one per distinct width, so prefill buckets sharing a chunk width share a front, and
        decode's one front (one token per row in every bucket) serves every decode bucket. A
        graph no front of its phase fits is refused by `add_front`, so a missing width fails the
        build rather than the run. The head and its sampler fuse onto every graph of their phase,
        `decode_ctx{C}` included.
        """
        stack_graphs = list(self.graphs)
        for draft in drafts:
            self.add_draft_graph(draft, io_of(draft))
        front_io = {f.phase: io_of(f) for f in fronts}
        for graph in (*stack_graphs, *(d.phase for d in drafts)):
            into = EMBED_TENSOR if graph in stack_graphs else "token_embeds"
            base = split_bucket(graph)[0]
            mine = [f for f in fronts if split_bucket(f.phase)[0] == base]
            if mine:
                front = next(
                    (f for f in mine if self.front_writes(graph, front_io[f.phase], into)),
                    mine[-1],  # none fits: add_front names the graph it cannot feed
                )
                self.add_front(graph, front, front_io[front.phase], into)
        # The head fuses onto every graph of its phase, each later tail onto every graph ending in
        # the one before (a draft graph ends in its own head).
        ends: dict[str, list[str]] = {}
        for graph in (*stack_graphs, *(d.phase for d in drafts)):
            ends.setdefault(split_bucket(graph)[0], []).append(graph)
        for tail in tails:
            rows = split_rows_phase(tail.phase)[1] is not None
            name = self.add_tail_graph(tail, io_of(tail), standalone=not rows)
            # The prefill head reads the host's sliced last row, not the stack: standalone only.
            fuse_onto = () if tail.phase == "prefill" else ends.get(tail.phase, ())
            fused = [self.add_fused_graph(e, tail, rows and e in stack_graphs) for e in fuse_onto]
            ends[tail.phase] = fused + ([] if rows else [name])

    def _one_call(self, tail: OneCallGraph, io: list) -> tuple[dict, list]:
        """``tail``'s one-call graph and its fed inputs, its IO by base name (a draft is a
        one-layer block kernel); its constants and state go to shared_tensors."""
        sym = kind_symbol(tail.phase, tail.kind)
        tensors: dict[str, dict] = {}
        arg_values = []
        fed = []
        for shape, dtype, logical, memory in io:
            decl = {"shape": list(shape), "dtype": dtype}
            tname = split_sublayer(logical)[0]
            if re.fullmatch(rf"{OUTPUT_TENSOR}(_\d+)?", tname):  # output_name's forms
                tensors[tname] = {"type": "output", **decl}
            elif tname in tail.state:
                tname = f"{tail.kind}_{tname}"
                decl = {"type": "cache", **decl}
                if memory != _UNPINNED_MEMORY:
                    decl["memory"] = memory
                self.shared_tensors[tname] = decl
            elif tname in tail.buffers:
                decl = {"type": "constant", **decl}
                decl["binary_path"] = f"outlined_weights/{tname}.bin"
                if memory != _UNPINNED_MEMORY:  # the head K-splits its vocab projection too
                    decl["memory"] = memory
                # A front's table is shared by its phases' kernels: re-declared, not redefined.
                if self.shared_tensors.get(tname, decl) != decl:
                    raise ValueError(
                        f"tail constant {tname!r} collides with a layer constant: they share "
                        "the shared_tensors declaration and the outlined_weights blob name"
                    )
                self.shared_tensors[tname] = decl
                self.tail_binaries.add(tname)
            else:
                tensors[tname] = {"type": "input", **decl}
                fed.append(tname)
            arg_values.append({"name": logical, "tensor_name": tname})
        graph = {
            "tensors": tensors,
            "kernels": {sym: _kernel_decl(sym, io, self.artifact_name)},
            "graph": [{"kernel": sym, "argument_values": arg_values}],
        }
        return graph, fed

    def add_fused_graph(self, phase: str, tail: OneCallGraph, keep_hidden: bool = False) -> str:
        """Add graph ``phase`` with the tail appended, as one graph: the head reads the
        stack's output on the device instead of the host reading it back and feeding it in
        (``phase`` may itself end in a tail: the sampler chains onto the head).

        The two graphs stay as they are (prefill scoring still feeds the tail by itself);
        the fused one is a third graph over the same kernels and tensors. Dropping the host
        round trip saves the output and input DMAs, a job load and a launch.

        The stack's other outputs stay outputs; ``keep_hidden`` keeps the one the tail reads
        too (a verify returns its rows for the drafter). Returns the new graph's name.
        """
        if phase not in self.graphs or (tail.phase, tail.kind) not in self.tails:
            raise ValueError(f"add both the {phase!r} graph and the tail before fusing them")
        stack, head = self.graphs[phase], self.tails[(tail.phase, tail.kind)]
        if stack.get("per_cache_slot", False) is True:
            # Codegen emits a per-cache-slot graph once per row; a fused copy would be emitted
            # once, bound to row 0, so every fused call would write row 0's cache.
            raise ValueError(
                f"cannot fuse the tail into {phase!r}: it is per_cache_slot (a split build's "
                "prefill), and the fused graph would bind only cache row 0"
            )
        (fed,) = [n for n, t in head["tensors"].items() if t["type"] == "input"]
        hidden = {k: v for k, v in stack["tensors"][OUTPUT_TENSOR].items() if k != "type"}
        expected = {k: v for k, v in head["tensors"][fed].items() if k != "type"}
        if hidden != expected:
            raise ValueError(
                f"the {phase!r} stack writes {hidden} but the tail reads {expected}: they "
                "cannot be chained on the device"
            )
        tensors = {n: t for n, t in stack["tensors"].items() if n != OUTPUT_TENSOR}
        tensors[fed] = {"type": "output" if keep_hidden else "temporary", **hidden}
        tensors[OUTPUT_TENSOR] = head["tensors"][OUTPUT_TENSOR]
        calls = [
            {
                "kernel": call["kernel"],
                "argument_values": [
                    {
                        **a,
                        "tensor_name": (
                            fed if a["tensor_name"] == OUTPUT_TENSOR else a["tensor_name"]
                        ),
                    }
                    for a in call["argument_values"]
                ],
            }
            for call in stack["graph"]
        ] + [dict(call) for call in head["graph"]]
        name = fused_graph_name(phase, tail.kind)
        self.graphs[name] = {
            "tensors": tensors,
            "kernels": {**stack["kernels"], **head["kernels"]},
            "graph": calls,
        }
        return name

    def descriptor(self) -> dict:
        return {
            "name": self.model_name,
            "version": _DESCRIPTOR_VERSION,
            "shared_tensors": self.shared_tensors,
            "graphs": self.graphs,
        }


def author_graph_model(
    out_dir: Path,
    model_name: str,
    phase_kind_to_atex: dict[tuple[str, str], Path],
    kinds: list[str],
    contracts: dict[str, KindContract],
    layer_buffers: dict[int, dict],
    *,
    threaded_inputs: frozenset = DEFAULT_THREADED_INPUTS,
    generation: str = "omega",
    tails: Sequence[OneCallGraph] = (),
    fronts: Sequence[OneCallGraph] = (),
    drafts: Sequence[OneCallGraph] = (),
    cache_rows: int = 1,
    slot_graphs: bool = False,
    target_control_ir: bool = False,
) -> dict:
    """Build the descriptor + run render_graph_model, unpacking into out_dir.

    phase_kind_to_atex maps each (phase, kind) to its compiled model.atex (its ControlIR
    model.json under target_control_ir, rendered with CONTROL_IR code placement); kinds
    is the per-layer kind list; contracts[kind] classifies each kind's IO;
    layer_buffers[layer][logical] provides the packed per-layer constants.
    tails (the device head, then its sampler) are graphs after the stack, each fused onto the
    one before; fronts (the device embedding) run first in their phase's stack graphs; drafts
    (the MTP) are graphs of their own, between their phase's front and sampler.
    cache_rows sizes every persistent state tensor (see _DescriptorBuilder.cache_rows) -- the
    decode batch size, since decode is what drives every row of the shared cache.

    slot_graphs is for continuous batching serving workloads and marks the prefill graph `per_cache_slot`, so codegen emits it as one
    `prefill_slot{row}` per cache slot in place of `prefill`. With context bucketing, each
    bucket's `prefill_ctx{C}` graph is marked too, emitted as `prefill_ctx{C}_slot{row}`.

    Returns the emitted model.json.
    """
    from axelera.codegen.axmodel import AxModelConfig
    from axelera.codegen.axmodel_graph._engine import render_graph_model
    from axelera.codegen.axmodel_writer import AxrCodePlacement

    out_dir = Path(out_dir)
    artifact_name = "model.json" if target_control_ir else "model.atex"
    builder = _DescriptorBuilder(
        model_name, kinds, contracts, threaded_inputs, cache_rows, artifact_name
    )
    # Group the compiled atexes by phase, then add one graph per phase.
    phases: dict[str, dict[str, Path]] = {}
    standalone = {(t.phase, t.kind) for t in (*tails, *fronts, *drafts)}
    for (phase, kind), atex_path in phase_kind_to_atex.items():
        if (phase, kind) in standalone:
            continue  # a standalone graph, not one of the stack's phases
        phases.setdefault(phase, {})[kind] = atex_path
    for phase, kind_atex in phases.items():
        io_by_kind = {
            kind: _render_phase_io(atex_path, kind_symbol(phase, kind))
            for kind, atex_path in kind_atex.items()
        }
        builder.add_graph(
            phase, io_by_kind, per_cache_slot=slot_graphs and split_bucket(phase)[0] == "prefill"
        )

    def io_of(t):
        return _render_phase_io(
            phase_kind_to_atex[(t.phase, t.kind)], kind_symbol(t.phase, t.kind)
        )

    builder.add_chain(drafts, fronts, tails, io_of)
    descriptor = builder.descriptor()

    # Lay out the single input artifact render_graph_model consumes.
    src = out_dir / "_graph_input"
    if src.exists():
        shutil.rmtree(src)
    (src / "metadata_params").mkdir(parents=True)
    weights = src / "outlined_weights"
    weights.mkdir(parents=True)
    for (phase, kind), atex_path in phase_kind_to_atex.items():
        kdir = src / "compiled_artifacts" / kind_symbol(phase, kind)
        kdir.mkdir(parents=True)
        _stage_artifact(atex_path, kdir / artifact_name)
    (src / "metadata_params" / "runtime_metadata.json").write_text(
        json.dumps(descriptor, indent=2)
    )
    for tname, (layer, logical) in builder.binaries.items():
        _write_blob(weights / f"{tname}.bin", layer_buffers[layer][logical])
    tail_buffers = tail_constants((*tails, *fronts, *drafts))
    for logical in builder.tail_binaries:
        _write_blob(weights / f"{logical}.bin", tail_buffers[logical])

    # Render, then unpack the AXM so model.json + its blobs sit at the top of out_dir.
    render_out = out_dir / "_graph_render"
    render_out.mkdir(parents=True, exist_ok=True)
    render_config = AxModelConfig()
    if target_control_ir:
        render_config.code_placement = AxrCodePlacement.CONTROL_IR
    render_graph_model(
        model_name=model_name,
        generation=generation,
        input_paths=[src],
        output_path=render_out,
        config=render_config,
    )
    axm = render_out / f"{model_name}.axm"
    with zipfile.ZipFile(axm) as z:
        z.extractall(out_dir)
        model_json = json.loads(z.read("model.json"))
    shutil.rmtree(src)
    shutil.rmtree(render_out)
    # Cache pools need no init blob: the renderer marks them zero_init and the runtime
    # memsets them at instance load.
    return model_json
