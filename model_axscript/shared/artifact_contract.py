# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Runtime-loadable contract check for an AxScript build artifact (stdlib only).

A dependency-free precursor to ``axelera.runtime.boundary_spec``: it
checks a compiled artifact holds the ``model.json`` graph contract the runtime
consumes (named graphs, each with typed inputs and a shaped, typed output),
plus ``pipeline.json`` and the ``host_params`` blob. Kept import-light (no torch
/ codegen) so it can gate any hand-edited or AI-modified recipe at build time,
not later at op.load.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path


class AxScriptArtifactError(RuntimeError):
    """The compiled artifact does not meet the runtime-loadable contract."""


# The per-row prefill graphs a split build (prefill_batch_size != decode_batch_size) carries
# in place of a `prefill` graph: row `r` of the shared KV cache is ingested by running graph
# `prefill_slot_graph_name(r, ...)`: the same kernels and IO for every row, with the cache
# arguments' pool offsets moved onto row `r`. Codegen emits them from a prefill graph the
# descriptor marks `per_cache_slot` (see llm.graph_descriptor.author_graph_model).
# A name convention shared with every host that drives a split build (the vllm plugin), not a
# pipeline.json field: the graphs are in model.json, like `prefill` and `decode` themselves.
# A context bucket's slots are named after its own graph: "prefill_ctx256_slot3", etc.
_GRAPH_NAME_RE = re.compile(r"(prefill|decode)(?:_ctx(\d+))?(?:_slot(\d+))?$")
# A tail graph compiled again at the prefill stack's width: `lm_head` runs after decode, and a
# split build adds `lm_head_b1` after its 1-row prefill. Shared with the descriptor that names it.
_WIDTH_GRAPH = "{kind}_b{rows}"
_WIDTH_GRAPH_RE = re.compile(r"(\w+)_b(\d+)")
# A narrower context bucket's suffix: "decode_ctx512" (see bucket_graph_name).
_BUCKET_SUFFIX_RE = re.compile(r"_ctx(\d+)$")


def bucket_graph_name(phase: str, kv_span: int, context_len: int) -> str:
    """The graph name for `phase` ("prefill"/"decode") attending `kv_span` positions.

    The widest bucket (`kv_span == context_len`) keeps the bare `phase` name, so a
    single-bucket build (and every existing reader of it: `generate.py`, this module's own
    slot-graph convention, the vLLM plugin's `_DECODE_GRAPH_NAME`) is unchanged. A narrower
    bucket is named `{phase}_ctx{kv_span}`.
    """
    return phase if kv_span == context_len else f"{phase}_ctx{kv_span}"


def split_bucket(name: str) -> tuple[str, int | None]:
    """Split a narrower bucket's graph: ``"decode_ctx512"`` -> ("decode", 512); any other name,
    the widest bucket's bare ``"decode"`` included, -> (name, None). See ``bucket_graph_name``,
    and ``split_rows_phase`` for an MTP rows phase."""
    m = _BUCKET_SUFFIX_RE.search(name)
    return (name, None) if m is None else (name[: m.start()], int(m.group(1)))


def prefill_slot_graph_name(row: int, kv_span: int, context_len: int) -> str:
    """A split build's prefill graph for KV-cache row `row`, attending `kv_span` positions:
    the bucket's prefill graph (`bucket_graph_name`) with a `_slot{row}` suffix. The vLLM
    plugin's `vllm_axelera.artifact_contract` keeps the same signature."""
    return _slot_graph_name(bucket_graph_name("prefill", kv_span, context_len), row)


def _slot_graph_name(base_graph: str, row: int) -> str:
    """`base_graph`'s copy for cache row `row`, for a reader that has the base graph's name
    in hand rather than its span (`validate_artifact` reads names, not the build config)."""
    return f"{base_graph}_slot{row}"


def parse_graph_name(name: str) -> tuple[str, int | None, int | None]:
    """(phase, kv_span, row) a `prefill`/`decode`-rooted graph name encodes.

    `kv_span` is None for the bare (full-context) bucket, not "no span": resolve it against
    the artifact's own `context_len` when a concrete number is needed. `row` is None for a
    graph that is not a per-cache-row prefill slot. Raises on anything else, e.g. a
    kind-named tail graph (`lm_head`) or a fused graph (`decode_lm_head`): those are not
    parsed here, callers that see one filter it out first.
    """
    m = _GRAPH_NAME_RE.fullmatch(name)
    if not m:
        raise ValueError(f"{name!r} is not a prefill/decode graph name")
    phase, kv_span, row = m.groups()
    return (
        phase,
        (int(kv_span) if kv_span is not None else None),
        (int(row) if row is not None else None),
    )


def width_graph_name(kind: str, rows: int) -> str:
    """Graph ``kind`` compiled for a ``rows``-row stack."""
    return _WIDTH_GRAPH.format(kind=kind, rows=rows)


def validate_artifact(artifact_dir, known_dtypes: Iterable[str]) -> None:
    """Raise ``AxScriptArtifactError`` on a cross-layer inconsistency in the artifact.

    This is a cheap, dependency-free check. It does NOT prove the model runs;
    that is the runtime load-probe (``generate.probe_runtime_load``, the runtime's
    own recogniser) plus a numerical check (``generate.device_perplexity``). ALTO
    *generates* ``model.json``, so checking its shape alone would be tautological.
    What ALTO does not guarantee end-to-end - and what a hand-edited or
    AI-modified recipe desyncs - is that the runtime-side pieces line up with it:

    - ``pipeline.json`` references a ``host_params`` blob and a ``model.json`` that
      both exist;
    - every graph a device stage will run is declared in ``model.json``;
    - each graph's input/output dtypes are ones the runtime can bind
      (``known_dtypes`` is the caller's own dtype map, so the two never drift) and
      each output carries a shape (``RuntimeModel`` allocates the buffer from it);
    - every graph compiles at the artifact's declared ``batch_size`` (``shape[0]`` equal on
      all inputs/outputs; 1 when ``pipeline.json`` carries no ``batch_size``, the
      ``generate._check_batch_match`` convention) - a batch-aware implementation
      (``Implementation.supports_batching``) bakes that many sequences into the graph
      itself; anything unbatched still gets its parallelism from multi-core sharding or
      scheduler fan-out, never a mismatched graph batch. The one exception is a lockstep
      scalar, PWORDs of 64 lanes rather than a batch axis: one PWORD shared by the batch
      (e.g. a mixer's ``valid_len``), or ``ceil(batch / 64)`` of them lane-packed per row
      (``seq_pos``: lane b carries row b's KV write index).

    ``known_dtypes`` is the runtime's model.json dtype vocabulary.
    """
    known = set(known_dtypes)
    artifact_dir = Path(artifact_dir)
    pipe_path = artifact_dir / "pipeline.json"
    if not pipe_path.is_file():
        raise AxScriptArtifactError(f"missing pipeline.json in {artifact_dir}")
    pipeline = json.loads(pipe_path.read_text())
    # The convention generate._check_batch_match reads the driver's requested batch_size
    # against - absent means the artifact was compiled unbatched. prefill/decode default to
    # it too, so an artifact from before the two were split still checks the same way.
    batch_size = int(pipeline.get("batch_size", 1) or 1)
    prefill_batch = int(pipeline.get("prefill_batch_size", batch_size) or batch_size)
    decode_batch = int(pipeline.get("decode_batch_size", batch_size) or batch_size)
    split = prefill_batch != decode_batch

    host_params = pipeline.get("host_params")
    if not host_params or not (artifact_dir / host_params).is_file():
        raise AxScriptArtifactError(f"host_params blob {host_params!r} missing in {artifact_dir}")

    model_name = pipeline.get("device_model_json", "model.json")
    model_path = artifact_dir / model_name
    if not model_path.is_file():
        raise AxScriptArtifactError(f"model.json {model_name!r} missing in {artifact_dir}")
    model = json.loads(model_path.read_text())
    graphs = model.get("graphs")
    if not graphs:
        raise AxScriptArtifactError(f"{model_name} declares no graphs in {artifact_dir}")

    # Every graph a device stage will run must actually be declared.
    stage_graphs = {g for s in pipeline.get("stages", []) for g in (s.get("graphs") or [])}
    missing = stage_graphs - set(graphs)
    if missing:
        raise AxScriptArtifactError(
            f"pipeline stages reference graphs absent from {model_name}: {sorted(missing)}"
        )

    # Every `prefill`/`decode`-rooted graph's own batch: a bucketed build's `prefill_ctx{C}`/
    # `decode_ctx{C}` graphs are the same width as their bare counterpart (a bucket narrows
    # the attended span, not the batch), and a per-row prefill slot graph is the prefill
    # graph, re-bound: same width. Anything else (a tail graph like `lm_head`, a fused
    # `decode_lm_head`) falls through to the flat `batch_size` default below.
    #
    # The same pass collects every prefill graph codegen split into slots (the bare `prefill`
    # and each `prefill_ctx{C}` bucket), by the graph its slots were cut from.
    per_graph_batch: dict[str, int] = {}
    prefill_bases: set[str] = set()
    for name in graphs:
        try:
            phase, _, row = parse_graph_name(name)
        except ValueError:
            continue
        per_graph_batch[name] = (
            prefill_batch if (phase == "prefill" or row is not None) else decode_batch
        )
        if phase == "prefill":
            prefill_bases.add(name if row is None else name.removesuffix(f"_slot{row}"))

    # A width graph is a graph of this artifact recompiled for the prefill stack: it needs its
    # base graph beside it, and the prefill width.
    for name in graphs:
        m = _WIDTH_GRAPH_RE.fullmatch(name)
        if not m or m[1] not in graphs:
            continue
        if int(m[2]) != prefill_batch:
            raise AxScriptArtifactError(
                f"graph {name!r} is {m[1]!r} at {m[2]} rows, but this artifact prefills "
                f"{prefill_batch} in {artifact_dir}"
            )
        per_graph_batch[name] = prefill_batch
    # Required on a split build: nothing else reaches the other rows. Each bucket's slots are
    # checked against its own row 0. A prefill graph left unsplit counts too, so its absent
    # slots are reported.
    if split:
        for base in sorted(prefill_bases) or ["prefill"]:
            _validate_split_slot_graphs(
                model, prefill_batch, decode_batch, model_name, artifact_dir, base_graph=base
            )

    # Each graph must be runtime-consumable: named, runtime-bindable dtypes, shaped output,
    # and compiled at its own declared batch (prefill and decode may split, see above).
    for name, g in graphs.items():
        expected_batch = per_graph_batch.get(name, batch_size)
        # A rows graph (verify_r4.., mtp_r2..) is one sequence; its per-row outputs lead with R.
        # A prefill width rung (prefill_r64..) is the prefill graph at R query rows: it compiles
        # at the prefill batch, and R is no batch axis.
        base, rows = split_rows_phase(name)
        if base == "prefill" and rows is not None:
            expected_batch, rows = prefill_batch, None
        ins, outs = g.get("inputs"), g.get("outputs")
        if not ins or any(i.get("name") is None or i.get("dtype") not in known for i in ins):
            raise AxScriptArtifactError(f"graph {name!r}: input missing name / runtime dtype")
        if not outs or "shape" not in outs[0] or outs[0].get("dtype") not in known:
            raise AxScriptArtifactError(f"graph {name!r}: output missing shape / runtime dtype")
        for io in (*ins, *outs):
            shape = io.get("shape")
            if (
                not shape
                or shape[0] == expected_batch
                or _is_lockstep_scalar(shape, expected_batch)
                or (rows and shape[0] == rows)
            ):
                continue
            raise AxScriptArtifactError(
                f"graph {name!r}: {io.get('name')!r} has compiled batch {shape[0]} != "
                f"{expected_batch} (shape {shape}); AxScript graphs must compile at the "
                f"artifact's declared batch_size ({expected_batch})"
            )


def graph_invocations(graph: dict) -> list:
    """A graph's per-core invocation sequences: ``kernel_invocations`` in the merged
    model.json, ``call_graphs`` in the older graph-model layout."""
    return graph.get("kernel_invocations", graph.get("call_graphs")) or []


def flat_calls(graph: dict) -> list[dict]:
    """Every launch in ``graph``, each argument as ``{name, pool, offset, size}``.

    The merged model.json binds arguments as a dict keyed by parameter name, each with a
    ``memory_pool``; the older graph-model layout lists them with ``name`` and ``pool``.
    Both come out the same, so an old and a new graph binding the same arguments compare
    equal.
    """
    flat = []
    for call in (c for sequence in graph_invocations(graph) for c in sequence):
        args = call.get("arguments", [])
        if isinstance(args, dict):  # merged layout: bindings keyed by parameter name
            args = [
                {
                    "name": name,
                    "pool": arg["memory_pool"],
                    "offset": arg.get("offset", 0),
                    "size": arg.get("size", 0),
                }
                for name, arg in args.items()
            ]
        flat.append({**call, "arguments": args})
    return flat


def _validate_split_slot_graphs(
    model: dict,
    prefill_batch: int,
    decode_batch: int,
    model_name,
    artifact_dir,
    *,
    base_graph: str = "prefill",
) -> None:
    """A split build must carry one prefill graph per cache row, each on its row.

    `base_graph` is the bare `prefill` graph, or one bucket's `prefill_ctx{C}`, whose slots
    are named after it.
    """
    what = f"split build (prefill_batch_size={prefill_batch} != decode_batch_size={decode_batch})"
    if prefill_batch != 1:
        raise AxScriptArtifactError(
            f"{what}: {model_name} must prefill one row at a time (prefill_batch_size 1) "
            f"in {artifact_dir}"
        )
    graphs = model["graphs"]
    slot_graphs = [_slot_graph_name(base_graph, row) for row in range(decode_batch)]
    absent = [name for name in slot_graphs if name not in graphs]
    if absent:
        raise AxScriptArtifactError(
            f"{what}: {model_name} must declare one {base_graph} graph per cache row "
            f"({base_graph}_slot{{row}}); absent: {absent} in {artifact_dir}"
        )
    pools = {p["name"]: p for p in model.get("memory_pools", [])}
    # Row 0's graph is the reference: every other row's is the same graph, re-bound.
    base_name = slot_graphs[0]
    base_calls = flat_calls(graphs[base_name])
    if not any(_is_cache_pool(a["pool"]) for c in base_calls for a in c["arguments"]):
        raise AxScriptArtifactError(
            f"{what}: {base_name!r} binds no cache argument, so no row graph can write its own "
            f"row in {artifact_dir}"
        )
    for row, name in enumerate(slot_graphs[1:], start=1):
        calls = flat_calls(graphs[name])
        if [c["kernel"] for c in calls] != [c["kernel"] for c in base_calls]:
            raise AxScriptArtifactError(
                f"{name!r} does not run {base_name!r}'s kernels in {artifact_dir}"
            )
        for call, base in zip(calls, base_calls):
            if len(call["arguments"]) != len(base["arguments"]):
                raise AxScriptArtifactError(
                    f"{name!r}: kernel {call['kernel']!r} takes "
                    f"{len(call['arguments'])} arguments, {base_name!r}'s takes "
                    f"{len(base['arguments'])} in {artifact_dir}"
                )
            for arg, base_arg in zip(call["arguments"], base["arguments"]):
                where = f"{name!r}, argument {arg.get('name')!r}"
                if any(arg.get(k) != base_arg.get(k) for k in ("name", "pool", "size")):
                    raise AxScriptArtifactError(
                        f"{where} differs from {base_name!r}'s in name/pool/size in {artifact_dir}"
                    )
                if not _is_cache_pool(arg["pool"]):
                    # Weights, scratch, IO: shared by every row graph, so never re-bound.
                    if arg["offset"] != base_arg["offset"]:
                        raise AxScriptArtifactError(
                            f"{where} sits at offset {arg['offset']}, not {base_name!r}'s "
                            f"{base_arg['offset']}; only cache arguments move per row "
                            f"in {artifact_dir}"
                        )
                    continue
                # Size 0 binds to the end of the pool (merged layout), so the argument is not
                # one row wide and there is no row width to move it by.
                if not arg["size"]:
                    raise AxScriptArtifactError(
                        f"{where} binds {arg['pool']!r} to the end of the pool (size 0), not "
                        f"one cache row, so it cannot be re-bound per row in {artifact_dir}"
                    )
                # A single-row cache argument: row r's copy sits r argument-widths past row 0's.
                # Checked even when unmoved: a row graph left on row 0 is the bug to catch.
                if arg["offset"] != base_arg["offset"] + row * arg["size"]:
                    raise AxScriptArtifactError(
                        f"{where} sits at offset {arg['offset']}, not {base_name!r}'s "
                        f"{base_arg['offset']} + {row} * size {arg['size']} in {artifact_dir}"
                    )
                pool = pools.get(arg["pool"], {})
                buf = next(
                    (
                        b
                        for b in (pool.get("buffers") or [])
                        if b["offset"] <= base_arg["offset"] < b["offset"] + b["size"]
                    ),
                    None,
                )
                if buf is None or arg["offset"] + arg["size"] > buf["offset"] + buf["size"]:
                    raise AxScriptArtifactError(
                        f"{where} shifted to row {row} runs past its cache buffer "
                        f"({buf['name'] if buf else 'unbound'}) in pool {arg['pool']!r}, "
                        f"which is not decode_batch_size {decode_batch} rows of it in {artifact_dir}"
                    )


def _is_cache_pool(pool: str) -> bool:
    """Is `pool` where codegen places persistent state (KV caches)? Codegen names it
    `cache_pool`, or `cache_pool_<region>` when the caches span memory regions, and it is the
    only pool whose arguments a per-cache-slot graph copy re-binds."""
    return pool == "cache_pool" or pool.startswith("cache_pool_")


def _is_lockstep_scalar(shape, batch: int) -> bool:
    """PWORDs (64 lanes each) with no batch axis: one shared by the batch, e.g. a mixer's
    ``valid_len``, or ceil(batch / 64) lane-packed per row, e.g. ``seq_pos`` (lane b = row b's
    KV write index)."""
    pwords = int(shape[0])
    return pwords in (1, -(-batch // 64)) and math.prod(int(d) for d in shape) == 64 * pwords


TOOLCHAIN_PACKAGES = (
    ("alto", "axelera.compiler", "axelera-compiler"),
    ("tvm", "tvm", "axelera-tvm"),
    ("graph_compiler", "axelera.graph_compiler", "axelera-graph-compiler"),
    ("runtime", "axelera.runtime", "axelera-runtime"),
)
"""What a build may compile through, as (report key, module, distribution).

The list is a superset on purpose and costs a build nothing it did not already pay: an entry
appears only when that package was actually LOADED, so an AxScript build, which lowers
through ALTO, TVM and the runtime, records no `graph_compiler` key at all, and an artifact
produced through a path that does reach it says so rather than going unrecorded. A key that
is present is therefore evidence the build ran that code, never a version list copied off
the shell.
"""


_GIT_TIMEOUT_S = 10
"""How long a provenance query may take before the build gives up on it.

This runs at the END of a compile that already cost minutes, so a git that never returns (an
fsmonitor hook, a network-mounted worktree) would throw away the expensive part after it had
already succeeded. Losing the provenance is the cheap failure and is the one to take.
"""


def _git(path: Path, *args: str) -> str | None:
    """The stdout of one read-only git command in `path`, or None when it did not answer.

    Did not answer covers all three: git is absent, the command failed, or it ran out of
    `_GIT_TIMEOUT_S`. A caller cannot act differently on those, and the difference between
    them is not a fact about the artifact.
    """
    try:
        done = subprocess.run(
            ["git", "-C", str(path), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=_GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def _git_revision(path: Path) -> str | None:
    """The revision of the worktree `path` sits in, plus what is known about its edits.

    Three states, not two. A bare revision says the tree was checked and was clean, `.dirty`
    says it was checked and had edits, and `.unverified` says the check itself could not run:
    `git status` fails on index.lock contention with a concurrent build, on a permission
    problem, on a broken worktree. Reading any of those as clean asserts the one thing the
    suffix exists to establish, which is that the recorded revision IS the code that was
    compiled.

    None when `path` is not in a worktree, and never for an installed wheel: a wheel under
    site-packages can sit inside an unrelated repository, and reporting THAT repository's
    revision as the package's would be a fabricated provenance rather than a missing one.
    """
    if any(part == "site-packages" for part in path.parts):
        return None
    revision = _git(path, "rev-parse", "--short", "HEAD")
    if revision is None:
        return None
    status = _git(path, "status", "--porcelain")
    if status is None:
        return revision.strip() + ".unverified"
    return revision.strip() + (".dirty" if status.strip() else "")


def _package_revision(module: str, distribution: str) -> str | None:
    """What the loaded `module` actually is: its worktree revision, else its wheel version.

    Read from ``sys.modules`` rather than imported, so a build that never reached a package
    records nothing about it instead of importing it to ask.

    The worktree branch is the load-bearing one. An editable install SHADOWS the wheel while
    ``importlib.metadata`` keeps reporting the version of the wheel it replaced, so recording
    that version names code which never ran. That is not a corner case here: a compiler
    worktree on the path is the normal shape of a bring-up shell.
    """
    loaded = sys.modules.get(module)
    origin = getattr(loaded, "__file__", None)
    if origin is None:
        return None
    revision = _git_revision(Path(origin).resolve().parent)
    if revision:
        return revision
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def build_toolchain() -> dict[str, str]:
    """What produced this artifact: the compiler packages that ran, plus this checkout.

    Provenance for a number, never a gate. `axzoo report --check` does not compare it, and
    must not: a wheel bump moves every entry here at once and would turn every committed
    report red without a single measurement having changed.

    `framework` is the AxScript source tree's own revision, which no wheel version carries:
    the recipes, kernels and graph authoring that decide what gets compiled live here rather
    than in any installed distribution.
    """
    entries = {"framework": _git_revision(Path(__file__).resolve().parent)}
    for key, module, distribution in TOOLCHAIN_PACKAGES:
        entries[key] = _package_revision(module, distribution)
    return {key: value for key, value in entries.items() if value}


def artifact_metadata(artifact_dir) -> dict:
    """``<artifact_dir>/metadata.json``, or ``{}`` when there is nothing readable there.

    One reader for the file this module writes, because every caller wants the same fallback
    and each hand-rolled copy has to decide the same three things: that a missing file is
    "does not say" rather than an error, that an unreadable one is too, and that a directory
    with no build in it answers the same way. `artifact_checkpoint` is deliberately not
    routed through here: it reads one field out of whichever of THREE files carries it, so
    the file is its variable rather than its constant.
    """
    try:
        recorded = json.loads((Path(artifact_dir) / "metadata.json").read_text())
    except (OSError, ValueError):
        return {}
    return recorded if isinstance(recorded, dict) else {}


def artifact_toolchain(artifact_dir) -> dict[str, str]:
    """The toolchain recorded in ``<artifact_dir>/metadata.json``, empty when there is none.

    Read back rather than recomputed, because `axzoo report` REUSES an artifact it finds
    already built. Recomputing would stamp the shell that measured the numbers onto a
    directory some earlier shell compiled, which is the one claim this field exists to stop.
    """
    toolchain = artifact_metadata(artifact_dir).get("toolchain")
    return toolchain if isinstance(toolchain, dict) else {}


def write_artifact_metadata(
    artifact_dir,
    *,
    compiled_seq_lens: Iterable[int],
    model_name: str,
    num_calibration_samples: int | None = None,
    calibration_source: str | None = None,
    image_size: Iterable[int] | None = None,
    calibration: dict | None = None,
    target_control_ir: bool = False,
    build_timing: dict | None = None,
    prefill_batch_size: int = 1,
    decode_batch_size: int = 1,
) -> None:
    """Write ``<artifact_dir>/metadata.json``: what this artifact was actually built at.

    The eval driver (``llm_runner.axscript_target_for``) reads this back to bound the
    scored sequence and to label the accuracy CSV, refusing rather than falling back to a
    build config's declared default. A config default describes the model's stated
    intent, not necessarily what THIS directory was compiled at (a sweep or a `--seq-len`
    override can compile a different length into the same shape of artifact). So the
    compile step that knows the true value writes it here instead of leaving eval to
    infer it. ``compiled_seq_lens`` is a list (today always one entry) so a future
    multi-bucket compile has somewhere to declare every length it produced.

    Neutral toolkit (stdlib only, no torch/numpy), so the vision AxScript build can adopt
    the same file for its own compiled run sizes (e.g. image_size) without a new writer.

    ``toolchain`` is what COMPILED this directory (`build_toolchain`), recorded at build time
    because `axzoo report` measures an artifact it may find already built: asked later, the
    shell doing the asking is not necessarily the one that produced the numbers.

    ``calibration_source``, ``num_calibration_samples`` and ``image_size`` are facts a
    VISION-language build knows and nothing downstream can recover. The source is the
    load-bearing one: it names the corpus the build calibrated on
    (``calibration_data.source_label``), and the eval refuses an artifact that does not
    record one, because builds before it calibrated on the DocVQA split the benchmark scores.
    All three are optional so a text model writes the same file it always did.

    ``calibration`` is what the calibration ran on (``shared.hardware.calibration_record``:
    torch device, thread count, CPU kernel family). Those decide the calibrated weights, so
    two artifacts of one model are comparable only when it matches.

    ``build_timing`` is what the build cost, from ``shared.build_timing``: ``calibration_s``
    and ``compile_s`` in wall-clock seconds, and ``calibration_reused`` when the build loaded
    a quantized bundle instead of calibrating. `axzoo report` reads it back
    (:func:`artifact_build_timing`), so an artifact measured somewhere else than where it was
    built still reports its build cost. Empty or None writes no key.
    ``prefill_batch_size`` / ``decode_batch_size`` are recorded, both, only when either is not
    1: a vision-language build has no ``pipeline.json`` at its root to say it is batched, and a
    batch-1 artifact's file stays what it always was.
    """
    payload: dict = {
        "compiled_seq_lens": [int(n) for n in compiled_seq_lens],
        "model_name": model_name,
        "toolchain": build_toolchain(),
    }
    if num_calibration_samples is not None:
        payload["num_calibration_samples"] = int(num_calibration_samples)
    if calibration_source is not None:
        payload["calibration_source"] = str(calibration_source)
    if image_size is not None:
        payload["image_size"] = [int(n) for n in image_size]
    if calibration is not None:
        payload["calibration"] = dict(calibration)
    if target_control_ir:
        payload["target_control_ir"] = True
    if (int(prefill_batch_size), int(decode_batch_size)) != (1, 1):
        payload["prefill_batch_size"] = int(prefill_batch_size)
        payload["decode_batch_size"] = int(decode_batch_size)
    if build_timing:
        payload[BUILD_TIMING_KEY] = dict(build_timing)
    _write_metadata(artifact_dir, payload)


#: The ``metadata.json`` key a build's phase times live under
#: (see :func:`write_artifact_metadata`).
BUILD_TIMING_KEY = "build_timing"
_TIMED_PHASES = ("calibration_s", "compile_s")


def _write_metadata(artifact_dir, payload: dict) -> None:
    """Replace ``metadata.json`` in one step, never leaving a torn file behind.

    The file is the "build finished" marker (``decision.shared.entry.is_built``) and the eval
    RAISES on one it cannot parse, so a write cut short (a signal, a full disk) must leave the
    previous file whole rather than half of the new one.
    """
    path = Path(artifact_dir) / "metadata.json"
    staged = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        staged.write_text(json.dumps(payload, indent=2))
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def record_build_timing(artifact_dir, timing: dict) -> None:
    """Add a build's phase times to the ``metadata.json`` an earlier step already wrote.

    For a compile path whose authoring step writes the file itself
    (``DecoderLayerImplementation.bind_and_author``) and whose caller holds the times: every
    other key is kept as it was, and so is a phase an earlier call recorded (the compile, then
    the calibration its bundle cost).
    """
    if not timing:
        return
    payload = artifact_metadata(artifact_dir)
    if not payload:
        # Never the writer of the file: it is the "build finished" marker, so a directory whose
        # authoring step did not write it (or wrote one that cannot be read) stays as it is.
        return
    recorded = payload.get(BUILD_TIMING_KEY)
    payload[BUILD_TIMING_KEY] = {**(recorded if isinstance(recorded, dict) else {}), **timing}
    _write_metadata(artifact_dir, payload)


def artifact_build_timing(artifact_dir) -> dict:
    """The phase times ``<artifact_dir>/metadata.json`` records, ``{}`` when it records none.

    An artifact built before the times were recorded, or one whose entry is not what a build
    writes, reads as recording none rather than raising: the report shows n/a for it. Only a
    finite, non-negative number is a time, and ``calibration_reused`` only a real bool.
    """
    recorded = artifact_metadata(artifact_dir).get(BUILD_TIMING_KEY)
    if not isinstance(recorded, dict):
        return {}
    timing: dict = {}
    for key in _TIMED_PHASES:
        value = recorded.get(key)
        if type(value) in (int, float) and math.isfinite(value) and value >= 0:
            timing[key] = value
    if recorded.get("calibration_reused") is True:
        timing["calibration_reused"] = True
    return timing


def decoder_batches(artifact_dir) -> tuple[int, int]:
    """(prefill, decode) batch a two-tower artifact's decoder was compiled at.

    Read off ``text/pipeline.json``, which the decoder's compile writes: a decode batch that is
    not stated is ``batch_size`` (else 1, a build from before batching), and a prefill batch
    that is not stated is the decode batch. A file that cannot be read states no batch.
    """
    try:
        pipeline = json.loads((Path(artifact_dir) / "text" / "pipeline.json").read_text())
    except (OSError, ValueError):
        pipeline = {}
    if not isinstance(pipeline, dict):
        pipeline = {}
    decode = int(pipeline.get("decode_batch_size") or pipeline.get("batch_size") or 1)
    return int(pipeline.get("prefill_batch_size") or decode), decode


def refuse_batched_artifact(artifact_dir) -> None:
    """Raise ValueError when ``artifact_dir`` holds a batched decoder.

    Every one-request driver (a family's run and benchmark CLIs, its HF shim, the eval's
    adapters) feeds batch-1 inputs: a uniform batched decoder would get one row where it
    expects N, and a split one has no ``prefill`` graph at all. Refused by name, pointing at
    what drives a batch.
    """
    prefill, decode = decoder_batches(artifact_dir)
    if (prefill, decode) == (1, 1):
        return
    split = " --split-batch" if prefill == 1 else ""
    raise ValueError(
        f"{artifact_dir} holds a batched decoder (prefill {prefill}, decode {decode}); this "
        "path drives one request at batch 1. Measure it with `axzoo report <card> --backend "
        f"axscript --measure perf --batch-size {decode}{split}`, drive rows with "
        "`model_axscript.llm.vlm_batch.drive_rows`, or build a batch-1 artifact."
    )


def artifact_checkpoint(artifact_dir) -> str | None:
    """The checkpoint an artifact was built from, or None when nothing here records one.

    :func:`write_artifact_metadata` records it as ``model_name``; a text build also writes
    ``repo_id`` into its ``pipeline.json``, and an artifact built before either did carries
    the quantization cache key; a vision build records it as ``repo_id`` in ``meta.json``.
    Read in that order. A missing or unreadable file means "does
    not say" rather than an error, so a caller can treat "nothing built here" and "a build
    that did not record it" the same way.

    Both entry points read the checkpoint through this, because the weights are compiled in:
    a run over an existing directory has to tokenize and score with the checkpoint THAT
    directory was built from, and a card's default describes what a build would use today.
    """
    directory = Path(artifact_dir)
    for name, field in (
        ("metadata.json", "model_name"),
        ("pipeline.json", "repo_id"),
        (Path("quantized_model") / "cache_key.json", "repo_id"),
        ("meta.json", "repo_id"),
    ):
        try:
            data = json.loads((directory / name).read_text())
        except (OSError, ValueError):
            continue
        # An older build from a keyless bundle recorded its key as null.
        recorded = data.get(field) if isinstance(data, dict) else None
        if recorded:
            return recorded
    return None


def built_generation(artifact_dir) -> str:
    """The hardware generation ("OMEGA"/"EUROPA") an artifact was compiled for.

    Read from `pipeline.json`'s `generation`, upper-cased; a manifest that records none
    predates the field and was built for Omega, the only generation there was.
    """
    pipeline = json.loads((Path(artifact_dir) / "pipeline.json").read_text())
    return str(pipeline.get("generation") or "OMEGA").upper()


def weights_output_dir(base, requested: str | None, shipped: str) -> Path:
    """Where a build from ``requested`` lands when the caller names no directory.

    ``base`` itself for the card's own checkpoint, else ``<base>-<key>`` keyed to the weights:
    a shared directory would let a later `run` without `--weights` load the customer's
    artifact and report it as the shipped model. The key is the checkpoint, a local directory
    by its resolved path, so `run --weights X` finds the build that `build --weights X` wrote.
    A local path that is not there is refused: it would key to another directory and read as
    a build that never happened.
    """
    base = Path(base)
    if requested is None or requested == shipped:
        return base
    if requested.startswith(("/", "./", "../")) and not Path(requested).is_dir():
        raise SystemExit(
            f"--weights {requested}: no such directory. A local checkpoint is keyed by where "
            "it is, so `build` and every later verb need it at that path."
        )
    key = _checkpoint_key(requested).encode()
    return base.with_name(f"{base.name}-{hashlib.sha1(key).hexdigest()[:8]}")


def _checkpoint_key(checkpoint: str) -> str:
    """One spelling per checkpoint: `./ft`, `ft/` and `$PWD/ft` are one local directory."""
    path = Path(checkpoint)
    return str(path.resolve()) if path.is_dir() else checkpoint


def checkpoint_conflict(artifact_dir, requested: str | None) -> str | None:
    """Why ``requested`` cannot be honoured against the artifact already in the directory.

    Returns None when there is nothing to refuse: no checkpoint asked for, no artifact to
    read one off, or the two agree. The weights are compiled in as hard as the context
    length, so honouring the artifact that is there and labelling it with the checkpoint
    that was asked for is how a number gets attributed to weights nobody measured.

    One text for both families, so a text card and a vision-language card cannot drift into
    saying it two different ways.
    """
    built_from = artifact_checkpoint(artifact_dir)
    if requested is None or built_from is None:
        return None
    if _checkpoint_key(requested) == _checkpoint_key(built_from):
        return None
    return (
        f"{artifact_dir} was built from {built_from}, not {requested}. Run `build` to "
        f"compile it from your checkpoint, or pass --output-dir to keep both."
    )


def rows_phase(phase: str, rows: int) -> str:
    """The name of ``phase`` compiled over ``rows`` MTP rows: ``"verify_r4"``.

    An MTP rows phase is a speculative-decoding graph (an MTP draft, or the verify / commit of
    the drafted tokens) over a fixed number of token rows of ONE sequence. These rows are not
    batch rows: the batch axis (``decode_batch_size``, a layer kernel's ``batch * seq`` rows)
    is a separate dimension and never appears in a phase name.
    """
    return f"{phase}_r{rows}"


def split_rows_phase(name: str) -> tuple[str, int | None]:
    """Split an MTP rows phase: ``"verify_r4"`` (or graph ``"verify_r4_lm_head"``) ->
    ("verify", 4); any other name -> (name, None). See ``rows_phase``."""
    m = re.search(r"_r(\d+)(?=_|$)", name)
    return (name, None) if m is None else (name[: m.start()], int(m.group(1)))


def not_built(tag: str, artifact_dir) -> str:
    """The refusal for a verb that reads an artifact where none is built. Only `build`
    compiles: a mistyped --output-dir must not start an hours-long build."""
    return (
        f"nothing is built in {artifact_dir}: run `build {tag}` with the same --weights and "
        "--output-dir first"
    )


def validate_run_size(value: int, supported: tuple[int, ...], name: str) -> None:
    """Reject a run size the model has not been measured at, before the compile starts.

    ``context_len`` (LLM) and ``image_size`` (vision) size the device buffers. An
    unmeasured size does not fail at compile: it fails on chip as a hang at prefill or a
    saturated LUT, minutes later and far from the cause. So each model declares the set it
    has been measured at and this rejects anything outside it. Widening the set is a
    deliberate edit backed by a measurement on the target part - the ceiling is AIPU DRAM,
    so a 16GB part admits sizes a 4GB part does not.
    """
    if value not in supported:
        raise AxScriptArtifactError(
            f"{name}={value} has not been validated for this model; measured sizes are "
            f"{sorted(supported)}. Measure it on the target device first, then add it to "
            f"the model's supported set - do not widen the set to make a build pass."
        )


def decoder_tower(artifact_dir):
    """The directory inside a build that holds the decoder's ``pipeline.json``.

    A text-only build writes ``pipeline.json`` at the top of its artifact directory. A
    multi-tower build (a VLM: a vision encoder plus a decoder) writes one directory per
    tower and keeps the artifact root for the HuggingFace metadata that makes the whole
    thing loadable, so its decoder contract lives one level down under ``text/``.

    Resolving that here, rather than at each caller, is what lets ONE eval adapter score
    every LLM in the tree. A VLM routed through a second adapter would report a perplexity
    that is comparable with no other number in the zoo, which is the failure the single
    accuracy path exists to prevent.

    Returns ``artifact_dir`` unchanged when it already holds a ``pipeline.json`` (so a
    caller that has already resolved a tower may pass it straight back in), the ``text/``
    subdirectory when that holds one, and otherwise ``artifact_dir`` again -- the caller's
    own "no pipeline.json here" error names the directory the user actually passed.
    """
    artifact_dir = Path(artifact_dir)
    if (artifact_dir / "pipeline.json").is_file():
        return artifact_dir
    text = artifact_dir / "text"
    if (text / "pipeline.json").is_file():
        return text
    return artifact_dir
