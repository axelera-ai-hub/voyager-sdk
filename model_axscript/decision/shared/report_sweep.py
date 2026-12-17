# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""One `axzoo report` perf row for a decision card: build (or reuse) the artifact at one context
length, then time one decision through the card's own `benchmark` seam.

The row is what `python -m model_axscript.decision benchmark` prints, so a report number and a
number a reader takes by hand are one measurement. A build or device failure is a row with a
`status`, not a crash, as for every other family. A build narrower than the chip is also run as
many times as the chip holds it (`measure_copies`, `bringup.allium` WholeChipIsAccounted).
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import logging
from pathlib import Path
from time import perf_counter

from model_axscript import registry
from model_axscript.decision.shared.entry import is_built
from model_axscript.llm.shared.context_sweep import (
    PreparationFailure,
    _chip_cores,
    _classify_failure,
    _timing_fields,
)
from model_axscript.shared.artifact_contract import artifact_toolchain
from model_axscript.shared.runtime import required_sub_devices

logger = logging.getLogger(__name__)


def _package(stem: str):
    tags = [t for t, d in registry.models().items() if d.name == stem]
    if len(tags) != 1:
        raise KeyError(f"{stem!r} names {len(tags)} registered models, not one")
    return importlib.import_module(registry.package(tags[0]))


def sweep_one(
    stem: str, context_len: int, device, out_root: Path, *, reuse_existing=False, batch_size=1
):
    """Measure one context length. Returns `{'runs': [row], 'device': ..., 'toolchain': ...}`.

    `batch_size` above 1 measures the batched build (`ctx<N>-b<B>`, beside the batch-1 `ctx<N>`):
    its row times one call of B question rows and is never scored (BatchRowTakesNoAccuracy).
    A card whose decoder carries no batch axis (Kev's) raises `PreparationFailure` before it
    builds: the compile would refuse it only after the calibration.
    """
    package = _package(stem)
    suffix = f"-b{batch_size}" if batch_size > 1 else ""
    artifact_dir = Path(out_root) / stem / f"ctx{context_len}{suffix}"
    config = dataclasses.replace(package.make_config(artifact_dir), context_len=context_len)
    if batch_size > 1:
        from model_axscript.llm.implementation import get_implementation

        if not get_implementation(config.implementation).supports_batching:
            raise PreparationFailure(
                f"{stem}: implementation {config.implementation!r} cannot carry a batch axis "
                f"(supports_batching is off), so --batch-size {batch_size} cannot be built"
            )
        config = dataclasses.replace(
            config, prefill_batch_size=batch_size, decode_batch_size=batch_size
        )
    # `cores` is what the run reserved, so it is set only once the device holds the build.
    row = {"context_len": context_len} | ({"batch_size": batch_size} if batch_size > 1 else {})

    built = None
    if not (reuse_existing and is_built(artifact_dir)):
        started = perf_counter()
        try:
            _build(package, config)
        except Exception as exc:  # noqa: BLE001 - a build failure is a ROW, not a crash
            # No `cores`: a size that never compiled reserved nothing.
            failed = row | {"status": "FAILED", "note": str(exc)[:200]}
            return {"runs": [failed], "device": None}
        built = round(perf_counter() - started)

    model = None
    try:
        model = package.load_device(artifact_dir, device)
        # What the run RESERVED, as every row states it, read as soon as it is held so a run
        # that fails while timed still names it: a build whose memory pools span more
        # sub-devices than it computes on holds them all, and that is the width copies divide.
        row["cores"] = _reserved(artifact_dir, model._runtime._device)
        timing = package.benchmark(model, config)
    except Exception as exc:  # noqa: BLE001 - a device failure is a ROW, not a crash
        status = _classify_failure(exc)
        return {"runs": [row | {"status": status, "note": str(exc)[:200]}], "device": None}
    finally:
        if model is not None:
            model.release()
    measured_on = timing.pop("device_used", None)
    row |= timing
    if built is not None:
        row["build_s"] = built
    # Off the artifact, which its build (LLM or VLM) timed: a reused one states it too.
    row |= _timing_fields(artifact_dir)
    rows = [row]
    # Copies load the batch-1 build (`load_copy`); a batched row is one build's own measurement.
    if measured_on and batch_size == 1:
        copies = measure_copies(stem, context_len, row["cores"], measured_on, out_root)
        # The copies run the same artifact, so they state the same build cost.
        rows += [r if "status" in r else r | _timing_fields(artifact_dir) for r in copies]
    # What COMPILED the artifact, read back off it: a reused directory may predate this shell.
    return {"runs": rows, "device": measured_on, "toolchain": artifact_toolchain(artifact_dir)}


def _build(package, config) -> None:
    """Compile `config.artifact_dir` the way the card's own `build` verb does: a two-tower card
    (it declares `compile_towers`) through the VLM build and its calibration, a text one through
    the LLM build."""
    if hasattr(package, "compile_towers"):
        from model_axscript.vlm.shared.entry import build as build_towers

        build_towers(config, package.compile_towers)
        return
    from model_axscript.llm.generate import build_artifact

    build_artifact(config)


def _reserved(artifact_dir: Path, device) -> int:
    """The sub-devices the loaded build holds: its one graph's, or for a two-tower build the
    wider tower's, since both towers share one connection."""
    graphs = [artifact_dir / "model.json"]
    if not graphs[0].is_file():
        graphs = [artifact_dir / "text" / "model.json", artifact_dir / "vision" / "model.json"]
    return max(required_sub_devices(json.loads(g.read_text()), device) for g in graphs)


def load_copy(stem: str, context_len: int, out_root: str, device: str):
    """One copy of the built `context_len` artifact, for `shared.copies`: the timed call (one
    decision), the release that gives its reservation back, and the part it opened."""
    import os

    package = _package(stem)
    artifact_dir = Path(out_root) / stem / f"ctx{context_len}"
    # A copy loads; it never builds: copies compiling into one directory race.
    if not is_built(artifact_dir):
        raise FileNotFoundError(f"no built artifact at {artifact_dir}; copies load, never build")
    config = dataclasses.replace(package.make_config(artifact_dir), context_len=context_len)
    os.environ["AXELERA_METIS_DEVICE"] = str(device)
    model = package.load_device(artifact_dir, device)
    try:
        call, _ = package.decision_call(model, config)
        opened = model._runtime._device.name
    except BaseException:
        model.release()
        raise
    return call, model.release, opened


def measure_copies(stem: str, context_len: int, cores: int, device: str, out_root) -> list[dict]:
    """The build run `chip // cores` times at once, each copy on its own reservation, pinned to
    `device`: per-copy decision latency under the load of every copy. A chip that holds one copy
    gets no row; copies that do not fit are a FAILED row saying which and why."""
    from model_axscript.shared.copies import CopiesFailed, time_copies

    try:
        copies = _chip_cores(device) // cores
    except Exception as exc:  # noqa: BLE001 - the measured row stands without copies
        # A part whose generation cannot be read must not take the finished one-copy row down;
        # with no copies row the whole-chip gate names the chip as unaccounted.
        logger.warning(
            "[decision-sweep] %s: no copies, chip of %s unreadable: %s", stem, device, exc
        )
        return []
    if copies <= 1:
        return []
    row = {
        "context_len": context_len,
        "cores": cores,
        "instances": copies,
        "ai_cores": cores * copies,
    }
    kwargs = {
        "stem": stem,
        "context_len": context_len,
        "out_root": str(Path(out_root).resolve()),  # a copy runs in the model tree
        "device": device,
    }
    try:
        timing = time_copies(f"{__name__}:load_copy", kwargs, copies, device=device)
    except CopiesFailed as exc:
        return [row | {"status": "FAILED", "note": str(exc)}]
    return [row | {"ttft_ms": round(timing["ms"], 1)}]
