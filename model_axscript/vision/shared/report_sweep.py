# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Measure one vision model's PERF for its report: latency and fps per core count.

The vision analogue of `llm/shared/context_sweep.py`, and the perf half `axzoo report` calls
for this family. It exists so a vision block is GENERATED: the same numbers typed by hand read
identically and cannot be re-derived, which is how a run size measured at two core counts once
became two invented keys on one row.

One image size is measured at every shard width the family ships, because the shard is a
COMPILE decision (`EncoderConfig.shard`), so each is a different artifact and a different row.
The 1-core baseline and the shipped shard answer different questions and neither substitutes
for the other.

ACCURACY is not here and must not come back. A metric belongs to the zoo, keyed by task: a
dataset iterator in `axelera/evalsuite/vision/datasets` and an evaluator in
`axelera/evalsuite/vision/evaluators`, which `axzoo report` and `axzoo eval` both reach
through `axelera/zoo/runner.py`. This module once dispatched to a harness per task inside
`model_axscript`, and that gave one metric two implementations free to disagree about one
card.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import io
import json
import re
import sys
import textwrap
from pathlib import Path
from time import perf_counter
from typing import Any

from model_axscript.shared.hardware import supported_generation

from .build import timeit
from .builder import device_name, is_built
from .config import EncoderConfig, for_generation

# Driver lines worth keeping with a failure: the ones that name a resource it could not get.
_CAUSE = re.compile(r'^\s*(ERROR|FATAL)[:\s].*(pool|memory|core|L1|L2|DDR).*$', re.M | re.I)


class _Tee:
    """Write to both streams, so capturing the driver's output does not silence the console."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, text: str) -> int:
        for stream in self._streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()


#: Where a formatted traceback starts inside an exception message. Everything before it is
#: the caller's own context; the last line after it is the exception that ended the chain.
_TRACEBACK_START = 'Traceback (most recent call last):'


def _committable(text: str, artifact_dir: Path | None) -> str:
    """`text` with paths inside the artifact written relative to it. `axzoo report` reduces any
    other machine path to its file name when it files the row (`_reports.committable_note`).
    """
    return text if artifact_dir is None else text.replace(f'{artifact_dir}/', '')


def _build_failure_note(exc: Exception, artifact_dir: Path | None = None) -> str:
    """What the build was doing and WHY it stopped, without the frames between the two.

    A compiler exception carries one or more nested worker tracebacks, and a report is a
    committed file a person reads: the caller's context names what was being compiled, the last
    line names the constraint that was not met, and every frame between them is noise in a
    yaml. The whole text stays in the build log, which the block's own `command` reproduces.

    Split on the traceback marker rather than filtered line by line. A filter has to enumerate
    what noise looks like, and each spelling it misses becomes the note's headline: successive
    attempts here were headed by "Traceback (most recent call last):" and then by
    "rv = local_pyfunc(*pyargs)", which are the frames, not the reason.
    """
    text = _committable(str(exc), artifact_dir)
    if _TRACEBACK_START in text:
        context, _, frames = text.partition(_TRACEBACK_START)
        lines = [line.strip() for line in frames.splitlines() if line.strip()]
        reason = ' '.join(
            part for part in (' '.join(context.split()), lines[-1:] and lines[-1]) if part
        )
    else:
        reason = ' '.join(text.split())
    return 'build failed: ' + textwrap.shorten(
        reason or type(exc).__name__, width=400, placeholder=' ...'
    )


def _failure_note(exc: Exception, captured: str, artifact_dir: Path) -> str:
    """Return a note that says what failed AND the driver line explaining why, when there is one.

    Paths are written as `_committable` makes them: the note is committed, and the build root
    is the measuring machine's, not the reader's.
    """
    captured = _committable(captured, artifact_dir)
    seen = list(dict.fromkeys(m.group(0).strip() for m in _CAUSE.finditer(captured)))
    reason = _committable(str(exc), artifact_dir)
    return f'run failed: {reason}' + (f' | driver: {"; ".join(seen)}' if seen else '')


class PreparationFailure(Exception):
    """The model could not be prepared, so no size was attempted and no row exists.

    Same meaning as the LLM sweep's: the checkpoint, its processor or its calibration set
    reads no run size, so a failure there says nothing about the size being measured. A device
    another process holds is the same kind of failure, and aborts the run the same way.
    """


def _is_refusal(exc: BaseException) -> bool:
    """Is `exc` the runtime's refusal of a reservation, matched by TYPE?

    The driver's reason is a stderr print and never part of the exception message. A driver
    that reports a busy device raises `DeviceInUse`; an older one reports it as the same
    builtin `ConnectionError` an unreachable device raises. Either way the connect never reached
    the model, so neither says anything about the card. Only the builtin itself: its
    subclasses (`ConnectionResetError`, `BrokenPipeError`) are a connection that dropped.
    """
    try:
        from axelera.runtime import DeviceInUse
    except ImportError:
        DeviceInUse = ()
    return isinstance(exc, DeviceInUse) or type(exc) is ConnectionError


def shard_widths(config: EncoderConfig | None = None) -> tuple[int, ...]:
    """The shard widths a vision model is measured at: the 1-core baseline and its shard.

    Derived from the config rather than listed, so a model that ships a different shard is
    measured at the shard it ships. Deduplicated, because a model whose shard IS one core
    has one configuration, not the same one twice.
    """
    shard = int((config or EncoderConfig()).shard)
    return (1,) if shard == 1 else (1, shard)


def _package(stem: str):
    """The model package for a config stem, which is where its seams and `make_config` live.

    Asked of the registry rather than joined onto `model_axscript.vision.`: a family may group
    its models by task, and a fixed-depth path would stop resolving the moment one does. The
    directory basename IS the config stem, which `test_axscript_model_dir_matches_stem` gates.
    """
    from model_axscript import registry

    for tag, directory in registry.models().items():
        if directory.name == stem and registry.family(tag) == 'vision':
            return importlib.import_module(registry.package(tag))
    raise PreparationFailure(
        f'no vision model package registers a directory named {stem!r}; the registry holds '
        f'{sorted(registry.models())}'
    )


def _stages(artifact_dir: Path) -> list[str] | None:
    """The ordered stage placements of a compiled artifact, or None for a single stage.

    Read from the artifact's own `pipeline.json`, never assumed: a row states how the model
    was CUT, and the writer of that file is the only thing that knows.
    """
    pipeline = json.loads((artifact_dir / 'pipeline.json').read_text())
    placements = [stage.get('placement') for stage in pipeline.get('stages') or []]
    return placements if len(placements) > 1 else None


def _build_identity(artifact_dir: Path) -> dict[str, Any]:
    """How the artifact was compiled, read off its `pipeline.json` (`_reports.BUILD_KEYS`).

    `axzoo report` carries a build time or a score onto a row only from a row built the same
    way, so the row states the build it measured rather than the one the config asked for.
    """
    pipeline = json.loads((artifact_dir / 'pipeline.json').read_text())
    identity = {
        'implementation': pipeline.get('implementation'),
        'dpu_unroll': bool(pipeline.get('dpu_unroll', False)),
    }
    if pipeline.get('sdpa_weights_zero_point'):
        identity['sdpa_weights_zero_point'] = int(pipeline['sdpa_weights_zero_point'])
    return identity


def _sample_image(config) -> Any:
    """A deterministic image to time on: a mid-grey frame at the model's own input size.

    Perf is what this measures, and the CONTENT of the input does not change a static-shape
    dispatch, so a synthetic frame keeps the sweep independent of any dataset being present.
    Accuracy is the other half and it uses real images.
    """
    from PIL import Image

    size = int(config.image_size or 224)
    return Image.new('RGB', (size, size), (114, 114, 114))


def artifact_dir_name(image_size: int, shard: int, generation: str) -> str:
    """The directory one artifact is compiled into under `<out_root>/<stem>`.

    Omega keeps the name every report cache was built under, so those caches stay valid. Any
    other generation is suffixed, so a Europa run never finds an Omega build to reuse.
    """
    name = f'{image_size}px-c{shard}'
    generation = supported_generation(generation)
    return name if generation == 'OMEGA' else f'{name}-{generation.lower()}'


def measure_one(
    stem: str,
    image_size: int,
    shard: int,
    device,
    out_root: Path,
    reuse: bool,
    generation: str,
):
    """Build (or reuse) one artifact at `image_size` x `shard` for `generation`, and time it.

    Returns a row.
    """
    import os

    package = _package(stem)
    artifact_dir = Path(out_root) / stem / artifact_dir_name(image_size, shard, generation)
    config = dataclasses.replace(
        package.make_config(artifact_dir),
        shard=shard,
        image_size=image_size,
        generation=generation,
    )
    # One copy here; `measure_copies` is the row with several. ai_cores is the derived total a
    # reader compares across rows without doing the multiplication themselves.
    row: dict[str, Any] = {
        'image_size': image_size,
        'shard': shard,
        'instances': 1,
        'ai_cores': shard,
    }
    if device is not None:
        os.environ['AXELERA_METIS_DEVICE'] = str(device)

    built = None
    # NOT model.json: an axten artifact keeps its graph model one directory down, so the old
    # check saw no artifact there and rebuilt every card on every run. `is_built` reads the
    # contract's own entry point, and also rebuilds an artifact compiled as another build.
    if not (reuse and is_built(config)):
        started = perf_counter()
        try:
            # The card's own `build` seam, not a builder named here: two build paths exist
            # under `shared/`, and a card that bakes a head compiles through the other one.
            # Naming one here measured a different artifact than the card ships, or, once
            # that path started refusing what it cannot honour, refused to measure at all.
            package.build(config)
        except Exception as exc:  # noqa: BLE001 - a build failure is a ROW, not a crash
            return row | {'status': 'FAILED', 'note': _build_failure_note(exc, artifact_dir)}
        built = round(perf_counter() - started)
    # Stated before the run can fail, so a failure row says which build it failed on.
    try:
        row |= _build_identity(artifact_dir)
    except (OSError, ValueError) as exc:  # a build that left no readable pipeline.json
        return row | {'status': 'FAILED', 'note': _build_failure_note(exc, artifact_dir)}

    driver = None
    measured_on = None
    # The runtime's exception says an executor could not be created; WHY is a driver print on
    # stderr ("Failed to create memory pool shared_l2"), which `shared.runtime.device_job`
    # documents as not being part of the exception. A row that records only the exception
    # sends the next reader to re-run the case to learn what this run already found out, so
    # the driver's own lines are captured and kept with the failure.
    driver_output = io.StringIO()
    reserved = False
    try:
        # The family seams, so this measures whatever a card actually ships: `load_device`
        # finds the artifact already built above, and `prepare` is hoisted OUT of the timed
        # call because what is timed is the model, not the image decoder.
        with contextlib.redirect_stderr(_Tee(sys.stderr, driver_output)):
            driver = package.load_device(config)
            prepared = package.prepare(_sample_image(config), config)
            # axten reserves the part inside its first dispatch, so a refusal can come from
            # here; after it, the part is held and any failure is the card's.
            package.infer(driver, prepared)
            reserved = True
            timing = timeit(lambda: package.infer(driver, prepared))
            # Read while the part is still held: the release below is what makes it unknowable.
            measured_on = device_name(config, driver)
    except Exception as exc:  # noqa: BLE001 - a device failure is a ROW, not a crash
        if not reserved and _is_refusal(exc):
            raise PreparationFailure(
                f'{device or "the default device"} could not be reserved ({type(exc).__name__}: '
                f'{exc}), so nothing was measured and no row is recorded: a refused reservation '
                f'says nothing about the card. Another process may hold it; free it or pass '
                f'--device.'
            ) from exc
        return row | {
            'status': 'FAILED',
            'note': _failure_note(exc, driver_output.getvalue(), artifact_dir),
        }
    finally:
        # The next core count reserves the same part, and the accuracy leg after it reserves
        # it again: a measurement that keeps its reservation makes the next one fail.
        _release(config, driver)

    row |= {'latency_ms': round(timing['ms'], 2), 'fps': round(timing['fps'], 1)}
    row['device_used'] = measured_on
    if built is not None:
        row['build_s'] = built
    stages = _stages(artifact_dir)
    if stages:
        row['stages'] = stages
    return row


def _release(config, driver) -> None:
    """Give the part back through the builder that loaded `driver`.

    Resolved from the config, never by probing the driver for a `runtime` attribute: the two
    builders hold their reservation in different places, and an axten card holds it in a
    module-level cache the driver has no handle on. A probe therefore gave the part back for one
    builder and silently kept it for the other, so a sweep held a device for every step after it.
    """
    if driver is not None:
        from .builder import release

        release(config, driver)


def load_copy(
    stem: str, image_size: int, shard: int, out_root: str, device, generation: str = 'OMEGA'
):
    """One copy of the built `image_size` x `shard` artifact for `generation`, for
    `shared.copies`: the timed call (the model alone, input prepared outside it, as
    `measure_one` times it), the release that gives its reservation back, and the part it
    opened, read back as `measure_one` reads it."""
    import os

    from .builder import is_built

    artifact_dir = Path(out_root) / stem / artifact_dir_name(image_size, shard, generation)
    package = _package(stem)
    config = dataclasses.replace(
        package.make_config(artifact_dir),
        shard=shard,
        image_size=image_size,
        generation=generation,
    )
    # A copy loads; it never builds. A card's `load_device` compiles what `is_built` does not
    # accept, and N copies compiling into one directory race, then leave a partial artifact.
    if not is_built(config):
        raise FileNotFoundError(f'no built artifact at {artifact_dir}; copies load, never build')
    os.environ['AXELERA_METIS_DEVICE'] = str(device)
    driver = package.load_device(config)
    try:
        prepared = package.prepare(_sample_image(config), config)
        opened = device_name(config, driver)
    except BaseException:
        _release(config, driver)
        raise
    return (lambda: package.infer(driver, prepared)), (lambda: _release(config, driver)), opened


def _chip_cores(device: str) -> int:
    """The AI cores of the part `device` is, from the generation the runtime reports for it (the
    report gate counts the same way), never from its name."""
    from model_axscript.shared.hardware import CORES_PER_HARDWARE
    from model_axscript.shared.runtime import selected_devices

    return CORES_PER_HARDWARE[selected_devices([device]).hardware]


def measure_copies(
    stem: str,
    image_size: int,
    widths: tuple[int, ...],
    device,
    out_root: Path,
    chip: int,
    generation: str = 'OMEGA',
) -> list[dict]:
    """Measured builds run as many times as the chip holds them (`chip // shard` copies, one
    per reservation, all at once): data parallel, so a build narrower than half the chip still
    uses every core it can. Per-copy latency and rate under that load.

    The widest measured build first (the card's own shard, replicated), then narrower ones,
    until one loads. Every attempt is a row, failures included, so each attempted configuration
    replaces the committed row of that configuration and none outlives a run that could not
    repeat it. `device` is the part the single-copy rows were read back from: every copy is
    pinned to it, and a copy that opened another part fails the row.
    """
    from model_axscript.shared.copies import CopiesFailed, time_copies

    out_root = Path(out_root).resolve()  # a copy runs in the model tree, not this directory
    rows = []
    for shard in sorted((w for w in widths if chip // w > 1), reverse=True):
        copies = chip // shard
        row: dict[str, Any] = {
            'image_size': image_size,
            'shard': shard,
            'instances': copies,
            'ai_cores': shard * copies,
        }
        kwargs = {
            'stem': stem,
            'image_size': image_size,
            'shard': shard,
            'out_root': str(out_root),
            'device': device,
            'generation': generation,
        }
        try:
            timing = time_copies(f'{__name__}:load_copy', kwargs, copies, device=device)
        except CopiesFailed as exc:
            rows.append(row | {'status': 'FAILED', 'note': str(exc)})
            continue
        rows.append(
            row
            | {'latency_ms': round(timing['ms'], 2), 'fps': round(timing['fps'], 1)}
            | {'device_used': timing['devices'][0]}
        )
        break
    return rows


def sweep_one(
    stem: str,
    image_size: int,
    device,
    out_root: Path,
    *,
    reuse_existing: bool = False,
    generation: str,
) -> dict:
    """Measure one image size at every shard width the model ships, built for `generation`.

    Returns a report block.

    `{'runs': [...], 'device': ..., 'shard': ...}`, the shape `axzoo report` merges: one row
    per shard width, each carrying its own `shard`, so the two are never mistaken for one
    measurement taken twice. When no measured width already runs as many copies as the chip
    holds (one copy of a build wider than half the chip), copies rows follow
    (`measure_copies`, `bringup.allium` WholeChipIsAccounted).
    """
    package = _package(stem)
    widths = shard_widths(for_generation(package.make_config(Path(out_root) / stem), generation))
    rows = [
        measure_one(stem, image_size, shard, device, out_root, reuse_existing, generation)
        for shard in widths
    ]
    # On the part the rows were read back from: copies left to pick their own would each take
    # whichever board answered first. With no such part (no row measured) there are no copies,
    # and the report gate names the chip as unaccounted.
    measured = tuple(w for w, row in zip(widths, rows) if 'status' not in row)
    measured_on = next((row['device_used'] for row in rows if row.get('device_used')), None)
    if measured and measured_on:
        chip = _chip_cores(measured_on)
        if not any(chip // w == 1 for w in measured):
            rows.extend(
                measure_copies(stem, image_size, measured, measured_on, out_root, chip, generation)
            )
    # The device the rows were actually measured ON, lifted out of them: the block states one
    # part for one measurement. Reported rather than echoed from `device`, because a block that
    # repeats the request cannot show a request that was not honoured, and that is precisely how
    # a run on the wrong device stays invisible.
    measured_on = [row.pop('device_used', None) for row in rows]
    return {'runs': rows, 'device': next((n for n in measured_on if n), None), 'shard': widths[-1]}
