# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Wall-clock time of a build's two phases: calibration and compile.

A build times its phases where they already happen, inside one `recording()`:

    with build_timing.recording() as timing:
        with build_timing.calibrating():
            bundle = quantize(...)
        with build_timing.compiling():
            compile(bundle)
    write_artifact_metadata(..., build_timing=timing)

The two are kept apart because they scale apart: a calibration runs once per model and is
often the hours of a bring-up, a compile runs once per context size. A phase entered twice in
one recording is summed (a VLM compiles a text tower and a vision tower), and a phase nested
in a phase of the same name is counted once, so an entry and its pipeline may both mark one.
Outside a recording a phase is a no-op, so a pipeline called on its own still runs.

Stdlib only: the LLM and VLM builds record through it, beside a stdlib-only metadata writer.
An AxScript vision build does not time itself.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator

CALIBRATION_S = "calibration_s"
COMPILE_S = "compile_s"
#: Set when the build loaded an existing quantized bundle instead of calibrating: its
#: `calibration_s` is then the bundle's own, paid once by the build that made it.
CALIBRATION_REUSED = "calibration_reused"

_clock = time.perf_counter
_recordings: list[dict] = []
_open: list[set[str]] = []


@contextlib.contextmanager
def recording() -> Iterator[dict]:
    """Collect the phases timed inside, into the dict yielded (seconds, one decimal)."""
    timing: dict = {}
    _recordings.append(timing)
    _open.append(set())
    try:
        yield timing
    finally:
        _open.pop()
        _recordings.pop()


@contextlib.contextmanager
def _phase(name: str) -> Iterator[None]:
    if not _recordings or name in _open[-1]:
        yield
        return
    _open[-1].add(name)
    timing = _recordings[-1]
    started = _clock()
    try:
        yield
    finally:
        _open[-1].discard(name)
        timing[name] = round(timing.get(name, 0.0) + _clock() - started, 1)


def calibrating():
    """Time the calibration: what the build path marks as one (an LLM build includes loading
    the reference model; a VLM pipeline marks the calibration forwards and quantization)."""
    return _phase(CALIBRATION_S)


def compiling():
    """Time the compile: authoring and code-generating the device graphs."""
    return _phase(COMPILE_S)
