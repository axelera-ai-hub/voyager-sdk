# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Copies of one build on one chip: data parallel, one process per copy, all timed at once.

A copy is a separate process because a loaded model lives in process-wide state that holds one
reservation (axten keeps a module-level cache and releases every model before it loads the
next), so N copies in one process are one copy. The copies load ONE AFTER ANOTHER, each ready
before the next starts, so a copy that cannot load is a capacity limit at that count rather than
a race between simultaneous loads; only then are they released together, so each copy's latency
is measured under the load of all of them.

    python -m model_axscript.shared.copies <module:function> <json kwargs> <iters> <warmup>

is the worker: `function(**kwargs)` loads one copy and returns `(call, release, device)`,
`device` being the part the copy opened as the runtime names it (None when unreadable). A `call`
may return a dict of numbers (an LLM generation's first-token latency and decode rate are not one
wall-clock figure): the worker reports their per-key medians beside its own. A copy
is never killed while it may hold a device: closing its stdin tells it to stop, which it does
between calls and then releases; that includes its parent dying. Only a copy that ignores that
past a grace period is terminated, and SIGTERM still unwinds through its release. One that
outlives that too is left running and named in a warning, never killed mid-release.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import queue
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

READY, GO, RESULT = "copies:ready", "copies:go", "copies:ms "
#: Seconds a copy may take to load and warm up, and to finish its timed calls once started;
#: and how long a stopped copy gets to release before it is terminated, then given up on.
LOAD_TIMEOUT_S, RUN_TIMEOUT_S, STOP_GRACE_S = 900.0, 1800.0, 60.0
#: The model tree: what a copy imports, and where it runs.
_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


class CopiesFailed(RuntimeError):
    """A copy did not load, hung, or did not finish: which copy, and the error it gave."""


def time_copies(
    target: str,
    kwargs: dict,
    copies: int,
    *,
    iters: int = 20,
    warmup: int = 3,
    device: str | None = None,
):
    """Time `copies` concurrent copies of the build `target(**kwargs)` loads.

    Returns `{'ms': median of the per-copy medians, 'fps': per-copy rate from it,
    'per_copy_ms': [...], 'devices': [...], 'metrics': {...}, 'per_copy_metrics': [...]}`:
    per-copy figures under the load of every copy, and the part each copy opened.
    `per_copy_metrics` holds each copy's per-key medians of what its `call` returned (empty when
    it returns nothing), and `metrics` their median across copies for the keys every copy
    reported. The chip's rate is `copies` times `fps`. Raises `CopiesFailed` naming the copy
    that failed and its error, and when `device` is given, naming a copy that opened another
    part (a pin a loader did not honour would otherwise time several chips as one). Paths in
    `kwargs` must be absolute: a copy runs in the model tree, not the caller's directory.
    """
    if copies < 1 or iters < 1 or warmup < 1:
        # warmup too: a model may reserve its device on the first call, not at load, and a copy
        # must hold its reservation before the next one starts loading.
        raise ValueError(
            f"copies, iters and warmup must be at least 1: {copies}, {iters}, {warmup}"
        )
    argv = [sys.executable, "-m", __name__, target, json.dumps(kwargs), str(iters), str(warmup)]
    workers, logs, lines, opened = [], [], [], []
    try:
        for i in range(copies):
            # stderr to a file, not a pipe nobody reads, which would fill and stall the copy.
            # Run in the tree it imports (`-m` puts the cwd first on the path) and in its own
            # session, so a Ctrl-C reaches this process alone and stops the copies in order.
            logs.append(tempfile.TemporaryFile(mode="w+"))
            try:
                worker = subprocess.Popen(
                    argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=logs[i],
                    text=True,
                    errors="replace",  # one stray byte must not kill the reader thread
                    cwd=_ROOT,
                    env=_child_env(),
                    start_new_session=True,
                )
            except OSError as exc:
                raise CopiesFailed(f"copy {i + 1} of {copies} could not start: {exc}") from exc
            workers.append(worker)
            lines.append(_drain(workers[i]))
            line = _next(lines[i], READY, LOAD_TIMEOUT_S)
            if line is None or line is TIMED_OUT:
                raise CopiesFailed(
                    _failure(i, copies, "did not load", workers[i], logs[i], line is TIMED_OUT)
                )
            opened.append(line.split(READY, 1)[1].strip() or None)
            if device is not None and opened[i] != device:
                raise CopiesFailed(f"copy {i + 1} of {copies} opened {opened[i]}, not {device}")
        for i, worker in enumerate(workers):
            try:
                worker.stdin.write(GO + "\n")
                worker.stdin.flush()
            except OSError:
                raise CopiesFailed(_failure(i, copies, "died before timing", worker, logs[i]))
        per_copy, per_copy_metrics = [], []
        # One deadline for the timed phase: N stuck copies must not wait N times as long.
        deadline = time.monotonic() + RUN_TIMEOUT_S
        for i in range(copies):
            line = _next(lines[i], RESULT, deadline - time.monotonic())
            try:
                fields = line.split(RESULT, 1)[1].split(None, 1)
                per_copy.append(float(fields[0]))
                per_copy_metrics.append(json.loads(fields[1]) if len(fields) > 1 else {})
            except (AttributeError, IndexError, ValueError):
                raise CopiesFailed(
                    _failure(i, copies, "did not finish", workers[i], logs[i], line is TIMED_OUT)
                )
    finally:
        _stop(workers)
        for log in logs:
            log.close()
    ms = statistics.median(per_copy)
    fps = 1000.0 / ms if ms > 0 else 0.0
    shared = set.intersection(*(set(m) for m in per_copy_metrics)) if per_copy_metrics else set()
    metrics = {key: statistics.median(m[key] for m in per_copy_metrics) for key in sorted(shared)}
    return {
        "ms": ms,
        "fps": fps,
        "per_copy_ms": per_copy,
        "devices": opened,
        "metrics": metrics,
        "per_copy_metrics": per_copy_metrics,
    }


def _child_env() -> dict[str, str]:
    """This environment with the model tree on the path: it ships no distribution."""
    existing = os.environ.get("PYTHONPATH")
    root = str(_ROOT)
    return {**os.environ, "PYTHONPATH": f"{root}{os.pathsep}{existing}" if existing else root}


def _drain(worker) -> queue.Queue:
    """Every stdout line of `worker`, read as it is written so a chatty copy never stalls on a
    full pipe; None marks the end of its output."""
    lines: queue.Queue = queue.Queue()

    def pump():
        for line in worker.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    return lines


#: What `_next` returns when the deadline passed, told apart from the end of the copy's output.
TIMED_OUT = object()


def _next(lines: queue.Queue, marker: str, timeout: float):
    """The next line holding `marker` (a library may print onto the same line); None when the
    copy's output ends, `TIMED_OUT` when `timeout` passes first."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            line = lines.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            return TIMED_OUT
        if line is None:
            return None
        if marker in line:
            return line


def _stop(workers) -> None:
    """Stop every copy so it releases its reservation: close its stdin, which it reads as stop
    between calls; terminate one still running after the grace period; leave one that outlives
    that too, with a warning naming it. Killing it could cut its release short and leave the
    reservation held, and waiting on it would hang the caller instead."""
    for worker in workers:
        try:
            worker.stdin.close()
        except OSError:
            pass
    deadline = time.monotonic() + STOP_GRACE_S
    for worker in workers:
        try:
            worker.wait(timeout=max(0.0, deadline - time.monotonic()))
            continue
        except subprocess.TimeoutExpired:
            worker.terminate()
        try:
            worker.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            logger.warning(
                "copy pid %d is still running %.0f s after it was told to stop; left running "
                "so its release is not cut short. If it stays, its device needs "
                "`axdevice --reload-firmware`",
                worker.pid,
                2 * STOP_GRACE_S,
            )


#: A traceback's last line: the exception that stopped the copy.
_EXCEPTION = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Failed|Interrupt|Exit)\b")


def _failure(i: int, copies: int, what: str, worker, log, timed_out: bool = False) -> str:
    """`copy <i> of <n> <what>: <cause>`: the exception the copy died on, else its last line;
    a copy whose deadline passed timed out, which says so. Decided by the caller from the
    deadline, never from `poll()`: a copy whose output just ended may not be reaped yet."""
    _stop([worker])  # also waits for it, so its log is complete
    if timed_out:
        return f"copy {i + 1} of {copies} {what}: timed out, still running at the deadline"
    log.seek(0)
    text = [line.strip() for line in log.read().splitlines() if line.strip()]
    cause = next((line for line in reversed(text) if _EXCEPTION.match(line)), None)
    cause = cause or (text[-1] if text else f"exit {worker.returncode}, no output")
    return f"copy {i + 1} of {copies} {what}: {cause[:400]}"


def _worker(target: str, kwargs: dict, iters: int, warmup: int) -> None:
    import signal

    # A terminate still releases: SIGTERM unwinds through the `finally` below instead of
    # ending the process with the reservation held (it lands between device calls).
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    go, stop = threading.Event(), threading.Event()

    def listen():
        # "go" starts the timed calls; the end of stdin (closed, or the parent gone) stops.
        for line in sys.stdin:
            if line.strip() == GO:
                go.set()
        stop.set()
        go.set()

    threading.Thread(target=listen, daemon=True).start()
    module, function = target.split(":")
    release = None
    try:
        call, release, device = getattr(importlib.import_module(module), function)(**kwargs)
        for _ in range(warmup):
            if stop.is_set():
                return
            call()
        print(f"\n{READY} {device or ''}", flush=True)
        go.wait()
        samples, reported = [], []
        for _ in range(iters):
            if stop.is_set():
                return
            start = time.perf_counter()
            result = call()
            samples.append(time.perf_counter() - start)
            if isinstance(result, dict):
                reported.append(result)
        keys = set.intersection(*(set(r) for r in reported)) if reported else set()
        medians = {key: statistics.median(r[key] for r in reported) for key in sorted(keys)}
        tail = f" {json.dumps(medians)}" if medians else ""
        print(f"\n{RESULT}{1000.0 * statistics.median(samples)}{tail}", flush=True)
    finally:
        if release is not None:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a release is never cut short
            release()


if __name__ == "__main__":
    _worker(sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
