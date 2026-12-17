#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Where one graph call of a built LLM artifact spends its device time, per kernel and per core.

    python -m model_axscript.llm.evaluation.device_ledger <artifact_dir> --device metis-0-c2-0 \\
        --phase both --runs 5 --decode-steps 16

The artifact runs through the same adapter `generate` uses (`model_cls().from_artifact`):
one chunked prefill of `--prompt-len` tokens and `--decode-steps` decode steps per run. A
batched artifact runs as it ships, every lane computed, one sequence in lane 0. For each graph
call it prints the host time of the call (input staging and the device job), the megakernel's
device time, and the device time of each layer-kernel kind, per AI core.

The device times are the runtime's own device log, read while the calls run: every core logs
`[M] <kernel> <cycles> cycles` for each layer kernel it ran and `[B] Megakernel took <cycles>
cycles` once per graph call, and the Megakernel line is what cuts each core's stream into calls.
Core 0's kernels sum to its megakernel less the hand-over between kernels. On cores 1 and up a
kernel includes its waits for the other cores, so those columns do not split a layer into ops.
The log is on for the measured runs only, at warning level; the first run is a warm-up.

What it does not give: ops inside a layer kernel (that is PET's or a cut variant's job), or a
breakdown of the host side of a call.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import dataclasses
import re
import statistics
import threading
import time

M_LINE = re.compile(r"\[M\] (\S+?)(?:_ai_core_kernel_\d+)? (\d+) cycles")
B_LINE = re.compile(r"\[B\] Megakernel took (\d+) cycles")


@dataclasses.dataclass
class DeviceCall:
    """One graph call as one core logged it: its megakernel cycles and its kernels in order."""

    megakernel: int
    kernels: list[tuple[str, int]]


@dataclasses.dataclass
class LedgerRow:
    """Every call of one graph in one phase. Times in ms, one list entry per call."""

    phase: str
    graph: str
    calls: int
    host_ms: list[float]
    megakernel_ms: dict[str, list[float]]
    kinds: dict[str, dict[str, list[float]]]  # kind -> core -> that kind's ms in each call
    per_call: dict[str, int]  # kind -> kernels of that kind in one call


def device_calls(lines: Iterable[str]) -> dict[str, list[DeviceCall]]:
    """Split `<time>\\t<source>\\t<message>` log lines into each core's calls.

    A call is closed by its Megakernel line; kernels after the last one (a call whose line has
    not arrived) are dropped. Every other line, the ELF load included, is ignored.
    """
    calls: dict[str, list[DeviceCall]] = {}
    pending: dict[str, list[tuple[str, int]]] = {}
    for line in lines:
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        _, source, message = parts
        if m := M_LINE.match(message):
            pending.setdefault(source, []).append((m.group(1), int(m.group(2))))
        elif b := B_LINE.match(message):
            kernels = pending.pop(source, [])
            calls.setdefault(source, []).append(DeviceCall(int(b.group(1)), kernels))
    return calls


def ledger(
    host_calls: list[tuple[str, str, float]],
    calls: dict[str, list[DeviceCall]],
    *,
    clock_hz: float,
) -> list[LedgerRow]:
    """Pair the host's graph calls `(phase, graph, seconds)` with each core's calls, in order.

    The pairing is by position, so a core that logged a different number of calls than the host
    made is refused rather than shifted onto the wrong graph.
    """
    for source, seq in calls.items():
        if len(seq) != len(host_calls):
            raise ValueError(
                f"{source} logged {len(seq)} megakernel calls for {len(host_calls)} graph calls"
            )
    ms = 1e3 / clock_hz
    rows: dict[tuple[str, str], LedgerRow] = {}
    for i, (phase, graph, seconds) in enumerate(host_calls):
        row = rows.setdefault((phase, graph), LedgerRow(phase, graph, 0, [], {}, {}, {}))
        row.calls += 1
        row.host_ms.append(seconds * 1e3)
        for source in sorted(calls):
            call = calls[source][i]
            row.megakernel_ms.setdefault(source, []).append(call.megakernel * ms)
            totals: dict[str, int] = {}
            for name, cycles in call.kernels:
                totals[name] = totals.get(name, 0) + cycles
            for name, cycles in totals.items():
                row.kinds.setdefault(name, {}).setdefault(source, []).append(cycles * ms)
                row.per_call.setdefault(name, sum(1 for n, _ in call.kernels if n == name))
    return list(rows.values())


def format_ledger(rows: list[LedgerRow]) -> str:
    """Medians per call, with the range of the host time."""
    med = statistics.median
    out = []
    for row in rows:
        cores = sorted(row.megakernel_ms)
        host = med(row.host_ms)
        mk0 = med(row.megakernel_ms[cores[0]]) if cores else float("nan")
        out.append(
            f"{row.phase} (graph {row.graph}): {row.calls} calls, median ms per call; "
            f"host {host:.3f} [{min(row.host_ms):.3f}, {max(row.host_ms):.3f}], "
            f"host minus {cores[0] if cores else '-'} megakernel {host - mk0:.3f}"
        )
        out.append(f"  {'':28} {'n/call':>6}" + "".join(f" {c:>10}" for c in cores))
        out.append(
            f"  {'megakernel':28} {'':>6}"
            + "".join(f" {med(row.megakernel_ms[c]):10.3f}" for c in cores)
        )
        for kind, per_core in row.kinds.items():
            out.append(
                f"  {kind:28} {row.per_call[kind]:6d}"
                + "".join(
                    f" {med(per_core[c]):10.3f}" if c in per_core else f" {'-':>10}" for c in cores
                )
            )
    return "\n".join(out)


_LOG_LEVEL_AFTER = "err"
"""The level each core's log is left at. The firmware has no read of a source's level, so the
one before cannot be restored; this is the level the runtime's own device tracer
(`axelera.runtime.utils`) leaves a core at."""


class _DeviceLog:
    """The runtime's per-core device log, collected while open, as `<t>\\t<source>\\t<msg>`."""

    def __init__(self, runtime):
        self.ctx, self.device = runtime.ctx, runtime._device
        self.sources = [f"aicore{n}" for n in range(runtime.cores)]
        self.lines: list[str] = []
        self._lock = threading.Lock()

    def _on_log(self, _level, source, message):
        if isinstance(message, bytes):
            message = message.decode("utf-8", "replace")
        now = time.perf_counter()
        with self._lock:
            self.lines += [f"{now:.4f}\t{source}\t{ln}" for ln in str(message).splitlines()]

    def __enter__(self):
        try:
            for source in self.sources:
                self.ctx.device_set_log_level(self.device, source, "wrn")
                self.ctx.device_clear_log(self.device, source)
            self.ctx.device_start_logger(self.device, self.sources, self._on_log)
        except BaseException:
            self._restore_log_levels()
            raise
        return self

    def _restore_log_levels(self):
        for source in self.sources:
            self.ctx.device_set_log_level(self.device, source, _LOG_LEVEL_AFTER)

    def wait_for(self, calls: int, timeout: float = 30.0) -> None:
        """Wait until every core the run used logged `calls` megakernel lines.

        The logger flushes in batches, so a core may lag; one still short at `timeout` raises
        TimeoutError naming it, rather than leaving it out of the ledger.
        """
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                seen = device_calls(list(self.lines))
            short = {s: len(seen.get(s, [])) for s in self.sources if len(seen.get(s, [])) < calls}
            if not short:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "device log incomplete after %.0f s: " % timeout
                    + ", ".join(f"{s} logged {n} of {calls} calls" for s, n in short.items())
                )
            time.sleep(min(0.5, timeout))

    def __exit__(self, *exc):
        try:
            self.ctx.device_stop_logger(self.device)
        finally:
            self._restore_log_levels()


def _clock_hz(runtime) -> float:
    """The core clock the device reports; the generation's nominal clock when it reports none."""
    mhz = runtime.ctx.read_device_configuration(runtime._device).get("clock_profile_core_0")
    if mhz:
        return float(mhz) * 1e6
    from .layer_benchmark import CORE_CLOCK_HZ

    return float(CORE_CLOCK_HZ["europa" if "europa" in str(runtime._device) else "omega"])


def measure(
    artifact_dir,
    *,
    device=None,
    runs: int = 5,
    prompt_len: int | None = None,
    decode_steps: int = 16,
    save_log=None,
) -> list[LedgerRow]:
    """Run the artifact `runs` times after one warm-up run, with the device log on."""
    import torch

    from ..huggingface import model_cls

    model = model_cls().from_artifact(artifact_dir, device=device)
    try:
        runtime = model._runtime
        context = model._context_len
        if prompt_len is None:
            prompt_len = min(model._chunk_len or context, context - decode_steps)
        ids = [100 + (i % 5000) for i in range(prompt_len)]
        phase = ["prefill"]
        host_calls: list[tuple[str, str, float]] = []
        run_graph = runtime.run

        def timed_run(graph_name, *args, **kwargs):
            start = time.perf_counter()
            try:
                return run_graph(graph_name, *args, **kwargs)
            finally:
                host_calls.append((phase[0], graph_name, time.perf_counter() - start))

        def one_run():
            phase[0] = "prefill"
            out = model(input_ids=torch.tensor([ids]), axelera_prefill=True, logits_to_keep=1)
            phase[0] = "decode"
            for _ in range(decode_steps):
                token = int(out.logits[0, -1].argmax())
                out = model(input_ids=torch.tensor([[token]]), axelera_prefill=False)

        runtime.run = timed_run
        try:
            one_run()
            host_calls.clear()
            with _DeviceLog(runtime) as log:
                for _ in range(runs):
                    one_run()
                log.wait_for(len(host_calls))
            clock_hz = _clock_hz(runtime)
        finally:
            runtime.run = run_graph
    finally:
        model.release()
    if save_log is not None:
        with open(save_log, "w") as f:
            f.write("".join(line + "\n" for line in log.lines))
    print(
        f"{artifact_dir}: prompt {prompt_len} tokens, {decode_steps} decode steps, {runs} runs, "
        f"clock {clock_hz / 1e6:.0f} MHz"
    )
    return ledger(host_calls, device_calls(log.lines), clock_hz=clock_hz)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m model_axscript.llm.evaluation.device_ledger",
        description=__doc__.split("\n\n")[0],
    )
    p.add_argument("artifact_dir", help="a built LLM artifact (a VLM's text tower is found)")
    p.add_argument("--device", help="board name, e.g. metis-0-c2-0; default the first")
    p.add_argument("--phase", choices=("prefill", "decode", "both"), default="both")
    p.add_argument("--runs", type=int, default=5, help="measured runs after one warm-up run")
    p.add_argument("--prompt-len", type=int, help="default: one chunk, leaving decode room")
    p.add_argument("--decode-steps", type=int, default=16, help="per run; 0 with --phase prefill")
    p.add_argument("--save-log", help="write the raw device log here, one line per message")
    return p


def main(argv=None) -> list[LedgerRow]:
    args = _parser().parse_args(argv)
    rows = measure(
        args.artifact_dir,
        device=args.device,
        runs=args.runs,
        prompt_len=args.prompt_len,
        decode_steps=0 if args.phase == "prefill" else args.decode_steps,
        save_log=args.save_log,
    )
    rows = [r for r in rows if args.phase in ("both", r.phase)]
    print(format_ledger(rows))
    return rows


if __name__ == "__main__":
    main()
