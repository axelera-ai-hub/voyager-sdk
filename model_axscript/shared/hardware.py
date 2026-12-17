# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Which hardware a build uses -- the part it targets, the host it calibrates on -- with no
dependencies.

A build compiles FOR a generation and shards across the AI cores that part has: Omega
(Metis) is a 4-core part, Europa an 8-core one. Three readers need that mapping and must agree
on it: `generate.py` claims that many sub-devices at run time, and `llm/shared/entry.py` and
`vlm/shared/config.py` default a build to the whole part, one per family. So it is written
down once, here rather than per reader: a build labelled EUROPA that spanned Omega's 4 cores
would be a claim about the part the binary does not meet.

Deliberately a leaf module importing nothing, for the reason `run_sizes.py` gives about
run-size keys. The obvious home for the mapping is `llm/generate.py`, but that module imports
torch and the compiler, and a caller asking only WHICH generations exist -- the front door
refusing a typo before it builds anything, a `--help` printing the choices, a test reading a
config -- should not have to install a numerical stack to be told two names. `default_cal_device`
is here for the same reason from the other side: it needs torch to answer, so it answers
without it when there is none rather than making every config-reader carry one. The
calibration-thread helpers below import torch only when called, for the same reason.
"""

from __future__ import annotations

from contextlib import contextmanager

#: AI cores a build spans per hardware generation, which is also the number of sub-devices a
#: run claims: Omega (Metis) has 4, Europa 8. "All of it" is the default either way -- both
#: towers of a VLM must be resident together, and giving a build fewer cores than the part has
#: does not make it fit anything smaller, only makes it slower. A caller who wants to leave
#: cores free for another workload names a smaller count.
#:
#: The generation names are the ones `models/qwen3vl/helpers.py::DEVICE_NAMES` defines and
#: `pipeline.build_artifacts` accepts.
CORES_PER_GENERATION = {"OMEGA": 4, "EUROPA": 8}

#: The name `axelera.runtime` gives each generation, a device's `hw_generation.name`, so a reader
#: holding one vocabulary can translate to the other without opening a device.
RUNTIME_GENERATION = {"OMEGA": "metis", "EUROPA": "europa"}

#: AI cores per part, keyed by the runtime's name for it: what a report row's `hardware` says.
CORES_PER_HARDWARE = {RUNTIME_GENERATION[g]: n for g, n in CORES_PER_GENERATION.items()}


def supported_generation(name) -> str:
    """`name` as a `CORES_PER_GENERATION` key, upper-cased, or a ValueError naming the keys.

    For a configuration to check its generation where it is read, so a typo is refused by name
    before a build rather than failing as a KeyError minutes into one.
    """
    generation = str(name).upper()
    if generation not in CORES_PER_GENERATION:
        raise ValueError(
            f"unsupported hardware generation {generation!r}; supported: "
            f"{', '.join(CORES_PER_GENERATION)}"
        )
    return generation


def default_cal_device() -> str:
    """The torch device post-training calibration should run on: CUDA when there is one.

    Resolved eagerly by both config classes, so every consumer sees a concrete device rather
    than one path defaulting and another raising. With no torch installed there is no CUDA to
    find either, so the answer is "cpu" rather than an ImportError: reading what a model
    declares is not a build, and the build itself fails on the first real torch call, naming
    torch, rather than here on a field it never used.
    """
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


#: torch threads build-time calibration runs on, unless the caller names another count
#: (``cal_threads`` on a build config, ``--cal-threads N`` at a door).
#:
#: FIXED rather than torch's default (one per physical core) because the count changes the
#: answer. A CPU matmul or reduction sums in an order that depends on how many threads share
#: it, PTQ fits int8 scales and LUT ranges to those sums, and the rounding turns last-bit
#: differences into different weights. Measured on SmolVLM2-256M: the same checkpoint and
#: samples calibrated at 24 and at 14 threads compiled to artifacts scoring 61.59 and 55.64
#: wikitext perplexity on one Metis, while one count gave bit-identical calibration on two
#: different CPUs with the same instruction set (an AVX2 i9 and an AVX2-capped Xeon), at 8
#: threads and again at 16. The 16-thread run was on an 8-core host, so a count above the core
#: count is slower, not different. A fixed count is what lets two such hosts build the same
#: artifact; AVX2 against AVX-512, or a CPU against a GPU, still calibrate differently, which
#: is why the build records all three (``calibration_record``).
DEFAULT_CAL_THREADS = 8


def _require_cal_threads(threads) -> int:
    count = int(threads)
    if count < 1:
        raise ValueError(f"cal_threads must be at least 1, got {threads!r}")
    return count


@contextmanager
def calibration_threads(threads: int):
    """Run the body at ``threads`` torch threads, and put the previous count back after.

    Wraps calibration and nothing else, so whatever the caller does next runs at the count it
    had. Restored on an exception too: a failed build in a long-lived process (a notebook,
    the zoo's report loop) must not leave every later torch call pinned.

    Without torch there is no calibration to pin, so the body just runs: a torch-free path
    (a test, a config reader) that passes through a build seam must not need torch for this.
    """
    count = _require_cal_threads(threads)
    try:
        import torch
    except ImportError:
        yield
        return
    before = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def calibration_record(cal_device: str, threads: int) -> dict:
    """What a calibration ran on, for a build to write down beside its artifact.

    The three things that decide its result, given the checkpoint and the samples: the torch
    device, the thread count, and the CPU kernel family torch dispatched to (``AVX2`` and
    ``AVX512`` sum differently too). Two artifacts are comparable only when these match.

    Without torch the kernel family is unknown and recorded as None; the device and the count
    are still what the build was asked for. Writing a vision build's ``meta.json`` reaches this,
    and that path runs where torch is not installed.
    """
    count = _require_cal_threads(threads)
    try:
        import torch
    except ImportError:
        capability = None
    else:
        capability = torch.backends.cpu.get_cpu_capability()
    device = None if cal_device is None else str(cal_device)
    return {"device": device, "threads": count, "cpu_capability": capability}
