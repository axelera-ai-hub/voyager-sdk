# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""What one generation cost, split the way the machine is split.

One definition for every vision-language family here. The split -- vision tower, prefill,
decode, and the wall clock around them -- is a property of how these artifacts run and not
of any one architecture, so a family that timed its runs differently would be a family whose
numbers cannot go in a table beside the others'.

Every family reads its stats from here. What differs between them is what their vision
tower is shown (tiles, pictures, video frames) and how finely the host half of a decode step
is split, so a family subclasses this to add those fields and overrides the matching section
of ``rows()``, and keeps everything else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

#: Prompt lengths `axzoo report` times the first token of (`ttft_ms_by_prompt`), those that fit.
TTFT_PROMPT_LENGTHS = (16, 128, 512, 1024, 1536)


def prefill_tok_s(ttft_ms_by_prompt: dict[int, float], batch_size: int = 1) -> float | None:
    """Prompt tokens per second at the longest swept prompt, every lane counted.

    Its time to first token over its tokens, so it includes what that time includes (the host
    work around the prefill, and a VLM's tower dispatch). None with no sweep.
    """
    if not ttft_ms_by_prompt:
        return None
    tokens = max(ttft_ms_by_prompt)
    ms = ttft_ms_by_prompt[tokens]
    return round(batch_size * tokens * 1000 / ms, 1) if ms > 0 else None


@dataclass
class RunStats:
    """One generation's cost, filled in by the shim's ``forward`` as the work happens.

    Three stages, each timed where the work is done: the **vision tower** (one dispatch per
    tile, plus host prep), the **prefill** (device decoder, its host input prep, and the host
    lm_head), and **decode** (the same, per token). Readable mid-stream, since the per-step
    lists grow as tokens land.

    A timer covers a device dispatch OR host work, never a mix. That split is the point: the
    lm_head is a ``[vocab x hidden]`` matmul on the host and a real share of a small model's
    decode step, and mixing it in would blame the accelerator for it.

    The stages do NOT add up to the run: transformers samples, runs the logits processors and
    drives the streamer between calls into ``forward``. So ``wall_s`` is measured around
    ``generate()`` and the difference surfaces as ``other_s`` rather than quietly flattering
    the device.
    """

    prompt_tokens: int = 0
    #: Positions the prefill graph(s) ingested whatever the prompt's length -- an unchunked
    #: graph is compiled for the context and the prompt is padded up to it; a chunked one
    #: ingests whole chunks, the last one padded.
    context_len: int = 0
    #: vision: one dispatch per tile (and one more for a split picture's thumbnail)
    vision_dispatches: int = 0
    vision_tokens: int = 0
    vision_device_s: float = 0.0
    vision_s: float = 0.0  # ... plus the host prep around it
    #: prefill: the decoder ingesting the whole prompt
    prefill_device_s: float = 0.0
    prefill_prep_s: float = 0.0  # host: the embedding gather, the causal mask, the scatter
    prefill_host_s: float = 0.0  # final norm + lm_head at the last position
    #: Device calls the prefill made: one per chunk, or one per token replayed through decode.
    prefill_dispatches: int = 0
    #: Query rows those calls computed per sequence, padding included: the whole context for an
    #: unchunked graph, a whole chunk for each chunk, one row per token replayed through decode.
    prefill_query_rows: int = 0
    #: Whether the prefill produced a token: it does in a generate() run, not on the
    #: scoring path (logits_to_keep=0).
    prefill_generated: bool = False
    #: A split batch's rows are prefilled one after another, each alone through the batch-1
    #: prefill graph: one entry per row, its own prefill's wall clock (device and host).
    row_prefill_s: list[float] = field(default_factory=list)
    #: decode: one entry per generated token, device and host (prep + lm_head)
    step_device_s: list[float] = field(default_factory=list)
    step_host_s: list[float] = field(default_factory=list)
    #: Wall clock of the whole ``generate()`` call. nan until the run ends.
    wall_s: float = float("nan")
    #: Not part of this generation's cost: the one-off artifact load, copied in so every
    #: reader can show what was paid before the first prompt. nan if unknown.
    load_s: float = float("nan")

    # --- vision -------------------------------------------------------------------------

    @property
    def vision_host_s(self) -> float:
        return max(0.0, self.vision_s - self.vision_device_s)

    @property
    def ms_per_dispatch(self) -> float:
        if not self.vision_dispatches:
            return 0.0
        return self.vision_device_s * 1e3 / self.vision_dispatches

    # --- prefill ------------------------------------------------------------------------

    @property
    def prefill_s(self) -> float:
        return self.prefill_device_s + self.prefill_prep_s + self.prefill_host_s

    @property
    def request_prefill_s(self) -> float:
        """What one request waits for its prompt to be ingested: a split batch's mean row
        prefill (each row ran alone), else the one prefill this run recorded."""
        if self.row_prefill_s:
            return sum(self.row_prefill_s) / len(self.row_prefill_s)
        return self.prefill_s

    @property
    def prefill_tok_s(self) -> float:
        """Prompt tokens per second of prefill -- a size, not a speed.

        An unchunked prefill graph is compiled for ``context_len`` positions and the prompt
        is padded up to it, so the latency is the same whatever the prompt's length: this
        number rises with the prompt while nothing gets quicker. A chunked one pads only to
        the next whole chunk.
        """
        return self.prompt_tokens / self.prefill_s if self.prefill_s else float("nan")

    # --- decode -------------------------------------------------------------------------

    @property
    def decode_tokens(self) -> int:
        """Decode STEPS -- one short of the answer, whose first token came off the prefill."""
        return len(self.step_device_s)

    @property
    def generated_tokens(self) -> int:
        """Tokens the run produced: the prefill's first one plus the decode steps."""
        return self.decode_tokens + int(self.prefill_generated)

    @property
    def step_s(self) -> list[float]:
        return [d + h for d, h in zip(self.step_device_s, self.step_host_s)]

    @property
    def decode_s(self) -> float:
        return sum(self.step_s)

    @property
    def decode_host_s(self) -> float:
        return sum(self.step_host_s)

    @property
    def decode_tok_s(self) -> float:
        return self.decode_tokens / self.decode_s if self.decode_s else float("nan")

    @property
    def ms_per_token(self) -> float:
        return self.decode_s * 1e3 / self.decode_tokens if self.decode_tokens else float("nan")

    @property
    def decode_wall_tok_s(self) -> float:
        """Decode tok/s against the CLOCK after the first token, framework included."""
        elapsed = self.total_s - self.ttft_s
        return self.decode_tokens / elapsed if self.decode_tokens and elapsed > 0 else float("nan")

    @property
    def host_share(self) -> float:
        """Fraction of decode spent on the host (the lm_head, mostly)."""
        return self.decode_host_s / self.decode_s if self.decode_s else float("nan")

    def step_percentile(self, pct: float) -> float:
        """Per-token latency in ms at a percentile -- jitter, not just the mean."""
        steps = sorted(self.step_s)
        if not steps:
            return float("nan")
        index = min(len(steps) - 1, max(0, round(pct / 100 * (len(steps) - 1))))
        return steps[index] * 1e3

    # --- totals -------------------------------------------------------------------------

    @property
    def ttft_s(self) -> float:
        """Time to first token: the vision tower plus the prefill."""
        return self.vision_s + self.prefill_s

    @property
    def stages_s(self) -> float:
        return self.ttft_s + self.decode_s

    @property
    def total_s(self) -> float:
        """The run's wall clock, measured around ``generate()`` when there is one."""
        return self.stages_s if math.isnan(self.wall_s) else self.wall_s

    @property
    def other_s(self) -> float:
        """Wall clock the stages do not account for: transformers between the forwards."""
        return max(0.0, self.total_s - self.stages_s)

    @property
    def end_to_end_tok_s(self) -> float:
        """Tokens per second counting the wait for the first one -- what a user feels."""
        return self.generated_tokens / self.total_s if self.total_s else float("nan")

    def summary(self) -> str:
        """One line: what a demo watcher wants without reading a table."""
        return (
            f"vision {self.vision_s * 1e3:.0f} ms ({self.vision_dispatches} dispatch"
            f"{'es' if self.vision_dispatches != 1 else ''}) | "
            f"prefill {self.prefill_s * 1e3:.0f} ms ({self.prompt_tokens} tokens) | "
            f"TTFT {self.ttft_s * 1e3:.0f} ms | {self.generated_tokens} tokens at "
            f"{self.decode_tok_s:.1f} tok/s ({self.ms_per_token:.0f} ms/token, "
            f"{self.host_share * 100:.0f}% host) | total {self.total_s:.2f} s"
        )

    # --- the report ---------------------------------------------------------------------

    def rows(self) -> list[tuple[str, str, str]]:
        """(section, metric, value) -- the one source the CLI report reads.

        One method per section, so a family that counts its vision inputs differently, or
        splits the host half of a decode step further, overrides that section alone.
        """
        return [
            *self.vision_rows(),
            *self.prefill_rows(),
            *self.decode_rows(),
            *self.total_rows(),
        ]

    def vision_rows(self) -> list[tuple[str, str, str]]:
        # A split picture is several dispatches, so this counts what the tower encoded,
        # which is the thing the timings are per.
        return [
            ("vision", "dispatches", f"{self.vision_dispatches}"),
            ("vision", "tokens produced", f"{self.vision_tokens}"),
            (
                "vision",
                "tokens per dispatch",
                f"{_per(self.vision_tokens, self.vision_dispatches):.0f}",
            ),
            *self.vision_timing_rows(),
        ]

    def vision_timing_rows(self) -> list[tuple[str, str, str]]:
        return [
            ("vision", "device", f"{self.vision_device_s * 1e3:.0f} ms"),
            ("vision", "per dispatch", f"{self.ms_per_dispatch:.0f} ms"),
            (
                "vision",
                "throughput",
                f"{_per(self.vision_dispatches, self.vision_device_s):.1f} dispatch/s",
            ),
            ("vision", "host prep", f"{self.vision_host_s * 1e3:.0f} ms"),
        ]

    def prefill_rows(self) -> list[tuple[str, str, str]]:
        # "of N positions": the graph(s) ingest N positions however long the prompt is (the
        # whole context, or whole chunks), so the rate is the prompt's size and the latency
        # is the speed.
        ingest = f"{self.prefill_tok_s:.0f} tok/s"
        if self.context_len:
            ingest += f" ({self.prompt_tokens} of {self.context_len} positions)"
        return [
            ("prefill", "prompt", f"{self.prompt_tokens} tokens"),
            ("prefill", "device", f"{self.prefill_device_s * 1e3:.0f} ms"),
            ("prefill", "host prep", f"{self.prefill_prep_s * 1e3:.0f} ms"),
            ("prefill", "host lm_head", f"{self.prefill_host_s * 1e3:.0f} ms"),
            ("prefill", "ingest rate", ingest),
        ]

    def decode_rows(self) -> list[tuple[str, str, str]]:
        rows = [
            # generated counts the prefill's token; the rates below are per decode STEP,
            # which is one fewer -- see decode_tokens.
            ("decode", "generated", f"{self.generated_tokens} tokens"),
            ("decode", "steps", f"{self.decode_tokens}"),
            ("decode", "speed", f"{self.decode_tok_s:.2f} tok/s"),
            ("decode", "per token", f"{self.ms_per_token:.1f} ms"),
            # Only once the run has ended: mid-stream there is no measured clock to divide
            # by, and the stage sum would make this a duplicate of the row above.
            *(
                [("decode", "speed (wall)", f"{self.decode_wall_tok_s:.2f} tok/s")]
                if not math.isnan(self.wall_s) and self.decode_tokens
                else []
            ),
            (
                "decode",
                "device / host",
                f"{sum(self.step_device_s) * 1e3:.0f} / {self.decode_host_s * 1e3:.0f} ms",
            ),
            ("decode", "host share", f"{self.host_share * 100:.0f} %"),
            *self.decode_host_rows(),
        ]
        if self.decode_tokens >= 4:  # a percentile of three samples says nothing
            rows.append(
                (
                    "decode",
                    "median / p95 token",
                    f"{self.step_percentile(50):.0f} / {self.step_percentile(95):.0f} ms",
                )
            )
        return rows

    def decode_host_rows(self) -> list[tuple[str, str, str]]:
        """A family that times the host half of a step in parts lists the parts here."""
        return []

    def total_rows(self) -> list[tuple[str, str, str]]:
        rows = [
            ("total", "time to first token", f"{self.ttft_s:.2f} s ({self.ttft_s * 1e3:.0f} ms)"),
            ("total", "wall clock", f"{self.total_s:.2f} s"),
            ("total", "end to end", f"{self.end_to_end_tok_s:.2f} tok/s"),
        ]
        if not math.isnan(self.load_s):  # a model whose load was timed
            rows.insert(0, ("total", "first load", f"{self.load_s:.2f} s"))
        if not math.isnan(self.wall_s) and self.decode_tokens:  # a finished, timed run
            per_token = self.other_s * 1e3 / self.decode_tokens
            rows.insert(
                -2,  # after TTFT, above the wall clock it is part of
                ("total", "framework", f"{self.other_s * 1e3:.0f} ms ({per_token:.1f} ms/token)"),
            )
        return rows

    def stages(self) -> list[tuple[str, float]]:
        """Where the wall clock went, in the order the work happens."""
        stages = [
            ("vision", self.vision_s),
            ("prefill", self.prefill_s),
            ("decode", self.decode_s),
        ]
        if self.other_s:
            stages.append(("other", self.other_s))
        return stages

    def time_bar(self, width: int = 44) -> str:
        """The stage split as one bar."""
        total = max(self.total_s, 1e-9)
        blocks = {"vision": "█", "prefill": "▓", "decode": "░", "other": "·"}
        stages = self.stages()
        # Every stage that took any time keeps a block, so a fast one stays visible; the
        # widest then gives back what that rounding borrowed, since a bar wider than `width`
        # wraps the terminal and stops being a bar.
        cells = [max(1, round(share / total * width)) if share else 0 for _, share in stages]
        while sum(cells) > width:
            cells[cells.index(max(cells))] -= 1
        bar = "".join(blocks[name] * cell for (name, _), cell in zip(stages, cells))
        legend = "  ".join(f"{blocks[name]} {name} {share * 1e3:.0f} ms" for name, share in stages)
        return f"{bar}\n{legend}"

    def report(self) -> str:
        """The rows as an aligned block, for a terminal."""
        width = max(len(f"{section} {metric}") for section, metric, _ in self.rows())
        lines, last = [], None
        for section, metric, value in self.rows():
            if section != last:
                lines.append(f"  {section}")
                last = section
            lines.append(f"    {metric:<{width}} {value}")
        return "\n".join(lines)


def _per(amount: float, count: float) -> float:
    return amount / count if count else 0.0


def session_rows(history: list[RunStats]) -> list[tuple[str, str]]:
    """Averages over every run so far -- what the numbers settle at, not one sample."""
    if not history:
        return []
    n = len(history)

    def mean(pick) -> float:
        return sum(pick(s) for s in history) / n

    return [
        ("runs", f"{n}"),
        ("avg vision", f"{mean(lambda s: s.vision_s) * 1e3:.0f} ms"),
        ("avg prefill", f"{mean(lambda s: s.prefill_s) * 1e3:.0f} ms"),
        ("avg TTFT", f"{mean(lambda s: s.ttft_s) * 1e3:.0f} ms"),
        ("avg decode", f"{mean(lambda s: s.decode_tok_s):.2f} tok/s"),
        ("avg per token", f"{mean(lambda s: s.ms_per_token):.1f} ms"),
        ("tokens generated", f"{sum(s.generated_tokens for s in history)}"),
        ("time on device", f"{sum(s.total_s for s in history):.1f} s"),
    ]
