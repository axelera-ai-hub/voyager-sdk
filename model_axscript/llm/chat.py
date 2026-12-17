# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Interactive chat over a compiled LLM artifact, in the terminal.

The REPL over `model_axscript.llm.chat_engine.ChatEngine`, the same engine `axzoo demo`
drives: each turn extends the token stream the device has already consumed, and a
conversation the device has not seen is prefilled from position 0.

Run it:
    python -m model_axscript.llm.chat --artifact-dir build/qwen3-0.6b-fix
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
from pathlib import Path
import shutil
import signal
import sys
import time

from .chat_engine import REASONING_EFFORTS, ChatEngine, PromptTooLongError
from .terminal_input import read_turn

_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(text: str, *codes: str) -> str:
    if not _COLOR or not text:
        return text
    return "".join(f"\033[{c}m" for c in codes) + text + "\033[0m"


@contextlib.contextmanager
def _deferred_interrupt():
    """A first Ctrl-C as a flag checked between tokens, where the device state is known."""
    hit: list[bool] = []

    def stop(*_):
        hit.append(True)
        signal.signal(signal.SIGINT, previous)  # a second one raises

    previous = signal.signal(signal.SIGINT, stop)
    try:
        yield hit
    finally:
        signal.signal(signal.SIGINT, previous)


def chat(
    artifact_dir: str | Path,
    *,
    repo_id: str = "Qwen/Qwen3-0.6B",
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    system: str | None = None,
    enable_thinking: bool | str = False,
    generation: str | None = None,
    device: str | None = None,
    host_head: bool = False,
) -> None:
    artifact_dir = Path(artifact_dir)
    engine = ChatEngine.from_artifact(
        artifact_dir,
        repo_id=repo_id,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        enable_thinking=enable_thinking,
        generation=generation,
        device=device,
        host_head=host_head,
    )
    if not engine.incremental:
        logging.getLogger(__name__).warning(
            "chat template is not extendable; every turn restarts the conversation "
            "(quadratic in its length)"
        )

    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})

    print(_c("bot chat", "1") + _c("  ctrl-c interrupts a reply, ctrl-d quits", "2"))
    print(_c(f"  {artifact_dir}", "2"))
    print(
        _c(
            f"  context {engine.context_len} \u00b7 temperature {engine.config.temperature} \u00b7 "
            f"reply {'unbounded' if max_new_tokens is None else max_new_tokens} \u00b7 "
            f"{'incremental' if engine.incremental else 'restart-per-turn'} prefill",
            "2",
        )
    )
    print(_c("  /reset clears history \u00b7 /exit quits", "2") + "\n")

    while True:
        try:
            user = read_turn(_c("you", "1", "36") + _c(" \u203a ", "2"))
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print(_c("  (ctrl-d to quit)", "2"))
            continue
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            messages = [m for m in messages if m["role"] == "system"]
            engine.reset()
            print(_c("  history cleared", "2") + "\n")
            continue

        messages.append({"role": "user", "content": user})
        print(_c("bot", "1", "35") + _c(" \u203a ", "2"), end="", flush=True)
        prev, full, out_ids, live, col = "", "", [], 0, len("bot \u203a ")
        started, first_at, interrupted = time.perf_counter(), None, False
        try:
            with _deferred_interrupt() as hit:
                with contextlib.closing(engine.turn(messages)) as stream:
                    for full, out_ids in stream:
                        if first_at is None:
                            first_at = time.perf_counter()
                        if full.endswith("\ufffd") and not hit:
                            continue
                        new = full[len(prev) :]
                        prev = full
                        # The rate rides on the current line and is rubbed out before the next
                        # token lands, so it never ends up inside the reply text.
                        print("\b" * live + " " * live + "\b" * live + new, end="")
                        col = len(new) - new.rfind("\n") - 1 if "\n" in new else col + len(new)
                        elapsed = time.perf_counter() - first_at
                        rate = f"  {len(out_ids) / elapsed:.1f} tok/s" if elapsed > 0.2 else ""
                        if col + len(rate) >= shutil.get_terminal_size().columns:
                            rate = ""
                        print(_c(rate, "2"), end="", flush=True)
                        live = len(rate)
                        if hit:
                            interrupted = True
                            break
        except KeyboardInterrupt:  # a second Ctrl-C, inside a device call
            interrupted = True
        except PromptTooLongError as exc:
            messages.pop()
            print("\n" + _c(f"  {exc}", "2") + "\n")
            continue
        # A text ending in U+FFFD is held back while a later token may complete the character;
        # when the reply ends there instead (max_new_tokens, EOS), its last piece still shows.
        tail = full[len(prev) :]
        print("\b" * live + " " * live + "\b" * live + tail)

        took = time.perf_counter() - started
        decode = len(out_ids) / (time.perf_counter() - first_at) if first_at else 0.0
        note = "  interrupted" if interrupted else ""
        print(
            _c(
                (
                    f"  {len(out_ids)} tok \u00b7 {took:.1f}s \u00b7 {decode:.1f} tok/s"
                    f" \u00b7 {(first_at - started):.2f}s to first{note}"
                    if first_at
                    else f"  no output \u00b7 {took:.1f}s{note}"
                ),
                "2",
            )
            + "\n"
        )
        if engine.history is None:
            messages = [m for m in messages if m["role"] == "system"]
            print(_c("  interrupted inside a device call; history cleared", "2") + "\n")
            continue
        messages = engine.history


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m model_axscript.llm.chat",
        description="Interactive chat over a compiled LLM artifact.",
    )
    p.add_argument("--artifact-dir", required=True, help="compiled artifact directory")
    p.add_argument(
        "--repo-id",
        default=None,
        help="tokenizer / chat-template source; defaults to the artifact's pipeline.json",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="response length cap; default is as much as the context still holds",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="0 => greedy; default: the artifact's generation config, else per thinking mode",
    )
    p.add_argument("--system", default=None, help="optional system prompt")
    p.add_argument(
        "--think",
        nargs="?",
        const=True,
        default=False,
        choices=REASONING_EFFORTS,
        help="enable the model's thinking mode (Qwen3 <think>), optionally at a reasoning "
        "effort; bare, the template's default",
    )
    p.add_argument(
        "--generation",
        default=None,
        choices=("OMEGA", "EUROPA"),
        help="hardware generation of the device to pick; defaults to the artifact's "
        "pipeline.json, and must match the generation it records, so it only narrows the "
        "default device pick",
    )
    p.add_argument(
        "--device",
        default=None,
        help="device name (e.g. europa-0:ac:0) or index; defaults to $AXELERA_METIS_DEVICE, "
        "else the first device of the artifact's generation -- which is not necessarily a "
        "healthy one",
    )
    p.add_argument(
        "--host-head",
        action="store_true",
        help="run the lm_head as the host fp16 gemv even though the artifact carries a device "
        "head graph; one dispatch per token instead of two, no rebuild",
    )
    p.add_argument("--log-level", default="WARNING", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return p


def main(argv=None) -> None:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")
    from ..shared.artifact_contract import artifact_checkpoint

    repo_id = args.repo_id or artifact_checkpoint(args.artifact_dir)
    if repo_id is None:
        raise SystemExit(f"no repo_id in {args.artifact_dir}/pipeline.json; pass --repo-id")
    chat(
        args.artifact_dir,
        repo_id=repo_id,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        system=args.system,
        enable_thinking=args.think,
        generation=args.generation,
        device=args.device,
        host_head=args.host_head,
    )


if __name__ == "__main__":
    main()
