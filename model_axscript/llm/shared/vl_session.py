# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The interactive pieces the vision-language run CLIs share: sampling flags, the question
loop, and the streamed answer.

`ministral3`, `qwen3vl` and `smolvlm2` use these. `lfm2vl` maps its flags differently (any
explicit knob turns sampling on) and streams inline, so it keeps its own.
"""

from __future__ import annotations

from queue import Empty
from threading import Event, Thread

#: Seconds the streamer waits for a token, and the reader for a wedged generate to return.
STREAM_TIMEOUT_S = 300.0


def sampling_kwargs(args) -> dict:
    """Only the generate() parameters the user asked for.

    Everything left out stays whatever the artifact's own ``generation_config`` says, as it
    would for a stock HF model.
    """
    knobs = {"max_new_tokens": args.max_new_tokens}
    if args.greedy:
        knobs["do_sample"] = False
    elif args.do_sample:
        knobs["do_sample"] = True
    for name in ("temperature", "top_k", "top_p", "min_p", "repetition_penalty"):
        value = getattr(args, name)
        if value is not None:
            knobs[name] = value
    return knobs


def questions(first: str | None):
    """``--prompt`` if there was one, then whatever is typed, until EOF/Ctrl-D or Ctrl-C."""
    if first:
        print(f"\n> {first}")
        yield first
    while True:
        try:
            yield input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return


def stream_answer(
    model,
    inputs,
    *,
    timeout_s: float = STREAM_TIMEOUT_S,
    done: Event | None = None,
    **generate_kwargs,
):
    """Yield the answer chunk by chunk via ``TextIteratorStreamer`` (HF's streaming pattern).

    A ``generate`` that raises never ends the streamer, so its exception is captured, the
    streamer is ended so the reader wakes at once, and the exception is re-raised here. The
    read has a timeout, and so does the join: a device call that wedges without raising
    reaches the caller as a TimeoutError rather than blocking it for ever.

    That timeout hands control back while the worker may still drive the device. A caller
    that guards the device (a run lock) passes ``done``: it is set when ``generate`` has
    actually returned, so the guard is released then, and not when this generator ends.
    """
    from transformers import TextIteratorStreamer

    streamer = TextIteratorStreamer(
        model.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=timeout_s
    )
    failure = []

    def run():
        try:
            model.generate(**inputs, streamer=streamer, **generate_kwargs)
        except BaseException as exc:  # re-raised in the caller below
            failure.append(exc)
            streamer.end()
        finally:
            if done is not None:
                done.set()

    # daemon: a wedged generate must not also keep the interpreter from exiting.
    thread = Thread(target=run, daemon=True)
    if done is not None:
        done.clear()  # cleared only once there is a generate for it to wait on
    thread.start()
    wedged = False
    try:
        try:
            yield from streamer
        except Empty:
            # A dead generate is the likely cause; let the finally clause raise its exception.
            if not failure and thread.is_alive():
                wedged = True
                raise TimeoutError(
                    f"no token in {timeout_s:.0f}s and generate is still running"
                ) from None
    finally:
        # Already waited out the timeout once when wedged; do not wait it out again.
        thread.join(0 if wedged else timeout_s)
        if failure:
            raise failure[0]


def release_when_done(lock, done: Event) -> None:
    """Release ``lock`` once ``done`` (from `stream_answer`) is set: now, or when it is.

    For a caller whose lock guards the device: a stream that returned on a timeout or a
    cancel may leave ``generate`` running, and the lock must keep refusing a second run
    until that ``generate`` has ended. A ``generate`` that never ends keeps it held.
    """
    if done.is_set():
        lock.release()
        return

    def wait_then_release():
        done.wait()
        lock.release()

    Thread(target=wait_then_release, daemon=True).start()
