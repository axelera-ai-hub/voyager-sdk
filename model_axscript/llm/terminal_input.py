# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Read one chat turn from the terminal, a pasted multi-line block included.

Shared by the chat REPL (`model_axscript.llm.chat`) and the `axzoo demo` terminal,
and kept to the standard library so either can import it without torch.
"""

from __future__ import annotations

import os
import select
import sys
import time

# How long to keep collecting after a line arrives before treating the turn as finished.
# A paste lands as a burst of lines; readline returns only the first and leaves the rest
# queued, which would fire one turn per line. Short enough that a human cannot type a
# whole further line inside it.
PASTE_DRAIN_S = 0.12


def read_turn(prompt: str) -> str:
    """One user turn, joining a pasted multi-line block into a single message.

    Piped input is read a line per turn, so a script's /reset and /quit are commands.
    """
    lines = [input(prompt)]
    if not sys.stdin.isatty():
        return lines[0].strip()
    if os.name == "nt":
        import msvcrt  # select() only accepts sockets on Windows

        deadline = time.monotonic() + PASTE_DRAIN_S
        while time.monotonic() < deadline:
            if msvcrt.kbhit():
                lines.append(sys.stdin.readline().rstrip("\n"))
                deadline = time.monotonic() + PASTE_DRAIN_S
            else:
                time.sleep(0.01)
    else:
        while select.select([sys.stdin], [], [], PASTE_DRAIN_S)[0]:
            more = sys.stdin.readline()
            if not more:
                break
            lines.append(more.rstrip("\n"))
    return "\n".join(lines).strip()
