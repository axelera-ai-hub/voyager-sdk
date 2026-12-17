# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The decision command line: build, run and benchmark a decision model, by tag.

    python -m model_axscript.decision build     d1-2b
    python -m model_axscript.decision run       d1-2b '{"state": "...", "questions": {"q": {"type": "noul", "instructions": "..."}}}'
    python -m model_axscript.decision benchmark d1-2b
    python -m model_axscript.decision list

A decision model compiles its backbone exactly as a decoder does, so `build` takes the same
flags. What it returns is not text: `run` prints a probability per option of each question,
and `benchmark` times one decision. Its accuracy is scored by the zoo (`axzoo eval`), as a
vision model's is.
"""

from __future__ import annotations

import sys

from model_axscript.shared import cli

if __name__ == "__main__":
    sys.exit(cli.main("decision"))
