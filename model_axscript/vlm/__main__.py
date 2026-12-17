# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The vision-language command line: build, run, benchmark and score a two-tower model.

    python -m model_axscript.vlm build     qwen3-vl-2b-instruct
    python -m model_axscript.vlm run       qwen3-vl-2b-instruct "What is this?" --image cat.jpg
    python -m model_axscript.vlm benchmark qwen3-vl-2b-instruct --image cat.jpg
    python -m model_axscript.vlm benchmark qwen3-vl-2b-instruct cat.jpg
    python -m model_axscript.vlm eval      qwen3-vl-2b-instruct --tasks docvqa
    python -m model_axscript.vlm list

A door of its own rather than a flag at the language door, because a VLM is not a decoder
with an extra input: it compiles two towers, its run takes a picture or a clip, and its
score comes off a vision-language task. The decoder it contains is still the language
family's, which this family imports from `model_axscript.llm` the way `vision` does.

The door names its family and nothing else. Every flag, and every rule that spans two of
them, is declared once in `model_axscript.shared.cli`, which every door imports, so a flag
cannot exist on six models and be missing from the seventh.
"""

from __future__ import annotations

import sys

from model_axscript.shared import cli

if __name__ == "__main__":
    sys.exit(cli.main("vlm"))
