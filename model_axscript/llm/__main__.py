# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The language command line: build, run, benchmark and score a decoder, by tag.

    python -m model_axscript.llm build     qwen3-0.6b
    python -m model_axscript.llm run       qwen3-0.6b "The capital of France is"
    python -m model_axscript.llm run       qwen3-0.6b --interactive
    python -m model_axscript.llm benchmark qwen3-0.6b
    python -m model_axscript.llm eval      qwen3-0.6b --tasks wikitext
    python -m model_axscript.llm list

Text models only. A vision-language model shares this decoder, and nothing else about its
command line: it compiles two towers, its run takes a picture or a clip, and it is scored on
a vision-language task, so it has a door of its own at `python -m model_axscript.vlm`.

The door names its family and nothing else. Every flag, and every rule that spans two of
them, is declared once in `model_axscript.shared.cli`, which every door imports, so a flag
cannot exist on six models and be missing from the seventh.
"""

from __future__ import annotations

import sys

from model_axscript.shared import cli

if __name__ == "__main__":
    sys.exit(cli.main("llm"))
