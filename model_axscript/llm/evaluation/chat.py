# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Deprecated path of the chat REPL; it is `python -m model_axscript.llm.chat` now."""

import warnings

warnings.warn(
    "model_axscript.llm.evaluation.chat is deprecated; use 'python -m model_axscript.llm.chat'",
    DeprecationWarning,
    # Run as a script, the importer is runpy, whose warnings Python hides by default.
    stacklevel=1 if __name__ == "__main__" else 2,
)

from ..chat import *  # noqa: E402,F401,F403
from ..chat import main  # noqa: E402

if __name__ == "__main__":
    main()
