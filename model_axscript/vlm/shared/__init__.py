# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""What the vision-language models share. Declares no `MODEL_TAG`, so it is not a model.

`registry._candidate_dirs` walks this depth and lets `MODEL_TAG` decide, the same way it
does for `vision/shared/` and for the toolkit packages under `llm/`. Keep this file empty
of declarations.
"""
