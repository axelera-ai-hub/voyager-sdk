# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""d1-2B on the AxScript path: a decision model on the LFM3-VL-2B backbone.

`LiquidAI/d1-2B` has LFM3-VL-2B's weights' shapes and answers typed questions about a state
(text, and optionally a picture) from one prefill; what a d1 card shares is in
`decision/shared/d1_card.py`.
"""

from __future__ import annotations

from model_axscript.decision.shared.d1_card import (  # noqa: F401
    DEFAULT_PROMPT,
    DISPLAY_NAME,
    benchmark,
    compile_towers,
    decide,
    decision_call,
    device_probabilities,
    d1_config,
    load_device,
    load_head,
    load_reference,
    parse_request,
    reference_probabilities,
)

MODEL_TAG = "d1-2b"

# The licence the checkpoint's publisher states (the card's `license`).
LICENSE = "lfm1.0"
# Licence file: https://huggingface.co/LiquidAI/LFM2-700M/blob/86f49fc9a3800c3a325b7320bde179c318062583/LICENSE
REPO_ID = "LiquidAI/d1-2B"


def make_config(artifact_dir, cal_device: str = "", repo_id: str = REPO_ID, **overrides):
    """Per-model build+run config (checkpoint, geometry, context length); `overrides` are
    the build flags the VLM door passes when typed."""
    return d1_config(
        repo_id=repo_id, artifact_dir=artifact_dir, cal_device=cal_device, **overrides
    )
