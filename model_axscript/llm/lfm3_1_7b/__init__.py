# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""LFM3-1.7B on the AxScript path: the build+run config for this model.

The model code lives in ``model_axscript/llm/models/lfm3/`` (the torch reference and the
``lfm3-metis-opt`` device kernels, built on the LFM2 ones); this package holds only the
per-model configuration.
"""

from pathlib import Path

MODEL_TAG = "lfm3-1.7b"

# The licence the checkpoint's publisher states (the card's `license`).
LICENSE = "lfm1.0"
# Licence file: https://huggingface.co/LiquidAI/LFM2-700M/blob/86f49fc9a3800c3a325b7320bde179c318062583/LICENSE


def make_config(artifact_dir, cal_device: str = ""):
    """Per-model build+run config (implementation, checkpoint, context length)."""
    from ..shared.config import GenerationConfig

    return GenerationConfig(
        implementation="lfm3-metis-opt",
        repo_id="LiquidAI/LFM3-1.7B",
        artifact_dir=Path(artifact_dir),
        # Prefill in chunk_lens-token chunks (one per declared size), sharded over 4 AI cores.
        # 2048 is past the 256-token sliding window; at or below it the band mask is causal.
        context_len=2048,
        supported_context_lens=(128, 256, 512, 1024, 2048, 4096),
        chunk_lens=(64, 128, 256, 1024, 1024, 1024),
        # A prompt shorter than its chunk runs one of these narrower prefill graphs instead.
        prefill_widths=(64, 256),
        num_cores=4,
        resources=1,
        cal_device=cal_device,
    )
