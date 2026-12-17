# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Domyn Edge 4B (base) on Europa: the Qwen3 multicore kernel with sliding and NoPE full layers."""

from pathlib import Path

MODEL_TAG = "domyn-edge-4b"

# The licence the checkpoint's publisher states (the card's `license`).
LICENSE = "Apache-2.0"
# Europa only: every context size was validated on a Europa card and none on Metis, so the
# door refuses any other --generation before a download or a calibration.
SUPPORTED_GENERATIONS = ("EUROPA",)


def make_config(artifact_dir, cal_device: str = ""):
    from ..shared.config import GenerationConfig

    return GenerationConfig(
        implementation="domyn-edge-multicore",
        repo_id="domyn/Domyn-Edge-Base",
        artifact_dir=Path(artifact_dir),
        context_len=2048,
        # Each measured on a Europa card by `axzoo report`; the 128-row chunk divides every
        # size. 4096 does not compile: the full layers' 256-wide SDPA cannot map 64 key blocks
        # onto the MVM.
        supported_context_lens=(128, 256, 512, 1024, 2048),
        chunk_len=128,
        num_cores=8,
        calib_window=2048,
        generation="EUROPA",
        device_lm_head=True,
        cal_device=cal_device,
    )
