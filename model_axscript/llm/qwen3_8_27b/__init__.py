# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-27B on Europa: hybrid DeltaNet/attention spine with AxQ8 layers and device head."""

from pathlib import Path

MODEL_TAG = "qwen3.8-27b"

# The licence the checkpoint's publisher states (the card's `license`).
LICENSE = "Apache-2.0"
# Europa only: the kernels call Europa-only (RVV) ops, so the door refuses any other
# --generation before a download or a calibration.
SUPPORTED_GENERATIONS = ("EUROPA",)
# Its weights need the full Europa DDR: a 32 GiB card refuses the load (`Out of DDR0/DDR1
# device memory`), so the door refuses a card with less before it loads anything.
# shortcut: hand-typed until the load compares model.json per DDR channel with the card.
REQUIRED_DEVICE_MEMORY_GIB = 64
# The float reference does not fit host RAM, so eval scores only the device leg.
EVAL_ENGINE = "aipu"


def make_config(artifact_dir, cal_device: str = ""):
    from ..shared.config import GenerationConfig

    artifact_dir = Path(artifact_dir)
    return GenerationConfig(
        implementation="qwen3.8-europa-axq",
        repo_id="Qwen/Qwen3.8-27B",
        artifact_dir=artifact_dir,
        context_len=32768,
        # Each measured on a 64 GiB Europa card by `axzoo report`.
        # The 128-row chunk divides every size, so one chunk_len serves the whole set.
        supported_context_lens=(128, 256, 512, 1024, 2048, 4096, 32768, 65536),
        chunk_len=128,
        num_cores=8,
        generation="EUROPA",
        device_lm_head=True,
        calib_dtype="bfloat16",
        calib_budget=16,
        # fp32 Hessians on disk beside the build; bf16 ones do not factorise here.
        hessian_dir=str(artifact_dir / "hessians"),
        cal_device=cal_device,
        parallel=True,
        codegen_jobs=3,
    )
