# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Ministral 3 8B Instruct on the AxScript path: the build+run config for this model.

The model code lives in ``model_axscript/llm/models/ministral3/`` and the family command
line in ``model_axscript/vlm/shared/entry.py``; this package holds only the per-model
configuration. Both released sizes share that code (every width and depth is read from the
checkpoint's config), so this file differs from its 3B sibling only in the checkpoint.
"""

from pathlib import Path

from model_axscript.shared.calibration_data import DEFAULT_VLM_CALIBRATION_SAMPLES

MODEL_TAG = "ministral-3-8b-instruct-2512"

# The licence the checkpoint's publisher states (the card's `license`).
LICENSE = "Apache-2.0"

#: The release takes pictures only (no video processor), so the family entry refuses a clip
#: before building. A literal, read without importing the package.
TAKES_VIDEO = False

#: The context this model ships at. A module constant so ``--seq-len``'s help can print
#: the default without constructing a config (which imports torch).
DEFAULT_CONTEXT_LEN = 2048

#: (picture, question) pairs a shipped build calibrates on, drawn from every calibration
#: domain (`shared.calibration_data.VLM_CALIBRATION_WEIGHTS`).
DEFAULT_CALIBRATION_SAMPLES = DEFAULT_VLM_CALIBRATION_SAMPLES

#: The part a build targets when the caller names nothing: OMEGA (Metis, four cores), the
#: part `axzoo report` measures. `--generation EUROPA` builds for Europa at eight cores; its
#: report keeps the Europa rows beside the Metis ones.
DEFAULT_GENERATION = "OMEGA"

#: At ~8.1 GB resident (int8 decoder plus vision tower) this size does not fit a 4 GiB Metis
#: part: it compiles, then fails at the load. Measured on a 16 GiB Metis card, so the door
#: refuses a smaller one by name before it loads anything (Europa cards have more).
REQUIRED_DEVICE_MEMORY_GIB = 16


def make_config(
    artifact_dir,
    cal_device: str = "",
    context_len: int | None = None,
    generation: str | None = None,
    num_cores: int | None = None,
    num_calibration_samples: int | None = None,
):
    """Per-model build+run config (checkpoint, geometry, context length, cores).

    Used by the family driver for both build and run, and by the zoo for the checkpoint id
    and the declared run sizes. ``cal_device`` is compile-only. ``context_len`` is gated to
    ``supported_context_lens`` (``validate_run_size``), and ``num_cores`` is checked against
    the generation's count (``shared.hardware.CORES_PER_GENERATION``) by
    ``pipeline.build_artifacts``. Fewer ``num_calibration_samples`` builds faster but
    quantizes worse: use it to exercise the pipeline, never to produce a number.
    """
    # deferred: avoids an import cycle
    from ..shared.config import VlmConfig

    return VlmConfig(
        # The multicore kernel shares one rotary buffer between Q and K, so it refuses a
        # context past the attention temperature's 16384-token period; `ministral3-metis-opt`
        # does not have that limit.
        implementation="ministral3-metis-multicore",
        # The canonical release: its decoder linears ship as fp8_e4m3 with a per-tensor
        # `weight_scale_inv`, dequantized on load (`checkpoint.dequantize_fp8`).
        repo_id="mistralai/Ministral-3-8B-Instruct-2512",
        artifact_dir=Path(artifact_dir),
        # MEASURED ON CHIP: `axzoo report ministral_3_8b_instruct_2512 --backend axscript`,
        # recorded in `axelera_zoo/reports/vlm/ministral_3_8b_instruct_2512.yaml`. The numbers
        # live there, not here. Prefill ingests every compiled position, so TTFT follows the
        # compiled context, not the prompt.
        context_len=DEFAULT_CONTEXT_LEN if context_len is None else int(context_len),
        supported_context_lens=(2048,),
        # 448x448 is a 32x32 patch grid -> 256 image tokens, spelled as 16 rows of 16 [IMG]
        # plus an [IMG_BREAK] each: 272 prompt tokens per picture. Both sides must be a
        # multiple of patch_size * spatial_merge_size = 28. A declared size is one measured
        # on chip.
        image_size=(448, 448),
        supported_image_sizes=((448, 448),),
        # "stretch" spends every patch on content and distorts; "letterbox" keeps the aspect
        # ratio and pads with mid-grey. Baked in, so inference matches calibration.
        fit_mode="stretch",
        num_cores=num_cores,
        generation=DEFAULT_GENERATION if generation is None else generation,
        # A uniform batch's prefill chunk: one row of 32 heads x 128 at 512 positions is
        # 4 MiB of queries, which overflows L1 at batch > 1; 256 compiles (measured).
        max_batched_prefill_chunk=256,
        num_calibration_samples=(
            DEFAULT_CALIBRATION_SAMPLES
            if num_calibration_samples is None
            else int(num_calibration_samples)
        ),
        # Neither tower has QK-Norm, so there is no QK smoothing; `build_artifacts` refuses
        # any other value.
        qk_alpha=None,
        cal_device=cal_device,
    )


#: The display name the family command line prints. A literal, read without importing.
DISPLAY_NAME = "Ministral 3 8B Instruct"

#: The driver module behind `run`, for the `--help` epilog. Declared, because `run` below is
#: a forwarder whose ``__module__`` is this package, which has no ``__main__.py``.
RUN_MODULE = "model_axscript.llm.models.ministral3.ministral3_run"
#: The driver module behind `benchmark`, so the front door can read which of its flags
#: take a value without importing it (see `entry.valued_options`).
BENCHMARK_MODULE = "model_axscript.llm.models.ministral3.benchmark"


def compile_towers(*args, **kwargs):
    """Compile both towers. The family driver's `build` seam (imports torch lazily)."""
    from model_axscript.llm.models.ministral3.pipeline import build_artifacts

    return build_artifacts(*args, **kwargs)


def run(*args, **kwargs):
    """Answer `run`: the model's own CLI, which owns the run flags and prints the output."""
    from model_axscript.llm.models.ministral3.ministral3_run import main

    return main(*args, **kwargs)


def benchmark(argv=None, *, prompt_tokens: tuple[int, ...] | None = None):
    """Answer `benchmark`: the model's own timing loop.

    `prompt_tokens`: the sizes the door parsed from `--prompt-tokens`.
    """
    from model_axscript.llm.models.ministral3.benchmark import main

    return main(argv, prompt_tokens=prompt_tokens)


#: Its benchmark pads (or tiles) a question to a `--prompt-tokens` size, so one may come along.
PROMPT_TOKENS_PADS_QUESTION = True
