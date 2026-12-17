# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""LFM3-VL-2B on the AxScript path: the build+run config for this model.

The model code lives in ``model_axscript/llm/models/lfm3vl/`` (the vision tower, the
torch reference and the run CLI) on top of the LFM3 decoder of ``models/lfm3``; the family
command line is ``model_axscript/vlm/shared/entry.py``.
"""

from pathlib import Path

from model_axscript.shared.calibration_data import DEFAULT_VLM_CALIBRATION_SAMPLES

MODEL_TAG = "lfm3-vl-2b"

# The licence the checkpoint's publisher states (the card's `license`).
LICENSE = "lfm1.0"
# Licence file: https://huggingface.co/LiquidAI/LFM2-700M/blob/86f49fc9a3800c3a325b7320bde179c318062583/LICENSE

#: The context this model ships at (a module constant so --help prints it without torch).
DEFAULT_CONTEXT_LEN = 2048

#: (picture, question) pairs a shipped build calibrates on, drawn from every calibration
#: domain (`shared.calibration_data.VLM_CALIBRATION_WEIGHTS`).
DEFAULT_CALIBRATION_SAMPLES = DEFAULT_VLM_CALIBRATION_SAMPLES

#: The part a build targets when none is named; the core count follows from it.
DEFAULT_GENERATION = "OMEGA"


#: Narrower prefill graphs compiled beside the card's own (those below it): a prompt with one
#: picture is 256 image tokens plus its text, so most prompts fit one 512-row call.
PREFILL_WIDTHS = (256, 512)


def chunk_len_for(context_len: int) -> int | None:
    """The prefill chunk width at ``context_len``: 1024 at 4096, else one full-context call.

    At 4096 the decoder's full-context prefill does not fit L1 (RoPE overflows it).
    """
    return 1024 if int(context_len) == 4096 else None


def make_config(
    artifact_dir,
    cal_device: str = "",
    context_len: int | None = None,
    generation: str | None = None,
    num_cores: int | None = None,
    num_calibration_samples: int | None = None,
    chunk_len: int | None = None,
):
    """Per-model build+run config (checkpoint, geometry, context length, cores).

    512x512 is a 32x32 patch grid: 1024 tower tokens, 256 image tokens per picture. One
    geometry is declared; each declared context carries its own on-chip report row. 4096
    prefills in chunks (`chunk_len_for`).

    ``chunk_len`` (``--chunk-len``) overrides that width for one build; unset takes
    `chunk_len_for` the context, and 0 asks for one whole-context prefill (which does not
    compile at 4096).
    """
    from ..shared.config import VlmConfig

    context_len = DEFAULT_CONTEXT_LEN if context_len is None else int(context_len)
    return VlmConfig(
        implementation="lfm3vl-metis-opt",
        repo_id="LiquidAI/LFM3-VL-2B",
        artifact_dir=Path(artifact_dir),
        context_len=context_len,
        supported_context_lens=(512, 1024, 2048, 4096),
        chunk_len=chunk_len_for(context_len) if chunk_len is None else (int(chunk_len) or None),
        image_size=(512, 512),
        supported_image_sizes=((512, 512),),
        fit_mode="stretch",
        num_cores=num_cores,
        generation=DEFAULT_GENERATION if generation is None else generation,
        num_calibration_samples=(
            DEFAULT_CALIBRATION_SAMPLES
            if num_calibration_samples is None
            else int(num_calibration_samples)
        ),
        cal_device=cal_device,
    )


#: The display name the family command line prints.
DISPLAY_NAME = "LFM3-VL-2B"


def compile_towers(*args, **kwargs):
    """Compile both towers, chunking the prefill where `chunk_len_for` says. The family
    driver's `build` seam."""
    from model_axscript.llm.models.lfm3vl.pipeline import build_artifacts

    # The family driver always names chunk_len (None for --chunk-len 0); this default is
    # only for a direct caller that leaves it out.
    kwargs.setdefault("chunk_len", chunk_len_for(kwargs.get("context_len", DEFAULT_CONTEXT_LEN)))
    kwargs.setdefault("prefill_widths", PREFILL_WIDTHS)
    return build_artifacts(*args, **kwargs)


#: The driver module behind `run`, for the `--help` epilog to point at.
RUN_MODULE = "model_axscript.llm.models.lfm3vl.lfm3vl_run"
#: The driver module behind `benchmark`, so the front door can read which of its flags
#: take a value without importing it (see `entry.valued_options`).
BENCHMARK_MODULE = "model_axscript.llm.models.lfm3vl.benchmark"
#: `eval`'s default tasks: wikitext only, since DocVQA renders pages through the checkpoint's
#: own (remote-code) image processor, which this tree never runs.
EVAL_TASKS = ("wikitext",)


def run(*args, **kwargs):
    """Answer `run`: the model's own CLI, which owns the run flags and prints the output."""
    from model_axscript.llm.models.lfm3vl.lfm3vl_run import main

    return main(*args, **kwargs)


def benchmark(*args, **kwargs):
    """Answer `benchmark`: the model's own timing loop."""
    from model_axscript.llm.models.lfm3vl.benchmark import main

    return main(*args, **kwargs)
