# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""SmolVLM2-2.2B-Instruct on the AxScript path: the build+run config for this model.

The model code itself lives in ``model_axscript/llm/models/smolvlm2/`` (both towers, the
torch reference, the HuggingFace-shaped run API) and the family command line in
``model_axscript/vlm/shared/entry.py``; this package holds only the per-model
configuration that ``__main__.py`` drives.

All three SmolVLM2 sizes build through one recipe -- every shape is read from the resolved
HuggingFace config -- so what distinguishes this file is the checkpoint and the geometry
that follows from it, not a different code path.
"""

from pathlib import Path

from model_axscript.shared.calibration_data import DEFAULT_VLM_CALIBRATION_SAMPLES

MODEL_TAG = "smolvlm2-2.2b-instruct"

# The licence the checkpoint's publisher states (the card's `license`).
LICENSE = "Apache-2.0"

#: The context this model ships at, and what ``make_config`` returns when the caller names
#: none. Kept as a module constant so ``--seq-len``'s help can print the default without
#: constructing a config (which imports torch).
#:
#: SmolVLM2 SPLITS a picture into tiles rather than resizing it to one grid, so the prompt
#: cost scales with tile count: 81 tokens per tile here, and one tiled
#: photograph is already ~1100 tokens. That is why the shipped context is 2048 rather than
#: the 512 a text-only model of this size would ship at -- a single image plus its question
#: has to fit alongside the answer.
DEFAULT_CONTEXT_LEN = 2048

#: Post-training-quantization calibration budget, in ENTRIES drawn from every calibration
#: domain. Every entry is a still, and every page is also spent as its (question, answer)
#: chat turn with the page left out. Both are load-bearing: the stills set the vision path's
#: int8 scales, the text turns stop the eos logit being mis-scaled by a prompt that is >90%
#: image tokens. A module constant so the entry can print the default in --help without
#: constructing a config. The floor is 5: one picture of each domain.
DEFAULT_CALIBRATION_SAMPLES = DEFAULT_VLM_CALIBRATION_SAMPLES

#: The part a build targets when the caller names nothing; ``--generation`` picks the other,
#: and the core count follows from it (4 on Omega) rather than being repeated here.
#: Omega (Metis) is the default across every VLM in this family: it is the part on
#: hand, so a default build is one that can be loaded where it was made.
#: The on-chip figures recorded below were taken on EUROPA at eight cores -- they are the
#: measurements this model HAS, not measurements of this default.
DEFAULT_GENERATION = "OMEGA"

#: The tile geometry this checkpoint's vision tower is compiled at, in pixels.
#:
#: NOT a knob. Unlike the family's other VLM, whose tower is pinned to a patch grid the
#: caller chooses, SmolVLM2's tower is built at the tile size baked into the checkpoint
#: (384/14 here) and a picture is split into tiles to match. ``pipeline.build_artifacts``
#: validates a request against the checkpoint's own config and refuses anything else, so this
#: is a declaration of what the checkpoint IS.
#:
#: The heavy one: a SigLIP SO400M tower (head_dim 72 padded to 128 lanes, 729
#: patches -> seq 768 + mask) plus a ~1.7B no-GQA decoder, so it is the most
#: demanding of L2 and of the KV cache of the three.
TILE_SIZE = (384, 384)


def make_config(
    artifact_dir,
    cal_device: str = "",
    context_len: int | None = None,
    generation: str | None = None,
    num_cores: int | None = None,
    num_calibration_samples: int | None = None,
):
    """Per-model build+run config (checkpoint, geometry, context length, cores).

    Used by ``__main__.py`` for both build and run, and by the zoo for the checkpoint id and
    the declared run sizes. Every knob here is a field of ``shared.config.VlmConfig`` and
    is documented there, per field -- including why ``context_len`` is gated to the sizes
    measured on chip (``artifact_contract.validate_run_size``) rather than free, and why the
    core count follows ``generation`` (``shared.hardware.CORES_PER_GENERATION``) when left
    unset.

    ``num_calibration_samples`` counts calibration ENTRIES here (every calibration
    domain in turn); every entry is a still and every page also a text-only turn, so the
    floor is 5: one picture of each domain.
    """
    # deferred: avoids an import cycle
    from ..shared.config import VlmConfig

    return VlmConfig(
        # num_cores > 1 resolves the multicore decoder kernel; the tag is what lands in the
        # artifact's manifest.
        implementation="smolvlm2-metis-multicore",
        repo_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        artifact_dir=Path(artifact_dir),
        # Shipped configuration: 1152 wide x 27 layers @384/14 (SigLIP SO400M) vision tower +
        # 2048 wide x 24 layers, 32q/32kv (no GQA) decoder, both spanning the whole
        # part the build targets (8 cores on the Europa default).
        #
        # WHAT IS MEASURED: every entry below has been built and run on chip; the numbers
        # are recorded in the zoo report block for this stem. A supported size with no
        # recorded measurement behind it is an unbacked claim, so this set stays as narrow
        # as the evidence -- widening it is an on-chip measurement, not an edit.
        context_len=DEFAULT_CONTEXT_LEN if context_len is None else int(context_len),
        supported_context_lens=(2048,),
        image_size=TILE_SIZE,
        supported_image_sizes=(TILE_SIZE,),
        # SmolVLM2 tiles rather than stretching or letterboxing; "tile" is the truthful
        # spelling for this architecture and `build_artifacts` refuses the other two.
        fit_mode="tile",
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
        # SmolLM2 has no QK-norm, so there is no QK smoothing to apply. Stated here rather
        # than left at the family default, which would record a setting the build did not use.
        qk_alpha=None,
        cal_device=cal_device,
    )


#: The display name the family command line prints. A literal, so the front door and the
#: zoo can read it without importing this package.
DISPLAY_NAME = "SmolVLM2-2.2B-Instruct"


def compile_towers(*args, **kwargs):
    """Compile both towers. The family driver's `build` seam.

    Imported here rather than at module scope: naming what answers a verb must cost nothing,
    and `pipeline` pulls torch and the compiler in.
    """
    from model_axscript.llm.models.smolvlm2.pipeline import build_artifacts

    return build_artifacts(*args, **kwargs)


#: The driver module behind `run`, for the `--help` epilog to point at. Declared
#: rather than derived: `run` below is a forwarder defined HERE, so its `__module__`
#: is this package -- which has no `__main__.py` and cannot be run with `-m`.
RUN_MODULE = "model_axscript.llm.models.smolvlm2.smolvlm2_run"
#: The driver module behind `benchmark`, so the front door can read which of its flags
#: take a value without importing it (see `entry.valued_options`).
BENCHMARK_MODULE = "model_axscript.llm.models.smolvlm2.benchmark"


def run(*args, **kwargs):
    """Answer `run`: the model's own CLI, which owns the run flags and prints the output."""
    from model_axscript.llm.models.smolvlm2.smolvlm2_run import main

    return main(*args, **kwargs)


def benchmark(argv=None, *, prompt_tokens: tuple[int, ...] | None = None):
    """Answer `benchmark`: the model's own timing loop, whose numbers this entry quotes.

    `prompt_tokens`: the sizes the door parsed from `--prompt-tokens`.
    """
    from model_axscript.llm.models.smolvlm2.benchmark import main

    return main(argv, prompt_tokens=prompt_tokens)


#: Its benchmark pads (or tiles) a question to a `--prompt-tokens` size, so one may come along.
PROMPT_TOKENS_PADS_QUESTION = True
