# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL-2B-Instruct on the AxScript path: the build+run config for this model.

The model code itself lives in ``model_axscript/llm/models/qwen3vl/`` (both towers, the
torch reference, the HuggingFace-shaped run API) and the family command line in
``model_axscript/vlm/shared/entry.py``; this package holds the per-model
configuration and the seams the family driver calls.
"""

from pathlib import Path

from model_axscript.shared.calibration_data import DEFAULT_VLM_CALIBRATION_SAMPLES

MODEL_TAG = "qwen3-vl-2b-instruct"

# The licence the checkpoint's publisher states (the card's `license`).
LICENSE = "Apache-2.0"

#: The context this model ships at, and what ``make_config`` returns when the caller names
#: none. Kept as a module constant so `--context-len`'s help can print the default without
#: constructing a config (which imports torch).
DEFAULT_CONTEXT_LEN = 2048

#: The decoder's chunked-prefill query width, and what ``make_config`` returns when the
#: caller names none and the build spans more than one core (the single-core decoder kernel
#: has no chunked form). 256 divides both supported contexts, and a picture plus a question
#: (~160 tokens at 288x512) then pays for one 256-position chunk instead of the whole
#: context. A module constant for the same reason as ``DEFAULT_CONTEXT_LEN``.
DEFAULT_CHUNK_LEN = 256

#: (picture, question) pairs a shipped build calibrates on, drawn from every calibration
#: domain (`shared.calibration_data.VLM_CALIBRATION_WEIGHTS`). A module constant so the entry can print the default in --help without
#: constructing a config.
DEFAULT_CALIBRATION_SAMPLES = DEFAULT_VLM_CALIBRATION_SAMPLES

#: The part this model is released against. Both generations are supported -- `--generation`
#: picks -- but this is the one its resident weights were sized for, and the core count
#: follows from it rather than being repeated here.
DEFAULT_GENERATION = "OMEGA"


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

    Used by the family driver for both build and run, and by the zoo for the checkpoint id and
    the declared run sizes. ``cal_device`` is a compile-only knob (the torch device used for
    calibration); the runtime path ignores it.

    ``context_len`` overrides the shipped default for one build, which is how ``--context-len``
    reaches the compile. It does NOT bypass the gate: ``entry.build`` still puts the value
    through ``validate_run_size`` against ``supported_context_lens`` below, so an override is
    a choice among the sizes measured on chip rather than a way around them. Widening that
    set is a separate, deliberate edit backed by a measurement.

    ``generation`` picks the part the artifact targets -- OMEGA (Metis) or EUROPA -- and
    ``num_cores`` how much of it the build spans; left unset, the core count follows the
    generation (``shared.hardware.CORES_PER_GENERATION``: 4 on Omega, 8 on Europa) so the pair cannot be
    set inconsistently by forgetting one of them.

    ``num_calibration_samples`` trades accuracy for build time. Calibration is the bulk of a
    build, so cutting it is the way to get a runnable artifact quickly -- and the result is a
    WORSE-quantized model, not merely a faster-built one, since the activation scales are
    fitted on whatever few samples were seen. Use it to exercise the pipeline, never to
    produce a number.

    ``chunk_len`` is the decoder's prefill query width (``--chunk-len``): the prompt is
    ingested in chunks of it, so TTFT follows the prompt rather than the compiled context.
    Unset takes :data:`DEFAULT_CHUNK_LEN` on a multicore build and one whole-context prefill
    on a single core; 0 compiles one whole-context prefill whatever the cores. An explicit
    width must be a multiple of 64 that divides the context, on more than one core (the build
    refuses anything else, before calibrating).
    """
    # deferred: avoids an import cycle
    from ..shared.config import VlmConfig

    config = VlmConfig(
        # num_cores > 1 resolves the multicore decoder kernel; the tag is what lands in the
        # artifact's pipeline.json.
        implementation="qwen3vl-metis-multicore",
        repo_id="Qwen/Qwen3-VL-2B-Instruct",
        artifact_dir=Path(artifact_dir),
        # Shipped configuration: an 18x32 patch grid (288x512 -> 144 image tokens) and a
        # 2048-token context, both towers spanning the whole Omega part (4 cores, from
        # DEFAULT_GENERATION). The page-shaped grid keeps a document's aspect ratio far better
        # than a square does, which is what this model is calibrated on, and 2048 is the
        # context the driver itself defaults to.
        #
        # WHAT IS MEASURED. Both declared sizes have been run on chip: `axzoo report
        # qwen3-vl-2b-instruct --backend axscript`, recorded in
        # `axelera_zoo/reports/vlm/qwen3_vl_2b_instruct.yaml`. Both entries are here because a
        # supported size with no recorded measurement behind it is an unbacked claim.
        #
        #   CHUNKED PREFILL, 288x512 / 2048 on four Omega cores (2026-11-04). Three decoders
        #   compiled from ONE calibrated bundle, differing only in chunk_len; N pictures plus
        #   a one-line question; prefill only (host prep + dispatches; vision adds ~110 ms
        #   per picture to TTFT), median of 5, chunks in brackets:
        #
        #     pictures  tokens   chunk 256      chunk 512      whole context
        #        1        162     230 ms (1)     374 ms (1)    1300 ms
        #        2        308     438    (2)     367    (1)    1299
        #        3        454     442    (2)     373    (1)    1302
        #        4        600     656    (3)     718    (2)    1299
        #        6        892     862    (4)     719    (2)    1297
        #        8       1184    1073    (5)    1073    (3)    1301
        #       10       1476    1289    (6)    1073    (3)    1304
        #       12       1768    1504    (7)    1427    (4)    1303
        #
        #   A chunk costs the same whatever its fill (each attends the full cache): ~207 ms
        #   of device time at 256, ~345 ms at 512, 1263 ms for the whole context. So a width
        #   wins until the prompt needs about three quarters of the context in chunks:
        #   256 ties at six chunks (~1536 tokens) and loses ~15% at seven; 512 wins at three
        #   and loses ~10% at four. 256 is the default because the expected prompt is ONE
        #   picture, where it is 1.6x faster than 512 and 5.7x faster than whole context;
        #   512 is ~15-20% better for 2-10 pictures. Decode speed is the same at every
        #   width: chunking changes nothing after the first token.
        #
        # The report's two rows are chunk_len 256 builds (2026-11-04): TTFT 316 ms at 512 and
        # 341 ms at 2048 for its 160-token prompt, which is one chunk at either size -- the
        # remaining gap is that chunk attending a 4x larger cache. Measured unchunked
        # (2026-09-18) the same rows were 461 and 1490 ms: a whole-context prefill ingests
        # every compiled position whatever it is sent, so TTFT followed the CONTEXT, not the
        # prompt. Chunking does not move accuracy: whole-context and chunk-256 decoders from
        # one bundle score the same wikitext perplexity (30.556 at 2048, 200 samples).
        #
        # Decode is DDR-bound on the weights and, on this host, on the lm_head: over a quarter
        # of each step is the host fp lm_head gemv, so the device alone sustains more than
        # the measured rate. That is a host-memory cost, not device DDR.
        #
        # The shipped size's wikitext and DocVQA rows are in the card's report. Do not widen
        # either supported set further without the same four numbers.
        # Read from the argument or the shipped default, never from the environment. `axzoo
        # build` forwards --seq-len / --num-cal to the front door as ARGUMENTS on this backend
        # (`_cli/build.py`); AXZOO_NUM_CAL crosses that boundary only for the generated codegen
        # recipes, which run as their own subprocess. Reading the environment here too
        # made `axzoo show-config` answer differently under an exported shell variable, for these
        # two models and no others. What a model declares is not environment-dependent.
        context_len=DEFAULT_CONTEXT_LEN if context_len is None else int(context_len),
        supported_context_lens=(512, 2048),
        image_size=(288, 512),
        supported_image_sizes=((256, 256), (288, 512)),
        # The PAIRS a report row can be filed under, which is not the product of the two sets
        # above: those gate one axis each, and between them they admit four combinations while
        # two have been compiled and measured. A declared identity with no measured row fails
        # the report's both-halves check for a card at `validated` or above -- widening the
        # set is a measurement, not an edit -- so only the measured pairs are stated.
        #
        # 256x256 is still a supported GEOMETRY and still gated as one: it is the size this
        # model first shipped at, and its numbers are in the comment above. It rejoins this
        # tuple when an artifact at it is built and measured again.
        supported_inputs=(
            VlmConfig.inputs_for((288, 512), 512),
            VlmConfig.inputs_for((288, 512), 2048),
        ),
        fit_mode="stretch",
        num_cores=num_cores,
        generation=DEFAULT_GENERATION if generation is None else generation,
        # The full calibration mix a shipped build takes. The regression tier deliberately differs,
        # using a smaller budget to keep a nightly run short.
        num_calibration_samples=(
            DEFAULT_CALIBRATION_SAMPLES
            if num_calibration_samples is None
            else int(num_calibration_samples)
        ),
        cal_device=cal_device,
        chunk_len=None if chunk_len is None else (int(chunk_len) or None),
    )
    # The default follows the RESOLVED core count (VlmConfig fills it from the generation):
    # only the multicore decoder chunks, and a default it cannot build would fail the
    # single-core build for a flag its user never passed.
    if chunk_len is None and config.num_cores > 1:
        config.chunk_len = DEFAULT_CHUNK_LEN
    return config


#: The display name the family command line prints. A literal, so the front door and the
#: zoo can read it without importing this package.
DISPLAY_NAME = "Qwen3-VL-2B-Instruct"


def compile_towers(*args, **kwargs):
    """Compile both towers. The family driver's `build` seam.

    Imported here rather than at module scope: naming what answers a verb must cost nothing,
    and `pipeline` pulls torch and the compiler in.
    """
    from model_axscript.llm.models.qwen3vl.pipeline import build_artifacts

    return build_artifacts(*args, **kwargs)


#: The driver module behind `run`, for the `--help` epilog to point at. Declared
#: rather than derived: `run` below is a forwarder defined HERE, so its `__module__`
#: is this package -- which has no `__main__.py` and cannot be run with `-m`.
RUN_MODULE = "model_axscript.llm.models.qwen3vl.qwen3vl_run"
#: The driver module behind `benchmark`, so the front door can read which of its flags
#: take a value without importing it (see `entry.valued_options`).
BENCHMARK_MODULE = "model_axscript.llm.models.qwen3vl.benchmark"


def run(*args, **kwargs):
    """Answer `run`: the model's own CLI, which owns the run flags and prints the output."""
    from model_axscript.llm.models.qwen3vl.qwen3vl_run import main

    return main(*args, **kwargs)


def benchmark(argv=None, *, prompt_tokens: tuple[int, ...] | None = None):
    """Answer `benchmark`: the model's own timing loop, whose numbers its README quotes.

    `prompt_tokens`: the sizes the door parsed from `--prompt-tokens`.
    """
    from model_axscript.llm.models.qwen3vl.benchmark import main

    return main(argv, prompt_tokens=prompt_tokens)


#: The benchmark sweeps a list of `--prompt-tokens` sizes in one run; other cards take one.
PROMPT_TOKENS_SWEEP = True
