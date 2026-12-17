# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""End-to-end LLM generation orchestrator: drives a compiled decoder LLM (Qwen3)
through prefill + autoregressive decode on the Axelera runtime executor."""

from __future__ import annotations

import copy
from dataclasses import replace
import json
import logging
import math
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Generator, Sequence

import numpy as np

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from .quantized_model import QuantizedModel

# torch, the exporters and the quantized bundle are build code: they are imported inside the
# functions that build, so running a compiled artifact through this module needs none of them.
from .host_inputs import BatchLayout, load_host_params
from .implementation import DecoderLayerImplementation, get_implementation, stop_token_ids
from .models.architecture import get_architecture

# Re-exported: the config every model package returns is plain data and lives in a
# stdlib-only module, so reading what a model declares does not import this orchestrator.
from .shared.config import GenerationConfig

# Stdlib-only dataclass (no torch/numpy), so importing the prefill sink here costs nothing
# and keeps this module's import weight unchanged.
from .shared.run_stats import RunStats

# Sub-devices to claim per hardware generation: Metis (OMEGA) has 4, Europa 8. Defined in
# `shared/hardware.py`, which imports nothing, so the front door can refuse an unknown
# generation without importing this module; this is the runtime's name for it.
from ..shared.hardware import CORES_PER_GENERATION as NUM_SUB_DEVICES
from ..shared.hardware import calibration_record, calibration_threads

if TYPE_CHECKING:
    from ..shared.runtime import RuntimeModel

logger = logging.getLogger(__name__)


def build_quantized_model(architecture: str, model) -> QuantizedModel:
    """Bundle an already-quantized model + its exports into a QuantizedModel.

    Splits the architecture's host params into tensors (embedding / final norm) vs
    scalars (rms_eps / RoPE dims).
    """
    import torch

    from .export import (
        export_conv_quant_params,
        export_conv_weights,
        export_deltanet_params,
        export_linear_quant_params,
        export_lut_ranges,
        export_norm_weights,
        export_sdpa_quant_params,
    )
    from .quantized_model import QuantizedModel

    arch = get_architecture(architecture)
    host_tensors: dict = {}
    host_scalars: dict = {}
    for name, value in arch.export_host_io(model).items():
        array = np.asarray(value)
        if array.ndim >= 1:
            host_tensors[name] = torch.from_numpy(np.ascontiguousarray(array))
        else:
            host_scalars[name] = array.item()

    # The exported bundle is serialized to disk + later converted to numpy, so it must be
    # CPU-resident: when the reference model is on cuda the export helpers return cuda tensors,
    # and a downstream .numpy() then raises. Coerce every exported tensor to CPU here
    # (one place) rather than per-consumer.
    def _cpu_tree(obj):
        if hasattr(obj, "detach"):  # torch tensor
            t = obj.detach().cpu()
            # And widened to fp32 for the same reason, in the same one place: numpy has no
            # bfloat16, so a packer's `np.asarray(x, np.float32)` raises "Got unsupported
            # ScalarType BFloat16". --calib-dtype bfloat16 leaves every UNQUANTIZED export
            # (conv1d, norms) in that dtype -- it is a calibration-memory knob, not a
            # statement about the bundle's format.
            return t.float() if t.is_floating_point() and t.dtype != torch.float32 else t
        if isinstance(obj, dict):
            return {k: _cpu_tree(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(_cpu_tree(v) for v in obj)
        return obj

    return QuantizedModel(
        architecture=architecture,
        config=arch.config_to_dict(model.config),
        num_layers=arch.num_layers(model),
        linear=_cpu_tree(export_linear_quant_params(model)),
        sdpa=_cpu_tree(export_sdpa_quant_params(model)),
        norm=_cpu_tree(export_norm_weights(model)),
        lut_ranges=_cpu_tree(export_lut_ranges(model)),
        host_tensors=host_tensors,
        host_scalars=host_scalars,
        # conv holds {path: {field: value}}: full-precision convs export {"weight": w},
        # W8A8 QuantConv1d export {w, qs, ds, ...}. A given conv is one or the other,
        # so the paths never collide.
        conv=_cpu_tree({**export_conv_weights(model), **export_conv_quant_params(model)}),
        deltanet=_cpu_tree(export_deltanet_params(model)),
    )


def export_quantized_model(config: GenerationConfig) -> QuantizedModel:
    """Load + quantize the reference model, returning the exportable bundle.

    The head is quantized into the bundle exactly when this build runs it on device, so the
    bundle and the compile cannot disagree about where the head lives: a compile that binds
    the device head reads `bundle.linear["lm_head"]`, and a bundle without it aborts the
    build after the whole calibration has been paid for.

    The condition is read off the IMPLEMENTATION and the overridden field lives on the
    ARCHITECTURE's config, which are two objects and not one: `qwen3-metis-opt` has the
    field and no device head, and an architecture could carry a device head with no field.
    Passing the override only when the head is on device is what keeps the first case
    working; `test_every_device_head_architecture_accepts_the_override` is what keeps the
    second from arriving unnoticed.
    """
    # At a fixed thread count, because the count changes the calibrated weights: see
    # shared.hardware.DEFAULT_CAL_THREADS.
    with calibration_threads(config.cal_threads):
        return _export_quantized_model(config)


def _export_quantized_model(config: GenerationConfig) -> QuantizedModel:
    import torch

    implementation = get_implementation(config.implementation)
    # Before the implementation's own exporter or any load: a refused option costs nothing.
    implementation.check_build(config)
    bundle = implementation.export_quantized_model(config)
    if bundle is not None:
        return bundle
    architecture = implementation.architecture
    arch = get_architecture(architecture)
    # The implementation's own load flags (`Implementation.load_overrides`) come first: one
    # architecture can back kernels that bind different exports.
    overrides = {**implementation.load_overrides, "quantize_attention": True}
    if implementation.uses_device_head(config):
        overrides["quantize_lm_head"] = True
    model = arch.load_pretrained(
        config.repo_id,
        dtype=getattr(torch, config.calib_dtype),
        device=config.cal_device,
        **overrides,
    )
    from .shared.config import (
        clip_down_proj_setting,
        per_token_down_proj_enabled,
        two_plane_softmax_enabled,
    )

    if two_plane_softmax_enabled(config):
        from .modules import enable_two_plane_softmax

        enable_two_plane_softmax(model)
    if per_token_down_proj_enabled(config):
        from .quant import enable_per_token_input

        enable_per_token_input(model)
    from .quant import apply_down_proj_clip

    apply_down_proj_clip(model, architecture, clip_down_proj_setting(config))
    calib = _tokenize_calibration(config)
    arch.quantize(model, calib, **quantize_options(arch, config))
    arch.record_lut_ranges(model, calib)
    return build_quantized_model(architecture, model)


def quantize_options(arch, config) -> dict:
    """``arch.quantize``'s keyword arguments from ``config``: the GPTQ ones only where it
    declares them (domyn, lfm2vl and smolvlm2 take none, and an unconditional one raises)."""
    import inspect

    takes = inspect.signature(arch.quantize).parameters
    gptq = {
        "hessian_device": config.hessian_device,
        "hessian_dtype": config.hessian_dtype,
        "hessian_dir": config.hessian_dir,
        "gptq": config.gptq,
    }
    return {
        "smooth_alpha": config.smooth_alpha,
        "qk_alpha": config.qk_alpha,
        **{k: v for k, v in gptq.items() if k in takes},
    }


def _log_context_memory(
    context_len: int, model_config: dict, decode_batch_size: int = 1, prefill_batch_size: int = 1
) -> None:
    """Log what this context_len costs in DDR, so a later DEVICE_LOST is not a surprise.

    Dims come from the exported bundle's own config dict, which is the same thing the kernel
    is built from. Best-effort: a config missing a dim gets no line rather than a failed
    build, since this is reporting, not a gate.
    """
    from .shared import memory

    try:
        # The layers that hold K/V: a hybrid decoder's other layers carry recurrent state.
        num_layers = memory.kv_cache_layers(model_config)
        head_dim = int(
            model_config.get("head_dim")
            or model_config["hidden_size"] // model_config["num_attention_heads"]
        )
        estimate = memory.context_memory(
            context_len,
            num_layers=num_layers,
            num_kv_heads=int(model_config["num_key_value_heads"]),
            num_q_heads=int(model_config["num_attention_heads"]),
            head_dim=head_dim,
            decode_batch_size=decode_batch_size,
            prefill_batch_size=prefill_batch_size,
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        logger.debug("skipped the context-memory estimate (%s)", e)
        return
    logger.info("[axscript] %s", estimate.summary())


def build_artifact(
    config: GenerationConfig,
    *,
    quantized_model: Path | None = None,
    save_quantized_model: bool = True,
) -> Path:
    """Export the quantized model, then compile the artifact; returns its directory.

    `save_quantized_model` (default True) persists the intermediate QuantizedModel under
    artifact_dir/quantized_model, so a later build can point `quantized_model` at it
    instead of recalibrating. Pass False to skip that disk cost for a build you know you
    will not reuse.

    Either way this then gates the compile output: a structural cross-layer contract check
    (always) and a runtime load-probe (when a device/simulator is present).

    `quantized_model`, when given, is an existing build's `quantized_model/` directory
    to load instead of quantizing the model.
    """
    from ..shared.artifact_contract import (
        AxScriptArtifactError,
        checkpoint_conflict,
        validate_artifact,
        validate_run_size,
        write_artifact_metadata,
    )
    from ..shared import build_timing
    from ..shared.artifact_contract import artifact_build_timing
    from ..shared.runtime import probe_runtime_load
    from .quantized_model import QuantizedModel, architecture_conflict

    # Before the multi-minute export + compile, not after.
    validate_run_size(config.context_len, config.supported_context_lens, "context_len")
    get_implementation(config.implementation).check_build(config)
    if quantized_model is not None:
        conflict = checkpoint_conflict(
            Path(quantized_model).parent, config.repo_id
        ) or architecture_conflict(
            quantized_model, get_implementation(config.implementation).architecture
        )
        if conflict:
            raise AxScriptArtifactError(conflict)
        from .artifact_key import quant_key, read_cache_key, reuse_refusal

        logger.info("[axscript] reusing calibrated quantized_model from %s", quantized_model)
        bundle = QuantizedModel.load(quantized_model)
        refusal = reuse_refusal(
            read_cache_key(quantized_model), quant_key(config), whole_key=False
        )
        if refusal:
            raise AxScriptArtifactError(
                f"{quantized_model}: {refusal}: recalibrate, or match the recipe flags to the "
                "bundle"
            )
        # No calibration ran here: what is recorded is the one the reused bundle cost when the
        # build that made it ran (its artifact's own record), else nothing is known about it.
        timing = {
            key: value
            for key, value in artifact_build_timing(Path(quantized_model).parent).items()
            if key == build_timing.CALIBRATION_S
        }
        timing[build_timing.CALIBRATION_REUSED] = True
    else:
        with build_timing.recording() as timing, build_timing.calibrating():
            bundle = export_quantized_model(config)
    _log_context_memory(
        config.context_len,
        bundle.config,
        decode_batch_size=config.decode_batch_size,
        prefill_batch_size=config.prefill_batch_size,
    )
    from .artifact_key import artifact_key, write_cache_key

    key = artifact_key(config)
    if quantized_model is not None:  # a reused bundle keeps its own key, else an unknown one
        from .artifact_key import read_cache_key

        key["quant"] = read_cache_key(quantized_model) or {}
    if save_quantized_model:
        bundle_dir = Path(config.artifact_dir) / "quantized_model"
        bundle.save(bundle_dir)
        write_cache_key(bundle_dir, key["quant"])
    with build_timing.recording() as compiled, build_timing.compiling():
        artifact_dir = get_implementation(config.implementation).compile(bundle, config)
    timing.update(compiled)
    write_cache_key(artifact_dir, key)
    # What this directory was actually compiled at. The eval driver reads it back
    # rather than a build config's declared default, which may not describe THIS artifact.
    write_artifact_metadata(
        artifact_dir,
        compiled_seq_lens=[config.context_len],
        model_name=config.repo_id,
        # What the calibration ran on, as the vision-language build records it. A reused
        # `quantized_model` was calibrated elsewhere, so this build cannot say.
        calibration=(
            None
            if quantized_model is not None
            else calibration_record(config.cal_device, config.cal_threads)
        ),
        target_control_ir=getattr(config, "target_control_ir", False),
        build_timing=timing,
    )
    validate_artifact(artifact_dir, known_dtypes=_NP_DTYPE.keys())
    probe_runtime_load(artifact_dir)
    return artifact_dir


# model.json dtype strings -> numpy dtypes for buffer allocation.
_NP_DTYPE = {
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "float16": np.float16,
    "float32": np.float32,
    "uint64": np.uint64,
}


def artifact_repo_id(artifact_dir) -> str | None:
    """The HF repo_id a built artifact was made from, so downstream tools can default --repo-id.

    The read itself is `artifact_contract.artifact_checkpoint`, which both entry points use:
    one place decides which files record a checkpoint and in what order. This name stays
    because it is what the eval, chat and benchmark tools already call.
    """
    from ..shared.artifact_contract import artifact_checkpoint

    return artifact_checkpoint(artifact_dir)


def artifact_generation(artifact_dir) -> str:
    """The hardware generation ("OMEGA"/"EUROPA") a built artifact targets.

    The read is `artifact_contract.built_generation`, shared with the vision builder; this name
    stays because the eval, chat and benchmark tools already call it.
    """
    from ..shared.artifact_contract import built_generation

    return built_generation(artifact_dir)


# Kept under this name: callers and tests reach the loader through this module.
_load_host_params = load_host_params


#: Run-shape fields the COMPILED artifact decides, which a build-intent config only states
#: an intent for. Both reach the device as a buffer shape, so a disagreement is not a
#: preference but a mis-sized argument.
_COMPILED_RUN_FIELDS = ("context_len", "chunk_len")


def _compiled_run_config(config, pipeline: dict):
    """Return `config` with its run-shape fields taken from the artifact, not the intent.

    `pipeline.json` is the compiled truth; the config is what the card DECLARES it ships.
    The two legitimately differ for any artifact built at a non-default size (an
    `axzoo build --seq-len 1024`, or a context sweep), and the directory layout is the
    same shape either way, so nothing downstream can tell them apart.

    It matters because the host derives buffer shapes from this number:
    `make_batched_causal_mask` reshapes to `(..., context_len // 64, 64)`. Reading the intent
    for llama-3.1-8b -- shipped `context_len` 4096, artifact compiled at 1024 -- built a 4 MiB
    mask for a graph whose input is 1 MiB, and the device rejected the call by name:

        failed to find input handler for arg 3 with size 4194304 offset 0
        AXR_ERROR_INVALID_ARGUMENT: Argument validation failed

    This is the same rule the rest of the run path already follows (the implementation and
    the host params are resolved from `pipeline.json` two lines below); `context_len` was
    the one compiled parameter still being re-specified from the config.

    `batch_size` is deliberately NOT in the set: the batch axis is baked into the graphs the
    same way, but _check_batch_match below REFUSES a mismatch rather than following the
    artifact, because silently widening a caller's batch of one to the compiled batch would
    hand it back more sequences than it asked for.
    """
    compiled = {
        f: pipeline[f]
        for f in _COMPILED_RUN_FIELDS
        if pipeline.get(f) is not None and getattr(config, f, None) != pipeline[f]
    }
    # The context buckets go with `context_len`: a card's ladder is stated for its default
    # context, so an artifact built at another length carries the ladder it was built with.
    buckets = pipeline.get("context_buckets")
    if buckets is not None and tuple(buckets) != config.resolved_context_buckets:
        compiled["context_buckets"] = tuple(buckets)
        prefill = pipeline.get("prefill_context_buckets", buckets)
        compiled["bucket_prefill"] = list(prefill) == list(buckets)
    if not compiled:
        return config
    stated = {f: getattr(config, f, None) for f in compiled}
    if "chunk_len" in compiled:
        # The card's per-size mapping is a build-time DECLARATION: `GenerationConfig` resolves
        # `chunk_len` from it on every construction, `replace` included, so leaving the list in
        # place here would re-derive the card's width and discard the artifact's. Dropped only
        # when the artifact states a chunk of its own, which is the case this file exists for
        # (an `axzoo build --chunk-len`, or a size the card has since re-mapped).
        compiled["chunk_lens"] = None
    logger.debug("run config follows the artifact: %s (config stated %s)", compiled, stated)
    return replace(config, **compiled)


def _split_batches(pipeline: dict) -> tuple[int, int] | None:
    """(prefill, decode) batch of a split artifact (the two differ); None for a uniform one."""
    built = int(pipeline.get("batch_size", 1) or 1)
    prefill_batch = int(pipeline.get("prefill_batch_size", built) or built)
    decode_batch = int(pipeline.get("decode_batch_size", built) or built)
    return (prefill_batch, decode_batch) if prefill_batch != decode_batch else None


def _check_batch_match(pipeline: dict, config, *, split_ok: bool = False) -> None:
    """Requires the driver's batch_size to equal the one the artifact was compiled with.

    A split (prefill_batch_size != decode_batch_size) artifact is refused unless `split_ok`:
    the lockstep callers (perplexity, consistency, the lockstep generation loop) share one
    seq_pos per step, which a split artifact's per-row decode cache and host-slotted prefill
    were never built to answer. Generation passes `split_ok` and drives it row by row
    (`SplitBatchDriver.generate_token_ids`); its config must then state the same two batches.
    """
    built = int(pipeline.get("batch_size", 1) or 1)
    split = _split_batches(pipeline)
    if split is not None:
        prefill_batch, decode_batch = split
        if not split_ok:
            raise NotImplementedError(
                f"split prefill/decode artifact (prefill_batch_size={prefill_batch}, "
                f"decode_batch_size={decode_batch}); only generation (run, benchmark) and the "
                f"vLLM plugin drive one, row by row"
            )
        asked = (config.prefill_batch_size, config.decode_batch_size)
        if asked != split:
            raise ValueError(
                f"artifact was compiled split, prefill_batch_size {prefill_batch} and "
                f"decode_batch_size {decode_batch}, but the config asks for {asked[0]} and "
                f"{asked[1]}; the batch axis is baked into the graphs, so they must match"
            )
        return
    requested = config.decode_batch_size
    if built != requested:
        raise ValueError(
            f"artifact was compiled for batch_size {built} but config.decode_batch_size is "
            f"{requested}; the batch axis is baked into the graphs, so they must match"
        )


def run_batch_generation(
    runtime: "RuntimeModel",
    tokenizer: "PreTrainedTokenizerBase",
    artifact_dir: str | Path,
    prompts: Sequence[str | Sequence[int]],
    config: GenerationConfig,
    *,
    timing=None,
) -> Generator[list[str], None, None]:
    """Drive generation from the compiled artifact

    Each prompt is tokenized if it is a str, or is assumed to already be tokenized if it's an int.
    For each decode step, yields a list of cumulative decoded texts, with one per prompt.

    `timing` is the optional `RunStats` prefill sink; it is filled when the returned
    generator is first advanced, not here, because that is when the prefill runs.
    """
    impl, config, host_params, split = _prepare_batch_generation(artifact_dir, config)
    if split:
        return _texts(
            tokenizer,
            len(prompts),
            _split_token_ids(impl, runtime, tokenizer, prompts, config, host_params),
        )
    return impl.generate_batch(
        runtime, tokenizer, prompts, config, host_params=host_params, timing=timing
    )


def run_batch_generation_token_ids(
    runtime: "RuntimeModel",
    tokenizer: "PreTrainedTokenizerBase",
    artifact_dir: str | Path,
    prompts: Sequence[str | Sequence[int]],
    config: GenerationConfig,
    *,
    timing=None,
) -> Generator[list[int | None], None, None]:
    """`run_batch_generation`, yielding each step's token id per prompt instead of text.

    An entry is None once that prompt's sequence has stopped, so a caller counting what the
    batch emits (benchmark_generation) sees each lane's own length rather than one text
    growing per step.

    `timing` is the optional `RunStats` prefill sink; it is filled when the returned
    generator is first advanced, not here, because that is when the prefill runs. A split
    artifact prefills one row at a time, so it fills `row_prefill_s` (each row's own prefill)
    instead; the first step's time-to-first-token covers them all.
    """
    impl, config, host_params, split = _prepare_batch_generation(artifact_dir, config)
    if split:
        return _split_token_ids(
            impl, runtime, tokenizer, prompts, config, host_params, timing=timing
        )
    return impl.generate_batch_token_ids(
        runtime, tokenizer, prompts, config, host_params=host_params, timing=timing
    )


def _prepare_batch_generation(artifact_dir: str | Path, config: GenerationConfig):
    """Resolve the artifact's implementation, its compiled run shape, the host params, and
    whether it is split. The ARTIFACT says so, not the config: a uniform batch-N artifact
    driven by a config that states only its decode batch is still a lockstep batch."""
    artifact_dir = Path(artifact_dir)
    pipeline = json.loads((artifact_dir / "pipeline.json").read_text())
    host_params = _load_host_params(artifact_dir, pipeline)
    impl = get_implementation(pipeline["implementation"])
    config = _compiled_run_config(config, pipeline)
    _check_batch_match(pipeline, config, split_ok=True)
    return impl, config, host_params, _split_batches(pipeline) is not None


def _split_token_ids(impl, runtime, tokenizer, prompts, config, host_params, timing=None):
    """Each prompt in its own row of a split artifact (see SplitBatchDriver.generate_token_ids):
    the stream `generate_batch_token_ids` yields, with every row generating what its prompt
    generates alone on a batch-1 artifact.

    With a `timing` sink, each row's prefill is timed alone into `timing.row_prefill_s`: from
    when the generator is first advanced (or the previous row's prefill returned) to when this
    row's returns."""
    from .split_batch_driver import SplitBatchDriver

    driver = SplitBatchDriver(
        impl,
        runtime,
        host_params,
        rows=config.decode_batch_size,
        context_len=config.context_len,
        chunk_len=config.chunk_len,
    )
    ids = [
        tokenizer(p, return_tensors="np").input_ids[0] if isinstance(p, str) else p
        for p in prompts
    ]
    prompt_ids = [[int(t) for t in np.asarray(i).reshape(-1)] for i in ids]
    sampling = dict(
        eos_ids=stop_token_ids(tokenizer, config),
        max_new_tokens=config.max_new_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
    )
    if timing is None:
        return driver.generate_token_ids(prompt_ids, **sampling)
    return _timed_rows(driver, prompt_ids, sampling, timing)


def _timed_rows(driver, prompt_ids, sampling, timing):
    """The driver's stream, each row's prefill timed alone into `timing.row_prefill_s`. A
    generator, so the clock starts when the caller first advances it, as the prefill does."""
    mark = perf_counter()

    def admitted(row):
        nonlocal mark
        now = perf_counter()
        timing.row_prefill_s.append(now - mark)
        mark = now

    yield from driver.generate_token_ids(prompt_ids, on_prefill=admitted, **sampling)


def _texts(tokenizer, n: int, steps) -> Generator[list[str], None, None]:
    """Per step, each prompt's cumulative decoded text, from a token-id stream."""
    generated: list[list[int]] = [[] for _ in range(n)]
    for step in steps:
        for b, token_id in enumerate(step):
            if token_id is not None:
                generated[b].append(token_id)
        yield [tokenizer.decode(g, skip_special_tokens=True) for g in generated]


def __getattr__(name):
    """Re-export RuntimeModel from the shared runtime, resolved on first access.

    Deferred rather than imported at module level because this tree is vendored and is
    imported under a different package root in each checkout. Here it is
    `model_axscript.llm`, so `..` is `model_axscript`; in the compiler checkout it is
    `tests.integration.alto.llm`, where `..shared` does not exist. Resolving on access keeps
    the upward reference out of import time, so their checkout is unaffected and a re-port of
    this file conflicts visibly rather than breaking quietly.
    """
    if name == "RuntimeModel":
        from ..shared.runtime import RuntimeModel

        return RuntimeModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _quantile(ascending: list[float], q: float) -> float:
    """Linear-interpolated `q`-quantile of an ascending list, as the zoo's LLM recipe takes it."""
    k = (len(ascending) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(ascending) - 1)
    return ascending[lo] + (ascending[hi] - ascending[lo]) * (k - lo)


def benchmark_generation(
    runtime, tokenizer, artifact_dir, prompt: str | Sequence[int], config, *, warmup: bool = True
) -> dict:
    """Time a generation run: time-to-first-token (s), tokens generated, and
    steady-state decode throughput (tok/s, measured after the first token so it
    excludes prefill), and the 95th percentile of the gaps between decode steps
    (`itl_p95_ms`, None with fewer than two tokens). run_graph is synchronous, so
    wall-clock here is the real end-to-end latency (device step + host embedding /
    lm_head / sampling).

    When warmup is set (default), a throwaway generation primes the device first so
    TTFT reflects steady prefill latency rather than one-time first-launch overhead
    (kernel setup / buffer allocation). The warmup re-runs prefill from position 0,
    which the timed run then overwrites (a KV cache) or resets (a sequential-state model,
    in `ingest_prompt`), so it does not affect the measured output.

    `prefill_s` and its three parts come from the `RunStats` sink the implementation
    fills, so they are the prefill ALONE -- not the `ttft_s` bracket, which additionally
    pays the tokenizer, the argmax and the first `tokenizer.decode` because this loop
    consumes a lazy generator and all of that lands on the first `next()`. The sink is
    fresh per call and never handed the warmup run, whose cold dispatch is the cost the
    warmup exists to exclude.

    `prompt` is text, or token ids sent as they are (a prompt of an exact length). With
    `config.ignore_eos` the run generates exactly `config.max_new_tokens` and raises if the
    context ends it sooner, because a shorter run is not the size that was asked for.

    On a batched artifact every lane is filled with `prompt` (config.decode_batch_size copies), so
    the batch's output is MEASURED rather than derived from one real lane plus fillers:
    `tokens` / `decode_tok_per_s` are ONE lane's (lane 0, the per-slot figure a user of a
    single request sees) and `aggregate_tokens` / `aggregate_decode_tok_per_s` sum what
    every lane emitted per step. A lane that stops early stops counting, so on prompts with
    different completions the aggregate is less than per-lane x batch_size.
    """
    if config.ignore_eos and config.max_new_tokens is None:
        raise ValueError("ignore_eos needs max_new_tokens: the exact answer length to generate")
    prompts = [prompt] * int(config.decode_batch_size)
    if warmup:
        warm = run_batch_generation_token_ids(runtime, tokenizer, artifact_dir, prompts, config)
        for i, _ in enumerate(warm):
            if i >= 1:  # prefill + one decode step is enough to prime both graphs
                break
        warm.close()
    stats = RunStats()
    gen = run_batch_generation_token_ids(
        runtime, tokenizer, artifact_dir, prompts, config, timing=stats
    )
    start = perf_counter()
    ttft = first_done = previous = None
    lane_tokens = [0] * len(prompts)
    first_step_tokens = 0
    # Lane 0's own token ids, kept to decode the response text at the end -- a second run
    # to read the text back would cost another prefill+decode and could not be guaranteed
    # to be the run that was timed.
    lane0_ids: list[int] = []
    gaps_ms: list[float] = []
    for step in gen:
        emitted = [token is not None for token in step]
        now = perf_counter()
        if ttft is None:
            ttft = now - start
            first_done = now
            first_step_tokens = sum(emitted)
        else:
            gaps_ms.append((now - previous) * 1000.0)
        previous = now
        for lane, did_emit in enumerate(emitted):
            lane_tokens[lane] += did_emit
        if step[0] is not None:
            lane0_ids.append(step[0])
    decode_s = perf_counter() - first_done if first_done is not None else 0.0
    tokens = lane_tokens[0]
    if config.ignore_eos and tokens != config.max_new_tokens:
        raise RuntimeError(
            f"ignore_eos asked for {config.max_new_tokens} new tokens and the run generated "
            f"{tokens}: the context ran out first, so this is not the size that was asked for"
        )
    aggregate = sum(lane_tokens)
    # Both rates exclude the first step (prefill + first token), the same way as before.
    return {
        "ttft_s": ttft or 0.0,
        "tokens": tokens,
        "decode_tok_per_s": (tokens - 1) / decode_s if tokens > 1 and decode_s > 0 else 0.0,
        "itl_p95_ms": _quantile(sorted(gaps_ms), 0.95) if gaps_ms else None,
        "response": tokenizer.decode(lane0_ids, skip_special_tokens=True),
        "prefill_s": stats.prefill_s,
        "prefill_device_s": stats.prefill_device_s,
        "prefill_prep_s": stats.prefill_prep_s,
        "prefill_host_s": stats.prefill_host_s,
        # Device calls the prefill made: one per chunk, or one per token replayed through decode.
        "prefill_dispatches": stats.prefill_dispatches,
        "prefill_rows": stats.prefill_query_rows,
        # One request's own prefill: a split batch's rows each ran alone (their mean), else
        # the run's one prefill. A split row's `ttft_s` holds every row's prefill.
        "request_prefill_s": stats.request_prefill_s,
        "batch_size": len(prompts),
        "aggregate_tokens": aggregate,
        "aggregate_decode_tok_per_s": (
            (aggregate - first_step_tokens) / decode_s
            if aggregate > first_step_tokens and decode_s > 0
            else 0.0
        ),
    }


def time_to_first_token(
    runtime, tokenizer, artifact_dir, prompt_ids: Sequence[int], config
) -> float:
    """Seconds from asking for a generation to its first token, every lane fed `prompt_ids`.

    `prompt_ids` are sent as they are, so the prompt is exactly that many tokens. Timed from
    the same point as `benchmark_generation`'s `ttft_s` (the generator is lazy, so the prefill
    runs inside `next`). One run and no warm-up: the caller decides how many it takes.
    """
    one_token = copy.copy(config)  # `replace` would re-run __post_init__ and re-derive the chunk
    one_token.max_new_tokens = 1
    prompts = [list(prompt_ids)] * int(config.decode_batch_size)
    gen = run_batch_generation_token_ids(runtime, tokenizer, artifact_dir, prompts, one_token)
    start = perf_counter()
    try:
        next(gen)
        return perf_counter() - start
    finally:
        gen.close()


_PERPLEXITY_BLOCK = 512  # positions per host lm_head matmul (bounds the [block, vocab] memory)


def device_perplexity(runtime, artifact_dir, input_ids, config) -> float:
    """Teacher-forced perplexity of the compiled (on-device) model over input_ids.

    Scored in windows of the compiled context length (each window starts at
    position 0 and overwrites the KV cache). When a prefill graph is present, each
    window is one device call (the prefill output gives every position's hidden,
    causally conditioned); otherwise it falls back to the decode graph, one device
    call per token (far slower). Reflects the real on-device numerics (LUTs +
    float18), unlike the fake-quant torch proxy.

    `$AXSCRIPT_SCORE_GRAPH=decode` forces the decode graph even where a prefill graph
    exists. The two graphs are meant to agree - a healthy build has prefill-vs-decode
    top-1 agreement of 1.000 - so this is a DIAGNOSTIC, not a second way to report a
    number: it exists because a build whose PREFILL kernel is broken still has a sound
    decode kernel, and scoring through it says what the quantized weights are worth while
    a prefill bug is outstanding (as on qwen3.5-2b before its Metis kernel fixes: prefill
    cosine ~0 against fp, decode 0.984). Label any number taken this way as decode-scored -
    it is NOT the path the shipped prefill artifact uses, and it costs one device call per
    token.
    """
    artifact_dir = Path(artifact_dir)
    pipeline = json.loads((artifact_dir / "pipeline.json").read_text())
    host_params = _load_host_params(artifact_dir, pipeline)
    impl = get_implementation(pipeline["implementation"])
    assert isinstance(
        impl, DecoderLayerImplementation
    ), f"{impl.name} does not support on-device perplexity (needs prefill/decode graph names)"
    _check_batch_match(pipeline, config)
    ctx_len = config.context_len
    batch_size = config.decode_batch_size

    if hasattr(input_ids, "detach"):  # torch tensor (possibly on cuda) -> host numpy
        input_ids = input_ids.detach().cpu().numpy()
    ids = np.asarray(input_ids).reshape(-1)
    scorable = max(len(ids) - 1, 0)
    import os as _os

    forced = _os.environ.get("AXSCRIPT_SCORE_GRAPH", "").strip().lower()
    if forced not in ("", "prefill", "decode"):
        raise ValueError(f"AXSCRIPT_SCORE_GRAPH={forced!r}: expected 'prefill', 'decode' or unset")
    use_prefill = impl._prefill_graph_name() in getattr(runtime, "graph_names", ())
    if forced == "decode":
        use_prefill = False
    elif forced == "prefill" and not use_prefill:
        raise ValueError("AXSCRIPT_SCORE_GRAPH=prefill but this build has no prefill graph")
    logger.info(
        "on-device perplexity: scoring %d tokens via the %s graph, %d window(s) per call%s",
        scorable,
        "prefill" if use_prefill else "decode",
        batch_size,
        (
            " (FORCED by $AXSCRIPT_SCORE_GRAPH; a decode-scored number is not the "
            "shipped prefill path)"
            if forced
            else ""
        ),
    )
    windows = [
        w for w in (ids[s : s + ctx_len] for s in range(0, len(ids), ctx_len)) if len(w) > 1
    ]
    total_nll, n_tokens = 0.0, 0
    for group in _window_groups(windows, batch_size):
        # Each window is an independent sequence starting at position 0. A KV cache is simply
        # overwritten, but a sequential accumulator (Qwen3.5's DeltaNet recurrent + conv state)
        # would CONTINUE the previous window's state: on Metis that inflated qwen3.5-0.8b's
        # report perplexity by orders of magnitude. Start every window from a zeroed state.
        if impl.sequential_state and hasattr(runtime, "reset_state"):
            runtime.reset_state()
        layout = BatchLayout.from_prompts(group, batch_size)
        if use_prefill:
            n_window = _score_windows_prefill(
                impl, runtime, host_params, layout, ctx_len, config.chunk_len
            )
        else:
            n_window = _score_windows_decode(impl, runtime, host_params, layout, ctx_len)
        total_nll += n_window[0]
        n_tokens += n_window[1]
        logger.info("  scored %d / %d tokens", n_tokens, scorable)
    if n_tokens == 0:
        raise ValueError("need at least 2 tokens to measure perplexity")
    return math.exp(total_nll / n_tokens)


def _block_nll(logits: np.ndarray, targets: np.ndarray) -> float:
    """Summed -log_softmax(logits)[targets] over a [n, vocab] block."""
    logits = np.asarray(logits, dtype=np.float64)
    m = logits.max(axis=-1, keepdims=True)
    log_z = m[:, 0] + np.log(np.exp(logits - m).sum(axis=-1))
    tgt = logits[np.arange(len(targets)), targets.astype(int)]
    return float((log_z - tgt).sum())


def _window_groups(
    windows: Sequence[np.ndarray], batch_size: int
) -> Generator[list[np.ndarray], None, None]:
    """Group scoring windows into lockstep batches of at most batch_size.

    Only EQUAL-LENGTH windows share a group. Every window is ctx_len long except possibly the
    last, so this is one short group at the end at worst -- and it buys a lot: with no length
    spread there is no left padding, so no pad slots to exclude from the score, and the
    decode-replay path stays valid for recurrent models (padding would corrupt their state).
    """
    group: list = []
    for window in windows:
        if group and len(window) != len(group[0]):
            yield group
            group = []
        group.append(window)
        if len(group) == batch_size:
            yield group
            group = []
    if group:
        yield group


def _score_windows_prefill(
    impl, runtime, host_params, layout, ctx_len, chunk_len=None
) -> tuple[float, int]:
    """Score a batch of windows with one (possibly chunked) prefill + a chunked lm_head."""
    hidden = impl.prefill_hidden(runtime, host_params, layout, ctx_len, chunk_len)
    windows = [np.asarray(w) for w in layout.prompts[: layout.active]]
    n_pred = len(windows[0]) - 1  # positions 0..n_pred-1 predict tokens 1..n_pred
    block = max(1, _PERPLEXITY_BLOCK // layout.batch_size)
    total = 0.0
    for lo in range(0, n_pred, block):
        hi = min(lo + block, n_pred)
        logits = impl.compute_logits_seq(
            hidden[:, lo:hi], host_params, runtime=runtime
        )  # [batch, hi-lo, vocab]
        for b, window in enumerate(windows):
            total += _block_nll(logits[b], window[lo + 1 : hi + 1])
    return total, n_pred * layout.active


def _score_windows_decode(impl, runtime, host_params, layout, ctx_len) -> tuple[float, int]:
    """Score a batch of windows with the decode graph, one device call per position."""
    # Each window is an INDEPENDENT sequence starting at position 0; the deltanet recurrent/conv
    # state are accumulators (not position-indexed like the KV cache), so reset them or state leaks
    # from the previous group and corrupts the score. (DECODE_RESET=0 disables, for A/B testing.)
    import os as _os

    if _os.environ.get("DECODE_RESET", "1") == "1" and hasattr(runtime, "reset_state"):
        runtime.reset_state()
    windows = [np.asarray(w) for w in layout.prompts[: layout.active]]
    n_pred = len(windows[0]) - 1
    total = 0.0
    for pos in range(n_pred):
        # The group is unpadded (see _window_groups), so slot == position for every lane.
        logits = impl.decode_step(
            runtime, host_params, layout.slot_token_ids(np.array([pos])), pos, layout, ctx_len
        )
        for b, window in enumerate(windows):
            total += _block_nll(logits[b : b + 1], window[pos + 1 : pos + 2])
    return total, n_pred * layout.active


# A position counts toward the CONFIDENT decode<->prefill top-1 agreement only where the prefill
# reference's top-1 leads its runner-up by at least this many logits. It is the same margin main's
# divergence suite gates releases on (`--conf-margin`). At a near-tie, two device paths with
# independent rounding may each pick either token and neither is wrong; a decode fault flips
# confident positions too.
CONF_MARGIN = 1.0


def _logit_consistency(pre: np.ndarray, dec: np.ndarray) -> tuple[float, float, bool]:
    """One position: rel_l2, KL(softmax(pre)||softmax(dec)), top-1 (argmax) agreement."""
    pre = np.asarray(pre, dtype=np.float64).reshape(-1)
    dec = np.asarray(dec, dtype=np.float64).reshape(-1)
    rel_l2 = float(np.linalg.norm(dec - pre) / (np.linalg.norm(pre) + 1e-12))
    p = np.exp(pre - pre.max())
    p /= p.sum()
    q = np.exp(dec - dec.max())
    q /= q.sum()
    kl = float(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12))))
    return rel_l2, kl, bool(np.argmax(pre) == np.argmax(dec))


def decode_prefill_consistency(
    runtime,
    artifact_dir,
    input_ids,
    config,
    max_positions: int = 1024,
    bins: int = 8,
    verbose: bool = False,
    reset_recurrent_state: bool = False,
) -> dict[str, float]:
    """Prefill<->decode logit-consistency check (decode numerical soundness, no reference).

    device_perplexity validates only the PREFILL kernel (it takes the prefill graph when
    present). This drives the DECODE kernel over the same window and compares its per-position
    next-token logits against the prefill kernel's: any divergence is purely the decode path
    (sdpa_decode + incremental int8 KV cache).

    Decode runs FIRST on the fresh (zero-init) cache, exactly how real generation runs it,
    then prefill provides the reference. (Decoding over a prefill-dirtied cache would mis-test a
    state generation never sees, and reset_state OOMs L2 at large ctx.) We also score BOTH paths'
    top-1 against the actual next token, which tells us which path is sound in absolute terms (a
    healthy model lands ~0.4-0.55 greedy top-1 on natural text), so a cross-path disagreement
    can't be misread.

    Returns flat scalars (suitable for the eval suite): rel_l2 mean/p95/max, KL mean/p95, cross
    top-1 agreement, each path's top-1-vs-actual accuracy, and drift indicators.
    """
    artifact_dir = Path(artifact_dir)
    pipeline = json.loads((artifact_dir / "pipeline.json").read_text())
    host_params = _load_host_params(artifact_dir, pipeline)
    impl = get_implementation(pipeline["implementation"])
    assert isinstance(
        impl, DecoderLayerImplementation
    ), f"{impl.name} does not support decode/prefill consistency checking"
    _check_batch_match(pipeline, config)
    ctx_len = config.context_len
    if impl._prefill_graph_name() not in getattr(runtime, "graph_names", ()):
        raise ValueError("decode_prefill_consistency needs both prefill and decode graphs")

    if hasattr(input_ids, "detach"):
        input_ids = input_ids.detach().cpu().numpy()
    ids = np.asarray(input_ids).reshape(-1)
    k = min(max_positions, len(ids) - 1, ctx_len - 1)
    if k < 2:
        raise ValueError("need at least 2 tokens for the consistency check")
    window = ids[: k + 1]
    targets = window[1 : k + 1]  # actual next token at each position
    # One window, driven as a batch of one so this works against a batched artifact too (the
    # spare lanes are fillers, discarded). Deliberately NOT scoring batch_size windows in
    # parallel: this is a numerical check, not a throughput path, and it has to hold every
    # decoded position's logits to compare against prefill's -- k*vocab floats already, which
    # batching would multiply by batch_size for no extra signal. Raise max_positions instead.
    layout = BatchLayout.from_prompts([window[:k]], config.decode_batch_size)

    # --- DECODE on the fresh cache (the instance is zero-init at load; matches generation). ---
    # A sequential accumulator is only fresh on the first metric after a load: `evaluate` runs
    # device metrics on one runtime, so this check can follow another metric's last sequence.
    # A kernel that zeroes its state only on a prefill at position 0 (prefill_starts_sequences,
    # the AxQ state_scale) needs it too: this leg decodes from position 0 with no prefill.
    fresh_decode = impl.sequential_state or impl.prefill_starts_sequences
    if (reset_recurrent_state or fresh_decode) and hasattr(runtime, "reset_state"):
        runtime.reset_state()
    dec_logits = None
    dec_top1_actual = np.empty(k, dtype=bool)
    for pos in range(k):
        d = np.asarray(
            impl.decode_step(
                runtime, host_params, layout.slot_token_ids(np.array([pos])), pos, layout, ctx_len
            )[0]
        ).reshape(-1)
        if dec_logits is None:
            dec_logits = np.empty((k, d.shape[0]), dtype=np.float32)
        dec_logits[pos] = d
        dec_top1_actual[pos] = int(np.argmax(d)) == int(targets[pos])
        if verbose and (pos + 1) % 256 == 0:
            logger.info(
                "  decode %d/%d  top1-vs-actual~%.3f",
                pos + 1,
                k,
                dec_top1_actual[: pos + 1].mean(),
            )

    # --- PREFILL reference (one call; overwrites the cache, but decode is already captured). ---
    # A sequential accumulator is CONTINUED, not overwritten, so without a reset the reference
    # would start from decode's leftover state (qwen3.5: top-1 0.425 unreset, 0.900 reset).
    if impl.sequential_state and hasattr(runtime, "reset_state"):
        runtime.reset_state()
    chunk_len = config.chunk_len
    hidden = impl.prefill_hidden(runtime, host_params, layout, ctx_len, chunk_len)
    # Through the SAME head decode used, so what follows is the decode path alone. Lane 0:
    # the window was driven as a batch of one.
    pre = np.asarray(
        impl.compute_logits_seq(hidden[:, :k], host_params, runtime=runtime)[0]
    )  # [k, vocab]
    head = _head_consistency(impl, pre, hidden[:, :k], host_params, runtime)

    rel = np.empty(k)
    kls = np.empty(k)
    top1 = np.empty(k, dtype=bool)
    pre_top1_actual = np.empty(k, dtype=bool)
    for pos in range(k):
        rel[pos], kls[pos], top1[pos] = _logit_consistency(pre[pos], dec_logits[pos])
        pre_top1_actual[pos] = int(np.argmax(pre[pos])) == int(targets[pos])
    top2 = np.sort(np.asarray(pre, dtype=np.float64), axis=-1)[:, -2:]
    confident = (top2[:, 1] - top2[:, 0]) >= CONF_MARGIN

    edges = np.linspace(0, k, bins + 1, dtype=int)
    first_bin = rel[edges[0] : edges[1]].mean() if edges[1] > edges[0] else rel.mean()
    last_lo = edges[bins - 1]
    if verbose:
        logger.info(
            "decode/prefill consistency over %d positions  (prefill top1-vs-actual=%.3f, "
            "decode top1-vs-actual=%.3f):",
            k,
            pre_top1_actual.mean(),
            dec_top1_actual.mean(),
        )
        for b in range(bins):
            lo, hi = edges[b], edges[b + 1]
            if hi > lo:
                logger.info(
                    "  pos %5d-%-5d  rel_l2=%.4f KL=%.4f cross-top1=%.1f%% "
                    "(pre-acc=%.1f%% dec-acc=%.1f%%)",
                    lo,
                    hi,
                    rel[lo:hi].mean(),
                    kls[lo:hi].mean(),
                    top1[lo:hi].mean() * 100,
                    pre_top1_actual[lo:hi].mean() * 100,
                    dec_top1_actual[lo:hi].mean() * 100,
                )
    return {
        "decode_consistency_positions": float(k),
        "decode_rel_l2_mean": float(rel.mean()),
        "decode_rel_l2_p95": float(np.percentile(rel, 95)),
        "decode_rel_l2_max": float(rel.max()),
        "decode_kl_mean": float(kls.mean()),
        "decode_kl_p95": float(np.percentile(kls, 95)),
        "cross_top1_agreement": float(top1.mean()),
        # Restricted to positions where prefill's top-1 leads by >= CONF_MARGIN logits (nan
        # when there are none); the gate floors this one, see regression.self_consistency.
        "cross_top1_agreement_confident": (
            float(top1[confident].mean()) if confident.any() else float("nan")
        ),
        "cross_top1_confident_positions": float(confident.sum()),
        "prefill_top1_vs_actual": float(pre_top1_actual.mean()),
        "decode_top1_vs_actual": float(dec_top1_actual.mean()),
        "cross_top1_last_bin": float(top1[last_lo:].mean()),
        "decode_rel_l2_last_over_first": float(rel[last_lo:].mean() / (first_bin + 1e-12)),
        **head,
    }


def _head_consistency(impl, dev, hidden, host_params, runtime) -> dict[str, float]:
    """The device lm_head (``dev``, already scored) against the host fp16 gemv on the same hidden.

    Its own signal: the decode<->prefill comparison runs both sides through whichever head
    the artifact has, so the head's quantization goes unmeasured unless reported here.
    Empty when the artifact has no device head.
    """
    if not impl.has_device_head(runtime):
        return {}
    host = np.asarray(impl.compute_logits_seq(hidden, host_params))[0]  # lane 0: a batch of one
    k = dev.shape[0]
    rel = np.empty(k)
    top1 = np.empty(k, dtype=bool)
    for pos in range(k):
        rel[pos], _kl, top1[pos] = _logit_consistency(host[pos], dev[pos])
    return {
        "head_rel_l2_mean": float(rel.mean()),
        "head_rel_l2_max": float(rel.max()),
        "head_top1_agreement": float(top1.mean()),
    }


def _bare_config(source: str, revision: str | None = None):
    """A bare `PreTrainedConfig` that keeps the `tokenizer_class` named in `source`'s config.json.

    It is what AutoTokenizer's own fallback reads for a config AutoConfig refuses, less the
    misleading warning that the checkpoint instantiates a model of type ``. A class this
    transformers cannot import (a remote-code one) is left out: AutoTokenizer would call
    `.from_pretrained` on the `None` its lookup returns, so the class then comes from
    `tokenizer_config.json` as it does for a config that names none.
    """
    from transformers import PreTrainedConfig

    # Not public API: the lookup AutoTokenizer itself runs on a config's class. Re-check it on
    # a transformers bump.
    from transformers.models.auto.tokenization_auto import tokenizer_class_from_name

    config_dict, _ = PreTrainedConfig.get_config_dict(source, revision=revision)
    name = config_dict.get("tokenizer_class")
    if name:
        # AutoTokenizer looks a config's class up without its `Fast` suffix.
        lookup = name if "PreTrainedTokenizerFast" in name else name.removesuffix("Fast")
        if tokenizer_class_from_name(lookup) is None:
            name = None
    return PreTrainedConfig(tokenizer_class=name)


def _custom_code_config(repo_id: str) -> dict:
    """`{'config': _bare_config(...)}` when the checkpoint's config needs its own code, else `{}`.

    AutoTokenizer reads the config to pick a tokenizer class. For a checkpoint whose config
    is served only by its own modeling code (Domyn Edge's `domynedge`), transformers refuses
    it and falls back to a bare `PreTrainedConfig` read from that same file, warning that a
    `domynedge` checkpoint instantiates a model of type ``. Passing the bare config up front is
    the same choice without the misleading warning.
    """
    from transformers import AutoConfig

    try:
        AutoConfig.from_pretrained(repo_id, trust_remote_code=False)
    except ValueError as e:
        if "contains custom code" in str(e):
            return {"config": _bare_config(repo_id)}
    except OSError:
        pass
    return {}


def load_tokenizer(repo_id: str):
    """AutoTokenizer.from_pretrained with a fallback for checkpoints whose
    tokenizer_config names a tokenizer_class this transformers version doesn't have
    (e.g. LFM2.5's "TokenizersBackend"). The tokenizer.json itself is a standard fast
    tokenizer, so load it directly and re-attach the special tokens from the config so
    eos/bos detection still works for generation.
    """
    from transformers import AutoConfig, AutoTokenizer

    from .checkpoint import config_source, tokenizer_source

    source, revision = config_source(repo_id)
    tokenizer_repo, tokenizer_revision = tokenizer_source(repo_id)
    try:
        # An adapter repo has no config.json to name its tokenizer class, so the base's names
        # it; without this, an offline load fails on the config the hub would answer 404 for.
        if source != repo_id:
            try:
                base = AutoConfig.from_pretrained(
                    source, revision=revision, trust_remote_code=False
                )
            except ValueError:  # any base AutoConfig cannot read, as AutoTokenizer falls back
                base = _bare_config(source, revision)
            config = {"config": base}
        else:
            config = _custom_code_config(repo_id)
        return AutoTokenizer.from_pretrained(
            tokenizer_repo, revision=tokenizer_revision, trust_remote_code=False, **config
        )
    except ValueError as e:
        if "does not exist or is not currently imported" not in str(e):
            raise
        import json

        from transformers import PreTrainedTokenizerFast

        from .checkpoint import repo_file

        special = {}
        chat_template = None
        try:  # carry eos/bos/pad/unk so the decode loop can detect stop tokens
            cfg = json.load(open(repo_file(repo_id, "tokenizer_config.json")))
            for key in ("eos_token", "bos_token", "pad_token", "unk_token"):
                val = cfg.get(key)
                tok = val.get("content") if isinstance(val, dict) else val
                if tok:
                    special[key] = tok
            # Carry model_input_names too: PreTrainedTokenizerFast defaults to including
            # token_type_ids, which a decoder-only LM does not accept, so `generate(**tok(
            # text))` raises "model_kwargs are not used by the model: ['token_type_ids']"
            # -- the exact call --run and the chat path make. LFM2.5-350M declares
            # ["input_ids", "attention_mask"]; honour whatever the checkpoint says.
            input_names = cfg["model_input_names"] if "model_input_names" in cfg else None
            if input_names is not None and len(input_names) > 0:
                special["model_input_names"] = input_names
            chat_template = cfg.get("chat_template")  # may be inlined here
        except Exception:  # noqa: BLE001 - special tokens are best-effort
            pass
        if chat_template is None:
            # Newer checkpoints (e.g. LFM2.5) ship the template as a separate
            # chat_template.jinja rather than inlined in tokenizer_config.json. Without
            # it AutoTokenizer's fallback loses chat formatting, which not only blocks
            # --apply-chat-template but silently degrades calibration (build_calibration
            # gates chat sources on tokenizer.chat_template), leaving the assistant-turn
            # / eos regime out-of-distribution and mis-quantising the stop token.
            try:
                chat_template = open(repo_file(repo_id, "chat_template.jinja")).read()
            except Exception:  # noqa: BLE001 - not all checkpoints have one
                pass
        return PreTrainedTokenizerFast(
            tokenizer_file=repo_file(repo_id, "tokenizer.json"),
            chat_template=chat_template,
            **special,
        )


def _tokenize_calibration(config: GenerationConfig, tokenizer=None) -> list:
    """Build calibration samples as [1, <=window] input tensors.

    When config.calibration_texts is set, splits that raw text into
    config.num_calib_samples windows of config.calib_window tokens. Otherwise builds
    the diverse, chat-aware mix from config.calib_sources (see calibration.py).
    """
    if tokenizer is None:
        tokenizer = load_tokenizer(config.repo_id)

    window = config.calib_window
    if config.calibration_texts:
        ids = tokenizer("\n\n".join(config.calibration_texts), return_tensors="pt").input_ids[0]
        n = min(config.num_calib_samples, ids.numel() // window)
        if n == 0:  # corpus shorter than one window
            samples = [ids.unsqueeze(0)]
        else:
            samples = [ids[i * window : (i + 1) * window].unsqueeze(0) for i in range(n)]
        return [b.to(config.cal_device) for b in samples]

    from .calibration import build_calibration, distribute_budget

    sources = (
        distribute_budget(config.calib_budget, config.calib_sources)
        if config.calib_budget
        else config.calib_sources
    )
    samples = build_calibration(sources, tokenizer, window)
    if not samples:  # every source unavailable -> minimal raw fallback
        import datasets

        ds = datasets.load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        ids = tokenizer("\n\n".join(t for t in ds["text"] if t.strip()), return_tensors="pt")
        samples = [ids.input_ids[0][:window].unsqueeze(0)]
    stacked = _stack(samples, config.calib_batch)
    return stacked.replace([b.to(config.cal_device) for b in stacked])


def _stack(samples: list, batch: int) -> list:
    """Group same-length calibration windows into [batch, window] tensors.

    Done here rather than in calibrate() so every consumer of the list benefits -- the two
    calibration passes, the LUT-range recording and the decode-scale recording all iterate
    it. Only equal-length windows are grouped; a short tail (a source that ran out) stays
    on its own rather than being padded, since padding would feed the observers values the
    model will never see. The result carries each row's index in ``samples``
    (quant.CalibrationBatches), which the down_proj clip search reads its rows by.
    """
    from .quant import CalibrationBatches

    if batch <= 1:
        return CalibrationBatches(samples, [(i,) for i in range(len(samples))])
    import torch

    by_len: dict = {}
    for index, s in enumerate(samples):
        by_len.setdefault(tuple(s.shape[1:]), []).append((index, s))
    out, rows = [], []
    for group in by_len.values():
        for i in range(0, len(group), batch):
            chunk = group[i : i + batch]
            tensors = [s for _, s in chunk]
            out.append(torch.cat(tensors, dim=0) if len(tensors) > 1 else tensors[0])
            rows.append(tuple(index for index, _ in chunk))
    return CalibrationBatches(out, rows)


def main(config: GenerationConfig, prompt: str | None = None) -> str:
    from ..shared.runtime import RuntimeModel

    # None takes the model's own declared seed prompt rather than a literal of this
    # module's, so there is one place a default prompt is written down.
    if prompt is None:
        prompt = config.prompt
    artifact_dir = build_artifact(config)
    tokenizer = load_tokenizer(config.repo_id)
    runtime = RuntimeModel(artifact_dir / "model.json", NUM_SUB_DEVICES[config.generation])
    texts = [""]
    for texts in run_batch_generation(runtime, tokenizer, artifact_dir, [prompt], config):
        pass
    return texts[0]


if __name__ == "__main__":
    print(main(GenerationConfig()))
