# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The cache key of a decoder build: what a quantized bundle and a compiled artifact were made
from, recorded as ``cache_key.json`` beside each so a later build or eval reuses one only when
it was made from the same inputs.

A function of the config alone, so it imports no torch: the build, the eval context and the
perf report (which checks a given artifact against the row it is asked to measure) all read it.
"""

from __future__ import annotations

import json
from pathlib import Path

from .implementation import get_implementation
from .shared.config import (
    clip_down_proj_enabled,
    clip_down_proj_setting,
    per_token_down_proj_enabled,
    two_plane_softmax_enabled,
    prefill_rung_widths,
)

CACHE_KEY_FILE = "cache_key.json"


#: The architectures whose text decoder has a down_proj clip site (a SwiGLUMLP quantized
#: through quant.quantize_model), so whose bundle depends on GenerationConfig.clip_down_proj
#: (on by default only for shared.config.CLIP_DOWN_PROJ_ON_BY_DEFAULT).
#: Kept beside quant_key, which must stay torch-free; test_quant checks it against the models.
CLIP_DOWN_PROJ_ARCHITECTURES = frozenset(
    {
        "lfm2",
        "lfm2vl",
        "lfm3",
        "lfm3vl",
        "llama",
        "ministral3",
        "qwen3",
        "qwen3.5",
        "qwen3vl",
        "smolvlm2",
    }
)


def clips_down_proj(architecture: str, config) -> bool:
    """Whether a build of ``architecture`` with ``config`` clips the down_proj input: it has a
    clip site and GenerationConfig.clip_down_proj (or the declared default) turns it on."""
    return architecture in CLIP_DOWN_PROJ_ARCHITECTURES and clip_down_proj_enabled(
        architecture, clip_down_proj_setting(config)
    )


def quant_key(config) -> dict:
    """The inputs that determine the quantized bundle (calibration + smoothing)."""
    c = config
    impl = get_implementation(c.implementation)
    return {
        "repo_id": c.repo_id,
        "architecture": impl.architecture,
        "calib_budget": c.calib_budget,
        "smooth_alpha": c.smooth_alpha,
        "qk_alpha": c.qk_alpha,
        # Keyed on what the build DOES: recorded only when it clips, so a build that does not
        # keeps the key it always had on every architecture, a clipping one keys apart, and a
        # later change of an architecture's default changes the key with it.
        **({"clip_down_proj": True} if clips_down_proj(impl.architecture, c) else {}),
        # Quantizes + unties the head, so the bundle itself differs. Keyed off what the build
        # does, not off the request.
        "device_lm_head": impl.uses_device_head(c),
        "hessian_device": c.hessian_device,
        "hessian_dtype": c.hessian_dtype,
        "calib_dtype": c.calib_dtype,
        # A CPU at another thread count fits different int8 weights
        # (shared.hardware.DEFAULT_CAL_THREADS), so neither may reuse the other's bundle.
        # The device is not keyed: the build calibrates on `cal_device` and the eval context
        # on `device`, so one key field could not describe both.
        "cal_threads": c.cal_threads,
        # In the key or an RTN build silently reuses the GPTQ bundle.
        "gptq": c.gptq,
        # Recorded only when the build runs them, so every build without them keeps its key.
        **({"two_plane_softmax": True} if two_plane_softmax_enabled(c) else {}),
        **({"per_token_down_proj": True} if per_token_down_proj_enabled(c) else {}),
    }


def artifact_key(config) -> dict:
    """The inputs that determine the compiled artifact (the bundle + the compile shape)."""
    c = config
    rungs = prefill_rung_widths(c)
    return {
        "quant": quant_key(c),
        "implementation": c.implementation,
        "context_len": c.context_len,
        "chunk_len": c.chunk_len,
        "num_cores": c.num_cores,
        # A compile-time memory budget: changing it changes the buffer placement, so
        # a cached artifact built at another value must not be reused.
        "resources": c.resources,
        "prefill_batch_size": c.prefill_batch_size,
        "decode_batch_size": c.decode_batch_size,
        "phases": sorted(c.phases),
        "target": c.target,
        "generation": c.generation,
        "target_control_ir": c.target_control_ir,
        "context_buckets": list(c.resolved_context_buckets),
        "prefill_context_buckets": list(c.prefill_context_buckets),
        "bucket_chunk_lens": list(c.bucket_chunk_lens),
        # The width rungs compiled (not the widths asked for, some of which may compile
        # nothing at this size), only when there are any, so every artifact built without
        # one keeps its key.
        **({"prefill_rungs": list(rungs)} if rungs else {}),
    }


#: The quant recipe steps a key records only when the build runs them.
RECIPE_STEPS = ("clip_down_proj", "two_plane_softmax", "per_token_down_proj")


def recorded_recipe(artifact_dir: Path) -> dict:
    """The quant recipe steps an artifact was built with, as GenerationConfig settings, read
    from its cache_key.json: each True when its key records it, else False. An artifact with no
    readable key predates the recipes and ran none. A run config takes these instead of a
    default resolved from a checkpoint id it may not have."""
    quant = (read_cache_key(artifact_dir) or {}).get("quant") or {}
    return {name: bool(quant.get(name)) for name in RECIPE_STEPS}


def read_cache_key(d: Path) -> dict | None:
    """A product's recorded key: None when it has no cache_key.json (it predates keyed
    caching), {} when the file says nothing usable (unreadable, or a recorded null). {} is an
    unknown key, not a missing one: no build's key matches it, so nothing reuses it as keyless."""
    try:
        text = (Path(d) / CACHE_KEY_FILE).read_text()
    except OSError:
        return None
    try:
        recorded = json.loads(text)
    except ValueError:
        return {}
    return recorded if isinstance(recorded, dict) else {}


def reuse_refusal(recorded: dict | None, requested: dict, *, whole_key: bool) -> str | None:
    """Why a product keyed ``recorded`` cannot stand for a build keyed ``requested``, or None
    when it can: the one reuse rule every reuse site applies.

    A product with no key (``recorded`` None) predates keyed caching and the quant recipe steps
    (the down_proj clip, two-plane softmax, per-token down_proj), so it stands only for a build
    that runs none of them. A keyed one must match the whole key (``whole_key``: a cached
    product) or, for a bundle named explicitly (--quantized-model), the recipe steps alone, as
    an explicit reuse may differ in how it was calibrated."""
    asked = requested.get("quant", requested)
    if recorded is None:
        steps = [step for step in RECIPE_STEPS if asked.get(step)]
        return f"it has no key, so it predates {', '.join(steps)}" if steps else None
    if whole_key:
        return None if recorded == requested else "its key records another build"
    have = recorded.get("quant", recorded)
    differ = [step for step in RECIPE_STEPS if bool(have.get(step)) != bool(asked.get(step))]
    if not differ:
        return None
    return "; ".join(
        f"it was calibrated with {step} {'on' if have.get(step) else 'off'} and this build "
        f"has it {'on' if asked.get(step) else 'off'}"
        for step in differ
    )


def cache_ok(d: Path, key: dict) -> bool:
    """A cached product is reusable if its recorded key matches (reuse_refusal)."""
    return reuse_refusal(read_cache_key(d), key, whole_key=True) is None


def write_cache_key(d: Path, key: dict) -> None:
    (Path(d) / CACHE_KEY_FILE).write_text(json.dumps(key, indent=2, sort_keys=True, default=str))
