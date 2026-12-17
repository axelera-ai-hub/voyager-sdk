# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The one calibrate-and-quantize step every two-tower (VLM) build runs.

Each family declares what is its own in a `VlmQuantRecipe` (its SmoothQuant groups, the tower
whose activation observers it sets, its observer method and its smoothing strengths), and
`resolve` applies what a caller overrode. Every builder, its architecture's `quantize`, and the
debugging tool `vlm/shared/stage_diff.py` run `calibrate_and_quantize` with the resolved recipe,
so the host reference the tool measures is the model the build quantizes. The sequence is the
same for every family: point the vision tower's affine observers at the calibration method,
calibrate, SmoothQuant and QK-smooth, re-derive the smoothed scales, switch to fake-quant, then
record the nonlinearity (LUT) ranges.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Callable

logger = logging.getLogger(__name__)

CALIB_METHODS = ("minmax", "percentile")
LUT_PHASES = ("after", "during", None)


def _visual(model):
    """The vision tower of a family that names it ``visual``."""
    try:
        return model.visual
    except AttributeError:
        raise AttributeError(
            f"{type(model).__name__} has no `visual` tower: its recipe must name the tower "
            "(`VlmQuantRecipe.vision`) the calibration method applies to"
        ) from None


@dataclass(frozen=True)
class VlmQuantRecipe:
    """What a VLM family declares about its post-training quantization.

    ``groups`` returns the input-sharing SmoothQuant groups of a loaded model, and
    ``architecture`` names the registered `LLMArchitecture` whose LUT recorders the step drives.
    ``vision`` returns the tower ``calib_method`` applies to; the decoder always keeps min/max,
    because a percentile clip of an LM head's tails costs accuracy (they are the answer, not
    outliers). ``calib_method`` is "minmax" (the toolkit default) or "percentile" at
    ``percentile``. ``qk_alpha`` None means the family has no QK-Norm and so no QK smoothing.
    """

    groups: Callable
    architecture: str
    vision: Callable = _visual
    calib_method: str = "minmax"
    percentile: float = 99.99
    smooth_alpha: float | None = 0.8
    qk_alpha: float | None = 0.5


def resolve(
    recipe: VlmQuantRecipe,
    *,
    calib_method: str | None = None,
    percentile: float | None = None,
    smooth_alpha: float | None = None,
    qk_alpha: float | None = None,
) -> VlmQuantRecipe:
    """The recipe a build runs: the family's, with each value a caller set in place of its own.

    None keeps the family's value. A QK strength for a family without QK-Norm is refused rather
    than recorded as a setting the build did not use.
    """
    if calib_method is not None and calib_method not in CALIB_METHODS:
        raise ValueError(f"calib_method must be one of {CALIB_METHODS}, not {calib_method!r}")
    if qk_alpha is not None and recipe.qk_alpha is None:
        raise ValueError(
            f"qk_alpha must be None for the {recipe.architecture} family, not {qk_alpha!r}: it "
            "has no QK-Norm, so there is no QK smoothing to apply"
        )
    given = {
        "calib_method": calib_method,
        "percentile": percentile,
        "smooth_alpha": smooth_alpha,
        "qk_alpha": qk_alpha,
    }
    return dataclasses.replace(recipe, **{k: v for k, v in given.items() if v is not None})


def apply_calibration_method(tower, calib_method: str, percentile: float = 99.99) -> int:
    """Point ``tower``'s affine activation observers at ``calib_method``.

    Percentile clipping is the ViT fix for the heavy per-channel outliers SigLIP-style
    LayerNorm outputs carry: min/max is monotone in the sample count, so more calibration data
    only widens every scale. Returns the number of observers changed (0 for "minmax", which is
    the toolkit default).
    """
    if calib_method == "minmax":
        return 0
    from .quant import set_calibration_method

    changed = set_calibration_method(tower, calib_method, percentile=percentile)
    logger.info(
        "%s clipping (p=%s) on %d vision activation observers", calib_method, percentile, changed
    )
    return changed


def calibrate_and_quantize(
    model,
    calibration,
    recipe: VlmQuantRecipe,
    *,
    luts: str | None = "after",
    progress: Callable[[str], None] | None = None,
) -> None:
    """Calibrate ``model`` on ``calibration`` and switch it to W8A8 fake-quant as the (resolved)
    ``recipe`` says.

    ``luts`` is when the LUT ranges are recorded: "after" the quantization (a pass of its own),
    "during" its calibration passes (one pass fewer, ranges taken on the fp activations), or
    None (not here; the caller records them). ``progress``, when given, is told each phase as it
    starts ("quantize", then "luts" for a pass of its own).
    """
    if luts not in LUT_PHASES:
        raise ValueError(f"luts must be one of {LUT_PHASES}, not {luts!r}")
    if recipe.calib_method not in CALIB_METHODS:
        raise ValueError(
            f"calib_method must be one of {CALIB_METHODS}, not {recipe.calib_method!r}"
        )
    from ..shared import build_timing
    from .models.architecture import get_architecture
    from .quant import quantize_model, reset_lut_ranges

    arch = get_architecture(recipe.architecture)
    with build_timing.calibrating():
        started = perf_counter()
        if recipe.calib_method != "minmax":
            apply_calibration_method(recipe.vision(model), recipe.calib_method, recipe.percentile)
        if progress is not None:
            progress("quantize")
        if luts == "during":
            # Recording only flips the flag, so stale ranges are cleared first.
            reset_lut_ranges(model)
            arch.set_calibration_recording(model, True)
        try:
            quantize_model(
                model,
                calibration,
                groups=recipe.groups(model),
                smooth_alpha=recipe.smooth_alpha,
                qk_alpha=recipe.qk_alpha,
            )
        finally:
            if luts == "during":
                arch.set_calibration_recording(model, False)
        quantized = perf_counter()
        logger.info("quantized in %.0fs", quantized - started)
        if luts == "after":
            if progress is not None:
                progress("luts")
            arch.record_lut_ranges(model, calibration)
            logger.info(
                "calibration done in %.0fs (quantize %.0fs + LUT ranges %.0fs)",
                perf_counter() - started,
                quantized - started,
                perf_counter() - quantized,
            )
