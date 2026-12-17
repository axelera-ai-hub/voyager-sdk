# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Which module builds and loads a card's device graph, resolved from its `implementation`.

Two builders exist for the same ViT encoder. `imported_dino` authors the device graph in this
tree, on `model_axscript/llm/models/dino/`; `axten_encoder` hands the upstream module to
`axelera.compiler.axten` and lets the compiler match and lower it. A card names one and changes
nothing else, and the name it declares is the one written into `pipeline.json`, so an artifact
records what built it.

THE IMPORT IS DEFERRED ON PURPOSE, not for load time. Both builders register the alto op
`llm.matmul`, `model_axscript/llm/ops/matmul.py` on one side and
`axten/ops/transformers/matmul.py` on the other, and the second registration raises
`Operation llm.matmul is already registered`. One process can therefore hold ONE builder.
Importing only the resolved one is what keeps that true; comparing the two means two processes.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
from pathlib import Path

from model_axscript.shared.artifact_contract import built_generation

# `implementation` -> the module in this package that owns the graph. The prefix names the model
# family, as it already did, and the suffix names who implements the device graph.
_BUILDERS = {
    "dinov2-metis": "imported_dino",
    "vit-metis": "imported_dino",
    "dinov2-axten": "axten_encoder",
    "vit-axten": "axten_encoder",
    # The two depth families have no in-tree recipe at all: neither head is the linear one
    # `imported_dino` bakes, so axten is the only builder that can produce them.
    "dinov2-depth-axten": "axten_encoder",
    "depth-anything-axten": "axten_encoder",
}


def builder_for(config):
    """The builder module for `config.implementation`, imported now and not before."""
    try:
        module = _BUILDERS[config.implementation]
    except KeyError:
        raise ValueError(
            f"unknown implementation {config.implementation!r}; this family builds through "
            f"{sorted(_BUILDERS)}"
        ) from None
    return importlib.import_module(f".{module}", __package__)


#: The prefix of the DPU compiler's environment overrides, which it reads as compile settings.
_UNRECORDED_BUILD_ENV_PREFIX = "AXELERA_DPU_"
#: The environment overrides the in-tree kernels and axten's ViT kernels read as compile
#: settings, by name: `DINO_` and `VIT_` are prefixes a user's own variables can carry.
_UNRECORDED_BUILD_ENV_NAMES = (
    "DINO_GELU_NLUTS",
    "DINO_HIDDEN_FP16",
    "DINO_MLP_MSHARD",
    "DINO_QPARAM_FP16",
    "DINO_SDPA_NLUTS",
    "VIT_ALLOW_BATCH_MC",
    "VIT_GELU_NLUTS",
    "VIT_HIDDEN_FP16",
    "VIT_MLP_MSHARD",
    "VIT_MSHARD_OFF",
    "VIT_QPARAM_FP16",
    "VIT_SDPA_NLUTS",
)


def _unrecorded_build_env() -> list[str]:
    """The compile overrides set in the environment, which `pipeline.json` cannot record."""
    return sorted(
        name
        for name in os.environ
        if name.startswith(_UNRECORDED_BUILD_ENV_PREFIX) or name in _UNRECORDED_BUILD_ENV_NAMES
    )


def build_artifact(config):
    """Compile `config`'s artifact through the builder it names.

    At ``config.cal_threads`` torch threads, whichever builder it is and whoever asked (the
    door's `build`, `axzoo report`, an implicit build before `run`): every vision card's build
    reaches this, and the count is what `meta.json` records (`build.build_provenance`), so the
    calibration has to run at it. See ``shared.hardware.DEFAULT_CAL_THREADS``.

    Refused while any compile override (`_unrecorded_build_env`) is set, even to an empty
    value. The compiler reads `AXELERA_DPU_UNROLL` in place of `AltoConfig.dpu_unroll` and the
    kernels read the others, but `pipeline.json` records only the card's settings, so the
    artifact would claim one build while holding another.
    """
    from model_axscript.shared.hardware import DEFAULT_CAL_THREADS, calibration_threads

    overridden = _unrecorded_build_env()
    if overridden:
        raise RuntimeError(
            f"{', '.join(overridden)} set, and a card build cannot record it; unset it (for the "
            "unroll, set EncoderConfig.dpu_unroll instead)"
        )
    with calibration_threads(getattr(config, "cal_threads", DEFAULT_CAL_THREADS)):
        return builder_for(config).build_artifact(config)


def load_device(config):
    """The loaded device for an artifact built through the builder `config` names."""
    return builder_for(config).load_device(config)


#: The artifact's entry point, and the file that says one is there at all. Every builder writes
#: it at the artifact root; the graph model itself sits wherever its compiler puts it
#: (`imported_dino` beside it, axten one directory down), so `model.json` is NOT the check.
ARTIFACT_ENTRY = "pipeline.json"


def artifact_exists(artifact_dir) -> bool:
    """Is there an artifact of any builder at `artifact_dir`?"""
    return (Path(artifact_dir) / ARTIFACT_ENTRY).is_file()


def as_built(config):
    """`config` set to the generation and shard its artifact was compiled for, to load it as is.

    For a caller that loads an existing build without choosing a part, such as an eval or a
    benchmark of a given directory: `is_built` would otherwise read the config's defaults as a
    request for another build and recompile it, and a load would reserve the default shard
    rather than the cores the graph spans. The shard is the span `is_built` compares
    (`compiled_span`), so the two agree on every artifact, including one that predates the
    recorded `shard`; that record is the fallback when the graph model cannot be read.
    Unchanged when no artifact is there, or when its `pipeline.json` cannot be read, which
    `is_built` then rebuilds.
    """
    from .config import for_generation

    artifact_dir = Path(config.artifact_dir)
    if not artifact_exists(artifact_dir):
        return config
    try:
        generation = built_generation(artifact_dir)
        pipeline = json.loads((artifact_dir / ARTIFACT_ENTRY).read_text())
    except (OSError, ValueError):
        return config
    config = for_generation(config, generation)
    try:
        shard = compiled_span(artifact_dir, pipeline)
    except (OSError, KeyError, ValueError):
        shard = pipeline.get("shard")
    return config if shard is None else dataclasses.replace(config, shard=int(shard))


def compiled_span(artifact_dir, pipeline: dict) -> int:
    """The cores the artifact's graph model was compiled across (`runtime.required_cores`)."""
    from model_axscript.shared.runtime import required_cores

    graph_model = json.loads((Path(artifact_dir) / pipeline["device_model_json"]).read_text())
    return required_cores(graph_model)


def release(config, device) -> None:
    """Give the part back through the builder that loaded `device`.

    Resolved from the config, like `build_artifact` and `load_device`, rather than by probing the
    device object: the two builders hold their reservation in different places, and which one is
    in hand is a fact the config already carries.
    """
    builder_for(config).release(device)


def device_name(config, device) -> str | None:
    """The device `device` actually opened, through the builder that loaded it."""
    return builder_for(config).device_name(device)


def is_built(config) -> bool:
    """Is there an artifact at `config.artifact_dir` that THIS configuration's builder wrote?

    `pipeline.json` is the check because it is the contract's own entry point and every builder
    writes it in the same place, while the graph model itself sits wherever its compiler puts it
    (`imported_dino` beside it, axten one directory down).

    The implementation it records has to match, because the two builders lay their artifacts out
    differently. A card whose `implementation` changed with a build already on disk therefore
    rebuilds, rather than handing one builder's directory to the other's loader and failing on a
    missing file several frames down.

    `dpu_unroll` has to match for a different reason: both settings lay the artifact out the
    same way and either loads, so a mismatch would run, and report the other build's speed as
    this one's. An artifact that predates the field was compiled without the unroll.
    `sdpa_weights_zero_point` is compared for the same reason; an artifact without it used 0.
    So are the core span the graph model was compiled onto and the compiled image size, which
    the artifact directory is not keyed by. A size left to the processor is not compared. So
    does the hardware generation it was compiled for, since a build for one part does not load
    on another. A `pipeline.json` that records none predates the field and was built for Omega.

    An artifact whose `pipeline.json` or graph model cannot be read is rebuilt.
    """
    artifact_dir = Path(config.artifact_dir)
    if not artifact_exists(artifact_dir):
        return False
    try:
        pipeline = json.loads((artifact_dir / ARTIFACT_ENTRY).read_text())
        span = compiled_span(artifact_dir, pipeline)
    except (OSError, KeyError, ValueError) as exc:
        print(f"[build] {artifact_dir} cannot be read ({exc}); rebuilding")
        return False
    built = (
        pipeline.get("implementation"),
        pipeline.get("dpu_unroll", False),
        pipeline.get("sdpa_weights_zero_point", 0),
        span,
        pipeline.get("image_size") if config.image_size is not None else None,
        built_generation(artifact_dir),
    )
    asked = (
        config.implementation,
        config.dpu_unroll,
        config.sdpa_weights_zero_point,
        config.shard,
        config.image_size,
        config.generation,
    )
    if built == asked:
        return True
    print(
        f"[build] {artifact_dir} was built as (implementation, dpu_unroll, "
        f"sdpa_weights_zero_point, cores, image_size, generation) = {built!r} and this "
        f"configuration asks for {asked!r}; rebuilding"
    )
    return False
