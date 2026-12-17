# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The one line a `run` prints about how it will decode, and where that setting came from.

A run follows the checkpoint's generation_config, as transformers' `generate` does, so a
checkpoint that samples answers differently each time. Printed before the answer, the line
tells a reader that two different answers are expected and which flag makes them repeat.
"""

from __future__ import annotations

#: The sampling knobs the line names, in this order, when they shape the distribution.
_KNOBS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")
_NEUTRAL = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": None, "repetition_penalty": 1.0}
_CHECKPOINT = "the checkpoint's generation_config"
_DEFAULTS = "transformers' defaults (the artifact has no generation_config.json)"


def decoding_line(model, overrides: dict) -> str:
    """``model`` is the loaded VLM (its ``generation_config`` is read, when it has one);
    ``overrides`` the keywords the run passes to `generate` (``{"do_sample": False}`` for
    --greedy or a zero temperature, named knobs, or nothing)."""
    generation_config = getattr(model, "generation_config", None)
    # transformers builds a generation_config from the model config when the directory has
    # no generation_config.json, and marks it so.
    own = generation_config is not None and not getattr(
        generation_config, "_from_model_config", False
    )
    origin = _CHECKPOINT if own else _DEFAULTS

    def setting(name):
        if name in overrides:
            return overrides[name]
        return getattr(generation_config, name, None)

    if not setting("do_sample"):
        if overrides.get("do_sample") is False:
            return "decoding: greedy, as the command line asks"
        return f"decoding: greedy from {origin}"
    knobs = [
        f"{name} {setting(name):g}"
        for name in _KNOBS
        if setting(name) is not None and setting(name) != _NEUTRAL[name]
    ]
    # --do-sample alone on a greedy checkpoint is the command line's choice too.
    named = overrides.get("do_sample") is True or any(name in overrides for name in _KNOBS)
    source = f"the command line over {origin}" if named else origin
    shape = f" ({', '.join(knobs)})" if knobs else ""
    return f"decoding: sampling{shape} from {source}; pass --greedy for repeatable output"
