# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""A HuggingFace text config's RoPE settings, whichever transformers version wrote them.

transformers 4.x (its ``to_dict()``, and the config.json it saves, as most hub checkpoints
are) spells RoPE as flat keys: ``rope_theta``, an optional ``rope_scaling`` block, and for some
families a flat ``partial_rotary_factor``. transformers 5.x (its ``to_dict()``, and ANY
config.json it saves) drops the flat theta and scaling and writes one ``rope_parameters``
block holding all of them, with ``rope_type: "default"`` for plain RoPE. A reader that knows
only one spelling either raises ``KeyError: 'rope_theta'`` on the other or, where it has a
default to fall back to, silently builds a different model.

So the config readers ask this module, and get the 5.x shape either way.
"""

from __future__ import annotations


def rope_parameters(cfg: dict) -> dict:
    """The RoPE settings of ``cfg`` as one ``rope_parameters``-shaped dict.

    Always holds ``rope_theta`` and ``rope_type``, plus whatever the type carries (a llama3
    ``factor``, Qwen3-VL's ``mrope_section``, a ``partial_rotary_factor``). Read from
    ``rope_parameters`` when the config has one that names a theta or a type; a block without
    its own theta takes the top-level ``rope_theta``, as transformers 5 does. Otherwise it is
    assembled from the flat keys. 4.x's legacy ``type`` is spelt ``rope_type`` either way. A
    config with no theta anywhere raises ``KeyError: 'rope_theta'``, naming the key a reader
    cannot do without.

    A copy: the caller may pop from it without touching ``cfg``.
    """
    nested = cfg.get("rope_parameters")
    if isinstance(nested, dict) and {"rope_theta", "rope_type", "type"} & nested.keys():
        rope = dict(nested)
        if "rope_theta" not in rope:  # transformers 5 also takes a top-level theta
            rope["rope_theta"] = cfg["rope_theta"]
    else:
        rope = dict(cfg.get("rope_scaling") or {})
        rope["rope_theta"] = cfg["rope_theta"]
    if "type" in rope and "rope_type" not in rope:
        rope["rope_type"] = rope.pop("type")
    rope.setdefault("rope_type", "default")
    if "partial_rotary_factor" in cfg:
        rope.setdefault("partial_rotary_factor", cfg["partial_rotary_factor"])
    return rope


def rope_scaling(rope: dict) -> dict | None:
    """The rescaling part of a ``rope_parameters(...)`` result: None for plain RoPE, else the
    block without the theta and the rotary fraction. What the Llama reader keeps as
    ``rope_scaling``, so a llama3 block reads the same from either spelling."""
    if rope.get("rope_type", "default") == "default":
        return None
    return {k: v for k, v in rope.items() if k not in ("rope_theta", "partial_rotary_factor")}
