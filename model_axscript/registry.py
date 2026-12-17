# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Which model a tag names, and where its code lives.

A tag (`qwen3-0.6b`, `dinov2-vits14`) is what a user types and what a card, a build
directory and a report are keyed on. The package that declares it is the model's own
`__init__.py`, through `MODEL_TAG`. This resolves the one from the other by reading the
declaration, never by importing the package: an import pulls torch and the compiler in, and
listing the models must cost nothing.

A model sits at `<family>/<model>/` or at `<family>/<task>/<model>/`. Both depths are
registered the same way, because the depth is a navigation choice per family (a family with
one task has nothing to group by) and a tag must not encode it.
"""

from __future__ import annotations

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parent


def _declared(init_path: Path, name: str):
    """The literal a model package assigns to `name` at module scope, or None.

    Read rather than imported, for the reason the module docstring gives: importing a model
    package pulls torch and the compiler in, and answering "what does this model declare"
    must cost nothing. A non-literal value reads as None -- a declaration this can only
    learn by executing the package is not a declaration this promises to see.
    """
    for node in ast.parse(init_path.read_text()).body:
        # `NAME: type = value` declares as plainly as `NAME = value`; skipping it would read
        # an annotated declaration as no declaration at all.
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id == name:
                try:
                    return ast.literal_eval(node.value)
                except ValueError:
                    return None
    return None


def _declared_tag(init_path: Path) -> str | None:
    """The `MODEL_TAG = "..."` a model package declares, or None when it declares none."""
    tag = _declared(init_path, "MODEL_TAG")
    return None if tag is None else str(tag)


def _is_public(part: str) -> bool:
    """Whether a path component can be part of a model's address."""
    return not part.startswith((".", "_")) and part != "skills"


def _candidate_dirs() -> list[Path]:
    """Directories that may declare a model, at either depth the tree uses.

    Nothing here decides whether a directory IS a model: `MODEL_TAG` does. So the toolkit's
    own packages (`llm/ops`, `llm/models/<arch>`) are candidates and simply declare nothing.
    """
    candidates = (*_ROOT.glob("*/*/__init__.py"), *_ROOT.glob("*/*/*/__init__.py"))
    return sorted(
        init.parent
        for init in candidates
        if all(_is_public(part) for part in init.relative_to(_ROOT).parts[:-1])
    )


def models() -> dict[str, Path]:
    """Every registered tag, mapped to its model directory, sorted by tag."""
    found: dict[str, Path] = {}
    for model in _candidate_dirs():
        tag = _declared_tag(model / "__init__.py")
        if tag is not None:
            found[tag] = model
    return dict(sorted(found.items()))


def model_dir(tag: str) -> Path:
    """The directory of the model `tag` names, or KeyError naming what is registered."""
    found = models()
    if tag not in found:
        known = ", ".join(found) or "no models are registered in this tree"
        raise KeyError(f"unknown model {tag!r}; registered tags: {known}")
    return found[tag]


def _address(tag: str) -> tuple[str, ...]:
    """The path components of the model's directory below `model_axscript`."""
    return model_dir(tag).relative_to(_ROOT).parts


def family(tag: str) -> str:
    """The driver family the model belongs to (`llm`, `vlm`, `vision`, `decision`).

    The FIRST component below `model_axscript`, not the parent directory: where a family
    groups its models by task the parent is the task, and it is the family that selects
    which driver runs the model.
    """
    return _address(tag)[0]


def task(tag: str) -> str:
    """The zoo TASK the model is grouped under, which selects a vision model's eval harness.

    The SECOND component below `model_axscript`, where `family()` is the first. A model at the
    flat depth has no task level to read, and that is said by name rather than guessed at: a
    guess here would score one task's dataset under another task's metric.
    """
    address = _address(tag)
    if len(address) < 3:
        raise KeyError(
            f"{tag} is not grouped by task: it sits at {'/'.join(address[:-1])}, so there is "
            f"no task level to read. Group it as <family>/<task>/<model>/ to give it one."
        )
    return address[1]


def declared(tag: str, name: str):
    """The literal the model `tag`'s `__init__.py` assigns to `name`, or None; never imported.

    For a door that must agree with a driver on a card's plain declaration (`EVAL_ENGINE`)
    without paying for the import the driver itself does.
    """
    return _declared(model_dir(tag) / "__init__.py", name)


def supported_generations(tag: str) -> tuple[str, ...] | None:
    """The hardware generations the model `tag` may be built for, upper-cased, or None for all.

    A model whose kernels exist on one part only declares it in its `__init__.py`, e.g.
    `SUPPORTED_GENERATIONS = ("EUROPA",)`; the door refuses every other `--generation` before
    anything is downloaded or calibrated. Undeclared means every generation. Read rather than
    imported, like `MODEL_TAG`, so the refusal costs nothing.
    """
    from model_axscript.shared.hardware import supported_generation

    init_path = model_dir(tag) / "__init__.py"
    declared = _declared(init_path, "SUPPORTED_GENERATIONS")
    if declared is None:
        return None
    # Refused rather than coerced: a bare "EUROPA" would iterate as six one-letter names, and
    # an empty tuple would refuse every build. Both are a typo in the card, not a choice.
    if isinstance(declared, str):
        raise ValueError(
            f"SUPPORTED_GENERATIONS in {init_path} must be a tuple of generation names, not a "
            f"single string: write ({declared!r},)"
        )
    if not declared:
        raise ValueError(f"SUPPORTED_GENERATIONS in {init_path} is empty; leave it out instead")
    return tuple(supported_generation(generation) for generation in declared)


def required_device_memory_gib(tag: str) -> float | None:
    """The device DDR in GiB the model `tag` needs to load, or None when any card will do.

    A model whose weights only fit a larger card declares it in its `__init__.py`, e.g.
    `REQUIRED_DEVICE_MEMORY_GIB = 64`, compared against the DDR `axdevice` prints beside the
    card (the runtime's `max_memory`). The door refuses a smaller card before it loads
    anything. Read rather than imported, like `MODEL_TAG`.
    """
    init_path = model_dir(tag) / "__init__.py"
    declared = _declared(init_path, "REQUIRED_DEVICE_MEMORY_GIB")
    if declared is None:
        return None
    # bool is an int, and True would read as a 1 GiB floor: a typo, not a size.
    if isinstance(declared, bool) or not isinstance(declared, (int, float)) or declared <= 0:
        raise ValueError(
            f"REQUIRED_DEVICE_MEMORY_GIB in {init_path} must be a positive number of GiB, "
            f"got {declared!r}"
        )
    return declared


def package(tag: str) -> str:
    """The importable package path of the model `tag` names."""
    return ".".join((_ROOT.name, *_address(tag)))
