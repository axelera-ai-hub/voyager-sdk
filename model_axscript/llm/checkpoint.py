# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Architecture-agnostic HuggingFace checkpoint loading helpers."""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import torch

from ..shared.checkpoint import own_file as _own_file

logger = logging.getLogger(__name__)

#: The fp8 storage dtypes a HuggingFace checkpoint can hold weights in. Built by lookup
#: because which of them a given torch has is a version question, and a missing one is not
#: an error: it is a dtype no checkpoint on this host can contain.
FP8_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, name, None)
        for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    )
    if dtype is not None
)

#: What marks a PEFT adapter repository, as opposed to a full checkpoint.
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"


def repo_file(repo_id: str, filename: str, *, optional: bool = False) -> str | None:
    """`filename` from a local checkpoint DIRECTORY or from a hub repo.

    Everything in HuggingFace takes either spelling -- ``from_pretrained("Qwen/…")`` and
    ``from_pretrained("./my-finetune")`` are the same call -- so custom weights are a
    directory the caller points at, not a second code path. ``optional`` returns None
    instead of raising, for the files a checkpoint may legitimately not have (the shard
    index of a single-file checkpoint).

    A LoRA adapter repository (see `lora_adapter`) is its base model plus the adapter: a
    file the adapter repo does not carry (the base `config.json`, its shards and index) is
    read from the base it names, at the revision it names. A file it does carry, typically
    the tokenizer, is its own.
    """
    path = _own_file(repo_id, filename)
    if path is None and filename != ADAPTER_CONFIG:
        adapter = lora_adapter(repo_id)
        if adapter is not None:
            path = _own_file(adapter["base_model_name_or_path"], filename, adapter.get("revision"))
    if path is None and not optional:
        if Path(repo_id).is_dir():
            raise FileNotFoundError(f"{filename} not found in {repo_id}")
        # The hub's offline "not cached" error subclasses EntryNotFoundError, so it lands here too.
        raise FileNotFoundError(
            f"{filename} not found in {repo_id}, or not cached while the hub is offline "
            "or unreachable"
        )
    return path


def has_file(repo_id: str, filename: str) -> bool:
    """Whether the checkpoint carries `filename`, as `repo_file` would resolve it.

    `repo_file(optional=True)` also returns None when the hub is offline and nothing is cached.
    Here only an answer that the file is absent counts as no: the directory lacks it, the hub
    answered 404, or, offline, the hub cache recorded it as missing. Anything else is raised,
    for a file whose absence changes what is built.
    """
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError

    repo, revision = config_source(repo_id)
    if repo != repo_id and _own_file(repo_id, filename) is not None:
        return True  # an adapter's own copy wins over its base's
    if Path(repo).is_dir():
        return (Path(repo) / filename).exists()
    try:
        hf_hub_download(repo, filename, revision=revision)
        return True
    except LocalEntryNotFoundError:  # a subclass of EntryNotFoundError, so caught first
        cached = try_to_load_from_cache(repo, filename, revision=revision)
        if cached is not None and not isinstance(cached, str):
            return False  # offline, and the hub cache recorded an earlier 404
        raise FileNotFoundError(
            f"cannot tell whether {repo_id} has {filename}: the hub is offline or unreachable "
            "and nothing about it is cached"
        ) from None
    except EntryNotFoundError:
        return False


def config_source(repo_id: str) -> tuple[str, str | None]:
    """`(repo, revision)` to read the HuggingFace configs of `repo_id` from: an adapter's are
    its base's, at the revision the adapter names."""
    adapter = lora_adapter(repo_id)
    if adapter is None:
        return repo_id, None
    return adapter["base_model_name_or_path"], adapter.get("revision")


def tokenizer_source(repo_id: str) -> tuple[str, str | None]:
    """`(repo, revision)` to load the tokenizer of `repo_id` from: an adapter's own when it
    carries one, else its base's, as `repo_file` resolves a single file."""
    adapter = lora_adapter(repo_id)
    if adapter is None or any(
        _own_file(repo_id, name) for name in ("tokenizer_config.json", "tokenizer.json")
    ):
        return repo_id, None
    return adapter["base_model_name_or_path"], adapter.get("revision")


#: Adapter options under which the merged weight is exactly `W + (alpha / r) * B @ A`: where
#: the adapter sits and how it was trained, never what it computes. Any other option that is
#: set is refused, so an option PEFT adds later is refused until someone checks it.
_MERGE_EXACT = frozenset(
    {
        "base_model_name_or_path",
        "revision",
        "peft_type",
        "peft_version",
        "task_type",
        "inference_mode",
        "r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "exclude_modules",
        "layers_to_transform",
        "layers_pattern",
        "auto_mapping",
        "megatron_core",
        "ensure_weight_tying",
        # Read only by QA-LoRA, which `use_qalora` gates.
        "qalora_group_size",
        # Checked by value below.
        "bias",
        "lora_bias",
        "init_lora_weights",
    }
)


@functools.lru_cache(maxsize=64)
def lora_adapter(repo_id: str) -> dict | None:
    """The `adapter_config.json` of a PEFT LoRA adapter repo, or None for a full checkpoint.

    The signal is the files, not the name: a repo with an adapter config and no
    `config.json` of its own is an adapter. Every option this loader does not merge
    exactly is refused by name, because a merge that ignores one builds a model that is
    neither the base nor the fine-tune and reports no error.
    """
    if _own_file(repo_id, "config.json") is not None:
        return None
    path = _own_file(repo_id, ADAPTER_CONFIG)
    if path is None:
        return None
    with open(path) as f:
        adapter = json.load(f)
    if adapter.get("peft_type") != "LORA":
        raise ValueError(f"{repo_id}: only LoRA adapters load, not {adapter.get('peft_type')!r}")
    named = [k for k, v in adapter.items() if k not in _MERGE_EXACT and v]
    if adapter.get("bias", "none") != "none":
        named.append("bias")
    if adapter.get("lora_bias"):
        named.append("lora_bias")
    # PiSSA, OLoRA, CorDA and the like move part of the base into the adapter at init.
    if adapter.get("init_lora_weights", True) not in (True, False, "gaussian"):
        named.append("init_lora_weights")
    if named:
        raise ValueError(f"{repo_id}: LoRA options this loader does not merge: {sorted(named)}")
    if adapter.get("revision") is None:
        # Said once (this is cached): a base pushed after the adapter was trained is merged
        # into as readily as the one it was trained on, and nothing else would show it.
        logger.warning(
            "%s names no revision of its base %s; the base is read at its current main",
            repo_id,
            adapter["base_model_name_or_path"],
        )
    return adapter


def checkpoint_keys(repo_id: str) -> list[str]:
    """Every tensor name a checkpoint holds, read from its index or shard headers."""
    from safetensors import safe_open

    index_path = repo_file(repo_id, "model.safetensors.index.json", optional=True)
    if index_path is not None:
        with open(index_path) as f:
            return sorted(json.load(f)["weight_map"])
    with safe_open(repo_file(repo_id, "model.safetensors"), "pt") as f:
        return sorted(f.keys())


def adapter_root(repo_id: str, modules: list[str]) -> str:
    """The checkpoint prefix of the module the adapter wrapped.

    PEFT names a target by its path inside the module it wrapped, which is rarely the
    checkpoint root: Kev wraps Qwen3.5's text model, whose layers sit under
    `model.language_model.` beside an `mtp.layers.0` that shares their leaf names. A single
    target can therefore end two keys; the module the adapter wrapped is the ONE prefix
    under which every target exists, so it is resolved over the whole checkpoint, never per
    target and never over a caller's filtered subset. No such prefix raises.

    Two such prefixes (every target in `layers.0`) resolve to the one outside `mtp.`: PEFT
    wraps the text model, which has no MTP tower, so every loader merges into the same tower
    and an MTP-only loader merges nothing. Any other tie raises.
    """
    keys = checkpoint_keys(repo_id)
    common = None
    for module in modules:
        leaf = module + ".weight"
        prefixes = {k[: -len(leaf)] for k in keys if k == leaf or k.endswith("." + leaf)}
        common = prefixes if common is None else common & prefixes
    if common and len(common) > 1:
        text = {p for p in common if not p.startswith("mtp.")}
        common = text if len(text) == 1 else common
    if not common or len(common) != 1:
        raise RuntimeError(
            f"{repo_id}: the adapter's targets resolve to {sorted(common or [])} checkpoint "
            f"prefixes, expected exactly one"
        )
    return common.pop()


def merge_lora_adapter(repo_id: str, adapter: dict, state_dict: dict[str, torch.Tensor]) -> int:
    """Fold the adapter into `state_dict` in place, `W += (alpha / r) * B @ A`. Returns the count.

    Each target is the key `adapter_root + module + .weight`. A target the caller's key
    filter left out of `state_dict` is not merged (that caller loads other weights); every
    other is. The merged weight is float32, so a delta below a bf16 weight's half-ulp
    survives until the model's own parameter dtype decides.
    """
    from safetensors.torch import load_file

    path = repo_file(repo_id, ADAPTER_WEIGHTS)
    scale = float(adapter["lora_alpha"]) / float(adapter["r"])
    tensors = load_file(path, device="cpu")
    names = sorted(k for k in tensors if k.endswith(".lora_A.weight"))
    if not names:
        raise RuntimeError(f"{repo_id}: the adapter carries no lora_A/lora_B pairs")
    unpaired = [n for n in names if n.replace(".lora_A.", ".lora_B.") not in tensors]
    if unpaired:
        raise RuntimeError(
            f"{repo_id}: lora_A without its lora_B for "
            f"{[n[: -len('.lora_A.weight')] for n in unpaired][:5]}"
        )
    pairs = {n for name in names for n in (name, name.replace(".lora_A.", ".lora_B."))}
    # An embedding adapter, a DoRA magnitude or a saved module is a tensor this merge would
    # silently drop.
    leftover = sorted(set(tensors) - pairs)
    if leftover:
        raise RuntimeError(
            f"{repo_id}: adapter tensors this loader does not merge: {leftover[:5]}"
        )
    modules = [n[: -len(".lora_A.weight")].removeprefix("base_model.model.") for n in names]
    root = adapter_root(repo_id, modules)
    merged = 0
    for name, module in zip(names, modules):
        key = root + module + ".weight"
        if key not in state_dict:
            continue
        weight = state_dict[key]
        a = tensors[name].to(weight.device, torch.float32)
        b = tensors[name.replace(".lora_A.", ".lora_B.")].to(weight.device, torch.float32)
        state_dict[key] = weight.float() + scale * (b @ a)
        merged += 1
    return merged


def _refuse_adapter(repo_id: str, loader: str) -> None:
    # shortcut: only the eager loader merges; extend these when an adapter on a model that needs them appears.
    if lora_adapter(repo_id) is not None:
        raise NotImplementedError(
            f"{repo_id} is a LoRA adapter, which {loader} does not merge; it loads through "
            f"load_hf_safetensors"
        )


def shard_files(repo_id: str) -> list[str]:
    """The checkpoint's safetensors shard filenames, in a stable order.

    A sharded checkpoint carries an index mapping each tensor to its shard; a
    single-file one (e.g. Qwen3-0.6B) has no index and is just ``model.safetensors``.
    Shared by both loaders below so the two agree on what a checkpoint contains.
    """
    index_path = repo_file(repo_id, "model.safetensors.index.json", optional=True)
    if index_path is None:
        return ["model.safetensors"]
    with open(index_path) as f:
        return sorted(set(json.load(f)["weight_map"].values()))


def load_hf_safetensors(
    repo_id: str,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = torch.float32,
    key_filter: Callable[[str], bool] | None = None,
) -> dict[str, torch.Tensor]:
    """Merges the safetensors shards of a hub repo OR a local directory into one dict.

    ``dtype=None`` keeps each tensor as the checkpoint stores it (bf16 for the Qwen
    releases) instead of upcasting on the way in. That matters from 8B up: the caller
    already holds an fp32 model, so an fp32 staging dict doubles the peak to twice the
    model, which is what an ordinary host gets OOM-killed for. Copying bf16 into an fp32
    parameter widens it on write, and bf16 -> fp32 is exact, so the loaded weights are
    identical either way. A LoRA adapter's merged targets come back float32 regardless (see
    `merge_lora_adapter`).

    key_filter, when given, is applied per-tensor as each shard loads: a name it
    rejects is never added to the returned dict. Filter here rather than on the
    result -- a caller that discards keys from the return value still pays for
    materializing every one of them first (e.g. a VLM checkpoint's vision/MTP
    towers alongside its text tower, which is what made this worth adding).

    This holds the WHOLE checkpoint in memory, so a caller that then loads it into an
    already-allocated model has two full copies resident. Past ~8B parameters use
    stream_hf_safetensors_into instead; see its docstring.
    """
    # Imports deferred so this module is importable without the optional deps.
    from safetensors.torch import load_file

    state_dict: dict[str, torch.Tensor] = {}
    for shard in shard_files(repo_id):
        shard_path = repo_file(repo_id, shard)
        for name, tensor in load_file(shard_path, device=str(device)).items():
            if key_filter is not None and not key_filter(name):
                continue
            state_dict[name] = tensor if dtype is None else tensor.to(dtype)
    adapter = lora_adapter(repo_id)
    if adapter is not None:
        merged = merge_lora_adapter(repo_id, adapter, state_dict)
        logger.info(
            "[axscript] %s is a LoRA adapter on %s: merged %d weights (alpha %s, r %s)",
            repo_id,
            adapter["base_model_name_or_path"],
            merged,
            adapter["lora_alpha"],
            adapter["r"],
        )
    return state_dict


@torch.no_grad()
def stream_hf_safetensors_into(
    model: torch.nn.Module,
    repo_id: str,
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[list[str], list[str]]:
    """Copies a checkpoint into an ALREADY-ALLOCATED model, one shard at a time.

    Returns ``(missing, unexpected)`` with the same meaning as
    ``load_state_dict(strict=False)``: model tensors no shard supplied, and checkpoint
    tensors the model has no slot for.

    The point is peak memory. ``load_hf_safetensors`` merges every shard into one dict
    and ``load_state_dict`` then copies that into the model, so both are resident at
    once -- 2x the parameters. At 9.8B in float32 that is ~79 GB, which does not fit in
    a 62 GB host; streaming caps the peak at the model plus ONE shard (~43 GB for the
    same model). Each tensor is copied straight into its destination with
    ``Tensor.copy_``, which does the dtype conversion in place, so no full-precision
    copy of the shard is materialised either.

    The model must be constructed normally (not on ``torch.device("meta")`` +
    ``to_empty()``): non-persistent buffers absent from the checkpoint -- the RoPE
    inverse frequencies, the observers' running min/max, the SmoothQuant scales -- get
    their values from ``__init__``, and ``to_empty`` would leave those uninitialised.
    """
    from safetensors.torch import load_file

    _refuse_adapter(repo_id, "stream_hf_safetensors_into")
    # state_dict (not named_parameters + named_buffers) so "missing" means exactly what
    # load_state_dict(strict=False) means: NON-PERSISTENT buffers are excluded, since a
    # checkpoint is never expected to carry them (the RoPE inverse frequencies, the
    # SmoothQuant scales, the RangeObservers' running min/max). keep_vars leaves the
    # entries as the live tensors, so copy_ writes through to the model.
    slots = dict(model.state_dict(keep_vars=True))
    seen: set[str] = set()
    unexpected: list[str] = []

    for shard in shard_files(repo_id):
        shard_path = repo_file(repo_id, shard)
        # device="cpu": the destination copy_ moves it wherever the model lives, and
        # staging the shard on an accelerator would defeat the point of streaming.
        shard_tensors = load_file(shard_path, device="cpu")
        for name, tensor in shard_tensors.items():
            target = slots.get(name)
            if target is None:
                unexpected.append(name)
                continue
            if tuple(target.shape) != tuple(tensor.shape):
                raise RuntimeError(
                    f"{name}: checkpoint shape {tuple(tensor.shape)} != model shape "
                    f"{tuple(target.shape)}"
                )
            target.copy_(tensor.to(dtype))
            seen.add(name)
        del shard_tensors  # free the shard before the next one is read

    missing = [name for name in slots if name not in seen]
    return missing, unexpected


# --- memory-mapped loading -------------------------------------------------------

_ST_DTYPES = {
    "F64": "float64",
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
    "I64": "int64",
    "I32": "int32",
    "I16": "int16",
    "I8": "int8",
    "U8": "uint8",
    "BOOL": "bool",
}

#: Every mapping this process has made, so they outlive the tensors that view them --
#: nothing else holds a reference, and unmapping under a live tensor is a segfault.
#: Mappings are private (copy-on-write): they cost address space, and memory only for
#: the pages something writes to.
_MAPPED: list[tuple] = []


def release_mappings() -> None:
    """Drop every mapping this module holds.

    Only safe when no tensor from a previous load is still alive -- unmapping under one
    segfaults. Worth calling only in a process that loads several checkpoints AND writes
    to them (a quantization sweep): each load's copy-on-write pages stay charged to the
    process until its mapping goes.
    """
    for _, mm, _, _ in _MAPPED:
        mm.close()
    _MAPPED.clear()


def _map_shard(path: str):
    """mmap one safetensors shard -> (mmap, header dict, offset of the data block).

    MAP_PRIVATE with PROT_WRITE: the pages stay shared with the page cache until
    something writes to them, at which point only the written pages are copied. That is
    what lets a 54 GB checkpoint be "loaded" for the cost of address space, and lets the
    quantizer then write its result back over the weight it read.

    Deliberately NOT cached per path. A private mapping is stateful once written to, so
    reusing one would hand a second load the first load's in-place quantization -- which
    for a rotated format means rotating an already-rotated weight, and the model comes
    out as noise rather than as an error.
    """
    import mmap
    import struct

    f = open(path, "rb")  # noqa: SIM115 -- lives as long as the mapping
    mm = mmap.mmap(f.fileno(), 0, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    (header_len,) = struct.unpack("<Q", mm[:8])
    header = json.loads(bytes(mm[8 : 8 + header_len]))
    header.pop("__metadata__", None)
    entry = (f, mm, header, 8 + header_len)
    _MAPPED.append(entry)
    return entry


def iter_hf_safetensors(
    repo_id: str, *, key_filter: Callable[[str], bool] | None = None
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield (name, tensor) for a checkpoint's tensors as ZERO-COPY views of the files.

    Nothing is read into anonymous memory: each tensor is a view into a private mapping
    of its shard, so the whole checkpoint costs page cache the kernel is free to evict.
    That is the difference between loading a 27B bf16 model on a 62 GB host and being
    OOM-killed by ``load_hf_safetensors``, which materialises the entire state dict
    before ``load_state_dict`` then copies it into a second full-size allocation.

    Pair it with ``load_state_dict(..., assign=True)``, which rebinds the parameters to
    these views instead of copying into the ones the constructor allocated -- see
    ``materialize_derived_buffers`` for the buffers that leaves behind.
    """
    _refuse_adapter(repo_id, "iter_hf_safetensors")
    index_path = repo_file(repo_id, "model.safetensors.index.json", optional=True)
    if index_path is not None:
        with open(index_path) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    else:
        shards = ["model.safetensors"]

    for shard in shards:
        _, mm, header, base = _map_shard(repo_file(repo_id, shard))
        view = memoryview(mm)
        for name, info in header.items():
            if key_filter is not None and not key_filter(name):
                continue
            lo, hi = info["data_offsets"]
            dtype = getattr(torch, _ST_DTYPES[info["dtype"]])
            flat = torch.frombuffer(view[base + lo : base + hi], dtype=dtype)
            yield name, flat.reshape(info["shape"])


def load_hf_safetensors_mmap(
    repo_id: str, *, key_filter: Callable[[str], bool] | None = None
) -> dict[str, torch.Tensor]:
    """``iter_hf_safetensors`` collected into a state dict. See it for the memory story."""
    return dict(iter_hf_safetensors(repo_id, key_filter=key_filter))


#: Buffers a constructor fills with a constant, so a meta-built model can recover them
#: from the name alone. Anything not listed must derive its own (reset_derived_buffers).
_DERIVED_ONES = frozenset({"smooth_scale", "q_smooth_scale", "k_smooth_scale"})
_DERIVED_ZEROS = frozenset(
    {
        "min_val",
        "max_val",
        "num_batches",
        "channel_abs_max",
        "channel_min",
        "channel_max",
        "hist",
        "hist_lo",
        "hist_hi",
    }
)


def materialize_derived_buffers(model: torch.nn.Module) -> None:
    """Fill in the buffers a meta-device construction left behind after load_state_dict.

    A checkpoint carries parameters, not the buffers a constructor DERIVES -- the rope
    inv_freq table, the smoothing factors, the observers' running statistics. Built on
    meta and loaded with ``assign=True``, those are still meta tensors. A module that
    derives a buffer from anything other than a constant exposes
    ``reset_derived_buffers``; the rest are constants recovered from the buffer's name.

    Anything matching neither RAISES. A silently uninitialised rope table produces
    fluent nonsense rather than an error, which is not a failure mode worth risking to
    save a branch here.
    """
    for path, module in model.named_modules():
        if any(b.is_meta for b in module.buffers(recurse=False)):
            reset = getattr(module, "reset_derived_buffers", None)
            if reset is not None:
                reset()
        for name, buf in list(module.named_buffers(recurse=False)):
            if not buf.is_meta:
                continue
            if name in _DERIVED_ONES:
                fill = torch.ones
            elif name in _DERIVED_ZEROS or name.startswith("decode_"):
                fill = torch.zeros
            else:
                raise RuntimeError(
                    f"{path}.{name} was left on the meta device and has no known "
                    f"initialiser; give its module a reset_derived_buffers()"
                )
            # Assign into _buffers directly: register_buffer would need the persistence
            # flag restated, and it is already recorded on the module.
            module._buffers[name] = fill(buf.shape, dtype=buf.dtype)


def _fp8_scale(
    weight: torch.Tensor, scale: torch.Tensor, name: str, block_size=None
) -> torch.Tensor:
    """``scale`` broadcast to ``weight``'s shape: per tensor, per row, or per block tile.

    ``weight_block_size: null`` (what every Ministral 3 FP8 release ships) means ONE scale
    for the tensor. A 1-D scale is one per output row. A block-quantized checkpoint stores
    ``ceil(rows/block_m) x ceil(cols/block_n)`` scales, the last tile cropped, so the block
    size has to come from ``quantization_config``: the grid alone does not say it.
    """
    scale = scale.to(torch.float32)
    if scale.numel() == 1:
        return scale.reshape(())
    rows, cols = weight.shape[-2:]
    if scale.ndim == 1 or (scale.ndim == 2 and scale.shape[-1] == 1 and block_size is None):
        if scale.numel() != rows:
            raise ValueError(f"{name}: {scale.numel()} row scales for a {rows}-row weight")
        return scale.reshape(rows, 1)
    if block_size is None:
        raise ValueError(
            f"{name}: a {tuple(scale.shape)} block scale grid, but the checkpoint's "
            "quantization_config names no weight_block_size to stretch it by"
        )
    block_m, block_n = (int(b) for b in block_size)
    grid = scale.reshape(scale.shape[-2:])
    want = (-(-rows // block_m), -(-cols // block_n))
    if tuple(grid.shape) != want:
        raise ValueError(
            f"{name}: a {tuple(grid.shape)} scale grid for a {rows}x{cols} weight in "
            f"{block_m}x{block_n} blocks, which needs {want}"
        )
    return grid.repeat_interleave(block_m, 0)[:rows].repeat_interleave(block_n, 1)[:, :cols]


def dequantize_fp8(
    state: dict[str, torch.Tensor],
    *,
    dtype: torch.dtype = torch.bfloat16,
    block_size: tuple[int, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Replace a state dict's fp8 weights with their dequantized values, in place.

    HuggingFace's FP8 checkpoints (``quantization_config.quant_method == "fp8"``, which is
    what Mistral's own ``-Instruct-2512`` releases ship) store a linear's weight as
    float8_e4m3 beside a ``weight_scale_inv`` MULTIPLIER (one per tensor when
    ``weight_block_size`` is null, one per (block_m, block_n) tile otherwise) and, under
    ``activation_scheme: "static"``, an ``activation_scale`` for the input. This is
    ``FineGrainedFP8Config(dequantize=True)``, the route those model cards give for running
    them in bf16: ``w = fp8 * weight_scale_inv``. The scales are consumed, so what comes back
    is an ordinary float state dict that loads into a float reference module.

    The activation scales are dropped with them: they describe an fp8 runtime this port does
    not have, and its own W8A8 activation scales come from calibration.

    Tensor by tensor, popping each source as it goes, so the peak is the checkpoint plus one
    widened weight rather than two whole models. ``dtype`` defaults to bfloat16, what the
    cards dequantize to, and what ``load_hf_safetensors(dtype=None)`` already stages a bf16
    checkpoint in; fp8_e4m3 carries four significant bits, so a wider staging dtype would
    only cost memory (the copy into an fp32 parameter widens it exactly either way).
    ``block_size`` is ``quantization_config.weight_block_size``, needed for a block grid.
    """
    if not FP8_DTYPES:
        return state
    quantized = [name for name, tensor in state.items() if tensor.dtype in FP8_DTYPES]
    for name in quantized:
        scale_key = next(
            (key for key in (f"{name}_scale_inv", f"{name}_scale") if key in state), None
        )
        if scale_key is None:
            raise KeyError(
                f"{name} is fp8 but the checkpoint carries no {name}_scale_inv to dequantize "
                "it with; this is not a HuggingFace fp8 checkpoint"
            )
        weight = state.pop(name).to(torch.float32)
        weight *= _fp8_scale(weight, state.pop(scale_key), name, block_size)
        state[name] = weight.to(dtype)
        prefix = name.rsplit(".", 1)[0]
        for companion in (f"{prefix}.activation_scale", f"{prefix}.input_scale"):
            state.pop(companion, None)
    if quantized:
        logger.info("dequantized %d fp8 tensors to %s", len(quantized), dtype)
    return state
