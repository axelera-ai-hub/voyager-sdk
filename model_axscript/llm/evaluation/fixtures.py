#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Sub-layer accuracy fixtures: real weights, real activations, real statistics.

A fixture pins everything a quantization experiment needs for ONE site of ONE layer of ONE
model, so that a scheme can be scored without a model load and two schemes can be compared
without wondering whether they saw the same data. It exists because the alternative --
capturing what each experiment happens to need -- produces results that cannot be compared,
and several of the answers it produces are wrong in ways that look like findings.

SITES
=====
A site is a point in a decoder layer where a quantization decision is made, together with
the tensors flowing into it and the weights (if any) it multiplies them by. Two kinds:

* **Projection sites** -- ``mlp_in``, ``mlp_out``, ``qkv``, ``attn_out``, ``linattn_in``,
  ``linattn_out``. One activation, flattened to ``(tokens, K)``, and the weight matrices
  that share it. Grouped by SHARED INPUT rather than by matrix, because that is what a
  quantized activation is shared across: gate/up see one quantization, and so do the four
  linear-attention input projections.
* **Operator sites** -- ``sdpa``. Several activations, no weights, and a shape that must
  survive capture: attention is causal, so flattening ``(window, seq)`` into tokens
  destroys the thing under test. These keep ``(windows, heads, seq, head_dim)``.

Sites live in a registry and the spec names them, so what a site MEANS is versioned with
the code while what was captured is versioned with the file.

NOT EVERY SITE EXISTS AT EVERY LAYER. Qwen3.5 alternates linear attention with full
attention every ``full_attention_interval`` layers, so ``qkv``/``sdpa`` exist only at
layers 3, 7, 11, ... and ``linattn_*`` only at the others. The captured layer types are
recorded in the file and ``Fixture.sites(layer)`` reports what is actually there; asking
for a site a layer does not have raises rather than returning an empty array.

WHAT IS STORED, AND WHY EACH
============================
* **Raw activations.** Every statistic a scheme could want is then a function of what is
  here, so a new one costs a numpy call rather than a model load: the SmoothQuant max/RMS
  question, a percentile, a per-block maximum, and the Hessian GPTQ needs are all derived.
  fp16, which is lossless against a bf16 forward.
* **A calibration / evaluation split the format enforces.** Statistics come from ``calib``
  windows and are scored on ``eval`` windows, and the two never overlap. Fitting a scale on
  the tokens it is then scored on flatters every calibrated scheme and makes a dynamic one
  look worse than it is.
* **Moments alongside, as a cache.** ``abs_max`` and ``sq_mean`` are derivable from the
  activations and are stored only because everything reads them. Which one a scale is built
  from CHANGES THE ANSWER -- SmoothQuant on the max makes a Qwen3.5-2B MLP worse at most
  layers, and the same formula on an RMS makes it 9-37% better -- so both are here and
  neither is blessed. ``mlp_out``'s moments came off the bf16 forward while its activations
  are rederived in fp64, so the two disagree by ~0.1%: bf16's own precision, two orders
  below any effect measured here, but derive from ``calib_x`` if it matters.
* **Provenance.** Model revision, corpus, seed, token counts, forward dtype, and whether
  windows were drawn randomly. Consecutive windows cost 2-4x in effective sample size
  against random ones, which is invisible unless it is recorded.

WHAT IS NOT STORED
==================
Weights come from the checkpoint at load time rather than being copied in. Reference
outputs are recomputed, so a fixture measures distance from FP32 and never agreement with
whatever the implementation did last time. Derivable activations are derived: ``mlp_out``'s
input is ``silu(x @ Wg.T) * (x @ Wu.T)``, and ``sdpa``'s K and V arrive replicated by
``repeat_kv``, so only the unique KV heads are kept and re-expanded on read (2x on the
largest site).

Everything is regenerable from the spec, so the spec is the artefact worth version
controlling and the ``.npz`` is a cache. A 32k-token capture is ~25s on a GPU.

STORING X RATHER THAN X^T X
===========================
A Hessian is the smaller of the two whenever ``K < M/2``, and GPTQ wants ``M ~ 16K``, so in
any regime where GPTQ is well conditioned ``X^T X`` is ~8x more compact than the activations
behind it. It is still not what is stored, for two reasons: it answers one question where
``X`` answers all of them, and its size is set by ``K`` rather than by the token count, so
it is the representation that explodes on exactly the tensors that hurt (12.5 GB for five
27B ``down_proj`` sites, against 8 GB of activations).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

DEFAULT_CACHE = Path.home() / ".cache" / "axq-fixtures"

#: Folded into the cache key. Bump whenever what lands in the .npz changes, or a stale file
#: captured under the old layout is silently returned for an unchanged spec.
FORMAT = 3


@dataclasses.dataclass(frozen=True)
class Site:
    """Where to hook, what to keep, and what it multiplies.

    ``module`` and ``weights`` are dotted paths within a decoder layer. ``keep`` names the
    axes of the STORED tensor that moments preserve; everything else is reduced over.
    """

    module: str
    weights: tuple[str, ...] = ()
    layer_type: str | None = None
    flatten: bool = True
    keep: tuple[int, ...] = (1,)
    #: ``(pre_hook_inputs, decoder_layer) -> {name: tensor}``. Default keeps input 0 as "x".
    capture: Callable | None = None
    #: ``(get, weights) -> {name: array}``, where ``get(site, name)`` reads another site of
    #: the same split and layer. A derived site stores nothing.
    derive: Callable | None = None


def _capture_sdpa(inp, layer) -> dict:
    """q, k, v as they reach the attention kernel -- post QK-norm, post RoPE, post GQA
    expansion. K and V arrive with head h replicated from kv head ``h // g``, so only the
    unique heads are kept; ``Fixture.tensor`` re-expands from the stored head counts."""
    g = layer.self_attn.num_kv_groups
    return {"q": inp[0], "k": inp[1][:, ::g], "v": inp[2][:, ::g]}


def _derive_mlp_out(get, w) -> dict:
    x = get("mlp_in", "x")
    g = x @ w["gate_proj"].T
    xp = torch if isinstance(g, torch.Tensor) else np
    return {"x": g / (1.0 + xp.exp(-g)) * (x @ w["up_proj"].T)}


#: Name -> site. The spec stores names, so a site's MEANING is versioned with the code and
#: what was captured is versioned with the file.
SITES: dict[str, Site] = {
    "mlp_in": Site("mlp.gate_proj", weights=("mlp.gate_proj", "mlp.up_proj")),
    "mlp_out": Site("mlp.down_proj", weights=("mlp.down_proj",), derive=_derive_mlp_out),
    "qkv": Site(
        "self_attn.q_proj",
        layer_type="full_attention",
        weights=("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ),
    "attn_out": Site(
        "self_attn.o_proj",
        layer_type="full_attention",
        weights=("self_attn.o_proj",),
    ),
    "sdpa": Site(
        "self_attn.sdpa",
        layer_type="full_attention",
        flatten=False,
        keep=(1, 3),
        capture=_capture_sdpa,
    ),
    "linattn_in": Site(
        "linear_attn.in_proj_qkv",
        layer_type="linear_attention",
        weights=(
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.in_proj_b",
            "linear_attn.in_proj_a",
        ),
    ),
    "linattn_out": Site(
        "linear_attn.out_proj",
        layer_type="linear_attention",
        weights=("linear_attn.out_proj",),
    ),
}

MLP_SITES = ("mlp_in", "mlp_out")


@dataclasses.dataclass(frozen=True)
class Arch:
    """The three things a fixture needs from a model family it does not otherwise know."""

    load: Callable[[str, torch.dtype], torch.nn.Module]
    layers: Callable[[torch.nn.Module], list]
    layer_type: Callable[[torch.nn.Module, int], str]
    #: Checkpoint-key prefixes for a decoder layer, tried in order. Reading three matrices
    #: out of the safetensors beats building the model to hold them: 11.6s -> ~0.1s, which
    #: is most of the fixed cost of any small sweep. A VLM-wrapped config nests the text
    #: model, and Qwen3.5 also ships an ``mtp.`` head whose keys would otherwise match.
    layer_key_prefixes: tuple[str, ...] = ("model.language_model.layers", "model.layers")


def _qwen3_5(repo_id: str, dtype: torch.dtype):
    from ..models.qwen3_5.qwen3_5 import Qwen3_5ForCausalLM

    return Qwen3_5ForCausalLM.from_pretrained(repo_id, dtype=dtype).eval()


ARCHS: dict[str, Arch] = {
    "Qwen3.5": Arch(_qwen3_5, lambda m: m.model.layers, lambda m, i: m.model.layers[i].layer_type),
}


@dataclasses.dataclass(frozen=True)
class FixtureSpec:
    """What to capture. Hashes to the cache key, so any change makes a new fixture."""

    repo_id: str = "Qwen/Qwen3.5-2B"
    revision: str = "main"
    layers: tuple[int, ...] = (0, 6, 12, 18, 23)
    sites: tuple[str, ...] = MLP_SITES
    corpus: str = "wikitext"
    seed: int = 0
    window: int = 512
    calib_windows: int = 64
    eval_windows: int = 16
    dtype: str = "bf16"
    batch: int = 8

    def __post_init__(self) -> None:
        if unknown := set(self.sites) - set(SITES):
            raise ValueError(f"unknown sites {sorted(unknown)}; have {sorted(SITES)}")

    @property
    def arch(self) -> Arch:
        for name, arch in ARCHS.items():
            if name in self.repo_id:
                return arch
        raise ValueError(f"no Arch matches {self.repo_id!r}; have {sorted(ARCHS)}")

    @property
    def key(self) -> str:
        raw = json.dumps({**dataclasses.asdict(self), "format": FORMAT}, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @property
    def filename(self) -> str:
        return f"{self.repo_id.replace('/', '_')}-{self.key}.npz"


class Fixture:
    """A captured fixture. Weights are read from the checkpoint, not from the file."""

    def __init__(self, path: Path) -> None:
        self._d = np.load(path)
        self.spec = FixtureSpec(**json.loads(str(self._d["manifest"])))
        self.layer_types = {int(k): v for k, v in json.loads(str(self._d["layer_types"])).items()}
        self.path = path
        self._model = None
        self._hessians: dict[tuple[int, str], np.ndarray] = {}
        self._stats: dict[tuple, np.ndarray] = {}

    @property
    def layers(self) -> list[int]:
        return list(self.spec.layers)

    def sites(self, layer: int) -> list[str]:
        """Which of the spec's sites this layer actually has. A hybrid model does not have
        the same sites at every layer, and a silently empty capture reads as a finding."""
        kind = self.layer_types[layer]
        return [n for n in self.spec.sites if SITES[n].layer_type in (None, kind)]

    def tensor(
        self,
        split: str,
        layer: int,
        site: str,
        name: str = "x",
        weights: dict | None = None,
        *,
        device=None,
    ):
        """One captured (or derived) activation. ``split`` is calib or eval.

        float64 numpy by default. Pass ``device`` for float32 torch instead: deriving a
        site's activations is the most expensive thing this class does -- ``mlp_out``'s is
        two 32768x6144 matmuls -- and the host float64 path costs ~20x the GPU float32 one
        for four orders more precision than any consumer of it needs. ``weights`` must then
        be torch tensors on the same device."""
        if site not in self.sites(layer):
            raise KeyError(
                f"layer {layer} is {self.layer_types[layer]}, so it has no "
                f"{site!r}; it has {self.sites(layer)}"
            )
        spec = SITES[site]
        if spec.derive is not None:
            w = weights if weights is not None else self.weights(layer)
            get = lambda s, n: self.tensor(split, layer, s, n, w, device=device)
            return spec.derive(get, w)[name]
        t = self._d[f"{split}.{site}.{layer}.{name}"]
        g = self._kv_groups(split, layer, site, name)
        if device is None:
            return np.repeat(t.astype(np.float64), g, axis=1)
        t = torch.from_numpy(t).to(device=device, dtype=torch.float32)
        return t.repeat_interleave(g, dim=1) if g > 1 else t

    def _kv_groups(self, split: str, layer: int, site: str, name: str) -> int:
        """How many query heads share each stored K/V head. 1 for everything else, so
        callers never see the deduplication and moments keep the same shape as the
        activations they summarise."""
        if site != "sdpa" or name not in ("k", "v"):
            return 1
        q, kv = (self._d[f"{split}.sdpa.{layer}.{n}"].shape[1] for n in ("q", name))
        return q // kv

    def calib_x(self, layer: int, site: str, weights: dict | None = None) -> np.ndarray:
        """Activations the statistics were built from. Disjoint from ``eval_x``."""
        return self.tensor("calib", layer, site, weights=weights)

    def eval_x(self, layer: int, site: str, weights: dict | None = None) -> np.ndarray:
        """Held-out activations, disjoint from everything in ``calib``."""
        return self.tensor("eval", layer, site, weights=weights)

    def calib(self, layer: int, site: str, name: str = "x") -> dict:
        """Moments over the CALIBRATION windows, reduced over every axis the site does not
        keep. Raw: build whatever scale you want, and record which one you used."""
        k = f"calib.{site}.{layer}.{name}"
        g = self._kv_groups("calib", layer, site, name)
        return {
            "abs_max": np.repeat(self._d[f"{k}.abs_max"], g, 0).astype(np.float64),
            "sq_mean": np.repeat(self._d[f"{k}.sq_mean"], g, 0).astype(np.float64),
            "n_tokens": int(self._d["calib.n_tokens"]),
        }

    def rms(self, layer: int, site: str, name: str = "x") -> np.ndarray:
        return np.sqrt(self.calib(layer, site, name)["sq_mean"])

    def hessian(self, layer: int, site: str, weights: dict | None = None) -> np.ndarray:
        """``X^T X`` over the calibration windows, in the UNROTATED basis as the activations
        arrive.

        A consumer that quantizes rotated weights must rotate it to match: passing this
        straight to GPTQ optimises a quantity in neither basis, which does not fail loudly
        -- it inverts the result."""
        if not SITES[site].weights:
            raise ValueError(f"{site!r} has no weights, so X^T X is not a GPTQ Hessian")
        key = (layer, site)
        if key not in self._hessians:
            # Two entries: a sweep works one layer at a time and asks for this once per
            # VARIANT -- 78 times per layer for axmlp -- for a value that depends on
            # neither the tier nor the scheme.
            if len(self._hessians) >= 2:
                self._hessians.clear()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            w = weights if weights is not None else self.weights(layer)
            wt = {k: torch.from_numpy(v).to(device=dev, dtype=torch.float32) for k, v in w.items()}
            x = self.tensor("calib", layer, site, weights=wt, device=dev)
            self._hessians[key] = (x.T @ x).double().cpu().numpy()
        return self._hessians[key]

    def channel_stat(
        self, layer: int, site: str, kind: str, weights: dict | None = None, name: str = "x"
    ) -> np.ndarray:
        """Per-input-channel activation statistic.

        ``abs_max`` and ``rms`` come from the stored moments. Everything else is computed
        from the raw activations and cached, which is the reason they are stored at all:
        ``lp<p>`` is ``mean(|x|^p)^(1/p)`` -- p=2 IS the rms and p->inf IS the max, so p
        interpolates between the two -- and ``p<q>`` is the q'th percentile of ``|x|``.

        Both families exist because the max is the functionally relevant quantity (the
        per-row int8 scale is a row max) but is a high-variance estimator over 32k tokens,
        where the rms is a well-estimated mean. These target the max robustly."""
        if kind in ("abs_max", "max"):
            return self.calib(layer, site, name)["abs_max"]
        if kind == "rms":
            return self.rms(layer, site, name)
        key = (layer, site, name, kind)
        if key not in self._stats:
            # Room for every kind at both of a layer's sites at once; below that the
            # cache thrashes and each miss re-derives the activations.
            if len(self._stats) >= 32:
                self._stats.clear()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            w = weights if weights is not None else self.weights(layer)
            wt = {k: torch.from_numpy(v).to(device=dev, dtype=torch.float32) for k, v in w.items()}
            x = self.tensor("calib", layer, site, name, weights=wt, device=dev).abs()
            if kind.startswith("lp"):
                p = float(kind[2:])
                out = x.pow(p).mean(0).pow(1.0 / p)
            elif kind.startswith("p"):
                q = float(kind[1:].replace("_", "."))
                # kthvalue rather than quantile: exact, and quantile refuses >2^24 elements
                k = max(1, min(x.shape[0], round(q / 100.0 * x.shape[0])))
                out = x.kthvalue(k, dim=0).values
            else:
                raise ValueError(f"unknown statistic {kind!r}")
            self._stats[key] = out.double().cpu().numpy()
        return self._stats[key]

    def weights(self, layer: int, model=None) -> dict:
        """Every weight the layer's available sites multiply, keyed by module name.

        Read straight from the checkpoint unless a built ``model`` is handed in. The two
        agree exactly -- the checkpoint's bf16 upcasts losslessly, which is all
        ``from_pretrained(dtype=float32)`` does -- and one of them costs 11.6s."""
        paths = [p for site in self.sites(layer) for p in SITES[site].weights]
        if model is None:
            return {
                p.split(".")[-1]: _checkpoint_tensor(self.spec, layer, p)
                .float()
                .numpy()
                .astype(np.float64)
                for p in paths
            }
        mod = self.spec.arch.layers(model)[layer]
        return {
            p.split(".")[-1]: mod.get_submodule(p)
            .weight.detach()
            .float()
            .numpy()
            .astype(np.float64)
            for p in paths
        }


_SHARDS: dict = {}


def _checkpoint_tensor(spec: FixtureSpec, layer: int, path: str) -> torch.Tensor:
    """One weight, memory-mapped out of the checkpoint. Handles are cached per file."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    index = _SHARDS.get(("index", spec.repo_id))
    if index is None:
        try:
            with open(
                hf_hub_download(
                    spec.repo_id, "model.safetensors.index.json", revision=spec.revision
                )
            ) as f:
                index = json.load(f)["weight_map"]
        except Exception:  # noqa: BLE001 -- a single-file checkpoint has no index at all,
            index = {}  # and hf_hub_download's not-found error type moves between versions
        _SHARDS[("index", spec.repo_id)] = index

    for prefix in spec.arch.layer_key_prefixes:
        key = f"{prefix}.{layer}.{path}.weight"
        shard = index.get(key, "model.safetensors" if not index else None)
        if shard is None:
            continue
        entry = _SHARDS.get((spec.repo_id, shard))
        if entry is None:
            handle = safe_open(
                hf_hub_download(spec.repo_id, shard, revision=spec.revision), framework="pt"
            )
            entry = (handle, set(handle.keys()))
            _SHARDS[(spec.repo_id, shard)] = entry
        handle, keys = entry
        if key in keys:
            return handle.get_tensor(key)
    raise KeyError(
        f"no checkpoint key for layer {layer} {path!r} under any of "
        f"{spec.arch.layer_key_prefixes}"
    )


def _load(spec: FixtureSpec, to_device: bool = True):
    model = spec.arch.load(spec.repo_id, torch.float32)
    if not to_device:
        return model
    dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[spec.dtype]
    return model.to("cuda" if torch.cuda.is_available() else "cpu").to(dt)


def _windows(spec: FixtureSpec, tokenizer) -> torch.Tensor:
    """Randomly placed windows. Consecutive windows share most of their content and cost
    2-4x in effective sample size, which no amount of extra tokens recovers."""
    import datasets

    raw = datasets.load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ids = tokenizer("\n\n".join(raw["text"]), return_tensors="pt").input_ids[0]
    n = spec.calib_windows + spec.eval_windows
    rng = np.random.default_rng(spec.seed)
    starts = rng.choice(int(ids.numel()) - spec.window - 1, size=n, replace=False)
    return torch.stack([ids[s : s + spec.window] for s in starts])


def capture(spec: FixtureSpec, cache: Path | None = None, force: bool = False) -> Path:
    """Run the model and write the fixture. Returns the path; a cache hit does nothing."""
    cache = Path(cache or DEFAULT_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / spec.filename
    if path.exists() and not force:
        return path

    from transformers import AutoTokenizer

    torch.set_grad_enabled(False)
    model = _load(spec)
    dev = next(model.parameters()).device
    layer_types = {i: spec.arch.layer_type(model, i) for i in spec.layers}
    wins = _windows(spec, AutoTokenizer.from_pretrained(spec.repo_id))
    calib, evalw = wins[: spec.calib_windows], wins[spec.calib_windows :]

    acc: dict = {}

    def observe(key: str, site: Site, inp, layer, stats: bool):
        got = site.capture(inp, layer) if site.capture else {"x": inp[0]}
        for name, t in got.items():
            t = t.detach().float()
            if site.flatten:
                t = t.reshape(-1, t.shape[-1])
            s = acc.setdefault(f"{key}.{name}", {})
            if stats:
                keep = {a % t.ndim for a in site.keep}
                red = tuple(a for a in range(t.ndim) if a not in keep)
                s["abs_max"] = (
                    torch.maximum(s["abs_max"], t.abs().amax(red))
                    if "abs_max" in s
                    else t.abs().amax(red)
                )
                s["sq_sum"] = s.get("sq_sum", 0) + (t * t).sum(red)
                s["n"] = s.get("n", 0) + int(np.prod([t.shape[a] for a in red]))
            if site.derive is None:
                s.setdefault("x", []).append(t.half().cpu())

    def sweep(windows, prefix: str, stats: bool):
        hooks = []
        for i in spec.layers:
            layer = spec.arch.layers(model)[i]
            for name in spec.sites:
                site = SITES[name]
                if site.layer_type not in (None, layer_types[i]):
                    continue
                if site.derive is not None and not stats:
                    continue
                hooks.append(
                    layer.get_submodule(site.module).register_forward_pre_hook(
                        lambda _m, inp, s=site, k=f"{prefix}.{name}.{i}", ly=layer: observe(
                            k, s, inp, ly, stats
                        )
                    )
                )
        for b in range(0, len(windows), spec.batch):
            w = windows[b : b + spec.batch].to(dev)
            model(w, torch.arange(w.shape[1], device=dev)[None, :].expand(w.shape[0], -1))
        for h in hooks:
            h.remove()

    sweep(calib, "calib", stats=True)
    sweep(evalw, "eval", stats=False)

    blob = {
        "manifest": json.dumps(dataclasses.asdict(spec)),
        "layer_types": json.dumps({str(k): v for k, v in layer_types.items()}),
        "calib.n_tokens": np.array(spec.calib_windows * spec.window),
        "eval.n_tokens": np.array(spec.eval_windows * spec.window),
    }
    for key, s in acc.items():
        if "x" in s:
            blob[key] = torch.cat(s["x"]).numpy()
        if "n" in s:
            blob[f"{key}.abs_max"] = s["abs_max"].cpu().numpy().astype(np.float32)
            blob[f"{key}.sq_mean"] = (s["sq_sum"] / s["n"]).cpu().numpy().astype(np.float32)
    np.savez(path, **blob)
    return path


def load(spec: FixtureSpec, cache: Path | None = None) -> Fixture:
    """Load, capturing first if the cache is cold."""
    return Fixture(capture(spec, cache))
