#
# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
#
"""Accuracy evaluation for quantized LLM ops, swept over models, layers and features.

The model-level analogue of this is ``suite.py``: a registry of metrics, run against an
implementation, gated on committed goldens. This is the same shape one level down, where
the unit under test is an OP -- ``axmlp`` first -- and the question is how much accuracy a
quantization scheme costs it on real weights and real activations.

    python -m model_axscript.llm.evaluation.op_suite --op axmlp --policy
    python -m model_axscript.llm.evaluation.op_suite --op axmlp --sweep smooth gptq

WHAT AN OP DECLARES
===================
An ``Op`` names the ``sublayer`` target it is scored on, the FEATURES that can be toggled,
and how a set of feature values becomes a scheme. Features are the sweep axis and the
baseline key, so adding one -- a new tier, a new SmoothQuant statistic, a different GPTQ
damping -- is a line in the registry rather than a new script. Adding an OP is an entry in
``OPS`` plus, if it composes more than one site, a ``sublayer.Block``.

WHAT A MODEL DECLARES
=====================
A ``ModelUnderTest`` is a name and a ``FixtureSpec``. The spec pins repo, revision, corpus,
seed and window counts, so a baseline belongs to a body of data and not merely to a model;
its hash is recorded alongside every baseline. Adding a model is an entry in ``MODELS`` and
an ``Arch`` in ``fixtures``.

WHY THE BASELINES ARE ERRORS AND NOT PASS/FAIL
==============================================
The gate is a relative tolerance on a measured error, because the interesting regressions
here are quantitative: a scheme that gets 15% worse still runs, still produces plausible
text, and shows up nowhere except a number like this one. The fixture is seeded, so a rerun
against the same spec is reproducible to fp32 noise and the tolerance can be tight; a spec
change moves the recorded hash, which is the signal to regenerate rather than to argue with
the diff.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import itertools
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from . import sdpa, sublayer
from .fixtures import MLP_SITES, FixtureSpec, load
from .gptq import GPTQConfig

BASELINE_DIR = Path(__file__).parents[1] / "tests" / "goldens" / "op_accuracy"
DEFAULT_TOLERANCE = 0.02


@dataclasses.dataclass(frozen=True)
class Feature:
    """One togglable axis of an op's scheme: the sweep enumerates it, the key records it."""

    name: str
    values: tuple
    default: object
    help: str = ""
    #: When given, the feature is INERT unless this holds of the other values -- a
    #: SmoothQuant alpha means nothing with smoothing off. Inert features collapse to
    #: their default so the sweep does not emit the same measurement several times under
    #: different names.
    applies_when: Callable[[dict], bool] | None = None

    def render(self, value) -> str:
        return {True: "on", False: "off"}.get(value, str(value))


@dataclasses.dataclass(frozen=True)
class Op:
    """An op under accuracy evaluation."""

    name: str
    #: A ``sublayer`` block name (composed, activations quantized) or a bare site name.
    target: str
    features: tuple[Feature, ...]
    #: feature values -> the scheme that implements them
    build: Callable[[dict], sublayer.Scheme]
    description: str = ""
    #: The configuration intended to ship, as explicit variants. A sweep answers "what
    #: could we do"; this answers "what do we do", and is what a regression run should
    #: gate on -- the default variant is a reference point, not a shipping choice.
    policy: Callable[[Op], list[dict]] | None = None
    #: Fixture geometry. This belongs to the OP, not the model: an MLP wants short windows
    #: over every layer, attention wants long ones over the full-attention layers only, and
    #: both want the SAME layer indices across models or a per-layer comparison is
    #: meaningless. ``sites=()`` defaults to the MLP sites for backwards compatibility.
    sites: tuple[str, ...] = ()
    layers: tuple[int, ...] = ()
    fixture: dict = dataclasses.field(default_factory=dict)

    def spec(self, model: ModelUnderTest) -> FixtureSpec:
        return FixtureSpec(
            repo_id=model.repo_id,
            layers=self.layers or _MLP_LAYERS,
            sites=self.sites or MLP_SITES,
            **self.fixture,
        )

    @property
    def defaults(self) -> dict:
        return {f.name: f.default for f in self.features}

    def key(self, values: dict) -> str:
        return ",".join(f"{f.name}={f.render(values[f.name])}" for f in self.features)

    def variants(self, sweep: Sequence[str] = ()) -> list[dict]:
        """Every combination of the swept features, with the rest at their defaults.

        ``sweep=()`` is the default variant alone -- the one a regression run gates on
        when nothing else is asked for."""
        if unknown := set(sweep) - {f.name for f in self.features}:
            raise ValueError(
                f"{self.name} has no feature {sorted(unknown)}; "
                f"it has {[f.name for f in self.features]}"
            )
        axes = [f.values if f.name in sweep else (f.default,) for f in self.features]
        names = [f.name for f in self.features]
        seen, out = set(), []
        for combo in itertools.product(*axes):
            values = dict(zip(names, combo))
            for f in self.features:
                if f.applies_when is not None and not f.applies_when(values):
                    values[f.name] = f.default
            key = self.key(values)
            if key not in seen:
                seen.add(key)
                out.append(values)
        return out


@dataclasses.dataclass(frozen=True)
class ModelUnderTest:
    """A model. What is captured FROM it is the op's business -- see ``Op.spec``."""

    name: str
    repo_id: str


#: The AxQ weight-quantization axes, shared by every op whose scheme is "AxQ over the
#: weights of a projection".
_AXQ_FEATURES = (
    Feature("tier", (8, 6, 4), 8, "AxQ tier; the bit budget"),
    Feature("rotate", (True, False), True, "_H, the Hadamard rotation"),
    Feature(
        "smooth",
        ("off", "rms/rms", "rms/max", "max/max"),
        "off",
        "_S, as <activation stat>/<weight stat>",
    ),
    Feature(
        "alpha",
        (0.3, 0.5, 0.7, 0.8),
        0.5,
        "_S migration strength",
        applies_when=lambda v: v["smooth"] != "off",
    ),
    Feature("gptq", (False, True), False, "error-compensated integer choice"),
)


def _axmlp(values: dict) -> sublayer.Scheme:
    """tier / rotate / smooth / gptq -> the AxQ scheme that implements them.

    ``smooth`` is ``off`` or ``<activation stat>/<weight stat>``. Both statistics are
    separate axes from ``alpha`` because all three change the answer independently: rms/rms
    beats rms/max by ~5pp, the shipped max/max loses to plain rotation at most layers, and
    alpha's optimum moves with the statistic."""
    suffix = ("H" if values["rotate"] else "") + ("S" if values["smooth"] != "off" else "")
    fmt = f"AxQ{values['tier']}" + (f"_{suffix}" if suffix else "")
    stat, _, wstat = values["smooth"].partition("/")
    return sublayer.AxQ(
        fmt=fmt,
        alpha=values["alpha"],
        stat=stat or "rms",
        wstat=wstat or "rms",
        gptq=GPTQConfig() if values["gptq"] else None,
    )


def _axmlp_policy(op: Op) -> list[dict]:
    """Rotation always; GPTQ always; ``_S`` above AxQ4.

    Measured with GPTQ on and rotation on, mean over 5 layers, against the same
    configuration without ``_S`` -- and the tier cutoff is where the two models disagree,
    which is why it took a second one to place:

        tier   0.8B                    2B                     -> _S
        AxQ8   +38.8%  sep 5/5         +13.0%  sep 5/5           on
        AxQ6    +9.2%  sep 4/5          +2.0%  sep 0/5           on
        AxQ4    +1.9%  sep 0/5          -0.1%  sep 0/5           off

    AxQ6 reads as noise on 2B alone; on 0.8B it is a real 9%. It costs nothing to leave on
    -- the calibration dependency is already paid for by AxQ8 -- and 2B loses nothing, so
    the cutoff sits below it rather than above.

    ``_S`` and GPTQ both attack weight rounding error, so they compete; by AxQ4 the grid is
    coarse enough that GPTQ absorbs essentially all of the available gain and ``_S`` has
    nothing left to find. That part holds on both models.

    alpha 0.5 sits on the flat part of the curve (0.3 and 0.5 tie exactly at AxQ8, 0.7 and
    0.8 are worse), so it needs no per-model tuning.

    CAVEAT: ``rms/rms`` beats the published ``max/max`` by a wide margin and we have NO
    validated causal mechanism for why -- four candidate explanations were tested and
    falsified (see the memory note). It now replicates on two models, and our
    implementation reproduces the PUBLISHED benefit in the published regime (unrotated
    max/max at alpha 0.7: +38.7% on 0.8B, +36.7% on 2B), so this is not a broken
    SmoothQuant. Still MLP only, still one metric: a perplexity A/B remains the decider.
    """
    return [
        dict(
            op.defaults,
            tier=tier,
            rotate=True,
            gptq=True,
            alpha=0.5,
            smooth="off" if tier == 4 else "rms/rms",
        )
        for tier in (8, 6, 4)
    ]


def _axq_sdpa(values: dict) -> sublayer.Scheme:
    """The kernel's improvements -> the tiled scheme that models llm.axq_sdpa.

    These are NOT switchable in the op -- axq_sdpa has no toggles. They are switchable
    here so the suite can attribute the error rather than only total it: the whole point
    of a per-layer, per-model sweep is knowing WHICH part of the scheme a regression is in.
    """
    return sdpa.AxQKernel(
        quantized_denominator=values["qden"],
        per_tile_p_scale=values["ptps"],
        v_per_channel=values["vchan"],
        q_per_row=values["qrow"],
        k_per_token=values["ktok"],
        rotate_qk=values["rot"],
    )


def _axq_sdpa_policy(op: Op) -> list[dict]:
    """What ships. `rot` is OFF: rotation is exact and implemented host-side
    (modules.enable_qk_rotation), but it has to run AFTER RoPE and no device op does that
    yet, so scoring it as shipped would baseline a kernel nobody runs. Sweep it instead."""
    return [dict(op.defaults, rot=False)]


#: Qwen3.5 is hybrid -- attention exists only every full_attention_interval layers, and
#: both models put it at the SAME indices, so a per-layer comparison across them means
#: something (cf. _MLP_LAYERS).
_SDPA_LAYERS = (3, 11, 23)

OPS: dict[str, Op] = {
    "axq_sdpa": Op(
        name="axq_sdpa",
        target="sdpa",
        description="AxQ attention (llm.axq_sdpa): the online-softmax kernel, per context band",
        features=(
            #: INERT while restoration is on -- run() overrides den with the raw rowsum --
            #: and restoration ships unconditional, so without the guard every sweep of
            #: this axis emitted the same measurement twice under two names.
            Feature(
                "qden",
                (True, False),
                True,
                "sum l from the ROUNDED P",
                applies_when=lambda v: False,
            ),
            Feature("ptps", (True, False), True, "quantize P against the TILE max"),
            Feature("vchan", (True, False), True, "one V scale per head-dim channel"),
            Feature("qrow", (True, False), True, "per-ROW Q scale (shipped a0a7bf23f)"),
            Feature("ktok", (True, False), True, "per-TOKEN K scale"),
            Feature("rot", (True, False), False, "Hadamard-rotate Q/K along head_dim"),
        ),
        build=_axq_sdpa,
        policy=_axq_sdpa_policy,
        sites=("sdpa",),
        layers=_SDPA_LAYERS,
        #: Attention error is context-bound, so the window IS the measurement: 4096 to
        #: reach the bands that matter. Fewer/shorter windows than the MLP's because the
        #: score tensor is O(window^2) -- at 4096 that is 2 GB per window in fp32.
        fixture={"window": 4096, "calib_windows": 4, "eval_windows": 4, "batch": 2},
    ),
    "axmlp": Op(
        name="axmlp",
        target="mlp",
        description="SwiGLU MLP: gate/up and down, with int8 activations between them",
        features=_AXQ_FEATURES,
        build=_axmlp,
        policy=_axmlp_policy,
    ),
    "axqkv": Op(
        name="axqkv",
        target="qkv",
        description="Q/K/V projections: one activation, three weight matrices",
        #: Identical axes to axmlp -- both are "AxQ over the weights of a projection",
        #: and the two must not drift apart (the axq_mlp packer once used a flat absmax
        #: where axq.py used the clipping search, and nothing noticed until silicon).
        features=_AXQ_FEATURES,
        build=_axmlp,
        policy=_axmlp_policy,
        #: q/k/v exist only on the full-attention layers, and they read ONE activation --
        #: score_site concatenates their outputs, which is exactly what a fused qkv matmul
        #: would produce, so this baseline doubles as the fusion regression check.
        sites=("qkv",),
        layers=_SDPA_LAYERS,
    ),
}

#: Same layer indices across models so a per-layer comparison means something: evenly
#: spaced over 24, both ends included. Note layer 23 is atypical -- roughly half the error
#: of the others, and where every effect is largest -- so it pulls a mean noticeably.
_MLP_LAYERS = (0, 6, 12, 18, 23)

MODELS: dict[str, ModelUnderTest] = {
    "qwen3.5-0.8b": ModelUnderTest("qwen3.5-0.8b", "Qwen/Qwen3.5-0.8B"),
    "qwen3.5-2b": ModelUnderTest("qwen3.5-2b", "Qwen/Qwen3.5-2B"),
}


@dataclasses.dataclass(frozen=True)
class Result:
    model: str
    layer: int
    variant: str
    error: float
    lo: float
    hi: float
    #: Sub-score label: a query-position band for operators, whose error depends on how
    #: much CONTEXT a query sees, or a weight-matrix name for a site with several of them,
    #: whose concatenated score is width-weighted and hides the narrow matrices. None for
    #: blocks and single-matrix sites, which have one number per layer.
    band: str | None = None

    @property
    def id(self) -> str:
        band = f"/{self.band}" if self.band else ""
        return f"{self.model}/{self.layer}{band}/{self.variant}"

    @property
    def path(self) -> tuple[str, ...]:
        """Where this result lives in a baseline. Nested rather than a joined key: feature
        values carry slashes and at-signs of their own, and a baseline nobody can parse
        unambiguously is a baseline that silently mismatches one day. Bands nest ABOVE the
        variant so every variant at one context sits together -- that is the comparison a
        reader of an attention baseline actually wants."""
        base = (self.model, str(self.layer))
        return (*base, self.band, self.variant) if self.band else (*base, self.variant)


def evaluate(
    op: Op,
    model: ModelUnderTest,
    *,
    layers: Sequence[int] | None = None,
    sweep: Sequence[str] = (),
    variants: Sequence[dict] | None = None,
    draws: int = 2000,
    progress=None,
) -> list[Result]:
    """Score every variant on every layer. Captures the fixture if the cache is cold.

    ``variants`` overrides the sweep with an explicit list, for a run that wants a chosen
    handful rather than a cartesian product."""
    fx = load(op.spec(model))
    variants = list(variants) if variants is not None else op.variants(sweep)
    results = []
    #: An OPERATOR has no weights (so no reference to precompute and nothing for GPTQ to
    #: do) and reports a CURVE over query position rather than one number per layer.
    operator = op.target in sublayer.OPERATORS
    #: A multi-matrix SITE reports per matrix; a single-matrix one keeps one number per
    #: layer, so its baselines do not gain a level for nothing.
    parts = (
        not operator
        and op.target not in sublayer.BLOCKS
        and len(sublayer._weight_names(op.target)) > 1
    )
    run = sublayer.score_block if op.target in sublayer.BLOCKS else sublayer.score_site
    for layer in (layers if layers is not None else fx.layers):
        weights = None if operator else fx.weights(layer)
        ref = None if operator else sublayer.reference(fx, layer, op.target, weights)
        for values in variants:
            key = op.key(values)
            if progress:
                progress(f"{model.name}/{layer}/{key}")
            if operator:
                for band, s in sublayer.score_operator(
                    fx, layer, op.target, op.build(values), draws=draws
                ).items():
                    results.append(Result(model.name, layer, key, s.error, s.lo, s.hi, band=band))
            elif parts:
                # A site with several weight matrices reports one number per MATRIX plus
                # the concatenation. Only the concatenation used to be recorded, and it is
                # width-weighted -- on qkv that made it q_proj's number alone.
                for part, s in sublayer.score_site_parts(
                    fx, layer, op.target, op.build(values), weights, ref=ref, draws=draws
                ).items():
                    results.append(Result(model.name, layer, key, s.error, s.lo, s.hi, band=part))
            else:
                s = run(fx, layer, op.target, op.build(values), weights, ref=ref, draws=draws)
                results.append(Result(model.name, layer, key, s.error, s.lo, s.hi))
    return results


def _stored(baseline: dict, r: Result) -> dict | None:
    node = baseline.get("results", {})
    for step in r.path:
        if not isinstance(node, dict):
            return None
        node = node.get(step)
        if node is None:
            return None
    return node


def report(
    results: Sequence[Result], baseline: dict | None = None, tolerance: float = DEFAULT_TOLERANCE
) -> str:
    """A table, with a delta column when a baseline is supplied."""
    width = max((len(r.variant) for r in results), default=8)
    head = f"{'layer':>5} {'variant':<{width}} {'error':>8}  {'95% CI':<18}"
    if baseline is not None:
        head += f" {'baseline':>9} {'delta':>8}  status"
    rows, model = [head], None
    for r in results:
        if r.model != model:
            model = r.model
            rows.append(f"-- {model}")
        line = f"{r.layer:>5} {r.variant:<{width}} {r.error:>8.4f}  [{r.lo:.4f}, {r.hi:.4f}]"
        if baseline is not None:
            want = _stored(baseline, r)
            if want is None:
                line += f" {'-':>9} {'-':>8}  NEW"
            else:
                delta = r.error / want["error"] - 1
                ok = "ok" if abs(delta) <= tolerance else "REGRESSED"
                line += f" {want['error']:>9.4f} {delta:>+7.1%}  {ok}"
        rows.append(line)
    return "\n".join(rows)


def check(
    results: Sequence[Result], baseline: dict, tolerance: float = DEFAULT_TOLERANCE
) -> list[str]:
    """Every result that moved further than ``tolerance``, or that the baseline lacks."""
    failures = []
    for r in results:
        want = _stored(baseline, r)
        if want is None:
            failures.append(f"{r.id}: no baseline (measured {r.error:.4f})")
            continue
        delta = r.error / want["error"] - 1
        if abs(delta) > tolerance:
            failures.append(
                f"{r.id}: {want['error']:.4f} -> {r.error:.4f} "
                f"({delta:+.1%}, tolerance {tolerance:.0%})"
            )
    return failures


def baseline_path(op: Op) -> Path:
    return BASELINE_DIR / f"{op.name}.json"


def load_baseline(op: Op) -> dict:
    path = baseline_path(op)
    return json.loads(path.read_text()) if path.exists() else {"results": {}}


def write_baseline(
    op: Op,
    results: Sequence[Result],
    models: Sequence[ModelUnderTest],
) -> Path:
    """Record the numbers AND what produced them: a baseline without its fixture spec is
    a number nobody can reproduce, and no signal for when to regenerate."""
    path = baseline_path(op)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "op": op.name,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(
                timespec="seconds"
            ),
            "git_commit": _git_commit(),
            "specs": {
                m.name: {"key": op.spec(m).key, **dataclasses.asdict(op.spec(m))} for m in models
            },
        },
        "results": _nest(results),
    }
    path.write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n")
    return path


def _nest(results: Sequence[Result]) -> dict:
    out: dict = {}
    for r in results:
        *branch, leaf = r.path
        node = out
        for step in branch:
            node = node.setdefault(step, {})
        node[leaf] = {"error": round(r.error, 6), "lo": round(r.lo, 6), "hi": round(r.hi, 6)}
    return out


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--op", default="axmlp", choices=sorted(OPS))
    p.add_argument(
        "--model",
        action="append",
        choices=sorted(MODELS),
        help="repeatable; default is every registered model",
    )
    p.add_argument(
        "--layers",
        type=lambda s: tuple(int(x) for x in s.split(",")),
        help="comma-separated; default is the spec's layers",
    )
    p.add_argument(
        "--sweep",
        nargs="*",
        default=[],
        metavar="FEATURE",
        help="features to enumerate; 'all' sweeps every one",
    )
    p.add_argument(
        "--policy", action="store_true", help="score the shipping configuration instead of a sweep"
    )
    p.add_argument("--draws", type=int, default=2000, help="bootstrap resamples")
    p.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    p.add_argument("--update-baseline", action="store_true")
    p.add_argument("--json", type=Path, help="also write the raw results here")
    args = p.parse_args(argv)

    op = OPS[args.op]
    models = [MODELS[n] for n in (args.model or sorted(MODELS))]
    sweep = [f.name for f in op.features] if args.sweep == ["all"] else args.sweep

    if args.policy and op.policy is None:
        p.error(f"{op.name} declares no policy")
    variants = op.policy(op) if args.policy else None

    results = []
    for model in models:
        results += evaluate(
            op,
            model,
            layers=args.layers,
            sweep=sweep,
            variants=variants,
            draws=args.draws,
            progress=lambda s: print(f"  {s}", file=sys.stderr),
        )

    # Raw results FIRST: a sweep is minutes to hours of measurement, and anything that
    # can raise after it -- a baseline schema change, a bad path -- must not be able to
    # throw the numbers away.
    if args.json:
        args.json.write_text(json.dumps([dataclasses.asdict(r) for r in results], indent=1))

    if args.update_baseline:
        print(f"wrote {write_baseline(op, results, models)}")
        print(report(results))
        return 0

    baseline = load_baseline(op)
    print(report(results, baseline, args.tolerance))
    failures = check(results, baseline, args.tolerance)
    if failures:
        print("\n".join(["", f"{len(failures)} regression(s):", *failures]))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
