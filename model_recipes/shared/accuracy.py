# Copyright Axelera AI, 2026
"""The `--eval` legs: what a model scores, and what that score is a gap from.

Accuracy is the one action a recipe cannot do alone. The datasets, the ground
truth and the per-task evaluators live in `axelera-evalsuite`, so this is the
only module here that needs it installed, and it says which package to install
rather than failing on an import. The Model Zoo is not needed.

Two legs, and the pair is the point:

    aipu    the compiled .axm, on the device
    host    the fp32 weight the build consumes, on this machine

The dataset, the preprocess, the decode tail, the evaluator and the metric are
the same on both, because the recipe hands one pipeline factory to both legs and
only the model stage differs. So the difference between the two numbers is what
deployment cost, and not a difference in how they were measured.

One call scores one leg. Scoring both in one call would double a caller's wall
clock over the dataset without being asked for it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

AIPU = 'aipu'
HOST = 'host'
ENGINES = (AIPU, HOST)

#: `--eval`'s fusion policy when the caller names none: `auto`, what `--run` and
#: `--benchmark` run, so a bare `--eval` scores the preprocess a deployment runs.
#:
#: The policy selects the preprocess KERNEL (`auto` swaps a cv2 resize for an
#: OpenCL one, `simd` for a SIMD one, `none` keeps the raw op sequence), so it
#: moves pixels and can move the metric. The result line says which was used.
EVAL_FUSION_DEFAULT = 'auto'

NEEDS_EVALSUITE = (
    '--eval scores against the axelera-evalsuite datasets, ground truth and evaluators; '
    'install `axelera-evalsuite`.'
)


@dataclass(frozen=True)
class Target:
    """What a recipe scores against: the task, the split, and the evaluator's arguments.

    A recipe declares this once, as literals, because a recipe IS its resolved
    catalog entry. `task` selects the evaluator, `dataset` and `split` select
    the iterator, and the two kwargs carry what each of those needs and no other
    does: `evaluator_kwargs` a detector's class count, `iterator_kwargs` the
    crop size or mask stride the split must be read at.

    `data_dir` names a copy of the split this card reads instead of the one under
    `--data-root`, and saying so is also what suppresses the fetch. Empty (the
    usual case) means read it from `--data-root` and fetch it there if absent.
    """

    task: str
    dataset: str
    split: str
    data_dir: str = ''
    evaluator_kwargs: dict = field(default_factory=dict)
    iterator_kwargs: dict = field(default_factory=dict)


def require_support() -> None:
    """Refuse an `--eval` without the evaluation suite BEFORE anything expensive runs.

    `--eval` scores the compiled leg by default, so it builds first, and a build
    is minutes. Finding out about a missing package after that wait is the same
    refusal delivered uselessly late, so this is a cheap import at the front.

    What it proves is that the suite is importable, which is the failure that
    stops every task. A dataset's optional reader (h5py, `datasets`) is imported
    by the iterator that needs one and names its package when the split opens.
    """
    try:
        import axelera.evalsuite.vision.api  # noqa: F401
    except ImportError as error:
        raise SystemExit(NEEDS_EVALSUITE) from error


def refusals() -> tuple[type[BaseException], ...]:
    """The exception types a caller should REPORT rather than raise: the refusals.

    `model_stage` raises `EvalRequestError` for a leg that cannot start, and
    every one of those names its own fix, so a command line prints it as one
    line rather than a traceback. Handed out from here because this is the only
    module in `shared/` that may name the evaluation suite: `cli.py` is imported
    by every verb, including the ones that run without it installed.
    """
    from axelera.evalsuite import EvalRequestError

    return (EvalRequestError,)


def model_stage(
    engine: str,
    *,
    axm_path: Path | None,
    source: Callable[[], Path],
    postamble=None,
    device_config=None,
    preamble=None,
):
    """The one stage that differs between the two legs.

    `host` runs the source weight through a runtime2 executor, built by the
    evaluation suite so that this leg and `axzoo eval --engine host` are the
    same stage rather than two that agree today. `aipu` loads the compiled artifact with
    the recipe's own preamble, postamble and board settings, the same way its demo
    pipeline does.

    `source` is the recipe's `load_source`, not a path: resolving it downloads
    the weight, and the compiled leg has no use for it.

    A leg that cannot start says so in the words of the leg it is: an absent
    source weight and an absent artifact are different failures with different
    fixes. Both convert HERE rather than at a call site, so a recipe and
    `axzoo eval` refuse identically instead of one of them printing a traceback.
    """
    require_support()
    from axelera.evalsuite import EvalRequestError
    from axelera.evalsuite.vision.runtime2 import host_model
    from axelera.runtime import op

    if engine == HOST:
        try:
            return host_model(source())
        except EvalRequestError:
            # Already names its own fix (an unreadable suffix, a missing extra).
            raise
        except (FileNotFoundError, ValueError) as error:
            raise EvalRequestError(
                f'--engine {HOST} runs the source weight the build consumes, and it could '
                f'not be materialized ({error}). Use --engine {AIPU} to score the compiled '
                f'artifact instead.'
            ) from error
    kwargs = {}
    if preamble is not None:
        kwargs['using_preamble'] = preamble
    if postamble is not None:
        kwargs['using_postamble'] = postamble
    if device_config is not None:
        # The chip leg runs thousands of frames, which is exactly when a board
        # setting the model asked for has to be set. The host leg has no device.
        kwargs['device_config'] = device_config
    try:
        return op.load(str(axm_path), **kwargs)
    except FileNotFoundError as error:
        raise EvalRequestError(
            f'--engine {AIPU} scores the compiled artifact, and it could not be loaded '
            f'({error}). Build it first (`axzoo build <model>`, or the recipe\'s own '
            f'--build), or use --engine {HOST} to score the source weight, which needs '
            f'no artifact.'
        ) from error


def measure(
    target: Target,
    pipeline,
    *,
    engine: str,
    optimize: str = EVAL_FUSION_DEFAULT,
    data_root=None,
    frames: int = 0,
):
    """Score `pipeline` on `target` and return the evaluation suite's `EvalResult`.

    `pipeline` is already built around the stage `model_stage` returned, so this
    function chooses nothing about WHAT runs: it applies the fusion policy,
    resolves the dataset and the evaluator, and runs the loop.

    `optimize` is the preprocess fusion policy, applied here rather than by the
    caller so a recipe and `axzoo eval` cannot end up scoring two different
    preprocesses. See `EVAL_FUSION_DEFAULT`.

    `data_root` left unset resolves the same root `axzoo eval` uses, so a recipe
    and the CLI score the same copy of a dataset on one machine.
    """
    require_support()
    import axelera.evalsuite as ev

    dataset = eval_dataset(target)
    return ev.evaluate(
        ev.runtime2(scoring_pipeline(pipeline, optimize), target.task),
        task=target.task,
        dataset=dataset.name,
        split=dataset.split,
        data_root=data_root,
        limit=frames,
        evaluator_kwargs=dict(target.evaluator_kwargs),
        iterator_kwargs=dict(dataset.iterator_kwargs),
        data_dir=dataset.data_dir,
        label=engine,
    )


def scoring_pipeline(pipeline, optimize: str = EVAL_FUSION_DEFAULT):
    """Apply the preprocess fusion policy `optimize` to `pipeline`.

    One function so the two front doors cannot drift: `measure` calls it for a
    recipe's own `--eval`, and `axzoo eval` calls it on the pipeline it took from
    this recipe. `'none'` rewrites nothing and returns the sequence as declared.
    """
    return pipeline.optimized(optimize)


def eval_dataset(target: Target):
    """The `EvalDataset` for `target`: one construction, both front doors.

    `axzoo eval` scores through this recipe and builds its own `EvalConfig` around
    the same target, so this is where the two doors agree on how the split is
    read. Written once because listing the fields twice is what dropped
    `iterator_kwargs` and then `data_dir` on one side of the pair: a field added
    to `Target` now reaches both callers, or neither.
    """
    from axelera.evalsuite.vision.interfaces import EvalDataset

    return EvalDataset(
        name=target.dataset,
        split=target.split,
        data_dir=target.data_dir,
        iterator_kwargs=dict(target.iterator_kwargs),
    )


def format_result(
    result, target: Target, *, model_name: str, engine: str, optimize: str = EVAL_FUSION_DEFAULT
) -> str:
    """Two lines: every metric, then which one is the headline.

    The engine is printed with the numbers because a number without it is not a
    claim about anything: `host` and `aipu` are two different statements about
    one model. The fusion policy is printed for the same reason, one level down:
    it selects the preprocess kernel, so two runs of one engine under two
    policies are two statements as well.
    """
    metrics = ', '.join(f'{name}={value:.4f}' for name, value in result.as_dict().items())
    # `samples` is what the evaluator scored, which is not the frame count for a
    # task that reads an index set and a query set. 0 means it reports none, so
    # it is left out rather than printed as a sample count of zero.
    counted = f'   samples: {result.samples}' if result.samples else ''
    return (
        f'{model_name} {target.dataset}/{target.split} on {engine} '
        f'(preprocess: {optimize}): {metrics}\n'
        f'key metric: {result.key_metric}{counted}'
    )
