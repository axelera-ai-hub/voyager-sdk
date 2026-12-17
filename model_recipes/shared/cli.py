# Copyright Axelera AI, 2026
"""The command line every recipe offers, and what each verb does.

Four verbs. `--build` compiles. `--run` shows the model working on an input.
`--benchmark` reports throughput and latency. `--eval` reports accuracy.

The last three load the `.axm` the last build wrote while the stamp beside it says
nothing that build read has changed (this recipe, `shared/assets.py` and
`shared/passes/`, the `AXZOO_*` build settings, the source weight, a quantized model
it resumed from, and the compiler versions), and compile it again first when
something has. Each says which it did, and why it rebuilt.

A recipe declares what is true of ITS model and hands it here, so the flags,
the help text and the order of operations are the same in all of them, and
reading one recipe teaches you every recipe. What each recipe keeps is the part
that differs: its preprocess, its pipelines, and the compiler call.

Imports no zoo. `--eval` needs one, and `accuracy` is where that dependency is
declared and refused when absent.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from importlib import metadata
from pathlib import Path
from typing import Any

from . import accuracy as _accuracy


@dataclass(frozen=True)
class Accuracy:
    """What `--eval` needs from a recipe, or None on a model with no eval dataset.

    `pipeline` takes the model stage rather than a path, because the two legs
    differ only in that stage: the host leg has no `.axm` to be given.
    """

    target: _accuracy.Target
    pipeline: Callable[[Any], Any]
    source: Callable[[], Path]
    postamble: Any = None
    device_config: Any = None
    preamble: Any = None


@dataclass(frozen=True)
class Variant:
    """A chain the recipe offers beside its standard pipeline, picked with `--variant`.

    `fidelity` is 'approximate': a variant computes less than the model's own graph
    does, on purpose (a cheaper chain with the same output is an optimizer fold, not a
    variant), and `note` says what it computes, what that
    costs and buys, and how to measure both chains, so a reader who picks it knows what
    changes in the output.

    `pipeline` takes the model stage, as `Accuracy.pipeline` does, so `--run`,
    `--benchmark` and `--eval` all run the same chain around it. `postamble` and
    `device_config` are what the variant's `op.load` takes, and `preamble` the one every
    leg of the variant loads (--run, --benchmark and --eval); the recipe renders the
    model's own there.
    """

    fidelity: str
    pipeline: Callable[[Any], Any]
    note: str
    postamble: Any = None
    device_config: Any = None
    preamble: Any = None

    def __post_init__(self):
        if self.fidelity != 'approximate':
            raise ValueError(
                f"Variant.fidelity is 'approximate', not {self.fidelity!r}: a chain that "
                'computes the standard output is an optimizer fold, not a variant'
            )
        if not self.note.strip():
            raise ValueError('Variant.note says what the variant computes and what it costs')

    def build(self, axm_path: Path):
        """Return the variant's pipeline around the compiled artifact at `axm_path`."""
        return self.pipeline(self.model_stage(axm_path))

    def model_stage(self, axm_path: Path):
        """Return the `op.load` of the artifact with this variant's postamble and settings."""
        from axelera.runtime import op

        kwargs = {}
        if self.preamble is not None:
            kwargs['using_preamble'] = self.preamble
        if self.postamble is not None:
            kwargs['using_postamble'] = self.postamble
        if self.device_config is not None:
            kwargs['device_config'] = self.device_config
        return op.load(str(axm_path), **kwargs)


@dataclass(frozen=True)
class Recipe:
    """The recipe, as the command line needs to see it.

    `accuracy` is None for a model the zoo declares no eval dataset for, and
    that absence is what removes `--eval` from the parser: a verb that exists
    and then refuses would advertise something this model cannot do.

    `source` is the recipe's `load_source`: the stamp beside a build records the
    file it returns, so a weight replaced under the same path is seen.

    `compiler` is the module the build compiles with, `axelera.compiler` (axrelay)
    or `axelera.graph_compiler` (axgraph). It says whether this machine can rebuild,
    and which inputs the build reads. None, for a recipe that predates it, counts
    either compiler and every input.
    """

    model_name: str
    output_path: Path
    build: Callable[[], None]
    pipeline: Callable[[Path], Any]
    renderers: tuple[str, ...]
    accuracy: Accuracy | None = None
    variants: dict[str, Variant] = field(default_factory=dict)
    source: Callable[[], Path] | None = None
    compiler: str | None = None

    def with_variant(self, name: str) -> Recipe:
        """Return this recipe with variant `name` in place of the standard pipeline."""
        variant = self.variants[name]
        accuracy = self.accuracy
        if accuracy is not None:
            accuracy = replace(
                accuracy,
                pipeline=variant.pipeline,
                postamble=variant.postamble,
                preamble=variant.preamble,
            )
        return replace(self, pipeline=variant.build, accuracy=accuracy)


def _parser(recipe: Recipe):
    import argparse

    scores = recipe.accuracy is not None
    parser = argparse.ArgumentParser(
        description='Build, run, benchmark or score this model.'
        if scores
        else 'Build, run, or benchmark this model.'
    )
    parser.add_argument(
        '--build',
        action='store_true',
        help='compile the model (minutes), even when the build there is current',
    )
    parser.add_argument(
        '--run',
        metavar='INPUT',
        help='run end-to-end inference on an image, video or stream and render each frame',
    )
    parser.add_argument(
        '--benchmark',
        metavar='INPUT',
        help='benchmark the pipeline over an image or video; print fps/latency',
    )
    if scores:
        dataset = recipe.accuracy.target.dataset
        parser.add_argument(
            '--eval',
            action='store_true',
            help=f'score accuracy on {dataset} and print one metric (needs axelera-evalsuite)',
        )
        parser.add_argument(
            '--engine',
            choices=_accuracy.ENGINES,
            default=_accuracy.AIPU,
            help='which leg --eval scores: aipu (default; the compiled .axm on the '
            'device) or host (the fp32 source weight on this machine, the reference '
            'the device number is a gap from)',
        )
        parser.add_argument(
            '--data-root',
            metavar='DIR',
            help='directory holding one subdirectory per dataset (default: '
            '$AXZOO_EVAL_DATA_ROOT, else ./data, else the zoo cache)',
        )
        parser.add_argument(
            '--frames',
            type=int,
            default=0,
            metavar='N',
            help='stop --eval after N frames (default: 0, the whole split). A split '
            'stored in class order is truncated, not sampled',
        )
    if recipe.variants:
        parser.add_argument(
            '--variant',
            choices=['standard', *sorted(recipe.variants)],
            help='run, benchmark or score a variant instead of the standard pipeline; '
            'each says what it computes and what it costs (see VARIANTS in this file). '
            '`standard` is the pipeline itself',
        )
    parser.add_argument(
        '--axm',
        metavar='PATH',
        help='run, benchmark or score this .axm as it is, without checking or rebuilding it',
    )
    parser.add_argument(
        '--display',
        choices=recipe.renderers,
        default='auto',
        help='renderer for --run (default: auto, which prefers Vulkan and works '
        "headless). 'none' prints one line per result object and needs no renderer "
        'installed',
    )
    parser.add_argument(
        '--window-size',
        metavar='WxH | W | fullscreen',
        help="window size for --run: 'WxH', a bare width (16:10 height), or "
        "'fullscreen' (default: the display's own)",
    )
    parser.add_argument(
        '--fullscreen',
        action='store_const',
        const='fullscreen',
        dest='window_size',
        help='alias for --window-size fullscreen',
    )
    decoder = parser.add_mutually_exclusive_group()
    decoder.add_argument(
        '--enable-hardware-decoder',
        dest='hardware_decoder',
        action='store_const',
        const=True,
        help='decode --run and --benchmark input on a hardware video decoder even when '
        'every frame has to be downloaded; decodes in software, saying why, when none is '
        'usable (default: the runtime takes the hardware decoder only where frames need not '
        'be downloaded, or follows AXELERA_VAAPI=1/0 when that is set, except on Windows)',
    )
    decoder.add_argument(
        '--disable-hardware-decoder',
        dest='hardware_decoder',
        action='store_const',
        const=False,
        help='decode --run and --benchmark input in software',
    )
    parser.add_argument(
        '--optimize',
        choices=('auto', 'cl', 'simd', 'vulkan', 'none'),
        # Not in `choices`, and deliberately: it is the runtime's own word for
        # "the policy already in effect" (auto). `--eval` reports the policy it
        # scored, so it resolves this to `accuracy.EVAL_FUSION_DEFAULT`.
        default='inherit',
        help='preprocess fusion kernel: auto (the shipped pipeline; the default '
        "for --run, --benchmark and --eval), cl or simd to force one, vulkan to run "
        'every operator that can on Vulkan compute, or none for the raw op sequence',
    )
    return parser


#: The settings a recipe's build reads from the environment. The stamp beside a
#: build states each, so a change to any of them makes that build out of date.
_BUILD_ENV = (
    'AXZOO_BUILD_MODE',
    'AXZOO_GENERATION',
    'AXZOO_HOME',
    'AXZOO_METADATA_JSON',
    'AXZOO_NUM_CAL',
    'AXZOO_OPTIMIZED_PATH',
    'AXZOO_OUTPUT',
    'AXZOO_QUANTIZED_MODEL',
    'AXZOO_WEIGHT_FILE',
    'AXZOO_WEIGHT_FORMAT',
)

# shortcut: what the stamp does not see, so pass --build after changing one. Each item is
# repeated word for word in model_recipes/README.md and in recipe.allium, and a test holds
# the three lists equal.
_KNOWN_LIMITS = (
    'an editable compiler checkout, which keeps one version string across commits',
    'onnxruntime',
    'the axelera-rt preprocess that calibration runs through',
    'the calibration device (CUDA or CPU, and CUDA_VISIBLE_DEVICES)',
    'the images inside a CALIBRATION_DIR (only its path is part of the recipe)',
    'external data on ONNX Constant-node or subgraph tensors (only main-graph initializers '
    'are stamped)',
    'the unpinned packages a compile pulls in (axelera-tvm, axelera-qtoolsv2, onnx, '
    'onnxscript and the like)',
    'compiler environment variables (AXELERA_*), which can change the compiled output',
    'two builds of one recipe at once into one output path, which race on the archive and '
    'its stamp',
    'a recipe with no source and no eval leg, which rebuilds on every run',
    'the AXZOO_* settings, stamped for every backend, so one the backend ignores can cost '
    'a rebuild',
    'a file whose mtime is in the future, which is hashed on every run',
    'axzoo build, which writes no stamp, so the first verb on its .axm builds again',
)

#: The distributions a build runs, compared by installed version.
_COMPILERS = (
    'axelera-axol',
    'axelera-codegen',
    'axelera-compiler',
    'axelera-graph-compiler',
    'torch',
    'torchao',
)


#: The modules a build compiles with: axrelay's and axgraph's. Found by import, not by
#: installed distribution, so a compiler run from a source checkout on PYTHONPATH counts.
_AXRELAY = 'axelera.compiler'
_AXGRAPH = 'axelera.graph_compiler'
_BUILDERS = (_AXRELAY, _AXGRAPH)


def _can_build(recipe: Recipe) -> bool:
    """Whether the compiler this recipe builds with imports here (either, if it names none)."""
    for module in (recipe.compiler,) if recipe.compiler else _BUILDERS:
        try:
            if importlib.util.find_spec(module) is not None:
                return True
        except (ImportError, ValueError):
            continue
    return False


def _stamp_path(axm: Path) -> Path:
    return axm.with_name(axm.name + '.stamp.json')


def _read_stamp(axm: Path) -> dict[str, Any] | None:
    try:
        stamp = json.loads(_stamp_path(axm).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return stamp if isinstance(stamp, dict) else None


def _file_state(path: Path) -> list[int] | None:
    """Size and mtime of `path`, None when it is absent: cheap, and enough to see a rewrite."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return [stat.st_size, stat.st_mtime_ns]


def _digest(paths) -> str:
    sha = hashlib.sha256()
    try:
        for path in paths:
            sha.update(path.name.encode())
            with open(path, 'rb') as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b''):
                    sha.update(chunk)
    except OSError as error:
        raise _Unreadable(
            f'{error.filename or "a build input"} cannot be read here ({error})'
        ) from None
    return sha.hexdigest()


#: A file changed this recently is hashed again next time rather than trusted by its stat: a
#: rewrite of the same size within one mtime tick would otherwise look unchanged.
_RACY_NS = 10**9


def _external_data_locations(model: Path) -> list[str]:
    """The external data files the ONNX at `model` names for its main-graph initializers."""
    try:
        import onnx  # imported here: only a recipe whose source is an ONNX needs it

        graph = onnx.load(str(model), load_external_data=False).graph
    except Exception as error:
        raise _Unreadable(f'the source ONNX cannot be read here ({error})') from None
    return sorted(
        {
            entry.value
            for tensor in graph.initializer
            if tensor.data_location == onnx.TensorProto.EXTERNAL
            for entry in tensor.external_data
            if entry.key == 'location'
        }
    )


class _Hashes:
    """Files by content, reading only those whose size or mtime differs from the last stamp's.

    The stamp keeps `[size, mtime_ns, sha256, external data locations]` per file it hashed, so
    a run with nothing changed reads no weight and no archive. A copy to another machine gets
    a new mtime, so it is read once and still matches by content.
    """

    def __init__(self, stamp: dict[str, Any] | None):
        known = (stamp or {}).get('files')
        self.known = known if isinstance(known, dict) else {}
        self.records: dict[str, list] = {}
        self.reread = False  # a file the stamp lists was read again, so its entry is stale

    def trusted(self, path: Path) -> list | None:
        """The stamp's record of `path` while its size and mtime still match, else None."""
        known = self.known.get(os.path.realpath(path))
        if isinstance(known, list) and len(known) == 4 and known[:2] == _file_state(path):
            return known
        return None

    def record(self, path: Path, *, onnx_graph: bool = False, settled: bool = False):
        """`[size, mtime_ns, sha256, locations]` of the file at `path`, None when there is none.

        `settled` says nothing writes the file any more (the archive after its build), so a
        recent mtime is no reason to distrust its stat.
        """
        state = _file_state(path)
        if state is None or not path.is_file():
            return None
        key = os.path.realpath(path)  # a re-pointed symlink is another file
        record = self.trusted(path)
        if record is None or (onnx_graph and record[3] is None):
            self.reread = self.reread or key in self.known
            sha = _digest([path])
            locations = _external_data_locations(path) if onnx_graph else None
            racy = not settled and time.time_ns() - state[1] < _RACY_NS
            record = [state[0], None if racy else state[1], sha, locations]
        self.records[key] = record
        return record

    def content(self, path: Path | None, *, settled: bool = False) -> str | None:
        """The sha256 of the file at `path`, None when there is none."""
        record = None if path is None else self.record(path, settled=settled)
        return None if record is None else record[2]


def _shared_build_files() -> list[Path]:
    """The files under `shared/` a build runs: the asset fetch and the graph rewrites."""
    here = Path(__file__).parent
    return [here / 'assets.py', *sorted((here / 'passes').glob('*.py'))]


def _installed(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


class _Unreadable(Exception):
    """An input a build reads that cannot be read now, so the build cannot be checked."""


def _source_path(recipe: Recipe) -> Path:
    """The weight the build reads, as the recipe's own `load_source` resolves it.

    So an override, a fork's own file and a withheld weight in the cache are each what the
    build reads. A recipe written before `Recipe.source` existed names it through its eval leg.
    One that names none, or whose weight cannot be resolved here, raises `_Unreadable` rather
    than return a value a stamp could match. Returned as `load_source` gives it.
    """
    load = recipe.source or (recipe.accuracy.source if recipe.accuracy else None)
    if load is None:
        raise _Unreadable(
            'the recipe names no source weight, so the build cannot be checked; pass '
            'source=load_source to Recipe'
        )
    try:
        return Path(load())
    except (Exception, SystemExit) as error:  # load_source refuses with SystemExit
        raise _Unreadable(f'the source weight cannot be read here ({error})') from None


def _compiled_path(recipe: Recipe, given: Path) -> Path:
    """The path the compile reads the weight at.

    axrelay compiles the resolved path, so a symlinked ONNX reads the external data beside its
    target; axgraph's ONNX import reads it beside the path as given.
    """
    return given.absolute() if recipe.compiler == _AXGRAPH else given.resolve()


def _source_state(source: Path, hashes: _Hashes) -> tuple[Any, dict[str, Any] | None]:
    """The source weight by content and, for an ONNX, each external data file it names.

    The `.onnx` that names external data stays byte-identical when only its tensors are
    re-exported, so the files it names are stamped too, each by content.
    """
    onnx_graph = source.suffix.lower() == '.onnx'
    record = hashes.record(source, onnx_graph=onnx_graph) if source.is_file() else None
    if record is None:
        raise _Unreadable(f'the source weight {source} is not a file here')
    if not onnx_graph:
        return record[2], None
    data = {}
    for name in record[3]:
        data[name] = hashes.content(source.parent / name)
        if data[name] is None:
            raise _Unreadable(f'{source.parent / name}, which {source.name} names, is missing')
    return record[2], data


def _resumes_from_a_quantized_model() -> bool:
    """Whether an axgraph build loads a quantized model instead of quantizing the source."""
    return os.environ.get('AXZOO_BUILD_MODE') == 'compile' or bool(
        os.environ.get('AXZOO_QUANTIZED_MODEL')
    )


def _reads_source(recipe: Recipe) -> bool:
    """Whether the build reads the source weight: axrelay always, axgraph when it quantizes."""
    return recipe.compiler != _AXGRAPH or not _resumes_from_a_quantized_model()


def _optimized_path(recipe: Recipe) -> Path:
    """The quantized model an axgraph build saves (mode all) or resumes from (mode compile)."""
    optimized = os.environ.get('AXZOO_OPTIMIZED_PATH')
    return Path(optimized) if optimized else recipe.output_path.with_suffix('.quantized.pt2')


def _reads_optimized(recipe: Recipe) -> bool:
    """Whether the build resumes from the file at `_optimized_path`: axgraph, mode compile.

    Mode all saves that file and never reads it, `AXZOO_QUANTIZED_MODEL` names another file
    to resume from instead, and an axrelay build reads neither.
    """
    return (
        recipe.compiler != _AXRELAY
        and os.environ.get('AXZOO_BUILD_MODE') == 'compile'
        and not os.environ.get('AXZOO_QUANTIZED_MODEL')
    )


def _stamped_source(
    recipe: Recipe, stamp: dict[str, Any] | None, inputs: dict[str, Any], hashes: _Hashes
) -> Path | None:
    """The weight path `load_source` returned for the stamped build, while it still holds.

    The recipe, `shared/` and the `AXZOO_*` settings (`AXZOO_HOME` among them) decide what
    `load_source` returns, so while all match, the path was absolute (a relative one depends
    on the working directory) and the file it leads to has the stamped size and mtime (the
    stat cache is keyed by real path, so a re-pointed symlink leads to an unstamped file),
    calling it again (which checks the md5 of a cached weight) would only find the same file.
    """
    if not stamp or any(stamp.get(key) != inputs[key] for key in ('recipe', 'shared', 'env')):
        return None
    given = stamp.get('source_given')
    if not isinstance(given, str):
        return None
    path = Path(given)
    return path if hashes.trusted(_compiled_path(recipe, path)) is not None else None


def _build_inputs(
    recipe: Recipe, hashes: _Hashes, stamp: dict[str, Any] | None = None
) -> dict[str, Any]:
    """What a build of `recipe` in this process would read, as the stamp records it.

    The recipe file holds the preprocess, the weight and calibration sources with
    their md5s and the compiler settings, so its digest stands for all of them.
    The files beside it are stamped by content, each only when the build reads it:
    the source weight, and the quantized model an axgraph build resumes from.
    """
    try:
        recipe_file = inspect.getsourcefile(recipe.build)
    except TypeError:  # a partial or a callable object has no source file of its own
        recipe_file = None
    if recipe_file is None:
        raise _Unreadable('the recipe file cannot be read, so the build cannot be checked')
    inputs = {
        'recipe': _digest([Path(recipe_file)]),
        'shared': _digest(_shared_build_files()),
        'env': {name: os.environ.get(name) for name in _BUILD_ENV},
    }
    given, source, source_data = None, None, None
    if _reads_source(recipe):
        given = _stamped_source(recipe, stamp, inputs, hashes) or _source_path(recipe)
        source, source_data = _source_state(_compiled_path(recipe, given), hashes)
    quantized = os.environ.get('AXZOO_QUANTIZED_MODEL')
    if recipe.compiler == _AXRELAY:
        quantized = None
    return {
        **inputs,
        'source_given': str(given) if given is not None and given.is_absolute() else None,
        'source': source,
        'source_data': source_data,
        'quantized_model': hashes.content(Path(quantized) if quantized else None),
        'optimized': hashes.content(_optimized_path(recipe)) if _reads_optimized(recipe) else None,
        'compilers': {dist: _installed(dist) for dist in _COMPILERS},
    }


def _out_of_date(
    axm: Path, stamp: dict[str, Any] | None, inputs: dict[str, Any] | None, hashes: _Hashes
) -> str | None:
    """Why the build at `axm` is not the one `inputs` would make, None when it is.

    With `inputs` None, only that the archive is the one its stamp describes.
    """
    if not axm.exists():
        return 'no build there yet'
    if stamp is None:
        return 'no build stamp beside it'
    if stamp.get('axm') != hashes.content(axm):
        return 'the .axm changed after the build that stamped it'
    if inputs is None:
        return None
    if stamp.get('recipe') != inputs['recipe']:
        return 'the recipe changed'
    if stamp.get('shared') != inputs['shared']:
        return 'shared/assets.py or shared/passes/ changed'
    env = stamp.get('env') or {}
    for name, now in inputs['env'].items():
        if env.get(name) != now:
            was = 'unset' if env.get(name) is None else repr(env.get(name))
            return f'{name} {was} -> {"unset" if now is None else repr(now)}'
    if stamp.get('source') != inputs['source']:
        return 'the source weight changed'
    if stamp.get('source_data') != inputs['source_data']:
        return 'an external data file of the source ONNX changed'
    if stamp.get('quantized_model') != inputs['quantized_model']:
        return 'the AXZOO_QUANTIZED_MODEL file changed'
    if stamp.get('optimized') != inputs['optimized']:
        return 'the quantized model a compile resumes from changed'
    built_with = stamp.get('compilers') or {}
    for dist, now in inputs['compilers'].items():
        # A compiler absent here cannot rebuild, and says nothing about the one that built.
        was = built_with.get(dist)
        if now is not None and was is not None and now != was:
            return f'{dist} {was} -> {now}'
    return None


def _resolve_artifact(recipe: Recipe, args, parser, *, reference_only: bool) -> Path | None:
    """The `.axm` the requested verbs will use, building it first unless it is current.

    `--build` always compiles. Otherwise the build there is reused when its stamp
    matches what this process would build from (`_build_inputs`), and compiled
    again, with the reason printed, when it does not or there is none.

    Returns None only when `reference_only`: the host leg runs the source weight
    the build consumes, so a model can be scored fp32 before it has ever been
    compiled, and compiling one to satisfy an unused argument would be minutes
    of work nothing reads.
    """
    if args.axm:
        if args.build:
            parser.error('--axm runs an already-built model; it cannot be combined with --build')
        return Path(args.axm)
    if reference_only:
        return None
    if (
        recipe.compiler != _AXRELAY
        and os.environ.get('AXZOO_BUILD_MODE') == 'quantize'
        and (args.run or args.benchmark or getattr(args, 'eval', False))
    ):
        parser.error(
            'AXZOO_BUILD_MODE=quantize stops the build at a quantized model, which is no .axm '
            'a verb can load: unset it for --run, --benchmark or --eval, or pass --build alone '
            'to quantize'
        )
    axm = recipe.output_path
    stamp = _read_stamp(axm)
    hashes = _Hashes(stamp)
    inputs = None
    if args.build:
        changed = '--build always compiles'
        hashes = _Hashes(None)  # a forced build reads every input afresh
        # Unreadable inputs leave no stamp, and the stamp write after the build says so.
        with contextlib.suppress(_Unreadable):
            inputs = _build_inputs(recipe, hashes)
    elif not _can_build(recipe):
        # Nothing here can rebuild, so no input is read to decide whether to: a
        # runtime-only box neither fetches the weight nor needs a withheld one.
        missing = (
            f'{recipe.compiler} cannot be imported here'
            if recipe.compiler
            else 'no compiler is installed here'
        )
        try:
            changed = _out_of_date(axm, stamp, None, hashes)
        except _Unreadable as unreadable:
            changed = str(unreadable)
        if changed is not None:
            parser.exit(
                1,
                f'Error: {axm} cannot be used: {changed}, and {missing}, so it cannot be '
                f'rebuilt. Run it as it is with --axm {axm}, or install '
                f'{recipe.compiler or "the compiler this recipe builds with"} to rebuild it.\n',
            )
        if hashes.reread:
            _refresh_stamp(axm, stamp, hashes)
        print(
            f'Using {axm}: {missing}, so the build was not checked against its inputs '
            '(--build needs it).',
            file=sys.stderr,
        )
        return axm
    else:
        # Read before the build, so the stamp states what the build read: an input
        # changed while it compiled makes the next run rebuild.
        try:
            inputs = _build_inputs(recipe, hashes, stamp)
            changed = _out_of_date(axm, stamp, inputs, hashes)
        except _Unreadable as unreadable:
            changed = str(unreadable)
        if changed is None:
            if hashes.reread:
                _refresh_stamp(axm, stamp, hashes)
            print(
                f'Using {axm}, built from this recipe with the same inputs and compiler; '
                'pass --build to recompile.',
                file=sys.stderr,
            )
            return axm
    print(f'{"Rebuilding" if axm.exists() else "Building"} {axm}: {changed}', file=sys.stderr)
    before = _file_state(axm)
    recipe.build()
    after = _file_state(axm)
    # A build that left the file as it was did not write it, so no stamp may vouch for it.
    if after is not None and after != before:
        _write_stamp(axm, inputs, hashes)
    return axm


def _save_stamp(axm: Path, stamp: dict[str, Any]) -> None:
    """Write `stamp` beside `axm` whole or not at all: a reader never sees half of one."""
    path = _stamp_path(axm)
    partial = path.with_name(f'{path.name}.{os.getpid()}.partial')
    try:
        partial.write_text(json.dumps(stamp, indent=1, sort_keys=True), encoding='utf-8')
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def _refresh_stamp(axm: Path, stamp: dict[str, Any], hashes: _Hashes) -> None:
    """Keep the size and mtime of files this reuse read again and found unchanged.

    A weight fetched just before its build, or an archive copied here, is not trusted by its
    stat, so without this every later reuse would hash it again. The content matched, so
    only the stats change.
    """
    try:
        _save_stamp(axm, {**stamp, 'files': {**hashes.known, **hashes.records}})
    except OSError as error:
        print(
            f'Warning: cannot update {_stamp_path(axm)} ({error}); the next run reads the '
            'same files again.',
            file=sys.stderr,
        )


def _write_stamp(axm: Path, inputs: dict[str, Any] | None, hashes: _Hashes) -> None:
    """Record `inputs`, read before the build, beside `axm`; a missing stamp costs a rebuild."""
    try:
        if inputs is None:
            raise _Unreadable('its inputs could not be read before the build')
        _save_stamp(
            axm, {**inputs, 'axm': hashes.content(axm, settled=True), 'files': hashes.records}
        )
    except (OSError, _Unreadable) as error:
        print(
            f'Warning: no build stamp written beside {axm} ({error}); the next run rebuilds.',
            file=sys.stderr,
        )


def _show(recipe: Recipe, args, axm: Path) -> None:
    """`--run`: stream the input through the pipeline and render each frame.

    Opens the source itself, so the decode path that ran can be reported at the
    end. On stderr, so `--display none` output stays one line per result.
    """
    from axelera.runtime import cv, display

    pipeline = recipe.pipeline(axm).optimized(args.optimize)
    with cv.create_source(args.run, hardware_decoder=args.hardware_decoder) as source:
        if args.display == 'none':
            # No window: stream and print what the pipeline found. Still display-free,
            # because `display`'s module scope pulls no renderer (the backends are
            # imported only when one is chosen), so a headless box with no display
            # stack runs the model end to end.
            for _frame, results in pipeline.stream(source, max_in_flight=1):
                print(display.format_objects(results))
        else:
            with display.create_display(
                renderer=args.display, window_size=args.window_size, title=recipe.model_name
            ) as show:
                for image, objects in cv.iter_results(pipeline, source):
                    show(image, objects)
    print(f'Decode: {cv.decode_path(source)}', file=sys.stderr)


def _score(recipe: Recipe, args, axm: Path | None) -> None:
    """`--eval`: build the scoring pipeline for one leg and print its metrics."""
    leg = recipe.accuracy
    # A policy nobody typed is `--eval`'s default: see `accuracy.EVAL_FUSION_DEFAULT`.
    # Applied inside `measure`, which is also what `axzoo eval` reaches, so one
    # number cannot mean two preprocesses.
    optimize = _accuracy.EVAL_FUSION_DEFAULT if args.optimize == 'inherit' else args.optimize
    stage = _accuracy.model_stage(
        args.engine,
        axm_path=axm,
        source=leg.source,
        postamble=leg.postamble,
        device_config=leg.device_config,
        preamble=leg.preamble,
    )
    result = _accuracy.measure(
        leg.target,
        leg.pipeline(stage),
        engine=args.engine,
        optimize=optimize,
        data_root=args.data_root,
        frames=args.frames,
    )
    print(
        _accuracy.format_result(
            result,
            leg.target,
            model_name=recipe.model_name,
            engine=args.engine,
            optimize=optimize,
        )
    )


def run(recipe: Recipe) -> None:
    """Parse the command line and carry out every verb it names."""
    parser = _parser(recipe)
    args = parser.parse_args()
    if getattr(args, 'variant', None) not in (None, 'standard'):
        if getattr(args, 'eval', False) and args.engine == _accuracy.HOST:
            parser.error(
                f'--variant {args.variant} changes what runs around the compiled model, and '
                '--engine host runs the source weight instead; score it with --engine aipu'
            )
        variant = recipe.variants[args.variant]
        print(f'Variant {args.variant} ({variant.fidelity}): {variant.note}', file=sys.stderr)
        recipe = recipe.with_variant(args.variant)
    scores = recipe.accuracy is not None
    asked = bool(args.build or args.run or args.benchmark or (scores and args.eval))
    # No action requested: show the commands rather than starting a multi-minute
    # compile. `axzoo build` calls the recipe's build entry, not this.
    if not asked:
        parser.print_help()
        raise SystemExit(0)
    if args.benchmark:
        # Before the build, not after it: a report gathered under per-frame DEBUG
        # logging is measurably wrong, and refusing once a multi-minute compile has
        # already run makes the flag mistake expensive rather than cheap.
        from axelera.runtime import bench

        try:
            bench.refuse_if_debug_logging()
        except bench.BenchmarkRefused as refused:
            parser.exit(2, f'Error: {refused}\n')
    scoring_host_only = False
    if scores and args.eval:
        if args.hardware_decoder is not None:
            flag = 'enable' if args.hardware_decoder else 'disable'
            parser.error(
                f'--{flag}-hardware-decoder applies to --run and --benchmark; --eval reads '
                'its dataset as images and decodes no video'
            )
        # Before the build, not after it: see `accuracy.require_support`.
        _accuracy.require_support()
        if args.axm and args.engine == _accuracy.HOST:
            parser.error(
                '--axm names the compiled artifact to score, so it applies to --engine aipu; '
                '--engine host runs the source weight the build consumes and reads no .axm'
            )
        scoring_host_only = args.engine == _accuracy.HOST and not (
            args.build or args.run or args.benchmark
        )
    axm = _resolve_artifact(recipe, args, parser, reference_only=scoring_host_only)
    if args.run:
        _show(recipe, args, axm)
    if args.benchmark:
        from axelera.runtime import bench

        pipeline = recipe.pipeline(axm).optimized(args.optimize)
        # The early guard above catches the ordinary case, before the build. This
        # catches the same refusal raised late, if anything raised the log level
        # between the two, so every path out of `--benchmark` is one line and an
        # exit code rather than a traceback.
        try:
            result = bench.benchmark_pipeline(
                pipeline, args.benchmark, hardware_decoder=args.hardware_decoder
            )
            print(bench.format_benchmark(result))
        except bench.BenchmarkRefused as refused:
            parser.exit(2, f'Error: {refused}\n')
    if scores and args.eval:
        # A refusal `shared/accuracy` raises (an absent weight, an artifact that
        # was never built, an unreadable suffix) names its own fix, so it reads
        # as one line and exit 2, the way `axzoo eval` prints the same refusal.
        # The type comes from `accuracy`, which is the only module here allowed
        # to name the evaluation suite, and `require_support` above has already
        # proved it imports.
        try:
            _score(recipe, args, axm)
        except _accuracy.refusals() as refused:
            parser.exit(2, f'Error: {refused}\n')
