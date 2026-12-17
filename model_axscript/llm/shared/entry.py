# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""What each verb DOES for the LLM family, once its door has parsed the command line.

`python -m model_axscript.llm` owns the flags; this module owns the behaviour. It declares
the verbs and the options the family honours, so the door can refuse anything else by name
without knowing what an LLM is.

Nothing here is per model: a model package declares its tag and its `make_config`, and every
step below reads the returned configuration. That is why no model needs code between
the command line and `generate.py`.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import logging
from pathlib import Path

from model_axscript import registry
from model_axscript.llm.shared.benchmark_size import fixed_length_prompt, size_refusal
from model_axscript.shared.artifact_contract import (
    artifact_checkpoint,
    checkpoint_conflict,
    weights_output_dir,
    not_built,
)
from model_axscript.shared.cli import (
    clip_down_proj_request,
    per_token_down_proj_request,
    two_plane_softmax_request,
)
from model_axscript.shared.hardware import CORES_PER_GENERATION

VERBS = ("build", "run", "benchmark", "eval")
# Every option the front door declares except the media flags, which belong to the
# vision-language family's driver: a text model has no picture to be given.
OPTIONS = frozenset(
    {
        "output_dir",
        "device",
        "cal_device",
        "cal_threads",
        "num_cal",
        "weights",
        "calibration",
        "seq_len",
        "chunk_len",
        "no_clip_down_proj",
        "clip_down_proj",
        "two_plane_softmax",
        "no_two_plane_softmax",
        "per_token_down_proj",
        "no_per_token_down_proj",
        "interactive",
        "stream",
        "think",
        "tasks",
        "num_eval_samples",
        "engine",
        "generation",
        "num_cores",
        "target_control_ir",
        "quantized_model",
        "save_quantized_model",
        "batch_size",
        "prefill_batch_size",
        "decode_batch_size",
        "context_buckets",
        "no_bucket_prefill",
        "prompt",
        "device_lm_head",
        "max_new_tokens",
        "prompt_tokens",
        "ignore_eos",
    }
)

# The input shape per verb, which the front door binds and refuses against. A prompt is
# optional because this family has a sensible default for one; an image never is.
INPUTS = {"run": ("prompt*",), "benchmark": ("prompt*",)}


#: What a tokenizer decodes the leading bytes of a multi-token character to, until the token
#: completing it lands. The resolved character REPLACES these rather than extending them --
#: Domyn-Small-v1.0 spells `🫠` over four tokens and yields `你好`, `你好�`, `你好��`,
#: `你好���`, `你好🫠` -- so a streamed delta measured against one prints the placeholder and
#: never the character. Held back until it resolves; see the `run` verb's printer.
_UNRESOLVED = "�"

# Defaults for --eval. wikitext is a rolling log-likelihood over plain text, so it needs no
# few-shot setup and stays meaningful at any compiled context length.
EVAL_TASKS = ("wikitext",)
# The two legs a score can be taken on: the fp reference, and the compiled model on the
# device. With neither named, --eval runs both, unless the model's card names an `EVAL_ENGINE`.
EVAL_ENGINES = ("host", "aipu")


def default_output_dir(model_tag: str) -> Path:
    return Path("build") / model_tag / "axscript"


def weights_dir(tag: str, package, weights: str | None) -> Path:
    """The default directory of a build from `weights`: the shipped one only for the card's own."""
    base = default_output_dir(tag)
    return weights_output_dir(base, weights, package.make_config(base).repo_id)


def _with_device_head(config, flag: bool | None):
    """`config` with the lm_head placed as `python -m model_axscript.llm.build` places it, so the
    two build commands make the same artifact for one model: the card leaves the field at the
    host head (its goldens were measured there), --device-lm-head / --no-device-lm-head decides
    when typed, and otherwise the implementation's device head is used where it provides one
    and the build compiles a decode graph for it."""
    # Imported here because `get_implementation` loads the kernels.
    from model_axscript.llm.build import resolve_device_lm_head
    from model_axscript.llm.implementation import get_implementation

    impl = get_implementation(config.implementation)
    return dataclasses.replace(
        config, device_lm_head=resolve_device_lm_head(flag, impl, config.phases)
    )


def _config(package, output_dir: Path, args, reused_checkpoint: str | None = None):
    """The model's own configuration, with the per-build overrides the caller named applied.

    Applied here rather than passed into `make_config`, so a model declares one factory and
    the overrides mean the same thing for every model in the family. `--seq-len` is the
    compiled capacity, which the artifact contract still refuses if the model has not
    measured it, so an unmeasured value fails by name rather than as a device hang.

    `reused_checkpoint` is the checkpoint an artifact that is NOT being rebuilt was compiled
    from (see `_reused_checkpoint`); given, it wins over the card's, because what is loaded
    is that artifact and not what the card would build today.
    """
    config = package.make_config(output_dir, cal_device=args.cal_device)
    # The card's per-generation fields first, so every flag the caller typed below wins and
    # they win over every default derived here.
    overrides = (
        dict(config.generation_overrides.get(str(args.generation).upper(), {}))
        if args.generation is not None
        else {}
    )
    if args.num_cal is not None:
        overrides["calib_budget"] = args.num_cal
    if clip_down_proj_request(args) is not None:
        overrides["clip_down_proj"] = clip_down_proj_request(args)
    if two_plane_softmax_request(args) is not None:
        overrides["two_plane_softmax"] = two_plane_softmax_request(args)
    if per_token_down_proj_request(args) is not None:
        overrides["per_token_down_proj"] = per_token_down_proj_request(args)
    # getattr: the parsed namespace has it, a hand-built one need not.
    if getattr(args, "cal_threads", None) is not None:
        overrides["cal_threads"] = args.cal_threads
    if reused_checkpoint or args.weights:
        # `repo_id` IS the weights source: everywhere in HuggingFace a hub id and a local
        # directory are the same call, and `checkpoint.repo_file` already takes either. So a
        # customer's own checkpoint is this flag, not an edit to the card. One branch for the
        # two, because `_reused_checkpoint` has already refused a pair that disagrees.
        overrides["repo_id"] = reused_checkpoint or args.weights
    if args.calibration is not None:
        # One source, the caller's, replacing the card's mix rather than joining it: a build
        # that quietly kept a share of WikiText would report scales the caller did not ask
        # for. The count comes from --num-cal, or the source's default budget.
        overrides["calib_sources"] = ((args.calibration, args.num_cal or 1024),)
    if args.seq_len is not None:
        overrides["context_len"] = args.seq_len
        # A card's ladder is stated for its own context_len, so a build at another one moves
        # it along: the card's rungs below --seq-len, then --seq-len. A typed
        # --context-buckets is the caller's own ladder and is checked as given, below.
        if not args.context_buckets and getattr(config, "context_buckets", None) is not None:
            overrides["context_buckets"] = config.context_buckets_for(args.seq_len)
    if args.chunk_len is not None:
        # The prefill graph's query width. Recorded in pipeline.json, which the run path
        # follows (`_compiled_run_config`), so it only ever shapes a build. The card's
        # per-context `chunk_lens` table would win over `chunk_len` (see config), so it
        # is cleared: one explicit width at every size.
        overrides["chunk_len"] = args.chunk_len
        overrides["chunk_lens"] = None
    if args.context_buckets:
        overrides["context_buckets"] = args.context_buckets
    if args.no_bucket_prefill:
        overrides["bucket_prefill"] = False
    if args.generation is not None:
        # Already validated in `run`, before anything was built.
        generation = str(args.generation).upper()
        overrides["generation"] = generation
        if args.num_cores is None and "num_cores" not in overrides:
            # The core count follows the generation, so the pair cannot be set half-way. A
            # model bakes in the count for the part it ships on, so overriding the generation
            # alone would otherwise build for Europa across an Omega-sized 4 cores and label
            # the artifact EUROPA -- a claim about the part that the binary does not meet.
            # `--num-cores` and a card override still win, for a build that deliberately
            # leaves cores free for another workload.
            overrides["num_cores"] = CORES_PER_GENERATION[generation]
    if args.num_cores is not None:
        overrides["num_cores"] = args.num_cores
    if getattr(args, "target_control_ir", False):
        overrides["target_control_ir"] = True
    if args.batch_size is not None:
        # A symmetric (non-split) build: sets both, so a --prefill-batch-size /
        # --decode-batch-size given alongside it below still wins for that graph only.
        overrides["prefill_batch_size"] = args.batch_size
        overrides["decode_batch_size"] = args.batch_size
    if args.prefill_batch_size is not None:
        overrides["prefill_batch_size"] = args.prefill_batch_size
    if args.decode_batch_size is not None:
        # Baked into every graph's IO, so the driver has to be given the same number the
        # build was: `run_batch_generation` refuses a mismatch rather than following the
        # artifact. Both sides read it from here, so they cannot disagree.
        overrides["decode_batch_size"] = args.decode_batch_size
    # Given alone (no --batch-size), either one means a symmetric (non-split) build: mirror
    # it onto its pair so a caller naming only one flag still gets a symmetric build. Only a
    # typed flag mirrors; a card override is a value, not a request to mirror.
    if args.batch_size is None:
        if args.prefill_batch_size is not None and args.decode_batch_size is None:
            overrides["decode_batch_size"] = args.prefill_batch_size
        elif args.decode_batch_size is not None and args.prefill_batch_size is None:
            overrides["prefill_batch_size"] = args.decode_batch_size
    config = dataclasses.replace(config, **overrides) if overrides else config
    batched = getattr(config, "prefill_batch_size", 1) != 1
    if batched and getattr(config, "implementation", None) is not None:
        # Before calibration, as `fit_prefill_chunk` below: the compile would refuse the same
        # batch once the model was quantized. Batch 1 imports nothing (see below).
        from ..implementation import batch_refusal, get_implementation

        refusal = batch_refusal(
            get_implementation(config.implementation),
            config.prefill_batch_size,
            getattr(config, "decode_batch_size", 1),
        )
        if refusal:
            raise SystemExit(refusal)
    if args.chunk_len is None and batched and getattr(config, "implementation", None) is not None:
        # A typed --chunk-len is the caller's statement; otherwise a batched prefill keeps to
        # the rows one call holds. Batch 1 imports nothing: the implementation module pulls in
        # numpy, which the zoo's numpy-free lane (and a plain `run`) must not need here.
        from ..implementation import fit_prefill_chunk

        try:
            config = fit_prefill_chunk(config)
        except ValueError as error:
            raise SystemExit(f"{error}: build with a smaller --batch-size") from error
    if config.chunk_len is not None and config.chunk_len > config.context_len:
        raise SystemExit(
            f"--chunk-len {config.chunk_len} exceeds the context length {config.context_len}: "
            f"a prefill chunk cannot be wider than the cache it writes into"
        )
    # A ladder of two or more is validated by the config itself, but a single entry is always
    # re-derived as (context_len,) there (that is what keeps a `--seq-len` replace from
    # carrying the old length's bucket forward), so a stated one would be silently dropped.
    stated = overrides.get("context_buckets")
    if stated is not None and config.resolved_context_buckets != stated:
        raise SystemExit(
            f"--context-buckets {','.join(map(str, stated))} does not end at the context "
            f"length {config.context_len}: a ladder's widest bucket is the full context, so a "
            f"single bucket can only be {config.context_len} itself. To narrow the context, "
            f"pass --seq-len; to add a shorter span, list both, e.g. "
            f"{stated[0]},{config.context_len}"
        )
    return config


def _with_built_batch(config, pipeline: dict | None, args):
    """`config` driving the artifact's own batches, when the caller typed no batch flag.

    The batch is compiled into every graph, so a reading verb over a batch-N artifact has N
    lanes whatever the card's default says; asking the caller to repeat it (`--decode-batch-size
    N` on every `run`) only made `run --prompt A --prompt B` refuse a second prompt the
    artifact has room for. The lanes the prompts leave free are fillers whose answers are
    dropped, so nothing comes back that was not asked for. A split artifact (prefill 1, decode
    N) is followed the same way: its N rows each take one prompt (see
    SplitBatchDriver.generate_token_ids). A typed flag is the caller's statement and is still
    checked against the artifact by the driver.
    """
    typed = (args.batch_size, args.prefill_batch_size, args.decode_batch_size)
    if pipeline is None or any(flag is not None for flag in typed):
        return config
    decode = int(pipeline.get("decode_batch_size") or pipeline.get("batch_size") or 1)
    prefill = int(pipeline.get("prefill_batch_size") or decode)
    asked = (getattr(config, "prefill_batch_size", 1), getattr(config, "decode_batch_size", 1))
    # Only a batch that differs changes the config: a batch-1 artifact under a batch-1 card is
    # left exactly as the card made it (a model package may hand back any config object).
    if (prefill, decode) == asked:
        return config
    return dataclasses.replace(config, prefill_batch_size=prefill, decode_batch_size=decode)


def _reused_checkpoint(output_dir: Path, verb: str, weights) -> str | None:
    """The checkpoint an artifact this call will NOT rebuild was made from, or None.

    A `run`, `benchmark` or `eval` over an existing directory has to tokenize with the
    checkpoint that directory was compiled from: the card's default describes what a build
    WOULD use, and `--weights` is precisely the case where the two differ, so taking the
    config's would decode a customer's model with our vocabulary and report it as a result.
    None means there is nothing built here to read a checkpoint off, or nothing recorded it.

    A `--weights` that disagrees is refused rather than ignored, the same rule the VLM entry
    applies to a `--seq-len` against a built artifact: both are compiled in, and honouring
    the old artifact would hand back a number measured on weights nobody asked about. The
    read and the refusal text come from the artifact contract, which both families share.
    """
    if verb == "build":
        return None
    conflict = checkpoint_conflict(output_dir, weights)
    if conflict:
        raise SystemExit(conflict)
    return artifact_checkpoint(output_dir)


def _built_pipeline(tag: str, output_dir: Path, package) -> dict:
    """The `pipeline.json` of the artifact a reading verb uses, refusing none or another model's."""
    if not (output_dir / "model.json").is_file():
        raise SystemExit(not_built(tag, output_dir))
    pipeline = json.loads((output_dir / "pipeline.json").read_text())
    config = package.make_config(output_dir)
    expected = {
        config.implementation,
        *(
            o["implementation"]
            for o in config.generation_overrides.values()
            if "implementation" in o
        ),
    }
    if pipeline.get("implementation", config.implementation) not in expected:
        raise SystemExit(
            f"{output_dir} holds a {pipeline['implementation']} artifact, not {tag} "
            f"({', '.join(sorted(expected))}): pass that model's tag, or another --output-dir"
        )
    return pipeline


def _check_prompts(tokenizer, prompts, context_len: int) -> list[int]:
    """Refuse a prompt that is empty or leaves no room in the context, before the device loads.

    Returns each prompt's length in tokens."""
    lengths = []
    for prompt in prompts:
        if not prompt.strip():
            raise SystemExit("the prompt is empty")
        length = len(tokenizer(prompt).input_ids)
        if length >= context_len:
            raise SystemExit(
                f"the prompt is {length} tokens; the artifact's context holds {context_len}, "
                "including the answer"
            )
        lengths.append(length)
    return lengths


def _flags_that_conflict_with_reuse(args) -> list[str]:
    """The flags a `--quantized-model` build cannot honour.

    `--quantized-model` loads a bundle that was already calibrated; these flags only affect a
    fresh calibration pass, so honouring both would either silently drop them or contradict
    "reuse this bundle as-is". The quant recipe flags (the down_proj clip, two-plane softmax,
    per-token down_proj) are not among them: they choose the recipe build_artifact checks the
    reused bundle against, so they are how a build matches a bundle, and the last two also
    select the kernel.
    """
    conflicting = [
        f"--{flag}"
        for flag, value in (("num-cal", args.num_cal), ("calibration", args.calibration))
        if value is not None
    ]
    if args.cal_device:
        conflicting.append("--cal-device")
    if getattr(args, "cal_threads", None) is not None:
        conflicting.append("--cal-threads")
    return conflicting


def run(tag: str, verb: str, args) -> int:
    """Carry out `verb` for the model `tag` names. Returns a process exit status."""
    # The runtime logs the run banner (device / cores / compiled run size) at INFO; every
    # number printed below is only comparable against another at the same settings, so the
    # banner is part of the output, not debug chatter.
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.prompt_tokens is not None and len(args.prompt_tokens) > 1:
        sizes = ",".join(str(n) for n in args.prompt_tokens)
        raise SystemExit(
            f"error: --prompt-tokens {sizes}: a text model's benchmark times one exact size; a "
            f"list sweeps only on a vision-language benchmark"
        )
    # Refused before anything is imported or compiled -- the mapping is a leaf module, so
    # saying so costs no torch. `GenerationConfig` takes the name as given and the core count
    # is read back only when the artifact is loaded, so a typo would otherwise surface as a
    # KeyError after a multi-minute build.
    if args.generation is not None and str(args.generation).upper() not in CORES_PER_GENERATION:
        raise SystemExit(
            f"unsupported hardware generation {args.generation!r}; supported: "
            f"{', '.join(CORES_PER_GENERATION)}"
        )
    # Compiled in, like the generation: `run` and `benchmark` load whatever is already built,
    # so accepting the flag there would measure an ATEX artifact as if it were ControlIR.
    if getattr(args, "target_control_ir", False) and verb != "build":
        raise SystemExit(
            "--target-ctrl is compiled in: pass it to `build`; `run` and `benchmark` load the "
            "artifact as it was built"
        )
    package = importlib.import_module(registry.package(tag))
    output_dir = args.output_dir or weights_dir(tag, package, args.weights)
    engine = args.engine or getattr(package, "EVAL_ENGINE", None)
    # Only the device leg reads an artifact: `eval --engine host` scores the reference alone.
    reads = verb != "build" and not (verb == "eval" and engine == "host")
    pipeline = _built_pipeline(tag, output_dir, package) if reads else None
    # Read before anything is imported or compiled, so a --weights that cannot be honoured
    # is refused by name rather than after a load.
    reused = _reused_checkpoint(output_dir, verb, args.weights)
    # Deferred so the front door can read VERBS / OPTIONS, and refuse a verb or a flag this
    # family does not have, without paying for torch and the compiler to say so.
    from model_axscript.llm.generate import (
        RuntimeModel,
        benchmark_generation,
        build_artifact,
        run_batch_generation,
    )

    if args.interactive:
        # The REPL is reached rather than reimplemented: one chat loop however a user arrives.
        # Called as the MODULE, never through `llm/cli.py`: that dispatcher is an upstream file
        # we carry for resync parity and do not maintain, so nothing of ours may depend on it.
        # It prints every reply token by token already, so `--stream` alongside it asks for
        # what is about to happen anyway: accepted and unmentioned, rather than refused for a
        # behaviour this branch does honour.
        from model_axscript.llm.chat import main as chat

        # The REPL takes no device: it would pick any healthy one, so a run asked for a
        # NAMED device and silently measured another. Refused by name, per this front
        # door's rule that a flag it cannot honour is not accepted.
        if args.device:
            raise SystemExit(
                "--device is not honoured with --interactive: the chat REPL takes no device "
                "and would reserve whichever one is free. Drop --device, or run the verb "
                "that accepts it."
            )
        # A session takes its turns from the terminal, so a prompt typed on the command line
        # is not its first turn -- it is read by nothing at all. Refused by name for the same
        # reason as the device above: this branch returns before the prompt is ever bound, so
        # unrefused it is silently dropped, and the session that opens looks like one that
        # ignored the question.
        if typed := " ".join(args.inputs.get("prompt", [])):
            raise SystemExit(
                f"--interactive opens a session that reads its turns from the terminal, so "
                f"{typed!r} would go unanswered. Type it at the prompt, or drop "
                f"--interactive to ask it once."
            )
        think = {False: [], True: ["--think"]}.get(args.think, ["--think", args.think])
        cap = [] if args.max_new_tokens is None else ["--max-new-tokens", str(args.max_new_tokens)]
        return chat(["--artifact-dir", str(output_dir), *think, *cap]) or 0

    if verb == "eval":
        if args.engine is not None and args.engine not in EVAL_ENGINES:
            raise SystemExit(
                f"--engine {args.engine!r} is not a leg to score; the legs are "
                f"{', '.join(EVAL_ENGINES)}"
            )
        _score(
            _config(package, output_dir, args, reused),
            output_dir,
            tasks=tuple(args.tasks) if args.tasks else EVAL_TASKS,
            num_eval_samples=args.num_eval_samples,
            engine=engine,
            device=args.device,
        )
        return 0

    if verb == "build":
        if args.quantized_model is not None:
            conflicting = _flags_that_conflict_with_reuse(args)
            if conflicting:
                raise SystemExit(
                    f"{', '.join(conflicting)} has no effect with --quantized-model: "
                    "the quantized bundle is loaded as-is instead of recalibrated. Drop "
                    "--quantized-model to recalibrate, or drop the calibration flags "
                    "to reuse the bundle."
                )
        print(f"[build] {tag} -> {output_dir}")
        config = _with_device_head(_config(package, output_dir, args), args.device_lm_head)
        build_artifact(
            config,
            quantized_model=args.quantized_model,
            save_quantized_model=args.save_quantized_model,
        )
        return 0

    # `load_tokenizer`, not `AutoTokenizer`: it owns the fallback for a checkpoint whose
    # `tokenizer_config.json` names a `tokenizer_class` the pinned transformers cannot
    # import (LFM2.5's `TokenizersBackend`), and it carries `model_input_names` through.
    # `AutoTokenizer.from_pretrained` RAISES for those cards, so a model that builds
    # would not run. Same reason the build and eval paths use it.
    from ..generate import load_tokenizer

    # Config first: the seed prompt is one of the things a model declares
    # (`GenerationConfig.prompt`), so it cannot be resolved before the config exists.
    config = _with_built_batch(_config(package, output_dir, args, reused), pipeline, args)
    if args.max_new_tokens is not None or args.ignore_eos:
        config = dataclasses.replace(
            config,
            max_new_tokens=(
                config.max_new_tokens if args.max_new_tokens is None else args.max_new_tokens
            ),
            ignore_eos=args.ignore_eos,
        )
    prompt = " ".join(args.inputs["prompt"]) or config.prompt
    if verb == "run":
        # The positional words are one prompt; `--prompt`, repeated, is one prompt per lane.
        # The front door has already refused the two together, so this is an either/or.
        prompts = list(args.prompt) if args.prompt else [prompt]
        # Refused here, before the tokenizer loads and the device is reserved: `BatchLayout`
        # would refuse the same thing, but only once the runtime is up. `decode_batch_size` is
        # the driver's own knob (`_check_batch_match` makes the artifact agree with it), so it
        # is the count to check against. Fewer prompts than lanes is fine: the spare lanes are
        # fillers whose output is discarded, which is how a plain `run` drives a batched
        # artifact as a batch of one.
        if len(prompts) > config.decode_batch_size:
            raise SystemExit(
                f"{len(prompts)} prompts were given, but the artifact has "
                f"{config.decode_batch_size} lane{'s' if config.decode_batch_size != 1 else ''}: "
                f"drop some, or build and run with --decode-batch-size {len(prompts)}"
            )
    tokenizer = load_tokenizer(config.repo_id)
    context_len = int(pipeline["context_len"])
    if args.prompt_tokens is not None:
        prompt = fixed_length_prompt(tokenizer, config.prompt, args.prompt_tokens[0])
        prompt_tokens = len(prompt)
    else:
        lengths = _check_prompts(tokenizer, prompts if verb == "run" else [prompt], context_len)
        prompt_tokens = lengths[0]
    # Refused here, before the device is reserved: an exact answer that does not fit would be
    # cut short by the cache, and the run would time a size nobody asked for.
    if args.prompt_tokens is not None or args.ignore_eos:
        refused = size_refusal(
            prompt_tokens,
            config.max_new_tokens,
            context_len,
            ignore_eos=args.ignore_eos,
            largest_context=max(config.supported_context_lens),
        )
        if refused:
            raise SystemExit(f"error: {refused}")
    runtime = RuntimeModel(output_dir / "model.json", device=args.device)
    if verb == "run":
        texts = [""] * len(prompts)
        printed = ""
        # Several lanes decode in lockstep, so their tokens cannot be interleaved on one
        # terminal readably: only a single answer streams, and a batch prints once it ends.
        stream = args.stream and len(prompts) == 1
        answer = run_batch_generation(runtime, tokenizer, output_dir, prompts, config)

        def close_off_answer() -> None:
            """Print what the answer turned out to be, however the loop below ended.

            Streaming has already printed every token that resolved, so what is left is
            whatever is still held back -- a character the answer stopped in the middle of --
            and the newline the answer does not carry; otherwise the whole answer prints here.
            Both spellings therefore leave the same text behind, interrupted or not.
            """
            if len(prompts) == 1:
                print(texts[0][len(printed) :] if stream else texts[0])
                return
            # Several lanes: each answer is labelled with the prompt it answers, because the
            # lanes decode in lockstep and nothing else says which output was which.
            for i, (one, text) in enumerate(zip(prompts, texts), start=1):
                print(f"--- [{i}/{len(prompts)}] {one}")
                print(text)

        try:
            for texts in answer:
                if stream:
                    # The generator yields the whole answer SO FAR, so what is new is the tail
                    # past what was already printed. A character spelled over several tokens
                    # decodes as U+FFFD until its last token lands, and is then REPLACED rather
                    # than extended, so an unresolved tail is held back instead of printed.
                    ready = texts[0].rstrip(_UNRESOLVED)
                    print(ready[len(printed) :], end="", flush=True)
                    printed = ready
        except KeyboardInterrupt:
            # Ctrl-C is how a long answer is cut short, so what was generated before it
            # stands: it is closed off exactly as a finished answer is, rather than lost, and
            # the streamed line is terminated by the code that half-wrote it. `close()` ends
            # the generator at its yield instead of leaving a device call to the collector.
            # The interrupt itself becomes an exit status at the door, which owns that.
            answer.close()
            close_off_answer()
            raise
        close_off_answer()
        return 0
    metrics = benchmark_generation(runtime, tokenizer, output_dir, prompt, config)
    line = (
        f"prompt_tokens {prompt_tokens}  "
        f"ttft_s {metrics['ttft_s']:.3f}  "
        f"decode_tok_per_s {metrics['decode_tok_per_s']:.2f}  "
        f"generated_tokens {metrics['tokens']}"
    )
    if metrics.get("prefill_s"):
        # The prefill's own split: the "device" part is the host clock around each prefill
        # dispatch, so it holds the input and output transfers as well as the kernels.
        line += (
            f"  prefill_s {metrics['prefill_s']:.3f}  "
            f"prefill_device_s {metrics['prefill_device_s']:.3f}  "
            f"prefill_prep_s {metrics['prefill_prep_s']:.3f}  "
            f"prefill_lm_head_s {metrics['prefill_host_s']:.3f}  "
            f"prefill_dispatches {metrics['prefill_dispatches']}  "
            f"prefill_rows {metrics['prefill_rows']}"
        )
    if metrics["batch_size"] > 1:
        # Every lane carried the prompt, so the per-slot figures above are one lane's and
        # these are the batch's (see benchmark_generation).
        line += (
            f"  (per slot)  batch_size {metrics['batch_size']}  "
            f"aggregate_decode_tok_per_s {metrics['aggregate_decode_tok_per_s']:.2f}  "
            f"aggregate_generated_tokens {metrics['aggregate_tokens']}"
        )
    print(line)
    return 0


def _score(config, artifact_dir: Path, *, tasks, num_eval_samples, engine, device=None) -> None:
    """Score accuracy through the same driver the zoo uses, and print the rows.

    Deliberately not a local implementation. A number taken here goes through the driver
    `axzoo eval` uses, so it is comparable with the number taken by tag. A second driver
    would make two numbers that agree only by coincidence.

    The zoo import is function-local: nothing else in this tree depends on it, so a missing
    install fails here, naming what to install, rather than breaking every other entry path.
    """
    try:
        from axelera.zoo.build.config import LlmEvalConfig
        from axelera.zoo.eval.llm_runner import axscript_target_for, run_llm_eval
    except ImportError as error:
        raise SystemExit(
            "--eval scores through the shared zoo eval driver; install `axelera-zoo[llm]`."
        ) from error

    # The capacity comes from the artifact, the same source the driver reads for the other
    # backend, so an entry scores against what THIS directory was built at rather than what
    # the config declares; a context sweep compiles other lengths under the same config.
    result = run_llm_eval(
        axscript_target_for(config, artifact_dir, device=device),
        LlmEvalConfig(tasks=tuple(tasks)),
        engine_override=engine,
        num_eval_samples=num_eval_samples,
    )
    print(f"engines: {', '.join(result.engines)}   max_length: {result.max_length}")
    for row in result.rows:
        scores = "  ".join(f"{p}={row.scores.get(p, float('nan')):.4f}" for p in result.engines)
        delta = "" if row.delta is None else f"  delta={row.delta:+.4f}"
        print(f"  {row.task:<24} {row.metric:<20} {scores}{delta}")
