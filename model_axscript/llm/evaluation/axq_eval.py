# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""`llm axq-eval` -- score a model in bf16, then again under the AxQ mixed format.

Runs as three phases, each in its own memory-capped process, because a 27B does not fit
in one:

    baseline   load bf16, score it, calibrate, write the SmoothQuant factors
    quantize   stream the checkpoint through the AxQ encoder into a new checkpoint
    score      load that, put it in AxQ mode, score it, print the comparison

    python -m model_axscript.llm.evaluation.axq_eval all \\
        --repo-id Qwen/Qwen3.8-27B --work /scratch/axq-27b

The work directory is the interface between them, so any phase can be re-run alone::

    work/plan.json               repo, architecture, the format per module, size report
    work/baseline.json           bf16 perplexity and per-token logprobs
    work/axq_smooth.safetensors  the SmoothQuant factors, unfolded
    work/model/                  the quantized checkpoint, plus axq.json describing it
    work/result.json             the comparison

``plan.json`` carries an explicit ``{module path: format}`` map rather than the policy
regexes. A policy is resolved against the MODEL, where it only ever matches a
``QuantLinear``; re-resolving the same regexes against checkpoint keys quantizes things
the model would not (a catch-all rule catches ``embed_tokens``). Resolving it once and
passing the answer along is what keeps the streaming encoder and the in-process one
doing the same thing.

WHY PHASES
==========
The single-process version of this took the 62 GB host down. The immediate cause was not
a phase at all: with no ``--arch``, ``regression._architecture_for`` resolved the 27B to
``qwen3.5`` -- the two share ``model_type: qwen3_5`` -- and that architecture's
``load_pretrained`` is the eager fp32 one, 108 GB of model plus a same-size staging copy.
``--arch`` now defaults to ``qwen3.8`` and a 32-bit load is refused outright.

The phases are what make the rest of it fit once the load is right. A single process
still made ~31 full traversals of 54 GB (one per calibration window, sixteen for the
before/after generation samples) and still ended holding ~51 GB of anonymous memory,
because fake quantization rewrites the weights in place and they stay bf16 -- quantizing
does not shrink the torch model. So calibration windows are STACKED into one forward, the
sample is gone, and the encoder streams over the checkpoint instead of over a loaded
model. No phase now holds more than a couple of GB beyond the mapping.

THE MEMORY CAP IS ON BY DEFAULT
===============================
Each phase re-execs itself under a systemd scope with ``MemoryMax``. Without it the
failure mode is not an OOM kill -- the model's pages are file-backed and therefore
reclaimable, so the kernel evicts and re-reads them off disk forever and the machine
livelocks. Inside a cgroup that reclaim pressure is contained and an overrun kills the
phase instead of the host. ``--no-guard`` opts out; ``--memory-max`` sets the cap.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

#: The production calibration mix (see _shared/config.py). AxQ needs far less from it
#: than W8A8 does: activations are quantized per row at runtime, so nothing here sets an
#: activation scale -- the only consumer is SmoothQuant's per-input-channel abs-max, and
#: what that needs is the outlier channel INDICES, which are stable across corpora.
DEFAULT_CALIB_MIX = (
    ("wikitext", 1024),
    ("gsm8k", 1024),
    ("humaneval", 164),
    ("mmlu", 1024),
)
GUARD_ENV = "AXQ_GUARDED"
MODULE = "model_axscript.llm.evaluation.axq_eval"

#: glibc raises its mmap threshold adaptively once it sees large blocks freed, after
#: which they come from a per-thread arena and are never returned to the OS. A decoder
#: forward frees a few hundred MB per layer across twelve threads, so on a 64-layer model
#: that alone grew this process to 37 GB of anonymous memory -- enough to take the host
#: down before the cap existed. Pinning the threshold keeps large blocks on mmap, where
#: free() really does return them. Must be set before the process starts; glibc reads
#: them at startup, so putting them in os.environ from Python is too late.
#: PYTHONUNBUFFERED belongs with them: a phase that hits the cap dies by SIGKILL, which
#: discards a buffered stdout entirely -- the first time that happened the log was empty
#: and there was nothing to say WHICH step had grown.
PHASE_ENV = {
    "MALLOC_MMAP_THRESHOLD_": "131072",
    "MALLOC_TRIM_THRESHOLD_": "131072",
    "MALLOC_ARENA_MAX": "2",
    "PYTHONUNBUFFERED": "1",
}


# ----- CLI ---------------------------------------------------------------------------


DEFAULT_MEMORY_MAX = "44G"


def _guard_options() -> argparse.ArgumentParser:
    """The cap flags, on a parent parser so they are accepted before OR after the
    subcommand -- ``--memory-max`` is the flag most likely to be typed in the wrong
    place, and it is the one that must not be silently dropped."""
    g = argparse.ArgumentParser(add_help=False)
    g.add_argument(
        "--memory-max",
        default=argparse.SUPPRESS,
        help=f"systemd MemoryMax for each phase (default {DEFAULT_MEMORY_MAX})",
    )
    g.add_argument(
        "--no-guard",
        action="store_true",
        default=argparse.SUPPRESS,
        help="run without the memory cgroup. An overrun then takes the HOST down, not "
        "the process -- see the module docstring",
    )
    return g


def _parser() -> argparse.ArgumentParser:
    guard = _guard_options()
    p = argparse.ArgumentParser(
        prog="python -m " + MODULE,
        description="Score a model in bf16 and again under the AxQ mixed format.",
        parents=[guard],
    )
    sub = p.add_subparsers(dest="phase", required=True)

    def common(sp):
        sp.add_argument("--work", required=True, help="working directory for this run")
        return sp

    run_opts = argparse.ArgumentParser(add_help=False)
    run_opts.add_argument("--repo-id", default="Qwen/Qwen3.8-27B")
    run_opts.add_argument(
        "--arch",
        default="qwen3.8",
        help="registered architecture. Defaults to qwen3.8, which is the one carrying "
        "AxQ's loading defaults (memory-mapped, bf16, every projection quantizable). It "
        "cannot be inferred: Qwen3.5 and Qwen3.8 share model_type qwen3_5, so detecting "
        "it from the config picks qwen3.5, whose load_pretrained is an eager fp32 one -- "
        "108 GB at 27B, plus a staging copy",
    )
    run_opts.add_argument("--context-len", type=int, default=1024)
    run_opts.add_argument("--no-smooth", action="store_true", help="drop _S from the policy")
    run_opts.add_argument("--uniform", default=None, help="one format everywhere, e.g. AxQ4_H")
    run_opts.add_argument("--smooth-alpha", type=float, default=0.8)
    run_opts.add_argument("--calib-budget", type=int, default=8)
    run_opts.add_argument("--calib-window", type=int, default=512)
    run_opts.add_argument(
        "--calib-batch",
        type=int,
        default=8,
        help="windows per forward. Each forward is a full traversal of the weights, so "
        "on a large model this is the difference between one pass and a dozen",
    )
    run_opts.add_argument(
        "--embed",
        default=None,
        help="also quantize the token embedding, e.g. AxQ4. It is a gather, not a matmul, "
        "so it takes no rotation and no smoothing -- and wants none: the 27B table has "
        "kurtosis 3.4, where _H is worth 0.017 points. Off by default because the saving "
        "is in the packed artifact (the host keeps this table in fp16), not in the device "
        "weights or in this process",
    )
    run_opts.add_argument(
        "--attention",
        default=None,
        help="also quantize the attention interior, e.g. AxQ8 or AxQ8_H. Q/K/P/V are all "
        "activations, so this is int8 throughout -- there is no int4 activation format. "
        "Off by default, which means the reported perplexity has the attention interior "
        "in FP while the device keeps an int8 KV cache",
    )
    run_opts.add_argument(
        "--calib-align",
        type=int,
        default=128,
        help="truncate each calibration window down to a multiple of this, so ragged "
        "chat-templated windows collapse into a few stackable lengths. Without it a mixed "
        "calibration is dozens of separate forwards, each a full traversal of the weights",
    )
    run_opts.add_argument(
        "--calib-sources",
        default=None,
        help="comma-separated subset of the standard mix (e.g. 'wikitext'). One source "
        "of uniform windows stacks into a single forward",
    )

    common(sub.add_parser("baseline", parents=[guard, run_opts], help="bf16 score + calibration"))
    q = common(
        sub.add_parser(
            "quantize", parents=[guard], help="stream the checkpoint through the encoder"
        )
    )
    q.add_argument("--band-elems", type=int, default=1 << 23)
    common(sub.add_parser("score", parents=[guard], help="score the quantized checkpoint"))
    common(
        sub.add_parser(
            "all", parents=[guard, run_opts], help="run the three phases as separate processes"
        )
    )
    return p


def _guard(args, argv) -> None:
    """Re-exec this phase inside a memory-capped systemd scope."""
    if args.no_guard or os.environ.get(GUARD_ENV):
        return
    if shutil.which("systemd-run") is None:
        raise SystemExit(
            "systemd-run not found, so the memory cap cannot be applied. Pass --no-guard "
            "if you accept that an overrun livelocks the host rather than failing."
        )
    env = [f"{k}={v}" for k, v in PHASE_ENV.items()]
    os.execvp(
        "systemd-run",
        [
            "systemd-run",
            "--scope",
            "--user",
            "--quiet",
            "-p",
            f"MemoryMax={args.memory_max}",
            "-p",
            "MemorySwapMax=0",
            "--",
            "env",
            f"{GUARD_ENV}=1",
            *env,
            sys.executable,
            "-m",
            MODULE,
            *argv,
        ],
    )


# ----- shared helpers ----------------------------------------------------------------


def _score(model, tok, context_len, chunk: int = 256):
    """Perplexity + per-token logprobs over the regression corpus, one window.

    Same definition as ``regression.score_corpus``, with the log_softmax taken a few
    hundred positions at a time: at a 248k vocabulary the one-shot form holds two fp32
    copies of the whole [seq, V] table, 2 GB at seq 1024.
    """
    import numpy as np
    import torch

    from .regression import load_corpus

    ids = tok(load_corpus(), return_tensors="pt").input_ids[0][:context_len]
    with torch.no_grad():
        logits = model(ids.unsqueeze(0))[0]
    logprobs = torch.empty(len(ids) - 1)
    for lo in range(0, len(ids) - 1, chunk):
        hi = min(lo + chunk, len(ids) - 1)
        logp = torch.log_softmax(logits[lo:hi].float(), dim=-1)
        logprobs[lo:hi] = logp[torch.arange(hi - lo), ids[lo + 1 : hi + 1]]
    return {
        "ppl": float(np.exp(-logprobs.mean().item())),
        "corpus_token_logprobs": logprobs.tolist(),
    }


def _print_table(rows, title):
    width = max(len(r[0]) for r in rows)
    print(f"\n{title}")
    for name, value in rows:
        print(f"  {name:<{width}}  {value}")


def _plan(work) -> dict:
    with open(Path(work) / "plan.json") as f:
        return json.load(f)


def _text_tower_view(repo_id):
    """(key_to_path, key_filter) for a checkpoint, detected rather than assumed.

    The Qwen3.5 releases are VLMs: the text tower sits under ``model.language_model.``
    with the head above it, and the vision and MTP towers have to be dropped. This is the
    same filter AND the same rename that ``from_pretrained`` applies -- the module paths
    the encoder looks up have to be the ones the model reports, and merely stripping the
    prefix rather than renaming it to ``model.`` silently matches nothing. A plain decoder
    checkpoint has neither, so nothing is renamed or filtered.
    """
    from ..checkpoint import repo_file

    prefix = "model.language_model."
    index = repo_file(repo_id, "model.safetensors.index.json", optional=True)
    if index is not None:
        with open(index) as f:
            keys = json.load(f)["weight_map"]
        if any(k.startswith(prefix) for k in keys):

            def to_path(key):
                if key.startswith(prefix):
                    key = "model." + key[len(prefix) :]
                return key.removesuffix(".weight")

            return to_path, lambda k: k.startswith(prefix) or k == "lm_head.weight"
    return (lambda k: k.removesuffix(".weight")), None


# ----- phases ------------------------------------------------------------------------


def baseline(args) -> int:
    import torch

    from ..axq import (
        AxQFormat,
        AxQPolicy,
        collect_smooth_scales,
        convert_attention_to_axq,
        convert_to_axq,
        size_report,
        validate_groups,
    )
    from ..generate import load_tokenizer
    from ..models.architecture import get_architecture
    from ..models.qwen3_5.qwen3_5 import smoothquant_groups
    from ..models.qwen3_8.qwen3_8 import axq_policy

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    rules = [(r".", args.uniform)] if args.uniform else axq_policy(smooth=not args.no_smooth).spec

    tok = load_tokenizer(args.repo_id)
    t0 = time.time()
    arch = get_architecture(args.arch)
    model = arch.load_pretrained(
        args.repo_id, **({"quantize_attention": True} if args.attention else {})
    )
    dtype = next(model.parameters()).dtype
    print(f"loaded {args.repo_id} ({arch.name}, {dtype}) in {time.time() - t0:.1f}s", flush=True)
    if dtype not in (torch.bfloat16, torch.float16):
        raise SystemExit(
            f"{arch.name} loaded this model as {dtype}, not a 16-bit one -- that is the "
            "eager path, which allocates the whole model and then a full-size staging "
            "copy of it (216 GB at 27B). Use --arch qwen3.8."
        )

    if args.attention:
        sites = convert_attention_to_axq(model, args.attention)
        print(f"attention interior -> {args.attention} on {len(sites)} sites")
    if model.config.tie_word_embeddings:
        # A tied head has no weight of its own in the checkpoint, and from_pretrained
        # re-ties it after loading -- so a quantized copy written by the encoder would be
        # overwritten by the embedding table on the way back in. Leave it float rather
        # than pretend. (Qwen3.5-2B is tied; the 9B and 27B are not.)
        rules = [(r"^lm_head$", None), *rules]
        print("checkpoint ties lm_head to the embedding: leaving the head in float")
    policy = AxQPolicy(rules)

    formats = convert_to_axq(model, policy)
    if args.embed:
        embeddings = [
            name for name, m in model.named_modules() if isinstance(m, torch.nn.Embedding)
        ]
        if len(embeddings) != 1:
            raise SystemExit(f"--embed needs exactly one nn.Embedding, found {embeddings}")
        if model.config.tie_word_embeddings:
            raise SystemExit(
                "--embed on a tied checkpoint would quantize the lm_head too, through the "
                "shared parameter. Untie it or drop --embed."
            )
        # No AxQEmbedding module: a gather has no activation-side contract to restore, so
        # quantizing the table on disk is the whole change. convert_to_axq only walks
        # QuantLinear, which is why this is added to the map by hand.
        formats[embeddings[0]] = AxQFormat.parse(args.embed)
        print(f"quantizing {embeddings[0]} as {args.embed}")
    unconverted = [
        name
        for name, module in model.named_modules()
        if policy.for_name(name) is not None
        and name not in formats
        and isinstance(module, torch.nn.Linear)
    ]
    if unconverted:
        raise SystemExit(
            f"the policy names {unconverted[:4]} but they are plain nn.Linear, so AxQ "
            "cannot convert them. The architecture's load_pretrained has to make every "
            "projection a QuantLinear; --arch qwen3.8 does."
        )
    validate_groups(model, smoothquant_groups(model))
    plan = size_report(model, formats)
    bf16_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
    _print_table(
        [
            (fmt, f"{v['params'] / 1e9:8.3f} G params  {v['MB']:9.1f} MB")
            for fmt, v in plan["by_format"].items()
        ]
        + [
            (
                "TOTAL",
                f"{plan['params'] / 1e9:8.3f} G params  {plan['MB']:9.1f} MB"
                + f"   ({plan['bpw']:.2f} bpw, bf16 is {bf16_mb:.0f} MB)",
            )
        ],
        "planned AxQ mix",
    )

    t0 = time.time()
    scores = _score(model, tok, args.context_len)
    print(f"\nbf16 perplexity {scores['ppl']:.4f}   ({time.time() - t0:.1f}s)", flush=True)

    scales = {}
    if policy.needs_smoothing():
        from ..calibration import build_calibration, distribute_budget
        from ..quant import QuantMode, calibrate, set_quant_mode

        mix = DEFAULT_CALIB_MIX
        if args.calib_sources:
            wanted = set(args.calib_sources.split(","))
            mix = tuple((n, w) for n, w in mix if n in wanted) or DEFAULT_CALIB_MIX
        t0 = time.time()
        samples = build_calibration(
            distribute_budget(args.calib_budget, mix), tok, args.calib_window
        )
        # Stack equal-length windows: every forward is a full traversal of the weights.
        # Chat-templated windows come out ragged, so round each length DOWN to a multiple
        # of --calib-align first; a few hundred tokens off the end of a sample changes
        # nothing about its per-channel statistics, and it turns dozens of forwards into
        # a handful.
        by_len: dict[int, list] = {}
        for sample in samples:
            n = sample.shape[-1] // args.calib_align * args.calib_align
            if n:
                by_len.setdefault(n, []).append(sample[..., :n])
        batches = [
            torch.cat(group[i : i + args.calib_batch], dim=0)
            for group in by_len.values()
            for i in range(0, len(group), args.calib_batch)
        ]
        tokens = sum(b.numel() for b in batches)
        print(
            f"{len(samples)} windows -> {len(batches)} forwards, {tokens:,} tokens "
            f"({time.time() - t0:.1f}s to build)",
            flush=True,
        )

        t0 = time.time()
        calibrate(model, batches)
        set_quant_mode(model, QuantMode.DISABLED)
        scales = collect_smooth_scales(model, smoothquant_groups(model), alpha=args.smooth_alpha)
        print(f"calibrated {len(scales)} smoothing factors in {time.time() - t0:.1f}s", flush=True)
        from safetensors.torch import save_file

        save_file(
            {k: v.contiguous() for k, v in scales.items()}, str(work / "axq_smooth.safetensors")
        )

    with open(work / "plan.json", "w") as f:
        json.dump(
            {
                "repo_id": args.repo_id,
                "arch": arch.name,
                "policy": policy.spec,
                "formats": {k: v.name for k, v in formats.items()},
                "attention": args.attention,
                "context_len": args.context_len,
                "size": plan,
                "bf16_MB": bf16_mb,
            },
            f,
            indent=1,
        )
    with open(work / "baseline.json", "w") as f:
        json.dump(scores, f)
    print(
        f"\nwrote {work}/plan.json, baseline.json" + (", axq_smooth.safetensors" if scales else "")
    )
    return 0


def quantize(args) -> int:
    from ..axq import quantize_checkpoint

    work = Path(args.work)
    plan = _plan(work)
    formats = plan["formats"]

    scales = {}
    smooth_path = work / "axq_smooth.safetensors"
    if smooth_path.exists():
        from safetensors.torch import load_file

        scales = load_file(str(smooth_path))

    key_to_path, keep = _text_tower_view(plan["repo_id"])

    def progress(done, path, fmt, err):
        print(f"  [{done:4d}] {path} -> {fmt}  {100 * err:.2f}%", flush=True)

    t0 = time.time()
    errors = quantize_checkpoint(
        plan["repo_id"],
        str(work / "model"),
        formats,
        key_to_path=key_to_path,
        key_filter=keep,
        smooth_scales=scales,
        band_elems=args.band_elems,
        progress=progress,
    )
    print(f"quantized {len(errors)} tensors in {time.time() - t0:.1f}s", flush=True)
    if len(errors) != len(formats):
        missed = sorted(set(formats) - set(errors))
        raise SystemExit(
            f"the encoder matched {len(errors)} of {len(formats)} planned tensors; the "
            f"key-to-module-path rewrite must disagree with the loader's. Missed: "
            f"{missed[:4]}"
        )

    by_format: dict[str, list[float]] = {}
    for path, err in errors.items():
        by_format.setdefault(formats[path], []).append(err)
    _print_table(
        [
            (
                fmt,
                f"{100 * sum(v) / len(v):5.2f}% mean   {100 * max(v):5.2f}% worst"
                + f"   ({len(v)} tensors)",
            )
            for fmt, v in sorted(by_format.items())
        ],
        "relative Frobenius weight error",
    )
    with open(work / "quantize.json", "w") as f:
        json.dump(errors, f, indent=1)
    return 0


def score(args) -> int:
    import numpy as np

    from ..axq import restore_axq
    from ..generate import load_tokenizer
    from ..models.architecture import get_architecture

    work = Path(args.work)
    plan = _plan(work)
    with open(work / "baseline.json") as f:
        bf16 = json.load(f)

    tok = load_tokenizer(plan["repo_id"])
    attention = plan.get("attention")
    t0 = time.time()
    model = get_architecture(plan["arch"]).load_pretrained(
        str(work / "model"), **({"quantize_attention": True} if attention else {})
    )
    restore_axq(model, str(work / "model"))
    if attention:
        # Q/K/P/V are activations: nothing about this scheme is in the checkpoint, so it
        # has to be reapplied rather than restored.
        from ..axq import convert_attention_to_axq

        sites = convert_attention_to_axq(model, attention)
        print(f"attention interior -> {attention} on {len(sites)} sites")
    print(f"loaded the AxQ checkpoint in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    axq = _score(model, tok, plan["context_len"])
    print(f"AxQ perplexity {axq['ppl']:.4f}   ({time.time() - t0:.1f}s)", flush=True)

    d = np.abs(np.array(axq["corpus_token_logprobs"]) - np.array(bf16["corpus_token_logprobs"]))
    logprob = {"mean": float(d.mean()), "p95": float(np.percentile(d, 95)), "max": float(d.max())}
    rel = (axq["ppl"] - bf16["ppl"]) / bf16["ppl"]
    size = plan["size"]
    _print_table(
        [
            ("perplexity bf16", f"{bf16['ppl']:.4f}"),
            ("perplexity AxQ", f"{axq['ppl']:.4f}   ({rel:+.2%})"),
            ("|dlogprob| mean", f"{logprob['mean']:.4f} nats"),
            ("|dlogprob| p95", f"{logprob['p95']:.4f} nats"),
            ("|dlogprob| max", f"{logprob['max']:.4f} nats"),
            ("weights bf16", f"{plan['bf16_MB']:.1f} MB"),
            (
                "weights AxQ",
                f"{size['MB']:.1f} MB at {size['bpw']:.2f} bpw"
                + f"   ({size['MB'] / plan['bf16_MB']:.2f}x)",
            ),
        ],
        "AxQ vs bf16",
    )
    with open(work / "result.json", "w") as f:
        json.dump(
            {
                "ppl_bf16": bf16["ppl"],
                "ppl_axq": axq["ppl"],
                "ppl_rel": rel,
                "logprob_delta": logprob,
                "size": size,
            },
            f,
            indent=1,
        )
    print(f"\nwrote {work}/result.json")
    return 0


def run_all(args) -> int:
    """Each phase in its own process, so its memory is returned before the next starts."""
    base = [sys.executable, "-m", MODULE, "--memory-max", args.memory_max]
    if args.no_guard:
        base.append("--no-guard")
    first = base + [
        "baseline",
        "--work",
        args.work,
        "--repo-id",
        args.repo_id,
        "--context-len",
        str(args.context_len),
        "--smooth-alpha",
        str(args.smooth_alpha),
        "--calib-budget",
        str(args.calib_budget),
        "--calib-window",
        str(args.calib_window),
        "--calib-batch",
        str(args.calib_batch),
    ]
    if args.arch:
        first += ["--arch", args.arch]
    if args.no_smooth:
        first.append("--no-smooth")
    if args.uniform:
        first += ["--uniform", args.uniform]
    if args.calib_sources:
        first += ["--calib-sources", args.calib_sources]
    if args.attention:
        first += ["--attention", args.attention]
    if args.embed:
        first += ["--embed", args.embed]
    first += ["--calib-align", str(args.calib_align)]

    for name, cmd in (
        ("baseline", first),
        ("quantize", base + ["quantize", "--work", args.work]),
        ("score", base + ["score", "--work", args.work]),
    ):
        print(f"\n===== {name} =====\n{' '.join(cmd)}", flush=True)
        rc = subprocess.call(cmd, env={**os.environ, **PHASE_ENV, GUARD_ENV: ""})
        if rc != 0:
            print(
                f"{name} failed with exit {rc}"
                + (" (137 = killed by the memory cap)" if rc == 137 else "")
            )
            return rc
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(argv)
    # The guard flags are SUPPRESSed on both parsers so a value given before the
    # subcommand is not clobbered by the subparser's default; fill the fallbacks here.
    args.memory_max = getattr(args, "memory_max", DEFAULT_MEMORY_MAX)
    args.no_guard = getattr(args, "no_guard", False)
    if args.phase == "all":
        return run_all(args)
    _guard(args, argv)
    return {"baseline": baseline, "quantize": quantize, "score": score}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
