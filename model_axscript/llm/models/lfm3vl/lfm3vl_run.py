# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Run a built LFM3-VL artifact: one picture, one question, the answer printed.

python -m model_axscript.vlm run lfm3-vl-2b "What is in this picture?" --image <img>
"""

from __future__ import annotations

import argparse
import sys
import time

from ....shared.decoding import decoding_line


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--prompt", default=None, help="the question; default: the quickstart's")
    parser.add_argument(
        "--image",
        action="extend",
        nargs="+",
        default=None,
        help="one or more; omit for the quickstart picture, or for a text-only prompt",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="greedy decoding (default: the checkpoint's generation_config.json)",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=None)
    # Forwarded by the family front door; this pipeline has no such path, so they are refused.
    for flag in ("--video", "--frames"):
        parser.add_argument(flag, default=None)
    parser.add_argument("--interactive", action="store_true")
    return parser


_UNSUPPORTED = ("video", "frames", "interactive")
_KNOBS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")


def sampling(args) -> dict:
    """The ``generate`` arguments the flags ask for: greedy, the named knobs on top of the
    checkpoint's generation_config.json, or nothing (that config as it stands)."""
    unsupported = [f"--{name.replace('_', '-')}" for name in _UNSUPPORTED if getattr(args, name)]
    if unsupported:
        raise SystemExit(f"lfm3-vl-2b run does not support {', '.join(unsupported)}")
    chosen = {name: getattr(args, name) for name in _KNOBS if getattr(args, name) is not None}
    if args.greedy or chosen.get("temperature") == 0:  # 0 is greedy, as the text family reads it
        if chosen.get("temperature") == 0:
            del chosen["temperature"]
        return {**chosen, "do_sample": False}
    return {"do_sample": True, **chosen} if chosen else {}


def main(argv=None) -> int:
    from ..lfm2vl.lfm2vl_run import _EXAMPLE_IMAGE, _EXAMPLE_PROMPT
    from .hf_model import AxLfm3VlForConditionalGeneration
    from .pipeline import user_turn

    args = _parser().parse_args(argv)
    chosen = sampling(args)
    images, prompt = args.image, args.prompt
    if images is None and prompt is None:  # the quickstart, as the sibling drivers run it
        images, prompt = [_EXAMPLE_IMAGE], _EXAMPLE_PROMPT
    images, prompt = images or [], prompt or _EXAMPLE_PROMPT
    # Through generate(), so this answers as the HuggingFace call on the same artifact does.
    model = AxLfm3VlForConditionalGeneration.from_artifact(args.artifact_dir)
    print(decoding_line(model, chosen))
    started = time.perf_counter()
    # Pictures are stretched to the compiled grid: this CLI opts in, where the library
    # refuses a picture the checkpoint's processor would size to another grid.
    inputs = model.process(user_turn(prompt, len(images)), images, fit=True)
    prompt_len = int(inputs["input_ids"].shape[-1])
    if prompt_len + args.max_new_tokens > model.context_len:
        raise SystemExit(
            f"{prompt_len} prompt tokens + {args.max_new_tokens} answer exceed the artifact's "
            f"{model.context_len}-token context: pass fewer pictures, shorten the prompt or "
            "lower --max-new-tokens"
        )
    ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, **chosen)
    print(model.processor.decode(ids[0, prompt_len:], skip_special_tokens=True))
    dispatches, seconds = getattr(model.pipeline.vision, "last_encode", (0, 0.0))
    print(
        f"[lfm3-vl] {dispatches} vision dispatch(es) {seconds * 1e3:.1f} ms, "
        f"total {time.perf_counter() - started:.2f} s",
        file=sys.stderr,
    )
    model.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
