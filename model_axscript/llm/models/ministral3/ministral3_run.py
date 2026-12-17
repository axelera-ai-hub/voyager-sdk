# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Ministral 3 on an Axelera accelerator, driven exactly like a HuggingFace model.

Chat templates, one or several pictures, sampling parameters and streaming, against a
compiled Axelera artifact. ``example()`` is the model card's quickstart with two changes: the
model class, pointed at the artifact, and a ``fit_images`` call. Running the module with only
--artifact-dir runs it.

``fit_images`` is the one Axelera-specific call: the vision tower is compiled for ONE patch
grid, and no processor setting resizes to it (Pixtral's resize keeps the aspect ratio).
Without it the run stops with a message naming the size to use.

Run it (from the framework checkout root)::

    python -m model_axscript.llm.models.ministral3.ministral3_run --artifact-dir build/ministral-3-3b-instruct-2512
    python -m model_axscript.llm.models.ministral3.ministral3_run --artifact-dir build/ministral-3-3b-instruct-2512 \\
        --image photo.jpg --prompt "What is in this picture?" --temperature 0.1
    python -m model_axscript.llm.models.ministral3.ministral3_run --artifact-dir build/ministral-3-3b-instruct-2512 \\
        --image a.jpg https://example.com/b.jpg --prompt "Compare them." --greedy
    python -m model_axscript.llm.models.ministral3.ministral3_run --artifact-dir build/ministral-3-3b-instruct-2512 \\
        --image photo.jpg --interactive        # keep asking; /image /reset /exit

``--interactive`` is the same ``generate()`` call in a loop: the conversation is re-rendered
and re-prefilled each turn, and ``/image`` swaps the pictures and clears the history.

Sampler flags left unset are not passed to ``generate()``: the artifact's own
``generation_config`` decides. The model card recommends a temperature below 0.1;
``--greedy`` turns sampling off.
"""

from __future__ import annotations

import argparse
import logging

from ...shared.vl_session import questions as _questions
from ...shared.vl_session import sampling_kwargs, stream_answer
from ....shared.decoding import decoding_line
from .helpers import device_name
from .pipeline import add_artifact_args, load_image

logger = logging.getLogger(__name__)

#: Britannica pictures, the same two the other demos here use.
DEFAULT_IMAGES = (
    "https://cdn.britannica.com/61/93061-050-99147DCE/Statue-of-Liberty-Island-New-York-Bay.jpg",
    "https://cdn.britannica.com/59/94459-050-DBA42467/Skyline-Chicago.jpg",
)

_BANNER = "Ministral 3: /image <path…> attaches pictures, /reset clears the history, /exit quits"

#: What a turn can raise that the session survives (bad input, a prompt past the context, a
#: refusal). Anything else ends the session with its traceback.
_RECOVERABLE = (ValueError, SystemExit, NotImplementedError)

#: Why a clip is refused, shared by the flag, the positional input and the REPL. The release
#: has no video processor.
_NO_VIDEO = (
    "Ministral 3 takes pictures only: the release has no video processor, and its own system "
    "prompt says it cannot read videos. Pass still images (--image), e.g. frames you extracted."
)


def example(model, max_new_tokens: int = 128):
    """The model card's quickstart, run against the compiled artifact."""
    processor = model.processor
    image1, image2 = model.fit_images([load_image(url) for url in DEFAULT_IMAGES])

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image1},
                {"type": "image", "image": image2},
                {"type": "text", "text": "Describe the images."},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)

    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    print(output_text)
    return output_text


def open_images(model, sources):
    """Paths or links -> pictures fitted to the compiled grid, ready for the processor."""
    return model.fit_images([load_image(str(s).strip()) for s in sources if str(s).strip()])


def user_turn(question: str, *, images=None, first: bool = True) -> dict:
    """One user message: the question, with the picture placeholders on the FIRST turn."""
    content = [] if not first else [{"type": "image"} for _ in images or []]
    return {"role": "user", "content": content + [{"type": "text", "text": question}]}


def build_inputs(model, question: str, *, images=None, history=None):
    """The processor call for a turn: the pictures plus the question.

    ``history`` is the turns before this one. The placeholders sit on the first user turn,
    and the whole conversation is re-prefilled from position 0 each turn, so the processor
    still needs the pictures to expand them.
    """
    processor = model.processor
    messages = list(history or [])
    messages.append(user_turn(question, images=images, first=not messages))
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return processor(text=prompt, images=images or None, return_tensors="pt")


def print_performance(model) -> None:
    """Everything a run cost, as text: headline, the stage split, the table, the averages."""
    from .hf_model import session_rows

    stats = model.stats
    print(f"\n[{stats.summary()}]")
    print("\nperformance")
    print("  " + stats.time_bar().replace("\n", "\n  "))
    print(stats.report())
    if len(model.history) > 1:
        print("\n  session averages (every run so far)")
        width = max(len(label) for label, _ in session_rows(model.history))
        for label, value in session_rows(model.history):
            print(f"    {label:<{width}} {value}")


def ask(model, question: str, *, images=None, stream=True, history=None, **generate_kwargs):
    """One user turn through the HF API, with the timings printed as they are known."""
    inputs = build_inputs(model, question, images=images, history=history)

    if not stream:
        ids = model.generate(**inputs, **generate_kwargs)
        answer = model.processor.batch_decode(
            ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0]
        print(answer)
        print_performance(model)
        return answer

    chunks = []
    for chunk in stream_answer(model, inputs, **generate_kwargs):
        if not chunks:  # the vision + prefill numbers are known once the first token lands
            stats = model.stats
            plural = "" if stats.vision_dispatches == 1 else "es"
            print(
                f"[vision {stats.vision_s * 1e3:.0f} ms ({stats.vision_dispatches} "
                f"dispatch{plural}) + prefill {stats.prefill_s * 1e3:.0f} ms "
                f"({stats.prompt_tokens} tokens) = TTFT {stats.ttft_s * 1e3:.0f} ms]"
            )
        chunks.append(chunk)
        print(chunk, end="", flush=True)
    print()
    print_performance(model)
    return "".join(chunks)


def repl(
    model, images, *, max_new_tokens: int, stream=True, first_question=None, **generate_kwargs
):
    """Multi-turn chat over whatever is attached, until /exit or Ctrl-D.

    Every turn is a plain ``generate()`` call with the conversation so far; the vision tower
    re-encodes each turn, so /image and /reset have nothing to invalidate.
    """
    history: list[dict] = []
    print(_BANNER)
    for line in _questions(first_question):
        if not line:
            continue
        if line in ("/exit", "/quit"):
            return 0
        if line == "/reset":
            history = []
            print("[history cleared]")
            continue
        if line.startswith("/image"):
            sources = line.split()[1:]
            if not sources:
                print("usage: /image <path or url> [more…]")
                continue
            try:
                images = open_images(model, sources)
            except _RECOVERABLE as refusal:  # a typo must not end the session
                print(f"\n{refusal}")
                continue
            history = []  # the old conversation was about the old pictures
            print(f"[image] {len(images)} attached")
            continue
        if line.startswith("/video"):
            print(f"\n{_NO_VIDEO}")
            continue
        turn = user_turn(line, images=images, first=not history)
        try:
            answer = ask(
                model,
                line,
                images=images,
                stream=stream,
                history=history,
                max_new_tokens=max_new_tokens,
                **generate_kwargs,
            )
        except _RECOVERABLE as refusal:  # e.g. the conversation outgrew the context
            print(f"\n{refusal}")
            continue
        history += [turn, {"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ministral3 run", description=__doc__)
    add_artifact_args(parser)
    parser.add_argument(
        "--image",
        nargs="+",
        default=None,
        metavar="PATH_OR_URL",
        help=f"picture(s); default: {DEFAULT_IMAGES[0]} and {DEFAULT_IMAGES[1]}",
    )
    # Declared only to be refused by name: the family front door forwards --video/--frames
    # to every VLM.
    parser.add_argument("--video", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--frames", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--prompt", default=None, help="ask this instead of the built-in tour")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    # Unset sampler flags are not passed to generate(): the artifact's generation_config decides.
    parser.add_argument("--do-sample", action="store_true", help="sample (repo default here)")
    parser.add_argument("--greedy", action="store_true", help="do_sample=False, reproducible")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=None)
    parser.add_argument("--no-stream", dest="stream", action="store_false")
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="keep asking: a multi-turn REPL over whatever is attached (/image, /reset, /exit)",
    )
    return parser


def refuse_video(args) -> None:
    """Refuse a clip (`--video`, `--frames`, or a clip among `--image`) before the device load."""
    from ...shared.video import is_video

    if args.video or args.frames is not None or any(is_video(s) for s in args.image or []):
        raise SystemExit(_NO_VIDEO)


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")
    refuse_video(args)

    from .hf_model import AxMinistral3ForConditionalGeneration

    model = AxMinistral3ForConditionalGeneration.from_artifact(
        args.artifact_dir, args.repo_id, generation=args.generation
    )
    knobs = sampling_kwargs(args)
    print(
        f"[model] {model.config.name_or_path or ''} on "
        f"{device_name(model.pipeline.generation)}: {model.image_geometry}px vision, "
        f"{model.context_len}-token context, {model.num_cores} core(s)"
    )

    sources = list(args.image or [])
    if not sources and not args.prompt and not args.interactive:  # the copy-paste example
        # The tour is the HuggingFace snippet verbatim, so it ignores the sampler flags.
        print(decoding_line(model, {}))
        print("\n> [2 images] Describe the images.")
        example(model, args.max_new_tokens)
        print_performance(model)
        return 0
    print(decoding_line(model, knobs))

    # A one-shot run defaults to the tour's two pictures; the REPL starts empty (use /image).
    images = open_images(model, sources or ([] if args.interactive else DEFAULT_IMAGES))

    if args.interactive:  # --prompt, if given, is simply the first question asked
        return repl(model, images, stream=args.stream, first_question=args.prompt, **knobs)

    question = args.prompt or "Describe the images."
    print(f"\n> [{len(images)} image(s)] {question}")
    ask(model, question, images=images, stream=args.stream, **knobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
