# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""One chat conversation on a compiled LLM artifact, fed to the device turn by turn.

`ChatEngine` is what the `model_axscript.llm.chat` REPL and `axzoo demo` drive. It
runs on the device runtime, the implementation's token loop and the numpy host params, and
imports no torch, so a host that only runs prebuilt artifacts can chat.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import contextlib
from dataclasses import replace
import json
import logging
from pathlib import Path

from ..shared.runtime import RuntimeModel
from .host_inputs import load_host_params
from .implementation import get_implementation
from .shared.config import GenerationConfig

logger = logging.getLogger(__name__)

# Context kept free for a reply when no explicit max_new_tokens is given.
_REPLY_RESERVE = 512


class PromptTooLongError(ValueError):
    """A turn refused before any device work: it cannot fit the compiled context."""


# Qwen3.5's published (temperature, top_p, top_k) per thinking mode. The checkpoint ships no
# generation_config.json, so they are named here instead of silently defaulting to greedy.
MODE_SAMPLING = {True: (0.6, 0.95, 20), False: (0.7, 0.8, 20)}


# Qwen3.8's template's reasoning efforts. Thinking on without one keeps its default, xhigh.
REASONING_EFFORTS = ("low", "medium", "xhigh")


def template_mode(think: bool | str) -> dict:
    """apply_chat_template kwargs for thinking off, on, or on at a reasoning effort."""
    effort = {"reasoning_effort": think} if isinstance(think, str) else {}
    return {"enable_thinking": bool(think)} | effort


def _render(tokenizer, messages, enable_thinking: bool | str):
    """Render the conversation to token ids via the chat template.

    Falls back to plain tokenization for tokenizers without a chat template, and
    drops the enable_thinking kwarg for templates that do not accept it.
    """
    if getattr(tokenizer, "chat_template", None) is None:
        text = "".join(f"{m['role']}: {m['content']}\n" for m in messages) + "assistant:"
        return tokenizer(text, return_tensors="np").input_ids[0].tolist()
    try:
        out = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, **template_mode(enable_thinking)
        )
    except TypeError:  # template doesn't support enable_thinking
        out = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    # transformers >=5 defaults apply_chat_template to return_dict=True, yielding a
    # BatchEncoding/Mapping rather than a flat list[int]; pull out the ids explicitly.
    if isinstance(out, Mapping):
        out = out["input_ids"]
    return list(out)


def _render_text(tokenizer, messages, enable_thinking: bool | str) -> str | None:
    """The chat template's rendered STRING, or None if it has no template."""
    if getattr(tokenizer, "chat_template", None) is None:
        return None
    try:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **template_mode(enable_thinking)
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def derive_turn_fragment(tokenizer, enable_thinking: bool | str) -> tuple[str, str] | None:
    """(before, after) wrapping a follow-up user turn's text, or None if undetectable.

    Incremental chat cannot re-render the history each turn, because the template is not
    append-only: Qwen renders a trailing assistant turn with a <think></think> block and
    then STRIPS that block when the same turn becomes history, so the token stream the
    device was fed is neither a prefix nor an extension of the next render. We therefore
    own the fed stream and extend it with this fragment, which is recovered from the
    template itself (with sentinels) rather than hardcoded, and self-checked below.

    `before` keeps the assistant-closing eos: the decode loop breaks ON eos without
    feeding it, so the fed stream never contains the model's own turn terminator and the
    fragment has to supply it -- which is also the right thing when generation instead ran
    out of budget mid-sentence.
    """
    s1, s2, aa = "\x00U1\x00", "\x00U2\x00", "\x00A1\x00"
    two = _render_text(
        tokenizer,
        [
            {"role": "user", "content": s1},
            {"role": "assistant", "content": aa},
            {"role": "user", "content": s2},
        ],
        enable_thinking,
    )
    one = _render_text(tokenizer, [{"role": "user", "content": s1}], enable_thinking)
    if not two or not one or s2 not in two or aa not in two:
        return None
    left, after = two.split(s2, 1)
    before = left.split(aa, 1)[-1]
    eos = getattr(tokenizer, "eos_token", None)
    # Two invariants we CAN check. The fragment must end with the very generation prompt
    # the first turn already used (so every turn opens the assistant the same way), and it
    # must begin with the eos the model emits at the end of its own turn (so we strip
    # exactly one copy rather than double-feeding it). Deliberately NOT checked against
    # the template's history render -- that render drops the <think> block and so can
    # never match the stream the device was actually fed.
    if after != one.split(s1, 1)[-1]:
        return None
    if not (eos and before.startswith(eos)):
        return None
    return before, after


def _stream(impl, runtime, tokenizer, host_params, delta, config, base_position: int):
    """Drive one turn, yielding (text so far, generated ids so far).

    Yields the ids as well as the text because the caller has to append exactly what the
    executor consumed to its fed stream, and detokenize->retokenize is not an identity.
    """
    ids: list[int] = []
    # Chat is one sequence: lane 0 of a batch of one (a batched artifact's spare lanes are
    # fillers whose output is discarded). A None entry is lane 0 reporting its eos.
    with contextlib.closing(
        impl.generate_batch_token_ids(
            runtime,
            tokenizer,
            [delta],
            config,
            host_params=host_params,
            base_position=base_position,
        )
    ) as steps:
        for step in steps:
            if step[0] is None:
                break
            ids.append(int(step[0]))
            yield tokenizer.decode(ids, skip_special_tokens=True), ids


def _eos_token_ids(source: str) -> tuple[int, ...]:
    """The model's full end-of-turn id set (Qwen3 uses <|im_end|> and <|endoftext|>).

    tokenizer.eos_token_id is a single id; the generation config carries the full set. An
    artifact directory's own `generation_config.json` is read as JSON (its `config.json`
    names an Axelera model type transformers would warn about); a checkpoint id goes through
    transformers. Returns () if unavailable (generate still stops on tokenizer.eos_token_id).
    """
    local = Path(source) / "generation_config.json"
    try:
        if local.is_file():
            eos = json.loads(local.read_text()).get("eos_token_id")
        else:
            from transformers import GenerationConfig as HFGenerationConfig

            eos = HFGenerationConfig.from_pretrained(source).eos_token_id
    except Exception:
        return ()
    if eos is None:
        return ()
    return tuple(eos) if isinstance(eos, (list, tuple)) else (int(eos),)


def _sampling(artifact_dir: Path, enable_thinking, **given) -> tuple[float, float, int]:
    """(temperature, top_p, top_k): each given value, else the model's own, else the mode's.

    The model's own is what the checkpoint's generation config, saved into the artifact,
    names; `do_sample: false` there means greedy.
    """
    try:
        published = json.loads((artifact_dir / "generation_config.json").read_text())
    except (OSError, ValueError):  # none saved, or unreadable: as `_eos_token_ids` treats it
        published = {}
    if published.get("do_sample") is False:
        published["temperature"] = 0.0
    mode = dict(zip(("temperature", "top_p", "top_k"), MODE_SAMPLING[bool(enable_thinking)]))
    resolved = {
        key: next(v for v in (value, published.get(key), mode[key]) if v is not None)
        for key, value in given.items()
    }
    return resolved["temperature"], resolved["top_p"], resolved["top_k"]


def _fit_context(tokenizer, messages, enable_thinking, max_len):
    """Render to ids, dropping the oldest non-system turns until they fit max_len.

    A reply leaves with the user turn it answered, so the history never opens on a reply:
    templates with strict user/assistant alternation refuse one.
    """

    def first_turn():
        return next(i for i, m in enumerate(messages) if m["role"] != "system")

    def turns():
        return sum(m["role"] != "system" for m in messages)

    ids = _render(tokenizer, messages, enable_thinking)
    while len(ids) > max_len and turns() > 1:
        del messages[first_turn()]
        while turns() > 1 and messages[first_turn()]["role"] != "user":
            del messages[first_turn()]
        ids = _render(tokenizer, messages, enable_thinking)
    return ids


def _load_tokenizer(artifact_dir: Path, repo_id: str, *, own_copy: bool = True):
    """Return the artifact's own tokenizer copy when the build saved one, else the checkpoint's.

    The build saves the tokenizer it used, already in the installed transformers' format, and
    loading that copy needs no torch. An older artifact without one, or a caller naming a
    different checkpoint (`own_copy=False`), goes through the checkpoint loader, which
    imports the build stack.
    """
    if own_copy and (artifact_dir / "tokenizer_config.json").is_file():
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(artifact_dir))
    from .generate import load_tokenizer

    return load_tokenizer(repo_id)


class ChatEngine:
    """One conversation at a time on one compiled LLM, fed to the device incrementally.

    `turn(messages)` answers the last message of `messages`, a user turn. When the messages
    before it are exactly the conversation this engine fed last, only the new turn reaches
    the device. Otherwise (the first turn, another conversation, a cleared one, a template
    that cannot be extended, a stream that would outgrow the context) the cache is reset and
    the conversation, trimmed to fit, is prefilled from position 0. That keeps a recurrent
    mixer correct: its state is an accumulator that cannot be rewound, so the stream is
    either extended or restarted, never re-fed.

    The device holds one cache, so one caller drives an engine at a time.
    """

    def __init__(
        self, *, impl, runtime, tokenizer, host_params, config, enable_thinking: bool | str = False
    ):
        self.impl = impl
        self.runtime = runtime
        self.tokenizer = tokenizer
        self.host_params = host_params
        self.config = config
        self.enable_thinking = enable_thinking
        self.fragment = derive_turn_fragment(tokenizer, enable_thinking)
        self._fed: list[int] = []  # exactly what the executor has consumed
        self._history: list[dict] | None = None  # the conversation `_fed` is the render of
        # The device state is unknown (a cut prefill, an interrupted step, a failed reset):
        # the next turn starts with a reset whatever `_fed` says.
        self._dirty = False

    @classmethod
    def from_artifact(
        cls,
        artifact_dir,
        *,
        repo_id: str | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        enable_thinking: bool | str = False,
        generation: str | None = None,
        device: str | None = None,
        host_head: bool = False,
    ) -> ChatEngine:
        """Load a built artifact onto the device.

        Sampling left as None comes from the artifact's `generation_config.json`, then from
        `MODE_SAMPLING` for the thinking mode.
        """
        artifact_dir = Path(artifact_dir)
        temperature, top_p, top_k = _sampling(
            artifact_dir, enable_thinking, temperature=temperature, top_p=top_p, top_k=top_k
        )
        pipeline = json.loads((artifact_dir / "pipeline.json").read_text())
        from ..shared.artifact_contract import artifact_checkpoint

        recorded = artifact_checkpoint(artifact_dir)
        if repo_id is None:
            repo_id = recorded
            if repo_id is None:
                raise ValueError(f"no repo_id recorded in {artifact_dir}; pass repo_id")
        has_generation_config = (artifact_dir / "generation_config.json").is_file()
        config = GenerationConfig(
            implementation=pipeline["implementation"],
            repo_id=repo_id,
            context_len=int(pipeline["context_len"]),
            chunk_len=pipeline.get("chunk_len"),  # present only for chunked-prefill artifacts
            # Must match the artifact: the batch axis is baked into every graph input. An
            # artifact from before prefill and decode could split names one batch_size.
            prefill_batch_size=int(
                pipeline.get("prefill_batch_size") or pipeline.get("batch_size", 1) or 1
            ),
            decode_batch_size=int(
                pipeline.get("decode_batch_size") or pipeline.get("batch_size", 1) or 1
            ),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            artifact_dir=artifact_dir,
            stop_token_ids=_eos_token_ids(str(artifact_dir) if has_generation_config else repo_id),
        )
        tokenizer = _load_tokenizer(artifact_dir, repo_id, own_copy=repo_id == recorded)
        # Reserve what the artifact actually spans, not the whole chip: RuntimeModel derives
        # required_cores() from the graph spec. `generation` None falls back to the
        # artifact's own pipeline.json as the device filter.
        runtime = RuntimeModel(artifact_dir / "model.json", device=device, generation=generation)
        runtime.force_host_head = host_head
        return cls(
            impl=get_implementation(pipeline["implementation"]),
            runtime=runtime,
            tokenizer=tokenizer,
            host_params=load_host_params(artifact_dir, pipeline),
            config=config,
            enable_thinking=enable_thinking,
        )

    @property
    def context_len(self) -> int:
        return int(self.config.context_len)

    @property
    def incremental(self) -> bool:
        """Whether the chat template can be extended turn by turn (else every turn restarts)."""
        return self.fragment is not None

    @property
    def history(self) -> list[dict] | None:
        """The conversation the device's state continues, replies included; None after a reset.

        When older turns were trimmed to fit the context, this is still the caller's whole
        conversation: what the device holds is its trimmed render, and a turn that extends
        this history extends that render.
        """
        return None if self._history is None else [dict(m) for m in self._history]

    def reset(self) -> None:
        """Forget the conversation and re-zero the device state.

        Until the re-zero completes the engine counts as dirty, so a reset that is
        interrupted or fails is retried before the next turn.
        """
        self._fed.clear()
        self._history = None
        self._dirty = True
        if hasattr(self.runtime, "reset_state"):
            try:
                self.runtime.reset_state()
            except Exception as exc:  # noqa: BLE001 - retried before the next turn
                logger.warning("reset_state failed: %s", exc)
                return
        self._dirty = False

    def _forget(self) -> None:
        """Drop the record without touching the device; the next turn resets first."""
        self._fed.clear()
        self._history = None
        self._dirty = True

    def turn(
        self,
        messages: list[dict],
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[tuple[str, list[int]]]:
        """Yield (reply so far, reply ids so far) for the last message of `messages`.

        Raises PromptTooLongError, before any device work, when that message alone cannot fit the
        compiled context with room left for the reply. A reply cut short (the generator
        closed, Ctrl+C) still leaves the engine consistent: what reached the device is
        recorded, and a prompt cut inside its prefill resets the conversation.
        """
        overrides = {
            key: value
            for key, value in (("max_new_tokens", max_new_tokens), ("temperature", temperature))
            if value is not None
        }
        config = replace(self.config, **overrides) if overrides else self.config
        # An unbounded reply still needs room; a small context keeps half for the prompt.
        reserve = config.max_new_tokens or min(_REPLY_RESERVE, self.context_len // 2)
        budget = max(self.context_len - reserve, 1)
        messages = [dict(m) for m in messages]
        delta = None
        if self.incremental and self._fed and not self._dirty and self._history == messages[:-1]:
            text = self.fragment[0] + messages[-1]["content"] + self.fragment[1]
            delta = list(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        if delta is None or len(self._fed) + len(delta) > budget:
            delta = _fit_context(self.tokenizer, list(messages), self.enable_thinking, budget)
            if len(delta) > budget:
                raise PromptTooLongError(
                    f"the message needs {len(delta)} tokens and the model was compiled for "
                    f"{self.context_len}, {reserve} of them kept "
                    "for the reply; shorten it or lower max_new_tokens"
                )
            if self._fed or self._dirty:
                self.reset()
                if self._dirty:
                    raise RuntimeError(
                        "the device state could not be reset, so this turn would extend an "
                        "unknown state; reload the model"
                    )
        base = len(self._fed)
        # Until the reply is recorded the device matches no conversation; marked dirty first,
        # so a cut whose own bookkeeping fails still makes the next turn reset.
        self._history = None
        self._dirty = True
        full, ids = "", []
        try:
            with contextlib.closing(
                _stream(
                    self.impl, self.runtime, self.tokenizer, self.host_params, delta, config, base
                )
            ) as steps:
                for full, ids in steps:
                    yield full, ids
        except GeneratorExit:
            # Closed at a yield: a token is yielded BEFORE it is fed, so the last one never
            # reached the device and must not count towards the position.
            if ids:
                consumed = ids[:-1]
                text = self.tokenizer.decode(consumed, skip_special_tokens=True)
                self._record(delta, consumed, messages, text)
            else:
                self._forget()
            raise
        except BaseException:
            # Raised inside a step (Ctrl+C, a device error): whether the last token was
            # consumed is unknown, and a recurrent state cannot be rewound, so start over.
            self._forget()
            raise
        self._record(delta, ids, messages, full)

    def _record(self, delta, consumed, messages, reply) -> None:
        self._fed.extend(delta)
        self._fed.extend(consumed)
        self._history = messages + [{"role": "assistant", "content": reply}]
        self._dirty = False
