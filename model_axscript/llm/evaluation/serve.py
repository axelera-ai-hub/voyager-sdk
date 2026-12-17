# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible chat-completions server over a compiled LLM artifact.

Serves one artifact to an agentic harness (pi, and anything else speaking
/v1/chat/completions). The protocol is stateless -- the client resends the whole
conversation every request -- but the device is not: a DeltaNet mixer carries a
sequential accumulator with no position addressing, so its state can only move
forward. Re-feeding history would double-count it and the state cannot be rewound.

The server therefore owns the token stream it has fed the device and extends it. Each
request's messages are matched against what was fed; a pure extension costs a prefill of
just the new messages, and anything else (an edited turn, a compacted history, a changed
tool set) costs a state reset and a full re-prefill. That is a correctness mechanism
first and a performance one second.

Single-slot by construction: one sequence, one device claim, one request in flight.

    python -m model_axscript.llm.evaluation.serve \
        --artifact-dir build/qwen3.5-9b-axq --device europa-0:ac:0
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any
import uuid

# Module scope, not inside build_app: `from __future__ import annotations` makes the
# handler's `request: Request` a forward reference, and FastAPI resolves it against the
# module globals -- a function-local import leaves it undefined at route registration.
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..chat_engine import MODE_SAMPLING, REASONING_EFFORTS, _eos_token_ids, template_mode
from ..generate import GenerationConfig, RuntimeModel, _load_host_params, load_tokenizer
from ..implementation import get_implementation
from . import _single_seq as _ss

logger = logging.getLogger(__name__)

# Seconds between SSE keepalive comments while the device is still in prefill. A cold
# re-prefill of a full context runs into the minutes at these rates, and an idle
# connection that long trips a client's default read timeout -- which looks like a hang
# rather than the slow-but-working device it is.
_KEEPALIVE_S = 10.0

# Held back from the streamed content so a tool-call opener can never be emitted as
# prose while it is still arriving one token at a time.
_TOOL_OPEN = "<tool_call>"

# Only the CLOSING tag, deliberately. With thinking on, the generation prompt already ends
# in an open `<think>`, so the model is fed that tag and emits only the close -- its output
# is `reasoning</think>answer`, with no opening tag anywhere in it.
_THINK_CLOSE = "</think>"


class ContextFull(ValueError):
    """A request longer than the cache, refused before it reaches the device."""


def finalize(
    text: str, tools: list[dict], think: bool, *, ended_naturally: bool = False
) -> tuple[str, str, list[dict]]:
    """(reasoning, content, tool_calls) for a COMPLETE generation.

    One function so the final reply can only ever be derived from the whole text. It used
    to be open code that reused a loop variable already narrowed to the post-`</think>`
    half, which split the reply twice: the entire thing came back as reasoning, content
    was empty and no tool call was parsed. Streaming was unaffected, so a device that was
    behaving perfectly looked like one that never closed its think block.
    """
    reasoning, answer = _split_reasoning(text, think)
    if think and not answer and ended_naturally and _TOOL_OPEN in reasoning:
        # The model finished its turn with a complete tool call still inside an unclosed
        # think block. Observed on real sessions. Nothing follows it, so that block was
        # never reasoning ABOUT a reply -- it IS the reply, and dropping it costs the turn
        # AND a full re-prefill next request (the client echoes an assistant message that
        # no longer matches what was fed). Split at the call so the text already streamed
        # as reasoning stays reasoning and only the call is promoted.
        #
        # Deliberately NOT applied to a truncated generation: there, a severed call must
        # stay unparsed so the client refuses to run it. And not when an answer exists --
        # a call the model raised and then argued itself out of must never be executed.
        reasoning, _, rest = reasoning.partition(_TOOL_OPEN)
        answer = _TOOL_OPEN + rest
    prose, calls = parse_tool_calls(answer, tools)
    return reasoning.strip(), prose, calls


def _split_reasoning(text: str, think: bool) -> tuple[str, str]:
    """(reasoning, answer) for a reply generated inside an open think block.

    Reasoning must not reach the client as `content`: the harness would render the whole
    trace as the answer, and (pi-ai reads `reasoning`/`reasoning_content`/`reasoning_text`)
    it has a place to put it. An unclosed block means the whole reply is still reasoning
    and the answer has not begun -- which is also the shape of a reply truncated mid-think.
    """
    if not think:
        return "", text
    reasoning, closed, answer = text.partition(_THINK_CLOSE)
    return (reasoning, answer) if closed else (reasoning, "")


# --- the model's function-call surface -------------------------------------------------
#
# Qwen3.5 does NOT use the Hermes JSON convention. Its template asks for
#
#     <tool_call>
#     <function=bash>
#     <parameter=cmd>
#     ls -l
#     </parameter>
#     </function>
#     </tool_call>
#
# so every argument arrives as raw text and has to be coerced back to the type the
# tool's JSON schema declares. Untyped, a harness that validates its own tool inputs
# rejects every call ("5" is not 5, "true" is not true).

_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNC_RE = re.compile(r"<function=([^>]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def _coerce(raw: str, schema: Mapping[str, Any] | None) -> Any:
    """One rendered parameter value, as the type its schema declares."""
    kind = (schema or {}).get("type")
    if kind in ("number", "integer"):
        try:
            return int(raw) if kind == "integer" else float(raw)
        except ValueError:
            return raw
    if kind == "boolean":
        return raw.strip().lower() in ("true", "1", "yes")
    if kind in ("object", "array"):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            try:
                # Qwen's own reference parser falls back to literal_eval here: the model
                # writes Python-ish containers ('single quotes', True) about as often as
                # strict JSON.
                return ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                return raw
    if kind == "string":
        return raw
    # No declared type: JSON if it parses as a container/scalar, else the text itself.
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


_FUNC_OPEN_RE = re.compile(r"<function=([^>\n]+)>")
_PARAM_OPEN_RE = re.compile(r"<parameter=([^>\n]+)>")
_PARAM_CLOSE = "</parameter>"


def _resolve_key(key: str, properties: Mapping[str, Any]) -> str:
    """The declared parameter this emitted name refers to, where that is unambiguous."""
    if not properties or key in properties:
        return key
    lowered = {k.lower(): k for k in properties}
    if key.lower() in lowered:
        return lowered[key.lower()]
    if len(properties) == 1:
        return next(iter(properties))
    return key


def tool_set_diff(before_key: str, after_key: str) -> str:
    """What changed between two tool sets, for the reset log line.

    A changed tool set rewrites the system block and so costs a FULL re-prefill -- minutes
    at these rates -- and the reason is worth naming precisely: a harness that defers tools
    and introduces them as they are used looks identical, from here, to one that merely
    reordered them or edited a description.
    """
    try:
        before = {(t.get("function") or {}).get("name"): t for t in json.loads(before_key or "[]")}
        after = {(t.get("function") or {}).get("name"): t for t in json.loads(after_key or "[]")}
    except json.JSONDecodeError:
        return "unparseable"
    added = [n for n in after if n not in before]
    removed = [n for n in before if n not in after]
    changed = [n for n in after if n in before and after[n] != before[n]]
    if not (added or removed or changed) and list(before) != list(after):
        return f"REORDERED only: {list(before)} -> {list(after)}"
    bits = []
    if added:
        bits.append(f"added {added}")
    if removed:
        bits.append(f"removed {removed}")
    if changed:
        bits.append(f"redefined {changed}")
    return "; ".join(bits) or "identical (key mismatch?)"


def _properties_of(tools: list[dict], name: str) -> Mapping[str, Any]:
    """The declared properties of one tool, or {} if the model named an unknown tool."""
    for tool in tools:
        function = tool.get("function") or {}
        if function.get("name") == name:
            return (function.get("parameters") or {}).get("properties") or {}
    return {}


def partial_arguments(region: str, properties: Mapping[str, Any]) -> str:
    """The JSON prefix it is safe to have streamed for a tool call still arriving.

    Every call must return an extension of the last one, because the client concatenates
    the fragments -- so a value whose JSON form is not yet decided is withheld entirely.
    Only string-typed parameters stream; anything the schema types otherwise is buffered
    until it closes, since "3" and 3 are different JSON and the choice cannot be revised
    once sent. The tail of an open value is held back too, so half of a closing tag never
    escapes as file content.
    """
    parts: list[str] = []
    for m in _PARAM_OPEN_RE.finditer(region):
        resolved = _resolve_key(m.group(1), properties)
        schema = properties.get(resolved) if properties else None
        rest = region[m.end() :]
        end = rest.find(_PARAM_CLOSE)
        if end >= 0:
            raw = rest[:end]
            raw = raw.removeprefix("\n")
            raw = raw.removesuffix("\n")
            parts.append(f"{json.dumps(resolved)}: {json.dumps(_coerce(raw, schema))}")
            continue
        # The last parameter, still arriving.
        if (schema or {}).get("type") not in (None, "string", "str"):
            break
        raw = rest.removeprefix("\n")
        hold = len(_PARAM_CLOSE)  # never emit a prefix of the closing tag
        raw = raw[:-hold] if len(raw) > hold else ""
        parts.append(f"{json.dumps(resolved)}: {json.dumps(raw)[:-1]}")  # left open
        break
    return "{" + ", ".join(parts) if parts else ""


def _reconcile(args: dict, properties: Mapping[str, Any], tool: str) -> dict:
    """Map an undeclared parameter name onto the schema, but only when unambiguous.

    Qwen3.5 substitutes a conventional name for the declared one in roughly a quarter of
    thinking-mode calls -- measured 8/11 correct with thinking on against 8/8 off, with the
    reasoning text saying "command" in every sample and "cmd" in none. It is writing what
    it just reasoned rather than what the schema says, and no schema wording fixes it.

    Qwen's own reference parser passes the wrong name through with a warning, which is
    right for a library: silently renaming an argument is a correctness risk. Here it is a
    hard failure instead -- the harness validates its own tool inputs and rejects the call,
    breaking the agent loop -- so repair the case where only ONE mapping exists: a single
    declared parameter, or an exact case-insensitive match. Anything else is passed through
    as upstream does, because then a guess could put a value in the wrong field.
    """
    if not properties:
        return args
    out, repaired = {}, []
    for key, value in args.items():
        resolved = _resolve_key(key, properties)
        out[resolved] = value
        if resolved != key:
            repaired.append((key, resolved))
    if repaired:
        logger.warning(
            "%s: parameter %s not declared; mapped to %s (the only possible target)",
            tool,
            ", ".join(f"{a!r}" for a, _ in repaired),
            ", ".join(f"{b!r}" for _, b in repaired),
        )
    return out


def parse_tool_calls(text: str, tools: list[dict]) -> tuple[str, list[dict]]:
    """Split a completion into (prose, tool_calls) in OpenAI wire shape.

    The template's own instructions put any reasoning BEFORE the call and forbid a
    suffix, so the prose is what precedes the first <tool_call>.
    """
    params_by_tool = {
        (t.get("function") or {}).get("name"): ((t.get("function") or {}).get("parameters") or {})
        for t in tools
    }
    calls: list[dict] = []
    for block in _CALL_RE.findall(text):
        for name, body in _FUNC_RE.findall(block):
            properties = (params_by_tool.get(name) or {}).get("properties") or {}
            args = {
                key: _coerce(value, properties.get(key)) for key, value in _PARAM_RE.findall(body)
            }
            args = _reconcile(args, properties, name)
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            )
    prose = text.split(_TOOL_OPEN, 1)[0] if calls else text
    return prose.strip(), calls


# --- request normalisation -------------------------------------------------------------


def _content_text(content: Any) -> str:
    """A message's text, flattening the content-parts form clients may send."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def normalize(message: Mapping[str, Any]) -> dict:
    """One request message in the shape the chat template expects.

    Two conversions the template cannot do itself: `developer` is OpenAI's newer name for
    the system role, and `tool_calls[].function.arguments` arrives as a JSON *string* per
    the OpenAI schema while the template iterates it as a mapping (it raises "Can only get
    item pairs from a mapping" otherwise).
    """
    role = message.get("role", "user")
    out: dict[str, Any] = {
        "role": "system" if role == "developer" else role,
        "content": _content_text(message.get("content")),
    }
    calls = []
    for call in message.get("tool_calls") or []:
        function = dict(call.get("function") or {})
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                function["arguments"] = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                function["arguments"] = {"_raw": arguments}
        calls.append({**call, "function": function})
    if calls:
        out["tool_calls"] = calls
    return out


def fingerprint(message: Mapping[str, Any]) -> tuple:
    """A message's identity for prefix matching, stable across the client's echo.

    Compared against what the device was actually fed, so it has to survive the round
    trip: whitespace is normalised (harnesses re-wrap), tool-call ids are dropped (only
    the name and arguments are the model's own output), and arguments are canonicalised
    so key order cannot decide whether a whole context gets re-prefilled.
    """
    calls = tuple(
        (
            (c.get("function") or {}).get("name"),
            json.dumps((c.get("function") or {}).get("arguments"), sort_keys=True),
        )
        for c in message.get("tool_calls") or []
    )
    return (message.get("role"), _content_text(message.get("content")).strip(), calls)


# --- the fed stream --------------------------------------------------------------------

_SENTINEL_USER = "\x00pi-u\x00"
_SENTINEL_ASSISTANT = "\x00pi-a\x00"


def render_suffix(
    tokenizer, new_messages: list[dict], tools: list[dict], think: bool | str
) -> str:
    """The text to APPEND to the fed stream for `new_messages` plus a generation prompt.

    Not derivable by diffing two whole renders: the template is not append-only (it
    re-renders an assistant turn's think block differently once that turn becomes
    history, and injects the tool list into the leading system block), so the render of a
    longer conversation is neither a prefix nor an extension of the shorter one.

    Instead the new messages are rendered after a synthetic user/assistant pair and the
    text up to the assistant sentinel is cut away. What remains starts at that turn's
    terminator and is exactly what the device has not yet seen -- and because the cut
    lands on the model's own eos, any grouping the template does across the new messages
    (consecutive tool results share ONE user block) is preserved.

    The decode loop breaks on eos without feeding it, so the fed stream never contains
    the terminator for the model's own turn; this fragment supplies it, which is also the
    right thing when a reply instead ran out of budget mid-sentence.
    """
    probe = [
        {"role": "user", "content": _SENTINEL_USER},
        {"role": "assistant", "content": _SENTINEL_ASSISTANT},
        *new_messages,
    ]
    text = _render_text(tokenizer, probe, tools, think)
    if _SENTINEL_ASSISTANT not in text:
        raise RuntimeError("chat template dropped the probe sentinel; cannot extend the stream")
    tail = text.split(_SENTINEL_ASSISTANT, 1)[1]
    eos = tokenizer.eos_token
    if not (eos and tail.startswith(eos)):
        # The one invariant worth asserting: the fragment must open with the terminator
        # the decode loop withheld. Without it every later position is off by one turn.
        raise RuntimeError(f"template fragment does not open with {eos!r}: {tail[:40]!r}")
    return tail


def _render_text(tokenizer, messages: list[dict], tools: list[dict], think: bool | str) -> str:
    kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": False}
    if tools:
        kwargs["tools"] = tools
    try:
        return tokenizer.apply_chat_template(messages, **template_mode(think), **kwargs)
    except TypeError:  # template without the thinking switch
        return tokenizer.apply_chat_template(messages, **kwargs)


@dataclass
class Session:
    """What the device has been fed, and how to extend it."""

    fed: list[int] = field(default_factory=list)
    history: list[tuple] = field(default_factory=list)  # fingerprints, parallel to `fed`
    tools: tuple = ()
    think: bool | str | None = None  # the mode (and effort) the fed stream was rendered in

    def plan(self, tokenizer, messages: list[dict], tools: list[dict], think: bool | str):
        """(delta_ids, reset_needed) to bring the device up to `messages`.

        A reset is a full re-prefill: correct, and at these token rates by far the most
        expensive thing the server can do, so the reason is always logged.
        """
        prints = [fingerprint(m) for m in messages]
        tools_key = json.dumps(tools, sort_keys=True)
        reason = None
        if tools_key != self.tools:
            reason = (
                f"tool set changed -- {tool_set_diff(self.tools, tools_key)}"
                if self.history
                else None
            )
        elif self.history and think != self.think:
            reason = "thinking mode or effort switched; the template renders the history anew"
        elif len(prints) < len(self.history):
            reason = f"history shrank ({len(prints)} < {len(self.history)}); client compacted"
        else:
            diverged = next(
                (i for i, (a, b) in enumerate(zip(self.history, prints)) if a != b), None
            )
            if diverged is not None:
                reason = f"message {diverged} differs from what was fed"
        if reason is None and len(prints) == len(self.history):
            # Every message has already been fed, the model's own last reply included, so
            # there is no delta to ingest -- and an empty prefill cannot produce logits to
            # decode from. Re-prefill instead: the conversation then ends on a rendered
            # assistant turn and the model opens a fresh one, which is what a client
            # retrying a dropped request is asking for.
            reason = "nothing new to ingest; re-prefilling"
        if reason is None and self.history:
            text = render_suffix(tokenizer, messages[len(self.history) :], tools, think)
        else:
            if reason:
                logger.warning("state reset: %s", reason)
            text = _render_text(tokenizer, messages, tools, think)
        # add_special_tokens=False throughout: the template writes every control token
        # itself. Tokenising the fragment separately from the fed stream is safe because
        # both sides of the join are special tokens, which no merge crosses.
        delta = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        return delta, reason is not None or not self.history

    def commit(
        self,
        prints: list[tuple],
        tools_key: str,
        think: bool | str,
        delta: list[int],
        generated: list[int],
        assistant: Mapping[str, Any] | None,
    ):
        """Record a served request, INCLUDING the turn the model just produced.

        The reply's own tokens are in the fed stream but are not one of the request's
        messages, so its fingerprint has to be added here from what was returned to the
        client -- which is what the client echoes back next request. Omit it and the next
        request sees that assistant turn as new and renders it a second time, feeding the
        conversation a duplicate turn the device then answers.
        """
        self.history = list(prints)
        if assistant is not None:
            self.history.append(fingerprint(assistant))
        self.tools = tools_key
        self.think = think
        self.fed.extend(delta)
        self.fed.extend(generated)

    def clear(self):
        self.fed.clear()
        self.history.clear()
        self.tools = ()
        self.think = None


# --- the device ------------------------------------------------------------------------


class Engine:
    """One artifact on one device, driven one request at a time."""

    def __init__(
        self,
        artifact_dir: Path,
        *,
        device: str | None,
        repo_id: str | None,
        think: bool,
        host_head: bool,
        sampling: tuple[float | None, float | None, int | None] = (None, None, None),
    ):
        self.artifact_dir = Path(artifact_dir)
        self.pipeline = json.loads((self.artifact_dir / "pipeline.json").read_text())
        self.context_len = int(self.pipeline["context_len"])
        self.repo_id = repo_id or self.pipeline["repo_id"]
        self.think = think  # the default; a request may switch it
        # The server's own (temperature, top_p, top_k) flags; None follows the request's mode.
        self.sampling = sampling
        self.tokenizer = load_tokenizer(self.repo_id)
        self.impl = get_implementation(self.pipeline["implementation"])
        self.host_params = _load_host_params(self.artifact_dir, self.pipeline)
        self.runtime = RuntimeModel(self.artifact_dir / "model.json", device=device)
        self.runtime.force_host_head = host_head
        self.stop_token_ids = _eos_token_ids(self.repo_id)
        self.session = Session()
        self.lock = threading.Lock()
        self.model_id = self.artifact_dir.name

    def defaults(self, think: bool | str) -> tuple[float, float, int]:
        """(temperature, top_p, top_k) for a request in mode `think` that does not say."""
        mode = MODE_SAMPLING[bool(think)]
        return tuple(d if o is None else o for o, d in zip(self.sampling, mode))

    def warmup(self):
        """One discarded generation. The first device run of a process executes the
        PREVIOUS invocation's program, so its output is not this model's."""
        logger.info("warmup (discarded: the first device run returns a stale program)")
        ids = list(self.tokenizer("hi", add_special_tokens=False)["input_ids"])
        for _ in self._decode(
            ids,
            base_position=0,
            max_new_tokens=2,
            sampling=(0.0, 1.0, 0),
            cancel=threading.Event(),
        ):
            pass
        self.reset()

    def reset(self):
        self.session.clear()
        self.runtime.reset_state()

    @contextlib.contextmanager
    def _turn(self):
        """The lock for one request; a request that raised resets, its device state unknown
        (a ContextFull never reached it)."""
        with self.lock:
            try:
                yield
            except ContextFull:
                raise
            except Exception:
                self.reset()
                raise

    def _decode(
        self,
        delta: list[int],
        *,
        base_position: int,
        max_new_tokens: int | None,
        sampling: tuple[float, float, int],
        cancel: threading.Event,
    ) -> Iterator[int]:
        config = GenerationConfig(
            implementation=self.pipeline["implementation"],
            repo_id=self.repo_id,
            context_len=self.context_len,
            chunk_len=self.pipeline.get("chunk_len"),
            max_new_tokens=max_new_tokens,
            temperature=sampling[0],
            top_p=sampling[1],
            top_k=sampling[2],
            artifact_dir=self.artifact_dir,
            stop_token_ids=self.stop_token_ids,
        )
        for token in _ss.generate_token_ids(
            self.impl,
            self.runtime,
            self.tokenizer,
            delta,
            config,
            host_params=self.host_params,
            base_position=base_position,
        ):
            yield int(token)

    def run(
        self,
        messages: list[dict],
        tools: list[dict],
        *,
        max_new_tokens: int | None,
        sampling: tuple[float, float, int],
        think: bool | str,
        cancel: threading.Event,
        emit,
    ) -> dict:
        """Ingest, decode, and commit one request. Runs on a worker thread.

        `emit(kind, text)` is called as output arrives, with kind "reasoning" or
        "content"; the return value carries the whole completion. Prose stops being
        emitted once a tool call opens, because the call itself is structured output,
        not content.
        """
        with self._turn():
            normalized = [normalize(m) for m in messages]
            prints = [fingerprint(m) for m in normalized]
            tools_key = json.dumps(tools, sort_keys=True)
            delta, needs_reset = self.session.plan(self.tokenizer, normalized, tools, think)
            if needs_reset:
                self.runtime.reset_state()
                self.session.clear()
            base = len(self.session.fed)
            room = self.context_len - base - len(delta)
            if room <= 0:
                raise ContextFull(
                    f"conversation needs {base + len(delta)} tokens but the artifact was "
                    f"compiled for {self.context_len}"
                )
            # What the decode loop will actually allow, which is the smaller of the
            # client's cap and what the cache still holds. Without a cap the CONTEXT is
            # what truncates a long reply, and a reply cut there must still be reported as
            # `length` -- calling it `stop` tells the client a half-written file is
            # complete, which is how a severed tool call turns into silent breakage.
            budget = min(room, max_new_tokens) if max_new_tokens else room

            started = time.perf_counter()
            generated: list[int] = []
            emitted = 0  # characters of prose already handed to the client
            thought = 0  # characters of reasoning already handed to the client
            lead = None  # where the prose starts, once it has a non-blank character
            # A tool call is streamed as it arrives: its arguments carry the bulk of an
            # agentic reply (a whole file, for a write), and buffering them to the end of
            # the generation means the harness shows NOTHING for as long as it takes to
            # produce -- minutes here, which reads as a hang. The client concatenates
            # argument fragments, so `streamed` only ever grows by a prefix extension.
            tool_name = None
            streamed = 0
            _last_streamed = [""]  # what the client has been sent, for the prefix check
            text = answer = ""
            first_at = None
            abandoned = False
            for token in self._decode(
                delta,
                base_position=base,
                max_new_tokens=max_new_tokens,
                sampling=sampling,
                cancel=cancel,
            ):
                if first_at is None:
                    first_at = time.perf_counter()
                generated.append(token)
                text = self.tokenizer.decode(generated, skip_special_tokens=True)
                reasoning, answer = _split_reasoning(text, think)
                # Until the block closes, hold back a partial closing tag for the same
                # reason the content stream holds back a partial tool opener -- otherwise
                # "</thi" lands in the reasoning pane as though the model wrote it.
                ready = len(reasoning) if answer else len(reasoning) - len(_THINK_CLOSE) + 1
                if ready > thought:
                    emit("reasoning", reasoning[thought:ready])
                    thought = ready
                if not answer:
                    # Still inside the think block (or nothing but whitespace yet). The
                    # answer has not started, so there is no content to stream.
                    if cancel.is_set():
                        abandoned = True
                        break
                    continue
                # NB: work on `answer`, never reassign `text`. The post-loop result is
                # derived from `text`, and overwriting it with the already-split answer
                # made _split_reasoning run a second time on its own output: with thinking
                # on, the whole reply then landed in `reasoning`, `answer` came back empty
                # and parse_tool_calls saw nothing. Streaming stayed correct, so the only
                # symptom was a non-streaming reply with an empty content and no tool call
                # -- which reads exactly like a model that never closed its think block.
                if lead is None:
                    # A reply that opens straight into a tool call begins with a run of
                    # newlines; streamed, they reach the harness as a blank assistant
                    # message. Withhold the content stream until it has real text.
                    body = answer.lstrip()
                    if not body:
                        continue
                    lead = len(answer) - len(body)
                visible = answer[lead:]
                if _TOOL_OPEN in visible:
                    # Flush the prose that precedes the call, then stream the call itself.
                    head, region = visible.split(_TOOL_OPEN, 1)
                    if len(head) > emitted:
                        emit("content", head[emitted:])
                        emitted = len(head)
                    if tool_name is None:
                        opened = _FUNC_OPEN_RE.search(region)
                        if opened:
                            tool_name = opened.group(1)
                            emit("tool_open", tool_name)
                    if tool_name is not None:
                        want = partial_arguments(region, _properties_of(tools, tool_name))
                        if len(want) > streamed:
                            emit("tool_args", want[streamed:])
                            streamed, _last_streamed[0] = len(want), want
                    if cancel.is_set():
                        abandoned = True
                        break
                    continue
                # Hold back a partial opener so "<tool_ca" never reaches the client as text.
                safe = len(visible) - len(_TOOL_OPEN) + 1
                if safe > emitted:
                    emit("content", visible[emitted:safe])
                    emitted = safe
                if cancel.is_set():
                    abandoned = True
                    break

            # generate_token_ids yields a token BEFORE feeding it, so ABANDONING the
            # generator (a disconnected client) leaves one token the device never
            # consumed; counting it would put every later position off by one.
            #
            # Running to the token cap is NOT that case: the generator's own loop feeds
            # each token in the same iteration it yielded it, so a generation that ended
            # by exhausting its budget -- like one that ended on eos -- has fed every
            # token it produced. Trimming there would corrupt the rest of the session.
            fed_generated = generated[:-1] if abandoned else generated
            truncated = len(generated) >= budget
            # The ANSWER only. Parsing the reasoning too would turn a call the model merely
            # talked itself out of, inside its own think block, into one the harness runs.
            reasoning, prose, calls = finalize(
                text, tools, think, ended_naturally=not (truncated or abandoned)
            )
            # Flush the held-back tail. Streaming holds back the length of a closing
            # `</think>` so a partial tag cannot surface; when the block never closes,
            # nothing else ever releases those last characters -- which is why a trapped
            # tool call always appeared cut at the same place, 7 characters short.
            # Indexed against the RAW reasoning, which is what `thought` counted --
            # finalize's is stripped, and in the promotion case above also shortened.
            raw_reasoning = _split_reasoning(text, think)[0]
            if len(raw_reasoning) > thought:
                emit("reasoning", raw_reasoning[thought:])
            if not calls and len(prose) > emitted:
                emit("content", prose[emitted:])
            if calls and streamed:
                # Close the streamed call: send only what the client has not already been
                # given, so its concatenation equals the parsed arguments exactly. The
                # parse is still the authority -- streaming never decides the result.
                final = calls[0]["function"]["arguments"]
                if not final.startswith(sent := _last_streamed[0]):
                    # A construction bug, not a data case: both sides build the same JSON
                    # from the same coerced values in the same order. Emitting the tail
                    # anyway yields invalid JSON at the client, which fails the call
                    # loudly rather than running it with the wrong arguments.
                    logger.error("streamed arguments %r are not a prefix of %r", sent, final)
                emit("tool_args", final[streamed:])
            # Through normalize(), so the reply is fingerprinted exactly as the client's
            # echo of it will be (arguments as a JSON string there, a mapping here).
            reply = normalize({"role": "assistant", "content": prose, "tool_calls": calls})
            self.session.commit(prints, tools_key, think, delta, fed_generated, reply)

            elapsed = time.perf_counter() - started
            ttft = (first_at - started) if first_at else elapsed
            logger.info(
                "prefill %d tok (%.1fs to first token) -> %d tok in %.1fs (%.2f tok/s)%s",
                len(delta),
                ttft,
                len(generated),
                elapsed,
                len(generated) / max(elapsed - ttft, 1e-6),
                " [abandoned]" if abandoned else (" [truncated]" if truncated else ""),
            )
            return {
                "content": prose,
                "reasoning": reasoning,
                "tool_calls": calls,
                "streamed_tools": bool(streamed),
                "finish_reason": "tool_calls" if calls else ("length" if truncated else "stop"),
                "prompt_tokens": base + len(delta),
                "completion_tokens": len(generated),
            }


# --- HTTP ------------------------------------------------------------------------------


def build_app(engine: Engine):
    app = FastAPI(title="axelera-llm")

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.model_id,
                    "object": "model",
                    "owned_by": "axelera",
                    "context_window": engine.context_len,
                }
            ],
        }

    def _chunk(delta: dict, finish: str | None = None) -> str:
        payload = {
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": engine.model_id,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return f"data: {json.dumps(payload)}\n\n"

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        if not messages:
            raise HTTPException(status_code=400, detail="messages is required")
        tools = body.get("tools") or []
        max_new_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
        # The request wins per field, falling back to the server's per-mode defaults. A
        # client that sends only a temperature therefore still gets the model's published
        # truncation rather than an untruncated 248k-way sample.
        template_kwargs = body.get("chat_template_kwargs") or {}
        think = bool(template_kwargs.get("enable_thinking", engine.think))
        # OpenAI's top-level field or the template kwarg; unset keeps the template's default.
        effort = body.get("reasoning_effort", template_kwargs.get("reasoning_effort"))
        if effort is not None:
            if effort not in REASONING_EFFORTS:
                known = ", ".join(REASONING_EFFORTS)
                raise HTTPException(400, f"reasoning_effort {effort!r} is not one of {known}")
            think = effort if think else False  # an effort needs thinking on
        default_t, default_p, default_k = engine.defaults(think)
        sampling = (
            float(body["temperature"]) if body.get("temperature") is not None else default_t,
            float(body["top_p"]) if body.get("top_p") is not None else default_p,
            int(body["top_k"]) if body.get("top_k") is not None else default_k,
        )
        try:
            engine.impl.check_sampling(engine.runtime, sampling[0], sampling[2])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        for unsupported in ("stop", "logprobs", "seed", "n"):
            if body.get(unsupported) not in (None, 1):
                logger.debug("ignoring unsupported sampling parameter %s", unsupported)

        loop = asyncio.get_running_loop()
        # An asyncio.Queue fed through call_soon_threadsafe, NOT a blocking queue drained
        # via `run_in_executor`. That combination is broken under the keepalive timeout
        # below: `asyncio.wait_for` cancels the AWAIT, but the executor thread stays
        # blocked inside queue.get() and remains a consumer of the queue. Every keepalive
        # therefore leaks one orphan, and the first event to arrive afterwards -- the
        # finished generation -- is handed to an orphan and discarded. The client gets the
        # opening chunk, then keepalives forever, while the device has already produced a
        # perfectly good reply: a server-side hang that reads exactly like a dead
        # accelerator. Measured: 19 keepalives, reply lost.
        events: asyncio.Queue = asyncio.Queue()
        cancel = threading.Event()

        def push(item):
            loop.call_soon_threadsafe(events.put_nowait, item)

        def work():
            try:
                result = engine.run(
                    messages,
                    tools,
                    max_new_tokens=int(max_new_tokens) if max_new_tokens else None,
                    sampling=sampling,
                    think=think,
                    cancel=cancel,
                    emit=lambda kind, text: push((kind, text)),
                )
                push(("done", result))
            except Exception as exc:  # surfaced to the client verbatim
                logger.exception("generation failed")
                push(("error", (400 if isinstance(exc, ContextFull) else 500, str(exc))))

        thread = threading.Thread(target=work, name="generate", daemon=True)
        thread.start()

        async def next_event():
            return await events.get()

        if not body.get("stream"):
            while True:
                kind, payload = await next_event()
                if kind == "error":
                    status, text = payload
                    return JSONResponse({"error": {"message": text}}, status_code=status)
                if kind == "done":
                    message: dict[str, Any] = {"role": "assistant", "content": payload["content"]}
                    if payload["reasoning"]:
                        message["reasoning_content"] = payload["reasoning"]
                    if payload["tool_calls"]:
                        message["tool_calls"] = payload["tool_calls"]
                    return {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": engine.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": message,
                                "finish_reason": payload["finish_reason"],
                            }
                        ],
                        "usage": {
                            "prompt_tokens": payload["prompt_tokens"],
                            "completion_tokens": payload["completion_tokens"],
                            "total_tokens": payload["prompt_tokens"]
                            + payload["completion_tokens"],
                        },
                    }

        async def stream():
            # `finished` distinguishes "the generation ended" from "the client went away".
            # is_disconnected() alone is not enough: a hang-up is not noticed until this
            # coroutine next runs, and it may be parked in wait_for or blocked on a yield,
            # so an abandoned request would otherwise keep the accelerator busy to the
            # token cap -- after a Ctrl+C the NEXT turn then waits out a reply nobody will
            # read. Starlette throws into this generator when it tears the response down,
            # so the finally is what actually stops the device.
            finished = False
            call_id = None  # set when the tool call opens, reused by every fragment
            try:
                yield _chunk({"role": "assistant", "content": ""})
                while True:
                    if await request.is_disconnected():
                        cancel.set()
                    try:
                        kind, payload = await asyncio.wait_for(next_event(), timeout=_KEEPALIVE_S)
                    except asyncio.TimeoutError:
                        # Prefill can hold the device for minutes before the first token;
                        # an idle connection that long reads as a hang to the client.
                        yield ": prefill\n\n"
                        continue
                    if kind == "content":
                        yield _chunk({"content": payload})
                    elif kind == "tool_open":
                        # The opening delta carries the id and name; arguments follow as
                        # fragments the client concatenates (pi-ai keeps `partialArgs` and
                        # runs parseStreamingJson on it), so a file appears as it is
                        # written instead of after the whole generation.
                        call_id = f"call_{uuid.uuid4().hex[:24]}"
                        yield _chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": call_id,
                                        "type": "function",
                                        "function": {"name": payload, "arguments": ""},
                                    }
                                ]
                            }
                        )
                    elif kind == "tool_args":
                        yield _chunk(
                            {"tool_calls": [{"index": 0, "function": {"arguments": payload}}]}
                        )
                    elif kind == "reasoning":
                        # pi-ai reads reasoning/reasoning_content/reasoning_text and turns
                        # it into a thinking block, so the trace renders as reasoning in
                        # its own pane instead of arriving as the answer.
                        yield _chunk({"reasoning_content": payload})
                    elif kind == "error":
                        finished = True
                        yield _chunk({}, "error")
                        yield f"data: {json.dumps({'error': {'message': payload[1]}})}\n\n"
                        break
                    elif kind == "done":
                        finished = True
                        if payload["tool_calls"] and payload.get("streamed_tools"):
                            # Already delivered fragment by fragment; re-sending would
                            # make the client concatenate the arguments twice. Any
                            # ADDITIONAL calls still need sending, from index 1 on.
                            for i, call in enumerate(payload["tool_calls"][1:], start=1):
                                yield _chunk({"tool_calls": [{"index": i, **call}]})
                        elif payload["tool_calls"]:
                            yield _chunk(
                                {
                                    "tool_calls": [
                                        {"index": i, **call}
                                        for i, call in enumerate(payload["tool_calls"])
                                    ]
                                }
                            )
                        yield _chunk({}, payload["finish_reason"])
                        break
                yield "data: [DONE]\n\n"
            finally:
                if not finished:
                    cancel.set()

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m model_axscript.llm.evaluation.serve",
        description="Serve a compiled LLM artifact over an OpenAI-compatible API.",
    )
    p.add_argument("--artifact-dir", required=True)
    p.add_argument("--repo-id", default=None, help="tokenizer source; default: pipeline.json")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--device",
        default=None,
        help="device name, e.g. europa-0:ac:0. Defaults to $AXELERA_METIS_DEVICE, then the "
        "first device of the artifact's generation -- which is NOT health-checked, so pin it",
    )
    p.add_argument(
        "--think",
        action="store_true",
        help="thinking mode by default; a request overrides it with "
        'chat_template_kwargs {"enable_thinking": bool}, and sets its effort with '
        '"reasoning_effort" (low, medium, xhigh; top level or in chat_template_kwargs)',
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="default sampling temperature; unset uses the model's published value for the "
        "chosen mode (Qwen3.5: 0.6 thinking, 0.7 not). 0 is greedy, which the model's own "
        "card does not recommend for thinking mode",
    )
    p.add_argument("--top-p", type=float, default=None, help="default nucleus mass")
    p.add_argument("--top-k", type=int, default=None, help="default top-k cutoff; 0 disables")
    p.add_argument("--host-head", action="store_true", help="force the host fp16 lm_head gemv")
    p.add_argument("--no-warmup", action="store_true", help="skip the discarded first generation")
    p.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return p


def main(argv=None) -> None:
    import uvicorn

    args = _parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")
    engine = Engine(
        Path(args.artifact_dir),
        device=args.device,
        repo_id=args.repo_id,
        think=args.think,
        host_head=args.host_head,
        sampling=(args.temperature, args.top_p, args.top_k),
    )
    if not args.no_warmup:
        engine.warmup()
    logger.info(
        "serving %s (context %d, thinking %s, temperature %.2g top_p %.2g top_k %d) "
        "on http://%s:%d/v1",
        engine.model_id,
        engine.context_len,
        "on" if args.think else "off",
        *engine.defaults(args.think),
        args.host,
        args.port,
    )
    uvicorn.run(
        build_app(engine), host=args.host, port=args.port, log_level=args.log_level.lower()
    )


if __name__ == "__main__":
    main()
