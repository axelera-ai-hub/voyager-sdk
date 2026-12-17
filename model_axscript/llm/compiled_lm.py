# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""A compiled AxScript LLM, driven in Hugging Face's call shape without torch.

    >>> from transformers import AutoTokenizer  # a tokenizer needs no torch
    >>> from model_axscript.llm.compiled_lm import CompiledCausalLM
    >>> tokenizer = AutoTokenizer.from_pretrained("build/qwen3-0.6b/axscript")
    >>> inputs = tokenizer("The capital of France is", return_tensors="np")
    >>> with CompiledCausalLM.from_pretrained("build/qwen3-0.6b/axscript") as model:
    ...     output = model.generate(**inputs, max_new_tokens=32)
    >>> tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

The transformers adapter in `huggingface.py` is a `PreTrainedModel`, so it runs transformers'
own `generate` and needs torch. This one drives the engine directly: prefill, decode and the
sampler (temperature, top-p, top-k) run in numpy on the host and on the device, so an install
without torch generates. Building an artifact still needs torch; running one does not.

The arguments mean what they mean to transformers' `generate`, and so do the defaults: the
artifact's `generation_config.json` first, then transformers' own (greedy, `max_length` 20).
Every argument is honoured or refused. One this class does not take is a `TypeError`, and a
request one KV cache cannot serve (a batch above 1) or that does not fit the compiled context
raises naming the bound, before anything reaches the device.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .implementation import get_implementation
from .shared.config import GenerationConfig

#: transformers' `GenerationConfig` defaults, for an artifact whose own file leaves one unset.
_HF_DEFAULTS = {"do_sample": False, "temperature": 1.0, "top_p": 1.0, "top_k": 50}

#: New tokens when neither the call nor the artifact sets a length, as in transformers.
_HF_DEFAULT_NEW_TOKENS = 20

#: The artifact defaults `generate` reads.
_HONOURED_DEFAULTS = {
    "do_sample",
    "temperature",
    "top_p",
    "top_k",
    "max_new_tokens",
    "max_length",
    "eos_token_id",
}

#: Keys a generation_config.json carries that change nothing about the tokens generated.
_INERT_DEFAULTS = {
    "bos_token_id",
    "pad_token_id",
    "transformers_version",
    "_from_model_config",
    "use_cache",
}

#: Defaults the engine cannot apply, each with the values at which it has no effect, so a
#: checkpoint that writes them out at such a value still loads. Every other key, a knob a later
#: transformers adds included, is refused at load by name rather than dropped.
_NEUTRAL_DEFAULTS = {
    "repetition_penalty": (1.0,),
    "min_p": (None, 0.0),
    "typical_p": (1.0,),
    "no_repeat_ngram_size": (0,),
    "num_beams": (1,),
    "num_return_sequences": (1,),
    "output_attentions": (False,),
    "output_hidden_states": (False,),
}


class CompiledCausalLM:
    """One compiled decoder on one device; `generate` runs one sequence at a time."""

    def __init__(self, artifact_dir: Path, pipeline: dict, defaults: dict, runtime, host_params):
        from .generate import _check_batch_match

        # A split prefill/decode artifact is a continuous-batching build for many sequences;
        # this drives one, so it is refused naming the server that drives those.
        width = int(pipeline.get("decode_batch_size") or pipeline.get("batch_size", 1) or 1)
        _check_batch_match(pipeline, SimpleNamespace(decode_batch_size=width))
        self.artifact_dir = artifact_dir
        self.context_len = int(pipeline["context_len"])
        # A null in the file is transformers' default, as GenerationConfig reads it.
        defaults = {k: v for k, v in defaults.items() if v is not None}
        known = _HONOURED_DEFAULTS | _INERT_DEFAULTS
        applied = {k: v for k, v in defaults.items() if k not in known and not _is_neutral(k, v)}
        if applied:
            raise NotImplementedError(
                f"{artifact_dir}/generation_config.json sets {applied}, which this engine's "
                "sampler cannot apply; use AutoModelForCausalLM, which can"
            )
        self.generation_defaults = {**_HF_DEFAULTS, **defaults}
        self._pipeline = pipeline
        self._impl = get_implementation(pipeline["implementation"])
        self._runtime = runtime
        self._host_params = host_params

    @classmethod
    def from_pretrained(cls, artifact_dir, *, device=None) -> CompiledCausalLM:
        """Open a compiled artifact directory on a device.

        `device` names the Metis or Europa part by name (`metis-0:2d:0`) or index; it defaults
        to `$AXELERA_METIS_DEVICE` and then to the first part.
        """
        from ..shared.artifact_contract import artifact_checkpoint, decoder_tower
        from ..shared.runtime import RuntimeModel
        from .generate import _load_host_params

        # A VLM's HuggingFace files sit at its root, beside the decoder's `text/` tower.
        root = Path(artifact_dir)
        artifact_dir = decoder_tower(root)
        pipeline_json = Path(artifact_dir) / "pipeline.json"
        if not pipeline_json.is_file():
            raise ValueError(
                f"{artifact_dir} is not a compiled AxScript LLM artifact (no pipeline.json); "
                "build one with `python -m model_axscript.llm build <model>`"
            )
        pipeline = json.loads(pipeline_json.read_text())
        tower_first = (Path(artifact_dir), root)
        defaults = next(
            (
                _read_json(d / "generation_config.json")
                for d in tower_first
                if (d / "generation_config.json").is_file()
            ),
            {},
        )
        # The model config's stop token, as transformers takes it when the file is missing
        # (here also when the file leaves it unset), so a call stops on the checkpoint's own.
        defaults["eos_token_id"] = _eos(defaults)
        for directory in tower_first:
            if defaults["eos_token_id"] is None:
                defaults["eos_token_id"] = _eos(_read_json(directory / "config.json"))
        if defaults["eos_token_id"] is None:
            # An artifact that ships neither file: the checkpoint it was built from.
            defaults["eos_token_id"] = _checkpoint_eos(artifact_checkpoint(artifact_dir))
        host_params = _load_host_params(artifact_dir, pipeline)
        model = cls(Path(artifact_dir), pipeline, defaults, None, host_params)
        # Last, so a load that fails above leaves no device reserved.
        model._runtime = RuntimeModel(
            Path(artifact_dir) / pipeline.get("device_model_json", "model.json"), device=device
        )
        return model

    def generate(
        self,
        inputs=None,
        *,
        input_ids=None,
        attention_mask=None,
        max_new_tokens: int | None = None,
        max_length: int | None = None,
        do_sample: bool | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        eos_token_id: int | list[int] | None = None,
    ) -> np.ndarray:
        """The prompt and its continuation, `[1, prompt + new]`, as transformers returns them.

        The prompt is `inputs` or `input_ids`, as transformers takes it: positionally, or by
        name from a tokenizer's output (`generate(**tokenizer(text, return_tensors="np"))`).
        """
        if (inputs is None) == (input_ids is None):
            raise TypeError("pass the prompt once, as `inputs` or as `input_ids`")
        ids = np.asarray(input_ids if inputs is None else inputs, dtype=np.int64)
        ids = ids[None] if ids.ndim == 1 else ids
        if ids.size and ids.min() < 0:
            # The engine reads a negative id as padding, so it would answer a different prompt.
            raise ValueError(f"input_ids holds a negative token id, {int(ids.min())}")
        if ids.ndim != 2:
            raise ValueError(f"input_ids must be [n] or [1, n] token ids, got shape {ids.shape}")
        if ids.shape[0] != 1:
            raise NotImplementedError(
                f"a batch of {ids.shape[0]}: the device holds one KV cache, so it generates "
                "one sequence at a time. Loop the prompts."
            )
        prompt = ids[0]
        if attention_mask is not None:
            keep = np.asarray(attention_mask).reshape(-1).astype(bool)
            if keep.size != ids.shape[1]:
                raise ValueError(
                    f"attention_mask has {keep.size} positions for {ids.shape[1]} input_ids"
                )
            # A hole, or right padding, is not served the way transformers serves it: a pad at
            # the end becomes the position it samples from, and a hybrid model feeds a hole
            # through its recurrent state. Left padding is the layout a decoder-only model takes.
            if keep.any() and not keep[int(np.argmax(keep)) :].all():
                raise ValueError(
                    "attention_mask must be left padding (zeros, then ones); a masked position "
                    "inside or after the prompt is not supported"
                )
            # A masked-out position is padding the device never ingests.
            prompt = prompt[keep]
        if len(prompt) == 0:
            kept = "" if attention_mask is None else ": attention_mask keeps no position"
            raise ValueError(f"the prompt is empty{kept}")

        new_tokens = self._budget(len(ids[0]), max_new_tokens, max_length)
        if len(prompt) + new_tokens > self.context_len:
            raise ValueError(
                f"{len(prompt)} prompt tokens plus {new_tokens} new ones exceed the artifact's "
                f"{self.context_len}-token context: shorten the prompt, lower max_new_tokens, "
                "or build the artifact with a larger context_len"
            )
        config = self._config(new_tokens, do_sample, temperature, top_p, top_k, eos_token_id)

        generated: list[int] = []
        # The stop set is held here, not given to the engine: the engine reports the eos it
        # sampled as None, and transformers returns that token as the sequence's last. The
        # engine yields each token before feeding it back, so stopping after one costs no
        # extra device call. Lane 0 of a batch of the compiled width.
        stop = set(config.stop_token_ids)
        steps = self._impl.generate_batch_token_ids(
            self._runtime,
            SimpleNamespace(eos_token_id=None),
            [prompt.tolist()],
            replace(config, stop_token_ids=()),
            host_params=self._host_params,
        )
        with contextlib.closing(steps):
            for step in steps:
                if step[0] is None:
                    break
                generated.append(int(step[0]))
                if generated[-1] in stop:
                    break
        return np.concatenate([ids[0], np.asarray(generated, dtype=np.int64)])[None]

    def _budget(self, input_len: int, max_new_tokens, max_length) -> int:
        """transformers' precedence: `max_new_tokens` from the call or the artifact wins over
        `max_length` from either (a total that counts the prompt); with neither set, 20 new."""
        d = self.generation_defaults
        if max_new_tokens is None:
            max_new_tokens = d.get("max_new_tokens")
        if max_new_tokens is not None:
            if max_new_tokens < 1:
                raise ValueError(f"no tokens left to generate: max_new_tokens={max_new_tokens}")
            return int(max_new_tokens)
        max_length = d.get("max_length") if max_length is None else max_length
        if max_length is None:
            return _HF_DEFAULT_NEW_TOKENS
        if max_length - input_len < 1:
            raise ValueError(
                f"no tokens left to generate: max_length {max_length} against a "
                f"{input_len}-token prompt; pass max_new_tokens"
            )
        return int(max_length - input_len)

    def _config(self, new_tokens, do_sample, temperature, top_p, top_k, eos_token_id):
        d = self.generation_defaults
        sample = d["do_sample"] if do_sample is None else bool(do_sample)
        temperature = d["temperature"] if temperature is None else float(temperature)
        if sample and not temperature > 0:  # NaN included, as transformers refuses it
            raise ValueError(f"do_sample=True needs a temperature above 0, got {temperature}")
        top_p = float(d["top_p"] if top_p is None else top_p)
        top_k = int(d["top_k"] if top_k is None else top_k)
        if sample and not 0.0 <= top_p <= 1.0:
            raise ValueError(f"top_p must be in [0, 1], got {top_p}")
        if sample and top_k < 0:
            raise ValueError(f"top_k must be 0 (no filter) or a positive count, got {top_k}")
        eos = d.get("eos_token_id") if eos_token_id is None else eos_token_id
        if eos is None or np.asarray(eos).size == 0:
            # Unrefused, every call would silently run to its budget.
            raise ValueError(
                f"{self.artifact_dir} names no stop token (no eos_token_id in its "
                "generation_config.json, its config.json or the checkpoint it records): "
                "pass eos_token_id"
            )
        eos = np.asarray(eos).reshape(-1).tolist()
        from .artifact_key import recorded_recipe

        p = self._pipeline
        return GenerationConfig(
            implementation=p["implementation"],
            artifact_dir=self.artifact_dir,
            # What the artifact was built with, never a default resolved from a checkpoint id
            # this config does not carry.
            **recorded_recipe(self.artifact_dir),
            context_len=self.context_len,
            chunk_len=p.get("chunk_len"),
            prefill_batch_size=int(p.get("prefill_batch_size") or p.get("batch_size", 1) or 1),
            decode_batch_size=int(p.get("decode_batch_size") or p.get("batch_size", 1) or 1),
            max_new_tokens=new_tokens,
            # Greedy is temperature 0 to the engine's sampler, as do_sample=False is to
            # transformers: the sampling knobs then have no effect, in both.
            temperature=temperature if sample else 0.0,
            top_p=top_p,
            top_k=top_k,
            stop_token_ids=tuple(int(t) for t in eos),
            # The calibration device is a build field; naming it keeps the config from
            # importing torch to look for CUDA.
            cal_device="cpu",
        )

    def close(self) -> None:
        """Release the device. Idempotent."""
        self._runtime.close()

    def __enter__(self) -> CompiledCausalLM:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _is_neutral(key: str, value) -> bool:
    """`value` is one at which `key` has no effect; a bool never stands in for a number."""
    return any(
        value == n and isinstance(value, bool) == isinstance(n, bool)
        for n in _NEUTRAL_DEFAULTS.get(key, ())
    )


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def _checkpoint_eos(repo: str | None):
    """`eos_token_id` from a checkpoint directory or hub repo's generation or model config."""
    if repo is None:
        return None
    from ..shared.checkpoint import own_file

    for name in ("generation_config.json", "config.json"):
        # Skipped on no hub client, offline, no such file, or a recorded path that is gone.
        try:
            path = own_file(repo, name)
        except (ImportError, OSError, ValueError):
            continue
        if path is None:
            continue
        eos = _eos(_read_json(Path(path)))
        if eos is not None:
            return eos
    return None


def _eos(config: dict):
    """A config's `eos_token_id`, a VLM's from its `text_config`; None for unset or empty."""
    eos = config.get("eos_token_id")
    if eos is None:
        eos = (config.get("text_config") or {}).get("eos_token_id")
    return None if eos is None or np.asarray(eos).size == 0 else eos
