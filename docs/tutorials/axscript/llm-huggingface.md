---
title: "Serve an AxScript LLM through Hugging Face, or Your Own Front End"
description: Load a compiled AxScript LLM or VLM with AutoModelForCausalLM.from_pretrained, generate with the sampling parameters you already use, or drive the same engine from a front end of your own.
---
# Serve an AxScript LLM through Hugging Face, or Your Own Front End

> [!WARNING]
> **Experimental.**
> LLM support is in early access, and the set of supported architectures and context lengths
> will change. Run `python -m model_axscript.llm list` (text) or `python -m model_axscript.vlm
> list` (vision-language) to see which cards your install carries.

A compiled AxScript artifact is a Hugging Face model directory. You load it with the Auto
classes, generate with the parameters you already pass, and stream tokens with the streamers
you already use. Nothing about the call is Axelera-specific except the path.

**Hugging Face is a plugin here, not the interface.** The engine underneath takes token ids in and
returns logits, on numpy, and it names no adapter and branches on none. `transformers` reaches it
through ONE adapter file, `llm/huggingface.py`, and a second front end is added BESIDE that one
rather than by changing anything below it: an OpenAI-shaped endpoint, another serving framework,
or an edge target carrying neither torch nor transformers. If adding one ever needs an engine
change, the boundary has already been crossed and that is the defect.
[Writing your own front end](#writing-your-own-front-end) is the four primitives your adapter
would call.

> [!IMPORTANT]
> **This page is the text and vision-language families.** A vision card has no Hugging Face
> serving adapter: nothing registers an Auto class for it, and its output is a tensor its own
> `run` reports rather than generated tokens. Vision does use Hugging Face, but on the other side
> of the build, as one place a card's WEIGHTS can come from, which is
> [Build an AxScript Model from Your Own Weights](custom-weights.md). To run a vision
> card, use [Compile and Run an AxScript Model](quickstart.md), which is also where to
> start if you have not built an artifact yet: this page begins from one that already exists.

---

## Prerequisites

The AxScript LLM path needs PyTorch, `transformers` and `safetensors` on top of the runtime.
It is a build-and-run toolkit, not part of the minimal runtime install.

```bash
pip install "torch>=2.8" "transformers>=5.7,<5.8" safetensors
```

The window is the one `axelera_llm` pins. The Hugging Face adapter refuses the generation
contract transformers used before 5.7, so an older transformers loads the model and then fails
at `generate`.

**Building and running need different things**, which matters if you deploy somewhere smaller
than you build:

| | `numpy` + `axelera.runtime` | PyTorch | `transformers` |
|---|---|---|---|
| **build** (quantize and compile) | required | **required**: the reference model, the calibration observers and SmoothQuant are all torch | **required**: the tokenizer, and the chat templates the calibration mix uses |
| **eval** (score an artifact) | required | **required**: the fp32 reference leg is a torch module, and the device leg is a torch `PreTrainedModel` | required |
| **run** (generate from a built artifact) | required | optional, and worth having | the tokenizer only, which needs no torch |

On the run path torch is an accelerator rather than a dependency. The host lm_head uses its
fp16 CPU gemv when torch is installed (about 14 ms per step against about 29 ms for the fp32
alternative, argmax-identical) and falls back to numpy when it is not, so a machine without
torch runs slower rather than not at all. To run without torch, use `CompiledCausalLM`
([Run it without torch](#run-it-without-torch)); `AutoModelForCausalLM` below is a torch module.

---

## How it fits together

Hugging Face is a **plugin over the engine**, not the engine itself:

```
   your script / notebook / pipeline          a future OpenAI-style endpoint, another
                   |                          serving framework, or your own front end
             transformers                                      |
                   |                                           |
       llm/huggingface.py  <------- ONE ADAPTER, replaceable -------->  (a sibling adapter)
   forward() + prepare_inputs_for_generation             no engine change to add one
                   |
       llm/implementation.py    THE ENGINE: token ids in, logits out, on numpy.
                   |            Names no adapter. Branches on no adapter.
           axelera.runtime      KV and recurrent state live HERE, on the AIPU:
                                not inspectable, not reorderable, not duplicable
```

The figure shows the text path. A vision-language model has an adapter of its own
(`models/qwen3vl/`, `models/smolvlm2/`, `models/lfm2vl/`, `models/lfm3vl/`,
`models/ministral3/`),
presenting the same Hugging Face API over the same engine.

Two things follow, and both matter to you.

Everything on this page that the device **refuses** comes from the bottom line, not from a
gap in the adapter. One KV cache on the accelerator is why beam search and batches raise
rather than run, and no version of the adapter changes that.

And the adapter is **replaceable**. The engine names no adapter and branches on no adapter, so
if the Hugging Face API is not the interface you want, you write a second adapter beside ours
rather than forking the engine. See "Writing your own front end" below.

---

## Build an artifact

```bash
python -m model_axscript.llm list                       # every text tag, and where it lives
python -m model_axscript.llm build qwen3-0.6b           # compile; artifact -> build/qwen3-0.6b/axscript
python -m model_axscript.llm build qwen3-0.6b --seq-len 2048
```

`list` is the source of truth for which tags your install carries, and the examples below use
`qwen3-0.6b` only as a stand-in. Substitute a tag `list` prints.

The context length is compiled in. The KV cache and the prefill kernel are sized from it, and
the prefill attention mask grows with its square, so a larger context is a different artifact
rather than a run-time choice. `--seq-len` accepts only the sizes the card DECLARES; anything
else is refused by name before the build starts, because on hardware an undeclared size would
surface as a device hang minutes in rather than as an error. Not every declared size has been
measured on a device: where a card declares small sizes (128, 256, 512) ahead of that
measurement, treat their latency and accuracy as unestablished. The refusal message prints the
live set, and `supported_context_lens` in the card's `make_config` is where it is declared.

The build writes `config.json`, the tokenizer (chat template included) and
`generation_config.json` into the artifact directory, which is what makes the next section
work with no hub and no network.

---

## Run it

```python
from model_axscript.llm.huggingface import register_auto
from transformers import AutoModelForCausalLM, AutoTokenizer

register_auto()   # once per process, before the first from_pretrained

model = AutoModelForCausalLM.from_pretrained("build/qwen3-0.6b/axscript")
tokenizer = AutoTokenizer.from_pretrained("build/qwen3-0.6b/axscript")

inputs = tokenizer("The capital of France is", return_tensors="pt")
ids = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(tokenizer.decode(ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

`register_auto()` is what teaches the Auto classes the artifact's model type, `ax_causal_lm`. A
stock transformers cannot discover a type that another package defines, and this artifact
carries no `auto_map`, which is exactly what lets it load with no `trust_remote_code`. Without
that call the load fails with "Transformers does not recognize this architecture". Importing
the module is not enough on purpose: registration builds the model class, which imports torch,
and the engine is meant to load on a machine that has none.

Every family has the same call, on the module that carries its adapter, so moving between a
text model and a vision-language one does not mean learning a second spelling.

On a host with more than one Axelera AI device, name the one to run on. The default is
`$AXELERA_METIS_DEVICE`, and then the first device, so two processes would otherwise land on
the same one:

```python
model = AutoModelForCausalLM.from_pretrained(
    "build/qwen3-0.6b/axscript", device=1        # or a name: "metis-0-2d-0"
)
```

Generation is `transformers.GenerationMixin.generate` itself, so every sampling parameter is
the library's own:

```python
ids = model.generate(
    **inputs,
    max_new_tokens=128,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    min_p=0.05,
    repetition_penalty=1.1,
)
```

Chat templates, streaming and the text-generation pipeline work the same way:

```python
messages = [{"role": "user", "content": "Name three primary colours."}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
)

from transformers import TextIteratorStreamer
streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
model.generate(**inputs, max_new_tokens=128, streamer=streamer)
for chunk in streamer:
    print(chunk, end="", flush=True)
```

```python
from transformers import pipeline

generate = pipeline("text-generation", model="build/qwen3-0.6b/axscript")
print(generate("The capital of France is", max_new_tokens=32))
```

Or from the command line, with no Python of your own:

```bash
python -m model_axscript.llm run       qwen3-0.6b "The capital of France is"
python -m model_axscript.llm run       qwen3-0.6b --interactive     # multi-turn chat
python -m model_axscript.llm benchmark qwen3-0.6b                   # time to first token, tok/s
```

### Run it without torch

`AutoModelForCausalLM` builds a torch module, so it needs torch installed. `CompiledCausalLM`
is not a transformers class. It is this tree's stand-in for `AutoModelForCausalLM` plus
`generate`: `from_pretrained` and `generate` take transformers' argument names, defaults and
return shape, so code written against transformers' `generate` ports by changing the class,
but no transformers code runs. It drives the AxScript engine directly, so a host with
`numpy`, `axelera.runtime` and the tokenizer is enough:

```python
from model_axscript.llm.compiled_lm import CompiledCausalLM
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("build/qwen3-0.6b/axscript")
inputs = tokenizer("The capital of France is", return_tensors="np")
with CompiledCausalLM.from_pretrained("build/qwen3-0.6b/axscript", device=0) as model:
    ids = model.generate(**inputs, max_new_tokens=32, do_sample=True, temperature=0.7, top_p=0.9)
print(tokenizer.decode(ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

It takes `max_new_tokens`, `max_length`, `do_sample`, `temperature`, `top_p`, `top_k`,
`eos_token_id` and `attention_mask`, with the artifact's `generation_config.json` and then
transformers' own values as defaults (greedy, 20 new tokens). As in transformers, the output
ends with the stop token when generation stopped on one. Any other argument, such as
`repetition_penalty` or `streamer`, raises `TypeError`, and an artifact whose
`generation_config.json` sets a key it cannot honor is refused at `from_pretrained`, naming
the key: use `AutoModelForCausalLM` for those.

### A vision-language model

Same shape, through the image-text-to-text Auto class. The vision tower is compiled for one
patch grid, so pictures are resized to it first, which is the one Axelera-specific line:

```python
from model_axscript.llm.models.qwen3vl.hf_model import register_auto
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

register_auto()   # once per process, as for a text model

model = AutoModelForImageTextToText.from_pretrained("build/qwen3-vl-2b-instruct/axscript")
processor = AutoProcessor.from_pretrained("build/qwen3-vl-2b-instruct/axscript")

image = model.fit_images(Image.open("photo.jpg"))          # the compiled grid; skip it and the check tells you the size
messages = [{"role": "user", "content": [
    {"type": "image", "image": image}, {"type": "text", "text": "Describe it."}]}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
)
ids = model.generate(**inputs, max_new_tokens=64)
print(processor.batch_decode(ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

---

## Your own weights

`python -m model_axscript.llm build <tag> --weights <dir-or-id>` builds a card from your
fine-tune of the architecture it implements, and it is the same flag at the vision and vlm
doors. The walkthrough is one page for all three families:
[Build an AxScript Model from Your Own Weights](custom-weights.md).

`--weights` is a BUILD parameter. Once an artifact exists, the checkpoint it was built from is
recorded in its `metadata.json`. A later `run`, `benchmark` or `eval` takes the same
`--weights` to find that artifact's directory and tokenizes with the recorded checkpoint, and
the Auto classes load your tokenizer from the artifact without you naming it again.

---

## Your own calibration data

`--calibration` takes a text corpus for a text card, and it is written up with the flag
walkthrough:
[Your own calibration data](custom-weights.md#your-own-calibration-data).

A vision-language card refuses the flag by name, because its two towers are calibrated
together: a sample is an (image, question, answer) row and not a picture, so the decoder's
scales see a real prompt attached to the embeddings the vision tower produced. Pairing your
images with one invented question would fit the scales to a prompt distribution nobody runs.

That makes it a Python API rather than a flag, which is why it lives on this page. It is one
call per model:

```python
from model_axscript.llm.models.qwen3vl import pipeline

samples = pipeline.multimodal_calibration(processor, config, images=my_images, prompts=my_questions)
pipeline.build_artifacts(repo_id, out_dir, calibration=samples, image_size=..., context_len=...)
```

---

## Writing your own front end

You do not have to go through `transformers`. Our adapter is a thin layer over four engine
primitives, and yours can call the same ones:

| Primitive | What it does |
|---|---|
| `Implementation.ingest_prompt(runtime, host_params, layout, context_len, chunk_len)` | seeds the device cache with the prompts in a `BatchLayout`; returns the hidden state, the row holding the last real token, and the slot the next token is written at |
| `Implementation.decode_step(runtime, host_params, token_ids, slot, layout, context_len)` | one token per row in, next-token logits out |
| `Implementation.compute_logits(hidden, host_params, position=-1)` | the host lm_head at one position |
| `Implementation.compute_logits_seq(hidden, host_params)` | the host lm_head at every position, for teacher-forced scoring |

`RuntimeModel(model_json, num_sub_devices=None, device=None)` from
`model_axscript.shared.runtime` loads the artifact and reserves the cores the build spans. Read `model_axscript/llm/huggingface.py` as the worked example: it is one file,
and the two methods that matter are `forward` and `prepare_inputs_for_generation`.

Two things your adapter decides:

* **Sampling.** The engine's sampler covers greedy, temperature, top-p and top-k, which is what
  `CompiledCausalLM` uses. A front end over a library that samples, such as `transformers`, uses
  that library's samplers instead.
* **The write cursor.** The device holds the cache but the host tracks where the next token
  goes. Our adapter tracks it on the host, from what the prefill reported writing; yours tracks
  it however it likes, as long as it advances one position per decoded token.

> [!NOTE]
> A front end needs neither `transformers` nor torch: the engine imports without either. Torch is
> still worth installing on the run host, for the fp16 gemv described under
> [Prerequisites](#prerequisites).

---

## What this device cannot do

The AIPU holds one KV cache per loaded model, and it cannot be inspected, reordered or
duplicated. Anything that needs several caches raises with the reason rather than returning a
plausible answer from the wrong distribution:

| You ask for | What happens |
|---|---|
| `num_beams > 1` | `NotImplementedError`: beam search needs several caches |
| `num_return_sequences > 1` | `NotImplementedError`: same reason |
| a batch of prompts | `NotImplementedError`: loop the prompts, or use `batch_size=1` |
| `assistant_model=...` | `NotImplementedError`: assisted decoding needs a cache that can be rolled back |
| `penalty_alpha=...` | `NotImplementedError`: contrastive search needs candidate hidden states and a reorderable cache |
| a prompt longer than the compiled context | `ValueError` naming the compiled length |
| `model.save_pretrained(...)` | `NotImplementedError`: the model IS the artifact directory, so copy it |

`past_key_values` comes back as `None`. Hugging Face only threads it through, and this cache
never leaves the device.

One consequence worth planning around rather than discovering: **each `generate()` call
re-reads the whole prompt.** The adapter keeps no prefix cache across calls, so a long
multi-turn conversation pays for its history every turn.

---

## Scoring it

Accuracy goes through the zoo's own evaluation driver, so a number here is comparable with a
number taken for any other model. It needs `pip install "axelera-zoo[llm]"`:

```bash
python -m model_axscript.llm eval qwen3-0.6b --tasks wikitext
python -m model_axscript.llm eval qwen3-0.6b --tasks wikitext --engine host   # the fp32 reference leg
```

With no `--engine`, both legs run and the gap between them is printed, which is the number
that tells you what quantization cost.
