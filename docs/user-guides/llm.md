---
title: "LLM Inference"
---
# LLM Inference

Build a language model from the model zoo for your Axelera AI device, then chat with it in the terminal or in a browser. Everything here uses the `axzoo` command.

> [!NOTE]
> The AxScript LLMs build from the `model_axscript/` recipes. The `axelera-zoo` package carries a copy, so these commands work from any directory. When you run them from inside a Voyager SDK checkout, the checkout's `model_axscript/` is used instead. To use another copy, name its parent directory with `AXZOO_MODEL_TREE=<dir>` (`axzoo demo` also takes `--model-tree <dir>`).

---

## Quick start

```bash
# See which language models the zoo has
axzoo list llm

# Build one (once). This targets Metis by default; for Europa add --generation EUROPA
axzoo build qwen3-0.6b --backend axscript

# Chat in a browser page
pip install "axelera-zoo[demo]"
axzoo demo qwen3-0.6b

# Or chat in this terminal
axzoo demo qwen3-0.6b --ui terminal
```

The AIPU generation is compiled into the artifact. A build without `--generation` targets Metis by default, and a Europa device refuses to load it (and a Metis device refuses a Europa build), so a Europa card needs its own build with `--generation EUROPA`.

---

## Ways to run a model

### One prompt

```bash
axzoo run qwen3-0.6b "Give me a joke" --backend axscript
```

Add `--stream` to print each token as it is generated.

### Chat in the terminal

```bash
axzoo demo qwen3-0.6b --ui terminal
```

Type a message and press Enter. The model keeps the conversation until you type `clear`. Type `exit` (or press Ctrl+D) to leave; Ctrl+C stops the current reply. After each reply, a line shows the time to first token, the tokens per second and the token count.

### Chat in a browser

```bash
pip install "axelera-zoo[demo]"
axzoo demo qwen3-0.6b
```

`axelera-zoo[demo]` brings gradio for the page, plus torch, torchvision and PyAV for the Qwen3-VL page. transformers comes with `axelera-zoo` itself. The page serves on port 7860 and can be reached from the local network at `http://<this-host>:7860`. There is no public-link option. To keep the page on this machine, bind it locally and tunnel to it:

```bash
axzoo demo qwen3-0.6b --host 127.0.0.1
ssh -N -L 7860:localhost:7860 <you>@<this-host>      # then open http://localhost:7860
```

The settings panel on the page sets the system prompt and the temperature for that browser tab.

---

## Options

| Flag | Default | Effect |
|------|---------|--------|
| `--ui {web,terminal}` | `web` | Browser page or terminal chat. |
| `--system-prompt TEXT` | none | System prompt for the conversation. |
| `--temperature T` | the model's own | Sampling temperature; `0` is greedy. |
| `--max-new-tokens N` | `512`, or half the compiled context if that is smaller | Longest reply, in tokens. |
| `--device NAME` | first device | Axelera AI device, by name or index. |
| `--host HOST`, `--port N` | `0.0.0.0`, `7860` | Where the page binds. |
| `--output-dir PATH` | `build/<model>/axscript` | Build to run, if `axzoo build --output` put it elsewhere. |
| `--model-tree DIR` | the checkout around you, else the copy in `axelera-zoo` | Directory holding `model_axscript/`. |

A conversation longer than the model's compiled context drops its oldest turns so that the new message and the reply fit.

```bash
axzoo demo --help
```

The [axzoo reference](../reference/tools/axzoo.md) covers `axzoo build`, `run` and `demo` with every option.

---

## Measure LLM performance

`axzoo benchmark` times generation on the device and reports the time to first token and the decode speed:

```bash
axzoo benchmark qwen3-0.6b --backend axscript --device-ids 0
```

By default it times the model's own short prompt, and the answer stops when the model ends it. The two sizes therefore depend on the tokenizer and on the text the model writes. To compare with a measurement or a simulation at a fixed size, give both sizes exactly:

```bash
axzoo benchmark qwen3-8b --backend axscript --device-ids 0 \
    --prompt-tokens 1024 --max-new-tokens 1024 --ignore-eos --json
```

| Flag | Effect |
|------|--------|
| `--prompt-tokens N` | Times a prompt of exactly `N` tokens. The prompt is the model's default prompt, repeated and cut to `N` tokens, so it is real text. You cannot use it together with `--prompt`. This benchmark takes one size; a list such as `1024,2048` is refused. |
| `--max-new-tokens M` | The number of tokens to generate. Without `--ignore-eos`, it is only an upper limit. |
| `--ignore-eos` | Generates exactly `M` tokens and does not stop at an end-of-sequence token. Needs `--max-new-tokens`. |

`--prompt-tokens` means exactly `N` wherever it is accepted, never about `N`. A vision-language model takes it at `python -m model_axscript.vlm benchmark <model> --prompt-tokens N`, and what `N` counts depends on what that model's benchmark times:

| Model | What `N` counts | A list such as `1024,2048` |
|---|---|---|
| LFM2.5-VL, Ministral 3 | Every position the decoder prefills for a picture and a question: the chat template, the picture's rows and the question, padded to `N`. A size below the request itself is refused, and the message gives the smallest size. | Refused: one size |
| Qwen3-VL | The positions of a text prompt alone. The picture is timed separately and does not enter the timed prefill. | Each size is timed in one run |
| SmolVLM2 | The positions of a text prompt alone. The picture is timed separately and does not enter the timed prefill. | Refused: one size |
| LFM3-VL | Not taken: its benchmark times its own request. | Refused |


`axzoo report --measure perf` does not take `--prompt-tokens` or `--ignore-eos`. It records the model's default prompt, so that its rows stay comparable from release to release. For a fixed prompt and answer length, use `axzoo benchmark`.

With `--ignore-eos`, the prompt and the answer must fit in the compiled context together. If `N + M` is more than the context length, the command stops before it opens the device. The message tells you the largest `M` that fits after that prompt and the largest context the model supports. You can build the model only at the context lengths its card lists. Without `--ignore-eos`, `M` is only an upper limit, so the prompt needs room for one new token only.

The `--json` output gives these numbers. The CSV from `--output-csv` has `ttft_ms`, `prefill_time_ms`, `tokens_per_second` and the token counts, but not the prefill parts or the device calls. A CSV row timed with `--prompt-tokens` or `--ignore-eos` has the mode `generate-exact`, so it is kept apart from rows at the default prompt.

| Key | What it measures |
|-----|------------------|
| `ttft_s` | Time to first token: from the request to the first generated token. This includes the prefill and the host work around it: the sampling of the first token and, for a text prompt on a build that is not split-batch, the tokenizer. With `--prompt-tokens` the token ids go to the model as they are, so there is no tokenizer time. |
| `prefill_time_s` | The prefill alone: the three parts below added together. |
| `prefill_device_s` | The prefill on the device. This is the host clock around each prefill call to the device, added up over all calls. It includes the transfer of the inputs and outputs and the call overhead, so it is more than the kernel time alone. |
| `prefill_prep_s` | Host work that prepares the prefill inputs (embedding lookup, masks). |
| `prefill_host_s` | The final norm and the language-model head at the last prompt position, which give the first token. When the build runs the head on the device, that device call is in this figure too. It is not in `prefill_device_s` or in `prefill_dispatches`. |
| `prefill_dispatches` | The number of device calls in the prefill. |
| `prefill_rows` | The prompt positions the prefill calls computed for one sequence, padding included. |
| `output_tokens_per_s` | Decode speed of one request, after the first token. |
| `prompt_tokens`, `generated_tokens` | The sizes that were timed. |

A figure that a key cannot give for this model or build is `null`. For example, the prefill parts are `null` for a split-batch build (`--prefill-batch-size 1` with a larger decode batch), because each sequence is prefilled separately and only its whole time is measured.

Know these points before you compare a measurement with a device-only simulation of the same prompt and answer sizes:

- The device can compute more than `N` prompt positions. `prefill_rows` gives the number that it computed. A model built with a prefill chunk length takes a long prompt in chunks, one device call for each chunk, and pads the last chunk to its full width. The part of the prompt that does not fill a whole chunk either goes through one more padded chunk or through the decode graph, one call for each token. The build decides this for each prompt; `prefill_rows` and `prefill_dispatches` show which way it went. A prefill graph without chunks is compiled for the whole context, so it computes the whole context for any prompt. Every call, with its transfers, is part of `prefill_device_s` and of `ttft_s`.
- A batched build carries the prompt in every lane, so `prefill_device_s` is the cost of all lanes together. Compare a batch-1 simulation with a batch-1 build.
- A model with an MTP (multi-token prediction) layer, such as `qwen3.8-27b`, guesses tokens ahead during the decode and checks them in one device call. When the build has the MTP graphs it always decodes this way; there is no setting to turn it off when you run it. Two effects follow. First, one decode step can give more than one token, and how many guesses are kept depends on the text: the prompt from `--prompt-tokens` repeats one sentence, and with `--ignore-eos` the model writes on after its natural end, so both can change `output_tokens_per_s`. Second, after the first token, the MTP layer reads the whole prompt one time. That cost is in the time to the second token, so it is in the decode figures, not in `ttft_s` or in the prefill. Compare `output_tokens_per_s` with a simulation that does not guess ahead with both effects in mind.

---

## See also

- [axzoo](../reference/tools/axzoo.md): every `axzoo` command and option
- [LLM and VLM Inference on Europa](llm-vlm-europa.md): prebuilt text LLMs and the Qwen3-VL image and video page for Europa cards, with no build step
- [axmonitor](axmonitor.md): monitor memory and temperature during LLM inference
- [axdevice](../reference/tools/axdevice.md): verify your hardware has sufficient AIPU memory
