---
title: "LLM and VLM Inference on Europa"
---
# LLM and VLM Inference on Europa

Run a prebuilt text LLM (terminal chat) or the Qwen3-VL vision-language demo (web page) on a Europa card. Both use prebuilt artifacts downloaded from `media.axelera.ai` — no compilation.

> [!NOTE]
> This page covers prebuilt artifacts that only run on Europa cards. To build a language model from the zoo yourself, for Metis or for Europa (with `--generation EUROPA`), see [LLM Inference](llm.md).
> On native Windows, follow
> [Windows Setup](windows-setup.md#run-an-llm-or-the-qwen3-vl-demo-on-europa) instead.

---

## Prerequisites

- Voyager SDK 1.9.0a3 or later installed from the repository with `quick-start.sh` (see [Install the Voyager SDK](sdk-install.md)), and its environment active:
  ```bash
  source venv_<version>/bin/activate     # e.g. venv_1.9.0a3
  ```
- A Europa card listed by `axdevice` (the name looks like `europa-0-[x]-0`).
- Outbound internet access: artifacts come from `media.axelera.ai`, tokenizers from Hugging Face.
- Set `AXELERA_METIS_DEVICE` to the card name if the host has more than one device; the VLM demo has no `--device` flag, and the LLM chat also accepts `--device <name>`. (The variable keeps its historical name; it selects any Axelera AI device, Europa included.)
- Artifacts are large (1.5–14 GiB) and are cached under `$HOME/.cache`. If your home directory is on a network filesystem, keep the cache local, for example `export AXELERA_ARTIFACT_CACHE=/localhome/<user>/axelera_artifacts` (or run with `HOME=/localhome/<user>`).

Only one process can hold the card at a time — stop the LLM chat before starting the VLM demo, and vice versa.

---

## Text LLM: download and chat

Download and unpack a prebuilt artifact (Qwen3-0.6B, context 256, 1.5 GiB — about a minute):

```bash
mkdir -p ~/llm-artifacts && cd ~/llm-artifacts
curl -# -O https://media.axelera.ai/artifacts/prebuilt/europa-eap/precompiled_europa/fast_llm_multicore/qwen3-0.6b-256.tar.gz
tar xf qwen3-0.6b-256.tar.gz     # use `tar xf`, not `tar xzf` -- see the note below
```

Start the chat **from the SDK root**, so it runs the SDK's own `model_axscript` (the `axelera-zoo` wheel carries a copy too, for hosts without an SDK tree):

```bash
cd <sdk-root>
AXELERA_METIS_DEVICE=europa-0-[x]-0 python -m model_axscript.llm.chat \
  --artifact-dir ~/llm-artifacts/qwen3-0.6b-256 \
  --generation EUROPA --temperature 0
```

The tokenizer is fetched from Hugging Face on first run, then the REPL opens. `/reset` clears the history, `/exit` or Ctrl-D quits.

Other artifacts follow the same URL pattern, `fast_llm_multicore/<model>-<context>.tar.gz`:

| Model | Contexts |
|---|---|
| `qwen3-0.6b`, `qwen3-1.7b`, `qwen3-4b` | 256, 1024, 2048, 4096 |
| `qwen3-8b`, `qwen3-14b` | 1024, 2048, 4096 |
| `llama-3.2-1b`, `llama-3.2-3b-instruct`, `llama-3.1-8b-instruct` | 256, 1024, 2048, 4096 |

Useful flags: `--max-new-tokens` (default 256), `--temperature` (0 = greedy, default 0.7), `--system <prompt>`. `--generation EUROPA` selects the Europa core layout and is required.

---

## VLM: Qwen3-VL web demo

```bash
AXELERA_METIS_DEVICE=europa-0-[x]-0 python -m axelera.zoo.demo.qwen3vl
```

On first run this downloads the prebuilt Europa Qwen3-VL-8B artifact (**13.9 GiB**, not resumable — do not interrupt it), unpacks it (~1–2 min) and loads the model onto the card (~10 s). It then serves a Gradio page on port 7860.

Open `http://<host>:7860` in a browser. If the host is remote and the port is not reachable, bind locally and tunnel:

```bash
# on the host
AXELERA_METIS_DEVICE=europa-0-[x]-0 python -m axelera.zoo.demo.qwen3vl --host 127.0.0.1
# on your machine
ssh -N -L 7860:localhost:7860 <host>      # then open http://localhost:7860
```

Useful flags: `--artifact-dir` (use an already unpacked artifact), `--max-new-tokens` (default 128), `--frames` (video frames sampled, default 16), `--port`, `--host`. Stop the demo with Ctrl-C.

To time a VLM at an exact prompt size, use `python -m model_axscript.vlm benchmark <model> --prompt-tokens N`. `N` is exact. For Qwen3-VL it counts a text prompt alone, and a list such as `1024,2048` times each size; [Measure LLM performance](llm.md#measure-llm-performance) says what `N` counts for each model.

---

## Available models

Updated 2026-09-06.

> [!IMPORTANT]
> The sizes below are **file sizes** — the size of the `.tar.gz` you download — not the size of
> the model once it is loaded. Plan disk space from them, not device memory. Every model listed
> here requires a Europa card with **32 GB of DDR**.

### Text LLM

Base URL: `https://media.axelera.ai/artifacts/prebuilt/europa-eap/precompiled_europa/fast_llm_multicore/`
File name: `<model>-<context>.tar.gz`

File size, by context length:

| Model | 256 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| `qwen3-0.6b` | 1.5 GiB | 1.5 GiB | 1.7 GiB | 2.0 GiB |
| `qwen3-1.7b` | 3.9 GiB | 3.9 GiB | 4.1 GiB | 4.4 GiB |
| `qwen3-4b` | 8.4 GiB | 8.5 GiB | 8.7 GiB | 9.1 GiB |
| `qwen3-8b` | — | 17.9 GiB | 18.2 GiB | 18.7 GiB |
| `qwen3-14b` | — | 31.0 GiB | 31.4 GiB | 32.2 GiB |
| `llama-3.2-1b` | 3.0 GiB | 3.1 GiB | 3.2 GiB | 3.5 GiB |
| `llama-3.2-3b-instruct` | 6.8 GiB | 7.0 GiB | 7.1 GiB | 7.5 GiB |
| `llama-3.1-8b-instruct` | 17.1 GiB | 17.3 GiB | 17.5 GiB | 18.0 GiB |

Example: `qwen3-4b` at a 2048-token context is
`https://media.axelera.ai/artifacts/prebuilt/europa-eap/precompiled_europa/fast_llm_multicore/qwen3-4b-2048.tar.gz`

### VLM

Base URL: `https://media.axelera.ai/artifacts/prebuilt/europa-eap/precompiled_europa/vlm_axscript/`
File name: `<model>-ctx-len-4096-8-cores-europa.tar.gz` (all are 4096-token context, 8 cores)

| Model | File size |
|---|---|
| `smolvlm2-256m-video-instruct` | 0.4 GiB |
| `smolvlm2-500m-video-instruct` | 0.8 GiB |
| `lfm2.5-vl-450m` | 0.8 GiB |
| `smolvlm2-2.2b-instruct` | 3.4 GiB |
| `qwen3-vl-2b-instruct` | 3.5 GiB |
| `lfm2.5-vl-3b` | 5.0 GiB |
| `ministral-3-3b-instruct-2512` | 6.2 GiB |
| `qwen3-vl-8b-instruct` | 13.9 GiB |
| `ministral-3-8b-instruct-2512` | 14.5 GiB |

`qwen3-vl-8b-instruct` is what the demo downloads when no `--artifact-dir` is given. To use a
different one, download and unpack it as below and pass `--artifact-dir`.

### Downloading and extracting

Use `tar xf` for **both** families. Build the URL from the base URL and file name above.

```bash
BASE=https://media.axelera.ai/artifacts/prebuilt/europa-eap/precompiled_europa

# a text LLM -- qwen3-4b at a 2048-token context
curl -# -O $BASE/fast_llm_multicore/qwen3-4b-2048.tar.gz
tar xf qwen3-4b-2048.tar.gz
# -> ./qwen3-4b-2048/   pass this to --artifact-dir

# a VLM -- qwen3-vl-2b-instruct
curl -# -O $BASE/vlm_axscript/qwen3-vl-2b-instruct-ctx-len-4096-8-cores-europa.tar.gz
tar xf qwen3-vl-2b-instruct-ctx-len-4096-8-cores-europa.tar.gz
# -> ./qwen3-vl-2b-instruct-ctx-len-4096-8-cores-europa/   pass this to --artifact-dir
```

Each archive unpacks into a single directory named after the archive; that directory is what
`--artifact-dir` expects.

> [!NOTE]
> Use `tar xf`, never `tar xzf`. The two families are stored differently: the **text-LLM**
> archives are *not* compressed despite their `.tar.gz` name, so `tar xzf` fails on them with
> `gzip: stdin: not in gzip format`, while the **VLM** archives really are gzipped. `tar xf`
> detects both, so it is the one command that always works.

> [!NOTE]
> The directory itself is not browsable — the CDN serves objects but does not list them. Build
> the URL from the name and context above.

---

## Further reading

- [LLM Inference](llm.md): building an LLM artifact yourself with `axzoo build`, for Metis by
  default or for Europa with `--generation EUROPA`. Either way it produces your own build, not
  the prebuilt artifacts this page downloads.
