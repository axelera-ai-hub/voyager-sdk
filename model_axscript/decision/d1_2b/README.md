# d1-2B

Status: **ready** on Metis. This folder is the AxScript (ALTO-direct) port of
[`LiquidAI/d1-2B`](https://huggingface.co/LiquidAI/d1-2B), a decision model: it reads a state
(text, and optionally one picture) and typed questions about it, and returns a probability per
option of each question from one prefill per question, without generating text.

## What runs where

| part | where | what |
|---|---|---|
| vision tower + connector | device | the LFM3-VL-2B tower at 512x512 (256 image tokens per picture) |
| decoder | device | the LFM3 decoder, `lfm3vl-d1-metis-opt`: LFM3-VL's graph with d1's full-attention mask |
| final norm + LM head | host | the tied head, read at the row's last token only |
| readout | host | each option's best single-token spelling, divided by `calibration.json`'s temperature, softmaxed |

d1-2B has LFM3-VL-2B's weights' shapes, so the device graph is the
[LFM3-VL-2B](../../vlm/lfm3_vl_2b/__init__.py) build. What differs is how a row is read: d1's
full-attention layers see the whole question row in both directions (every real token, nothing
past the row), while the sliding-window and conv layers stay causal. That mask is a host input,
so the kernels are unchanged. A row must go in as ONE call from slot 0, since a chunk cannot see
the chunks after it, but the call need not span the context: the build also compiles the prefill
graph at 256, 512 and 1024 rows, and a row runs through the narrowest that holds it, else the
full-context graph.

`../shared/d1.py` renders a question as d1 was trained to read it (ChatML, the state as written
or as indented JSON, `QUESTION:`, the options and a reply instruction, then an empty reasoning
block) and defuses any special token in the caller's text, so a state cannot close the turn. The
prompt strings are the layout the checkpoint was trained on and are reproduced as such; the code
around them is this tree's own.

The build is prefill only (d1 never decodes) and writes `d1.json` beside the towers: the
checkpoint's `calibration.json` temperatures, its d1 flags and what was calibrated on (the decision
rows and the DocVQA pictures). Both legs score with that snapshot and the artifact's own
tokenizer. A checkpoint declaring another attention layout than `d1_attention: set` or another
prompt layout than 1 is refused by name, at build and at load.

Served question types: `noul` (yes/no), single `choice` (up to 26 options) and `score` (2 to 10
levels), one question per prefill. Refused by name for now: multiple choice, the pointer reads
(`text`, `number`, `date`), `estimate`, `box` and `boxes`, and several questions packed after one
state. A `score` answer is the argmax level, where d1's own API reports the median level.

## Validated context lengths

**Validated context lengths:** 512, 1024, 2048, 4096

Any other `context_len` is refused at build time; the live list is `supported_context_lens` in
`../shared/d1_card.py`. A question row (state, question and any picture's 256 tokens) must fit
the context: a longer row is skipped, never truncated, because the answer slot is its last
token. At the default 2048, rows over 2048 tokens are not scored on either leg (165 of
kev-hard-v1's 1088 questions; none of Typed Decisions' or ImajevBench's); a 1024 or 512 build
skips more and a 4096 build fewer, and at 512 a row with a picture keeps only 256 tokens for its
state and question.
The calibration rows are filtered to the built context the same way. A 4096 build needs an ALTO
that tiles RoPE over the sequence when one heads tile would fill L1: without it, ALTO's RoPE op
stages its whole 2 MiB table in L1
beside one head's input and output, which fills L1 exactly, and the compile fails with an L1
overflow. That tiling is in ALTO 1.10.0a2.post15 and later; on 1.10.0a2.post4 the 4096 compile
fails. The 4096 row in the report was built on a later ALTO development commit, recorded in its
`toolchain`.

## How to build and run it

```
python -m model_axscript.decision build d1-2b
python -m model_axscript.decision run d1-2b '{"state": "...", "questions": {"q": {"type": "noul", "instructions": "..."}}}' --device <dev>
python -m model_axscript.decision run d1-2b '<request>' --fp32 --device <dev>   # adds the fp32 reference column
python -m model_axscript.decision build d1-2b --batch-size 4 --output-dir <batched-dir>
python -m model_axscript.decision benchmark d1-2b --output-dir <batched-dir> --device <dev>
```

`--batch-size N` builds the decoder for N question rows per call. A batched build is for `run`,
`benchmark` and `axzoo report d1-2b --backend axscript --batch-size N --measure perf` only: they
send a request's questions N rows per call, left-padded to the longest. `axzoo eval` refuses it,
because a decision is scored at batch 1 against the fp32 leg. A padded row writes its keys on the
lanes it has alone, so it matches its batch-1 run within the batch graph's own rounding: measured
at ctx 2048 and batch 4, 550 of 550 decisions equal their batch-1 ones, 549 with bit-identical
probabilities. That needs the call to end at least 63 slots before the context. A call whose
longest row is wider than every rung below the context (256 at ctx 512, 512 at ctx 1024, 1024 at
ctx 2048 and 4096) goes through the whole-context graph instead, so its padded rows keep the shared
slots and a row near a tie can answer differently from batch 1; a warning says so per call. At ctx
2048 every Typed Decisions row (668 tokens at most, 923 with a picture) takes a rung. At ctx 512
most rows (median 347 tokens) do not, and at ctx 1024 every row over 512 tokens does not.

A request may carry one picture: `"media": [{"type": "image", "path": "<file>"}]`. It is
stretched to the compiled 512x512 grid whatever its size (d1's own processor keeps the aspect
ratio at a variable size; this port has one compiled geometry), so a picture far from square is
seen distorted.

Accuracy: `axzoo eval d1-2b --backend axscript` scores Typed Decisions' test split on both legs
(the most probable option against gold's most probable option, as the benchmark's scorer counts
it). ImajevBench is registered in evalsuite as `imajev-bench` (labeled `dev` and `calibration`
splits; each question becomes a choice with Unknown appended, the benchmark's direct-option
interface).

At the default context 2048:

| benchmark | device | fp32 | the checkpoint's card |
|---|---|---|---|
| Typed Decisions, test (2,000 questions) | 61.15% | 60.50% | 61.3 |
| ImajevBench v2.0-lite, dev (173 items, 148 with a picture) | 69.94% | 72.25% | 75.5 (test split, labels withheld) |
| kev-hard-v1, test (923 of 1088 questions) | 60.02% | 59.48% | none |

ImajevBench's pictures are AI-generated and are stretched to 512x512 here (see above), so its
row says how the device tracks fp32 on pictures, not how d1 does on photographs.
