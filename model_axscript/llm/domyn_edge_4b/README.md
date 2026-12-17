# Domyn Edge 4B on Europa

Domyn Edge (`domyn/Domyn-Edge-Base`, Apache-2.0) on one Europa card: a 3.9B dense decoder whose
36 layers come in two kinds, 24 RoPE sliding-window layers (1024-token window, 64-wide heads) and
12 NoPE full-attention layers (256-wide heads), with sandwich RMSNorms around attention and the
MLP. It runs on the Qwen3 multicore kernel as implementation `domyn-edge-multicore`: attention in
W8A8, the MLP in AxQ8_H, and the `lm_head` on the device, padded to whole PWORDs. 8 cores,
prefill in 128-row chunks.

```
python -m model_axscript.llm build domyn-edge-4b --seq-len 2048
python -m model_axscript.llm run domyn-edge-4b "The capital of France is" --device europa-0-2-0
python -m model_axscript.llm benchmark domyn-edge-4b --device europa-0-2-0
```

## Hardware

Europa only (`SUPPORTED_GENERATIONS = ("EUROPA",)`): the door refuses any other `--generation`
before it downloads or calibrates anything. Measured on a 64 GiB card (232p).

## Validated context lengths

**Validated context lengths:** 128, 256, 512, 1024, 2048

Any other `context_len` is refused at build time. Every size above is an artifact that
`axzoo report domyn-edge-4b --backend axscript` measured on a Europa card; the same command
measures it on yours. The chunk stays 128 at every size: it divides each
of them. Up to 1024 the sliding window covers the whole context, so the two layer kinds differ
only in their heads and RoPE there.

The model leans on its BOS token (`<|beginoftext|>`) as an attention sink. A window scored from
position 0 without it is poor until about a thousand tokens of context have built up, so the
report's short-context perplexities are high on BOTH legs, the fp32 reference included: on the
probe's first 2048 wikitext tokens the reference scores 8753 at 128-token windows without BOS and
17.4 with it, and 5.9 against 6.0 at 2048. The zoo scores every card without a BOS, so these rows
compare with the other cards' rows; they say nothing about the device, which tracks the reference.

4096 is not offered: there the full layers' attention spans 64 key blocks of 256-wide heads,
which `scaled_dot_product_attention` cannot map onto the MVM, so the compile fails. Reaching it
needs a different attention kernel for those layers.

The live list is `supported_context_lens` in this folder's `make_config`, and the refusal prints
it, so the list above is a copy and that field is the source of truth. Widening it is an
on-chip measurement, never an edit to make a build pass.
