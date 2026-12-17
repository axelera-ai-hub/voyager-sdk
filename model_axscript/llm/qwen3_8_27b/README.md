# Qwen3.8-27B on Europa

Qwen3.8-27B (`Qwen/Qwen3.8-27B`) on one Europa card: a hybrid spine of 48 DeltaNet and 16
attention layers, AxQ8 GPTQ weights, and the embedding, norms, `lm_head` and top-64 sampling on
the device, so the host only moves token ids. It decodes speculatively with its own MTP layer:
greedy output is token-identical to plain decode. Implementation `qwen3.8-europa-axq`, 8 cores,
prefill in 128-row chunks.

```
python -m model_axscript.llm build qwen3.8-27b --seq-len 32768
python -m model_axscript.llm run qwen3.8-27b "The capital of France is" --device europa-0-2-0
python -m model_axscript.llm benchmark qwen3.8-27b --device europa-0-2-0
```

## Hardware

Europa only (`SUPPORTED_GENERATIONS = ("EUROPA",)`): the door refuses any other `--generation`
before it downloads or calibrates anything. A load needs a card exposing the full Europa DDR
(`REQUIRED_DEVICE_MEMORY_GIB = 64`: `run`, `benchmark`, `eval` and `axzoo run` refuse a smaller
card by name before loading):
the 32768 build asks for about 17 GiB on DDR0, so a 32 GiB card that exposes less refuses it at
load (`Out of DDR0 device memory`). Measured on a 64 GiB card (232p). The artifact carries 28
graphs (prefill, decode and the MTP verify / draft / commit variants); a runtime whose executor
cannot hold that many job descriptors refuses it at load (`LoadJobDescriptor ... Out of
memory`).

## Batching

A split build decodes four sequences in one device call, at every context length:

```bash
python -m model_axscript.llm build qwen3.8-27b --prefill-batch-size 1 --decode-batch-size 4
```

Each sequence is prefilled on its own (`prefill_slot0..3`, the batch-1 prefill bound to that
sequence's row of every cache), and one decode call then advances all four, each at its own
position: the four rows share one stream of the weights, and each row's DeltaNet state, KV
cache, K scales and V sums are its own. `axzoo report qwen3.8-27b --backend axscript --measure
perf --batch-size 4 --split-batch` measures it; its rows sit beside the batch-1 rows in the
report. A uniform batch (`--batch-size 4`) is refused: the prefill is not batched.

Measured at 128 to 65536. At 32768 and 65536 every cache tensor of a split-4 build lands in one
memory pool (5.1 GB and 9.6 GB), and the released runtime refuses it at load ("zero-init H2D for
pool 'cache_pool' submit failed"): it stages the pool's zeros in one host buffer, whose size
libaxldev records in 32 bits. Those two rows were measured with the runtime fixes on their way:
the v2 executor zeroing a pool in chunks (enough for 32768), and libaxldev's 64-bit `MemCopy`
device offset (needed for 65536 as well). Until a runtime carries them, batch 1 serves those sizes.

The MTP speculative decoding stays at batch 1: its verify, draft and commit graphs serve one
sequence's turn, so a split build compiles none of them, and a batch-1 build keeps them all.

The KV cache is the part that grows with the context: 16 attention layers x 4 kv heads x 256
channels, K and V in int8, so 32 KiB a token: 1 GiB per sequence at 32768 and 2 GiB at 65536.
The compiled artifact's device memory measured 28.9 GiB at 32768 and 30.0 GiB at 65536 (the
report rows' `ddr_mib`), which grows by about that much, as the rows' `kv_cache_mib` estimate
says. A split build holds four sequences' KV (8 GiB at 65536) plus each sequence's own
DeltaNet state (48 layers x 48 value heads x 128 x 128 float32, 144 MiB a sequence).

## Validated context lengths

**Validated context lengths:** 128, 256, 512, 1024, 2048, 4096, 32768, 65536

Any other `context_len` is refused at build time. Every size above is an artifact that
`axzoo report qwen3.8-27b --backend axscript` measured on a Europa card; the same command
measures it on yours. The chunk stays 128 at every size: it divides each
of them, and the kernel prefills in 128-row chunks.

The default build stays at 32768; build the 64k one with `--seq-len 65536`, and measure that
size alone with `axzoo report qwen3.8-27b --backend axscript --context-size 65536`.

The live list is `supported_context_lens` in this folder's `make_config`, and the refusal prints
it, so the list above is a copy and that field is the source of truth. Widening it is an
on-chip measurement, never an edit to make a build pass.
