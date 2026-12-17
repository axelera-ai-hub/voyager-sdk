# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""What a decoder's DDR footprint does as `context_len` grows.

`context_len` is not a free knob: two device buffers scale with it, and one of them scales
QUADRATICALLY, which is why raising it fails at prefill rather than degrading. Both come
straight off the layer kernel's buffer declarations, so this is arithmetic rather than a
guess, and it can be evaluated before the multi-minute compile instead of discovered as a
device hang minutes later.

The two terms, per the kernel, and they do NOT scale the same way with layer count:

    k_cache / v_cache : (batch, num_kv_heads, context_len, head_dim_pw) int8x64
                        -> batch * num_kv_heads * context_len * padded_head_dim bytes, x2,
                           PER LAYER. LINEAR in context_len and in batch, and lives for the
                           whole generation. Allocated once per layer, so the model total is
                           x num_layers.

    attn_mask         : (batch, num_q_heads, seq_len, context_len // 64) float32x64
                        -> batch * num_q_heads * seq_len * context_len * 4 bytes, ONCE PER
                           MODEL. seq_len == context_len during PREFILL (it is 1 when
                           decoding), so this is QUADRATIC in context_len (but only LINEAR in
                           batch) on the prefill graph. It is a `shared_input`: every layer's
                           KernelCall binds the same tensor name, so the compiler allocates
                           ONE buffer for the whole model, not one per layer. Multiplying
                           this term by num_layers over-counts by that factor.

Which term leads therefore depends on the size, and the crossover is real. Setting the two
equal gives it in closed form (the shared `batch` factor cancels, so the crossover context_len
does not move with batch_size):

    num_q_heads * ctx^2 * 4  ==  num_layers * 2 * num_kv_heads * ctx * padded_head_dim

For Qwen2.5-0.5B (24 layers, 2 KV heads, 14 Q heads, padded head dim 128) that is ctx 219.4.
Below it the CACHE total leads (at 128: mask 0.9 MiB against 1.5 MiB of cache across all
layers, 0.58x); above it the mask does, and pulls away quadratically (2.33x at 512, 4.67x at
1024, 9.33x at 2048, where 224 MiB of mask sits against 24 MiB of cache). So the mask wins at
every size that matters even though it does not win at the smallest. That is why a too-large
context dies at prefill specifically, and why `phases=("decode",)` exists - it skips that
buffer entirely, trading prefill throughput for the headroom.

Comparing the mask against ONE layer's cache instead of the model's total is what makes it
look like a fixed 14x-to-224x dominance. Those are per-layer ratios; the whole-model ones
are 0.58x and 9.3x.

These are the context-dependent terms ONLY. Weights, activations and allocator overhead are
not modelled, so a total here would be a fiction - compare the terms across context lengths,
do not read the sum as a device footprint.
"""

from __future__ import annotations

from dataclasses import dataclass

PWORD = 64
_MIB = 1024 * 1024


def padded_head_dim(head_dim: int) -> int:
    """Physical head dim after the design-P padding the kernels apply.

    Mirrors `_design_p_dims`: the half-dim rope freqs occupy whole PWORD blocks and the head
    is padded to twice that. A no-op when head_dim is already a multiple of 2*PWORD.
    """
    rope_dim_pw = (head_dim // 2 + PWORD - 1) // PWORD
    return 2 * rope_dim_pw * PWORD


@dataclass(frozen=True)
class ContextMemory:
    """DDR bytes that depend on `context_len`, split by term.

    The terms are NOT in the same unit, so read the field docs before summing them:
    the caches are per layer and the masks are per model. `summary()` does the scaling.
    """

    context_len: int
    num_layers: int
    kv_cache_bytes: int
    """K and V for ONE layer. Model total is this x `num_layers`."""
    prefill_mask_bytes: int
    """The whole model's prefill mask. A `shared_input`, allocated once; do NOT x num_layers."""
    decode_mask_bytes: int
    """The whole model's decode mask. Shared like `prefill_mask_bytes`."""

    @property
    def kv_cache_mib(self) -> float:
        return self.kv_cache_bytes / _MIB

    @property
    def prefill_mask_mib(self) -> float:
        return self.prefill_mask_bytes / _MIB

    def summary(self) -> str:
        """One line for a build log or a report row.

        Takes no layer count: it is already fixed by the estimate, and passing it again let a
        caller report a 24-layer model's cache as a 48-layer total.
        """
        return (
            f"context_len={self.context_len}: "
            f"kv cache {self.kv_cache_mib * self.num_layers:.1f} MiB over "
            f"{self.num_layers} layers, "
            f"prefill attn mask {self.prefill_mask_mib:.1f} MiB shared by all layers "
            f"(quadratic; {self.decode_mask_bytes / 1024:.1f} KiB when decoding)"
        )


#: `layer_types` entries whose layer holds a KV cache (a sliding window still holds one).
#: `sliding` / `full` are Domyn Edge's spellings; they also key its kernel kinds.
KV_LAYER_TYPES = frozenset({"full_attention", "sliding_attention", "sliding", "full"})


def kv_cache_layers(model_config: dict) -> int:
    """How many layers of an exported model config hold a KV cache.

    A hybrid decoder keeps K/V only in its attention layers; the rest carry recurrent or conv
    state. Read from what the config states: `layer_types`, else LFM2's `full_attn_idxs` plus
    LFM3's sliding-window `swa_idxs`, else Qwen3.5's `full_attention_interval`, else every layer
    (a dense decoder).
    """
    layer_types = model_config.get("layer_types")
    if layer_types:
        return sum(1 for kind in layer_types if kind in KV_LAYER_TYPES)
    attention_idxs = model_config.get("full_attn_idxs")
    if attention_idxs is not None:
        return len(attention_idxs) + len(model_config.get("swa_idxs") or ())
    layers = int(model_config["num_hidden_layers"])
    interval = model_config.get("full_attention_interval")
    return layers // int(interval) if interval else layers


def kv_layer_head_dims(model_config: dict) -> list[int]:
    """The head width of every layer that holds a KV cache, in layer order.

    One `head_dim` for most decoders. Domyn Edge's full-attention layers are wider than its
    sliding ones and state theirs as `full_head_dim`, so sizing every layer at `head_dim`
    would count those caches at a quarter of their size.
    """
    head_dim = int(
        model_config.get("head_dim")
        or model_config["hidden_size"] // model_config["num_attention_heads"]
    )
    full = int(model_config.get("full_head_dim") or head_dim)
    layer_types = model_config.get("layer_types")
    if layer_types:
        return [
            full if kind == "full" else head_dim for kind in layer_types if kind in KV_LAYER_TYPES
        ]
    return [head_dim] * kv_cache_layers(model_config)


def context_memory(
    context_len: int,
    *,
    num_layers: int,
    num_kv_heads: int,
    num_q_heads: int,
    head_dim: int,
    decode_batch_size: int = 1,
    prefill_batch_size: int | None = None,
) -> ContextMemory:
    """The context-dependent DDR terms at `context_len`."""
    if context_len < 1:
        raise ValueError(f"context_len must be >= 1 (got {context_len})")
    if prefill_batch_size is None:
        prefill_batch_size = decode_batch_size
    phys_head_dim = padded_head_dim(head_dim)
    kv = decode_batch_size * 2 * num_kv_heads * context_len * phys_head_dim  # K and V
    return ContextMemory(
        context_len=context_len,
        num_layers=num_layers,
        kv_cache_bytes=kv,
        # float32 mask, seq_len == context_len while prefilling.
        prefill_mask_bytes=prefill_batch_size * num_q_heads * context_len * context_len * 4,
        decode_mask_bytes=decode_batch_size * num_q_heads * 1 * context_len * 4,
    )
