//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Append this chunk's PER-TOKEN K dequant scales to the KV cache's scale slab, fp32 on the
// AI core's RVV unit.
//
//     upd   ADDRESS -- (bh, cap, lanes) f32, act_had_quant_i8_rvv's row scales: ONE PWORD
//                      PER TOKEN, the value broadcast across all 64 lanes. Lane 0 of the
//                      first n_upd rows per head is what gets written.
//     full  ADDRESS -- (bh, ctx) f32, the slab, written IN PLACE at [pos : pos + n_upd)
//     pos   ADDRESS -- uint64x64 buffer, the 0-indexed cache write offset
//     bh, ctx_len, cap, lanes, n_upd  UINT64 (compile-time)
//
// Both slabs are ADDRESS rather than DLTENSOR, so their extents arrive as arguments. The
// shapes were convenient but the DLTENSOR form forced the caller to stage the whole slab
// through L1 -- a positional A.extern's DDR write is invisible to the graph, so the write
// back had to be an atomic.copy. Those copies were whole-buffer, and one head's region is
// exactly ctx floats, so compact buffer allocation flattened them to an access of `ctx`
// lanes: fine to 16384, and at 32768 it wraps the int16 lane field and the build dies with
// "Check failed: lanes > 1 (-32768 vs. 1)". Writing DDR here removes the ceiling and the
// 512 KB round trip with it.
//
// Why an RVV kernel rather than a DMA extern like update_kv_cache:
//
//   * The write offset is a RUNTIME value. `atomic.strided_write` takes only a compile-time
//     offset, which is exactly why update_kv_cache is an A.Invoke + call_extern. An RVV
//     kernel does its own pointer arithmetic, so seq_pos is just a value it reads.
//   * One scale is 4 bytes, so a decode write is 4 bytes at offset seq_pos*4 -- 64-byte
//     aligned only 1 step in 16. update_cache's DMA asserts that alignment and would reject
//     15 of every 16 decode steps. Vector stores have no such constraint, and at this volume
//     DMA setup would dominate the transfer anyway.
//   * dma_start/dma_poll are declared only in the OMEGA headers; Europa's dma.h exposes the
//     lower-level dma_load_command/dma_poll_idle. An RVV kernel cannot reuse update_cache's
//     body even though that body is registered for europa.
//
// Both inputs are invalidated first (ax_dcache_guard, from _had_quant_common.c, which
// bounds the cost -- the slab is 256 KB at ctx 32k and invalidating it outright would be
// ~128 us per layer per decode step). Being vector-only is NOT a defence -- that claim, which
// this file used to make, is contradicted by _imc_mm_quant (vector-only, one matmul in ~10,000
// wrong until it invalidated) and by axq_attn_prep_rvv, which reproduced it outright. `upd` is
// small and read once per step, which is the worst case for staleness: it never self-evicts.
//
// The slab is indexed by TOKEN, not by PWORD block: a chunk may start and end mid-block, so
// there is no alignment to exploit and the store is a flat run per head.
//
// The LOAD is strided, because the two layouts disagree: the producer emits one broadcast
// PWORD per token (so its row_params can feed matmul_dpu_chain directly) while the slab
// packs 64 TOKENS per PWORD (so axq_sdpa's key_token_scale view is an identity reshape and
// lane j of element i is token i*64 + j). Gathering lane 0 with a stride-256B vlse is what
// bridges them, and it costs nothing over a contiguous load at this width.

static int
rvv_axq_kscale_update(cfunc_ctx_t *ctx)
{
  // One sequence: every slab at lane 0's position.
  return ax_kscale(ctx, ctx->api->get_uint64_arg(ctx, 3));
}
