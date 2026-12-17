//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Zero the V cache from the live length to the tile boundary past what was written, or to
// the end of the context at a sequence start.
//
//     v_full  ADDRESS -- (batch, kv_heads, ctx, head_dim) int8, written IN PLACE
//     pos     ADDRESS -- uint64x64 buffer, this call's 0-indexed cache write offset
//     mask    ADDRESS -- float32, 1.0 per REAL token slot of the n_upd this call wrote
//     bh, head_dim, ctx_len, n_upd, tile_len  UINT64 (compile-time)
//     zero    ADDRESS -- int8 zeros of zero_bytes (UINT64), the DMA source
//
// axq_sdpa stores P on the unsigned 255 grid as q - 128, so a masked key contributes
// -128 * V[r] and _flash_vsum's +128 * sum_j V[j] cancels it, in float18: exact only where
// the masked rows are ZERO. V must be zero beyond the live length.
//
// The live end is seq_pos + popcount(mask), not seq_pos + n_upd: a padded chunk writes its
// pad rows' nonzero V too. The run ends at the tile boundary past what was written; a tile
// wholly beyond the live end is masked and beta-annihilated. A sequence start clears the
// whole context instead: decode never clears, and an earlier sequence's V would leak.
//
// DMA from a zeros constant, not vector stores: DDR stores miss per line.

static int
rvv_axq_vzero_tail(cfunc_ctx_t *ctx)
{
  int8_t *v_full = (int8_t *) ctx->api->get_address_arg(ctx, 0);
  const uint64_t seq_pos = *(const uint64_t *) ctx->api->get_address_arg(ctx, 1);
  const float *mask = (const float *) ctx->api->get_address_arg(ctx, 2);
  const uint64_t bh = ctx->api->get_uint64_arg(ctx, 3);
  const uint64_t head_dim = ctx->api->get_uint64_arg(ctx, 4);
  const uint64_t ctx_len = ctx->api->get_uint64_arg(ctx, 5);
  const uint64_t n_upd = ctx->api->get_uint64_arg(ctx, 6);
  const uint64_t tile_len = ctx->api->get_uint64_arg(ctx, 7);
  const int8_t *zero = (const int8_t *) ctx->api->get_address_arg(ctx, 8);
  const uint64_t zero_bytes = ctx->api->get_uint64_arg(ctx, 9);

  if (tile_len == 0 || head_dim == 0)
    return 1;
  uint64_t n_real = 0;
  for (uint64_t i = 0; i < n_upd; i++)
    n_real += (mask[i] != 0.0f);
  // Clamp rather than fail: seq_pos is a runtime value, and a non-zero return loses the device.
  uint64_t live = seq_pos + n_real;
  if (live > ctx_len)
    live = ctx_len;
  uint64_t wrote = seq_pos + n_upd;
  if (wrote > ctx_len)
    wrote = ctx_len;

  // Round what was WRITTEN up to a tile boundary. Exactly on one means the tile
  // just closed; every later tile is fully masked and beta-annihilated. A
  // sequence start clears to the end of the context.
  uint64_t tile_end = seq_pos ? ((wrote + tile_len - 1) / tile_len) * tile_len : ctx_len;
  if (tile_end > ctx_len)
    tile_end = ctx_len;
  if (tile_end <= live)
    return 0;

  const uint64_t rows = tile_end - live;
  const uint64_t nbytes = rows * head_dim;

  for (uint64_t h = 0; h < bh; h++) {
    int8_t *d = v_full + h * ctx_len * head_dim + live * head_dim;
    for (uint64_t i = 0; i < nbytes; i += zero_bytes) {
      if (ax_dma_copy(d + i, zero, nbytes - i < zero_bytes ? nbytes - i : zero_bytes))
        return 1;
    }
  }
  return 0;
}
