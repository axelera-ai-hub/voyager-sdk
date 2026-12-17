//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Per-KV-tile column sums of the int8 V cache, accumulated as tokens are written; the body of
// llm.axq_vsum_update_rvv's three entry points (axq_vsum_update_rvv.c, axq_vsum_verify_rvv.c
// and axq_vsum_update_lane_rvv.c, one row of a batch).
//
//     upd    (kv_heads, cap, hd)      i8   -- this step's new V rows (cap >= n_upd)
//     full   (kv_heads, n_slots, hd)  i32  -- running column sums, PWORD-granule, in place
//     pos    ADDRESS                       -- tokens already in the cache
//     mask   ADDRESS                  f32  -- 1.0 per REAL token slot of the n_upd given
//     vscale (hd,)                    f32  -- per-channel V dequant scale
//     vmean  (kv_heads, n_tiles, hd)  f32  -- OUT: this build's per-tile column means;
//            (kv_heads, n_tiles, n_upd, 2 * hd) for a verify: row r's own, through its
//            token pos + r (its decode step's), then that sum itself (exact in f32), which
//            axq_sdpa owes back for the 255-level grid over exactly the row's visible keys
//     n_upd  UINT64                        -- new row SLOTS this step, pad included
//     tlen   UINT64                        -- tokens per KV tile (axq_sdpa's own tiling)
//
// The state's granule is one PWORD of tokens, which divides every kv_tile, so its shape does
// not depend on the tiling of the graphs sharing it. The sums are int32 and exact, which a
// ones-row on the (float) P@V datapath would not be for the 255-level grid.
//
// Only popcount(mask) of the n_upd rows are real: a padded chunk's pad rows carry nonzero V,
// and the sums are carried state that decode never rewrites.
//
// Reads `upd`, the rows on their way into the cache, not the cache: an Invoke cannot be
// ordered against the DMA that fills the cache.

#ifndef AX_AXQ_VSUM
#define AX_AXQ_VSUM

#define AX_VSUM_SLOT 64 // tokens per state slot; divides every kv_tile

// A verify's `undo` (rows, kv_heads, hd) i32, in place: row r is the V of rows
// r.. in r's slot. The next call starts at the previous one's row `slot` (pos),
// so that row's undo is exactly what the dropped rows added to slot pos / 64;
// it comes out first (slot -1: nothing dropped). Dropped rows in a later slot
// need nothing: that slot is zeroed when a row lands on its first token, and
// nothing reads it before. NULL outside a verify.
static int
ax_vsum(cfunc_ctx_t *ctx, int32_t *undo, int32_t slot, uint64_t lane)
{
  cfunc_dltensor_t upd, full, vscale, vmean;
  ctx->api->get_dltensor_arg(ctx, 0, &upd);
  ctx->api->get_dltensor_arg(ctx, 1, &full);
  const uint64_t *pos_p = (const uint64_t *) ctx->api->get_address_arg(ctx, 2);
  const float *mask = (const float *) ctx->api->get_address_arg(ctx, 3);
  ctx->api->get_dltensor_arg(ctx, 4, &vscale);
  ctx->api->get_dltensor_arg(ctx, 5, &vmean);
  uint64_t n_upd = ctx->api->get_uint64_arg(ctx, 6);
  uint64_t tlen = ctx->api->get_uint64_arg(ctx, 7);

  // (batch, kv_heads, rows, hd): the leading axes are walked flat.
  uint64_t hd = (uint64_t) upd.shape[upd.ndim - 1];
  uint64_t cap = (uint64_t) upd.shape[upd.ndim - 2];
  uint64_t heads = 1;
  for (int32_t a = 0; a < upd.ndim - 2; a++)
    heads *= (uint64_t) upd.shape[a];
  uint64_t n_slots = (uint64_t) full.shape[full.ndim - 2];
  uint64_t n_tiles = (uint64_t) vmean.shape[full.ndim - 2];
  uint64_t own = (vmean.ndim > full.ndim) ? n_upd : 1; // rows with their own means
  uint64_t pos = pos_p[lane]; // lane 0: one sequence; lane b: row b of a batch
  if (tlen == 0 || hd == 0)
    return 1;
  uint64_t n_real = 0;
  for (uint64_t i = 0; i < n_upd; i++)
    n_real += (mask[i] != 0.0f);
  n_upd = n_real;

  const int8_t *ud = (const int8_t *) upd.data;
  int32_t *fd = (int32_t *) full.data;
  const float *vs = (const float *) vscale.data;
  float *md = (float *) vmean.data;
  if (tlen % AX_VSUM_SLOT)
    return 1;
  uint64_t spt = tlen / AX_VSUM_SLOT; // slots per consumer tile

  uint64_t first = pos / AX_VSUM_SLOT;
  for (uint64_t h = 0; undo && slot >= 0 && first < n_slots && h < heads; h++) {
    int32_t *f = fd + (h * n_slots + first) * hd;
    const int32_t *b = undo + ((uint64_t) slot * heads + h) * hd;
    for (uint64_t c = 0; c < hd;) {
      size_t vl = __riscv_vsetvl_e32m2(hd - c);
      __riscv_vse32_v_i32m2(f + c,
          __riscv_vsub_vv_i32m2(__riscv_vle32_v_i32m2(f + c, vl),
              __riscv_vle32_v_i32m2(b + c, vl), vl),
          vl);
      c += vl;
    }
  }
  for (uint64_t h = 0; h < heads; h++) {
    uint64_t i = 0;
    while (i < n_upd) {
      uint64_t t0 = pos + i;
      uint64_t slot = t0 / AX_VSUM_SLOT;
      // A chunk can straddle a slot boundary, so take only the rows that land
      // in this one; the next pass round picks up where it stopped.
      uint64_t room = AX_VSUM_SLOT - (t0 % AX_VSUM_SLOT);
      uint64_t n = (n_upd - i < room) ? (n_upd - i) : room;
      if (slot >= n_slots)
        break; // past the slab: nothing downstream reads it
      int32_t *acc_row = fd + (h * n_slots + slot) * hd;
      for (uint64_t c = 0; c < hd;) {
        size_t vl = __riscv_vsetvl_e32m2(hd - c);
        // Zero at the slot's first token, else accumulate: the slab outlives a
        // sequence, and a slot fills over several calls.
        vint32m2_t acc = (t0 % AX_VSUM_SLOT == 0) ?
                             __riscv_vmv_v_x_i32m2(0, vl) :
                             __riscv_vle32_v_i32m2(acc_row + c, vl);
        for (uint64_t t = 0; t < n; t++) {
          if (undo)
            __riscv_vse32_v_i32m2(undo + ((i + t) * heads + h) * hd + c, acc, vl);
          acc = __riscv_vadd_vv_i32m2(acc,
              __riscv_vsext_vf4_i32m2(
                  __riscv_vle8_v_i8mf2(ud + ((h * cap) + i + t) * hd + c, vl), vl),
              vl);
        }
        // A verify row's undo: the slot's final sum less its sum before that row.
        for (uint64_t t = 0; undo && t < n; t++) {
          int32_t *b = undo + ((i + t) * heads + h) * hd + c;
          __riscv_vse32_v_i32m2(b,
              __riscv_vsub_vv_i32m2(acc, __riscv_vle32_v_i32m2(b, vl), vl), vl);
        }
        __riscv_vse32_v_i32m2(acc_row + c, acc, vl);
        c += vl;
      }
      i += n;
    }
  }
  // Every tile's mean, not just the touched one: a tile's count changes as the cache grows.
  for (uint64_t h = 0; h < heads; h++) {
    for (uint64_t tile = 0; tile < n_tiles; tile++) {
      for (uint64_t r = 0; r < own; r++) {
        uint64_t seq_len = pos + (own > 1 ? r + 1 : n_upd);
        uint64_t base = tile * tlen;
        uint64_t count = (seq_len > base) ? (seq_len - base) : 0;
        if (count > tlen)
          count = tlen;
        float inv = (count > 0) ? (1.0f / (float) count) : 0.0f;
        float *out_row = md + ((h * n_tiles + tile) * own + r) * hd * (1 + (own > 1));
        for (uint64_t c = 0; c < hd;) {
          size_t vl = __riscv_vsetvl_e32m2(hd - c);
          vint32m2_t acc = __riscv_vmv_v_x_i32m2(0, vl);
          uint64_t lo = tile * spt;
          uint64_t hi = (tile + 1) * spt;
          // Never past the live sequence: those slots hold a previous sequence's sums.
          uint64_t live = (seq_len + AX_VSUM_SLOT - 1) / AX_VSUM_SLOT;
          if (hi > live)
            hi = live;
          for (uint64_t slot = lo; slot < hi; slot++) {
            if (slot >= n_slots)
              break;
            acc = __riscv_vadd_vv_i32m2(acc,
                __riscv_vle32_v_i32m2(fd + (h * n_slots + slot) * hd + c, vl), vl);
          }
          // Later verify rows already in these slots: row r's step had not seen them.
          for (uint64_t j = r + 1; j < own; j++) {
            uint64_t slot = (pos + j) / AX_VSUM_SLOT;
            if (slot < lo || slot >= hi)
              continue;
            acc = __riscv_vsub_vv_i32m2(acc,
                __riscv_vsext_vf4_i32m2(
                    __riscv_vle8_v_i8mf2(ud + ((h * cap) + j) * hd + c, vl), vl),
                vl);
          }
          // Dequant units, so the restore term is in the same units as contrib.
          vfloat32m2_t sum = __riscv_vfcvt_f_x_v_f32m2(acc, vl);
          vfloat32m2_t m
              = __riscv_vfmul_vv_f32m2(sum, __riscv_vle32_v_f32m2(vs + c, vl), vl);
          vfloat32m2_t o = __riscv_vfmul_vf_f32m2(m, inv, vl);
          __riscv_vse32_v_f32m2(out_row + c, o, vl);
          if (own > 1)
            __riscv_vse32_v_f32m2(out_row + hd + c, sum, vl);
          c += vl;
        }
      }
    }
  }
  ax_dcache_publish();
  return 0;
}

#endif
