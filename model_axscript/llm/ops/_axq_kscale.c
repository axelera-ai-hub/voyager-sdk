//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// The K-scale slab write shared by llm.axq_kscale_update_rvv's two entry points
// (see axq_kscale_update_rvv.c for the layouts). The bh (row, kv head) slabs
// are walked flat; slab h is row h / per_lane of the batch and writes at lane h
// / per_lane of seq_pos, the lane update_kv_cache reads for that row. per_lane
// == bh is one position for every slab, the single-sequence call.

#ifndef AX_AXQ_KSCALE
#define AX_AXQ_KSCALE

static int
ax_kscale(cfunc_ctx_t *ctx, uint64_t per_lane)
{
  const float *src = (const float *) ctx->api->get_address_arg(ctx, 0);
  float *dst = (float *) ctx->api->get_address_arg(ctx, 1);
  const uint64_t *pos_p = (const uint64_t *) ctx->api->get_address_arg(ctx, 2);
  const uint64_t bh = ctx->api->get_uint64_arg(ctx, 3);
  const uint64_t ctx_len = ctx->api->get_uint64_arg(ctx, 4);
  const uint64_t cap = ctx->api->get_uint64_arg(ctx, 5);
  const uint64_t lanes = ctx->api->get_uint64_arg(ctx, 6);
  const uint64_t n_upd = ctx->api->get_uint64_arg(ctx, 7);

  if (n_upd == 0 || n_upd > cap || per_lane == 0 || bh % per_lane)
    return 1;
  for (uint64_t lane = 0; lane < bh / per_lane; lane++)
    if (pos_p[lane] + n_upd > ctx_len)
      return 1;

  ax_dcache_guard((void *) src, (size_t) (bh * cap * lanes * sizeof(float)));
  ax_dcache_guard((void *) dst, (size_t) (bh * ctx_len * sizeof(float)));
  const ptrdiff_t row_bytes = (ptrdiff_t) (lanes * sizeof(float));

  for (uint64_t h = 0; h < bh; h++) {
    const float *s = src + h * cap * lanes;
    float *d = dst + h * ctx_len + pos_p[h / per_lane]; // row h / per_lane at its own lane
    for (uint64_t i = 0; i < n_upd;) {
      size_t vl = __riscv_vsetvl_e32m8(n_upd - i);
      /* lane 0 of each of vl consecutive rows -> vl contiguous slab slots */
      vfloat32m8_t v = __riscv_vlse32_v_f32m8(s + i * lanes, row_bytes, vl);
      __riscv_vse32_v_f32m8(d + i, v, vl);
      i += vl;
    }
  }
  // The slab is written straight to DDR now, so the stores must be published: they
  // would otherwise sit dirty in the dcache, which is what bit had_rotate_rvv.
  ax_dcache_publish();
  return 0;
}

#endif
