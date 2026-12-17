//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Top-k routing for a chunk, as dense per-expert weights (0 where not routed).

static int
rvv_axq_moe_topk_rows(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t lg, wb, gt;
  ctx->api->get_dltensor_arg(ctx, 0, &lg);
  ctx->api->get_dltensor_arg(ctx, 1, &wb);
  ctx->api->get_dltensor_arg(ctx, 2, &gt);
  uint64_t per_band = ctx->api->get_uint64_arg(ctx, 3);
  uint64_t k = ctx->api->get_uint64_arg(ctx, 4);
  uint64_t band = ctx->api->get_uint64_arg(ctx, 5);
  uint64_t bands = (uint64_t) lg.shape[0], T = (uint64_t) wb.shape[1];
  if (band >= bands)
    return 1;
  const float *L = (const float *) lg.data;
  float *W = (float *) wb.data;
  float *G = (float *) gt.data;
  for (uint64_t t = 0; t < T; t++) {
    long at[AXQ_MOE_MAX_K];
    float w[AXQ_MOE_MAX_K], g;
    if (ax_moe_route(L + t * 64, T * 64, bands, per_band, k, at, w, &g))
      return 1;
    for (uint64_t i = 0; i < per_band; i++)
      W[i * T + t] = 0.0f;
    for (uint64_t j = 0; j < k; j++) {
      long a = at[j] - (long) (band * per_band);
      if (a >= 0 && a < (long) per_band)
        W[a * T + t] = w[j];
    }
    for (uint64_t i = 0; i < 64; i++)
      G[t * 64 + i] = g;
  }
  ax_dcache_publish();
  return 0;
}
