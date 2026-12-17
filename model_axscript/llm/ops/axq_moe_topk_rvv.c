//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Every core runs this on the same logits, so none has to broadcast a route.

static int
rvv_axq_moe_topk(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t lg, rt;
  ctx->api->get_dltensor_arg(ctx, 0, &lg);
  ctx->api->get_dltensor_arg(ctx, 1, &rt);
  uint64_t per_band = ctx->api->get_uint64_arg(ctx, 2);
  uint64_t k = ctx->api->get_uint64_arg(ctx, 3);
  int32_t *route = (int32_t *) rt.data;
  float *weights = (float *) (route + 64);
  long at[AXQ_MOE_MAX_K];
  float w[AXQ_MOE_MAX_K], g;
  if (ax_moe_route((const float *) lg.data, 64, (uint64_t) lg.shape[0],
          per_band, k, at, w, &g))
    return 1;
  for (uint64_t j = 0; j < 64; j++)
    route[j] = j < k ? (int32_t) at[j] : 0;
  for (uint64_t j = 0; j < 64; j++)
    weights[j] = j < k ? w[j] : 0.0f;
  weights[k] = g;
  ax_dcache_publish();
  return 0;
}
