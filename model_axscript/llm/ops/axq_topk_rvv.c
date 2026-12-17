//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Each row's AXQ_TOPK largest logits of one vocabulary band, and their ids.

static int
rvv_axq_topk(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t lg, sv, si, out;
  ctx->api->get_dltensor_arg(ctx, 0, &lg);
  ctx->api->get_dltensor_arg(ctx, 1, &sv);
  ctx->api->get_dltensor_arg(ctx, 2, &si);
  ctx->api->get_dltensor_arg(ctx, 3, &out);
  uint64_t base = ctx->api->get_uint64_arg(ctx, 4);
  uint64_t rows = (uint64_t) lg.shape[0], n = (uint64_t) lg.shape[1];
  if (n < AXQ_TOPK || (uint64_t) sv.shape[1] < n)
    return 1;
  for (uint64_t r = 0; r < rows; r++) {
    float *o = (float *) out.data + r * 2 * AXQ_TOPK;
    ax_topk_row((const float *) lg.data + r * n, 0, base, n, (float *) sv.data,
        (int32_t *) si.data, o, (int32_t *) (o + AXQ_TOPK));
  }
  ax_dcache_publish();
  return 0;
}
