//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Each row's AXQ_TOPK largest of every band's AXQ_TOPK; bands in id order keep
// ties to the lowest id.

static int
rvv_axq_topk_merge(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t cd, xv, xi, sv, si, out;
  ctx->api->get_dltensor_arg(ctx, 0, &cd);
  ctx->api->get_dltensor_arg(ctx, 1, &xv);
  ctx->api->get_dltensor_arg(ctx, 2, &xi);
  ctx->api->get_dltensor_arg(ctx, 3, &sv);
  ctx->api->get_dltensor_arg(ctx, 4, &si);
  ctx->api->get_dltensor_arg(ctx, 5, &out);
  uint64_t bands = (uint64_t) cd.shape[0], rows = (uint64_t) cd.shape[1],
           n = bands * AXQ_TOPK;
  if ((uint64_t) xv.shape[1] < n || (uint64_t) sv.shape[1] < n)
    return 1;
  float *X = (float *) xv.data;
  int32_t *XI = (int32_t *) xi.data;
  for (uint64_t r = 0; r < rows; r++) {
    for (uint64_t b = 0; b < bands; b++) {
      const float *c = (const float *) cd.data + (b * rows + r) * 2 * AXQ_TOPK;
      const int32_t *ci = (const int32_t *) (c + AXQ_TOPK);
      __riscv_vse32_v_f32m8(X + b * AXQ_TOPK, __riscv_vle32_v_f32m8(c, AXQ_TOPK), AXQ_TOPK);
      __riscv_vse32_v_i32m8(XI + b * AXQ_TOPK, __riscv_vle32_v_i32m8(ci, AXQ_TOPK), AXQ_TOPK);
    }
    float *o = (float *) out.data + r * 2 * AXQ_TOPK;
    ax_topk_row(X, XI, 0, n, (float *) sv.data, (int32_t *) si.data, o,
        (int32_t *) (o + AXQ_TOPK));
  }
  ax_dcache_publish();
  return 0;
}
