//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// out = res + sum_j w_j * ys[j] + g * shared (llm.axq_moe_combine_rvv).

static int
rvv_axq_moe_combine(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t res, ys, sh, rt, out;
  ctx->api->get_dltensor_arg(ctx, 0, &res);
  ctx->api->get_dltensor_arg(ctx, 1, &ys);
  ctx->api->get_dltensor_arg(ctx, 2, &sh);
  ctx->api->get_dltensor_arg(ctx, 3, &rt);
  ctx->api->get_dltensor_arg(ctx, 4, &out);
  uint64_t k = ctx->api->get_uint64_arg(ctx, 5);
  uint64_t h = (uint64_t) res.shape[res.ndim - 1];
  const float *rd = (const float *) res.data;
  const float *yd = (const float *) ys.data;
  const float *sd = (const float *) sh.data;
  const float *w = (const float *) ((const int32_t *) rt.data + 64);
  float *od = (float *) out.data;
  if (k == 0 || k > 16)
    return 1;
  size_t vl;
  for (uint64_t i = 0; i < h; i += vl) {
    vl = __riscv_vsetvl_e32m8(h - i);
    vfloat32m8_t acc = __riscv_vle32_v_f32m8(rd + i, vl);
    acc = __riscv_vfmacc_vf_f32m8(acc, w[k], __riscv_vle32_v_f32m8(sd + i, vl), vl);
    for (uint64_t j = 0; j < k; j++)
      acc = __riscv_vfmacc_vf_f32m8(
          acc, w[j], __riscv_vle32_v_f32m8(yd + j * h + i, vl), vl);
    __riscv_vse32_v_f32m8(od + i, acc, vl);
  }
  ax_dcache_publish();
  return 0;
}
