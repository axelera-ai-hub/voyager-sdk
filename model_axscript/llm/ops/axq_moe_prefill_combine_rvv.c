//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Decode's summation order but not its expert order: matches decode to rounding, not bits.

static int
rvv_axq_moe_prefill_combine(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t res, accs, sh, gt, out;
  ctx->api->get_dltensor_arg(ctx, 0, &res);
  ctx->api->get_dltensor_arg(ctx, 1, &accs);
  ctx->api->get_dltensor_arg(ctx, 2, &sh);
  ctx->api->get_dltensor_arg(ctx, 3, &gt);
  ctx->api->get_dltensor_arg(ctx, 4, &out);
  uint64_t lo = ctx->api->get_uint64_arg(ctx, 5);
  uint64_t cores = (uint64_t) accs.shape[0];
  uint64_t n = (uint64_t) res.shape[0], h = (uint64_t) res.shape[1];
  const float *rd = (const float *) res.data;
  const float *ad = (const float *) accs.data;
  const float *sd = (const float *) sh.data;
  const float *gd = (const float *) gt.data;
  float *od = (float *) out.data;
  size_t vl;
  for (uint64_t t = 0; t < n; t++) {
    float g = gd[(lo + t) * 64];
    for (uint64_t i = 0; i < h; i += vl) {
      vl = __riscv_vsetvl_e32m8(h - i);
      vfloat32m8_t v = __riscv_vle32_v_f32m8(rd + t * h + i, vl);
      v = __riscv_vfmacc_vf_f32m8(v, g, __riscv_vle32_v_f32m8(sd + t * h + i, vl), vl);
      for (uint64_t c = 0; c < cores; c++)
        v = __riscv_vfadd_vv_f32m8(
            v, __riscv_vle32_v_f32m8(ad + (c * n + t) * h + i, vl), vl);
      __riscv_vse32_v_f32m8(od + t * h + i, v, vl);
    }
  }
  ax_dcache_publish();
  return 0;
}
