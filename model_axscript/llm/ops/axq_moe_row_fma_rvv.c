//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// acc[m][c0 : c0 + w] (+)= wt[row][m] * y[m]; row 0 stores instead of accumulating.

static int
rvv_axq_moe_row_fma(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t acc, y, wt;
  ctx->api->get_dltensor_arg(ctx, 0, &acc);
  ctx->api->get_dltensor_arg(ctx, 1, &y);
  ctx->api->get_dltensor_arg(ctx, 2, &wt);
  uint64_t c0 = ctx->api->get_uint64_arg(ctx, 3);
  uint64_t row = ctx->api->get_uint64_arg(ctx, 4);
  uint64_t M = (uint64_t) acc.shape[0], h = (uint64_t) acc.shape[1],
           w = (uint64_t) y.shape[1];
  uint64_t init = row == 0;
  float *a = (float *) acc.data;
  const float *yd = (const float *) y.data;
  const float *wd = (const float *) wt.data + row * M;
  if (c0 + w > h)
    return 1;
  size_t vl;
  for (uint64_t m = 0; m < M; m++) {
    float wm = wd[m];
    float *ar = a + m * h + c0;
    const float *yr = yd + m * w;
    if (init) {
      for (uint64_t i = 0; i < w; i += vl) {
        vl = __riscv_vsetvl_e32m8(w - i);
        __riscv_vse32_v_f32m8(ar + i,
            __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(yr + i, vl), wm, vl), vl);
      }
      continue;
    }
    if (wm == 0.0f)
      continue;
    for (uint64_t i = 0; i < w; i += vl) {
      vl = __riscv_vsetvl_e32m8(w - i);
      vfloat32m8_t v = __riscv_vle32_v_f32m8(ar + i, vl);
      v = __riscv_vfmacc_vf_f32m8(v, wm, __riscv_vle32_v_f32m8(yr + i, vl), vl);
      __riscv_vse32_v_f32m8(ar + i, v, vl);
    }
  }
  ax_dcache_publish();
  return 0;
}
