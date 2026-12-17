//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Pass 1 of act_had_quant_i8_rvv over one core's slice, for a cross-core amax.

static int
rvv_had_amax_i8(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t x, tmp, amax;
  ctx->api->get_dltensor_arg(ctx, 0, &x);
  ctx->api->get_dltensor_arg(ctx, 1, &tmp);
  ctx->api->get_dltensor_arg(ctx, 2, &amax);
  uint64_t k = 1;
  for (int32_t a = 0; a < x.ndim; a++)
    k *= (uint64_t) x.shape[a];
  float *td = (float *) tmp.data;
  float m = ax_ahq8_pass1_row((const float *) x.data, td, td + k + 64, k);
  size_t vl = __riscv_vsetvl_e32m1(64);
  __riscv_vse32_v_f32m1((float *) amax.data, __riscv_vfmv_v_f_f32m1(m, vl), vl);
  ax_dcache_publish();
  return 0;
}
