//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Pass 2 of act_had_quant_i8_rvv over one core's slice, at the row's amax.

static int
rvv_had_quant_apply_i8(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t tmp, amaxes, q, sc;
  ctx->api->get_dltensor_arg(ctx, 0, &tmp);
  ctx->api->get_dltensor_arg(ctx, 1, &amaxes);
  ctx->api->get_dltensor_arg(ctx, 2, &q);
  ctx->api->get_dltensor_arg(ctx, 3, &sc);
  float qmaxf = (float) ctx->api->get_uint64_arg(ctx, 4);
  uint64_t k = 1;
  for (int32_t a = 0; a < q.ndim; a++)
    k *= (uint64_t) q.shape[a];
  const float *ad = (const float *) amaxes.data;
  float amax = ad[0];
  for (int64_t c = 1; c < amaxes.shape[0]; c++)
    amax = ad[c * 64] > amax ? ad[c * 64] : amax;
  if (amax < 1e-30f)
    amax = 1e-30f;
  ax_ahq8_pass2((const float *) tmp.data, (int8_t *) q.data, k, qmaxf / amax);
  size_t vl = __riscv_vsetvl_e32m1(64);
  __riscv_vse32_v_f32m1((float *) sc.data, __riscv_vfmv_v_f_f32m1(amax / qmaxf, vl), vl);
  ax_dcache_publish();
  return 0;
}
