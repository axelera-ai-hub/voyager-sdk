//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// The same loops as silu_rvv and had_rotate_rvv, so bit-identical to them.

static int
rvv_deltanet_front(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t x, q, k, v;
  ctx->api->get_dltensor_arg(ctx, 0, &x);
  ctx->api->get_dltensor_arg(ctx, 1, &q);
  ctx->api->get_dltensor_arg(ctx, 2, &k);
  ctx->api->get_dltensor_arg(ctx, 3, &v);
  uint64_t block = ctx->api->get_uint64_arg(ctx, 4);
  uint64_t rep = ctx->api->get_uint64_arg(ctx, 5);

  uint64_t band = (uint64_t) q.shape[0];
  uint64_t dk = (uint64_t) q.shape[1];
  uint64_t dv = (uint64_t) v.shape[1];
  uint64_t nq = band / rep * dk;
  float *xd = (float *) x.data;
  ax_silu_f32(xd, xd, 2 * nq + band * dv);
  ax_had_rotate_f32(xd, xd, 2 * nq, block);
  for (uint64_t h = 0; h < band; h++) {
    const float *src[3]
        = { xd + h / rep * dk, xd + nq + h / rep * dk, xd + 2 * nq + h * dv };
    float *dst[3] = { (float *) q.data + h * dk, (float *) k.data + h * dk,
      (float *) v.data + h * dv };
    uint64_t len[3] = { dk, dk, dv };
    for (int t = 0; t < 3; t++) {
      for (uint64_t i = 0; i < len[t];) {
        size_t vl = __riscv_vsetvl_e32m8(len[t] - i);
        __riscv_vse32_v_f32m8(dst[t] + i, __riscv_vle32_v_f32m8(src[t] + i, vl), vl);
        i += vl;
      }
    }
  }
  return 0;
}
