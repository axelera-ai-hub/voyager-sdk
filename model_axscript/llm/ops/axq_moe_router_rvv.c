//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// fp32 on the bf16 weights, not the IMC: int8 flips the top-k set too often.

static int
rvv_axq_moe_router(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t x, w, wr, xw, out;
  ctx->api->get_dltensor_arg(ctx, 0, &x);
  ctx->api->get_dltensor_arg(ctx, 1, &w);
  ctx->api->get_dltensor_arg(ctx, 2, &wr);
  ctx->api->get_dltensor_arg(ctx, 3, &xw);
  ctx->api->get_dltensor_arg(ctx, 4, &out);
  float eps = ax_bits_to_f32((uint32_t) ctx->api->get_uint64_arg(ctx, 5));
  uint64_t rows = ctx->api->get_uint64_arg(ctx, 6);
  uint64_t k = (uint64_t) x.shape[x.ndim - 1];
  uint64_t T = (uint64_t) x.shape[0];
  const uint16_t *rd = (const uint16_t *) wr.data;
  const float *wd = (const float *) w.data;
  float *xwd = (float *) xw.data;
  if (rows > 64)
    return 1;
  size_t vm8 = __riscv_vsetvlmax_e32m8();
  for (uint64_t t = 0; t < T; t++) {
    const float *xd = (const float *) x.data + t * k;
    float *od = (float *) out.data + t * 64;
    float inv = ax_rsqrt_fast(ax_ahq8_sumsq(xd, k) * (1.0f / (float) k) + eps);
    for (uint64_t off = 0; off < k;) {
      size_t vl = __riscv_vsetvl_e32m8(k - off);
      vfloat32m8_t v = __riscv_vfmul_vv_f32m8(__riscv_vle32_v_f32m8(xd + off, vl),
          __riscv_vle32_v_f32m8(wd + off, vl), vl);
      __riscv_vse32_v_f32m8(xwd + off, __riscv_vfmul_vf_f32m8(v, inv, vl), vl);
      off += vl;
    }
    for (uint64_t r = 0; r < rows; r++) {
      const uint16_t *row = rd + r * k;
      vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vm8);
      for (uint64_t off = 0; off < k;) {
        size_t vl = __riscv_vsetvl_e16m4(k - off);
        vuint32m8_t u = __riscv_vsll_vx_u32m8(
            __riscv_vzext_vf2_u32m8(__riscv_vle16_v_u16m4(row + off, vl), vl), 16, vl);
        acc = __riscv_vfmacc_vv_f32m8_tu(acc, __riscv_vreinterpret_v_u32m8_f32m8(u),
            __riscv_vle32_v_f32m8(xwd + off, vl), vl);
        off += vl;
      }
      __riscv_vsetvl_e32m8(vm8);
      od[r] = ax_hsum_f32m8(acc);
    }
    for (uint64_t r = rows; r < 64; r++)
      od[r] = 0.0f;
  }
  ax_dcache_publish();
  return 0;
}
