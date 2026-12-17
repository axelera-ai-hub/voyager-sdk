//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Rows of the bf16 embedding table gathered by token id from DDR, as fp32 (a
// column band); id < 0 gives a zero row.

#ifndef AXQ_EMBED_DCACHE
#define AXQ_EMBED_DCACHE
extern void dcache_invalidate_buffer(const void *addr, size_t size);
#endif

static int
rvv_axq_embed(cfunc_ctx_t *ctx)
{
  const uint8_t *table = (const uint8_t *) ctx->api->get_address_arg(ctx, 0);
  const int32_t *ids = (const int32_t *) ctx->api->get_address_arg(ctx, 1);
  cfunc_dltensor_t out;
  ctx->api->get_dltensor_arg(ctx, 2, &out);
  uint64_t rows = ctx->api->get_uint64_arg(ctx, 3);
  uint64_t cols = ctx->api->get_uint64_arg(ctx, 4);
  uint64_t row_bytes = ctx->api->get_uint64_arg(ctx, 5);
  uint64_t off = ctx->api->get_uint64_arg(ctx, 6);
  uint64_t vocab = ctx->api->get_uint64_arg(ctx, 7);
  if (ctx->api->has_error(ctx))
    return 1;
  dcache_invalidate_buffer(ids, rows * sizeof(int32_t));
  for (uint64_t r = 0; r < rows; r++) {
    int32_t t = ((const volatile int32_t *) ids)[r];
    uint32_t *o = (uint32_t *) out.data + r * cols;
    if (t >= 0 && (uint64_t) t >= vocab) {
      LOG_ERR("axq_embed: token id %d outside the vocabulary (%lu)", t, (unsigned long) vocab);
      return 1;
    }
    uint64_t row = t < 0 ? 0 : (uint64_t) t;
    const uint16_t *src = (const uint16_t *) (table + row * row_bytes + off);
    if (t >= 0)
      dcache_invalidate_buffer(src, cols * sizeof(uint16_t));
    size_t vl;
    for (size_t i = 0; i < cols; i += vl) {
      vl = __riscv_vsetvl_e32m8(cols - i);
      vuint32m8_t w = __riscv_vzext_vf2_u32m8(__riscv_vle16_v_u16m4(src + i, vl), vl);
      w = t < 0 ? __riscv_vmv_v_x_u32m8(0, vl) : __riscv_vsll_vx_u32m8(w, 16, vl);
      __riscv_vse32_v_u32m8(o + i, w, vl);
    }
  }
  ax_dcache_publish();
  return 0;
}
