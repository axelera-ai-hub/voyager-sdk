//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Fused activation rotate-and-quantize (llm.act_had_quant_rvv).
//
//     x       fp32 activations, (rows, K), K a multiple of 256
//     q       int16, (rows, K): round(H256(x_block) * qmax / absmax) per 256-block
//     scales  fp32, (rows, K/256): absmax / qmax per block -- the MVM multiplies each
//             256-deep block partial by scales[row, b] * d[n, b]
//     qmax    quantization ceiling (32767 for full int16; 2047 keeps 256-deep
//             int16 x int16 accumulation exactly inside int32)
//
// H256 is the UNNORMALISED blockwise Walsh-Hadamard transform (butterflies in stage
// order d = 1, 2, ..., 128, pure fp32 add/sub); the host folds the 1/256 and any
// random-sign diagonal into the offline weight rotation W' = W * H^T / 256 per block.
//
// Formulation: one e32m8 vector holds 1024 fp32 = four 256-blocks. Every butterfly
// stage runs as vslideup/vslidedown + add/sub + merge under a periodic lane mask
// ((lane >> stage) & 1), so the seam lanes a slide drags across block boundaries are
// exactly the lanes the mask discards. Slides run on the VSLD (measured 32 B/cycle,
// ~92% concurrent with the VALU), so the adds ride underneath and the kernel is
// slide-bound at ~2 slides x 4 KiB per stage. The stage masks are regenerated from a
// cached vid each stage rather than precomputed: 8 live vbool registers would put the
// peak at 32 registers and spill, and the ~3 VALU ops of regeneration hide under the
// 256-cycle slides. All accesses are vector accesses (no dcache invalidate needed --
// the VLSU bypasses the D$; see q4k_unpack_rvv.c).

static void
ax_ahq_row(const float *x, int16_t *q, float *scales, uint64_t k, float qmaxf)
{
  vfloat32m1_t sacc = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvlmax_e32m1());
  uint64_t nblocks = 0;

  for (uint64_t off = 0; off < k;) {
    size_t vl = __riscv_vsetvl_e32m8(k - off);
    vfloat32m8_t v = __riscv_vle32_v_f32m8(x + off, vl);
    vuint16m4_t vid = __riscv_vid_v_u16m4(vl);

    for (int s = 0; s < 8; s++) {
      uint64_t d = 1ull << s;
      vbool4_t upper = __riscv_vmsne_vx_u16m4_b4(
          __riscv_vand_vx_u16m4(vid, (uint16_t) d, vl), 0, vl);
      vfloat32m8_t sd = __riscv_vslidedown_vx_f32m8(v, d, vl);
      vfloat32m8_t su = __riscv_vslideup_vx_f32m8(v, v, d, vl);
      vfloat32m8_t sum = __riscv_vfadd_vv_f32m8(v, sd, vl);
      vfloat32m8_t dif = __riscv_vfsub_vv_f32m8(su, v, vl);
      v = __riscv_vmerge_vvm_f32m8(sum, dif, upper, vl);
    }

    // vget needs a constant index, so the (at most four) blocks of a chunk are
    // peeled explicitly.
    uint64_t nb = vl / 256;
#define AX_AHQ_BLOCK(bi)                                                            \
  do {                                                                              \
    vfloat32m2_t blk = __riscv_vget_v_f32m8_f32m2(v, (bi));                         \
    vfloat32m1_t red = __riscv_vfredmax_vs_f32m2_f32m1(                             \
        __riscv_vfabs_v_f32m2(blk, 256), __riscv_vfmv_v_f_f32m1(0.0f, 1), 256);     \
    float amax = __riscv_vfmv_f_s_f32m1_f32(red);                                   \
    if (amax < 1e-30f)                                                              \
      amax = 1e-30f;                                                                \
    float r = qmaxf / amax;                                                         \
    __riscv_vse16_v_i16m1(q + off + (bi) * 256,                                     \
        __riscv_vfncvt_x_f_w_i16m1(__riscv_vfmul_vf_f32m2(blk, r, 256), 256), 256); \
    sacc = __riscv_vfslide1down_vf_f32m1(sacc, amax / qmaxf, k / 256);              \
  } while (0)
    if (nb > 0)
      AX_AHQ_BLOCK(0);
    if (nb > 1)
      AX_AHQ_BLOCK(1);
    if (nb > 2)
      AX_AHQ_BLOCK(2);
    if (nb > 3)
      AX_AHQ_BLOCK(3);
#undef AX_AHQ_BLOCK
    nblocks += nb;
    off += vl;
  }
  __riscv_vse32_v_f32m1(scales, sacc, nblocks);
}

static int
rvv_act_had_quant(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t x, q, sc;
  ctx->api->get_dltensor_arg(ctx, 0, &x);
  ctx->api->get_dltensor_arg(ctx, 1, &q);
  ctx->api->get_dltensor_arg(ctx, 2, &sc);
  uint64_t qmax = ctx->api->get_uint64_arg(ctx, 3);
  uint64_t sc_stride = ctx->api->get_uint64_arg(ctx, 4);

  uint64_t k = (uint64_t) x.shape[x.ndim - 1];
  uint64_t rows = 1;
  for (int32_t a = 0; a < x.ndim - 1; a++)
    rows *= (uint64_t) x.shape[a];

  const float *xd = (const float *) x.data;
  int16_t *qd = (int16_t *) q.data;
  float *sd = (float *) sc.data;
  for (uint64_t r = 0; r < rows; r++)
    ax_ahq_row(xd + r * k, qd + r * k, sd + r * sc_stride, k, (float) qmax);
  return 0;
}
