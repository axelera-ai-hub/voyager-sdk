//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Fused RMSNorm + blockwise-H256 rotate + int8 quantize (llm.rms_norm_had_quant_i8_rvv).
// Emits an AxQ8 activation straight from an unnormalised hidden state.
//
//     x       fp32 activations, (rows, K), K a multiple of 256
//     weight  fp32, (K,): the RMSNorm affine weight (gamma)
//     q       int8, (rows, K)
//     scales  fp32, (rows,): ONE per row, and where the normalisation lands
//     tmp     fp32 scratch, K + 1152 floats, reused across rows
//     rsmooth fp32, (K,): the RECIPROCAL of a per-input-channel SmoothQuant scale.
//             A second per-channel vector rather than a host-side product with `weight`,
//             so each keeps its own buffer; ignored unless `smooth` is set.
//     qmax    quantization ceiling (127 for int8)
//     eps     fp32 bit pattern, added to mean(x^2)
//
//     y = weight * x * rsqrt(mean(x^2) + eps),  then H256 per block, then int8
//
// THE NORMALISATION NEVER TOUCHES THE DATA
// =======================================
// 1/rms is a per-ROW scalar and the Hadamard is linear, so H(x*w/rms) = H(x*w)/rms, and
// the quantizer divides by max|.| over that same row:
//
//     q  = round(H(x*w) * qmax / max|H(x*w)|)      <- the 1/rms cancels, exactly
//     sx = max|H(x*w)| / (qmax * sqrt(mean(x^2) + eps))
//
// So the fold costs one sum of squares and one reciprocal square root per row, and
// nothing at all in the butterfly. The int8 codes are bit-identical to normalising first
// (verified on device for K in 256..4096, rows 1/4/8, input scales 1e-3 to 1e3, with a
// 500x outlier channel); only `scales` differs, and only in the last fp32 ulp.
//
// mean(x^2) is over the RAW row, before `weight` -- RMSNorm normalises x, not x*gamma --
// so ax_ahq8_sumsq is its own sweep rather than part of pass 1. It runs after pass 2,
// 2.6% faster than ahead of pass 1, where its reduction is spilled across the asm.
//
// Cost is +15% over the unfused rotate-and-quantize (3.44 vs 2.99 us/row at K=2048,
// rows=8, 1 core, both with one per-channel multiply): the sum-of-squares sweep and its
// horizontal reduction. Getting there meant keeping fp DIVIDE and SQRT out of the row
// loop entirely -- see ax_rsqrt_fast and ax_ahq8_sumsq in _had_quant_common.c, where the
// first attempt spent 1600 cycles per row on two divides and an fsqrt.
//
// See act_had_quant_i8_rvv.c for the AxQ8 activation contract and the per-row scale's
// role in collapsing the MVM to one accumulation, and _had_quant_common.c for the
// butterfly and its cost model.

// Every operand is staged in L1, which the AI core does not cache: no invalidation.
static int
rvv_rms_norm_had_quant_i8(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t x, w, q, sc, tmp, rs;
  ctx->api->get_dltensor_arg(ctx, 0, &x);
  ctx->api->get_dltensor_arg(ctx, 1, &w);
  ctx->api->get_dltensor_arg(ctx, 2, &q);
  ctx->api->get_dltensor_arg(ctx, 3, &sc);
  ctx->api->get_dltensor_arg(ctx, 4, &tmp);
  ctx->api->get_dltensor_arg(ctx, 5, &rs);
  uint64_t qmax = ctx->api->get_uint64_arg(ctx, 6);
  uint64_t sc_stride = ctx->api->get_uint64_arg(ctx, 7);
  uint64_t smooth = ctx->api->get_uint64_arg(ctx, 8);
  float eps = ax_bits_to_f32((uint32_t) ctx->api->get_uint64_arg(ctx, 9));

  uint64_t k = (uint64_t) x.shape[x.ndim - 1];
  uint64_t rows = 1;
  for (int32_t a = 0; a < x.ndim - 1; a++)
    rows *= (uint64_t) x.shape[a];

  const float *xd = (const float *) x.data;
  const float *wd = (const float *) w.data;
  const float *rd = (const float *) rs.data;
  int8_t *qd = (int8_t *) q.data;
  float *sd = (float *) sc.data;
  float *td = (float *) tmp.data;
  float *scr = td + k + 64;
  float qmaxf = (float) qmax;
  // hoisted out of the row loop, where a scalar divide costs hundreds of cycles
  float inv_k = 1.0f / (float) k;

  for (uint64_t r = 0; r < rows; r++) {
    const float *xr = xd + r * k;
    float amax = smooth ? ax_ahq8_pass1_mul2(xr, td, scr, k, wd, rd) :
                          ax_ahq8_pass1_mul1(xr, td, scr, k, wd, (const float *) 0);
    if (amax < 1e-30f)
      amax = 1e-30f;
    ax_ahq8_pass2(td, qd + r * k, k, qmaxf / amax);
    float ssq = ax_ahq8_sumsq(xr, k);
    // The int8 codes never see the normalisation -- only this scale does.
    float sx = amax / qmaxf * ax_rsqrt_fast(ssq * inv_k + eps);
    // BROADCAST across the PWORD, not left in lane 0: a DPU elementwise op multiplies
    // a whole PWORD, so llm.matmul_dpu_chain's row_params must be valid in every lane.
    size_t svl = __riscv_vsetvl_e32m1(sc_stride);
    __riscv_vse32_v_f32m1(sd + r * sc_stride, __riscv_vfmv_v_f_f32m1(sx, svl), svl);
  }
  return 0;
}
