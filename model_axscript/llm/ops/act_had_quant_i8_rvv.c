//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Fused activation rotate-and-quantize to int8, ONE scale per row
// (llm.act_had_quant_i8_rvv).
//
//     x       fp32 activations, (rows, K), K a multiple of 256
//     q       int8, (rows, K): round(H256(x_block) * qmax / rowabsmax)
//     scales  fp32, (rows,): rowabsmax / qmax -- ONE per row
//     tmp     fp32 scratch, K + 1152 floats, reused across rows: K for the rotated row
//             and then the butterfly's partner scratch, which is entered 64 floats in
//             so the k-D load can reach below its base
//     rsmooth fp32, (K,): the RECIPROCAL of a per-input-channel SmoothQuant scale, applied
//             BEFORE the rotation (the Hadamard mixes channels, so it cannot go after).
//             Ignored unless `smooth` is set.
//     qmax    quantization ceiling (127 for int8)
//
// The partner of rot_int4_rvv, which quantizes the weights to int8 with one fp32 scale
// per OUTPUT CHANNEL. Together they make the matmul
//     y[n] = S[n] * sx * sum_k xq[k] * wq[n][k]
// a single int32 accumulation over the whole of K, scaled once. THAT is the point of the
// per-row scale: with a per-256 activation scale the MVM must instead push a partial
// every 256 inputs and the DPU must multiply and accumulate each one -- K/256 = 16 times
// the stream and DPU traffic at K=4096.
//
// The rotation block (256) is INDEPENDENT of the scale granularity. Rotating the full row
// instead would let the single scale fit slightly better (0.793% vs 0.889% activation
// error, 0.331% vs 0.464% with 100x outliers) but removes no further partials, and end to
// end against the rot_int4 weight format the two are 6.85% and 6.88%.
//
// Accumulator headroom: |xq| <= 127 and rot_int4's |wq| <= 120, so K=12288 peaks at
// 12288*127*120 = 1.9e8, comfortably inside int32.
//
// Two passes, because a row's absmax is not known until every block of it is rotated:
// pass 1 rotates each 1024-float chunk in registers, spills it to `tmp` and folds the
// running absmax; pass 2 rereads `tmp`, scales and narrows fp32 -> int16 -> int8. Pass 2
// is a linear 4-bytes-in/1-byte-out sweep and is dwarfed by pass 1.
//


// Every operand is staged in L1, which the AI core does not cache: no invalidation.
static int
rvv_act_had_quant_i8(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t x, q, sc, tmp, rs;
  ctx->api->get_dltensor_arg(ctx, 0, &x);
  ctx->api->get_dltensor_arg(ctx, 1, &q);
  ctx->api->get_dltensor_arg(ctx, 2, &sc);
  ctx->api->get_dltensor_arg(ctx, 3, &tmp);
  ctx->api->get_dltensor_arg(ctx, 4, &rs);
  uint64_t qmax = ctx->api->get_uint64_arg(ctx, 5);
  uint64_t sc_stride = ctx->api->get_uint64_arg(ctx, 6);
  uint64_t smooth = ctx->api->get_uint64_arg(ctx, 7);

  uint64_t k = (uint64_t) x.shape[x.ndim - 1];
  uint64_t rows = 1;
  for (int32_t a = 0; a < x.ndim - 1; a++)
    rows *= (uint64_t) x.shape[a];

  const float *xd = (const float *) x.data;
  int8_t *qd = (int8_t *) q.data;
  float *sd = (float *) sc.data;
  float *td = (float *) tmp.data;
  float *scr = td + k + 64;
  float qmaxf = (float) qmax;

  for (uint64_t r = 0; r < rows; r++) {
    float amax = smooth ? ax_ahq8_pass1_mul1(xd + r * k, td, scr, k,
                              (const float *) rs.data, (const float *) 0) :
                          ax_ahq8_pass1_row(xd + r * k, td, scr, k);
    if (amax < 1e-30f)
      amax = 1e-30f;
    ax_ahq8_pass2(td, qd + r * k, k, qmaxf / amax);
    // The row scale is BROADCAST across the PWORD, not left in lane 0: a DPU
    // elementwise op multiplies a whole PWORD, so llm.matmul_dpu_chain's
    // row_params operand has to be valid in every lane.
    size_t svl = __riscv_vsetvl_e32m1(sc_stride);
    __riscv_vse32_v_f32m1(
        sd + r * sc_stride, __riscv_vfmv_v_f_f32m1(amax / qmaxf, svl), svl);
  }
  return 0;
}
