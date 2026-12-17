//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Quantize one (head, sub-chunk) entry of the DeltaNet Grams K K^T and Q K^T for the int8 IMC.
//
//     q, k   (M, K) f32   rows quantized per ROW (the two activations)
//     qq, qk (M, K) i8
//     qkt    (K, M) i8    K^T, the shared IMC operand, quantized per COLUMN = per K row
//     sq, sk (M, (1 + M/PW) * PW) f32   per row: the row scale broadcast over PW lanes,
//                                       then the M column scales of K^T
//
// Exactly _imc_mm_quant's arithmetic for (q, k^T) and (k, k^T), one lane per row of K and Q
// (_imc_row_quant). Column j of K^T is row j of K, so K^T needs no transpose and shares K's
// amax and loads: its column scales and both int8 forms of K come out of one pass over K,
// eight columns per store (K % 8 == 0).

// Column f of an eight-column segment of K, field f % 4 of c: into K^T's row j
// + f (scaled per lane = K row) and, per row, x16.
#define AX_GRAM_K_COLUMN(f, x16)                                \
  {                                                             \
    vfloat32m1_t x = __riscv_vget_v_f32m1x4_f32m1(c, (f) % 4);  \
    __riscv_vse8_v_i8mf4(qkt_d + (j + (f)) * m + i,             \
        ax_i8(__riscv_vfmul_vv_f32m1(x, inv_col, vl), vl), vl); \
    x16 = ax_i16(__riscv_vfmul_vv_f32m1(x, inv, vl), vl);       \
  }
// Columns f and f + 1 of K into field f / 2 of the per-row int8 pairs r (_imc_row_quant).
#define AX_GRAM_K_PAIR(f)                                                   \
  {                                                                         \
    vint16mf2_t a, b;                                                       \
    AX_GRAM_K_COLUMN(f, a)                                                  \
    AX_GRAM_K_COLUMN(f + 1, b)                                              \
    r = __riscv_vset_v_i16mf2_i16mf2x4(r, (f) / 2, ax_pack_i8x2(a, b, vl)); \
  }
#define AX_GRAM_Q_COLUMN(f) \
  ax_i16(__riscv_vfmul_vv_f32m1(__riscv_vget_v_f32m1x4_f32m1(c, (f) % 4), inv, vl), vl)
#define AX_GRAM_Q_PAIR(f)                        \
  r = __riscv_vset_v_i16mf2_i16mf2x4(r, (f) / 2, \
      ax_pack_i8x2(AX_GRAM_Q_COLUMN(f), AX_GRAM_Q_COLUMN(f + 1), vl));

static int
rvv_imc_grams_quant(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t q, k, qq, qk, qkt, sq, sk;
  ctx->api->get_dltensor_arg(ctx, 0, &q);
  ctx->api->get_dltensor_arg(ctx, 1, &k);
  ctx->api->get_dltensor_arg(ctx, 2, &qq);
  ctx->api->get_dltensor_arg(ctx, 3, &qk);
  ctx->api->get_dltensor_arg(ctx, 4, &qkt);
  ctx->api->get_dltensor_arg(ctx, 5, &sq);
  ctx->api->get_dltensor_arg(ctx, 6, &sk);

  uint64_t m = (uint64_t) k.shape[k.ndim - 2];
  uint64_t kk = (uint64_t) k.shape[k.ndim - 1];
  uint64_t pw = (uint64_t) sk.shape[sk.ndim - 1] - m;
  uint64_t scw = pw + m;
  if (kk % 8)
    return 1;
  ptrdiff_t rs = (ptrdiff_t) (kk * sizeof(float));
  const float *kd = (const float *) k.data;
  const float *qd = (const float *) q.data;
  int8_t *qkt_d = (int8_t *) qkt.data;
  float *skd = (float *) sk.data;
  float *sqd = (float *) sq.data;
  float *sb = skd + pw; // row 0's column-scale slots

  for (uint64_t i = 0; i < m;) {
    size_t vl = __riscv_vsetvl_e32m1(m - i);
    vfloat32m1_t mx = ax_rows_amax(kd + i * kk, rs, kk, vl);
    vfloat32m1_t col = __riscv_vfmul_vf_f32m1(
        __riscv_vfmax_vf_f32m1(mx, 1e-30f, vl), 1.0f / 127.0f, vl);
    __riscv_vse32_v_f32m1(sb + i, col, vl);
    vfloat32m1_t inv_col = ax_vrecip_f32m1(col, vl);
    vfloat32m1_t inv = __riscv_vfrdiv_vf_f32m1(
        ax_rows_scale(mx, skd + i * scw, scw, pw, vl), 1.0f, vl);
    for (uint64_t j = 0; j < kk; j += 8) {
      vfloat32m1x4_t c = __riscv_vlsseg4e32_v_f32m1x4(kd + i * kk + j, rs, vl);
      vint16mf2x4_t r = __riscv_vundefined_i16mf2x4();
      AX_GRAM_K_PAIR(0)
      AX_GRAM_K_PAIR(2)
      c = __riscv_vlsseg4e32_v_f32m1x4(kd + i * kk + j + 4, rs, vl);
      AX_GRAM_K_PAIR(4)
      AX_GRAM_K_PAIR(6)
      __riscv_vssseg4e16_v_i16mf2x4(
          (int16_t *) ((int8_t *) qk.data + i * kk + j), kk, r, vl);
    }

    mx = ax_rows_amax(qd + i * kk, rs, kk, vl);
    inv = __riscv_vfrdiv_vf_f32m1(ax_rows_scale(mx, sqd + i * scw, scw, pw, vl), 1.0f, vl);
    for (uint64_t j = 0; j < kk; j += 8) {
      vfloat32m1x4_t c = __riscv_vlsseg4e32_v_f32m1x4(qd + i * kk + j, rs, vl);
      vint16mf2x4_t r = __riscv_vundefined_i16mf2x4();
      AX_GRAM_Q_PAIR(0)
      AX_GRAM_Q_PAIR(2)
      c = __riscv_vlsseg4e32_v_f32m1x4(qd + i * kk + j + 4, rs, vl);
      AX_GRAM_Q_PAIR(4)
      AX_GRAM_Q_PAIR(6)
      __riscv_vssseg4e16_v_i16mf2x4(
          (int16_t *) ((int8_t *) qq.data + i * kk + j), kk, r, vl);
    }
    i += vl;
  }

  // Every row's copy of the column scales (sk's row 0 holds them).
  ax_cols_scale(sqd, sb, m, scw, pw, m);
  ax_cols_scale(skd, sb, m, scw, pw, m);
  return 0;
}
