//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Quantize A @ (B ss) for the int8 IMC as two-limb (residual) int8 on both sides.
//
//     a      (M, K) f32   rows: hi = rint(x / s), lo = rint((x - hi s) 254 / s), s = amax / 127
//     b      (K, N) f32   columns, the same two limbs per column
//     ss     (PW,) f32    scale applied to B first
//     a2     (M, 2K) i8   per row [hi | lo]
//     b2     (2K, 2N) i8  [[B_hi, B_lo], [0, B_hi]], so a row's MVM gives
//                         acc[:N] = a_hi B_hi and acc[N:] = a_hi B_lo + a_lo B_hi
//     sc     (M, (1 + 2N/PW) PW) f32   per row [s_row | sb | sb / 254]
//
// The DPU then forms s_row (acc[:N] sb + acc[N:] sb / 254): the product of two 15-bit
// operands with only the lo x lo term dropped.

// B is quantized four rows at a time, row r of the four in register r of an m4 group (vl
// valid lanes each, the rest don't-care), so the arithmetic issues once per four rows.
static inline vfloat32m4_t
ax_limb_rows4(const float *x, uint64_t n, size_t vl)
{
  vfloat32m4_t v = __riscv_vundefined_f32m4();
  v = __riscv_vset_v_f32m1_f32m4(v, 0, __riscv_vle32_v_f32m1(x, vl));
  v = __riscv_vset_v_f32m1_f32m4(v, 1, __riscv_vle32_v_f32m1(x + n, vl));
  v = __riscv_vset_v_f32m1_f32m4(v, 2, __riscv_vle32_v_f32m1(x + 2 * n, vl));
  return __riscv_vset_v_f32m1_f32m4(v, 3, __riscv_vle32_v_f32m1(x + 3 * n, vl));
}

static inline vfloat32m4_t
ax_limb_bcast4(vfloat32m1_t x)
{
  vfloat32m4_t v = __riscv_vundefined_f32m4();
  v = __riscv_vset_v_f32m1_f32m4(v, 0, x);
  v = __riscv_vset_v_f32m1_f32m4(v, 1, x);
  v = __riscv_vset_v_f32m1_f32m4(v, 2, x);
  return __riscv_vset_v_f32m1_f32m4(v, 3, x);
}

// Row r of the four, at lanes r vlm.. of the int8 h and l: its hi and lo limbs
// into b2's [hi | lo] row and [0 | hi] row kk below.
#define AX_LIMB_B_ROW(r)                                                                \
  {                                                                                     \
    int8_t *o = b2d + (i + r) * 2 * n + j;                                              \
    vint8m1_t h8 = r ? __riscv_vslidedown_vx_i8m1(h, r * vlm, vl) : h;                  \
    __riscv_vse8_v_i8m1(o, h8, vl);                                                     \
    __riscv_vse8_v_i8m1(o + n, r ? __riscv_vslidedown_vx_i8m1(l, r * vlm, vl) : l, vl); \
    __riscv_vse8_v_i8m1(o + 2 * kk * n, zero, vl);                                      \
    __riscv_vse8_v_i8m1(o + 2 * kk * n + n, h8, vl);                                    \
  }

// Column f of an eight-column segment of A, field f % 4 of c: its hi and lo limbs into hi and lo.
#define AX_LIMB_COLUMN(f, hi, lo)                                                   \
  {                                                                                 \
    vfloat32m1_t x = __riscv_vget_v_f32m1x4_f32m1(c, (f) % 4);                      \
    hi = ax_i16(__riscv_vfmul_vv_f32m1(x, inv, vl), vl);                            \
    lo = ax_i16(__riscv_vfmul_vv_f32m1(__riscv_vfnmsac_vv_f32m1(x, s,               \
                                           __riscv_vfwcvt_f_x_v_f32m1(hi, vl), vl), \
                    inv254, vl),                                                    \
        vl);                                                                        \
  }

// Columns f and f + 1: their hi and lo limbs, paired (_imc_row_quant), into field f / 2 of h and l.
#define AX_LIMB_PAIR(f)                                                       \
  {                                                                           \
    vint16mf2_t h0, l0, h1, l1;                                               \
    AX_LIMB_COLUMN(f, h0, l0)                                                 \
    AX_LIMB_COLUMN(f + 1, h1, l1)                                             \
    h = __riscv_vset_v_i16mf2_i16mf2x4(h, (f) / 2, ax_pack_i8x2(h0, h1, vl)); \
    l = __riscv_vset_v_i16mf2_i16mf2x4(l, (f) / 2, ax_pack_i8x2(l0, l1, vl)); \
  }

static int
rvv_imc_limb_quant(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t a, b, ss, a2, b2, sc;
  ctx->api->get_dltensor_arg(ctx, 0, &a);
  ctx->api->get_dltensor_arg(ctx, 1, &b);
  ctx->api->get_dltensor_arg(ctx, 2, &ss);
  ctx->api->get_dltensor_arg(ctx, 3, &a2);
  ctx->api->get_dltensor_arg(ctx, 4, &b2);
  ctx->api->get_dltensor_arg(ctx, 5, &sc);

  uint64_t m = (uint64_t) a.shape[a.ndim - 2];
  uint64_t kk = (uint64_t) a.shape[a.ndim - 1];
  uint64_t n = (uint64_t) b.shape[b.ndim - 1];
  uint64_t scw = (uint64_t) sc.shape[sc.ndim - 1];
  uint64_t pw = scw - 2 * n;
  if (kk % 8)
    return 1;
  const float *bd = (const float *) b.data;
  int8_t *b2d = (int8_t *) b2.data;
  float *scd = (float *) sc.data;
  float scale = ((const float *) ss.data)[0];

  // Column scales into row 0's slots, then B's two limbs into b2, four rows at a time.
  size_t vl4 = __riscv_vsetvlmax_e32m4(), vlm = vl4 / 4;
  for (uint64_t j = 0; j < n;) {
    size_t vl = __riscv_vsetvl_e32m1(n - j);
    vfloat32m4_t mx4 = __riscv_vfmv_v_f_f32m4(0.0f, vl4);
    for (uint64_t i = 0; i < kk; i += 4) {
      mx4 = __riscv_vfmax_vv_f32m4(mx4,
          __riscv_vfabs_v_f32m4(ax_limb_rows4(bd + i * n + j, n, vl), vl4), vl4);
    }
    vfloat32m1_t mx = __riscv_vfmax_vv_f32m1(
        __riscv_vfmax_vv_f32m1(__riscv_vget_v_f32m4_f32m1(mx4, 0),
            __riscv_vget_v_f32m4_f32m1(mx4, 1), vl),
        __riscv_vfmax_vv_f32m1(__riscv_vget_v_f32m4_f32m1(mx4, 2),
            __riscv_vget_v_f32m4_f32m1(mx4, 3), vl),
        vl);
    // max |x s| = max |x| |s|: rounding is monotone, so B is scaled only where it is quantized.
    mx = __riscv_vfmul_vf_f32m1(mx, __builtin_fabsf(scale), vl);
    vfloat32m1_t sb = __riscv_vfmul_vf_f32m1(
        __riscv_vfmax_vf_f32m1(mx, 1e-30f, vl), 1.0f / 127.0f, vl);
    vfloat32m4_t sb4 = ax_limb_bcast4(sb),
                 inv4 = ax_limb_bcast4(ax_vrecip_f32m1(sb, vl));
    vint8m1_t zero = __riscv_vmv_v_x_i8m1(0, vl);
    for (uint64_t i = 0; i < kk; i += 4) {
      vfloat32m4_t v
          = __riscv_vfmul_vf_f32m4(ax_limb_rows4(bd + i * n + j, n, vl), scale, vl4);
      vint16m2_t h16
          = __riscv_vfncvt_x_f_w_i16m2(__riscv_vfmul_vv_f32m4(v, inv4, vl4), vl4);
      vfloat32m4_t hi = __riscv_vfwcvt_f_x_v_f32m4(h16, vl4);
      vint8m1_t h = __riscv_vncvt_x_x_w_i8m1(h16, vl4);
      vint8m1_t l = __riscv_vncvt_x_x_w_i8m1(
          __riscv_vfncvt_x_f_w_i16m2(
              __riscv_vfmul_vf_f32m4(
                  __riscv_vfmul_vv_f32m4(__riscv_vfnmsac_vv_f32m4(v, sb4, hi, vl4), inv4, vl4),
                  254.0f, vl4),
              vl4),
          vl4);
      AX_LIMB_B_ROW(0) AX_LIMB_B_ROW(1) AX_LIMB_B_ROW(2) AX_LIMB_B_ROW(3)
    }
    __riscv_vse32_v_f32m1(scd + pw + j, sb, vl);
    __riscv_vse32_v_f32m1(
        scd + pw + n + j, __riscv_vfmul_vf_f32m1(sb, 1.0f / 254.0f, vl), vl);
    j += vl;
  }

  // A's rows into [hi | lo] rows of a2, eight columns per store (K % 8 == 0),
  // their scales into sc[:, :pw], one lane per row (_imc_row_quant), then every
  // row's copy of row 0's column scales.
  const float *ad = (const float *) a.data;
  int8_t *a2d = (int8_t *) a2.data;
  ptrdiff_t rs = (ptrdiff_t) (kk * sizeof(float));
  for (uint64_t i = 0; i < m;) {
    size_t vl = __riscv_vsetvl_e32m1(m - i);
    const float *xr = ad + i * kk;
    int8_t *qr = a2d + i * 2 * kk;
    vfloat32m1_t s
        = ax_rows_scale(ax_rows_amax(xr, rs, kk, vl), scd + i * scw, scw, pw, vl);
    vfloat32m1_t inv = __riscv_vfrdiv_vf_f32m1(s, 1.0f, vl);
    vfloat32m1_t inv254 = __riscv_vfmul_vf_f32m1(inv, 254.0f, vl);
    for (uint64_t j = 0; j < kk; j += 8) {
      vfloat32m1x4_t c = __riscv_vlsseg4e32_v_f32m1x4(xr + j, rs, vl);
      vint16mf2x4_t h = __riscv_vundefined_i16mf2x4(), l = h;
      AX_LIMB_PAIR(0)
      AX_LIMB_PAIR(2) c = __riscv_vlsseg4e32_v_f32m1x4(xr + j + 4, rs, vl);
      AX_LIMB_PAIR(4)
      AX_LIMB_PAIR(6)
      __riscv_vssseg4e16_v_i16mf2x4((int16_t *) (qr + j), 2 * kk, h, vl);
      __riscv_vssseg4e16_v_i16mf2x4((int16_t *) (qr + kk + j), 2 * kk, l, vl);
    }
    i += vl;
  }
  ax_cols_scale(scd, scd + pw, m, scw, pw, 2 * n);
  return 0;
}
