//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// What the IMC quantizers (_imc_grams_quant, _imc_limb_quant) share: per-row
// int8 scales, one lane per row, the int8 rounding and the column-scale copies.
//
// A per-row pass reduces each row to its amax and moves it to a scalar
// register, and that move waits for the vector unit to drain: ~250 cycles a
// row, most of a Grams or limb quantizer. With the rows across the lanes and
// the columns walked by segment loads (four contiguous floats of every row per
// access), a row's amax and scale stay in its lane and nothing leaves the
// vector unit. The arithmetic is the per-row pass's, element for element.

#ifndef AX_IMC_ROW_QUANT
#define AX_IMC_ROW_QUANT

// The amax of each of vl rows of x (row stride rs bytes, k % 4 == 0 columns). A
// segment's four columns are reduced as one m4 group.
static inline vfloat32m1_t
ax_rows_amax(const float *x, ptrdiff_t rs, uint64_t k, size_t vl)
{
  size_t vl4 = __riscv_vsetvlmax_e32m4();
  vfloat32m4_t mx = __riscv_vfmv_v_f_f32m4(0.0f, vl4);
  for (uint64_t j = 0; j < k; j += 4) {
    vfloat32m1x4_t c = __riscv_vlsseg4e32_v_f32m1x4(x + j, rs, vl);
    vfloat32m4_t v = __riscv_vcreate_v_f32m1_f32m4(
        __riscv_vget_v_f32m1x4_f32m1(c, 0), __riscv_vget_v_f32m1x4_f32m1(c, 1),
        __riscv_vget_v_f32m1x4_f32m1(c, 2), __riscv_vget_v_f32m1x4_f32m1(c, 3));
    mx = __riscv_vfmax_vv_f32m4(mx, __riscv_vfabs_v_f32m4(v, vl4), vl4);
  }
  return __riscv_vfmax_vv_f32m1(__riscv_vfmax_vv_f32m1(__riscv_vget_v_f32m4_f32m1(mx, 0),
                                    __riscv_vget_v_f32m4_f32m1(mx, 1), vl),
      __riscv_vfmax_vv_f32m1(__riscv_vget_v_f32m4_f32m1(mx, 2),
          __riscv_vget_v_f32m4_f32m1(mx, 3), vl),
      vl);
}

// The row scale max(amax, 1e-30) / 127, broadcast over the first pw floats of
// each of the vl rows of sc (row stride scw floats).
static inline vfloat32m1_t
ax_rows_scale(vfloat32m1_t amax, float *sc, uint64_t scw, uint64_t pw, size_t vl)
{
  vfloat32m1_t s
      = __riscv_vfdiv_vf_f32m1(__riscv_vfmax_vf_f32m1(amax, 1e-30f, vl), 127.0f, vl);
  for (uint64_t c = 0; c < pw; c++) {
    __riscv_vsse32_v_f32m1(sc + c, (ptrdiff_t) (scw * sizeof(float)), s, vl);
  }
  return s;
}

// x rounded to int8, as int16. No clamp: every caller divides by its own amax / 127, so |x|
// stays below 127.5 (the residual limb too) and the clamp could never fire.
static inline vint16mf2_t
ax_i16(vfloat32m1_t x, size_t vl)
{
  return __riscv_vfncvt_x_f_w_i16mf2(x, vl);
}

static inline vint8mf4_t
ax_i8(vfloat32m1_t x, size_t vl)
{
  return __riscv_vncvt_x_x_w_i8mf4(ax_i16(x, vl), vl);
}

// Two int8 columns (ax_i16) as one int16 column, a in the low byte. A strided
// segment store of four such columns writes eight int8 columns: half the stores
// of four int8 fields, and cheaper than eight.
static inline vint16mf2_t
ax_pack_i8x2(vint16mf2_t a, vint16mf2_t b, size_t vl)
{
  return __riscv_vmacc_vx_i16mf2(__riscv_vand_vx_i16mf2(a, 0xff, vl), 256, b, vl);
}

// The n column scales at cols copied into floats pw.. of each of the m rows of
// sc (row stride scw floats).
static inline void
ax_cols_scale(float *sc, const float *cols, uint64_t m, uint64_t scw, uint64_t pw, uint64_t n)
{
  for (uint64_t j = 0; j < n;) {
    size_t vl = __riscv_vsetvl_e32m8(n - j);
    vfloat32m8_t v = __riscv_vle32_v_f32m8(cols + j, vl);
    for (uint64_t i = 0; i < m; i++) {
      __riscv_vse32_v_f32m8(sc + i * scw + pw + j, v, vl);
    }
    j += vl;
  }
}

#endif
