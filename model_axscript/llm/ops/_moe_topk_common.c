//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Shared by decode and prefill top-k, so a prompt token routes exactly as at
// decode; the selection is _topk_common's.

#ifndef AXQ_MOE_TOPK_COMMON
#define AXQ_MOE_TOPK_COMMON
#define AXQ_MOE_MAX_E 1024
#define AXQ_MOE_MAX_K 16

// The k largest of work[0, n) (descending, ties to the lowest index; each cleared) in at, and
// their softmax weights in w (== softmax, top-k, renormalise). Returns 1 on NaN logits.
static inline int
ax_moe_topk(float *work, uint64_t n, uint64_t k, long *at, float *w)
{
  float top[AXQ_MOE_MAX_K];
  for (uint64_t j = 0; j < k; j++) {
    if ((at[j] = ax_topk_take_mem(work, n, top + j)) < 0)
      return 1;
  }
  vfloat32m1_t t = __riscv_vfsub_vf_f32m1(__riscv_vle32_v_f32m1(top, k), top[0], k);
  vfloat32m1_t e = ax_vexp_f32m1(t, k);
  float s = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredosum_vs_f32m1_f32m1(e, __riscv_vfmv_s_f_f32m1(0.0f, 1), k));
  __riscv_vse32_v_f32m1(w, __riscv_vfmul_vf_f32m1(e, 1.0f / s, k), k);
  return 0;
}

// Band c at L + c * stride; the shared-expert gate at lane per_band of the last band.
static inline int
ax_moe_route(const float *L, uint64_t stride, uint64_t bands, uint64_t per_band,
    uint64_t k, long *at, float *w, float *gate)
{
  uint64_t n = bands * per_band;
  if (n > AXQ_MOE_MAX_E || k == 0 || k > AXQ_MOE_MAX_K || k > n || per_band >= 64)
    return 1;
  float work[AXQ_MOE_MAX_E];
  size_t vl;
  for (uint64_t c = 0; c < bands; c++) {
    for (size_t i = 0; i < per_band; i += vl) {
      vl = __riscv_vsetvl_e32m8(per_band - i);
      __riscv_vse32_v_f32m8(work + c * per_band + i,
          __riscv_vle32_v_f32m8(L + c * stride + i, vl), vl);
    }
  }
  *gate = __riscv_vfmv_f_s_f32m1_f32(ax_vsigmoid_f32m1(
      __riscv_vfmv_s_f_f32m1(L[(bands - 1) * stride + per_band], 1), 1));
  return ax_moe_topk(work, n, k, at, w);
}
#endif
