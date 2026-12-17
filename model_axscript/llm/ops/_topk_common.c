//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Row top-k shared by the vocabulary bands and their merge. The AXQ_TOPK-th largest
// lane-group maximum bounds the answer from below, so one pass keeps the ~64-100 logits at
// or above it, ranked in a register. (vcompress traps on this core: 0.27 ms a call.)

#ifndef AXQ_TOPK_COMMON
#define AXQ_TOPK_COMMON
#define AXQ_TOPK 64

static inline float
ax_topk_redmax(vfloat32m8_t v, size_t vl)
{
  return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m8_f32m1(
      v, __riscv_vfmv_s_f_f32m1(-__builtin_inff(), 1), vl));
}

// Clears the first lane equal to m (the max); returns that lane, or -1.
static inline long
ax_topk_take(vfloat32m8_t *v, float m, size_t vl)
{
  long f = __riscv_vfirst_m_b4(__riscv_vmfeq_vf_f32m8_b4(*v, m, vl), vl);
  vbool4_t at = __riscv_vmseq_vx_u32m8_b4(__riscv_vid_v_u32m8(vl), (uint32_t) f, vl);
  *v = __riscv_vfmerge_vfm_f32m8(*v, -__builtin_inff(), at, vl);
  return f;
}

// The AXQ_TOPK largest of (v, id)[0, n) into (ov, oi), descending, ties to the earlier entry.
static inline void
ax_topk_rank(const float *v, const int32_t *id, uint64_t n, float *ov, int32_t *oi)
{
  vfloat32m8_t r = __riscv_vle32_v_f32m8(v, n);
  vint32m8_t ids = __riscv_vle32_v_i32m8(id, n);
  for (uint64_t j = 0; j < AXQ_TOPK; j++) {
    ov[j] = ax_topk_redmax(r, n);
    long f = ax_topk_take(&r, ov[j], n);
    oi[j] = f < 0 ? 0 : __riscv_vmv_x_s_i32m8_i32(__riscv_vslidedown_vx_i32m8(ids, f, n));
  }
}

// The first entry of v[0, n) equal to its max, cleared, with the max in *m; -1 when none is.
static inline long
ax_topk_take_mem(float *v, uint64_t n, float *m)
{
  size_t vl;
  float mx = -__builtin_inff();
  for (size_t i = 0; i < n; i += vl) {
    vl = __riscv_vsetvl_e32m8(n - i);
    float b = ax_topk_redmax(__riscv_vle32_v_f32m8(v + i, vl), vl);
    mx = b > mx ? b : mx;
  }
  long a = -1;
  for (size_t i = 0; i < n && a < 0; i += vl) {
    vl = __riscv_vsetvl_e32m8(n - i);
    vbool4_t eq = __riscv_vmfeq_vf_f32m8_b4(__riscv_vle32_v_f32m8(v + i, vl), mx, vl);
    long f = __riscv_vfirst_m_b4(eq, vl);
    a = f < 0 ? -1 : (long) i + f;
  }
  if (a >= 0)
    v[a] = -__builtin_inff();
  *m = mx;
  return a;
}

// ax_topk_rank over memory, for a candidate set wider than a register; v is consumed.
static inline void
ax_topk_rank_mem(float *v, const int32_t *id, uint64_t n, float *ov, int32_t *oi)
{
  for (uint64_t j = 0; j < AXQ_TOPK; j++) {
    long a = ax_topk_take_mem(v, n, ov + j);
    oi[j] = a < 0 ? 0 : id[a];
  }
}

// The AXQ_TOPK largest of x[0, n), ids id[i] (or base + i without id), into
// (ov, oi); V, I: scratch of n entries.
static inline void
ax_topk_row(const float *x, const int32_t *id, uint64_t base, uint64_t n,
    float *V, int32_t *I, float *ov, int32_t *oi)
{
  size_t vm = __riscv_vsetvlmax_e32m8(), vl;
  float t = -__builtin_inff();
  if (n >= vm && vm >= AXQ_TOPK) {
    vfloat32m8_t g = __riscv_vle32_v_f32m8(x, vm);
    uint64_t off = vm;
    for (; off + vm <= n; off += vm)
      g = __riscv_vfmax_vv_f32m8(g, __riscv_vle32_v_f32m8(x + off, vm), vm);
    if (off < n)
      g = __riscv_vfmax_vv_f32m8_tu(g, g, __riscv_vle32_v_f32m8(x + off, n - off), n - off);
    for (uint64_t j = 0; j < AXQ_TOPK; j++)
      ax_topk_take(&g, t = ax_topk_redmax(g, vm), vm);
  }
  uint64_t c = 0;
  for (size_t i = 0; i < n; i += vl) {
    vl = __riscv_vsetvl_e32m8(n - i);
    vfloat32m8_t v = __riscv_vle32_v_f32m8(x + i, vl);
    vbool4_t keep = __riscv_vmfge_vf_f32m8_b4(v, t, vl);
    vuint32m8_t lane = __riscv_vid_v_u32m8(vl);
    for (long f; (f = __riscv_vfirst_m_b4(keep, vl)) >= 0;) {
      V[c] = __riscv_vfmv_f_s_f32m8_f32(__riscv_vslidedown_vx_f32m8(v, (size_t) f, vl));
      I[c++] = id ? id[i + f] : (int32_t) (base + i + f);
      keep = __riscv_vmand_mm_b4(
          keep, __riscv_vmsne_vx_u32m8_b4(lane, (uint32_t) f, vl), vl);
    }
  }
  if (c <= vm)
    ax_topk_rank(V, I, c, ov, oi);
  else
    ax_topk_rank_mem(V, I, c, ov, oi);
}
#endif
