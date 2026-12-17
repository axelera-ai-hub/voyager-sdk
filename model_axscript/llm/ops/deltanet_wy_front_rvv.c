//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// The RVV half of the WY/UT DeltaNet sub-chunk before the IMC readout / state update.
//
//     k        (bh, T, dk) f32     kk, qk  (bh, T, T) f32  RAW Grams K K^T, Q K^T
//     v, ks0   (bh, T, dv) f32     ks0 = K S0 from the IMC
//     g, beta  (bh, T)     f32     g is the LOG decay
//  -> vnew     (bh, T, dv) f32     (I + L) Vnew = beta_t (v_t - A_t ks0_t),
//                                  L[t,i] = beta_t exp(gc_t - gc_i) kk[t,i], i < t
//     pm       (bh, T, T)  f32     exp(gc_t - gc_i) qk[t,i], i <= t
//     kdt      (bh, dk, T) f32     exp(gc_T - gc_i) k_i, transposed
//     av       (bh, T)     f32     A_t = exp(gc_t)
//
// Every decay ratio has a non-positive exponent, so nothing overflows and no chunk split
// is needed. Then O = A qs0 + pm Vnew and S_T = A_T S0 + kdt Vnew on the IMC.

static int
rvv_deltanet_wy_front(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t k, v, ks0, g, beta, kk, qk, vnew, pm, kdt, av;
  ctx->api->get_dltensor_arg(ctx, 0, &k);
  ctx->api->get_dltensor_arg(ctx, 1, &v);
  ctx->api->get_dltensor_arg(ctx, 2, &ks0);
  ctx->api->get_dltensor_arg(ctx, 3, &g);
  ctx->api->get_dltensor_arg(ctx, 4, &beta);
  ctx->api->get_dltensor_arg(ctx, 5, &kk);
  ctx->api->get_dltensor_arg(ctx, 6, &qk);
  ctx->api->get_dltensor_arg(ctx, 7, &vnew);
  ctx->api->get_dltensor_arg(ctx, 8, &pm);
  ctx->api->get_dltensor_arg(ctx, 9, &kdt);
  ctx->api->get_dltensor_arg(ctx, 10, &av);

  uint64_t bh = (uint64_t) k.shape[0], n = (uint64_t) k.shape[1];
  uint64_t dk = (uint64_t) k.shape[2], dv = (uint64_t) v.shape[2];
  for (uint64_t h = 0; h < bh; h++) {
    const float *kh = (const float *) k.data + h * n * dk;
    const float *vh = (const float *) v.data + h * n * dv;
    const float *sh = (const float *) ks0.data + h * n * dv;
    const float *gh = (const float *) g.data + h * n;
    const float *bt = (const float *) beta.data + h * n;
    const float *kkh = (const float *) kk.data + h * n * n;
    const float *qkh = (const float *) qk.data + h * n * n;
    float *rh = (float *) vnew.data + h * n * dv;
    float *ph = (float *) pm.data + h * n * n;
    float *kdh = (float *) kdt.data + h * dk * n;
    float *ah = (float *) av.data + h * n;

    // Every per-row scalar is read from a stack copy (ax_copy_f32).
    float gc[n], at[n], bs[n], ratio[n];
    ax_copy_f32(gc, gh, n);
    ax_copy_f32(bs, bt, n);
    float acc = 0.0f;
    for (uint64_t t = 0; t < n; t++) {
      acc += gc[t];
      gc[t] = acc;
    }
    for (uint64_t t = 0; t < n;) {
      size_t vl = __riscv_vsetvl_e32m8(n - t);
      vfloat32m8_t a = ax_vexp_f32m8(__riscv_vle32_v_f32m8(gc + t, vl), vl);
      __riscv_vse32_v_f32m8(ah + t, a, vl);
      __riscv_vse32_v_f32m8(at + t, a, vl);
      t += vl;
    }
    // ratio[t, i] = exp(gc_t - gc_i), P and L in one pass over the whole square, from the
    // exponents staged in P and beta_t in L (kdt's buffer as scratch until the end). P is
    // then zeroed above the diagonal; only L's strict lower triangle is read.
    float *lm = kdh;
    size_t vr = __riscv_vsetvl_e32m8(n);
    vfloat32m8_t gv = __riscv_vle32_v_f32m8(gc, vr);
    __riscv_vse32_v_f32m8(ratio,
        ax_vexp_f32m8(__riscv_vfrsub_vf_f32m8(gv, gc[n - 1], vr), vr), vr);
    for (uint64_t t = 0; t < n; t++) {
      __riscv_vse32_v_f32m8(ph + t * n, __riscv_vfrsub_vf_f32m8(gv, gc[t], vr), vr);
      __riscv_vse32_v_f32m8(lm + t * n, __riscv_vfmv_v_f_f32m8(bs[t], vr), vr);
    }
    for (uint64_t e = 0; e < n * n;) {
      size_t vl = __riscv_vsetvl_e32m4(n * n - e);
      vfloat32m4_t r = ax_vexp_f32m4(__riscv_vle32_v_f32m4(ph + e, vl), vl);
      vfloat32m4_t p = __riscv_vfmul_vv_f32m4(r, __riscv_vle32_v_f32m4(qkh + e, vl), vl);
      r = __riscv_vfmul_vv_f32m4(r, __riscv_vle32_v_f32m4(kkh + e, vl), vl);
      r = __riscv_vfmul_vv_f32m4(r, __riscv_vle32_v_f32m4(lm + e, vl), vl);
      __riscv_vse32_v_f32m4(ph + e, p, vl);
      __riscv_vse32_v_f32m4(lm + e, r, vl);
      e += vl;
    }
    for (uint64_t t = 0; t < n; t++) {
      for (uint64_t i = t + 1; i < n;) {
        size_t vz = __riscv_vsetvl_e32m8(n - i);
        __riscv_vse32_v_f32m8(ph + t * n + i, __riscv_vfmv_v_f_f32m8(0.0f, vz), vz);
        i += vz;
      }
    }
    // The RHS (into vnew), four rows at a time with their loads first.
    for (uint64_t t = 0; t < n; t += 4) {
      for (uint64_t j = 0; j < dv;) {
        size_t vj = __riscv_vsetvl_e32m2(dv - j);
        const float *x = vh + t * dv + j;
        const float *s = sh + t * dv + j;
        vfloat32m2_t x0 = __riscv_vle32_v_f32m2(x, vj);
        vfloat32m2_t s0 = __riscv_vle32_v_f32m2(s, vj);
        vfloat32m2_t x1 = __riscv_vle32_v_f32m2(x + dv, vj);
        vfloat32m2_t s1 = __riscv_vle32_v_f32m2(s + dv, vj);
        vfloat32m2_t x2 = __riscv_vle32_v_f32m2(x + 2 * dv, vj);
        vfloat32m2_t s2 = __riscv_vle32_v_f32m2(s + 2 * dv, vj);
        vfloat32m2_t x3 = __riscv_vle32_v_f32m2(x + 3 * dv, vj);
        vfloat32m2_t s3 = __riscv_vle32_v_f32m2(s + 3 * dv, vj);
        float *y = rh + t * dv + j;
#define AX_RHS_ROW(r, xr, sr)                                              \
  __riscv_vse32_v_f32m2(y + r * dv,                                        \
      __riscv_vfmul_vf_f32m2(                                              \
          __riscv_vfnmsac_vf_f32m2(xr, at[t + r], sr, vj), bs[t + r], vj), \
      vj)
        AX_RHS_ROW(0, x0, s0);
        AX_RHS_ROW(1, x1, s1);
        AX_RHS_ROW(2, x2, s2);
        AX_RHS_ROW(3, x3, s3);
#undef AX_RHS_ROW
        j += vj;
      }
    }
    // Forward substitution, 8 rows at a time: Vnew[t] = RHS[t] - sum_{i<t}
    // L[t,i] Vnew[i]. The rows before the block share one load per i; inside it
    // each finished row feeds the rest.
    size_t vn = __riscv_vsetvl_e32m1(dv);
    float l0[8 * n]; // the block's rows of L
    for (uint64_t t0 = 0; t0 < n; t0 += 8) {
      ax_copy_f32(l0, lm + t0 * n, 8 * n);
      float *r0 = rh + t0 * dv;
      vfloat32m1_t c0 = __riscv_vle32_v_f32m1(r0, vn);
      vfloat32m1_t c1 = __riscv_vle32_v_f32m1(r0 + dv, vn);
      vfloat32m1_t c2 = __riscv_vle32_v_f32m1(r0 + 2 * dv, vn);
      vfloat32m1_t c3 = __riscv_vle32_v_f32m1(r0 + 3 * dv, vn);
      vfloat32m1_t c4 = __riscv_vle32_v_f32m1(r0 + 4 * dv, vn);
      vfloat32m1_t c5 = __riscv_vle32_v_f32m1(r0 + 5 * dv, vn);
      vfloat32m1_t c6 = __riscv_vle32_v_f32m1(r0 + 6 * dv, vn);
      vfloat32m1_t c7 = __riscv_vle32_v_f32m1(r0 + 7 * dv, vn);
      for (uint64_t i = 0; i < t0; i++) {
        vfloat32m1_t vi = __riscv_vle32_v_f32m1(rh + i * dv, vn);
        c0 = __riscv_vfnmsac_vf_f32m1(c0, l0[i], vi, vn);
        c1 = __riscv_vfnmsac_vf_f32m1(c1, l0[n + i], vi, vn);
        c2 = __riscv_vfnmsac_vf_f32m1(c2, l0[2 * n + i], vi, vn);
        c3 = __riscv_vfnmsac_vf_f32m1(c3, l0[3 * n + i], vi, vn);
        c4 = __riscv_vfnmsac_vf_f32m1(c4, l0[4 * n + i], vi, vn);
        c5 = __riscv_vfnmsac_vf_f32m1(c5, l0[5 * n + i], vi, vn);
        c6 = __riscv_vfnmsac_vf_f32m1(c6, l0[6 * n + i], vi, vn);
        c7 = __riscv_vfnmsac_vf_f32m1(c7, l0[7 * n + i], vi, vn);
      }
#define AX_SOLVE_ROW(r, acc)                                 \
  do {                                                       \
    __riscv_vse32_v_f32m1(r0 + r * dv, acc, vn);             \
    const float *lc = l0 + t0 + r;                           \
    if (r < 1)                                               \
      c1 = __riscv_vfnmsac_vf_f32m1(c1, lc[n], acc, vn);     \
    if (r < 2)                                               \
      c2 = __riscv_vfnmsac_vf_f32m1(c2, lc[2 * n], acc, vn); \
    if (r < 3)                                               \
      c3 = __riscv_vfnmsac_vf_f32m1(c3, lc[3 * n], acc, vn); \
    if (r < 4)                                               \
      c4 = __riscv_vfnmsac_vf_f32m1(c4, lc[4 * n], acc, vn); \
    if (r < 5)                                               \
      c5 = __riscv_vfnmsac_vf_f32m1(c5, lc[5 * n], acc, vn); \
    if (r < 6)                                               \
      c6 = __riscv_vfnmsac_vf_f32m1(c6, lc[6 * n], acc, vn); \
    if (r < 7)                                               \
      c7 = __riscv_vfnmsac_vf_f32m1(c7, lc[7 * n], acc, vn); \
  } while (0)
      AX_SOLVE_ROW(0, c0);
      AX_SOLVE_ROW(1, c1);
      AX_SOLVE_ROW(2, c2);
      AX_SOLVE_ROW(3, c3);
      AX_SOLVE_ROW(4, c4);
      AX_SOLVE_ROW(5, c5);
      AX_SOLVE_ROW(6, c6);
      AX_SOLVE_ROW(7, c7);
#undef AX_SOLVE_ROW
    }
    // kdt[:, i] = exp(gc_T - gc_i) k_i (ratio holds the last row's), four
    // columns of k per strided segment load.
    size_t vt = __riscv_vsetvl_e32m1(n);
    vfloat32m1_t rt = __riscv_vle32_v_f32m1(ratio, vt);
    for (uint64_t c = 0; c < dk; c += 4) {
      vfloat32m1x4_t kc = __riscv_vlsseg4e32_v_f32m1x4(kh + c, dk * sizeof(float), vt);
      float *kr = kdh + c * n;
#define AX_KDT_ROW(f)               \
  __riscv_vse32_v_f32m1(kr + f * n, \
      __riscv_vfmul_vv_f32m1(__riscv_vget_v_f32m1x4_f32m1(kc, f), rt, vt), vt)
      AX_KDT_ROW(0);
      AX_KDT_ROW(1);
      AX_KDT_ROW(2);
      AX_KDT_ROW(3);
#undef AX_KDT_ROW
    }
  }
  return 0;
}
