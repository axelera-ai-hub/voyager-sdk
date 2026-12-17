//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// The RVV half of the WY/UT DeltaNet sub-chunk after the IMC matmuls.
//
//     qs0, oi  (bh, T, dv) f32    Q S0 and pm Vnew from the IMC
//     u        (bh, dk, dv) f32   kdt Vnew from the IMC
//     av       (bh, T) f32        A_t
//     ss       (PW,) f32          state_scale (0 drops a stale state)
//     state    (bh, dk, dv) f32   in place: S <- A_T ss S + u
//  -> out      (bh, T, dv) f32    A_t qs0_t + oi_t

static int
rvv_deltanet_wy_back(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t qs0, oi, u, av, ss, state, out;
  ctx->api->get_dltensor_arg(ctx, 0, &qs0);
  ctx->api->get_dltensor_arg(ctx, 1, &oi);
  ctx->api->get_dltensor_arg(ctx, 2, &u);
  ctx->api->get_dltensor_arg(ctx, 3, &av);
  ctx->api->get_dltensor_arg(ctx, 4, &ss);
  ctx->api->get_dltensor_arg(ctx, 5, &state);
  ctx->api->get_dltensor_arg(ctx, 6, &out);

  uint64_t bh = (uint64_t) qs0.shape[0], n = (uint64_t) qs0.shape[1],
           dv = (uint64_t) qs0.shape[2];
  uint64_t dk = (uint64_t) u.shape[1];
  float scale = ((const float *) ss.data)[0];
  for (uint64_t h = 0; h < bh; h++) {
    float ah[n]; // A_t, read from a stack copy (ax_copy_f32)
    ax_copy_f32(ah, (const float *) av.data + h * n, n);
    const float *qh = (const float *) qs0.data + h * n * dv;
    const float *oh = (const float *) oi.data + h * n * dv;
    float *yh = (float *) out.data + h * n * dv;
    // Four rows at a time with their loads first.
    for (uint64_t t = 0; t < n; t += 4) {
      for (uint64_t j = 0; j < dv;) {
        size_t vl = __riscv_vsetvl_e32m2(dv - j);
        const float *o = oh + t * dv + j;
        const float *q = qh + t * dv + j;
        vfloat32m2_t o0 = __riscv_vle32_v_f32m2(o, vl);
        vfloat32m2_t q0 = __riscv_vle32_v_f32m2(q, vl);
        vfloat32m2_t o1 = __riscv_vle32_v_f32m2(o + dv, vl);
        vfloat32m2_t q1 = __riscv_vle32_v_f32m2(q + dv, vl);
        vfloat32m2_t o2 = __riscv_vle32_v_f32m2(o + 2 * dv, vl);
        vfloat32m2_t q2 = __riscv_vle32_v_f32m2(q + 2 * dv, vl);
        vfloat32m2_t o3 = __riscv_vle32_v_f32m2(o + 3 * dv, vl);
        vfloat32m2_t q3 = __riscv_vle32_v_f32m2(q + 3 * dv, vl);
        float *y = yh + t * dv + j;
        __riscv_vse32_v_f32m2(y, __riscv_vfmacc_vf_f32m2(o0, ah[t], q0, vl), vl);
        __riscv_vse32_v_f32m2(y + dv, __riscv_vfmacc_vf_f32m2(o1, ah[t + 1], q1, vl), vl);
        __riscv_vse32_v_f32m2(
            y + 2 * dv, __riscv_vfmacc_vf_f32m2(o2, ah[t + 2], q2, vl), vl);
        __riscv_vse32_v_f32m2(
            y + 3 * dv, __riscv_vfmacc_vf_f32m2(o3, ah[t + 3], q3, vl), vl);
        j += vl;
      }
    }
    float decay = ah[n - 1] * scale;
    float *sh = (float *) state.data + h * dk * dv;
    const float *uh = (const float *) u.data + h * dk * dv;
    for (uint64_t e = 0; e < dk * dv;) {
      size_t vl = __riscv_vsetvl_e32m8(dk * dv - e);
      __riscv_vse32_v_f32m8(sh + e,
          __riscv_vfmacc_vf_f32m8(__riscv_vle32_v_f32m8(uh + e, vl), decay,
              __riscv_vle32_v_f32m8(sh + e, vl), vl),
          vl);
      e += vl;
    }
  }
  return 0;
}
