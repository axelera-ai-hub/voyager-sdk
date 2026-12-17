//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Gated RMSNorm tail of the DeltaNet block, fp32 on the AI core's RVV unit.
//
//     x       (rows, d) f32  -- recurrence readout, one head's value dim per row
//     gate    (rows, d) f32  -- the z projection
//     weight  (1, d)    f32
//     y       (rows, d) f32  -- weight * x * rsqrt(mean(x^2) + eps) * silu(gate)
//     eps     UINT64         -- fp32 bit pattern
//
// Two float18 LUTs collapse into exact arithmetic here: the inverse square root
// and the SiLU. It also removes the eps bookkeeping the DPU path needed -- that
// kernel normalised with eps' = d*eps so its rsqrt saw variance + d*eps, and the
// LUT then had to be fitted over exactly that rescaled domain. Here eps is just
// eps, matching the torch GatedRMSNorm directly.

static int
rvv_deltanet_gated_rmsnorm(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t x, gate, weight, y;
  ctx->api->get_dltensor_arg(ctx, 0, &x);
  ctx->api->get_dltensor_arg(ctx, 1, &gate);
  ctx->api->get_dltensor_arg(ctx, 2, &weight);
  ctx->api->get_dltensor_arg(ctx, 3, &y);
  float eps = ax_bits_to_f32((uint32_t) ctx->api->get_uint64_arg(ctx, 4));

  uint64_t rows = (uint64_t) x.shape[0];
  uint64_t d = (uint64_t) x.shape[1];

  const float *x_data = (const float *) x.data;
  const float *gate_data = (const float *) gate.data;
  const float *weight_data = (const float *) weight.data;
  float *y_data = (float *) y.data;
  ptrdiff_t row_bstride = (ptrdiff_t) (d * sizeof(float));
  float inv_d = 1.0f / (float) d;

  // The write-back below runs nrb rows at once so its vector ops are FULL WIDTH. d is a
  // head's value dim -- 128 on Qwen3.5, an eighth of e32m8's 1024 lanes -- and the SiLU
  // is ~1200 cycles whatever the vl, so a row-at-a-time write-back paid the whole of it
  // per row: 2048 rows of a 128-token prefill chunk cost 13.5 ms, 26x two
  // deltanet_l2norm_rvv passes over the same rows. Rows are contiguous, so batching them
  // is just a wider vl; what it costs is materialising the per-row scale and the
  // per-column weight as vectors instead of a splat and a d-wide load.
  size_t vmax = __riscv_vsetvlmax_e32m4();
  uint64_t nrb = (d >= vmax) ? 1 : (vmax / d);
  uint64_t wide = nrb * d;
  float wrep[wide];
  for (uint64_t i = 0; i < nrb; i++) {
    for (uint64_t j = 0; j < d;) {
      size_t v = __riscv_vsetvl_e32m4(d - j);
      __riscv_vse32_v_f32m4(
          wrep + i * d + j, __riscv_vle32_v_f32m4(weight_data + j, v), v);
      j += v;
    }
  }
  // The tiled weight is loop-invariant, so it is read into registers ONCE and
  // wrep is never touched again. Materialising it per row block instead
  // cost 4.5x whenever the dcache was not there to absorb the re-reads.
  size_t vwide = __riscv_vsetvl_e32m4(wide);
  vfloat32m4_t vw = __riscv_vle32_v_f32m4(wrep, vwide);
  vuint32m4_t vlane = __riscv_vid_v_u32m4(vwide);

  for (uint64_t r = 0; r < rows;) {
    size_t vl = __riscv_vsetvl_e32m2(rows - r);
    const float *xr = x_data + r * d;

    vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    for (uint64_t j = 0; j < d; j += 4) {
      vfloat32m2x4_t c = __riscv_vlsseg4e32_v_f32m2x4(xr + j, row_bstride, vl);
      acc = ax_vsumsq4_f32m2(acc, c, vl);
    }
    acc = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(acc, inv_d, vl), eps, vl);
    vfloat32m2_t inv = __riscv_vfrdiv_vf_f32m2(__riscv_vfsqrt_v_f32m2(acc, vl), 1.0f, vl);

    // The reduction above needs this row-block transpose (see
    // deltanet_l2norm_rvv.c); the write-back does not -- each row's `inv` is
    // already a scalar. One vse32 moves every row's scalar out of the vector
    // unit at once, rather than draining the queue once per row.
    float inv_buf[vl];
    __riscv_vse32_v_f32m2(inv_buf, inv, vl);

    for (uint64_t rr = 0; rr < vl; rr += nrb) {
      uint64_t nr = (vl - rr < nrb) ? (vl - rr) : nrb;
      size_t vl2 = __riscv_vsetvl_e32m4(nr * d);
      // The per-row scale is piecewise constant with period d. Merging it in
      // under lane masks keeps it in registers; the scratch array it replaces
      // was written and read straight back through memory once per row block.
      vfloat32m4_t vinv = __riscv_vfmv_v_f_f32m4(inv_buf[rr], vl2);
      for (uint64_t i = 1; i < nr; i++) {
        vinv = __riscv_vfmerge_vfm_f32m4(vinv, inv_buf[rr + i],
            __riscv_vmsgtu_vx_u32m4_b8(vlane, (uint32_t) (i * d - 1), vl2), vl2);
      }
      const float *xr2 = x_data + (r + rr) * d;
      vfloat32m4_t v = __riscv_vfmul_vv_f32m4(
          __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(xr2, vl2), vinv, vl2), vw, vl2);
      vfloat32m4_t g = __riscv_vle32_v_f32m4(gate_data + (r + rr) * d, vl2);
      vfloat32m4_t silu = __riscv_vfmul_vv_f32m4(g, ax_vsigmoid_f32m4(g, vl2), vl2);
      __riscv_vse32_v_f32m4(
          y_data + (r + rr) * d, __riscv_vfmul_vv_f32m4(v, silu, vl2), vl2);
    }
    r += vl;
  }
  return 0;
}
