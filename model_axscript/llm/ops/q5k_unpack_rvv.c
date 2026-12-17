//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// GGUF Q5_K weight unpack with the per-sub-block scale folded in (llm.q5k_unpack_rvv).
//
//     src     packed low nibbles, uint8, two weights per byte (high nibble first)
//     sc      one 6-bit sub-block scale per lane, shared by a group of chunks
//     hb      high (5th) bits: one byte per lane serves 4 chunks x both planes
//     dst     int16, sc * q per weight -- q is unsigned 0..31, sc 0..63, so 0..1953
//     plane   plane size in bytes (also the scale/highbit vector length)
//     group   chunks sharing one scale vector (32 / 2 = 16 for Q5_K's 32-weight blocks)
//
// Same N-major layout as q4k_unpack_rvv: a lane is an OUTPUT CHANNEL, successive chunks
// walk positions within one sub-block, so a whole group shares one scale vector.
//
// The 5th bit is the only structural difference from Q4_K, and the packing keeps it at
// NATIVE density (1 bit/weight, total 5.25 bpw + 0.25 for the min table = Q5_K's 5.5).
// Byte `hb[lane]` of the k-th high-bit vector carries, for chunk 4k+c of that lane:
//     bit c      -> high bit of the HIGH-nibble weight
//     bit c + 4  -> high bit of the LOW-nibble weight
// so one byte serves 4 chunks and both planes, and the test is a shift by a runtime
// scalar into the sign position followed by a compare -- uniform across lanes, no
// gather (vrgather is O(vl^2) here) and no per-lane shift amounts. Holding one high-bit
// vector rather than two also keeps the live set inside 32 registers.
//
// Cost model (validated to ~5% on six kernels): VRF write bytes / 128 per cycle. Per
// 2048-byte chunk this kernel writes 23680 B against Q4_K's 14464 -> ~185 cycles, 1.64x.
// The extra is two mask generations (2048 + 256 each) and two masked ORs (2048 each).
//
// No dcache_invalidate_buffer, for the same reason as q4k_unpack_rvv: every access here
// is a vector access and Raptor's VLSU reaches the L1 scratchpad directly, bypassing the
// scalar data cache. Add one if a scalar access is ever introduced.

// One chunk: split nibbles, splice in the 5th bit under a mask, scale, store.
#define AX_Q5K_CHUNK(v, sc, hb, cc, dhi, dlo, vl)                                         \
  do {                                                                                    \
    vbool2_t mh = __riscv_vmslt_vx_i8m4_b2(                                               \
        __riscv_vreinterpret_v_u8m4_i8m4(__riscv_vsll_vx_u8m4(hb, 7 - (cc), vl)), 0, vl); \
    vuint8m4_t hn = __riscv_vsrl_vx_u8m4(v, 4, vl);                                       \
    hn = __riscv_vor_vx_u8m4_mu(mh, hn, hn, 16, vl);                                      \
    __riscv_vse16_v_u16m8(dhi, __riscv_vwmulu_vv_u16m8(hn, sc, vl), vl);                  \
    vbool2_t ml = __riscv_vmslt_vx_i8m4_b2(                                               \
        __riscv_vreinterpret_v_u8m4_i8m4(__riscv_vsll_vx_u8m4(hb, 3 - (cc), vl)), 0, vl); \
    vuint8m4_t ln = __riscv_vand_vx_u8m4(v, 0x0F, vl);                                    \
    ln = __riscv_vor_vx_u8m4_mu(ml, ln, ln, 16, vl);                                      \
    __riscv_vse16_v_u16m8(dlo, __riscv_vwmulu_vv_u16m8(ln, sc, vl), vl);                  \
  } while (0)

// Fast path: one vector covers a whole plane, so the scale vector is loaded
// once per group and the high-bit vector once per four chunks.
static void
ax_q5k_unpack_hoisted(const uint8_t *p, const uint8_t *c, const uint8_t *h,
    uint16_t *d, uint64_t total, uint64_t plane, uint64_t group)
{
  size_t vl = __riscv_vsetvl_e8m4(plane);
  uint64_t ngroups = total / (group * plane);
  for (uint64_t g = 0; g < ngroups; g++) {
    vuint8m4_t sc = __riscv_vle8_v_u8m4(c + g * plane, vl);
    for (uint64_t k = 0; k < group / 4; k++) {
      vuint8m4_t hb = __riscv_vle8_v_u8m4(h + (g * (group / 4) + k) * plane, vl);
      for (int cc = 0; cc < 4; cc++) {
        uint64_t off = (g * group + k * 4 + cc) * plane;
        vuint8m4_t v = __riscv_vle8_v_u8m4(p + off, vl);
        AX_Q5K_CHUNK(v, sc, hb, cc, d + 2 * off, d + 2 * off + plane, vl);
      }
    }
  }
}

// Correct for any total, plane and group, including hardware whose e8m4 VLMAX is below
// the requested plane. Reloads the scale and high-bit vectors per chunk, so it does not
// get the amortisation; the hoisted path takes over whenever its preconditions hold.
static void
ax_q5k_unpack_generic(const uint8_t *p, const uint8_t *c, const uint8_t *h,
    uint16_t *d, uint64_t total, uint64_t plane, uint64_t group)
{
  uint64_t nchunk = total / plane;
  for (uint64_t chunk = 0; chunk < nchunk; chunk++) {
    const uint8_t *sb = c + (chunk / group) * plane;
    const uint8_t *hbase = h + (chunk / 4) * plane;
    int cc = (int) (chunk & 3);
    uint64_t off = chunk * plane;
    for (uint64_t i = 0; i < plane;) {
      size_t vl = __riscv_vsetvl_e8m4(plane - i);
      vuint8m4_t v = __riscv_vle8_v_u8m4(p + off + i, vl);
      vuint8m4_t sc = __riscv_vle8_v_u8m4(sb + i, vl);
      vuint8m4_t hb = __riscv_vle8_v_u8m4(hbase + i, vl);
      AX_Q5K_CHUNK(v, sc, hb, cc, d + 2 * off + i, d + 2 * off + plane + i, vl);
      i += vl;
    }
  }
}

static int
rvv_q5k_unpack(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t src, sc, hb, dst;
  ctx->api->get_dltensor_arg(ctx, 0, &src);
  ctx->api->get_dltensor_arg(ctx, 1, &sc);
  ctx->api->get_dltensor_arg(ctx, 2, &hb);
  ctx->api->get_dltensor_arg(ctx, 3, &dst);
  uint64_t plane = ctx->api->get_uint64_arg(ctx, 4);
  uint64_t group = ctx->api->get_uint64_arg(ctx, 5);

  uint64_t total = 1;
  for (int32_t a = 0; a < src.ndim; a++)
    total *= (uint64_t) src.shape[a];
  if (total == 0)
    return 0;

  size_t vl;
  __asm__ volatile("vsetvli %0, %1, e8, m4, ta, ma" : "=r"(vl) : "r"(plane));
  if (vl == plane && group % 4 == 0 && total % (group * plane) == 0) {
    ax_q5k_unpack_hoisted((const uint8_t *) src.data, (const uint8_t *) sc.data,
        (const uint8_t *) hb.data, (uint16_t *) dst.data, total, plane, group);
  } else {
    ax_q5k_unpack_generic((const uint8_t *) src.data, (const uint8_t *) sc.data,
        (const uint8_t *) hb.data, (uint16_t *) dst.data, total, plane, group);
  }
  return 0;
}
