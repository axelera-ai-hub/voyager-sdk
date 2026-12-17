//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Rotated symmetric int5 unpack (llm.int5_unpack_rvv).
//
//     src   low-nibble plane, uint8, two weights per byte (high nibble first)
//     msk   fifth-bit plane, PRE-TRANSPOSED to RVV mask layout: plane/8 bytes per weight
//           position, one bit per lane, high position then low
//     code  packed 4-bit codes, two groups per byte; the VALUE is capped at 7
//     dst   int8, q*c with q = ql - 16*s in [-16,15] and c in [1,7], so [-112,105]
//
// WHY THE FIFTH BIT IS A MASK PLANE. 5-bit fields straddle byte boundaries: packed 8-per-
// 5-bytes, half the weights need bits from two bytes and the extract runs ~3x the op count
// of nibbles. Splitting into a nibble plus a 1-bit plane is no better if that bit has to be
// shifted out per weight position (vand + vmsne + masked op ~= 49 cyc each). But the bit
// only ever feeds a MASK, so the host stores it already in mask layout and the device just
// loads it: vlm.v is a 256-byte load and needs no extraction at all.
//
//     q * c = (ql - 16*s) * c = ql*c - 16c*s
//
// so the nibble path is unchanged from rot_int4 -- vand/vsll give ql*16, vmulhu against
// 16c gives ql*c exactly (low byte identically zero) -- and the fifth bit costs one
// masked vnmsac.vx subtracting the SAME 16c vector the multiply already holds.
//
// The code value is capped at 7, not 15, because q*c must fit int8: max|q|*cmax = 16*7 =
// 112. That is the constraint that forces int4 whenever the code is 4 bits.

// Hand-scheduled, mirroring rot_int4_unpack_rvv: explicit registers and a double-buffered
// data load, because Raptor is in-order with no renaming and the compiler's reuse
// serialises the VLSU against the VALU on false hazards. The intrinsics version measured
// 142 cyc/chunk against this one's figure in the header table.
//   v0        mask, reloaded per weight position by vlm.v (256 B, no extraction)
//   v4 / v24  packed nibbles, double-buffered across chunks
//   v8        16*c for the current group
//   v28       the raw code plane (one byte serves two groups)
//   v12 / v16 the two output planes of a chunk
#define AX_I5_CHUNK(src, th, tl)           \
  "vand.vx " th ", " src ", %[kf0]\n\t"    \
  "vsll.vi " tl ", " src ", 4\n\t"         \
  "vmulhu.vv " th ", " th ", v8\n\t"       \
  "vmulhu.vv " tl ", " tl ", v8\n\t"       \
  "vlm.v v0, (%[m])\n\t"                   \
  "add %[m], %[m], %[mb]\n\t"              \
  "vnmsac.vx " th ", %[one], v8, v0.t\n\t" \
  "vlm.v v0, (%[m])\n\t"                   \
  "add %[m], %[m], %[mb]\n\t"              \
  "vnmsac.vx " tl ", %[one], v8, v0.t\n\t" \
  "vse8.v " th ", (%[dh])\n\t"             \
  "vse8.v " tl ", (%[dl])\n\t"             \
  "add %[dh], %[dh], %[ds]\n\t"            \
  "add %[dl], %[dl], %[ds]\n\t"

#define AX_I5_LOAD(reg, lbl)          \
  "vle8.v " reg ", (%[s])\n\t"        \
  "add %[s], %[s], %[pl]\n\t"         \
  "bgeu %[slast], %[s], " lbl "f\n\t" \
  "mv %[s], %[slast]\n\t" lbl ":\n\t"

static inline void
ax_int5_pipe(const uint8_t *s, const uint8_t *cp, const uint8_t *mp, int8_t *d,
    uint64_t total, uint64_t plane, uint64_t group)
{
  uint64_t npair = total / (2 * group * plane);
  uint64_t half_iters = group / 2;
  const uint8_t *s_last = s + total - plane;
  uint64_t dh = (uint64_t) d;
  uint64_t dl = dh + plane;
  uint64_t dstep = 2 * plane;
  uint64_t mb = plane / 8;
  uint8_t one = 1;
  __asm__("" : "+r"(one)); // keep vnmsac.vx from folding into vsub.vv

  __asm__ volatile(
      "vsetvli t0, %[pl], e8, m4, ta, ma\n\t"
      "4:\n\t"
      "vle8.v v28, (%[c])\n\t" // one code byte per TWO groups
      "add %[c], %[c], %[pl]\n\t"
      "vand.vx v8, v28, %[kf0]\n\t" // first group: c_hi * 16
      "mv t3, %[two]\n\t"
      "3:\n\t"
      "mv t2, %[hi]\n\t" AX_I5_LOAD("v4", "10") "1:\n\t" AX_I5_LOAD("v24", "11")
          AX_I5_CHUNK("v4", "v12", "v16") AX_I5_LOAD("v4", "12")
              AX_I5_CHUNK("v24", "v12", "v16") "addi t2, t2, -1\n\t"
                                               "bnez t2, 1b\n\t"
                                               "sub %[s], %[s], %[pl]\n\t"
                                               "bgeu %[slast], %[s], 13f\n\t"
                                               "mv %[s], %[slast]\n\t"
                                               "13:\n\t"
                                               "vsll.vi v8, v28, 4\n\t" // second group: c_lo * 16
                                               "addi t3, t3, -1\n\t"
                                               "bnez t3, 3b\n\t"
                                               "addi %[np], %[np], -1\n\t"
                                               "bnez %[np], 4b\n\t"
      : [s] "+r"(s), [c] "+r"(cp), [m] "+r"(mp), [dh] "+r"(dh), [dl] "+r"(dl), [np] "+r"(npair)
      : [pl] "r"(plane), [ds] "r"(dstep), [slast] "r"(s_last), [hi] "r"(half_iters),
      [kf0] "r"((uint64_t) 0xF0), [one] "r"((uint64_t) one), [mb] "r"(mb), [two] "r"((uint64_t) 2)
      : "t0", "t2", "t3", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6",
      "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17",
      "v18", "v19", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

static void
ax_int5_unpack(const uint8_t *s, const uint8_t *cp, const uint8_t *mp,
    int8_t *d, uint64_t total, uint64_t plane, uint64_t group)
{
  size_t vl;
  __asm__ volatile("vsetvli %0, %1, e8, m4, ta, ma" : "=r"(vl) : "r"(plane));
  if (vl == plane && group >= 2 && (group & 1) == 0 && total % (2 * group * plane) == 0) {
    ax_int5_pipe(s, cp, mp, d, total, plane, group);
    return;
  }
  uint64_t nchunk = total / plane;
  uint64_t mbb = plane / 8;
  uint8_t one = 1;
  __asm__("" : "+r"(one));
  for (uint64_t ch = 0; ch < nchunk; ch++) {
    uint64_t g = ch / group;
    const uint8_t *cb = cp + (g / 2) * plane;
    const uint8_t *m = mp + ch * 2 * mbb;
    uint64_t base = ch * plane;
    for (uint64_t i = 0; i < plane;) {
      size_t vv = __riscv_vsetvl_e8m4(plane - i);
      vuint8m4_t cc = __riscv_vle8_v_u8m4(cb + i, vv);
      vuint8m4_t sc = (g & 1) ? __riscv_vsll_vx_u8m4(cc, 4, vv) :
                                __riscv_vand_vx_u8m4(cc, 0xF0, vv);
      vuint8m4_t v = __riscv_vle8_v_u8m4(s + base + i, vv);
      vuint8m4_t hi = __riscv_vmulhu_vv_u8m4(__riscv_vand_vx_u8m4(v, 0xF0, vv), sc, vv);
      vuint8m4_t lo = __riscv_vmulhu_vv_u8m4(__riscv_vsll_vx_u8m4(v, 4, vv), sc, vv);
      hi = __riscv_vnmsac_vx_u8m4_mu(__riscv_vlm_v_b2(m + i / 8, vv), hi, one, sc, vv);
      lo = __riscv_vnmsac_vx_u8m4_mu(
          __riscv_vlm_v_b2(m + mbb + i / 8, vv), lo, one, sc, vv);
      __riscv_vse8_v_i8m4(d + 2 * base + i, __riscv_vreinterpret_v_u8m4_i8m4(hi), vv);
      __riscv_vse8_v_i8m4(
          d + 2 * base + plane + i, __riscv_vreinterpret_v_u8m4_i8m4(lo), vv);
      i += vv;
    }
  }
}

static int
rvv_int5_unpack(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t src, code, msk, dst;
  ctx->api->get_dltensor_arg(ctx, 0, &src);
  ctx->api->get_dltensor_arg(ctx, 1, &code);
  ctx->api->get_dltensor_arg(ctx, 2, &msk);
  ctx->api->get_dltensor_arg(ctx, 3, &dst);
  uint64_t plane = ctx->api->get_uint64_arg(ctx, 4);
  uint64_t group = ctx->api->get_uint64_arg(ctx, 5);
  uint64_t total = 1;
  for (int32_t a = 0; a < src.ndim; a++)
    total *= (uint64_t) src.shape[a];
  if (total == 0)
    return 0;
  ax_int5_unpack((const uint8_t *) src.data, (const uint8_t *) code.data,
      (const uint8_t *) msk.data, (int8_t *) dst.data, total, plane, group);
  return 0;
}
