//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Rotated symmetric int4 unpack with PACKED 4-bit codes (llm.rot_int4_unpack_rvv).
//
//     src    packed nibbles, uint8, two weights per byte, PRE-XORED with 0x88
//     code   packed 4-bit codes, uint8, TWO GROUPS per byte (high nibble first)
//     dst    int8, (q-8)*c, spans -120..105
//     plane  plane size in bytes
//     group  chunks sharing one code vector (4 for an 8-weight scale block)
//
// Why this exists separately from q4k_unpack_i8_rvv, which computes the same
// floor((q-8)*scf/16): that kernel takes scf as a FULL BYTE, because Q4_K needs its
// 8.4-bit fixed-point scale. This format's code is only 4 bits, so storing a byte per
// group wastes half the scale stream -- 4 + 8/8 = 5.0 bpw instead of 4 + 4/8 = 4.5.
//
// Unpacking the code is nearly free because the x16 the multiply already needs is
// exactly what a nibble extract produces:
//     (cp & 0xF0)  == c_hi * 16       one vand, no shift
//     (cp << 4)    == c_lo * 16       one vsll
// and vmulhsu(q*16, 16c) = (q*16 * 16c) >> 8 = q*c exactly, low byte identically zero.
// So the whole cost of halving the scale stream is one extra VALU op per TWO groups,
// against a 10% cut in DDR traffic on a path that is DDR-bound. The group loop is
// unrolled twice to consume the two nibbles of one code byte.
//
// No dcache_invalidate_buffer: every access is a vector access and Raptor's VLSU reaches
// the L1 scratchpad directly, bypassing the scalar data cache.

#define AX_RI4_CHUNK(src, th, tl, sc)     \
  "vand.vx " th ", " src ", %[kf0]\n\t"   \
  "vsll.vi " tl ", " src ", 4\n\t"        \
  "vmulhsu.vv " th ", " th ", " sc "\n\t" \
  "vmulhsu.vv " tl ", " tl ", " sc "\n\t" \
  "vse8.v " th ", (%[dh])\n\t"            \
  "vse8.v " tl ", (%[dl])\n\t"            \
  "add %[dh], %[dh], %[ds]\n\t"           \
  "add %[dl], %[dl], %[ds]\n\t"

#define AX_RI4_LOAD(reg, lbl)         \
  "vle8.v " reg ", (%[s])\n\t"        \
  "add %[s], %[s], %[pl]\n\t"         \
  "bgeu %[slast], %[s], " lbl "f\n\t" \
  "mv %[s], %[slast]\n\t" lbl ":\n\t"

// One code byte serves two groups: high nibble then low.
static inline void
ax_ri4_pipe(const uint8_t *s, const uint8_t *c, int8_t *d, uint64_t total,
    uint64_t plane, uint64_t group)
{
  uint64_t npair = total / (2 * group * plane);
  uint64_t pairs = group / 2;
  const uint8_t *s_last = s + total - plane;
  uint64_t dh = (uint64_t) d;
  uint64_t dl = dh + plane;
  uint64_t dstep = 2 * plane;

  __asm__ volatile(
      "vsetvli t0, %[pl], e8, m4, ta, ma\n\t"
      "3:\n\t"
      "vle8.v v20, (%[c])\n\t" // one code byte plane per TWO groups
      "add %[c], %[c], %[pl]\n\t"
      "vand.vx v8, v20, %[kf0]\n\t" // group A: c_hi * 16
      "vsll.vi v24, v20, 4\n\t" // group B: c_lo * 16
      "mv t3, %[two]\n\t"
      "2:\n\t"
      "mv t2, %[np]\n\t" AX_RI4_LOAD("v0", "10") "1:\n\t" AX_RI4_LOAD("v4", "11")
          AX_RI4_CHUNK("v0", "v12", "v16", "v8") AX_RI4_LOAD("v0", "12")
              AX_RI4_CHUNK("v4", "v12", "v16", "v8") "addi t2, t2, -1\n\t"
                                                     "bnez t2, 1b\n\t"
                                                     "sub %[s], %[s], %[pl]\n\t"
                                                     "bgeu %[slast], %[s], 13f\n\t"
                                                     "mv %[s], %[slast]\n\t"
                                                     "13:\n\t"
                                                     "vmv4r.v v8, v24\n\t" // second pass uses the low-nibble codes
                                                     "addi t3, t3, -1\n\t"
                                                     "bnez t3, 2b\n\t"
                                                     "addi %[np2], %[np2], -1\n\t"
                                                     "bnez %[np2], 3b\n\t"
      : [s] "+r"(s), [c] "+r"(c), [dh] "+r"(dh), [dl] "+r"(dl), [np2] "+r"(npair)
      : [pl] "r"(plane), [ds] "r"(dstep), [slast] "r"(s_last), [np] "r"(pairs),
      [kf0] "r"((uint64_t) 0xF0), [two] "r"((uint64_t) 2)
      : "t0", "t2", "t3", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6",
      "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17",
      "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27");
}

static int
rvv_rot_int4_unpack(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t src, code, dst;
  ctx->api->get_dltensor_arg(ctx, 0, &src);
  ctx->api->get_dltensor_arg(ctx, 1, &code);
  ctx->api->get_dltensor_arg(ctx, 2, &dst);
  uint64_t plane = ctx->api->get_uint64_arg(ctx, 3);
  uint64_t group = ctx->api->get_uint64_arg(ctx, 4);

  uint64_t total = 1;
  for (int32_t a = 0; a < src.ndim; a++)
    total *= (uint64_t) src.shape[a];
  if (total == 0)
    return 0;

  size_t vl;
  __asm__ volatile("vsetvli %0, %1, e8, m4, ta, ma" : "=r"(vl) : "r"(plane));
  if (vl == plane && group >= 2 && (group & 1) == 0 && total % (2 * group * plane) == 0) {
    ax_ri4_pipe((const uint8_t *) src.data, (const uint8_t *) code.data,
        (int8_t *) dst.data, total, plane, group);
    return 0;
  }
  // generic: expand the two code nibbles per byte, then the same map
  uint64_t nchunk = total / plane;
  const uint8_t *sp = (const uint8_t *) src.data;
  const uint8_t *cp = (const uint8_t *) code.data;
  int8_t *dp = (int8_t *) dst.data;
  for (uint64_t chunk = 0; chunk < nchunk; chunk++) {
    uint64_t g = chunk / group;
    const uint8_t *cb = cp + (g / 2) * plane;
    uint64_t base = chunk * plane;
    for (uint64_t i = 0; i < plane;) {
      size_t vv = __riscv_vsetvl_e8m4(plane - i);
      vuint8m4_t cc = __riscv_vle8_v_u8m4(cb + i, vv);
      vuint8m4_t sc = (g & 1) ? __riscv_vsll_vx_u8m4(cc, 4, vv) :
                                __riscv_vand_vx_u8m4(cc, 0xF0, vv);
      vuint8m4_t v = __riscv_vle8_v_u8m4(sp + base + i, vv);
      __riscv_vse8_v_i8m4(dp + 2 * base + i,
          __riscv_vmulhsu_vv_i8m4(
              __riscv_vreinterpret_v_u8m4_i8m4(__riscv_vand_vx_u8m4(v, 0xF0, vv)), sc, vv),
          vv);
      __riscv_vse8_v_i8m4(dp + 2 * base + plane + i,
          __riscv_vmulhsu_vv_i8m4(
              __riscv_vreinterpret_v_u8m4_i8m4(__riscv_vsll_vx_u8m4(v, 4, vv)), sc, vv),
          vv);
      i += vv;
    }
  }
  return 0;
}
