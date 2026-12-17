//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// GGUF Q4_K weight unpack to a CENTRED int8 tensor (llm.q4k_unpack_i8_rvv).
//
//     src     packed nibbles PRE-XORED WITH 0x88 by the host (see below), two per byte
//     scf     per-lane u8 fixed-point scale, one vector per group
//     dst     int8, floor((q-8) * scf / 16), spans -127..111
//     plane   plane size in bytes (also the scale vector length)
//     group   chunks sharing one scale vector (16 for Q4_K's 32-weight sub-blocks)
//
// Same N-major layout and host packing contract as q4k_unpack_rvv, which is where the
// reasoning for that layout lives. This variant feeds the NATIVE int8 IMC, so it needs
// no int16 MVM support, and it is the faster of the two: 29.7 against 47.3 ns per KiB of
// packed input, because it moves half the output bytes for less VRF write traffic.
//
// THE FREE CENTRING. A nibble q is unsigned 0..15, so an uncentred unpack emits 0..126
// and never uses the sign bit -- half the int8 range is dead, and a 32-weight sub-block
// gets a measured mean of 97 of the 254 available levels. Centring recovers it, and it
// costs NOTHING here because the host XORs each packed nibble with 8 before shipping
// (i.e. it ships `p ^ 0x88`). Then, in two's complement,
//     (p ^ 0x88) & 0xF0  ==  (hi - 8) * 16        as int8
//     (p ^ 0x88) << 4    ==  (lo - 8) * 16        as int8
// so the two existing extract instructions produce the centred quant directly, and the
// only device change is `vmulhu` -> `vmulhsu` (signed x unsigned high multiply). Same
// instruction count, same operand count, same speed -- roughly twice the resolution.
//
// SCALE ENCODING (host side; see derive_scales). With M = max of a super-block's 8
// six-bit sub-block scales:
//     scf[lane, sub-block] = round(sc * 254 / M)      u8, <= 254
//     D                    = d * 16 * M / 254         replaces the fp16 super-block d
// 254 is the largest multiplier keeping the output inside int8: the q=0 end is
// -8*254/16 = -127. The reconstruction is D*(W + 0.5) + (8*d*sc[j] - dmin*m[j]), whose
// second term is the same per-(channel, sub-block) activation-side correction the
// uncentred encoding already needed for the Q4_K min -- centring changes its
// coefficient, not its shape or cost.
//
// INSTRUCTION MIX. `vmulhsu` is the signed-by-unsigned high-half multiply, (a*b)>>8 at
// native width, so it takes a = (q-8)*16 directly and yields (q-8)*scf/16: multiply and
// narrowing shift in ONE m4 instruction, no m8 intermediate, no pre-shift on either
// plane. Four VALU ops per chunk, 8192 VRF write bytes per 2048-byte chunk.
//
// WHAT THE COST MODEL ACTUALLY IS, measured while folding the Q4_K min into
// q4k_unpack_i8_off_rvv: a vector op costs ~16 cycles per m4 (128 B/cycle of VRF write)
// whatever its operand count -- EXCEPT a two-vector-source op on the plain ALU
// (vsub.vv, vadd.vv, ...), which costs about double. The multiplier is exempt:
// vmulhu.vv, vnmsac.vx and friends read two or three vector sources for the price of
// one. So the four ops here are 4 x 16 = 64 cycles plus ~7 of overhead, and a per-lane
// subtract belongs on the multiplier (vnmsac.vx th, 1, off), never on vsub.vv. LMUL
// changes nothing, because bytes written are what is being counted.
//
// `vmulhsu` truncates toward -inf, so the weights carry a systematic -0.5 LSB bias. It
// is a per-(channel, sub-block) constant times an activation sub-block sum -- exactly
// the shape of the correction already in the design -- so the host folds +0.5 LSB into
// that coefficient and only the unchanged rounding variance is left.
//
// No dcache_invalidate_buffer: every access is a vector access and Raptor's VLSU reaches
// the L1 scratchpad directly, bypassing the scalar data cache.

#define AX_MULHSU(a, b, vl) \
  __riscv_vmulhsu_vv_i8m4(__riscv_vreinterpret_v_u8m4_i8m4(a), b, vl)

#define AX_Q4K8_CHUNK(v, scf, dh, dl, vl)                                               \
  do {                                                                                  \
    __riscv_vse8_v_i8m4(dh, AX_MULHSU(__riscv_vand_vx_u8m4(v, 0xF0, vl), scf, vl), vl); \
    __riscv_vse8_v_i8m4(dl, AX_MULHSU(__riscv_vsll_vx_u8m4(v, 4, vl), scf, vl), vl);    \
  } while (0)

// The fast path is software-pipelined inline asm with explicit registers. Raptor is
// in-order with no register renaming, so the compiler's register reuse serialises the
// VLSU and VALU on false WAR/WAW hazards; explicit double-buffering fixes that.
//     v0-3 / v4-7   packed data, double-buffered across chunks
//     v8-11         scale vector, loaded once per group
//     v12-15        high-nibble result
//     v16-19        low-nibble result
// The load pointer is clamped to the last valid chunk, so the one-chunk lookahead never
// reads past the buffer and no epilogue peel is needed.
static inline void
ax_q4k8_unpack_pipe(const uint8_t *s, const uint8_t *c, int8_t *d,
    uint64_t total, uint64_t plane, uint64_t group)
{
  uint64_t ngroups = total / (group * plane);
  uint64_t pairs = group / 2;
  const uint8_t *s_last = s + total - plane;
  uint64_t dh = (uint64_t) d;
  uint64_t dl = dh + plane;
  uint64_t dstep = 2 * plane;

  __asm__ volatile(
      "vsetvli t0, %[pl], e8, m4, ta, ma\n\t"
      "2:\n\t"
      "vle8.v v8, (%[c])\n\t" // one scale vector for the whole group
      "add %[c], %[c], %[pl]\n\t"
      "mv t2, %[np]\n\t"
      "vle8.v v0, (%[s])\n\t"
      "add %[s], %[s], %[pl]\n\t"
      "bgeu %[slast], %[s], 10f\n\t"
      "mv %[s], %[slast]\n\t"
      "10:\n\t"
      "1:\n\t"
      "vle8.v v4, (%[s])\n\t"
      "add %[s], %[s], %[pl]\n\t"
      "bgeu %[slast], %[s], 11f\n\t"
      "mv %[s], %[slast]\n\t"
      "11:\n\t"
      "vand.vx v12, v0, %[kf0]\n\t"
      "vmulhsu.vv v12, v12, v8\n\t"
      "vse8.v v12, (%[dh])\n\t"
      "vsll.vi v16, v0, 4\n\t"
      "vmulhsu.vv v16, v16, v8\n\t"
      "vse8.v v16, (%[dl])\n\t"
      "add %[dh], %[dh], %[ds]\n\t"
      "add %[dl], %[dl], %[ds]\n\t"
      "vle8.v v0, (%[s])\n\t"
      "add %[s], %[s], %[pl]\n\t"
      "bgeu %[slast], %[s], 12f\n\t"
      "mv %[s], %[slast]\n\t"
      "12:\n\t"
      "vand.vx v12, v4, %[kf0]\n\t"
      "vmulhsu.vv v12, v12, v8\n\t"
      "vse8.v v12, (%[dh])\n\t"
      "vsll.vi v16, v4, 4\n\t"
      "vmulhsu.vv v16, v16, v8\n\t"
      "vse8.v v16, (%[dl])\n\t"
      "add %[dh], %[dh], %[ds]\n\t"
      "add %[dl], %[dl], %[ds]\n\t"
      "addi t2, t2, -1\n\t"
      "bnez t2, 1b\n\t"
      // the group's trailing lookahead loaded the next group's first chunk; rewind
      "sub %[s], %[s], %[pl]\n\t"
      "bgeu %[slast], %[s], 13f\n\t"
      "mv %[s], %[slast]\n\t"
      "13:\n\t"
      "addi %[ng], %[ng], -1\n\t"
      "bnez %[ng], 2b\n\t"
      : [s] "+r"(s), [c] "+r"(c), [dh] "+r"(dh), [dl] "+r"(dl), [ng] "+r"(ngroups)
      : [pl] "r"(plane), [ds] "r"(dstep), [slast] "r"(s_last), [np] "r"(pairs), [kf0] "r"((uint64_t) 0xF0)
      : "t0", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
      "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19");
}

// Correct for any total, plane and group, including hardware whose e8m4 VLMAX is below
// the requested plane (each plane is then tiled in VLMAX pieces). ~10% slower than the
// pipelined path; that path takes over whenever its preconditions hold.
static void
ax_q4k8_unpack_generic(const uint8_t *s, const uint8_t *c, int8_t *d,
    uint64_t total, uint64_t plane, uint64_t group)
{
  uint64_t nchunk = total / plane;
  for (uint64_t chunk = 0; chunk < nchunk; chunk++) {
    const uint8_t *csc = c + (chunk / group) * plane;
    uint64_t off = chunk * plane;
    for (uint64_t i = 0; i < plane;) {
      size_t vl = __riscv_vsetvl_e8m4(plane - i);
      vuint8m4_t v = __riscv_vle8_v_u8m4(s + off + i, vl);
      vuint8m4_t scf = __riscv_vle8_v_u8m4(csc + i, vl);
      AX_Q4K8_CHUNK(v, scf, d + 2 * off + i, d + 2 * off + plane + i, vl);
      i += vl;
    }
  }
}

static int
rvv_q4k_unpack_i8(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t src, sc, dst;
  ctx->api->get_dltensor_arg(ctx, 0, &src);
  ctx->api->get_dltensor_arg(ctx, 1, &sc);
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
  if (vl == plane && group >= 2 && (group & 1) == 0 && total % (group * plane) == 0) {
    ax_q4k8_unpack_pipe((const uint8_t *) src.data, (const uint8_t *) sc.data,
        (int8_t *) dst.data, total, plane, group);
  } else {
    ax_q4k8_unpack_generic((const uint8_t *) src.data,
        (const uint8_t *) sc.data, (int8_t *) dst.data, total, plane, group);
  }
  return 0;
}
