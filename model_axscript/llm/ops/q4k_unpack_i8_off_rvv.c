//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// GGUF Q4_K weight unpack to a SYMMETRIC int8 tensor (llm.q4k_unpack_i8_off_rvv).
//
//     src     packed nibbles, uint8, two weights per byte (high nibble first)
//     scf     per-lane u8 fixed-point scale, one vector per group
//     off     per-lane s8 offset, one vector per group -- the folded Q4_K min
//     dst     int8, floor(q * scf / 16) - off, spans -127..127
//     plane   plane size in bytes (also the scale and offset vector length)
//     group   chunks sharing one scale/offset vector (16 for Q4_K's 32-weight sub-blocks)
//
// PREFER q4k_unpack_i8_rvv UNLESS YOU MUST DELETE THE ACTIVATION-SIDE CORRECTION: that
// one is 1.47x faster (29.7 vs 43.6 ns/KiB) and more accurate (0.70% vs 1.24% against the
// exact dequant), because it centres for free via a host XOR while this op pays a
// per-lane subtract. See the cost-model note in that file.
//
// Same N-major layout and host packing contract as q4k_unpack_rvv. The difference from
// q4k_unpack_i8_rvv is the subtract: Q4_K is an ASYMMETRIC format, w = d*sc[j]*q -
// dmin*m[j], and that variant leaves the -dmin*m[j] term to an activation-side
// correction. Here it is folded into the weight, so the output is a plain symmetric int8
// tensor and the whole dequant is one per-super-block scale D.
//
// WHY THAT IS ALSO MORE ACCURATE, which is not the obvious direction: without the
// offset the output can only be non-negative (0..126), so the sign bit is dead and each
// 32-weight sub-block gets a measured mean of 97 int8 levels. Re-centring by the offset
// uses both halves and gets 163. The extra resolution more than pays for covering an
// off-centre interval with a symmetric range. Measured on real unsloth Q4_K
// (Qwen3.5-9B, three ffn tensors, 5.1M weights): 1.24% relative weight error against the
// exact dequant where the uncentred variant gives 1.40%, i.e. 7.48% vs 7.51% against the
// fp32 original, on a format whose own error is 7.37%.
//
// SCALE AND OFFSET ENCODING (host side; see derive_scales_offset). Per super-block, with
// D the signed per-super-block scale that replaces the fp16 d:
//     scf[lane, sub-block] = round(16 * d * sc[j] / D)          u8, <= 255
//     off[lane, sub-block] = round(dmin * m[j] / D - 0.5)       s8
// The -0.5 is the `vmulhu` truncation bias, folded in here so it costs nothing at
// runtime. The host must pick |D| large enough that floor(q*scf/16) - off stays inside
// -127..127 for every q: the subtract WRAPS rather than saturates, so an out-of-range
// encoding corrupts by 256 rather than clipping. derive_scales_offset enforces it.
//
// THE SUBTRACT IS `vnmsac.vx th, 1, off` (th -= 1*off), NOT `vsub.vv`. Measured, same
// operands, same dependency chain, same registers: vsub.vv 137 cycles per chunk,
// vnmsac.vx 105. On Raptor a two-vector-source op on the plain ALU costs about double a
// single-source one (~33 vs ~16 cycles per m4 op), while the multiplier reads two or
// three vector sources for the price of one -- vmulhu.vv costs the same as vand.vx.
// Dependency stalls, register banks and cross-chunk skew were all tested and moved
// nothing; only the functional unit matters. So: 6 vector ops per chunk against the
// centred variant's 4, each ~16 cycles (128 B/cycle of VRF write), 105 vs 71 cycles.
// DDR is 4 bits of nibbles + 0.25 of scales + 0.25 of offsets = 4.5 bpw, exactly Q4_K's
// native size -- and the same total as the uncentred variant, whose min table has to
// reach the correction path over the same bus.
//
// No dcache_invalidate_buffer: every access is a vector access and Raptor's VLSU reaches
// the L1 scratchpad directly, bypassing the scalar data cache.

// `one` is opaque so the compiler cannot fold vnmsac.vx(1) back into the slow vsub.vv.
#define AX_Q4K8O_CHUNK(v, scf, off, one, dh, dl, vl)                                        \
  do {                                                                                      \
    __riscv_vse8_v_u8m4(dh,                                                                 \
        __riscv_vnmsac_vx_u8m4(                                                             \
            __riscv_vmulhu_vv_u8m4(__riscv_vand_vx_u8m4(v, 0xF0, vl), scf, vl),             \
            one, off, vl),                                                                  \
        vl);                                                                                \
    __riscv_vse8_v_u8m4(dl,                                                                 \
        __riscv_vnmsac_vx_u8m4(                                                             \
            __riscv_vmulhu_vv_u8m4(__riscv_vsll_vx_u8m4(v, 4, vl), scf, vl), one, off, vl), \
        vl);                                                                                \
  } while (0)

// Software-pipelined fast path, explicit registers -- Raptor is in-order with no
// register renaming, so compiler register reuse serialises the VLSU and VALU on false
// WAR/WAW hazards.
//     v0-3 / v4-7    packed data, double-buffered across chunks
//     v8-11          scale vector, loaded once per group
//     v20-23         offset vector, loaded once per group
//     v12-15, v16-19 the two planes of one chunk; v24-27, v28-31 of the next
// The two planes are interleaved op by op so no vector op waits on the one before it.
// The load pointer is clamped to the last valid chunk, so the one-chunk lookahead never
// reads past the buffer and no epilogue peel is needed.
#define AX_Q4K8O_ASM_CHUNK(src, th, tl) \
  "vand.vx " th ", " src ", %[kf0]\n\t" \
  "vsll.vi " tl ", " src ", 4\n\t"      \
  "vmulhu.vv " th ", " th ", v8\n\t"    \
  "vmulhu.vv " tl ", " tl ", v8\n\t"    \
  "vnmsac.vx " th ", %[one], v20\n\t"   \
  "vnmsac.vx " tl ", %[one], v20\n\t"   \
  "vse8.v " th ", (%[dh])\n\t"          \
  "vse8.v " tl ", (%[dl])\n\t"          \
  "add %[dh], %[dh], %[ds]\n\t"         \
  "add %[dl], %[dl], %[ds]\n\t"

static inline void
ax_q4k8o_unpack_pipe(const uint8_t *s, const uint8_t *c, const uint8_t *o,
    uint8_t *d, uint64_t total, uint64_t plane, uint64_t group)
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
      "vle8.v v8, (%[c])\n\t"
      "add %[c], %[c], %[pl]\n\t"
      "vle8.v v20, (%[o])\n\t"
      "add %[o], %[o], %[pl]\n\t"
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
      "11:\n\t" AX_Q4K8O_ASM_CHUNK("v0", "v12",
          "v16") "vle8.v v0, (%[s])\n\t"
                 "add %[s], %[s], %[pl]\n\t"
                 "bgeu %[slast], %[s], 12f\n\t"
                 "mv %[s], %[slast]\n\t"
                 "12:\n\t" AX_Q4K8O_ASM_CHUNK("v4", "v24",
                     "v28") "addi t2, t2, -1\n\t"
                            "bnez t2, 1b\n\t"
                            // the group's trailing lookahead loaded the next group's first chunk; rewind
                            "sub %[s], %[s], %[pl]\n\t"
                            "bgeu %[slast], %[s], 13f\n\t"
                            "mv %[s], %[slast]\n\t"
                            "13:\n\t"
                            "addi %[ng], %[ng], -1\n\t"
                            "bnez %[ng], 2b\n\t"
      : [s] "+r"(s), [c] "+r"(c), [o] "+r"(o), [dh] "+r"(dh), [dl] "+r"(dl), [ng] "+r"(ngroups)
      : [pl] "r"(plane), [ds] "r"(dstep), [slast] "r"(s_last), [np] "r"(pairs),
      [kf0] "r"((uint64_t) 0xF0), [one] "r"((uint64_t) 1)
      : "t0", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
      "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
      "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

// Correct for any total, plane and group, including hardware whose e8m4 VLMAX is below
// the requested plane. ~10% slower; the pipelined path takes over when it can.
static void
ax_q4k8o_unpack_generic(const uint8_t *s, const uint8_t *c, const uint8_t *o,
    uint8_t *d, uint64_t total, uint64_t plane, uint64_t group)
{
  uint64_t nchunk = total / plane;
  uint8_t one = 1;
  __asm__("" : "+r"(one));
  for (uint64_t chunk = 0; chunk < nchunk; chunk++) {
    const uint8_t *cb = c + (chunk / group) * plane;
    const uint8_t *ob = o + (chunk / group) * plane;
    uint64_t base = chunk * plane;
    for (uint64_t i = 0; i < plane;) {
      size_t vl = __riscv_vsetvl_e8m4(plane - i);
      vuint8m4_t v = __riscv_vle8_v_u8m4(s + base + i, vl);
      vuint8m4_t scf = __riscv_vle8_v_u8m4(cb + i, vl);
      vuint8m4_t off = __riscv_vle8_v_u8m4(ob + i, vl);
      AX_Q4K8O_CHUNK(v, scf, off, one, d + 2 * base + i, d + 2 * base + plane + i, vl);
      i += vl;
    }
  }
}

static int
rvv_q4k_unpack_i8_off(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t src, sc, off, dst;
  ctx->api->get_dltensor_arg(ctx, 0, &src);
  ctx->api->get_dltensor_arg(ctx, 1, &sc);
  ctx->api->get_dltensor_arg(ctx, 2, &off);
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
  if (vl == plane && group >= 2 && (group & 1) == 0 && total % (group * plane) == 0) {
    ax_q4k8o_unpack_pipe((const uint8_t *) src.data, (const uint8_t *) sc.data,
        (const uint8_t *) off.data, (uint8_t *) dst.data, total, plane, group);
  } else {
    ax_q4k8o_unpack_generic((const uint8_t *) src.data, (const uint8_t *) sc.data,
        (const uint8_t *) off.data, (uint8_t *) dst.data, total, plane, group);
  }
  return 0;
}
