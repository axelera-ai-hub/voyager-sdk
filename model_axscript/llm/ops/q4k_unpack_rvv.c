//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// GGUF Q4_K weight unpack with the per-sub-block scale folded in (llm.q4k_unpack_rvv).
//
//     src     packed nibbles, uint8, two weights per byte (high nibble first)
//     sc      one 6-bit sub-block scale per LANE, shared by a group of chunks
//     dst     int16, sc * q per weight -- q is unsigned 0..15, sc is 0..63, so 0..945
//     plane   plane size in bytes (also the scale vector length)
//     group   chunks sharing one scale vector (32 / 2 = 16 for Q4_K's 32-weight blocks)
//
// LAYOUT (N-major / "transposed"): a lane is an OUTPUT CHANNEL and successive chunks
// walk positions within one sub-block, so all `group` chunks of a group share a single
// scale vector. That is what keeps the scale stream at its native density: one byte per
// (channel, sub-block) = 0.25 bits per weight, against 4 bits per weight for a layout
// that replicates a scale per packed byte. Total DDR is 4.25 bpw, i.e. Q4_K's native
// 4.5. Hoisting the scale load out of the inner loop also makes the kernel FASTER than
// the replicated form (measured 58.0 vs 63.5 ns/KiB unpipelined) and frees the four
// registers that used to double-buffer scales.
//
// Output: for consecutive chunk k, dst[k*2P .. k*2P+P) holds the high-nibble products
// and dst[k*2P+P .. k*2P+2P) the low-nibble ones, P = plane, indexed in int16 elements.
//
// There is deliberately no -8 re-centre and no dcache_invalidate_buffer here:
//   * Q4_K quants are unsigned; the zero offset is carried by the per-sub-block min,
//     resolved on the activation side, not by this kernel.
//   * Every operand access is a vector access, and Raptor's VLSU reaches the L1
//     scratchpad directly, bypassing the scalar core's data cache (CVA6V architecture
//     doc, "LSPM and D$ Access"). The stale-line hazard that forces
//     dcache_invalidate_buffer in deltanet_step_rvv applies to SCALAR reads of
//     DMA-delivered data; this kernel performs none. Add one if that ever changes.
//
// The fast path is software-pipelined inline asm with explicit registers. Raptor is
// in-order with no register renaming, so the compiler's register reuse serialises the
// VLSU and VALU on false WAR/WAW hazards; explicit double-buffering fixes that (a
// dependency-free 50/50 load/ALU mix runs 1.75x faster than either pure stream).
//     v0-3 / v4-7   packed data, double-buffered across chunks
//     v8-11         scale vector, loaded once per group
//     v16-23        high product (nibble temp v20-23: highest part of the widening
//     v24-31        low product  (nibble temp v28-31   destination group -- legal)
// The load pointer is clamped to the last valid chunk, so the one-chunk lookahead never
// reads past the buffer and no epilogue peel is needed.

static inline void
ax_q4k_unpack_pipe(const uint8_t *s, const uint8_t *c, uint16_t *d,
    uint64_t total, uint64_t plane, uint64_t group)
{
  uint64_t ngroups = total / (group * plane);
  uint64_t pairs = group / 2;
  const uint8_t *s_last = s + total - plane;
  uint64_t dh = (uint64_t) d;
  uint64_t dl = dh + 2 * plane;
  uint64_t dstep = 4 * plane;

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
      "vsrl.vi v20, v0, 4\n\t"
      "vwmulu.vv v16, v20, v8\n\t"
      "vse16.v v16, (%[dh])\n\t"
      "add %[dh], %[dh], %[ds]\n\t"
      "vand.vi v28, v0, 15\n\t"
      "vwmulu.vv v24, v28, v8\n\t"
      "vse16.v v24, (%[dl])\n\t"
      "add %[dl], %[dl], %[ds]\n\t"
      "vle8.v v0, (%[s])\n\t"
      "add %[s], %[s], %[pl]\n\t"
      "bgeu %[slast], %[s], 12f\n\t"
      "mv %[s], %[slast]\n\t"
      "12:\n\t"
      "vsrl.vi v20, v4, 4\n\t"
      "vwmulu.vv v16, v20, v8\n\t"
      "vse16.v v16, (%[dh])\n\t"
      "add %[dh], %[dh], %[ds]\n\t"
      "vand.vi v28, v4, 15\n\t"
      "vwmulu.vv v24, v28, v8\n\t"
      "vse16.v v24, (%[dl])\n\t"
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
      : [pl] "r"(plane), [ds] "r"(dstep), [slast] "r"(s_last), [np] "r"(pairs)
      : "t0", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
      "v8", "v9", "v10", "v11", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
      "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

// Correct for any total, plane and group, including hardware whose e8m4 VLMAX is below
// the requested plane (each plane is then tiled in VLMAX pieces). ~10% slower than the
// pipelined path; that path takes over whenever its preconditions hold.
static void
ax_q4k_unpack_generic(const uint8_t *s, const uint8_t *c, uint16_t *d,
    uint64_t total, uint64_t plane, uint64_t group)
{
  uint64_t chunk = 0;
  for (uint64_t off = 0; off < total; off += plane, chunk++) {
    uint64_t n = (total - off) < plane ? (total - off) : plane;
    const uint8_t *csc = c + (chunk / group) * plane;
    uint16_t *dh = d + 2 * off;
    uint16_t *dl = dh + n;
    for (uint64_t i = 0; i < n;) {
      size_t vl = __riscv_vsetvl_e8m4(n - i);
      vuint8m4_t p = __riscv_vle8_v_u8m4(s + off + i, vl);
      vuint8m4_t sc = __riscv_vle8_v_u8m4(csc + i, vl);
      __riscv_vse16_v_u16m8((uint16_t *) dh + i,
          __riscv_vwmulu_vv_u16m8(__riscv_vsrl_vx_u8m4(p, 4, vl), sc, vl), vl);
      __riscv_vse16_v_u16m8((uint16_t *) dl + i,
          __riscv_vwmulu_vv_u16m8(__riscv_vand_vx_u8m4(p, 0x0F, vl), sc, vl), vl);
      i += vl;
    }
  }
}

static int
rvv_q4k_unpack(cfunc_ctx_t *ctx)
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
    ax_q4k_unpack_pipe((const uint8_t *) src.data, (const uint8_t *) sc.data,
        (uint16_t *) dst.data, total, plane, group);
  } else {
    ax_q4k_unpack_generic((const uint8_t *) src.data, (const uint8_t *) sc.data,
        (uint16_t *) dst.data, total, plane, group);
  }
  return 0;
}
