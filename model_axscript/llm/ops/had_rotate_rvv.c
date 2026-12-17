//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Blockwise orthonormal Hadamard rotation, fp32 on the AI core's RVV unit.
//
//     x      (rows, k) f32  -- k a multiple of block
//     y      (rows, k) f32  -- H_block x / sqrt(block), per block
//     block  UINT64         -- power of two, at most the 1024-lane vector
//
// The fast Walsh-Hadamard butterfly: log2(block) stages, each pairing lane i with lane
// i^d. A stage is lane-periodic with period 2d, so with d < block every partner stays
// inside its own block whatever the vector length -- which is what lets one 1024-lane
// vector carry eight 128-element blocks and rotate them all at once.
//
// A block of 128 -- the one the models use -- runs the first seven stages of the
// hand-scheduled butterfly in _had_quant_common.c (2.6x the intrinsics), staging each
// partner fetch in the output chunk itself (stage 1 reads x): a masked lane i reads i - d,
// never outside the chunk. Its m4 chains always span a whole 1024-float chunk, so a
// ragged tail, like any other power of two, takes the generic intrinsics.

// The rotation is IN PLACE, so the store to each line hits a line the load just pulled in
// and leaves it dirty rather than reaching memory: 1 row (16 KiB) and 2 rows (32 KiB) came
// out 70% and 50% wrong, while 128 rows (2 MiB) were exact because the loop's own reads
// evict as it walks. ax_dcache_publish is the fix; see _rvv_prelude.c.

static inline void
ax_had128_f32(const float *x, float *y, uint64_t n)
{
  float one = 1.0f, norm = 1.0f / ax_sqrtf(128.0f);
  __asm__ volatile(AX_AHQ8_MASKS
                   "1:\n\t"
                   "vsetvli t0, x0, e32, m8, ta, mu\n\t"
                   "vle32.v v8, (%[x])\n\t" AX_AHQ8_STAGES(
                       "%[x]") "vfmul.vf v16, v16, %[norm]\n\t"
                               "vse32.v v16, (%[scr])\n\t" AX_AHQ8_FIX(12, 20,
                                   "t1", 64) "vfmul.vf v20, v20, %[norm]\n\t"
                                             "vse32.v v20, (t1)\n\t"
                                             "li t0, 4096\n\t"
                                             "add %[x], %[x], t0\n\t"
                                             "add %[scr], %[scr], t0\n\t"
                                             "addi %[n], %[n], -1024\n\t"
                                             "bnez %[n], 1b\n\t"
                   : [x] "+r"(x), [scr] "+r"(y), [n] "+r"(n)
                   : [one] "f"(one), [norm] "f"(norm), [vlb] "r"(512ul)
                   : AX_AHQ8_CLOBBER, "vl", "vtype");
}

static int
rvv_had_rotate(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t x, y;
  ctx->api->get_dltensor_arg(ctx, 0, &x);
  ctx->api->get_dltensor_arg(ctx, 1, &y);
  uint64_t block = ctx->api->get_uint64_arg(ctx, 2);

  uint64_t rows = (uint64_t) x.shape[0];
  uint64_t k = (uint64_t) x.shape[1];
  uint64_t n = rows * k;
  const float *xd = (const float *) x.data;
  float *yd = (float *) y.data;
  if (block < 2 || (block & (block - 1)) || k % block)
    return 1;
  if (block > (uint64_t) __riscv_vsetvlmax_e32m8())
    return 1;

  uint64_t whole = block == 128 ? n & ~(uint64_t) 1023 : 0;
  if (whole)
    ax_had128_f32(xd, yd, whole);
  ax_had_rotate_f32(xd + whole, yd + whole, n - whole, block);
  ax_dcache_publish();
  return 0;
}
