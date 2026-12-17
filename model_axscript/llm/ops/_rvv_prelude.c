//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Shared fp32 RVV math helpers for the Europa DeltaNet kernels.
//
// The Europa AI core is built with -nostdlib against libkernsup_aicore, which
// exports memcpy and nothing else from libm: there is no expf/logf/sqrtf to
// call and RVV has no transcendental instruction. Every nonlinearity the gated
// DeltaNet needs is therefore open-coded here, once, in fp32.
//
// Every kernel's source is pasted into ONE translation unit per model, so this
// file is include-guarded (two ops both prepending it would otherwise redefine
// every symbol under -Werror) and every symbol is static and ax_-prefixed.
//
// Accuracy target is fp32 rounding (~1.2e-7 relative). Polynomial degrees are
// chosen so truncation sits below that, leaving rounding dominant.

#ifndef AX_RVV_PRELUDE
#define AX_RVV_PRELUDE

#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

// The cfunc ABI has no float argument type, so scalar floats arrive as fp32 bit
// patterns in a UINT64. Punning through a union avoids <string.h>/memcpy, which
// a freestanding -nostdlib target does not provide.
static inline float
ax_bits_to_f32(uint32_t bits)
{
  union {
    uint32_t u;
    float f;
  } pun;
  pun.u = bits;
  return pun.f;
}

// exp(x), fp32, as 2^(x log2e) = 2^n 2^f with |f| <= 1/2: 2^f by a degree-6 minimax
// polynomial (relative error 3e-9) and 2^n by injecting n into the biased exponent.
// Adding MAGIC rounds x log2e to n and leaves n+127 in the low mantissa bits, so one
// shift builds 2^n with no convert pair. f comes from x in one FMA plus log2e's low
// part, not from the rounded product x log2e, which is off by up to 2^-18 at |x| = 87.
// x is clamped to +-126/log2e so that n+127 stays inside [1, 253] -- at n = -127 the
// injected exponent field would be 0, which encodes a denormal, not 2^-127.
static inline vfloat32m8_t
ax_vexp_f32m8(vfloat32m8_t x, size_t vl)
{
  const float LOG2E = 1.44269504088896340736f;
  const float LOG2E_LO = 1.92596299e-8f; // log2(e) - LOG2E
  const float MAGIC = 12583039.0f; // 1.5 * 2^23 + 127
  const float XMAX = 126.0f / LOG2E;

  x = __riscv_vfmin_vf_f32m8(__riscv_vfmax_vf_f32m8(x, -XMAX, vl), XMAX, vl);

  vfloat32m8_t s
      = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(x, LOG2E, vl), MAGIC, vl);
  vfloat32m8_t f
      = __riscv_vfmsac_vf_f32m8(__riscv_vfsub_vf_f32m8(s, MAGIC, vl), LOG2E, x, vl);
  f = __riscv_vfmacc_vf_f32m8(f, LOG2E_LO, x, vl);

  vfloat32m8_t p = __riscv_vfadd_vf_f32m8(
      __riscv_vfmul_vf_f32m8(f, 1.53264729e-4f, vl), 1.33908063e-3f, vl);
  p = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vv_f32m8(p, f, vl), 9.61850584e-3f, vl);
  p = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vv_f32m8(p, f, vl), 5.55035993e-2f, vl);
  p = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vv_f32m8(p, f, vl), 0.240226477f, vl);
  p = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vv_f32m8(p, f, vl), 0.693147182f, vl);

  // 2^n (1 + f p) as 2^n + (2^n p) f, which rounds once: 2^n p is exact for n > -126.
  vfloat32m8_t pow2n = __riscv_vreinterpret_v_i32m8_f32m8(
      __riscv_vsll_vx_i32m8(__riscv_vreinterpret_v_f32m8_i32m8(s), 23, vl));
  return __riscv_vfmacc_vv_f32m8(pow2n, __riscv_vfmul_vv_f32m8(p, pow2n, vl), f, vl);
}

// log(1+u) for u in [0, 1], fp32. Uses 2*atanh(t) with t = u/(u+2), so t is in
// [0, 1/3] and the odd series converges fast; truncation after t^13 is ~1e-8
// relative. Restricting the domain to [0,1] avoids needing a general log (no
// exponent extraction, no argument reduction) -- softplus only ever needs this
// range, because it feeds log1p(exp(-|x|)).
static inline vfloat32m8_t
ax_vlog1p_unit_f32m8(vfloat32m8_t u, size_t vl)
{
  vfloat32m8_t t = __riscv_vfdiv_vv_f32m8(u, __riscv_vfadd_vf_f32m8(u, 2.0f, vl), vl);
  vfloat32m8_t s = __riscv_vfmul_vv_f32m8(t, t, vl);

  vfloat32m8_t p = __riscv_vfmv_v_f_f32m8(1.0f / 13.0f, vl);
  p = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vv_f32m8(p, s, vl), 1.0f / 11.0f, vl);
  p = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vv_f32m8(p, s, vl), 1.0f / 9.0f, vl);
  p = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vv_f32m8(p, s, vl), 1.0f / 7.0f, vl);
  p = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vv_f32m8(p, s, vl), 1.0f / 5.0f, vl);
  p = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vv_f32m8(p, s, vl), 1.0f / 3.0f, vl);
  p = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vv_f32m8(p, s, vl), 1.0f, vl);

  return __riscv_vfmul_vf_f32m8(__riscv_vfmul_vv_f32m8(p, t, vl), 2.0f, vl);
}

// softplus(x) = log(1 + e^x), fp32, via max(x,0) + log1p(exp(-|x|)).
// The identity keeps the exp argument non-positive, so it never overflows and
// the log1p argument always lands in (0, 1] -- the only domain
// ax_vlog1p_unit_f32m8 covers.
static inline vfloat32m8_t
ax_vsoftplus_f32m8(vfloat32m8_t x, size_t vl)
{
  vfloat32m8_t ax = __riscv_vfabs_v_f32m8(x, vl);
  vfloat32m8_t lo
      = ax_vlog1p_unit_f32m8(ax_vexp_f32m8(__riscv_vfneg_v_f32m8(ax, vl), vl), vl);
  return __riscv_vfadd_vv_f32m8(__riscv_vfmax_vf_f32m8(x, 0.0f, vl), lo, vl);
}

// 1/sqrt(x), fp32 scalar. sqrt is an F-extension instruction but there is no libm
// wrapper to call, so reach it through inline asm; vfrsqrt7 is only a 7-bit estimate
// and would need Newton steps to match. Used once per reduction, not per element.
static inline float
ax_rsqrtf(float x)
{
  float root;
  __asm__ volatile("fsqrt.s %0, %1" : "=f"(root) : "f"(x));
  return 1.0f / root;
}

// sqrt(x), fp32 scalar, same reasoning as ax_rsqrtf.
static inline float
ax_sqrtf(float x)
{
  float root;
  __asm__ volatile("fsqrt.s %0, %1" : "=f"(root) : "f"(x));
  return root;
}

// 1/x to fp32 accuracy from the 7-bit estimate e: with h = 1 - x e (|h| < 2^-7),
// 1/x = e/(1-h) = e(1 + h + h^2 + h^3) up to h^4 < 2^-28, added to e as ONE correction so
// only the last FMA rounds: <= 0.52 ULP, against 1.49 for two Newton steps e(2 - x e).
//
// Worth six instructions because division is not an ordinary vector op here: measured
// at vl=1024, vfdiv costs ~2950 cycles against 34 for an FMA. Anything with a divide in an
// elementwise inner loop is dominated by it.
static inline vfloat32m8_t
ax_vrecip_f32m8(vfloat32m8_t x, size_t vl)
{
  vfloat32m8_t e = __riscv_vfrec7_v_f32m8(x, vl);
  vfloat32m8_t h = __riscv_vfnmsub_vv_f32m8(x, e, __riscv_vfmv_v_f_f32m8(1.0f, vl), vl);
  vfloat32m8_t h2 = __riscv_vfmul_vv_f32m8(h, h, vl);
  return __riscv_vfmacc_vv_f32m8(e, e,
      __riscv_vfadd_vv_f32m8(__riscv_vfmacc_vv_f32m8(h2, h2, h, vl), h, vl), vl);
}

// sigmoid(x), fp32. z = exp(-|x|) keeps the exponential bounded by 1, so the result is
// z/(1+z) for x < 0 and 1/(1+z) otherwise.
//
// The numerator is applied as a multiply by z on the x < 0 lanes, not by computing both
// quotients: that costs two divides, and one divide costs 88 FMAs. This leaves a single
// reciprocal, whose argument is in [1,2] and so is perfectly conditioned for
// ax_vrecip. That took the whole sigmoid from 6742 cycles at vl=1024 to ~1200.
static inline vfloat32m8_t
ax_vsigmoid_f32m8(vfloat32m8_t x, size_t vl)
{
  vfloat32m8_t z = ax_vexp_f32m8(__riscv_vfsgnj_vf_f32m8(x, -1.0f, vl), vl);
  vfloat32m8_t r = ax_vrecip_f32m8(__riscv_vfadd_vf_f32m8(z, 1.0f, vl), vl);
  return __riscv_vfmul_vv_f32m8_mu(__riscv_vmflt_vf_f32m8_b4(x, 0.0f, vl), r, r, z, vl);
}


// LMUL=4 twins of the transcendental helpers.
//
// At LMUL=8 the register file holds only FOUR groups (v0, v8, v16, v24), which is fewer
// than the exp -> sigmoid/softplus chains have live values. LLVM therefore spills whole
// 8-register groups to the stack inside the caller's inner loop -- 16 KB of stack traffic
// per 4 KB chunk of real data. m4 has eight groups and the spills disappear: silu_rvv went
// 3811 -> 1046 us and deltanet_gated_rmsnorm 2786 -> 1256 us WITH the dcache enabled, and
// both became insensitive to whether it is enabled at all.
//
// Halving LMUL doubles the instruction count for the same data, so this is not a blanket
// win -- use it where the transcendentals are, keep m8 where a loop does not spill. Check
// with `llvm-objdump -d` and grep the kernel body for vs8r.v / vl8r.v.
static inline vfloat32m4_t
ax_vrecip_f32m4(vfloat32m4_t x, size_t vl)
{
  vfloat32m4_t e = __riscv_vfrec7_v_f32m4(x, vl);
  vfloat32m4_t h = __riscv_vfnmsub_vv_f32m4(x, e, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
  vfloat32m4_t h2 = __riscv_vfmul_vv_f32m4(h, h, vl);
  return __riscv_vfmacc_vv_f32m4(e, e,
      __riscv_vfadd_vv_f32m4(__riscv_vfmacc_vv_f32m4(h2, h2, h, vl), h, vl), vl);
}

static inline vfloat32m4_t
ax_vexp_f32m4(vfloat32m4_t x, size_t vl)
{
  const float LOG2E = 1.44269504088896340736f;
  const float LOG2E_LO = 1.92596299e-8f; // log2(e) - LOG2E
  const float MAGIC = 12583039.0f; // 1.5 * 2^23 + 127
  const float XMAX = 126.0f / LOG2E;

  x = __riscv_vfmin_vf_f32m4(__riscv_vfmax_vf_f32m4(x, -XMAX, vl), XMAX, vl);

  vfloat32m4_t s
      = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(x, LOG2E, vl), MAGIC, vl);
  vfloat32m4_t f
      = __riscv_vfmsac_vf_f32m4(__riscv_vfsub_vf_f32m4(s, MAGIC, vl), LOG2E, x, vl);
  f = __riscv_vfmacc_vf_f32m4(f, LOG2E_LO, x, vl);

  vfloat32m4_t p = __riscv_vfadd_vf_f32m4(
      __riscv_vfmul_vf_f32m4(f, 1.53264729e-4f, vl), 1.33908063e-3f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 9.61850584e-3f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 5.55035993e-2f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 0.240226477f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 0.693147182f, vl);

  // 2^n (1 + f p) as 2^n + (2^n p) f, which rounds once: 2^n p is exact for n > -126.
  vfloat32m4_t pow2n = __riscv_vreinterpret_v_i32m4_f32m4(
      __riscv_vsll_vx_i32m4(__riscv_vreinterpret_v_f32m4_i32m4(s), 23, vl));
  return __riscv_vfmacc_vv_f32m4(pow2n, __riscv_vfmul_vv_f32m4(p, pow2n, vl), f, vl);
}

// log(1+u) for u in [0, 1], fp32. Uses 2*atanh(t) with t = u/(u+2), so t is in
// [0, 1/3] and the odd series converges fast; truncation after t^13 is ~1e-8
// relative. Restricting the domain to [0,1] avoids needing a general log (no
// exponent extraction, no argument reduction) -- softplus only ever needs this
// range, because it feeds log1p(exp(-|x|)).
static inline vfloat32m4_t
ax_vlog1p_unit_f32m4(vfloat32m4_t u, size_t vl)
{
  vfloat32m4_t t = __riscv_vfdiv_vv_f32m4(u, __riscv_vfadd_vf_f32m4(u, 2.0f, vl), vl);
  vfloat32m4_t s = __riscv_vfmul_vv_f32m4(t, t, vl);

  vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.0f / 13.0f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, s, vl), 1.0f / 11.0f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, s, vl), 1.0f / 9.0f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, s, vl), 1.0f / 7.0f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, s, vl), 1.0f / 5.0f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, s, vl), 1.0f / 3.0f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, s, vl), 1.0f, vl);

  return __riscv_vfmul_vf_f32m4(__riscv_vfmul_vv_f32m4(p, t, vl), 2.0f, vl);
}

// softplus(x) = log(1 + e^x), fp32, via max(x,0) + log1p(exp(-|x|)).
// The identity keeps the exp argument non-positive, so it never overflows and
// the log1p argument always lands in (0, 1] -- the only domain
// ax_vlog1p_unit_f32m4 covers.
static inline vfloat32m4_t
ax_vsoftplus_f32m4(vfloat32m4_t x, size_t vl)
{
  vfloat32m4_t ax = __riscv_vfabs_v_f32m4(x, vl);
  vfloat32m4_t lo
      = ax_vlog1p_unit_f32m4(ax_vexp_f32m4(__riscv_vfneg_v_f32m4(ax, vl), vl), vl);
  return __riscv_vfadd_vv_f32m4(__riscv_vfmax_vf_f32m4(x, 0.0f, vl), lo, vl);
}

// sigmoid(x), fp32. z = exp(-|x|) keeps the exponential bounded by 1, so the result is
// z/(1+z) for x < 0 and 1/(1+z) otherwise.
//
// The numerator is applied as a multiply by z on the x < 0 lanes, not by computing both
// quotients: that costs two divides, and one divide costs 88 FMAs. This leaves a single
// reciprocal, whose argument is in [1,2] and so is perfectly conditioned for
// ax_vrecip. That took the whole sigmoid from 6742 cycles at vl=1024 to ~1200.
static inline vfloat32m4_t
ax_vsigmoid_f32m4(vfloat32m4_t x, size_t vl)
{
  vfloat32m4_t z = ax_vexp_f32m4(__riscv_vfsgnj_vf_f32m4(x, -1.0f, vl), vl);
  vfloat32m4_t r = ax_vrecip_f32m4(__riscv_vfadd_vf_f32m4(z, 1.0f, vl), vl);
  return __riscv_vfmul_vv_f32m4_mu(__riscv_vmflt_vf_f32m4_b8(x, 0.0f, vl), r, r, z, vl);
}


// LMUL=1 twins, for the per-head scalar gates: computing one exp/softplus/sigmoid value
// with 8-register groups is what put 21 spills in deltanet_mixer_core.
static inline vfloat32m1_t
ax_vrecip_f32m1(vfloat32m1_t x, size_t vl)
{
  vfloat32m1_t e = __riscv_vfrec7_v_f32m1(x, vl);
  vfloat32m1_t h = __riscv_vfnmsub_vv_f32m1(x, e, __riscv_vfmv_v_f_f32m1(1.0f, vl), vl);
  vfloat32m1_t h2 = __riscv_vfmul_vv_f32m1(h, h, vl);
  return __riscv_vfmacc_vv_f32m1(e, e,
      __riscv_vfadd_vv_f32m1(__riscv_vfmacc_vv_f32m1(h2, h2, h, vl), h, vl), vl);
}

static inline vfloat32m1_t
ax_vexp_f32m1(vfloat32m1_t x, size_t vl)
{
  const float LOG2E = 1.44269504088896340736f;
  const float LOG2E_LO = 1.92596299e-8f; // log2(e) - LOG2E
  const float MAGIC = 12583039.0f; // 1.5 * 2^23 + 127
  const float XMAX = 126.0f / LOG2E;

  x = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(x, -XMAX, vl), XMAX, vl);

  vfloat32m1_t s
      = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(x, LOG2E, vl), MAGIC, vl);
  vfloat32m1_t f
      = __riscv_vfmsac_vf_f32m1(__riscv_vfsub_vf_f32m1(s, MAGIC, vl), LOG2E, x, vl);
  f = __riscv_vfmacc_vf_f32m1(f, LOG2E_LO, x, vl);

  vfloat32m1_t p = __riscv_vfadd_vf_f32m1(
      __riscv_vfmul_vf_f32m1(f, 1.53264729e-4f, vl), 1.33908063e-3f, vl);
  p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, f, vl), 9.61850584e-3f, vl);
  p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, f, vl), 5.55035993e-2f, vl);
  p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, f, vl), 0.240226477f, vl);
  p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, f, vl), 0.693147182f, vl);

  // 2^n (1 + f p) as 2^n + (2^n p) f, which rounds once: 2^n p is exact for n > -126.
  vfloat32m1_t pow2n = __riscv_vreinterpret_v_i32m1_f32m1(
      __riscv_vsll_vx_i32m1(__riscv_vreinterpret_v_f32m1_i32m1(s), 23, vl));
  return __riscv_vfmacc_vv_f32m1(pow2n, __riscv_vfmul_vv_f32m1(p, pow2n, vl), f, vl);
}

// log(1+u) for u in [0, 1], fp32. Uses 2*atanh(t) with t = u/(u+2), so t is in
// [0, 1/3] and the odd series converges fast; truncation after t^13 is ~1e-8
// relative. Restricting the domain to [0,1] avoids needing a general log (no
// exponent extraction, no argument reduction) -- softplus only ever needs this
// range, because it feeds log1p(exp(-|x|)).
static inline vfloat32m1_t
ax_vlog1p_unit_f32m1(vfloat32m1_t u, size_t vl)
{
  vfloat32m1_t t = __riscv_vfdiv_vv_f32m1(u, __riscv_vfadd_vf_f32m1(u, 2.0f, vl), vl);
  vfloat32m1_t s = __riscv_vfmul_vv_f32m1(t, t, vl);

  vfloat32m1_t p = __riscv_vfmv_v_f_f32m1(1.0f / 13.0f, vl);
  p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, s, vl), 1.0f / 11.0f, vl);
  p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, s, vl), 1.0f / 9.0f, vl);
  p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, s, vl), 1.0f / 7.0f, vl);
  p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, s, vl), 1.0f / 5.0f, vl);
  p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, s, vl), 1.0f / 3.0f, vl);
  p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, s, vl), 1.0f, vl);

  return __riscv_vfmul_vf_f32m1(__riscv_vfmul_vv_f32m1(p, t, vl), 2.0f, vl);
}

// softplus(x) = log(1 + e^x), fp32, via max(x,0) + log1p(exp(-|x|)).
// The identity keeps the exp argument non-positive, so it never overflows and
// the log1p argument always lands in (0, 1] -- the only domain
// ax_vlog1p_unit_f32m1 covers.
static inline vfloat32m1_t
ax_vsoftplus_f32m1(vfloat32m1_t x, size_t vl)
{
  vfloat32m1_t ax = __riscv_vfabs_v_f32m1(x, vl);
  vfloat32m1_t lo
      = ax_vlog1p_unit_f32m1(ax_vexp_f32m1(__riscv_vfneg_v_f32m1(ax, vl), vl), vl);
  return __riscv_vfadd_vv_f32m1(__riscv_vfmax_vf_f32m1(x, 0.0f, vl), lo, vl);
}

// sigmoid(x), fp32. z = exp(-|x|) keeps the exponential bounded by 1, so the result is
// z/(1+z) for x < 0 and 1/(1+z) otherwise.
//
// The numerator is applied as a multiply by z on the x < 0 lanes, not by computing both
// quotients: that costs two divides, and one divide costs 88 FMAs. This leaves a single
// reciprocal, whose argument is in [1,2] and so is perfectly conditioned for
// ax_vrecip. That took the whole sigmoid from 6742 cycles at vl=1024 to ~1200.
static inline vfloat32m1_t
ax_vsigmoid_f32m1(vfloat32m1_t x, size_t vl)
{
  vfloat32m1_t z = ax_vexp_f32m1(__riscv_vfsgnj_vf_f32m1(x, -1.0f, vl), vl);
  vfloat32m1_t r = ax_vrecip_f32m1(__riscv_vfadd_vf_f32m1(z, 1.0f, vl), vl);
  return __riscv_vfmul_vv_f32m1_mu(__riscv_vmflt_vf_f32m1_b32(x, 0.0f, vl), r, r, z, vl);
}


// acc + the squares of four columns of rows-in-lanes (one strided segment
// load), in column order. A segment load reads four floats of a row per access,
// where a strided load per column reads one.
static inline vfloat32m2_t
ax_vsumsq4_f32m2(vfloat32m2_t acc, vfloat32m2x4_t c, size_t vl)
{
  vfloat32m2_t v0 = __riscv_vget_v_f32m2x4_f32m2(c, 0),
               v1 = __riscv_vget_v_f32m2x4_f32m2(c, 1);
  vfloat32m2_t v2 = __riscv_vget_v_f32m2x4_f32m2(c, 2),
               v3 = __riscv_vget_v_f32m2x4_f32m2(c, 3);
  acc = __riscv_vfmacc_vv_f32m2(acc, v0, v0, vl);
  acc = __riscv_vfmacc_vv_f32m2(acc, v1, v1, vl);
  acc = __riscv_vfmacc_vv_f32m2(acc, v2, v2, vl);
  return __riscv_vfmacc_vv_f32m2(acc, v3, v3, vl);
}

// Whole-cache invalidate, by capacity eviction.
//
// There is no primitive for it: `fence` write-backs without invalidating and
// dcache_invalidate() is aliased to it, so the only real invalidate is
// cbo.inval walked per line -- which costs 0.6-1.0 us per KiB of operand and
// therefore scales with the buffer. This does not. The D$ is 32 KiB, so
// touching 32 KiB of anything else evicts every line whatever the operand size.
//
// Coverage does not depend on where the pad lands physically: 128 sets x 32 B
// lines is 4096 B of index+offset, exactly one page, so each of the pad's eight
// pages sweeps every set once and 8 pages fill all 8 ways.
//
// Use this INSTEAD of ax_dcache_guard's per-buffer walk once a kernel stages
// more than ~32 KiB; below that the walk is cheaper. The pad is L1, not a
// static array: .bss sits in code memory and cost 28 us per call.
extern char __l1_memory_start__[];
static volatile float ax_evict_sink;

static inline void
ax_dcache_evict_all(void)
{
  const float *ax_evict_pad = (const float *) __l1_memory_start__;
  size_t vlmax = __riscv_vsetvlmax_e32m8();
  vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
  for (uint64_t i = 0; i < 8192;) {
    size_t vl = __riscv_vsetvl_e32m8(8192 - i);
    acc = __riscv_vfadd_vv_f32m8(acc, __riscv_vle32_v_f32m8(ax_evict_pad + i, vl), vl);
    i += vl;
  }
  // Without a consumer the loads are dead and the whole sweep is deleted.
  ax_evict_sink = __riscv_vfmv_f_s_f32m8_f32(acc);
}

// A bare fence writes the whole D$ back on CVA6V (+2.2 us vs +7.0 for cbo.flush); no invalidate.
static inline void
ax_dcache_publish(void)
{
  asm volatile("fence" : : : "memory");
}

// y = H_block x / sqrt(block) per block of n (see had_rotate_rvv.c); y may alias x.
static inline void
ax_had_rotate_f32(const float *xd, float *yd, uint64_t n, uint64_t block)
{
  float norm = 1.0f / ax_sqrtf((float) block);

  for (uint64_t i = 0; i < n;) {
    // Chunk boundaries are multiples of block, so the periodic masks stay correct.
    size_t vl = __riscv_vsetvl_e32m8(n - i);
    vuint32m8_t lane = __riscv_vid_v_u32m8(vl);
    vfloat32m8_t v = __riscv_vle32_v_f32m8(xd + i, vl);
    for (uint64_t d = 1; d < block; d <<= 1) {
      // vslideup forbids dst overlapping src, so partner needs its own register group.
      vbool4_t hi = __riscv_vmsne_vx_u32m8_b4(
          __riscv_vand_vx_u32m8(lane, (uint32_t) d, vl), 0, vl);
      vfloat32m8_t partner = __riscv_vmerge_vvm_f32m8(
          __riscv_vslidedown_vx_f32m8(v, d, vl),
          __riscv_vslideup_vx_f32m8(__riscv_vfmv_v_f_f32m8(0.0f, vl), v, d, vl), hi, vl);
      v = __riscv_vmerge_vvm_f32m8(__riscv_vfadd_vv_f32m8(partner, v, vl),
          __riscv_vfsub_vv_f32m8(partner, v, vl), hi, vl);
    }
    __riscv_vse32_v_f32m8(yd + i, __riscv_vfmul_vf_f32m8(v, norm, vl), vl);
    i += vl;
  }
}

// y = x * sigmoid(x) over n floats; y may alias x.
static inline void
ax_silu_f32(const float *x_data, float *y_data, uint64_t n)
{
  for (uint64_t i = 0; i < n;) {
    size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vx = __riscv_vle32_v_f32m4(x_data + i, vl);
    __riscv_vse32_v_f32m4(y_data + i,
        __riscv_vfmul_vv_f32m4(vx, ax_vsigmoid_f32m4(vx, vl), vl), vl);
    i += vl;
  }
}

// n floats of src copied to dst, a stack buffer: a scalar load from an operand buffer while
// the vector unit is busy costs ~40 cycles, one from the stack next to nothing.
static inline void
ax_copy_f32(float *dst, const float *src, uint64_t n)
{
  for (uint64_t i = 0; i < n;) {
    size_t vl = __riscv_vsetvl_e32m8(n - i);
    __riscv_vse32_v_f32m8(dst + i, __riscv_vle32_v_f32m8(src + i, vl), vl);
    i += vl;
  }
}

#endif // AX_RVV_PRELUDE
