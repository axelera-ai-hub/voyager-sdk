//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// The blockwise-H256 rotate-and-quantize core, shared by llm.act_had_quant_i8_rvv and
// llm.rms_norm_had_quant_i8_rvv. Both emit the same AxQ8 activation -- symmetric int8
// with ONE scale per row -- and differ only in what they fold in ahead of the rotation,
// so the butterfly, the absmax fold and the narrowing pass live here once.
//
// Every kernel's source is concatenated into ONE translation unit per model, so two ops
// that both pull this in would otherwise redefine every symbol; hence the include guard.

#ifndef AX_HAD_QUANT_COMMON
#define AX_HAD_QUANT_COMMON

// COST MODEL (Europa/Raptor, measured per 4096-byte m8 group, 1 core)
// ===================================================================
// The three vector units cost independently and only the VALU overlaps the others:
//
//     VSLD   32 B/cycle    vslideup/vslidedown, any LMUL; a masked slide is slower
//     VLSU  124 B/cycle    vle32/vse32; a load stalls ~70 cycles behind the store it
//                          reads unless other work separates them
//     VALU  128 B/cycle    per vector-register WRITE, but HALF that for a plain-ALU
//                          two-read form (vfadd.vv, vfsub.vv, vfmax.vv); multiplier
//                          forms (vfmacc.vf, vfnmsac.vf, vfmul.vv) stay at full rate
//     vfredmax  4 B/cycle  microcoded -- once per row, never per chunk
//     vlseg/vsseg 16-48 B/cyc  NF=8 / NF=4 segment access, never worth a stage
//     vrgather   ~0        2.1 million cycles, treat as nonexistent
//
// Each butterfly stage must fetch every lane's partner at index k^D, which is 8192 bytes
// of movement per 4096-byte chunk. Splitting that fetch across two units instead of
// putting both halves on the VSLD is what this kernel is shaped around:
//
//     vslidedown        -> the k+D half, on the VSLD          (4096 B, 122 cyc)
//     store + masked load -> the k-D half, on the VLSU        (8192 B,  66 cyc)
//
// 189 cycles per stage against 272 for two slides. The slide is placed BETWEEN the store
// and the load it feeds, which is what covers the store-to-load stall. Both the arithmetic
// and the mask fall out for free underneath. Run as two m4 chains, each one's arithmetic
// issued under the other's slide, a stage is 185 -- the VSLD + VLSU floor -- and the
// epilogue of one half overlaps the other's last stage.
// Moving MORE of the fetch to the VLSU is slower, not faster, in every proportion
// (231 per stage with none on the VSLD): without a slide long enough to cover it the
// stall costs more than the bytes saved.
//
// vfmacc.vf/vfnmsac.vf carry the butterfly arithmetic rather than vfadd.vv/vfsub.vv: the
// partner vector is already the destination, so each output lane costs one register write
// instead of two, and 1.0f multiplies are exact so the FMA is bit-identical to add/sub.
// The unmasked add must come FIRST -- the masked load then overwrites the k-D lanes with
// the raw partner, and the masked subtract finishes them.
//
// Stage d=128 needs no movement at all: VLEN/32 = 128 fp32 per register, so the partners
// are exactly one register apart and the stage is four m1 add/sub pairs.
//
// The absmax folds elementwise into an m1 accumulator and is reduced ONCE per row. The
// accumulator must be m1: an m8 one stays live across the butterfly and spills.
//
// SMOOTHQUANT. The format's one real weakness is an input channel whose weights are small
// relative to their K-group: every column sizes its step for the group, so that channel is
// quantised ~7x too coarsely in every column at once, and a large activation there turns
// into output error (36% -> 0.76% on the measured adversarial case). No per-column weight
// scale reaches it -- the fix must be indexed by k and shared across columns, so it can
// only live on the activation side, where (x/s).(w*s) = x.w makes it exact. Where a
// layernorm immediately precedes, fold 1/s into its gamma instead and leave `smooth` off;
// down_proj and o_proj have no such layernorm, which is why this is here. `smooth` is a
// COMPILE-TIME constant in each instantiation below: a runtime branch inside the chunk
// loop keeps the loaded m8 live on both paths and inflates the butterfly's register peak.

// L1 is not cached, but DDR is, and DMA does not invalidate the AI core's 32
// KiB 8-way data cache: a line left resident from a previous invocation can
// shadow a DDR operand's new contents. Vector-only is no defence: Raptor
// reaches memory through CVA6's data cache.
//
// Invalidating is NOT free -- measured ~0.5 ms per MB, about 31 ns a line -- so
// it is bounded here rather than run over the whole stage. These kernels read a
// row at a time in address order, and after any 32 KiB of sequential reading
// every set has been refilled 8 times, so no line from the previous invocation
// can survive to be reached beyond that point. The cap is 8x that for margin,
// which makes the cost flat (<=128 us) instead of scaling with a multi-megabyte
// stage, and leaves the small shapes -- the exposed ones, since a large stage
// self-evicts -- fully covered.
//
// The bound assumes the sequential access these kernels do. A kernel that seeks
// around a large buffer would need the whole thing invalidated.
extern void dcache_invalidate_buffer(const void *addr, size_t size);

#define AX_DCACHE_GUARD (32u * 1024u)

// The per-buffer walk is kept for buffers small enough that it beats a
// whole-cache sweep, and the bound is where the two cross: below ~32 KiB the
// walk is cheaper, above it the walk both costs more AND guards the wrong end
// -- a line is only stale if the core pulled it in, so after a kernel streams a
// multi-megabyte buffer the residue is whatever it touched LAST, while a capped
// walk from the base invalidates the part that has already self-evicted.
static inline void
ax_dcache_guard(const void *p, size_t bytes)
{
  if (bytes > AX_DCACHE_GUARD)
    ax_dcache_evict_all();
  else
    dcache_invalidate_buffer(p, bytes);
}

// One butterfly stage, run as two independent m4 chains over the chunk's
// halves: A in v8/v16 and B in v12/v20, each ping-ponging between its pair. A
// HALF stores its chain to scratch and slides the k+D partners in; a FIX adds,
// masked-loads the k-D partners and subtracts. B's FIX of the previous stage is
// issued under A's slide and A's FIX under B's, so neither chain's arithmetic
// waits on its own slide. `m` holds the periodic lane mask (k & D) != 0, PB is
// where B's previous stage was staged, and D <= 31 takes the immediate slide
// form. A always spans 512 lanes; B runs at %[vlb], what is left of the chunk,
// so a short one does not pay for the empty half.
#define AX_AHQ8_HALF(a, b, base, SLIDE, SD) \
  "vse32.v v" #a ", (" base ")\n\t" SLIDE " v" #b ", v" #a ", " #SD "\n\t"

#define AX_AHQ8_FIX(a, b, base, D)         \
  "vfmacc.vf v" #b ", %[one], v" #a "\n\t" \
  "addi t2, " base ", -" #D "*4\n\t"       \
  "vle32.v v" #b ", (t2), v0.t\n\t"        \
  "vfnmsac.vf v" #b ", %[one], v" #a ", v0.t\n\t"

#define AX_AHQ8_STAGE(a, b, c, d, m, SLIDE, SD, D, PD, PB)            \
  AX_AHQ8_HALF(a, b, "%[scr]", SLIDE, SD)                             \
  "vsetvli t2, %[vlb], e32, m4, ta, mu\n\t" AX_AHQ8_FIX(d, c, PB, PD) \
      AX_AHQ8_HALF(c, d, "t1", SLIDE,                                 \
          SD) "vmv1r.v v0, v" #m "\n\t"                               \
              "vsetvli t2, x0, e32, m4, ta, mu\n\t" AX_AHQ8_FIX(a, b, "%[scr]", D)

// The seven lane-crossing stages (a block of 128) on the chunk in v8-v15. Stage
// 1 needs no store: SRC already holds the chunk in memory. They leave A's half
// in v16-v19 and B's last FIX, AX_AHQ8_FIX(12, 20, "t1", 64), to the caller,
// which overlaps it with A's epilogue.
#define AX_AHQ8_STAGES(SRC)                                                           \
  "vsetvli t2, x0, e32, m4, ta, mu\n\t"                                               \
  "addi t0, " SRC ", 2047\n\t"                                                        \
  "addi t0, t0, 1\n\t"                                                                \
  "vslidedown.vi v16, v8, 1\n\t"                                                      \
  "vsetvli t2, %[vlb], e32, m4, ta, mu\n\t"                                           \
  "vslidedown.vi v20, v12, 1\n\t"                                                     \
  "vsetvli t2, x0, e32, m4, ta, mu\n\t"                                               \
  "vmv1r.v v0, v1\n\t" AX_AHQ8_FIX(8, 16, SRC,                                        \
      1) "addi t1, %[scr], 2047\n\t"                                                  \
         "addi t1, t1, 1\n\t" AX_AHQ8_STAGE(16, 8, 20, 12, 2, "vslidedown.vi", 2,     \
             2, 1, "t0") AX_AHQ8_STAGE(8, 16, 12, 20, 3, "vslidedown.vi", 4, 4,       \
             2, "t1") AX_AHQ8_STAGE(16, 8, 20, 12, 4, "vslidedown.vi", 8, 8, 4, "t1") \
             AX_AHQ8_STAGE(8, 16, 12, 20, 5, "vslidedown.vi", 16, 16, 8, "t1")        \
                 AX_AHQ8_STAGE(16, 8, 20, 12, 6, "vslidedown.vx", t3, 32, 16, "t1")   \
                     AX_AHQ8_STAGE(8, 16, 12, 20, 7, "vslidedown.vx", t4, 64, 32, "t1")

// Then d=128 as register pairs, writing the chunk back to v8-v15 in order; A's
// pairs run under B's last stage.
#define AX_AHQ8_BUTTERFLY(SRC)                                \
  AX_AHQ8_STAGES(SRC)                                         \
  "vsetvli t0, x0, e32, m1, ta, mu\n\t"                       \
  "vfadd.vv v8, v16, v17\n\t"                                 \
  "vfsub.vv v9, v16, v17\n\t"                                 \
  "vfadd.vv v10, v18, v19\n\t"                                \
  "vfsub.vv v11, v18, v19\n\t"                                \
  "vsetvli t0, %[vlb], e32, m4, ta, mu\n\t" AX_AHQ8_FIX(      \
      12, 20, "t1", 64) "vsetvli t0, x0, e32, m1, ta, mu\n\t" \
                        "vfadd.vv v12, v20, v21\n\t"          \
                        "vfsub.vv v13, v20, v21\n\t"          \
                        "vfadd.vv v14, v22, v23\n\t"          \
                        "vfsub.vv v15, v22, v23\n\t"

// The seven stage masks as constant bit patterns -- one vector op each, against three for
// deriving them from vid. A mask register holds one bit per lane, so 1024 lanes are the
// low 128 bytes; every vsetvli here takes VLMAX (rs1 = x0) and writes the whole register,
// which costs nothing and needs no length operand.
#define AX_AHQ8_MASKS                   \
  "vsetvli t0, x0, e8, m1, ta, ma\n\t"  \
  "li t1, 0xAA\n\t"                     \
  "vmv.v.x v1, t1\n\t"                  \
  "li t1, 0xCC\n\t"                     \
  "vmv.v.x v2, t1\n\t"                  \
  "li t1, 0xF0\n\t"                     \
  "vmv.v.x v3, t1\n\t"                  \
  "vsetvli t0, x0, e16, m1, ta, ma\n\t" \
  "li t1, 0xFF00\n\t"                   \
  "vmv.v.x v4, t1\n\t"                  \
  "vsetvli t0, x0, e32, m1, ta, ma\n\t" \
  "li t1, 0xFFFF0000\n\t"               \
  "vmv.v.x v5, t1\n\t"                  \
  "vid.v v6\n\t"                        \
  "vand.vi v6, v6, 1\n\t"               \
  "vrsub.vi v6, v6, 0\n\t"              \
  "vid.v v7\n\t"                        \
  "vsrl.vi v7, v7, 1\n\t"               \
  "vand.vi v7, v7, 1\n\t"               \
  "vrsub.vi v7, v7, 0\n\t"              \
  "vsetvli t0, x0, e32, m8, ta, mu\n\t" \
  "vmv.v.i v24, 0\n\t"                  \
  "li t3, 32\n\t"                       \
  "li t4, 64\n\t"

// Spill the chunk, then fold |y| into the m8 accumulator v24-v31. Tail-undisturbed so a
// short chunk cannot poison the lanes above vl; the m8->m1 halvings and the one
// microcoded vfredmax happen once per row, not per chunk.
#define AX_AHQ8_SPILL_AND_FOLD             \
  "vsetvli t0, %[vl], e32, m8, tu, mu\n\t" \
  "vse32.v v8, (t6)\n\t"                   \
  "vfabs.v v8, v8\n\t"                     \
  "vfmax.vv v24, v24, v8\n\t"

#define AX_AHQ8_CLOBBER                                                       \
  "t0", "t1", "t2", "t3", "t4", "t5", "t6", "memory", "v0", "v1", "v2", "v3", \
      "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",  \
      "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",   \
      "v25", "v26", "v27", "v28", "v29", "v30", "v31"

// Chunks are min(1024, K) floats and the last one is aligned to the END of the
// row, so a K that is not a multiple of the chunk re-rotates up to three blocks
// rather than needing a partial-vector path. Repeating a block is harmless: it
// writes tmp with the same values and feeds the same maxima into an idempotent
// fold. The stage masks are lane-periodic and the block is 256, so every
// distance stays inside the vector whatever vl is; chain A always spans 512
// lanes, and those above vl are never spilled or folded.
#define AX_AHQ8_PASS1(NAME, SMOOTH, SRC)                                                          \
  static inline float NAME(const float *__restrict x, float *__restrict tmp,                      \
      float *__restrict scr, uint64_t k, const float *__restrict rs,                              \
      const float *__restrict rs2)                                                                \
  {                                                                                               \
    float amax, one = 1.0f;                                                                       \
    uint64_t vl = k < 1024 ? k : 1024;                                                            \
    uint64_t nchunk = (k + vl - 1) / vl;                                                          \
    __asm__ volatile(                                                                             \
        AX_AHQ8_MASKS "mv t5, zero\n\t"                                                           \
                      "2:\n\t"                                                                    \
                      "slli t2, t5, 2\n\t"                                                        \
                      "add t1, %[xb], t2\n\t"                                                     \
                      "add t6, %[tb], t2\n\t"                                                     \
                      "vsetvli t0, %[vl], e32, m8, tu, mu\n\t"                                    \
                      "vle32.v v8, (t1)\n\t" SMOOTH AX_AHQ8_BUTTERFLY(SRC) AX_AHQ8_SPILL_AND_FOLD \
        "add t5, t5, %[vl]\n\t"                                                                   \
        "bge %[maxoff], t5, 3f\n\t"                                                               \
        "mv t5, %[maxoff]\n\t"                                                                    \
        "3:\n\t"                                                                                  \
        "addi %[nch], %[nch], -1\n\t"                                                             \
        "bnez %[nch], 2b\n\t"                                                                     \
        "vsetvli t0, x0, e32, m4, ta, mu\n\t"                                                     \
        "vfmax.vv v24, v24, v28\n\t"                                                              \
        "vsetvli t0, x0, e32, m2, ta, mu\n\t"                                                     \
        "vfmax.vv v24, v24, v26\n\t"                                                              \
        "vsetvli t0, x0, e32, m1, ta, mu\n\t"                                                     \
        "vfmax.vv v24, v24, v25\n\t"                                                              \
        "vmv.v.i v25, 0\n\t"                                                                      \
        "vfredmax.vs v25, v24, v25\n\t"                                                           \
        "vfmv.f.s %[amax], v25\n\t"                                                               \
        : [nch] "+r"(nchunk), [amax] "=f"(amax)                                                   \
        : [xb] "r"(x), [tb] "r"(tmp), [rb] "r"(rs), [scr] "r"(scr), [one] "f"(one),               \
        [maxoff] "r"(k - vl), [vl] "r"(vl), [rb2] "r"(rs2), [vlb] "r"(vl > 512 ? vl - 512 : 0)    \
        : AX_AHQ8_CLOBBER, "vl", "vtype");                                                        \
    return amax;                                                                                  \
  }

#define AX_AHQ8_MUL1      \
  "add t1, %[rb], t2\n\t" \
  "vle32.v v16, (t1)\n\t" \
  "vfmul.vv v8, v8, v16\n\t"

// Two per-channel vectors -- an RMSNorm weight and a SmoothQuant reciprocal --
// rather than one host-side product, so each keeps its own buffer. The second
// costs one load and one full-rate multiply per chunk.
#define AX_AHQ8_MUL2       \
  AX_AHQ8_MUL1             \
  "add t1, %[rb2], t2\n\t" \
  "vle32.v v16, (t1)\n\t"  \
  "vfmul.vv v8, v8, v16\n\t"

// Stage 1 reads its partners from the chunk in memory: x itself when nothing is
// folded in and K >= 512 (chain A always spans 512 lanes), else a copy at scr.
#define AX_AHQ8_KEEP "vse32.v v8, (%[scr])\n\t"

AX_AHQ8_PASS1(ax_ahq8_pass1, "", "t1")
AX_AHQ8_PASS1(ax_ahq8_pass1_kept, AX_AHQ8_KEEP, "%[scr]")
AX_AHQ8_PASS1(ax_ahq8_pass1_mul1, AX_AHQ8_MUL1 AX_AHQ8_KEEP, "%[scr]")
AX_AHQ8_PASS1(ax_ahq8_pass1_mul2, AX_AHQ8_MUL2 AX_AHQ8_KEEP, "%[scr]")

static inline float
ax_ahq8_pass1_row(const float *x, float *tmp, float *scr, uint64_t k)
{
  return k < 512 ?
             ax_ahq8_pass1_kept(x, tmp, scr, k, (const float *) 0, (const float *) 0) :
             ax_ahq8_pass1(x, tmp, scr, k, (const float *) 0, (const float *) 0);
}

// The horizontal sum of an m8 accumulator by a halving tree: vfredusum walks
// element by element (394 cycles at m1, ~90 for this).
static inline float
ax_hsum_f32m8(vfloat32m8_t acc)
{
  size_t vm8 = __riscv_vsetvlmax_e32m8();
  vfloat32m4_t a4 = __riscv_vfadd_vv_f32m4(__riscv_vget_v_f32m8_f32m4(acc, 0),
      __riscv_vget_v_f32m8_f32m4(acc, 1), vm8 / 2);
  vfloat32m2_t a2 = __riscv_vfadd_vv_f32m2(__riscv_vget_v_f32m4_f32m2(a4, 0),
      __riscv_vget_v_f32m4_f32m2(a4, 1), vm8 / 4);
  vfloat32m1_t a1 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m2_f32m1(a2, 0),
      __riscv_vget_v_f32m2_f32m1(a2, 1), vm8 / 8);
  for (size_t n = vm8 / 16; n >= 1; n /= 2)
    a1 = __riscv_vfadd_vv_f32m1(a1, __riscv_vslidedown_vx_f32m1(a1, n, n), n);
  return __riscv_vfmv_f_s_f32m1_f32(a1);
}

// sum(x^2) over the row, the only thing an RMSNorm fold needs from the data. A
// separate linear sweep rather than an accumulation inside pass 1: pass 1's
// last chunk is aligned to the END of the row and so re-reads up to three
// blocks, which a max absorbs but a sum would double-count (K=1280 came out 5%
// wrong while every int8 code stayed bit-exact).
//
// Contiguous and per row, NOT the transposed vertical accumulation
// deltanet_gated_rmsnorm_rvv uses: that one puts rows in lanes to dodge the
// horizontal reduce, which pays off at a head dim of 64-128 but would need K
// strided loads here, and K is 2048-12288.
static inline float
ax_ahq8_sumsq(const float *__restrict x, uint64_t k)
{
  size_t vm8 = __riscv_vsetvlmax_e32m8();
  vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vm8);
  for (uint64_t off = 0; off < k;) {
    size_t vl = __riscv_vsetvl_e32m8(k - off);
    vfloat32m8_t v = __riscv_vle32_v_f32m8(x + off, vl);
    acc = __riscv_vfmacc_vv_f32m8_tu(acc, v, v, vl);
    off += vl;
  }
  __riscv_vsetvl_e32m8(vm8);
  return ax_hsum_f32m8(acc);
}

// 1/sqrt(x) to fp32 accuracy with no divide and no fsqrt: the 7-bit estimate
// plus two Newton steps e <- e*(1.5 - 0.5*x*e*e), which double the correct bits
// each time (7 -> 14 -> 28, past fp32's 24). Scalar fdiv and fsqrt are both
// multi-hundred-cycle here; two divides and an fsqrt per row cost 1600 of a
// 4350-cycle kernel, against ~130 for the sum-of-squares sweep that feeds them.
static inline float
ax_rsqrt_fast(float x)
{
  size_t vl = __riscv_vsetvl_e32m1(1);
  vfloat32m1_t vx = __riscv_vfmv_v_f_f32m1(x, vl);
  vfloat32m1_t hx = __riscv_vfmul_vf_f32m1(vx, 0.5f, vl);
  vfloat32m1_t e = __riscv_vfrsqrt7_v_f32m1(vx, vl);
  for (int i = 0; i < 2; i++) {
    vfloat32m1_t t = __riscv_vfmul_vv_f32m1(e, e, vl);
    t = __riscv_vfrsub_vf_f32m1(__riscv_vfmul_vv_f32m1(hx, t, vl), 1.5f, vl);
    e = __riscv_vfmul_vv_f32m1(e, t, vl);
  }
  return __riscv_vfmv_f_s_f32m1_f32(e);
}

// Pass 2: rescale and narrow fp32 -> int16 -> int8, linear in K, loading each
// chunk one ahead so the load runs under the previous chunk's narrowing.
static inline void
ax_ahq8_pass2(const float *__restrict tmp, int8_t *__restrict q, uint64_t k, float r)
{
  size_t vl = __riscv_vsetvl_e32m8(k);
  vfloat32m8_t v = __riscv_vle32_v_f32m8(tmp, vl);
#pragma clang loop unroll_count(2)
  for (uint64_t off = 0; off < k;) {
    size_t nvl = __riscv_vsetvl_e32m8(k - off - vl);
    vfloat32m8_t n = __riscv_vle32_v_f32m8(tmp + off + vl, nvl);
    v = __riscv_vfmul_vf_f32m8(v, r, vl);
    __riscv_vse8_v_i8m2(q + off,
        __riscv_vncvt_x_x_w_i8m2(__riscv_vfncvt_x_f_w_i16m4(v, vl), vl), vl);
    off += vl;
    vl = nvl;
    v = n;
  }
}
#endif // AX_HAD_QUANT_COMMON
