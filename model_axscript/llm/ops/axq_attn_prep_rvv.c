//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Everything between the fused QKV projection and the attention op, in one pass
// (llm.axq_attn_prep_rvv): QK-norm, partial RoPE, H256 rotate, per-row int8 for q and k;
// per-channel int8 for v; sigmoid for the output gate.
//
//     qkv   fp32 (T, W)  the projection's q, k and v heads, staged COMPACT as
//                        [ q heads ][ k heads ][ v heads ]. The gate that q_proj emits
//                        between q and k is left in DDR -- it is 40% of the row and is
//                        axq_gate_quant_rvv's input, not this op's.
//     qg,kg fp32 (hd,)   the QK-norm affine weights
//     cs,sn fp32 (T,rot) RoPE cos/sin, each angle DUPLICATED into lanes [0,half) and
//                        [half,rot) -- the layout _rope_tables already emits
//     vrs   fp32 (hd,)   RECIPROCAL per-channel V quant scale (1/sv)
//     vmu   fp32 (kv, hd) per-head per-channel V mean, subtracted before quantizing
//     qo,ko int8 (heads, T, hd)      qs,ks fp32 (heads, T, PWORD) broadcast row scales
//     vo    int8 (kv_heads, T, hd)
//     tmp   fp32 scratch, 6*hd + 64 floats, reused by every four rows
//     kfold fp32 bits, folded into ks: the qk `scale`, log2(e), and 1/256 (see below)
//
// WHY THIS IS ONE OP
// ==================
// Written out of the ops it replaces, this stretch is ~30 graph nodes -- 5 copies, 3
// transposes, 2 rms_norm_kahan, 2 partial_rope (each a concat/copy/swizzle/rope/swizzle/
// concat), 2 act_had_quant, a 3-op affine for v, a pointwise_lut and a multiply -- and
// over half of them only move bytes. Fusing also retires four operands that existed only
// to serve them: two fitted inv_sqrt LUT tables, the eps constant, the K-scale constant,
// and the pair of design-P swizzle matrices.
//
// Inputs and outputs are staged in L1 around ONE A.Invoke, which matters for correctness and
// not just for L1: A.extern is a bare void call, so the graph sees no reads or writes for it
// and cannot order two invokes against the copies feeding them.
//
// THE NORMALISATION STILL NEVER TOUCHES THE DATA
// ==============================================
// rms_norm_had_quant_i8_rvv's identity survives RoPE. 1/rms is a per-ROW scalar and RoPE,
// like the Hadamard, is linear, so H(rope(x*g/rms)) = H(rope(x*g))/rms: the factor divides
// out of the absmax with the codes and lands only in the scale. So the QK-norm costs one
// sum of squares and one reciprocal square root per row and NOTHING in the datapath, and
// the fitted inv_sqrt LUT that rms_norm_kahan needed is gone -- ax_rsqrt_fast is exact to
// fp32, where the LUT was a calibrated piecewise fit.
//
// RoPE itself is NOT free that way -- it is per-lane, not a row scalar -- so it is a real
// pass, placed between the gamma multiply and the butterfly.
//
// WHY THE ROPE IS A HANDFUL OF INSTRUCTIONS HERE
// ==============================================
// The DPU path needs the design-P swizzle (two gather matmuls around axol.core.rope)
// because that op pairs WHOLE BLOCKS, which is also why _partial_rope_weights refuses any
// rotary_dim but 64. Pairing lane j with j+half is native here: one vslidedown and one
// vslideup, one per half of `rot`. rot is 64 of a 256-wide head, so the movement is ~256
// bytes against the butterfly's 7 x 1024, and rotary_dim stops being a constraint.
//
// COST MODEL. See _had_quant_common.c -- this kernel is shaped by the same one. The two
// units that matter: the slides are VSLD (32 B/cycle), and the butterfly already
// saturates it, so everything added here is kept
// off that unit or kept small. The gamma multiply, the V quantize and the gate sigmoid are
// pure VALU+VLSU and overlap it; the RoPE's two slides are 384 bytes per q/k row, ~3% of
// what the butterfly already moves.

#ifndef AX_ATTN_PREP_HELPERS
#define AX_ATTN_PREP_HELPERS

// y[0:rot] <- RoPE(y[0:rot]), matching HF apply_partial_rotary_pos_emb:
//     out[j] = y[j]*cos[j] + rh[j]*sin[j],  rh[j] = -y[j+half] (j<half) else y[j-half]
// One slide and one fused multiply-add per half: lanes [0, half) subtract the slid-down
// y[j+half]*sin, lanes [half, rot) add the slid-up y[j-half]*sin under a mask. Both
// round once, as the fma on the merged rh did. Tail-undisturbed, so lanes [rot, hd) pass
// through.
static inline vfloat32m2_t
ax_rope(vfloat32m2_t y, const float *__restrict cs, const float *__restrict sn, uint64_t rot)
{
  uint64_t half = rot / 2;
  // j >= half written as j > half-1: vmsgeu is a spec PSEUDO-instruction, and
  // only vmsltu/vmsgtu have real encodings on Raptor.
  vbool16_t hi = __riscv_vmsgtu_vx_u32m2_b16(__riscv_vid_v_u32m2(rot), half - 1, rot);
  vfloat32m2_t s = __riscv_vle32_v_f32m2(sn, rot);
  vfloat32m2_t o = __riscv_vfmul_vv_f32m2_tu(y, y, __riscv_vle32_v_f32m2(cs, rot), rot);
  o = __riscv_vfnmsac_vv_f32m2_tu(o, __riscv_vslidedown_vx_f32m2(y, half, half), s, half);
  return __riscv_vfmacc_vv_f32m2_tumu(hi, o,
      __riscv_vslideup_vx_f32m2(__riscv_vundefined_f32m2(), y, half, rot), s, rot);
}

// One halving level of the per-row reductions, for two rows at once: each row is an m2
// pair [|y| max | sum-of-squares partial], and lanes with mask bit n take B's (j-n, j)
// while the rest keep A's (j, j+n). Those are the halving tree's own pairs (ax_hsum_f32m8),
// and the add commutes, so the sum of squares stays bit-exact.
#define AX_ATTN_PACK(d, a, b, t, n)               \
  "vsetvli t0, x0, e32, m2, ta, mu\n\t"           \
  "vslidedown.vx v" #d ", v" #a ", " n "\n\t"     \
  "vslideup.vx v" #d ", v" #b ", " n ", v0.t\n\t" \
  "vmerge.vvm v" #t ", v" #a ", v" #b ", v0\n\t"

#define AX_ATTN_FOLD(d, d1, a, a1, b, b1)  \
  "vfmax.vv v" #d ", v" #a ", v" #b "\n\t" \
  "vfadd.vv v" #d1 ", v" #a1 ", v" #b1 "\n\t"

// Then plain halving inside each 32-lane segment of v16/v17, which leaves row r in lane 32r.
#define AX_ATTN_HALVE(n)               \
  "vslidedown.vi v20, v16, " #n "\n\t" \
  "vslidedown.vi v21, v17, " #n "\n\t" AX_ATTN_FOLD(16, 17, 16, 17, 20, 21)

// Passes 1 and 2 for FOUR rows of hd = 256, one per block of a 1024-lane chunk.
// Per row the work is latency-bound -- every butterfly stage is a store->load
// round trip -- so a row at a time leaves the VSLD idle; four fill the chunk
// ax_ahq8_pass1 was shaped for. The per-row max and sum of squares then halve
// with the rows packed side by side (2 rows x 64, 4 x 32), r and sx are
// computed for all four rows at once at vl = 4, and zero-stride segment loads
// broadcast them back, so no value ever goes through a scalar register. yb
// holds the rows, ss their sum-of-squares halves (four x 128); rows past nr are
// computed on whatever is there and never stored.
static inline void
ax_attn_rows(const float *__restrict yb, const float *__restrict ss,
    int8_t *__restrict out, float *__restrict sd, uint64_t nr, float qmaxf,
    float inv_hd, float eps, float kf)
{
  float one = 1.0f;
  __asm__ volatile(
      AX_AHQ8_MASKS
      "vsetvli t0, x0, e32, m1, ta, mu\n\t"
      "vle32.v v25, (%[ss])\n\t"
      "addi t1, %[ss], 512\n\t"
      "vle32.v v27, (t1)\n\t"
      "addi t1, %[ss], 1024\n\t"
      "vle32.v v29, (t1)\n\t"
      "addi t1, %[ss], 1536\n\t"
      "vle32.v v31, (t1)\n\t"
      "vsetvli t0, %[vl], e32, m8, tu, mu\n\t"
      "vle32.v v8, (%[yb])\n\t" AX_AHQ8_KEEP AX_AHQ8_BUTTERFLY(
          "%[scr]") "vsetvli t0, x0, e32, m8, ta, mu\n\t"
                    "vfabs.v v16, v8\n\t"
                    "vsetvli t0, x0, e32, m1, ta, mu\n\t"
                    "vfmax.vv v24, v16, v17\n\t"
                    "vfmax.vv v26, v18, v19\n\t"
                    "vfmax.vv v28, v20, v21\n\t"
                    "vfmax.vv v30, v22, v23\n\t"
                    "vmv1r.v v0, v7\n\t" AX_ATTN_PACK(16, 24, 28, 20, "t4")
                        AX_ATTN_PACK(18, 26, 30, 22, "t4") "vsetvli t0, x0, e32, m1, ta, mu\n\t" AX_ATTN_FOLD(
                            16, 17, 16, 17, 20, 21) AX_ATTN_FOLD(18, 19, 18, 19, 22,
                            23) "vmv1r.v v0, v6\n\t" AX_ATTN_PACK(20, 16, 18, 22,
                            "t3") "vsetvli t0, x0, e32, m1, ta, mu\n\t" AX_ATTN_FOLD(16,
                            17, 20, 21, 22, 23) AX_ATTN_HALVE(16) AX_ATTN_HALVE(8)
                            AX_ATTN_HALVE(4) AX_ATTN_HALVE(2) AX_ATTN_HALVE(1)
      // Gather lanes 0, 32, 64, 96 of each: v16 = [amax x 4 | ssq x 4], so the
      // divides below run at vl = 4 (vfdiv is ~2 cycles an element).
      "vsetvli t0, x0, e32, m2, ta, ma\n\t"
      "vse32.v v16, (%[scr])\n\t"
      "li t1, 128\n\t"
      "vsetivli t0, 8, e32, m1, ta, ma\n\t"
      "vlse32.v v16, (%[scr]), t1\n\t"
      "vsetivli t0, 4, e32, m1, ta, ma\n\t"
      "vslidedown.vi v17, v16, 4\n\t"
      // r = qmax/amax first, so its broadcast's round trip and pass 2 overlap
      // the chain for sx = amax/qmax * rsqrt(ssq/hd + eps) * kf.
      "vfmax.vf v16, v16, %[tiny]\n\t"
      "vfrdiv.vf v18, v16, %[qmax]\n\t"
      "vse32.v v18, (%[scr])\n\t"
      "vfdiv.vf v19, v16, %[qmax]\n\t"
      "vfmv.v.f v20, %[eps]\n\t"
      "vfmacc.vf v20, %[ihd], v17\n\t"
      "vfmul.vf v21, v20, %[half]\n\t"
      "vfrsqrt7.v v22, v20\n\t"
      "vfmul.vv v23, v22, v22\n\t"
      "vfmul.vv v23, v21, v23\n\t"
      "vfrsub.vf v23, v23, %[c15]\n\t"
      "vfmul.vv v22, v22, v23\n\t"
      "vfmul.vv v23, v22, v22\n\t"
      "vfmul.vv v23, v21, v23\n\t"
      "vfrsub.vf v23, v23, %[c15]\n\t"
      "vfmul.vv v22, v22, v23\n\t"
      "vfmul.vv v19, v19, v22\n\t"
      "vfmul.vf v19, v19, %[kf]\n\t"
      "addi t1, %[scr], 16\n\t"
      "vse32.v v19, (t1)\n\t"
      // Broadcast back with zero-stride segment loads: field k of each is row
      // k's value. r goes to v16-v19, one row's register each; sx to v20-v23,
      // merged in pairs into the 4 x 64 the scale rows want.
      "vsetvli t0, x0, e32, m1, ta, ma\n\t"
      "vlsseg4e32.v v16, (%[scr]), x0\n\t"
      "vfmul.vv v8, v8, v16\n\t"
      "vfmul.vv v9, v9, v16\n\t"
      "vfmul.vv v10, v10, v17\n\t"
      "vfmul.vv v11, v11, v17\n\t"
      "vfmul.vv v12, v12, v18\n\t"
      "vfmul.vv v13, v13, v18\n\t"
      "vfmul.vv v14, v14, v19\n\t"
      "vfmul.vv v15, v15, v19\n\t"
      "vlsseg4e32.v v20, (t1), x0\n\t"
      "vsetvli t0, x0, e16, m4, ta, ma\n\t"
      "vfncvt.x.f.w v16, v8\n\t"
      "vsetvli t0, %[vl], e8, m2, ta, ma\n\t"
      "vnsrl.wi v24, v16, 0\n\t"
      "vse8.v v24, (%[out])\n\t"
      "vsetvli t0, x0, e32, m1, ta, ma\n\t"
      "vmv1r.v v0, v7\n\t"
      "vmerge.vvm v26, v20, v21, v0\n\t"
      "vmerge.vvm v27, v22, v23, v0\n\t"
      "vsetvli t0, %[svl], e32, m2, ta, ma\n\t"
      "vse32.v v26, (%[sd])\n\t"
      :
      : [yb] "r"(yb), [scr] "r"(yb + 64), [ss] "r"(ss), [out] "r"(out), [sd] "r"(sd), [vl] "r"(nr * 256),
      [vlb] "r"(nr > 2 ? nr * 256 - 512 : 0), [svl] "r"(nr * 64), [one] "f"(one), [tiny] "f"(1e-30f),
      [qmax] "f"(qmaxf), [eps] "f"(eps), [ihd] "f"(inv_hd), [half] "f"(0.5f), [c15] "f"(1.5f), [kf] "f"(kf)
      : AX_AHQ8_CLOBBER, "vl", "vtype");
}

// Per-CHANNEL symmetric int8, for V. Unlike pass 2's per-row scale this one is CALIBRATED
// offline, so a value can land outside the int8 range and the clamp is load-bearing --
// clamping the float before the convert matches np.clip(np.rint(.)) on both signs.
// V is quantized about MU rather than zero. That is a change of BASIS, not an estimate:
// the read side reconstructs P@V = P@(Vq*sv) + (sum p)*mu, so the identity is exact for any
// mu at all -- mu = 0 is simply the uncentred case. A poor mu costs grid efficiency, never
// correctness, which is what makes it safe to fix once before the first token is written
// (V is quantized as it is cached, so nothing that must TRACK the data could live here).
//
// It buys conditioning, not accuracy: centring is worth ~0.1% on its own, but it shrinks
// 255-level P's correction term 128*s*sum_j V from one that dominates s*(q@V) to one
// comparable with it, so float18 stops eating a third of that gain (72-79% -> 84-121% of
// the exact-arithmetic ceiling). See the bit-plane note in axq_sdpa.py for the alternative
// that was rejected on L1 grounds.
//
// Four tokens of one head at a time, rows v, v + w, ... (nr of them, hd = 256): the codes
// of consecutive tokens are contiguous, so this is one m8 pass. mu and rs come replicated.
static inline void
ax_quant_percol(const float *__restrict v, uint64_t w, uint64_t nr,
    vfloat32m8_t rs, vfloat32m8_t mu, int8_t *__restrict out, float qmaxf)
{
  size_t vl = nr * 256;
  vfloat32m8_t x = __riscv_vcreate_v_f32m2_f32m8(__riscv_vle32_v_f32m2(v, 256),
      __riscv_vle32_v_f32m2(v + (nr > 1) * w, 256),
      __riscv_vle32_v_f32m2(v + (nr > 2) * 2 * w, 256),
      __riscv_vle32_v_f32m2(v + (nr > 3) * 3 * w, 256));
  vfloat32m8_t z = __riscv_vfmul_vv_f32m8(__riscv_vfsub_vv_f32m8(x, mu, vl), rs, vl);
  z = __riscv_vfmin_vf_f32m8(__riscv_vfmax_vf_f32m8(z, -qmaxf - 1.0f, vl), qmaxf, vl);
  __riscv_vse8_v_i8m2(
      out, __riscv_vncvt_x_x_w_i8m2(__riscv_vfncvt_x_f_w_i16m4(z, vl), vl), vl);
}
#endif // AX_ATTN_PREP_HELPERS

// The inputs are L1 copies. Reading the projection from DDR instead made the attention layer
// flip between two outputs on 13-20 of every 20 runs at chunk 16, against 0 of 80 once
// staged; L1 is not cached, so the copies need no cache maintenance.
static int
rvv_axq_attn_prep(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t qkv, qg, kg, cs, sn, vrs, vmu, qo, qs, ko, ks, vo, tmp;
  ctx->api->get_dltensor_arg(ctx, 0, &qkv);
  ctx->api->get_dltensor_arg(ctx, 1, &qg);
  ctx->api->get_dltensor_arg(ctx, 2, &kg);
  ctx->api->get_dltensor_arg(ctx, 3, &cs);
  ctx->api->get_dltensor_arg(ctx, 4, &sn);
  ctx->api->get_dltensor_arg(ctx, 5, &vrs);
  ctx->api->get_dltensor_arg(ctx, 6, &vmu);
  ctx->api->get_dltensor_arg(ctx, 7, &qo);
  ctx->api->get_dltensor_arg(ctx, 8, &qs);
  ctx->api->get_dltensor_arg(ctx, 9, &ko);
  ctx->api->get_dltensor_arg(ctx, 10, &ks);
  ctx->api->get_dltensor_arg(ctx, 11, &vo);
  ctx->api->get_dltensor_arg(ctx, 12, &tmp);
  uint64_t num_q = ctx->api->get_uint64_arg(ctx, 13);
  uint64_t num_kv = ctx->api->get_uint64_arg(ctx, 14);
  uint64_t rot = ctx->api->get_uint64_arg(ctx, 15);
  uint64_t qmax = ctx->api->get_uint64_arg(ctx, 16);
  float eps = ax_bits_to_f32((uint32_t) ctx->api->get_uint64_arg(ctx, 17));
  float kfold = ax_bits_to_f32((uint32_t) ctx->api->get_uint64_arg(ctx, 18));

  const uint64_t hd = (uint64_t) qo.shape[qo.ndim - 1];
  const uint64_t tok = (uint64_t) qkv.shape[qkv.ndim - 2];
  const uint64_t w = (uint64_t) qkv.shape[qkv.ndim - 1];
  const uint64_t swide = (uint64_t) qs.shape[qs.ndim - 1];
  // The stage is COMPACT -- the caller copies only q, k and v, leaving the gate
  // behind in DDR -- so the key heads start straight after the query heads.
  const uint64_t k_base = num_q * hd;
  const uint64_t v_base = k_base + num_kv * hd;
  if (hd != 256 || swide != 64 || rot > hd || v_base + num_kv * hd != w)
    return 1;

  const float *qkvd = (const float *) qkv.data;
  float *yb = (float *) tmp.data; // four gamma-multiplied, roped rows
  float *ss = yb + 4 * hd + 64; // their sum-of-squares halves, past the butterfly's
                                // scratch, which overlays yb from yb + 64
  const float qmaxf = (float) qmax;
  // Hoisted: a scalar divide costs hundreds of cycles and must not sit in the row loop.
  const float inv_hd = 1.0f / (float) hd;

  // Rows are taken four at a time in OUTPUT order, (head, token): four tokens
  // of a head in a prefill chunk, four heads at decode, and their int8 codes
  // and scales are then contiguous.
  for (int is_k = 0; is_k < 2; is_k++) {
    const uint64_t rows = (is_k ? num_kv : num_q) * tok;
    const float *g = (const float *) (is_k ? kg.data : qg.data);
    for (uint64_t o = 0, t = 0, h = 0; o < rows; o += 4) {
      const uint64_t nr = rows - o < 4 ? rows - o : 4;
      vfloat32m2_t gv = __riscv_vle32_v_f32m2(g, hd);
      for (uint64_t r = 0; r < nr; r++) {
        const float *x = qkvd + t * w + (is_k ? k_base : 0) + h * hd;
        vfloat32m2_t xv = __riscv_vle32_v_f32m2(x, hd);
        vfloat32m2_t y = __riscv_vfmul_vv_f32m2(xv, gv, hd);
        __riscv_vse32_v_f32m2(yb + r * hd,
            ax_rope(y, (const float *) cs.data + t * rot,
                (const float *) sn.data + t * rot, rot),
            hd);
        // mean(x^2) is over the RAW row, before gamma -- RMSNorm normalises x, not
        // x*gamma. Its first halving (j, j+128) is the same as ax_ahq8_sumsq's.
        vfloat32m2_t x2 = __riscv_vfmul_vv_f32m2(xv, xv, hd);
        __riscv_vse32_v_f32m1(ss + r * 128,
            __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m2_f32m1(x2, 0),
                __riscv_vget_v_f32m2_f32m1(x2, 1), 128),
            128);
        if (++t == tok)
          t = 0, h++;
      }
      // The int8 codes never see the normalisation -- only the scale does. k also
      // carries the qk scale, log2(e) and the unnormalised Hadamard's 1/256, so
      // axq_sdpa consumes it with no further multiply. The scale is BROADCAST across
      // the PWORD: every consumer is a DPU elementwise op, which multiplies a whole PWORD.
      ax_attn_rows(yb, ss, (int8_t *) (is_k ? ko.data : qo.data) + o * hd,
          (float *) (is_k ? ks.data : qs.data) + o * swide, nr, qmaxf, inv_hd,
          eps, is_k ? kfold : 1.0f);
    }
  }
  for (uint64_t h = 0; h < num_kv; h++) {
    vfloat32m2_t rs = __riscv_vle32_v_f32m2((const float *) vrs.data, hd);
    vfloat32m2_t mu = __riscv_vle32_v_f32m2((const float *) vmu.data + h * hd, hd);
    for (uint64_t t = 0; t < tok; t += 4)
      ax_quant_percol(qkvd + t * w + v_base + h * hd, w, tok - t < 4 ? tok - t : 4,
          __riscv_vcreate_v_f32m2_f32m8(rs, rs, rs, rs),
          __riscv_vcreate_v_f32m2_f32m8(mu, mu, mu, mu),
          (int8_t *) vo.data + (h * tok + t) * hd, qmaxf);
  }
  return 0;
}
