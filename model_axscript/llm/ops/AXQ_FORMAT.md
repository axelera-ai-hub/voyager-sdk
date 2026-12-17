# AxQ — Axelera quantisation formats for Europa

A family of weight formats sharing one encoder, one unpack kernel shape and one activation
path. This is the format specification: structure, constraints and the rules a policy has
to obey. Measured results for a particular model, and the policy that produced them, live
with that model — see `models/qwen3_8/qwen3_8.py`.

Figures here are relative Frobenius error against bf16 unless stated otherwise, meaned
over 13 real tensors spanning kurtosis 3.1–28.3.

## Naming

    AxQ<bits>[_H][_S]

| suffix | meaning |
|---|---|
| *(none)* | plain: quantise the weights as they are |
| `_H` | **H**adamard rotation along K, host-side on the weights and at runtime on the activations |
| `_S` | **S**moothQuant: a per-input-channel scale folded into the weights, its reciprocal into the activations |
| `_HS` | both, in that order — **`_S` is applied BEFORE `_H`**, since the rotation mixes channels and a per-channel scale afterwards means nothing |

`_H` is effectively mandatory: it is what makes every tensor quantise alike, and every tier
accuracy below assumes it.

## The three tiers

| tier | quant | scale code | bpw | weight err | displaces |
|---|---|---|---:|---:|---|
| **AxQ4** | int4, sym | 4-bit per 8 weights | **4.50** | **6.66%** | Q4_K (7.40%), IQ4_XS (9.77%) |
| **AxQ6** | int5, sym | 3-bit per 4 weights | **5.75** | **3.07%** | Q5_K (3.75%) |
| **AxQ8** | int8, sym | none | **8.00** | **0.89%** | Q6_K (1.87%), Q8_0 (0.55%) |

All three carry **one fp16 scale per output channel** and nothing else. The spread within
a tier is small — AxQ4 spans 6.36–6.77% across those 13 tensors — and that narrowness,
not the mean, is what the rotation buys.

## Common structure

Weights are `(K, N)`; K is the reduction axis, reduced down each column.

    w[k][n]  ~=  S[n] * (q[k][n] * c[n][j(k)])

* `q` — the quant, int4/int5/int8, **symmetric**: no min term, so no offset fold and no
  activation-side correction.
* `c` — a small **integer** code shared by a run of consecutive k. It subdivides the
  reduction axis while `q*c` stays an int8, so the MVM sees one operand.
* `S` — one fp16 per output channel, **constant along K** so it factors out of the sum.

**The binding constraint is `max|q| * max|c| <= 127`**, because `q*c` must be an int8. That
is why a 4-bit code forces int4 (`8*15 = 120`), why int5 caps the code at 3 bits
(`16*7 = 112`), and why AxQ8 has no code at all.

**Codes are packed** — two 4-bit codes per byte. The device recovers `16*c` with a single
nibble extract, since `(cp & 0xF0) == c_hi*16` is exactly the operand `vmulhsu` wants.
Packing is free: 32.2 ns/KiB against 33.0 for byte-wide codes, *and* 10% less DDR.

### Activations — always AxQ8-shaped

int8, rotated by the **same** block as the weights, with **one scale per row**, computed at
runtime. The per-row scale is what collapses the matmul to a single accumulation:

    y[m][n] = sx[m] * S[n] * sum_k xq[m][k] * wq[k][n]

Both scales sit outside the sum, so the whole reduction is one int32 accumulation over all
of K, scaled once. A per-256 activation scale instead forces the MVM to emit a partial
every 256 inputs and the DPU to scale each — 16x the stream and DPU traffic at K=4096.
This is the one place the design deliberately diverges from llama.cpp, which quantises
activations per-256 (Q8_K) and therefore never needs `_S`.

### Normalization — do not drop this

The device Hadamard is **unnormalised** (±1 entries); the host rotation is orthonormal, so
the product overshoots by the block size — 16 for a 256-block. Fold `1/16` into `S` at pack
time or into the DPU row scale.

## Rotation (`_H`)

Applied along K in blocks. **Use the largest of 256 / 128 / 64 that divides K**, and pad
a K that divides none of them.

| | H64 | H128 | H256 | none |
|---|---:|---:|---:|---:|
| weight, kurtosis 3 | 3.08% | 3.07% | 3.07% | 3.15% |
| weight, kurtosis 10 | 3.40% | 3.21% | 3.08% | 13.23% |
| **activation, 100x outlier** | 0.875% | 0.647% | **0.464%** | 1.197% |

Weights barely care which block; **activations decide it**, because a rotation only
neutralises an outlier if it spans the *scale* block, and the activation scale is per-row.

**What rotation buys** is uniformity, not headroom. Unrotated, AxQ4 error spans
6.84–13.50% across tensors and tracks kurtosis; rotated it spans 6.36–6.77% and does not.
**Consequence: allocate bits by SENSITIVITY, not by weight distribution** — the opposite of
GGUF's `_M` variants, which exist to give outlier-heavy tensors more bits.

The corollary holds for WEIGHTS: `_H` earns its place there only where the quantiser is
coarse or the tensor is heavy-tailed, and on a near-Gaussian weight tensor at int8 it is
worth hundredths of a point.

It does **not** carry over to activations, where the rotation keeps paying at int8. What
governs it there is how much ground the single per-row scale has to cover: across a full
hidden dimension a lone absmax is easily set by one outlier channel, and rotating first is
worth ~1.3% of perplexity even at AxQ8. Across a single attention head's 256 channels there
is far less for it to fix, and it measures as nothing. Judge `_H` on the activation side by
the length and heterogeneity of the row its scale spans, not by the tier.

## SmoothQuant (`_S`)

A per-input-channel scale `s`, folded into the weights offline and applied to activations
as `1/s`; exact because `(x/s)·(w·s) = x·w`. Free where a layernorm precedes and its gamma
can absorb it; otherwise `act_had_quant_i8_rvv` applies it for **105 cycles/row (~2%)**.

It fixes one specific exposure: a *large activation multiplying a small weight column*. The
weight step is set by the block's RMS, so a column much smaller than its neighbours is
quantised ~7x too coarsely, and a dominant activation there turns that into output error.
On an adversarial case: **31.4% → 1.74%**.

Four rules govern its use.

* **`_S` is a property of a GROUP, not of a tensor** — and so is `_H`. The linears fed by
  one activation share it, and the device prepares that activation once (smoothed, rotated,
  quantised) and hands the same int8 to all of them. Splitting either suffix across a group
  would need two differently-prepared copies of it — so a policy that does it is not
  slightly worse, it is unrunnable. Where a group spans tiers, the whole group follows its
  coarsest member. `axq.validate_groups` enforces both, and `_H` needs the guard as much as
  `_S`: a per-site rotation policy is a reasonable thing to want, since the rotation
  dominates the activation path's cost.
* **It belongs on the coarse tier only.** Per tier, `_S` gains ~0.6 perplexity at AxQ4,
  *costs* ~0.2 at AxQ6, and is within noise at AxQ8. The rule is measured; the natural
  explanation — that `_S` spends weight accuracy to buy activation accuracy, and so only
  pays where the weight step is coarse — does not survive it, since that predicts a
  monotonic trend and AxQ6 is the worst case. Unexplained.
* **Calibration needs outlier channels stable in INDEX**, not in magnitude. Same channel:
  2.08%. Moved: 11.04%. Over-calibrating is free (1.58%); under-calibrating costs. Widening
  a thin calibration set is among the cheapest accuracy available.
* **Weight error cannot see what `_S` does.** It moves relative Frobenius error by
  hundredths of a point while moving perplexity by whole percent, in both directions. Do
  not tune `_S`, or its calibration, against a weight norm.

## The attention interior

There is **no int4 or int5 activation format**. The tiers are weight formats — the code `c`
exists so `q*c` stays an int8 against an int8 activation — and both operands of `Q@K.T` and
`P@V` are activations. So the interior is int8 throughout. What differs per tensor is which
axis its scale lives on, and that follows from which axis each matmul reduces over:

| tensor | scale | rotation | why |
|---|---|---|---|
| `Q` | per row (token × head) | H over head_dim | head_dim IS the reduction axis of `Q@K.T` |
| `K` | per cached token | H over head_dim | same reduction. K is the operand with weight-matmul structure, so it is the one that could later take a sub-8-bit tier |
| `P` (softmax numerator) | per query row | none possible | reduces over the sequence, so a per-row scale is constant along it. Range is [0,1], so the scale is near-fixed |
| `V` | **per head-dim channel** | none useful | also reduces over the sequence, so only a per-OUTPUT-channel scale factors out — a per-token scale would sit inside the sum |

`V` is the one place AxQ's per-row convention does not apply. Rotation must go **after
RoPE**: RoPE's channel pairing does not commute with a Hadamard.

int8 on the interior is free in practice, and `_H` there buys nothing — not because it is
int8, but because each scale spans only one head's channels, which is the activation-side
corollary in *Rotation*.

**The cache, not the interior's accuracy, is what scales.** K and V grow identically and
linearly in context, at `2 * num_kv * head_dim` bytes per token per full-attention layer at
int8. At long context that reaches the same order as the weights themselves, and `K` is the
only half that can take a sub-8-bit tier — `P@V`'s reduction over the sequence pins `V`.

## Device implementation

| kernel | what | measured |
|---|---|---|
| `rot_int4_unpack_rvv.c` | AxQ4 unpack, packed codes | 32.2 ns/KiB, 63.6 Gw/s/core, 1.79x over DDR |
| `int5_unpack_rvv.c` | AxQ6 unpack, hand-scheduled | 132 cyc/chunk, 37.3 Gw/s/core, 1.40x over DDR |
| *(none needed)* | AxQ8 — the stored int8 IS the IMC operand | — |
| `act_had_quant_i8_rvv.c` | rotate + per-row int8 quantise | **1.9 ns/element**, +1.3 µs/call |
| `axq4_matmul.py` | AxQ4 × AxQ8 → fp16, single accumulator | 6.57% end-to-end, device adds 0.05% |

**The activation path costs 1.9 ns per element, linear in K.** Measured on one core:
5.30 µs for a single 2048-wide row and 12.80 µs for a 6144-wide one, falling to 4.04 and
11.71 µs/row amortised over a tile. Linear because H256 is always 8 butterfly stages and a
row is just K/256 of them; the constant is ALU-bound, since a plain-ALU `.vv` costs 32
cycles on this core against 16 for a multiplier two-read form. 8 stages x 16 m4 registers
x 32 cycles is 4096 cycles for a 2048-wide row, which is the measurement.

Budget it per SmoothQuant GROUP, not per tensor -- the group's members share one quantised
activation. That is one call per group per layer, so the cost tracks the summed K of a
layer's distinct activation sites. Two levers if it bites: the butterfly can use
`vmacc.vx`/`vnmsac.vx` at 16 cycles instead of `.vv` at 32 (keep the `1` opaque or GCC
folds it back to `vsub`), and `_H` can be dropped per site where the row its scale spans is
short and homogeneous (see the corollary in *Rotation*), leaving a much cheaper bare
absmax-and-quantise.

**AxQ6's fifth bit rides a mask.** It is stored pre-transposed into RVV mask layout, so
`vlm.v` loads it with no extraction and one masked `vnmsac.vx` applies it, reusing the
`16c` already in a register. Packing 5-bit fields 8-per-5-bytes instead would roughly
triple the extract cost. This is why int5 is the last tier where an extra bit is nearly
free — a *sixth* bit is a 2-bit field needing an extract, a second multiply and an add,
which would put the kernel under its own DDR bound.

## Mapping from GGUF

| from | to | why |
|---|---|---|
| Q4_K, IQ4_XS, IQ4_NL, Q3_K, IQ3_S | **AxQ4_H** | same or fewer bits, better error |
| Q5_K | **AxQ6_H** | +0.25 bpw, 3.75% → 3.08% |
| Q6_K | **AxQ8_H** | 1.87% → 0.87%. AxQ6 would be 3.08% — a regression on tensors the recipe deliberately promoted |
| Q8_0 | **AxQ8_H** | 0.55% → 0.87%, negligible volume |

Translate the *roles* a GGUF recipe promotes, not its per-layer picks: those are
imatrix-driven and largely react to how heavy-tailed each tensor is, which is exactly the
signal `_H` removes.

An embedding table is not a matmul and is not covered by the tiers' matmul contract — no
reduction axis for `S` to factor out of, no activation carrying a matching rotation. It can
still be stored in a tier's bit layout with one scale per row and no `_H`, but that is
storage, not the format.

## Measuring a policy before it is compiled

`llm/axq.py` is the torch mirror of everything above: the same encoder, on CPU, quantize-
dequantizing a model in place so a policy can be scored end to end. `AxQLinear` subclasses
`QuantLinear`, so SmoothQuant grouping, calibration and the rest of `quant.py` drive it
unchanged. AxQ4 comes out bit-identical to `rot_int4_rvv`'s numpy encoder; AxQ6 differs
only on scale blocks where two codes tie at exactly equal MSE.

    python -m model_axscript.llm.evaluation.axq_eval all --repo-id <repo> --work <dir>

## Caveats

* Accuracy here is **weight-space relative Frobenius error**, `||Ŵ−W||/||W||`, unweighted
  and unrelated to task metrics. Perplexity figures for a specific model live with that
  model; they come from one corpus and one window, so they compare policies rather than
  measure quality in absolute terms.
* GGUF-side comparisons use round-to-nearest reconstructions of each format's structure.
  Real Q4_K measured 0.2 pts *better* than the proxy, so the "displaces" column is mildly
  pessimistic throughout.
* Encoders are RTN with an MSE scale search. GPTQ-style error feedback is untried and would
  likely close part of the remaining gap to fp16.
* The encoder is **not idempotent**: a reconstruction lies on more than one `(S, c)` grid,
  so re-encoding one finds a different grid and loses a little more. Device streams must be
  derived from the original weight.
* `axq4_matmul`'s `emulate()` is an empty stub, so emulation runs silently produce zeros. It
  also has none of the production matmul's machinery — multicore N-sharding, the
  N-concatenated fused variant, the DDR/DDR1 `matrix_b1` split, the fused LUT activation.
  Adding the per-row scale to `QuantizedMatMulActivation` instead would inherit all of them.
* No AxQ6 or AxQ8 matmul op exists yet — only the AxQ4 one.
