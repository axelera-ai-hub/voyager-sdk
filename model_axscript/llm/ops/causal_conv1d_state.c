//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Write a depthwise conv's carried window from the last K-1 REAL timesteps.
//
//     xe    ADDRESS -- (b, km1 + t, row) float32, [halo (K-1) ++ this call's input]
//     st    ADDRESS -- (b, km1, row) float32, DDR destination for the new window (by DMA)
//     mask  ADDRESS -- float32, one entry per input slot, 1.0 where the slot is a real token
//     b, km1, t, row  UINT64 (compile-time); row = C_blocks * PWORD floats per timestep
//
// WHY THIS EXISTS. causal_conv1d writes its state with atomic.copy from xe[t : t+km1] --
// the last K-1 SLOTS of the compiled chunk, which is only the last K-1 TOKENS when the
// chunk is full. Chunked prefill pads its final chunk, and the host worked around that by
// replaying the last K-1 real embeddings into the trailing slots (conv_window_replay).
//
// That works for the FIRST layer and cannot work for any other. The replayed slots sit
// past the live length, so token_mask marks them padding and the mixer emits MASKED
// outputs there; the next layer's window is written from those outputs, so it inherits
// masked garbage. Measured on Qwen3.5-0.8B: layer 1's conv state lands 1.01e-01 from the
// decode reference against 7.4e-03 for a full chunk, and widening the replay saturates at
// 9.6e-02 because the fault is the masking, not the window length. Sourcing the window at
// the runtime offset instead gives 6.3e-03 -- at or below the full-chunk figure -- and
// makes the replay irrelevant.
//
// xe already carries the K-1 halo, so xe[n_real : n_real+km1] is exactly inputs
// [n_real-km1, n_real) and reaches back into the previous window when n_real < km1. That
// is the correct behaviour there too, and it is the one case the host replay can never
// express: its destination would overlap live tokens.
//
// n_real == t reduces to xe[t : t+km1], so a full chunk is bit-identical to the
// atomic.copy this replaces.
//
// The read is from DDR rather than a staged L1 copy because the source offset is a
// runtime value: staging would have to bring the whole (km1+t) extent across, which is
// the L1 budget for a realistic chunk. The volume here is km1 rows -- 72 KB per layer at
// Qwen3.5-0.8B -- and kernel_source's wrapper evicts the D-cache before entry, which is
// what makes a DDR read safe against the DMA that filled xe.

static int
rvv_conv_state_update(cfunc_ctx_t *ctx)
{
  const float *xe = (const float *) ctx->api->get_address_arg(ctx, 0);
  float *st = (float *) ctx->api->get_address_arg(ctx, 1);
  const float *mask = (const float *) ctx->api->get_address_arg(ctx, 2);
  const uint64_t b = ctx->api->get_uint64_arg(ctx, 3);
  const uint64_t km1 = ctx->api->get_uint64_arg(ctx, 4);
  const uint64_t t = ctx->api->get_uint64_arg(ctx, 5);
  const uint64_t row = ctx->api->get_uint64_arg(ctx, 6);

  if (km1 == 0 || row == 0)
    return 1;

  uint64_t n_real = 0;
  for (uint64_t i = 0; i < t; i++)
    n_real += (mask[i] != 0.0f);
  // CLAMP rather than error: the mask is a runtime operand, so validate() cannot bound
  // it at trace time, and a non-zero return here does not fail gracefully.
  if (n_real > t)
    n_real = t;

  for (uint64_t bi = 0; bi < b; bi++) {
    if (ax_dma_copy(st + bi * km1 * row, xe + (bi * (km1 + t) + n_real) * row,
            km1 * row * sizeof(float)))
      return 1;
  }
  return 0;
}
