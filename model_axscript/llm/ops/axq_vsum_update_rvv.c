//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// llm.axq_vsum_update_rvv: see _axq_vsum.c.

static int
rvv_axq_vsum_update(cfunc_ctx_t *ctx)
{
  return ax_vsum(ctx, 0, 0, 0);
}
