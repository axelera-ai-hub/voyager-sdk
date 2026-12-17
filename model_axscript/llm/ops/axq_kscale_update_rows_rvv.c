//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// llm.axq_kscale_update_rvv over a batch of independent rows (see
// _axq_kscale.c), one more argument:
//
//     per_lane  UINT64  slabs (kv heads) per batch row: slab h writes at lane
//                       h / per_lane of seq_pos, its row's own position

static int
rvv_axq_kscale_update_rows(cfunc_ctx_t *ctx)
{
  return ax_kscale(ctx, ctx->api->get_uint64_arg(ctx, 8));
}
