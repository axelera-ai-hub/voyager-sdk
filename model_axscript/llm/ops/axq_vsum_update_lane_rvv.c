//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// llm.axq_vsum_update_rvv for ONE row of a batch of independent sequences (see
// _axq_vsum.c), one more argument:
//
//     lane  UINT64  the row: its position is lane `lane` of seq_pos, the lane
//                   update_kv_cache writes that row's V at

static int
rvv_axq_vsum_update_lane(cfunc_ctx_t *ctx)
{
  return ax_vsum(ctx, 0, 0, ctx->api->get_uint64_arg(ctx, 8));
}
