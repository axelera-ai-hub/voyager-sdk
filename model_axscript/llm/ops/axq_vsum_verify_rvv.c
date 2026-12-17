//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// llm.axq_vsum_update_rvv over a verify's rows (see _axq_vsum.c), two more arguments:
//
//     undo  (n_upd, kv_heads, hd)  i32  -- in place
//     slot  ADDRESS                i32  -- the previous call's first dropped row, -1 none

static int
rvv_axq_vsum_verify(cfunc_ctx_t *ctx)
{
  cfunc_dltensor_t undo;
  ctx->api->get_dltensor_arg(ctx, 8, &undo);
  int32_t slot = *(const int32_t *) ctx->api->get_address_arg(ctx, 9);
  if (slot >= (int32_t) undo.shape[0])
    return 1; // a row the table does not have
  return ax_vsum(ctx, (int32_t *) undo.data, slot, 0);
}
