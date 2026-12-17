//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// Re-points slot pools at expert e; pools found by index via a run-time-checked ctx mirror.

// clang-format off
#ifndef MOE_POOL_REBASE_C@CORE@
#define MOE_POOL_REBASE_C@CORE@
// clang-format on

#ifndef MOE_POOL_REBASE_COMMON
#define MOE_POOL_REBASE_COMMON
extern void dcache_invalidate_buffer(const void *addr, size_t size);

#define MOE_REBASE_ARGS 10
#define MOE_REBASE_MAX_PAIRS 2

// Mirror of cfunc_handler.c's cfunc_ctx_internal_t: only these four fields, in this order.
typedef struct {
  const cfunc_arg_value_t *args;
  size_t arg_count;
  const uint8_t *arg_types;
  int error;
} moe_cfunc_ctx_internal_t;

// No DLTENSOR among them, so args[] is indexed by argument rather than by slot.
static int
moe_rebase_arg_is_address(size_t i)
{
  return i < 1 || (i >= 4 && (i - 4) % 3 != 2);
}

// An enabled, offset-0 reference into the pool table `pools`; compared to `api` if given.
static int
moe_rebase_pool(const moe_cfunc_ctx_internal_t *in, size_t i, uintptr_t api,
    int check_api, uint32_t *idx, const mempool_t *pools)
{
  const mempool_address_t a = in->args[i].as_mempool_addr;
  // (idx is 8 bits; the slot-0 check below catches a table this index does not belong to)
  if (a.enabled != 1 || a.offset != 0 || pools == 0) {
    LOG_ERR("moe_pool_rebase: argument %u is not a pool base (enabled %u idx %u offset %lu)",
        (unsigned) i, (unsigned) a.enabled, (unsigned) a.idx, (unsigned long) a.offset);
    return 1;
  }
  if (check_api && api != pools[a.idx].addr) {
    LOG_ERR("moe_pool_rebase: argument %u: call-context mirror disagrees with the API",
        (unsigned) i);
    return 1;
  }
  *idx = a.idx;
  return 0;
}

static int __attribute__((noinline))
moe_pool_rebase_with(cfunc_ctx_t *ctx, mempool_t *pools)
{
  const moe_cfunc_ctx_internal_t *in = (const moe_cfunc_ctx_internal_t *) ctx->_internal;
  // Layout self-check, part 1: the mirror sees this function's argument count and types.
  if (in->arg_count != MOE_REBASE_ARGS) {
    LOG_ERR("moe_pool_rebase: call-context mirror sees %lu arguments, expected %lu",
        (unsigned long) in->arg_count, (unsigned long) MOE_REBASE_ARGS);
    return 1;
  }
  for (size_t i = 0; i < MOE_REBASE_ARGS; i++) {
    uint8_t want = moe_rebase_arg_is_address(i) ? CFUNC_ARG_TYPE_ADDRESS : CFUNC_ARG_TYPE_UINT64;
    if (in->arg_types[i] != want) {
      LOG_ERR("moe_pool_rebase: argument %u has type %u, expected %u",
          (unsigned) i, (unsigned) in->arg_types[i], (unsigned) want);
      return 1;
    }
  }
  const int32_t *ids = (const int32_t *) ctx->api->get_address_arg(ctx, 0);
  uint64_t pos = in->args[1].as_uint64;
  uint64_t n_experts = in->args[2].as_uint64;
  uint64_t npairs = in->args[3].as_uint64;
  // Part 2: the mirrored scalars agree with the API, and so does pair 0's slot address.
  if (npairs != ctx->api->get_uint64_arg(ctx, 3) || npairs == 0 || npairs > MOE_REBASE_MAX_PAIRS) {
    LOG_ERR("moe_pool_rebase: bad pair count %lu", (unsigned long) npairs);
    return 1;
  }
  uintptr_t api_slot0 = (uintptr_t) ctx->api->get_address_arg(ctx, 4);
  if (ctx->api->has_error(ctx))
    return 1;

  dcache_invalidate_buffer(ids + pos, sizeof(int32_t));
  int32_t e = *(const volatile int32_t *) (ids + pos);
  if (e < 0 || (uint64_t) e >= n_experts) {
    LOG_ERR("moe_pool_rebase: expert id %d out of range [0, %lu)", e,
        (unsigned long) n_experts);
    return 1;
  }

  uint32_t slot_idx[MOE_REBASE_MAX_PAIRS];
  uintptr_t base[MOE_REBASE_MAX_PAIRS];
  // Check every pair before touching any pool: a failed call leaves the table as it was.
  for (uint64_t q = 0; q < npairs; q++) {
    uint32_t s, t;
    if (moe_rebase_pool(in, 4 + 3 * q, api_slot0, q == 0, &s, pools))
      return 1;
    if (moe_rebase_pool(in, 5 + 3 * q, 0, 0, &t, pools))
      return 1;
    uint64_t slab = in->args[6 + 3 * q].as_uint64;
    const mempool_t *tp = &pools[t];
    // DDR pools are argument pools (re-written per launch); names are checked at compile time.
    if (s == t) {
      LOG_ERR("moe_pool_rebase: pair %lu: the slot is its own table (pool %u)",
          (unsigned long) q, s);
      return 1;
    }
    if ((uint64_t) (e + 1) * slab > tp->size) {
      LOG_ERR("moe_pool_rebase: pair %lu: expert %d slab %lu outside the pools",
          (unsigned long) q, e, (unsigned long) slab);
      return 1;
    }
    slot_idx[q] = s;
    base[q] = tp->addr + (uint64_t) e * slab;
  }
  // Write-only: every CPU read of the pool table misses (~0.5-1 us a line).
  for (uint64_t q = 0; q < npairs; q++)
    pools[slot_idx[q]].addr = base[q];
  return 0;
}

#endif // MOE_POOL_REBASE_COMMON

// clang-format off
static int moe_pool_rebase_c@CORE@(cfunc_ctx_t *ctx)
{
  return moe_pool_rebase_with(ctx, @KERNEL@_mempools);
}
// clang-format on

#endif // MOE_POOL_REBASE_C@CORE@
