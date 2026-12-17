//
// Copyright Axelera AI, 2026
// SPDX-License-Identifier: Apache-2.0
//
// A kernel's own DDR loads/stores run ~0.1 GB/s (D-cache misses), so copy on HP DMA 0.

#ifndef AX_DMA_COMMON
#define AX_DMA_COMMON
#include <dma.h>
#include <module.h>

static int
ax_dma_copy(void *dst, const void *src, uint64_t bytes)
{
  dma_command_t cmd = {
    .command_format = DMA_FMT_ONE_DIM,
    .config = 0,
    .triggers = 0,
    .payload.one_dim = { .tran_size = 0,
        .src_xaddrinc = 1,
        .dst_xaddrinc = 1,
        .xtype = 1,
        .src_burstlen = 63,
        .dst_burstlen = 63,
        .src_osr_lmt = 31,
        .dst_osr_lmt = 31,
        .enable = 1 },
  };
  cmd.payload.one_dim.src_xbytesize = bytes;
  cmd.payload.one_dim.dst_xbytesize = bytes;
  cmd.payload.one_dim.src_address = (uintptr_t) src;
  cmd.payload.one_dim.dst_address = (uintptr_t) dst;
  if (module_ctrl_load_command(MODULE_ID_HP_DMA_0, 0, &cmd, NULL, NULL) != MODULE_STATUS_OK)
    return 1;
  return module_poll_idle(MODULE_ID_HP_DMA_0) != MODULE_STATUS_OK;
}
#endif
