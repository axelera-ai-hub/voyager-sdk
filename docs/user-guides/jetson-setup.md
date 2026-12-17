---
title: "NVIDIA Jetson Setup"
---
# NVIDIA Jetson Setup

The Voyager SDK needs DMABUF heaps (`/dev/dma_heap/system`). The stock NVIDIA
Jetson Linux (L4T) kernel does not enable them, so on a Jetson you first build
and install a kernel that does. Do this **before** you [install the SDK](sdk-install.md):
the Axelera driver is built against the running kernel.

The script [`tools/jetson/axl-jetson-kernel.sh`](../../tools/jetson/axl-jetson-kernel.sh)
does it for you. It builds a kernel with:

- DMABUF heaps enabled (`CONFIG_DMABUF_HEAPS`, system + CMA heaps, sync file)
- a longer PCIe link-up wait (`LINK_WAIT_MAX_RETRIES` 10 -> 50), so the card is found at boot

## Steps

Run on the Jetson, as a normal user with sudo rights:

```bash
cd voyager-sdk
./tools/jetson/axl-jetson-kernel.sh --check   # is DMABUF already enabled?
./tools/jetson/axl-jetson-kernel.sh           # download sources, build, install, set as default
sync && sudo reboot
./tools/jetson/axl-jetson-kernel.sh --check   # expect: RESULT: DMABUF heaps ENABLED
```

Then install the SDK as usual, see [Install the SDK](sdk-install.md).

Good to know:

- The build takes about an hour and needs about 15 GB free in the work directory
  (`--workdir`, default `~/axl-jetson-kernel`). It needs internet to download the
  NVIDIA kernel sources (or pass `--sources FILE` with a local `public_sources.tbz2`).
- The script never reboots. You type the sudo password once at the start.
- It follows the Jetson Linux release on the board (read from `/etc/nv_tegra_release`),
  so it is not tied to one L4T version. Tested on R39.2 (JetPack 7.2) and R36.4.3.
- The stock kernel is not touched. To go back, pick `primary` from the boot menu, or
  restore the `/boot/extlinux/extlinux.conf.bak-*` backup.

## After updating JetPack

`sudo apt install nvidia-jetpack` sets the stock kernel as the default again.
Select the Axelera kernel again with:

```bash
./tools/jetson/axl-jetson-kernel.sh --set-default
```
