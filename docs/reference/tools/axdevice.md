---
title: "axdevice"
---
# axdevice — Device Detection and Configuration

The `axdevice` tool lists and configures all Axelera [AIPU](../../glossary.md#aipu) devices installed in your system. It is the first tool you should run after installation to confirm your hardware is detected.

## Quick reference

```bash
# List all devices
axdevice

# Target a specific device
axdevice -d0
axdevice -dmetis-0-3-0

# Show the kernel driver status, or install the driver
axdevice driver
axdevice driver --install

# Generate a support report
axdevice --report
```

## What the output means

```
Device 0: metis-0-1-0 130p 4GiB flver=1.3.0 bcver=1.4 clock=800MHz
```

| Field | Meaning |
|-------|---------|
| `Device 0` | Device index — use this with `-d0` to target it |
| `metis-0-1-0` | Device name — the AIPU generation (`metis` or `europa`) and the PCIe bus of the card (the card at PCIe address `0000:2c:00.0` is `metis-0-2c-0`). A Europa card is listed as, for example, `europa-0-2-0` |
| `130p` | Board model — `110m`, `113m`, `111c`, `130p`, `part of 150p`, `232p`, `pcie` for the legacy 1-chip PCIe card, or `metis-chip-down` for a customer board design around the Metis chip. A `113m` additionally shows its temperature grade (`std`) after the memory size |
| `4GiB` | On-device DDR memory |
| `flver=1.3.0` | Firmware loader version |
| `bcver=1.4` | Board controller version. Absent when no board controller is linked to the chip (`150p`, chip-down designs without such a link) |
| `clock=800MHz` | Current clock speed. Shown as a single value when all cores share it, otherwise per core — for example `clock=0-1:800MHz,2-3:400MHz` |
| `power-limit=8W` | Current power limit in Watts (or `off` if no power limit is set). Only shown on boards with the `power-limit` capability (`113m` and the `2xx` product lines today). |

## Options

### Device selection

```bash
axdevice -d <device>
```

Select a specific device by index or name. If omitted, commands apply to all devices.

```bash
axdevice -d1 --set-clock 400        # By index
axdevice -dmetis-0-3-0 --set-clock 400  # By name
```

### Clock speed

```bash
axdevice --set-clock <MHz>
```

Set the clock speed for all cores. Valid values on Metis: **100, 200, 400, 600, 700, 800** (default is 800 MHz). Valid values on Europa: **200, 400, 600, 1200** (default is 1200 MHz).

```bash
axdevice --set-core-clock <core-spec>
```

Set clock speed per core:

```bash
axdevice --set-core-clock 0-1:800,2-3:400   # Cores 0-1 at 800, cores 2-3 at 400
axdevice --set-core-clock 600                # All cores at 600
```

### Power limit

```bash
axdevice --set-power-limit <watts>
```

Set the power limit in watts. When the device detects that it exceeds the limit it restricts power consumption by reducing AI core performance. Pass `off` (or `0`) to disable the limiter. The setting is saved to a config file and restored whenever the device is reconfigured, for example after a reset or reboot; `axdevice config` shows the saved settings and the file location. The current value appears as the `power-limit` field in the device listing. Only boards with the `power-limit` capability accept it (`113m` and the `2xx` product lines today).

```bash
axdevice --set-power-limit 22.3   # enable the limiter at 22.3 W
axdevice --set-power-limit off    # disable the limiter
```

### MVM limitation

Limiting the MVM (Matrix-Vector Multiply) utilization in general lowers power
consumption and heat, at the expense of potentially reducing device
performance.

> [!IMPORTANT]
> The following options to read and set the host-controlled MVM limit are meant
> for specific boards only, in particular the **110m**. They are **not
> supported on the 2xx product lines** and will be rejected as invalid by the
> device.

```bash
axdevice --get-mvm-limitation
```

Report the host-controlled MVM utilization limit currently set on each core:

```bash
$ axdevice --get-mvm-limitation
Device 0: metis-0-1-0 mvm-limit=100%
Device 1: metis-0-3-0 mvm-limit=0:100%,1-3:50%
```

```bash
axdevice --set-mvm-limitation <core-spec>
```

Set the host-controlled MVM utilization limits per core (1-100%):

```bash
axdevice --set-mvm-limitation 0:100,1-3:50   # Core 0 full, cores 1-3 at 50%
axdevice --set-mvm-limitation 75             # All cores at 75%
```

> [!WARNING]
> `--get-mvm-limitation` reports the host-controlled MVM limits, which are not
> necessarily the limits in effect while a model runs. On the 110m, the
> application framework applies its own model-specific limits when it starts a
> workload. On boards with a power control loop (113m, 232p), the on-device power limiter may lower
> the MVM limit further below the host-controlled limit to stay within the
> power budget. Hence, reading the limit before running a model tells you
> nothing about the run. To see what limits are in effect during a model
> execution, use [axmonitor](../../user-guides/axmonitor.md).

### Device recovery

| Command | What it does |
|---------|-------------|
| `--pcie-scan` | List all Axelera devices on the PCIe bus (uses `lspci`) |
| `--reload-firmware` | Reload device runtime firmware |
| `--pcie-rescan` | Remove and re-enumerate all Axelera PCIe devices |
| `--refresh` | Run `--pcie-rescan` then `--reload-firmware` (try up to 3 times) |
| `--reboot` | Power cycle the device through its board controller. Interrupts any in-flight inference. Refused when no board controller is linked to the chip (`150p`, chip-down designs without such a link) |
| `--flash-update` | Update the firmware and board controller of connected devices (Metis and Europa). See [Firmware Update](../../user-guides/firmware-update.md) |
| `--flash-downgrade VERSION` | Metis only. Go back to the firmware and board controller of an older release. See [Firmware Update](../../user-guides/firmware-update.md#downgrade) |

> [!TIP]
> If `axdevice` shows no devices after boot, run `axdevice --refresh` up to three times. Some hosts have PCIe enumeration timing issues on cold boot.

### Chip-down boards

A chip-down board is a customer design that integrates the Metis chip. The
firmware identifies it from the board-id pins, and `axdevice` lists it as
`metis-chip-down`. What such a board provides beyond the chip is the
customer's choice, so `axdevice -v` prints a `board_capabilities` line and the
tools act on it rather than on the board model:

| Capability | Without it |
|------------|------------|
| `board-controller-link` | No `bcver` field; `--reboot` is refused (power cycle the host instead); `--flash-update` stops after the Metis firmware |
| `axelera-board-controller` | `--flash-update` leaves the board controller untouched |
| `power-limit` | `--set-power-limit` is refused |
| `power-sensors`, `board-temp-sensors` | No power or board temperature in `axmonitor` |
| `host-mvm-limit` | `--set-mvm-limitation` is refused |
| `sw-throttling` | SW throttling and frequency downscaling thresholds are neither shown nor settable |

A board controller counts only when the chip can talk to it. A chip-down
design may carry a controller that is managed from the host alone (or that
runs on the host); to `axdevice` and the runtime such a board has none, and
that controller is operated outside the SDK.

The same information is available via the C API (`axr_device_board_capabilities`) and from Python (`DeviceInfo.board_capabilities`).


> [!WARNING]
> **Axelera Server 150p (PCIe 4-AIPU) cards**
> Some early 150p cards may fail to recover when cascaded with other PCIe devices on the same bus. In this case, disable the multi-device service to prevent interference with the recovery process:
>
> ```bash
> sudo systemctl disable axelera-multi-device
> ```


### Kernel driver

```bash
axdevice driver
axdevice driver --install [VERSION]
axdevice driver --download
```

Without arguments, `axdevice driver` shows the loaded kernel driver version, its DKMS status and the running kernel version. `--install` downloads the driver package (`axelera-driver-dkms`) from the Axelera package repository and installs it; without a `VERSION` it installs the version this SDK release expects. `--download` fetches the `.deb` package into the current directory without installing it. See [Install the SDK](../../user-guides/sdk-install.md#step-3-install-the-aipu-kernel-driver) for the installation steps.

### Support report

```bash
axdevice --report
```

Generates a ZIP file (e.g., `report-2025-06-05_11_56_12.zip`) containing:
- System information (OS, RAM, kernel version)
- `lspci` output
- Firmware versions and device configuration
- Device error logs
- Kernel `dmesg` log

Attach this file when contacting [Axelera Support](https://support.axelera.ai).

## Important note

When using [inference.py](inference-py.md) with a YAML [pipeline](../../glossary.md#pipeline), the pipeline automatically configures the device at startup. This overwrites any clock or MVM settings you set manually, except on a [chip-down board](#chip-down-boards), where `inference.py` leaves them as they are. To prevent the overwrite on other boards, set:

```bash
export AXELERA_CONFIGURE_BOARD=0
```

## See also

- [Verify Setup](../../getting-started/verify-setup.md) — uses `axdevice` as a verification step
- [Glossary: AIPU](../../glossary.md#aipu) — what the AI Processing Unit is
