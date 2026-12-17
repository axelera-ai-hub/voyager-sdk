---
title: "Firmware Update"
---
# Firmware Update

How to update the firmware on your Axelera AI PCIe or M.2 board.

Covers Metis and Europa, on Linux and Windows. To go back to an older Metis
release, see [Downgrade](#downgrade).

---

## Prerequisites

- Voyager SDK installed and virtual environment activated (`source venv_<version>/bin/activate`)
- Linux: sudo privileges
- Windows: an **elevated** terminal (the update may have to re-enumerate the PCIe bus, and refuses to start without administrator rights)
- Uninterrupted power supply recommended for board controller updates (see [Safety](#safety))

---

## Flash firmware

> [!CAUTION]
> **DO NOT interrupt the flash process**
> Once the update starts, **DO NOT**:
> - Power off the system
> - Close the terminal or quit the command
> - Run system updates or reboot
> - Let the device overheat (thermal shutdown during Stage 2 is unrecoverable)
>
> Use a UPS where possible. See [Safety](#safety) below for stage-by-stage risk details.


### Single device

```bash
axdevice --flash-update
```

One invocation does the whole update. On **Metis** it writes the firmware,
reboots the device into it, and then updates the board controller - you do not
need to power cycle in between, and you do not need to run it twice. On
**Europa** a single package covers everything (KSE, BL2, device overlay and the
board controller) and the card reboots itself, so there is only one stage.

When it finishes it will either report that the board came back on the new
board controller firmware, or ask you to power the machine off completely. Follow
whichever message you get.

> [!WARNING]
> Do not modify the update procedure or the scripts in the firmware directory.
> They contain safety checks that must not be altered.


### Multiple devices

Run it with no device selector and every connected card of the detected family (Metis or Europa) is updated in turn:

```bash
axdevice --flash-update
```

To update one card at a time, list the devices first:

```bash
axdevice
# Device 0: metis-0-6c-0 ...
# Device 1: metis-0-6d-0 ...
```

Then select by name or by index:

```bash
axdevice --flash-update -d metis-0-6c-0
axdevice --flash-update -d 1
axdevice --flash-update -d 0,1
```

### Options

| Option | What it does |
|--------|-------------|
| `-d`, `--devices` | Which devices to update, by name or zero-based index (comma separated). Default: all devices of the detected family. A device name also selects the family, e.g., `-d europa-0-2-0` |
| `--yes`, `-y` | Assume yes for confirmation prompts. Use for unattended runs |
| `--target` | `metis` or `europa`. Needed only on a host with both Metis and Europa cards, to choose which family to update. A device name in `-d` also selects it |
| `--flash-two-stage` | Metis only (ignored with a warning on Europa). Stop after the Metis firmware so you can power cycle by hand, then run the update again to finish the board controller |

---

## Downgrade

Metis only. To go back to the firmware and board controller of an older release:

```bash
axdevice --flash-downgrade 1.8.0
```

The argument is a release version, downloaded from the Axelera package index, or
the path of an `axelera-firmware` wheel. It takes the same options as
`--flash-update`.

- The older firmware is written to the region that is not running and checked
  before the device switches to it, so the card is never left without a
  bootable image.
- The previous firmware is not kept as a fallback, unlike after an update.
- The downgrade is refused, and nothing is written, if the older release has a
  different bootloader from the installed one.
- Not available on secure-boot cards.

---

## Verify the update

```bash
axdevice
```

Expected output:
```
Device 0: metis-0-1-0 130p 4GiB flver=1.8.0 bcver=7.4 clock=800MHz
```

Check `flver` (firmware version) and `bcver` (board controller version) match the
target release. Boards with no board controller linked to the chip show no `bcver`.

---

## Safety

The firmware update has two stages with different risk profiles:

| Stage | What gets updated | Recovery if power fails | Risk |
|-------|-------------------|------------------------|------|
| Stage 1 | Metis firmware | Dual-boot regions — previous version still available | Low |
| Stage 2 | Board controller firmware | No failsafe — single region | **High** |

Europa has no separate board controller stage: one package writes every
component, and the device reboots itself when it is done.

Boards with no board controller linked to the chip (Axelera Server 150p,
chip-down designs without such a link) have no Stage 2 either: the update
writes the Metis firmware, resets the device into it and stops. A chip-down
design may still carry a controller that is managed from the host on its own;
the update never touches it. On a chip-down design whose board controller is
linked to the chip, Stage 2 is skipped as well: the link cannot yet tell
whether that controller runs Axelera firmware, so the update errs on the safe
side and leaves it alone. Updating it is the board vendor's procedure.

Because Stage 2 has no failsafe, the update refuses to start it unless Stage 1 is
confirmed complete: after the reboot it re-reads the flashed firmware version and
stops if it does not match the target.

For Stage 2:
- Use a UPS if possible
- Do not run system updates or reboot during the process
- Close unnecessary applications
- Monitor the temperature: a thermal shutdown during Stage 2 is unrecoverable

If Stage 2 fails, contact Axelera AI support.

---

## Troubleshooting

| Issue | Check |
|-------|-------|
| Command fails at start | Confirm `source venv_<version>/bin/activate` is active |
| "needs administrator rights" on Windows | Re-run from an elevated terminal |
| "no Axelera devices found" | Confirm the driver is loaded with `axdevice driver` |
| "No permission to use /dev/dma_heap/system" | The upload needs that node. Run with `sudo`, or apply the Axelera udev rule: `sudo udevadm control --reload-rules && sudo udevadm trigger --subsystem-match=dma_heap` |
| Europa: "did not come back after the reboot" | Check the card with `axdevice -v`, then run the update again |
| Update says the new image "was not adopted" | The device rebooted but is still running the old firmware. Retry once; if it persists, contact Axelera AI support. The board controller is deliberately left untouched |
| Board not detected after the update | Power the machine off completely (not just a reboot) |
| Errors during the update | Review terminal output; do not retry a partial Stage 2 |

---

## See also

- [axdevice](../reference/tools/axdevice.md) — verify device detection and firmware version
- [Install the Voyager SDK](sdk-install.md) — SDK must be installed before flashing
