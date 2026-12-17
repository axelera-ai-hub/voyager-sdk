# Voyager SDK Release Compatibility Matrix

This page describes the recommended and supported versions of firmware and driver per Voyager SDK release for Axelera AI accelerator boards:

- **Metis**: Axelera Embedded (110m, 113m, 111c), Axelera Edge (130p), and Axelera Server (150p), formerly the Metis card family.
- **Europa** (pre-production): Axelera Edge (232p).

Consult it before installing or upgrading a card or a Voyager SDK release.

It is maintained cumulatively across releases and is updated with each new Voyager SDK version. It is not specific to any single release.

## Reading this matrix

- **Recommended** = the version shipped with the SDK release.
- **Supported** = the versions tested with the SDK release.

Other versions may work but are not actively tested. An upgrade of the card's flashed firmware and board controller firmware to a compatible version using `axdevice --flash-update` is advised.

> **Tip!** `axversion` outputs the SDK version and `axversion --driver` outputs the driver version. `axdevice` outputs the firmware and board controller firmware version, and the loaded driver version.

## Metis compatibility matrix

| Release | Board controller (Recommended) | Board controller (Supported) | Flashed Firmware (Recommended) | Flashed Firmware (Supported) | PCIe driver – Linux (Recommended) | PCIe driver – Linux (Supported) | PCIe driver – Windows (Recommended) | PCIe driver – Windows (Supported) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1.6.0 | 7.4 | 7.0 | 1.6.0 | 1.5.0, 1.4.0 | 1.4.16 | 1.4.10, 1.4.4 | 1.3.4 | 1.3.1, 1.3.0 |
| v1.6.1 | 7.4 | 7.0 | 1.6.0 | 1.5.0, 1.4.0 | 1.4.17 | 1.4.16, 1.4.10, 1.4.4 | 1.3.11 | 1.3.4, 1.3.1, 1.3.0 |
| v1.7.0 | 7.4 | 7.0 | 1.7.0 | 1.6.0, 1.5.0, 1.4.0 | 1.5.5 | 1.5.5 | 1.3.11 | 1.3.5, 1.3.4, 1.3.1, 1.3.0 |
| v1.8.0 | 7.4 | 7.0 | 1.8.0 | 1.7.0, 1.6.0, 1.5.0, 1.4.0 | 1.6.2 | 1.6.2 | 1.3.14 | 1.3.14 |
| v1.9.0 | 7.5 | 7.0 | 1.9.0 | 1.8.0, 1.7.0, 1.6.0, 1.5.0, 1.4.0 | 1.7.16 | 1.7.0 | 1.4.5 | 1.4.0 |
| v1.10.0 | 7.5 | 7.0 | 1.10.0 | 1.9.0, 1.8.0, 1.7.0, 1.6.0, 1.5.0, 1.4.0 | 1.8.6 | 1.8.0 | 1.5.0 | 1.5.0 |

## Europa compatibility matrix

Europa is supported for pre-production use only. An update of the flashed firmware to the recommended version is mandatory.

| Release | Firmware package | Board controller (Recommended) | Board controller (Supported) | BL2 / U-Boot SPL (Recommended) | BL2 / U-Boot SPL (Supported) | PCIe driver – Linux (Recommended) | PCIe driver – Linux (Supported) | PCIe driver – Windows (Recommended) | PCIe driver – Windows (Supported) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1.10.0 | 1.10.0-rc5+bsp | 1.0.4 | 1.0.4 | 1.10.0-rc5+bl2 | 1.10.0-rc5+bl2 | 1.8.6 | 1.8.0 | 1.5.0 | 1.5.0 |

## Firmware update procedure

*Note: on Europa, a firmware update is mandatory when installing 1.10.*

### Special Firmware update procedure for Europa EAP (Early Access Program) boards

> [!IMPORTANT]
> If you have a Europa **232p EAP version, recognizable by its AUX power connector** (later versions no longer need it), please follow this special firmware update procedure:
>
> 1. Install SDK 1.10 alongside the EAP Voyager SDK already on the machine.
> 2. Activate the SDK 1.10 environment from the **1.10 directory**:
>    ```bash
>    source venv_1.10.0/bin/activate
>    ```
> 3. Run this command:
>    ```bash
>    PLDM=$(python -c 'import axelera.europa.firmware as f, pathlib; print(pathlib.Path(f.__path__[0], "update-europa.pldm"))')
>    ```
> 4. Deactivate the SDK 1.10 environment:
>    ```bash
>    deactivate
>    ```
> 5. In the **same terminal session**, now activate the EAP environment from the **EAP directory**:
>    ```bash
>    source venv_1.9.0a3/bin/activate
>    ```
> 6. Run:
>    ```bash
>    axdevice interactive_flash_update --package "$PLDM" --force
>    ```
>    1. **IMPORTANT:** The message `Device back in U-Boot SPL.` means the firmware upgrade was **successful**.
>    2. A failure `ERROR: update failed` afterwards **IS EXPECTED**. Disregard the failure.
> 7. Power down the host machine.
> 8. Unplug the external power cable from the Europa 232p card.
> 9. Power on the host machine.
> 10. Activate SDK 1.10 environment.
> 11. Run `axdevice`: everything should work, no warnings.

### Regular Firmware update command

- For both Metis and Europa boards, the firmware can be upgraded using `axdevice --flash-update`, which will update both the device firmware and board controller to the versions recommended by the release, in one pass and with no power cycle, on both Linux and Windows.
    - `interactive_flash_update` still works but is deprecated; it will be completely removed in upcoming releases.

## Release-specific notes

### v1.10.0

A driver upgrade is **mandatory**, and the driver is renamed. One driver package supports both Metis and Europa, and older drivers are rejected by the runtime:

- Linux: install `axelera-driver-dkms` **1.8.6** (minimum supported 1.8.0), for example with `axdevice driver --install`. It replaces `metis-dkms`, and the kernel module is renamed from `metis` to `axelera_aipu`.
- Windows: install **AxeleraDriver 1.5.0** (minimum supported 1.5.0). It replaces the `MetisOmega` driver; `install-windows.ps1` removes old drivers and installs the new one.

On Metis, an update of the flashed firmware and board controller firmware is not required; the recommended board controller version remains 7.5. On Europa, an update of the flashed firmware is mandatory: v1.10.0 ships Europa firmware package **v1.10.0-rc5+bsp** (BL2 / U-Boot SPL 1.10.0-rc5+bl2, board controller 1.0.4), which is the released version for Europa.

See [Firmware update procedure](#firmware-update-procedure) for `axdevice --flash-update`, and the [special firmware update procedure for Europa EAP boards](#special-firmware-update-procedure-for-europa-eap-early-access-program-boards).

### v1.9.0

The minimum *supported* driver versions move to a new minor line, so **drivers from earlier releases are not accepted**:

- Linux: install `metis-dkms` **1.7.16** (minimum supported 1.7.0)
- Windows: install **MetisDriver-1.4.5** (minimum supported 1.4.0)

The recommended board controller firmware version is now **7.5**; 7.0 remains the minimum supported version.

### v1.8.0

The minimum *supported* driver version is equal to the shipped version, so **no earlier driver is accepted**:

- Linux: install `metis-dkms` **1.6.2**
- Windows: install **MetisDriver-1.3.14**

Board controller firmware requires **no** update in this release; the recommended version remains 7.4.

### v1.7.0

Axelera Embedded 113m (formerly Metis M.2 Max) is required to be updated to the recommended board controller and firmware versions. `axdevice --flash-update` handles board variant selection automatically.

## Further Support

- For blog posts, projects and technical support please visit the [Axelera AI Community](https://community.axelera.ai/).
- For technical documents and guides please visit [docs.axelera.ai](https://docs.axelera.ai/).
