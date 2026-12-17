---
title: "Install the Voyager SDK"
---
# Install the Voyager SDK

> [!IMPORTANT]
> **Platform note**
> These instructions are for **Linux** (Ubuntu 22.04+). For Windows, see the [Windows Setup Guide](windows-setup.md) — you will need WSL2 configured first.
> For a riscv64 Linux host, see the [RISC-V User Guide](riscv64-setup.md).

## Quick start
To install the Voyager SDK with one command, run:
```bash
git clone https://github.com/axelera-ai-hub/voyager-sdk.git
cd voyager-sdk
./quick-start.sh
```
The script installs the system dependencies, creates a Python virtual environment named `venv_<version>` with the full SDK, builds the operators and, last, installs the AIPU driver. Activate the environment with `source venv_<version>/bin/activate`.

It installs the SDK version recorded in `VERSION.TXT`.

If UEFI Secure Boot is on, the driver install at the end asks you to enroll a signing key and
reboot: see [Secure Boot](secure-boot.md).

If you want more control, continue reading.

## In-depth guide
The SDK is installed from Python wheels with `pip`. The steps below do by hand what `quick-start.sh` does for you: install the system dependencies, install `axelera-rt` and `axelera-devkit` into a virtual environment, and install the AIPU kernel driver.

### Prerequisites

- Ubuntu 22.04 or later
- Python 3.10, 3.11, 3.12, 3.13, or 3.14
- Git installed
- Internet connection
- sudo privileges
- An Axelera AI board (Metis or Europa) installed and powered on (see [Hardware Installation](../getting-started/hardware-install.md))
- On NVIDIA Jetson: a kernel with DMABUF heaps (see [NVIDIA Jetson Setup](jetson-setup.md))

---

### Python pip installation

> [!NOTE]
> Always refer to the [Compatibility Matrix](../../RELEASE_COMPATIBILITY_MATRIX.md) for the driver and firmware versions recommended for each SDK release.

#### Step 1: Clone the repository and install dependencies

```bash
git clone https://github.com/axelera-ai-hub/voyager-sdk.git
cd voyager-sdk
```

Install system dependencies using the provided script:

```bash
./install-dependencies.sh
```
#### Step 2: Create a virtual environment and install

```bash
python3 -m venv axelera-env
source axelera-env/bin/activate
pip install --extra-index-url https://software.axelera.ai/artifactory/api/pypi/axelera-pypi/simple axelera-rt axelera-devkit[all]
make operators
```

> [!TIP]
> Use a dedicated virtual environment for each SDK version or project to avoid dependency conflicts.

#### Step 3: Install the AIPU kernel driver

The Linux driver is the `axelera-driver-dkms` package, which builds and loads the `axelera_aipu` kernel module for both Metis and Europa devices. DKMS rebuilds the module automatically when the kernel is updated.

> [!IMPORTANT]
> **UEFI Secure Boot**: if it is on, the kernel only loads `axelera_aipu` once the machine's
> DKMS signing key is enrolled as a Machine Owner Key (MOK). Installing the driver may ask for
> a one-time password, and you then confirm the key at the console on the next reboot. Check
> with `mokutil --sb-state`, and see [Secure Boot](secure-boot.md) before you install.

> [!NOTE]
> If installation of the driver fails, ensure your kernel headers are present: `sudo apt-get install -y linux-headers-$(uname -r)`

There are two ways of installing the driver. Option a) is the easiest.

##### Option a) use `axdevice`

```bash
axdevice driver --install
```

By default, `axdevice` installs the driver version recommended for this SDK release. To install a different one, pass it explicitly: `axdevice driver --install <version>`.

##### Option b) use `apt`

```bash
# Add the Axelera apt repository
sudo sh -c "curl -fsSL https://software.axelera.ai/artifactory/api/security/keypair/axelera/public | gpg --dearmor -o /etc/apt/keyrings/axelera.gpg"
# Ubuntu 22.04
sudo sh -c "echo 'deb [signed-by=/etc/apt/keyrings/axelera.gpg] https://software.axelera.ai/artifactory/axelera-apt-source ubuntu22 main' > /etc/apt/sources.list.d/axelera.list"
# Ubuntu 24.04
sudo sh -c "echo 'deb [signed-by=/etc/apt/keyrings/axelera.gpg] https://software.axelera.ai/artifactory/axelera-apt-source ubuntu24 main' > /etc/apt/sources.list.d/axelera.list"
# Ubuntu 26.04
sudo sh -c "echo 'deb [signed-by=/etc/apt/keyrings/axelera.gpg] https://software.axelera.ai/artifactory/axelera-apt-source ubuntu26 main' > /etc/apt/sources.list.d/axelera.list"

sudo apt-get update
sudo apt-get install -y axelera-driver-dkms
```

Verify the driver is loaded and check its version:

```bash
axdevice driver
```

or, without `axdevice`:

```bash
lsmod | grep axelera_aipu
modinfo axelera_aipu | grep ^version:
cat /sys/class/axelera_aipu/version   # version of the loaded module
```

Reload the driver:

```bash
sudo modprobe -r axelera_aipu
sudo modprobe axelera_aipu
```

##### Upgrading from SDK 1.9 or earlier (the `metis` driver)

In driver 1.8.1 the kernel module was renamed from `metis` to `axelera_aipu`, and its
package from `metis-dkms` to `axelera-driver-dkms`. Either installation option above
replaces the old package and switches to the new driver, unless the old `metis` driver is
in use. In that case, it keeps running until you reboot, or switch now with:

```bash
sudo rmmod metis
sudo modprobe axelera_aipu
```

`metis` still works as an alias for `modprobe metis` and `modprobe -r metis`, but not for
`rmmod metis`, because the kernel only knows the loaded module as `axelera_aipu`. For the
same reason the driver appears at `/sys/module/axelera_aipu/`; `/sys/class/metis` is kept
as a symlink to `/sys/class/axelera_aipu`. Change any scripts that call `rmmod metis` to
`sudo rmmod axelera_aipu` or `sudo modprobe -r metis`.

If you upgrade with `apt-get upgrade` and the driver is reported as kept back, install the
new package explicitly with `sudo apt-get install -y axelera-driver-dkms`.

If the old driver was built and installed by hand instead of from the `metis-dkms` package,
the new package does not remove it. Remove its files first, then install the new driver:

```bash
sudo rm -f /lib/modules/$(uname -r)/{extra,updates}/metis.ko /etc/udev/rules.d/72-axelera.rules
sudo depmod -a
```

SDK 1.9 and earlier also run on this driver. To go back to one of them, keep the driver:
install that SDK with `--no-driver`, and skip `axdevice driver --install`.

To install its older driver instead, first remove the new driver packages, which conflict
with it:

```bash
sudo apt purge axelera-driver-dkms metis-dkms
```

Then install the older driver, and reboot or run `sudo rmmod axelera_aipu && sudo modprobe metis`.

#### Step 4: Verify installation

```bash
axdevice
```

Expected output lists the detected Axelera AI devices (`metis-...` or `europa-...`) with their firmware versions. If no devices are listed, run `axdevice --refresh` and check that the driver is loaded.

### Slimmed-down environments

For deployment-only or compile-only machines:

| Environment | Install command |
| :--- | :--- |
| **Runtime only - [axrunmodel](../reference/tools/axrunmodel.md)** | `pip install --extra-index-url https://software.axelera.ai/artifactory/api/pypi/axelera-pypi/simple axelera-rt` |
| **Runtime only - [inference.py](../reference/tools/inference-py.md)** \[deprecated\] | `pip install --extra-index-url https://software.axelera.ai/artifactory/api/pypi/axelera-pypi/simple axelera-rt[all]` |
| **Compiler only - [deploy.py](../reference/tools/deploy-py.md)** \[deprecated\] | `pip install --extra-index-url https://software.axelera.ai/artifactory/api/pypi/axelera-pypi/simple axelera-devkit[all]` |

> [!NOTE]
> The `[all]` extra is what makes `deploy.py` and `inference.py` work. Plain
> `axelera-rt` and `axelera-devkit` carry the runtime and the compiler, but not
> the Python libraries `axelera.app` imports on top of them, such as
> `strictyaml` and `opencv-python`. Install without the extra only if you are
> calling the compiler or runtime APIs directly.

Proceed to [Verify Your Setup](../getting-started/verify-setup.md).

---

### Multiple PCIe cards

If running multiple PCIe cards on the same host, increase the open file descriptor limit:

```bash
ulimit -n 10240
```

### Switching SDK versions

Each SDK version gets its own virtual environment, so several versions can sit side by side in one clone. To move to the latest release:

```bash
deactivate
git fetch --tags
git checkout latest
./quick-start.sh
source venv_$(cat VERSION.TXT)/bin/activate
```

The `latest` tag always points to the current stable release. To switch to a specific version instead, check out its tag with `git checkout tags/v<version>` and run the same last two commands. `quick-start.sh` installs the version recorded in that checkout's `VERSION.TXT` into `venv_<version>`, and does nothing if that environment already exists.

If you installed with pip by hand, create a new virtual environment and pin the version you want:

```bash
python3 -m venv axelera-env-<version>
source axelera-env-<version>/bin/activate
pip install --extra-index-url https://software.axelera.ai/artifactory/api/pypi/axelera-pypi/simple axelera-rt==<version> axelera-devkit[all]==<version>
make operators
```

> [!NOTE]
> Previous releases that do not ship `quick-start.sh` have their own installation steps. Follow the installation guide in that release's `docs/` directory.

---

### Next steps

Your SDK is installed and activated. Proceed to [Verify Your Setup](../getting-started/verify-setup.md).
