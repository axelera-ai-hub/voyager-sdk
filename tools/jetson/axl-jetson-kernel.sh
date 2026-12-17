#!/usr/bin/env bash
# axl-jetson-kernel.sh - build and install a Jetson Linux (L4T) kernel with
# DMABUF heaps enabled, so Axelera devices can use dmabuf.
#
# It follows the Jetson Linux release installed on the board: the release is
# read from /etc/nv_tegra_release, the matching sources are downloaded, and the
# kernel directory and defconfig are taken from those sources.
#
# Run it ON the Jetson as a normal user with sudo rights. It never reboots.
# The stock kernel and its LABEL in extlinux.conf are left untouched, so the
# original kernel can still be picked from the boot menu.
#
# Usage:
#   ./axl-jetson-kernel.sh                # full flow: fetch, build, install, set default
#   ./axl-jetson-kernel.sh --check        # report L4T release, kernel, DMABUF state
#   ./axl-jetson-kernel.sh --set-default  # only re-add/re-select the Axelera boot entry
#                                         # (needed after `apt install nvidia-jetpack`)
# Options:
#   --workdir DIR    where sources are downloaded and built (default: ~/axl-jetson-kernel)
#   --sources FILE   use a local public_sources.tbz2 instead of downloading it
#   --no-default     install the Axelera entry but keep the current DEFAULT
#   --force          rebuild even if the running kernel already has DMABUF heaps
#   -h, --help

# Copyright Axelera AI, 2026

set -euo pipefail

readonly LOCAL_SUFFIX="-tegra-axl"
readonly AXL_LABEL="Axelera"
readonly AXL_IMAGE="/boot/Image.axl"
readonly AXL_INITRD="/boot/initrd.axl"
readonly EXTLINUX="/boot/extlinux/extlinux.conf"
readonly MARKER="# --- Axelera DMABUF options (axl-jetson-kernel.sh) ---"

# Kernel options Axelera devices need for dmabuf.
# CMA + DMA_CMA: DMABUF_HEAPS_CMA depends on both, and the R39 (6.8) NVIDIA
# defconfig enables neither, so without them Kconfig silently drops the CMA heap.
DMABUF_OPTIONS=(
    CONFIG_SYNC_FILE
    CONFIG_SW_SYNC
    CONFIG_CMA
    CONFIG_DMA_CMA
    CONFIG_DMABUF_HEAPS
    CONFIG_DMABUF_SYSFS_STATS
    CONFIG_DMABUF_HEAPS_SYSTEM
    CONFIG_DMABUF_HEAPS_CMA
)

# Raise the DesignWare PCIe link-up wait (10 -> 50 retries of ~100 ms) so the
# Axelera device link has time to train at boot.
readonly PCIE_DW_HEADER="drivers/pci/controller/dwc/pcie-designware.h"
readonly PCIE_LINK_RETRIES=50

WORKDIR="${HOME}/axl-jetson-kernel"
SOURCES_TBZ=""
MODE="all"
SET_DEFAULT=1
FORCE=0

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33mWARN: %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

usage() { sed -n '2,/^$/{s/^# \{0,1\}//;p;}' "$0"; }

parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --check)       MODE="check"; shift ;;
            --set-default) MODE="set-default"; shift ;;
            --workdir)     WORKDIR="${2:?--workdir needs a value}"; shift 2 ;;
            --sources)     SOURCES_TBZ="${2:?--sources needs a value}"; shift 2 ;;
            --no-default)  SET_DEFAULT=0; shift ;;
            --force)       FORCE=1; shift ;;
            -h|--help)     usage; exit 0 ;;
            *)             die "unknown option: $1 (see --help)" ;;
        esac
    done
}

# ---------------------------------------------------------------- detection

L4T_MAJOR=""; L4T_REV=""
detect_release() {
    [ -r /etc/nv_tegra_release ] || die "/etc/nv_tegra_release not found - is this a Jetson?"
    local line
    line="$(head -n1 /etc/nv_tegra_release)"
    # "# R39 (release), REVISION: 2.0, GCID: ..."
    L4T_MAJOR="$(sed -n 's/^# *R\([0-9]\+\) .*/\1/p' <<<"$line")"
    L4T_REV="$(sed -n 's/.*REVISION: *\([0-9.]\+\),.*/\1/p' <<<"$line")"
    [ -n "$L4T_MAJOR" ] && [ -n "$L4T_REV" ] || die "cannot parse L4T release from: $line"
}

running_has_dmabuf() {
    [ -r /proc/config.gz ] || return 1
    local opt
    for opt in "${DMABUF_OPTIONS[@]}"; do
        zgrep -q "^${opt}=y" /proc/config.gz || return 1
    done
}

current_default() {
    [ -r "$EXTLINUX" ] || return 0
    sed -n 's/^[[:space:]]*DEFAULT[[:space:]]\+\([^[:space:]]\+\).*/\1/p' "$EXTLINUX" | head -n1
}

do_check() {
    detect_release
    echo "L4T release   : R${L4T_MAJOR}.${L4T_REV}"
    echo "Running kernel: $(uname -r)"
    echo "Boot DEFAULT  : $(current_default)"
    echo "DMABUF options in the running kernel:"
    local opt val
    for opt in "${DMABUF_OPTIONS[@]}"; do
        val="$(zgrep "^${opt}=\|^# ${opt} is not set" /proc/config.gz 2>/dev/null || true)"
        printf '  %-28s %s\n' "$opt" "${val:-<absent>}"
    done
    if [ -e /dev/dma_heap ]; then
        echo "/dev/dma_heap : $(cd /dev/dma_heap && echo *)"
    else
        echo "/dev/dma_heap : missing"
    fi
    if running_has_dmabuf; then echo "RESULT: DMABUF heaps ENABLED"; else echo "RESULT: DMABUF heaps NOT enabled"; fi
}

# ---------------------------------------------------------------- build steps

preflight() {
    [ "$(uname -m)" = "aarch64" ] || die "run this on the Jetson itself (aarch64), not on $(uname -m)"
    [ "$(id -u)" -ne 0 ] || die "run as a normal user; the script calls sudo where needed"
    sudo -v || die "sudo is required"
    # The build takes over an hour, longer than sudo's credential cache: refresh it in the
    # background so the install step does not stop at a password prompt.
    ( while kill -0 "$$" 2>/dev/null; do sudo -n true; sleep 60; done ) 2>/dev/null &
    SUDO_KEEPALIVE_PID=$!
    trap 'kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true' EXIT
    [ -r "$EXTLINUX" ] || die "$EXTLINUX not found"
    command -v python3 >/dev/null || die "python3 is required (extlinux.conf editing)"

    local free_gb
    mkdir -p "$WORKDIR"
    # Absolute from here on: the build runs nvbuild.sh from inside the source tree.
    WORKDIR="$(cd "$WORKDIR" && pwd -P)"
    free_gb="$(df -Pk "$WORKDIR" | awk 'NR==2 {print int($4/1024/1024)}')"
    # R39.2: ~2.5 GB sources, ~1.8 GB nvbuild copy, several GB of objects, ~0.5 GB stripped modules.
    [ "$free_gb" -ge 15 ] || die "need ~15 GB free in $WORKDIR, only ${free_gb} GB available"
}

install_deps() {
    log "Installing build dependencies"
    sudo apt-get update
    sudo apt-get install -y build-essential bc libssl-dev flex bison libelf-dev \
        rsync kmod cpio wget initramfs-tools python3
}

SRC_DIR=""
fetch_and_extract() {
    SRC_DIR="${WORKDIR}/Linux_for_Tegra/source"
    # The download is named after the release, so a cached archive is never reused across L4T upgrades.
    local tbz="${SOURCES_TBZ:-${WORKDIR}/public_sources-r${L4T_MAJOR}.${L4T_REV}.tbz2}"

    if [ -z "$SOURCES_TBZ" ] && [ ! -s "$tbz" ]; then
        local url="https://developer.nvidia.com/downloads/embedded/l4t/r${L4T_MAJOR}_release_v${L4T_REV}/sources/public_sources.tbz2"
        log "Downloading BSP sources for R${L4T_MAJOR}.${L4T_REV}"
        echo "$url"
        wget -O "${tbz}.part" "$url" || die "download failed; fetch public_sources.tbz2 for R${L4T_MAJOR}.${L4T_REV} from https://developer.nvidia.com/embedded/jetson-linux-archive and pass --sources"
        mv "${tbz}.part" "$tbz"
    fi
    [ -s "$tbz" ] || die "sources archive not found: $tbz"
    tbz="$(realpath "$tbz")"

    # Reuse an extracted tree only if it came from this release and this exact archive.
    local stamp_file="${WORKDIR}/.sources-stamp" stamp
    stamp="r${L4T_MAJOR}.${L4T_REV} ${tbz} $(stat -c '%s %Y' "$tbz")"
    if [ -f "${SRC_DIR}/nvbuild.sh" ] && [ "$(cat "$stamp_file" 2>/dev/null)" = "$stamp" ]; then
        log "Sources already extracted in ${SRC_DIR}, reusing them"
    else
        if [ -e "${WORKDIR}/Linux_for_Tegra" ] || [ -e "${WORKDIR}/kernel_out" ]; then
            log "Existing sources/build in ${WORKDIR} do not match R${L4T_MAJOR}.${L4T_REV} / ${tbz}; removing them"
            # kernel_out can hold root-owned files from the headers install.
            rm -rf "${WORKDIR}/Linux_for_Tegra" "${WORKDIR}/kernel_out" 2>/dev/null \
                || sudo rm -rf "${WORKDIR}/Linux_for_Tegra" "${WORKDIR}/kernel_out"
        fi
        rm -f "$stamp_file"
        log "Extracting sources into ${WORKDIR}"
        tar -xjf "$tbz" -C "$WORKDIR"
        (
            cd "$SRC_DIR"
            local t
            for t in kernel_src.tbz2 kernel_oot_modules_src.tbz2 \
                     nvidia_kernel_display_driver_source.tbz2 \
                     nvidia_unified_gpu_display_driver_source.tbz2; do
                if [ -f "$t" ]; then
                    echo "  $t"
                    tar -xjf "$t"
                fi
            done
        )
        [ -f "${SRC_DIR}/nvbuild.sh" ] || die "nvbuild.sh missing after extraction"
        echo "$stamp" >"$stamp_file"
    fi
}

KSRC=""; KDEFCONFIG=""; KNAME=""
read_build_env() {
    # The sources declare their own kernel dir and defconfig (kernel-noble/defconfig on R39).
    local env
    env="$(cd "$SRC_DIR" && bash -c '. ./kernel_src_build_env.sh && echo "${KERNEL_SRC_DIR}|${KERNEL_DEF_CONFIG}|${kernel_name:-}"')"
    IFS='|' read -r KSRC KDEFCONFIG KNAME <<<"$env"
    [ -n "$KSRC" ] && [ -d "${SRC_DIR}/kernel/${KSRC}" ] || die "kernel dir kernel/${KSRC} not found"
    echo "Kernel source: kernel/${KSRC}, defconfig: ${KDEFCONFIG}"
}

patch_defconfig() {
    local cfg="${SRC_DIR}/kernel/${KSRC}/arch/arm64/configs/${KDEFCONFIG}"
    [ -f "$cfg" ] || die "defconfig not found: $cfg"
    log "Enabling DMABUF options in ${cfg#"${WORKDIR}"/}"

    [ -f "${cfg}.orig" ] || cp "$cfg" "${cfg}.orig"
    cp "${cfg}.orig" "$cfg"            # always start from pristine: idempotent re-runs
    local opt
    for opt in "${DMABUF_OPTIONS[@]}"; do
        sed -i "/^${opt}=/d; /^# ${opt} is not set/d" "$cfg"
    done
    {
        echo "$MARKER"
        for opt in "${DMABUF_OPTIONS[@]}"; do echo "${opt}=y"; done
    } >>"$cfg"
}

patch_pcie_link_wait() {
    local hdr="${SRC_DIR}/kernel/${KSRC}/${PCIE_DW_HEADER}"
    [ -f "$hdr" ] || die "PCIe header not found: $hdr"
    log "Setting LINK_WAIT_MAX_RETRIES=${PCIE_LINK_RETRIES} in ${PCIE_DW_HEADER}"

    [ -f "${hdr}.orig" ] || cp "$hdr" "${hdr}.orig"
    cp "${hdr}.orig" "$hdr"
    sed -i "s/^\(#define[[:space:]]\+LINK_WAIT_MAX_RETRIES[[:space:]]\+\)[0-9]\+/\1${PCIE_LINK_RETRIES}/" "$hdr"
    grep -Eq "^#define[[:space:]]+LINK_WAIT_MAX_RETRIES[[:space:]]+${PCIE_LINK_RETRIES}\$" "$hdr" \
        || die "could not set LINK_WAIT_MAX_RETRIES in $hdr"
}

set_local_version() {
    # Newer releases: kernel/Makefile honours $LOCALVERSION from the environment.
    # Older releases hard-code the "-tegra" suffix there, so replace it in place.
    local mk="${SRC_DIR}/kernel/Makefile"
    if grep -q 'ifndef LOCALVERSION' "$mk"; then
        export LOCALVERSION="$LOCAL_SUFFIX"
    elif grep -q 'echo "-tegra")' "$mk"; then
        sed -i "s/echo \"-tegra\")/echo \"${LOCAL_SUFFIX}\")/" "$mk"
    elif ! grep -q "echo \"${LOCAL_SUFFIX}\")" "$mk"; then
        die "don't know how to set the kernel suffix in $mk"
    fi
}

OUT_DIR=""; KREL=""
build_kernel() {
    OUT_DIR="${WORKDIR}/kernel_out"
    log "Building kernel + NVIDIA OOT modules (this takes a while)"
    (cd "$SRC_DIR" && ./nvbuild.sh -o "$OUT_DIR")

    local kbuild="${OUT_DIR}/kernel/${KSRC}"
    KREL="$(cat "${kbuild}/include/config/kernel.release")"
    echo "Built kernel release: ${KREL}"
    [ "$KREL" != "$(uname -r)" ] || die "built release ${KREL} equals the running kernel; refusing to overwrite its modules"
    [[ "$KREL" == *"$LOCAL_SUFFIX" ]] || die "built release ${KREL} lacks the ${LOCAL_SUFFIX} suffix"

    local opt missing=0
    for opt in "${DMABUF_OPTIONS[@]}"; do
        if ! grep -q "^${opt}=y" "${kbuild}/.config"; then
            warn "${opt} is not =y in the built .config (Kconfig dependency dropped it)"
            missing=1
        fi
    done
    [ "$missing" -eq 0 ] || die "DMABUF options did not survive the kernel config; not installing"
}

install_kernel() {
    local kbuild="${OUT_DIR}/kernel/${KSRC}"
    log "Installing modules for ${KREL}"
    # Not `nvbuild.sh -i`: its `make install` copies the Image over /boot/Image (the stock kernel).
    # INSTALL_MOD_STRIP: drop debug info from installed modules (saves GBs on the rootfs).
    sudo make -C "$kbuild" ARCH=arm64 INSTALL_MOD_STRIP=1 modules_install
    sudo make -C "$OUT_DIR" INSTALL_MOD_STRIP=1 \
        KERNEL_HEADERS="$kbuild" KERNEL_OUTPUT="$kbuild" kernel_name="$KNAME" \
        INSTALL_MOD_DIR=updates modules_install
    sudo depmod -a "$KREL"

    install_headers "$kbuild"

    log "Installing ${AXL_IMAGE} and ${AXL_INITRD}"
    sudo install -m 0644 "${kbuild}/arch/arm64/boot/Image" "$AXL_IMAGE"
    # update-initramfs reads /boot/config-<release> to pick a compression the kernel supports.
    sudo install -m 0644 "${kbuild}/.config" "/boot/config-${KREL}"
    if [ -e "/boot/initrd.img-${KREL}" ]; then
        sudo update-initramfs -u -k "$KREL"
    else
        sudo update-initramfs -c -k "$KREL"
    fi
    sudo install -m 0644 "/boot/initrd.img-${KREL}" "$AXL_INITRD"
}

HEADERS_DIR=""
install_headers() {
    # External modules (the Axelera driver) build against /lib/modules/<release>/build.
    # modules_install points it at the build tree in $WORKDIR; install a standalone headers
    # tree instead so the work directory can be deleted.
    local kbuild="$1" helper="${1}/scripts/package/install-extmod-build"
    if [ ! -x "$helper" ]; then
        warn "kernel has no install-extmod-build helper; /lib/modules/${KREL}/build stays in ${kbuild}"
        return 0
    fi
    HEADERS_DIR="/usr/src/linux-headers-${KREL}"
    log "Installing kernel headers to ${HEADERS_DIR}"
    sudo rm -rf "$HEADERS_DIR"
    sudo make -C "$kbuild" ARCH=arm64 run-command \
        KBUILD_RUN_COMMAND="${helper} ${HEADERS_DIR}"
    sudo ln -sfn "$HEADERS_DIR" "/lib/modules/${KREL}/build"
}

set_boot_entry() {
    log "Adding LABEL ${AXL_LABEL} to ${EXTLINUX}"
    local backup
    backup="${EXTLINUX}.bak-$(date +%Y%m%d-%H%M%S)"
    sudo cp -a "$EXTLINUX" "$backup"
    echo "Backup: $backup"

    local tmp
    tmp="$(mktemp)"
    python3 - "$EXTLINUX" "$AXL_LABEL" "$AXL_IMAGE" "$AXL_INITRD" "$SET_DEFAULT" >"$tmp" <<'PY'
import re, sys

path, label, image, initrd, set_default = sys.argv[1:6]
lines = open(path).read().splitlines()

label_re = re.compile(r"^\s*LABEL\s+(\S+)", re.I)
default_re = re.compile(r"^\s*DEFAULT\s+(\S+)", re.I)
key_re = re.compile(r"^\s*(MENU\s+LABEL|LINUX|INITRD|FDT|FDTDIR|APPEND)\b", re.I)

# Split into header + blocks (a block starts at a LABEL line).
header, blocks = [], []
for ln in lines:
    m = label_re.match(ln)
    if m:
        blocks.append([m.group(1), [ln]])
    elif blocks:
        blocks[-1][1].append(ln)
    else:
        header.append(ln)

blocks = [b for b in blocks if b[0] != label]          # drop a previous Axelera entry
if not blocks:
    sys.exit("no LABEL entries found")

cur_default = next((default_re.match(h).group(1) for h in header if default_re.match(h)), None)
src_name = cur_default if cur_default and cur_default != label else "primary"
src = next((b for b in blocks if b[0] == src_name), blocks[0])

# Copy the boot args (APPEND with the right PARTUUID, FDT, ...) from the stock entry.
new = [f"LABEL {label}", "      MENU LABEL Axelera kernel (DMABUF)"]
have_initrd = False
for ln in src[1][1:]:
    k = key_re.match(ln)
    if not k:
        continue                                        # skip comments/blank lines
    key = re.sub(r"\s+", " ", k.group(1).upper())
    if key == "MENU LABEL":
        continue
    if key == "LINUX":
        new.append(f"      LINUX {image}")
    elif key == "INITRD":
        new.append(f"      INITRD {initrd}")
        have_initrd = True
    else:
        new.append(ln)
if not have_initrd:
    new.insert(3, f"      INITRD {initrd}")
if not any(re.match(r"^\s*APPEND\b", l, re.I) for l in new):
    sys.exit(f"stock entry '{src[0]}' has no APPEND line; refusing to guess the cmdline")

if set_default == "1":
    if cur_default is not None:
        header = [default_re.sub(f"DEFAULT {label}", h) if default_re.match(h) else h for h in header]
    else:
        header.insert(0, f"DEFAULT {label}")

body = [ln for b in blocks for ln in b[1]]
while body and not body[-1].strip():
    body.pop()
if set_default == "1":
    out = header + new + [""] + body
else:
    # Without a DEFAULT line the first LABEL boots, so keep the existing entries first.
    out = header + body + [""] + new
print("\n".join(out).rstrip("\n"))
PY
    sudo install -m 0644 "$tmp" "$EXTLINUX"
    rm -f "$tmp"
    echo "DEFAULT is now: $(current_default)"
    echo "--- ${AXL_LABEL} entry ---"
    sed -n "/^[[:space:]]*LABEL[[:space:]]\+${AXL_LABEL}\b/,/^[[:space:]]*$/p" "$EXTLINUX"
}

main() {
    parse_args "$@"
    case "$MODE" in
        check)
            do_check; exit 0 ;;
        set-default)
            [ -f "$AXL_IMAGE" ] && [ -f "$AXL_INITRD" ] || die "no ${AXL_IMAGE}/${AXL_INITRD}; run the full flow first"
            sudo -v; set_boot_entry; exit 0 ;;
    esac

    detect_release
    log "Jetson Linux R${L4T_MAJOR}.${L4T_REV}, running $(uname -r)"
    if running_has_dmabuf && [ "$FORCE" -eq 0 ]; then
        echo "The running kernel already has DMABUF heaps enabled. Nothing to do (use --force to rebuild)."
        exit 0
    fi

    preflight
    install_deps
    fetch_and_extract
    read_build_env
    patch_defconfig
    patch_pcie_link_wait
    set_local_version
    build_kernel
    install_kernel
    set_boot_entry

    log "Done"
    local cleanup
    if [ -n "$HEADERS_DIR" ]; then
        cleanup="Kernel headers are in ${HEADERS_DIR}; once the new kernel boots fine,
the build dir can go: rm -rf ${WORKDIR}"
    else
        cleanup="Keep ${OUT_DIR}: /lib/modules/${KREL}/build points into it, and the
Axelera driver needs it to build against this kernel."
    fi
    cat <<EOF
Installed kernel ${KREL} as ${AXL_IMAGE} / ${AXL_INITRD}.
The stock kernel entry is unchanged and still selectable from the boot menu.

Next:
  sync && sudo reboot
  $0 --check          # expect: RESULT: DMABUF heaps ENABLED, kernel ${KREL}

${cleanup}

Note: 'apt install nvidia-jetpack' resets DEFAULT to the stock kernel.
Re-run '$0 --set-default' afterwards.
EOF
}

main "$@"
