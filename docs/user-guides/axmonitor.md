---
title: "axmonitor"
---
# axmonitor

`axmonitor` provides real-time visibility into Axelera AI device metrics — temperatures, utilization, memory, power, and FPS — similar to how `htop` or `nvidia-smi` work for CPUs and GPUs.

---

## What it monitors

| Metric | Description |
|--------|-------------|
| Core utilization | CPU usage per core and thread |
| Temperatures | Per-core and board temperatures with thermal threshold indicators |
| Kernels Per Second (KPS) | Number of fused AI kernels executed per second (≈ FPS for vision pipelines) |
| Power | Real-time power consumption, on boards with power sensors (Axelera Edge 130p and 232p, Axelera Embedded 113m, Axelera Server 150p and Axelera Embedded 111c; see the `power-sensors` capability in `axdevice -v`) |
| DDR memory | Memory allocation per active application context |
| PCIe bandwidth | DMA bandwidth per channel in MB/s |
| Processes | Running processes with PIDs and container IDs (Linux only) |
| Device version | Firmware version, hardware ID, protocol version |
| Device configuration | Thermal management settings, clock frequency per core |
| MVM utilization limit | Maximum percentage of the MVM (Matrix-Vector Multiplier) array each core is allowed to use, as currently in effect |
| Core stack usage | Stack memory utilization per core |

---

## Setup

### Installing after pip installation

> [!NOTE]
> The [pip installation](sdk-install.md) does not include the base package. Install it before using axmonitor.


```bash
# Add the Axelera apt repository (if not already configured)
sudo sh -c "curl -fsSL https://software.axelera.ai/artifactory/api/security/keypair/axelera/public | gpg --dearmor -o /etc/apt/keyrings/axelera.gpg"
# Ubuntu 22.04
sudo sh -c "echo 'deb [signed-by=/etc/apt/keyrings/axelera.gpg] https://software.axelera.ai/artifactory/axelera-apt-source ubuntu22 main' > /etc/apt/sources.list.d/axelera.list"
# Ubuntu 24.04
sudo sh -c "echo 'deb [signed-by=/etc/apt/keyrings/axelera.gpg] https://software.axelera.ai/artifactory/axelera-apt-source ubuntu24 main' > /etc/apt/sources.list.d/axelera.list"
# Ubuntu 26.04
sudo sh -c "echo 'deb [signed-by=/etc/apt/keyrings/axelera.gpg] https://software.axelera.ai/artifactory/axelera-apt-source ubuntu26 main' > /etc/apt/sources.list.d/axelera.list"

sudo apt-get update
sudo apt-get install -y axelera-voyager-sdk-base-1.6.0
source /opt/axelera/sdk/1.6.0/axelera_activate.sh
```

### Run axmonitor

> [!TIP]
> Make sure the SDK virtual environment is activated (`source venv_<version>/bin/activate`) before running `axmonitor`.


```bash
axmonitor
```

---

## Interface modes

Use `--ui` to pick the interface: `auto` (default), `gui`, `console` or `web`. With `auto`, `axmonitor` opens the GUI when a display is available (`DISPLAY` is set) and falls back to console mode when it isn't, for example in a plain SSH session.

### GUI

```bash
axmonitor --ui gui
```

The GUI organizes metrics into three sections:
- **OVERVIEW** — dashboard with key metrics and visualizations
- **SYSTEM** — process monitoring, I/O metrics
- **DEVICE** — per-device detail: CPU, memory, temperature, power, firmware, configuration

### Console mode

For SSH sessions or scriptable environments:

```bash
axmonitor --ui console
```

Interactive commands at the `axmonitor>` prompt:

| Command | Description |
|---------|-------------|
| `print` | Print current measurements |
| `help` | List available commands |
| `exit` | Quit |

### One-shot query

```bash
axmonitor --ui console -c print
```

Prints current metrics and exits — useful in scripts.

### Web UI

Serves the dashboard in a browser.

```bash
axmonitor --ui web
```

`axmonitor` prints the URL (by default `http://localhost:8080/`). Use `--web-port` to choose a different port:

```bash
axmonitor --ui web --web-port 9090
```

---

## Multi-device monitoring

`axmonitor` monitors every Axelera device on the host automatically. Each device is shown separately in order of detection. No extra options are needed.

---

## Recording and export

`axmonitor` can record metrics to disk and export them in human-readable or structured formats for offline analysis.

### Record a session

Use `--record` to save all received measurements to a `.raw` binary file:

```bash
axmonitor --record
```

By default the file is written to `axmonitor.data.raw`. Use `--data-file` to change the base path:

```bash
axmonitor --record --data-file my_session
```

### Export to text formats

Use `--export` together with `--record` to write metrics alongside the `.raw` file:

| Format | Extension | Description |
|--------|-----------|-------------|
| `jsonl` | `.jsonl` | Structured JSON Lines for scripting and post-processing |
| `pretty` | `.pretty` | Human-readable text output |

Multiple formats can be specified at once:

```bash
axmonitor --record --export jsonl pretty
```

This produces `axmonitor.data.raw`, `axmonitor.data.jsonl`, and `axmonitor.data.pretty`.

### Replay a recorded session

Use `--replay` to replay a previously recorded `.raw` file through the normal UI without a live device:

```bash
axmonitor --replay --data-file my_session
```

### Post-processing

axmonitor includes a post-processing analysis function that generates plots and a statistical report from recorded device data saved as a JSON Lines file (`.jsonl`).

The post-processor generates a folder (named `<file.jsonl>_postproc`) containing:
- 1 SVG file containing multi-panel grid plots (temperature, power, KPS, DDR bandwidth, PCIe bandwidth, CPU utilization) for each device
- 1 SVG file containing dual-axis temperature vs total device KPS correlation plot for each device
- 1 SVG file containing dual-axis average power vs device KPS plot for each device (if power sensors are present)
- Markdown summary report for all devices

Users might want to focus analysis on a specific time window (e.g., seconds 300–500) rather than the full recording. The `--post-proc-start` and `--post-proc-end` CLI flags trim the data to the requested window (in seconds) before any plot or report is generated.

Post-processing invocation:

Full run:
```bash
axmonitor --post-proc <file.jsonl>
```

Run on a specific time window:
```bash
axmonitor --post-proc <file.jsonl> --post-proc-start <start-time> --post-proc-end <stop-time>
```

The post-processing runs in standalone mode and exits immediately.

---

## Warnings and threshold events

`axmonitor` raises an event in the following cases:

| Event message | Meaning |
|---------------|---------|
| `Thermal warning on <core> (<temp> °C)` | The core has crossed its thermal warning threshold |
| `Thermal throttling started on <core>` | Thermal throttling has engaged on the core |
| `Thermal throttling stopped on <core>` | The core has cooled down and throttling has disengaged |

`<core>` is `Sys-core` or `AI-core N`. Events appear in the event list of the GUI and web UI, newest first. 

When recording with `--export jsonl`, each core's thermal warning and thermal throttling events are saved with the other metrics and the [post-processing](#post-processing) report lists the cores that reported thermal events.

---

## Legacy mode (axsystemserver)

> [!NOTE]
> In earlier releases the `axsystemserver` backend service was needed for the `axmonitor` tool to work. That is no longer the default: you don't need to start any service. Connecting through `axsystemserver` is still possible, but new setups should use the default standalone mode.

In legacy mode, `axmonitor` subscribes over TCP to the `axsystemserver` backend service, which collects the metrics:

```
axsystemserver  ←── collects device metrics
      ↕  TCP (default: 127.0.0.1:5555)
 axmonitor --source zmq  ──── displays metrics
```

This mode is kept for existing setups and may be removed in a future release.

1. Start the service:

   **Linux:**
   ```bash
   sudo systemctl start axsystemserver.service
   ```

   **Linux (Docker):**
   ```bash
   sudo service axsystemserver start
   ```

   **Windows** (install as Windows Service first, from an admin console):
   ```
   axsystemserver --install-service
   sc.exe start axsystemserver
   ```

2. Run `axmonitor` with `--source zmq`:

   ```bash
   axmonitor --source zmq
   ```

These options are only valid in legacy mode:

| Option | Description |
|--------|-------------|
| `--source zmq` | Connect to `axsystemserver` instead of reading the local devices |
| `--server-address IP:Port` | Address of `axsystemserver` (default: `127.0.0.1:5555`) |
| `--topics DEV0 DEV1 ...` | Topics to subscribe to. By default subscribes to all topics, so every device is monitored. Topics are `DEV0`, `DEV1`, ... per device, plus `SYS` for system-level data. |

The interface, recording and export options work the same in both modes.

---

## Troubleshooting

Check for any error logs in the tool's console that might alert you for any issues while running the tool and guide you on how to fix.

**Web UI won't start** — another process may already be using the port. Pick a free one with `--web-port`.

**Legacy mode shows no data** — check that `axsystemserver` is running (`sudo systemctl status axsystemserver.service`, or `sc.exe query axsystemserver` on Windows) and that `--server-address` matches the port it listens on.

---

## See also

- [Thermal & Power Management](thermal.md) — temperature thresholds and throttling
- [Performance Metrics](../reference/measurement/performance.md) — FPS measurement during inference
- [axdevice](../reference/tools/axdevice.md) — check device detection and firmware version
