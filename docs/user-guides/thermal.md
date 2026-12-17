---
title: "Thermal & Power Management"
---
# Thermal & Power Management

How Axelera AI devices handle temperature and power, how to monitor both, and how to configure throttling and power limits.

> [!NOTE]
> The monitoring commands on this page work on every Axelera AI device. The throttling thresholds, sensor counts and the host-side throttling configuration describe **Metis**. A **Europa** device runs its own on-device power limiter, which owns the clock and MVM utilization: the host does not configure these per model, and the host-controlled MVM options of `axdevice` are rejected on the `2xx` boards (see [axdevice](../reference/tools/axdevice.md#mvm-limitation)). The [power limit](#power-management) is supported on Europa.

---

## Monitoring temperature

### During inference

`inference.py` shows peak core temperature at runtime:

```bash
$ ./inference.py yolov8s-coco-onnx media/h265/traffic1_1080p.mp4 --no-display
INFO    : Core Temp : 39.0°C
```

This reports the maximum temperature across all 5 internal sensors.

### From your application

Read the temperature with [axmonitor](#axmonitor) or `axlogdevice` (see [Detailed sensor readout](#detailed-sensor-readout)).

In an `InferenceStream` application (deprecated), you can also use the `core_temp` tracer (see [InferenceStream API](../reference/apis/inference-stream.md#tracers)):

```python
from axelera.app import inf_tracers

tracers = inf_tracers.create_tracers('core_temp')
stream = create_inference_stream(..., tracers=tracers)

temp = stream.get_all_metrics()['core_temp'].value
print(f"Core temperature: {temp}°C")
```

### Detailed sensor readout

`axlogdevice` reports all 5 sensors (1 outside the AIPU core area, 4 per-core):

```bash
axlogdevice --slog-level inf:collector --slog
# [04:58:54.012,603] <inf> collector: core_temps=[35,34,34,35,34]
```

### axmonitor

[axmonitor](axmonitor.md) provides a real-time dashboard with temperature graphs and threshold indicators.

---

## How throttling works

A Metis device uses two mechanisms to manage heat:

**1. MVM utilization throttling** (primary)

When temperature exceeds a threshold T, the Matrix-Vector-Multiplication block is capped at L% utilization. This reduces compute intensity and brings temperature down. When temperature drops by H hysteresis degrees, the limit is lifted.

**2. Frequency scaling** (secondary)

If temperature keeps rising past the hardware throttling threshold and reaches 110°C (see the table below), the chip clock is reduced by 100 MHz per second (minimum 200 MHz). The clock recovers by 100 MHz when temperature drops 5°C below the threshold.

---

## Default temperature settings

All temperatures below are silicon junction temperatures (T_j) — higher than ambient or package temperatures.

| Type | Parameter | Default | Configurable | Notes |
|------|-----------|---------|--------------|-------|
| Software throttling | Threshold T_s | 200°C | Yes | Effectively disabled by default |
| | Hysteresis H_s | 10°C | Yes | |
| | MVM limit L_s | 10% | Yes | |
| Hardware throttling | Threshold T_h | 105°C | No | Backup if warning signal unused |
| | Hysteresis H_h | 10°C | No | |
| | MVM limit L_h | 1% | No | |
| Safety — warning | T_j warning | 95°C | No | Generates a log entry |
| Safety — shutdown | T_j shutdown | 120°C | No | Disables all regulators; requires power cycle |
| Frequency scaling | Starts at | 110°C | No | After hardware throttling activates |

---

## Configuring software throttling

Use `axdevice` to set custom throttling thresholds:

```bash
# Format: --set-sw-throttling=T:H:L
# T = temperature threshold (°C)
# H = hysteresis (°C)
# L = MVM utilization limit (%)

axdevice --set-sw-throttling=100:5:10
```

This example throttles to 10% MVM utilization above 100°C, and removes the limit when temperature drops to 95°C.

View current settings:
```bash
axdevice -v
```

> [!NOTE]
> Throttling settings do not persist across device reboots or firmware reloads. Re-apply after each system start if needed.


---

## Safety mechanisms

**Warning (95°C):** Logs an entry. Configurable threshold:
```bash
axdevice --set-pvt-warning-threshold 85
```
Does not persist across reboots.

**Shutdown (120°C):** Fixed. Triggers the board controller to disable all power regulators. Requires a full power cycle to recover — not just a reboot.

**Frequency downscaling (110°C):** Reduces clock by 100 MHz/second while above threshold (minimum 200 MHz). Returns +100 MHz when temperature drops 5°C below the threshold. Runs independently of MVM throttling.

---

## Operating range

For the Axelera Edge 130p, Axelera Server 150p and Axelera Embedded 110m (REV1.1) boards:

| | Value |
|---|---|
| Ambient operating range | −20°C to +70°C |
| Junction operating range | See safety table above |

Performance and lifetime are within specification across the full ambient operating range.

---

## Power management

The Axelera Embedded 113m and the Europa boards include a closed-loop power limiter that keeps board power consumption within a configured budget by dynamically adjusting MVM utilization — the same mechanism used for thermal throttling.

### How it works

The power limiter is a PID controller that:

1. **Measures** instantaneous power from the on-board INA236 sensor at ~200 Hz
2. **Computes** PID error relative to the configured power limit
3. **Adjusts** MVM utilization percentage uniformly across all AIPU cores

When measured power exceeds the limit, utilization is reduced. When power drops below the limit, utilization is gradually restored.

### Setting a power limit

```bash
# Set power limit to 20W
axdevice --set-power-limit 20

# Disable the power limiter
axdevice --set-power-limit 0

# Check current settings
axdevice -v
```

### Hardware support

The power limiter needs board power sensors that the firmware reads, so it is a
property of the board, not of the chip. Having the sensors is not enough: the
firmware must also run the control loop for that board.

| Board | Form factor | Interface power budget | Sensors | Limiter |
|-------|-------------|------------------------|---------|---------|
| 113m | M.2 | ~23 W | Yes | Yes |
| 232p | PCIe | 25–75 W | Yes | Yes |
| 111c, 130p, 150p | SBC / PCIe | — | Yes (board power in `axmonitor`) | No |
| Chip-down | — | — | No | No |
| Other | — | — | No | No |

> [!WARNING]
> `--set-power-limit` returns an error on unsupported boards. Whether a board
> supports it is reported as the `power-limit` capability by `axdevice -v`.

> [!NOTE]
> The default limit on the Axelera Embedded 113m is 8.5 W; other boards with a limiter have their own default, shown as `power-limit` in the `axdevice` output. The 113m default is stable on most hosts, but some low power hosts may
> require a lower limit. Some high powered hosts will benefit from a higher limit delivering
> higher inference performance. Setting the limit higher than a host can handle may result
> in device instability.


---

## See also

- [axmonitor](axmonitor.md) — real-time temperature and power dashboard
- [Performance Metrics](../reference/measurement/performance.md) — measuring throughput under thermal load
- [axdevice](../reference/tools/axdevice.md) — full `axdevice` CLI reference
