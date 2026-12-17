---
title: "Hardware Overview"
---
# Hardware Overview

What an Axelera AI Processing Unit (AIPU) is, how the two generations (Metis and Europa) differ, and what numbers like "TOPS" and "cores" mean in practice.

---

## The AIPU

An Axelera AIPU is a chip designed specifically for neural network inference. Unlike a CPU or GPU, it is purpose-built for the matrix-vector multiplications that dominate neural network computation. The Voyager SDK supports two generations:

- **Metis** — the first generation, found on the Axelera Embedded 110m/113m/111c, Axelera Edge 130p and Axelera Server 150p boards.
- **Europa** — the second generation, found on the Axelera Edge 232p boards.

Both run the same software stack: the same compiler, runtime, pipelines and tools. A model is compiled for one generation, so an artifact built for Metis does not load on Europa and vice versa. `deploy.py` and `inference.py` detect the installed device and compile for it (override with `--board`); with `axcompile` or the compiler Python API you set the generation yourself.

### Key specifications

| Specification | Metis | Europa |
|---------------|-------|--------|
| Architecture | In-Memory Compute (IMC) | In-Memory Compute (IMC) |
| AI cores | 4 | 8 |
| Precision | INT8 (weights and activations) | INT8 (weights and activations) |
| Clock speed | 800 MHz (default) | 1200 MHz (default, managed by the device) |
| Peak compute | ~214 TOPS (INT8) | ~629 TOPS (INT8) |
| DDR memory | 4 GB or 16 GB, depending on the board | 32 GB or 64 GB, depending on the board |
| Form factors | PCIe (130p, 150p), M.2 (110m, 113m), Compute Board (111c) | PCIe (232p) |
| Device name in `axdevice` | `metis-0-<bus>-0`, e.g., `metis-0-2c-0` | `europa-0-<bus>-0`, e.g., `europa-0-2-0` |

See the product datasheets for the exact memory, cooling and interface options of each board.

---

## What "In-Memory Compute" means

Traditional processors move data between separate memory and compute units. The AIPU uses In-Memory Compute: the matrix-vector multiply (MVM) happens inside the SRAM arrays where the model weights are stored. This eliminates the memory bandwidth bottleneck that limits GPU efficiency on small-to-medium models.

The practical effect: the AIPU achieves high throughput on the neural network core while consuming much less power than a GPU for the same task.

---

## The AI cores

An AIPU has multiple AI cores that share the on-chip SRAM: 4 on Metis, 8 on Europa. Each core can run an independent model instance, or the cores can work together on a single model (sharing memory). This determines your compilation strategy:

- **Independent cores** (`aipu_cores_used: 1` and `resources_used` set to one core's share of the memory, `0.25` on Metis, `0.125` on Europa): Lower latency, more flexible — good for real-time pipelines with a single model type.
- **Shared-memory batch** (`aipu_cores_used` set to every core on the device and `resources_used: 1.0`): Higher throughput on memory-intensive models — good for throughput-first workloads.

See [Compiler Configuration](../compiler/compiler-configs.md) for how to configure this.

---

## The host pipeline

The AIPU does not work alone. A typical inference pipeline involves both the host CPU and the AIPU:

```
Camera / File
    ↓
Host: decode compressed video (H.264, etc.)
    ↓
Host: color convert, resize, letterbox
Host: normalize, quantize to INT8
    ↓
PCIe transfer → AIPU
    ↓
AIPU: neural network forward pass (INT8)
    ↓
PCIe transfer ← results
    ↓
Host: dequantise, decode output tensors
Host: NMS, bounding box extraction
    ↓
Application: FrameResult with metadata
```

Host-side acceleration (VA-API for video decode, OpenCL for pre/post-processing, OpenGL for rendering) can be enabled to reduce CPU load. See [Hardware Decode](../pipeline-builder/hardware-decode.md) for the Pipeline Builder, or [inference.py](../tools/inference-py.md#hardware-acceleration) for the flags of the deprecated YAML pipeline flow.

---

## What TOPS means

TOPS = Tera Operations Per Second. For INT8 matrix multiply:
- 1 TOPS = 10¹² multiply-accumulate operations per second

Metis delivers ~214 INT8 TOPS, the theoretical peak for INT8 matrix-vector multiply across all 4 cores at 800 MHz. Europa delivers ~629 INT8 TOPS across its 8 cores.

Real-world throughput depends on the model: how much of the computation fits in on-chip memory, how much PCIe transfer is needed, and how efficient the pipeline stages are. Measure your pipeline's actual throughput (see [Profiling](../../tutorials/pipeline-builder/profiling.md)) rather than relying on peak TOPS numbers.

---

## Form factors

| Form factor | AIPU | Typical use |
|-------------|------|-------------|
| PCIe (Axelera Edge 130p, Axelera Server 150p) | Metis | Workstation, server, edge server |
| PCIe (Axelera Edge 232p) | Europa | Workstation, server, edge server; generative AI serving (LLMs, VLMs) |
| M.2 (Axelera Embedded 110m, 113m) | Metis | Embedded, compact edge devices |
| Compute Board (Axelera Embedded 111c, SBC) | Metis | Standalone evaluation and prototyping; mini-ITX with ARM host onboard |

All boards of a generation use the same AIPU die and software stack. Boards differ by AIPU count (one AIPU, or four on the Axelera Server 150p), memory, and cooling (active or passive) — see the product datasheets for specific configurations.

---

## Operating environment

- Ambient temperature range: −20°C to +70°C
- Software throttling: configurable on Metis (default: disabled — see [Thermal & Power Management](../../user-guides/thermal.md))
- Hardware shutdown: 120°C junction temperature (automatic, requires power cycle to recover)

---

## See also

- [Thermal & Power Management](../../user-guides/thermal.md) — temperature monitoring and throttling
- [axdevice](../tools/axdevice.md) — inspect connected devices and firmware versions
- [Compiler Configuration](../compiler/compiler-configs.md) — how to use one or multiple cores
- [Performance Metrics](../measurement/performance.md) — measuring real throughput
