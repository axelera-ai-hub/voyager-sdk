---
title: "Compiler Configuration"
---
# Compiler Configuration

How to configure the compiler for model deployments, including the recommended TOML-based configuration and multi-core options.

---

## Configuration methods

There are two ways to provide compiler settings:

### Method 1: Inline YAML (legacy)

Embed compiler settings directly in `compilation_config`:

```yaml
models:
  my-model:
    class: AxUltralyticsYOLO
    extra_kwargs:
      compilation_config:
        aipu_cores_used: 4
        resources_used: 1.0
```

### Method 2: TOML configuration files (recommended)

Reference an external TOML file using `compiler_config_file`:

```yaml
models:
  my-model:
    class: AxONNXModel
    extra_kwargs:
      compiler_config_file: yolo11n.toml
```

Benefits:
- **Reusable** across multiple models with the same architecture
- **Pre-tested** SDK-provided configs for common architectures
- **Cleaner YAMLs** with separated concerns

### SDK-provided TOML configs

The SDK ships pre-tested configs in `axelera/compiler/config/models/`. List them:

```bash
python -c "import axelera.compiler.config as c; from pathlib import Path; \
  for f in (Path(c.__file__).parent / 'models').glob('*.toml'): print(f.name)"
```

Use an SDK config with your custom model:

```yaml
models:
  my-custom-yolo11n:
    class: AxONNXModel
    weight_path: my_custom_weights.onnx
    extra_kwargs:
      compiler_config_file: yolo11n.toml
```

**Path resolution:** filename-only references check your YAML's directory first, then the SDK's config directory. Relative paths resolve from the YAML location. Absolute paths are used as-is.

### Creating custom TOML configs

```toml
# my-config.toml
quantization_scheme = "per_tensor_min_max"
ignore_weight_buffers = false
aipu_cores_used = 1
resources_used = 0.25
```

Or convert an existing inline config:
```bash
python tools/json_to_toml_config.py --from-yaml my-model.yaml
```

### Configuration precedence

When both TOML and inline configs are present:

1. **Inline YAML** `compilation_config` (highest — always wins)
2. **TOML file** via `compiler_config_file`
3. **Default values** from CompilerConfig

This lets you use a base TOML and override specific settings for experiments:

```yaml
extra_kwargs:
  compiler_config_file: base-config.toml
  compilation_config:
    quantization_scheme: per_tensor_histogram  # overrides TOML value
```

---

## Multi-core modes

By default, a model is compiled for a single core (`aipu_cores_used: 1`). To use more cores, choose one of two approaches:

### Batch-1 mode (multiple instances)

Compile for one core with constrained resources, then the runtime instantiates the model multiple times — one instance per core. Cores are independent, which gives **lower latency** (each core can start a new frame immediately).

```yaml
compilation_config:
  aipu_cores_used: 1
  resources_used: 0.25    # one core's share: 1/4 of memory on Metis, 1/8 (0.125) on Europa
```

The runtime (axinferencenet or InferenceStream) automatically instantiates one copy per core (4 on Metis, 8 on Europa) and dispatches frames across them.

### Batch-N mode (shared memory)

Compile for every core on the device (4 on Metis, 8 on Europa) sharing all available on-chip memory. The compiler can optimize memory allocation across all cores jointly, which gives **higher throughput** on some models — but each inference step requires all cores simultaneously, so latency is higher.

```yaml
compilation_config:
  aipu_cores_used: 4      # 8 on Europa
  resources_used: 1.0
```

### Choosing between modes

| | Batch-1 | Batch-N |
|--|---------|---------|
| Latency | Lower | Higher |
| Throughput | Good | Potentially higher |
| Flexibility | Can split cores across models | All cores tied to one model |

When in doubt, start with Batch-1. Batch-N is worth trying on compute-heavy models where memory bandwidth is the bottleneck.

### Splitting cores across models in a cascade

When a pipeline has multiple models, allocate cores so that `resources_used` values sum to ≤ 1.0. On Metis one core is `0.25` of the device, on Europa `0.125`:

```yaml
# Model A: 3 cores (on Metis)
compilation_config:
  aipu_cores_used: 3
  resources_used: 0.75

# Model B: 1 core (on Metis)
compilation_config:
  aipu_cores_used: 1
  resources_used: 0.25
```

Each `resources_used` value must be a multiple of one core's share: 0.25 on Metis, 0.125 on Europa.

### multicore_mode

Both modes above leave `multicore_mode` unset, and a deployment then compiles with `batch`: `deploy.py` builds its `CompilerConfig` with `multicore_mode=batch` before it applies the YAML or TOML values, so another mode is used only when the configuration sets one. (`CompilerConfig` itself defaults to `multiprocess` when you construct it directly through the [Python API](compiler-api.md).) The property selects how the cores a model is compiled for share the work:

| `multicore_mode` | Meaning |
|------------------|---------|
| `multiprocess` | Each core runs a separate OS process (the `CompilerConfig` default). |
| `multithread` | Cores share a process with multiple threads. |
| `batch` | Different items in a batch run on different cores simultaneously (what `deploy.py` uses unless the configuration sets another mode). |
| `cooperative` | Cores cooperate on a single inference. |
| `pipeline` | The model is split across cores as pipeline stages. |

---

## Python API: CompilerConfig

When using the [Compiler Python API](compiler-api.md), pass the same settings via `CompilerConfig`:

```python
from axelera.compiler import CompilerConfig
from axelera.compiler.config import HardwareGeneration

# Batch-1 on one core of a Metis device
config = CompilerConfig(aipu_cores_used=1, resources_used=0.25, generation=HardwareGeneration.OMEGA)

# Batch-1 on one core of a Europa device
config = CompilerConfig(aipu_cores_used=1, resources_used=0.125, generation=HardwareGeneration.EUROPA)

# Batch-N: all cores of a Metis device (aipu_cores_used=8 on Europa)
config = CompilerConfig(aipu_cores_used=4, resources_used=1.0, generation=HardwareGeneration.OMEGA)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `aipu_cores_used` | int | `1` | Number of AIPU cores targeted |
| `generation` | `HardwareGeneration` | `OMEGA` | AIPU generation to compile for: `OMEGA` (Metis) or `EUROPA`. Set it explicitly: the compiled model runs only on this generation. |
| `resources_used` | float | `0.25` | Fraction of on-chip memory to use (a multiple of one core's share: 0.25 on Metis, 0.125 on Europa) |
| `quantization_scheme` | string | `"per_tensor_histogram"` | Quantization scheme: `per_tensor_histogram`, `per_tensor_min_max` or `hybrid_per_tensor_per_channel` |
| `save_error_artifact` | bool | `False` | Keep intermediate files when compilation fails |

`CompilerConfig` also accepts `aipu_cores`, `resources` and `ptq_scheme` as aliases of `aipu_cores_used`, `resources_used` and `quantization_scheme`. The [CompilerConfig Reference](compiler-config-ref.md) lists every property with its type and default.

---

## See also

- [Compiler Python API](compiler-api.md) — programmatic compilation with `CompilerConfig`
- [Compiler CLI](compiler-cli.md) — command-line compilation; the core count comes from the configuration file passed with `--config`
- [axrunmodel](../tools/axrunmodel.md) — verify multi-core performance after compilation
