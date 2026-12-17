---
title: "axelera.runtime.op.inference"
---
# `axelera.runtime.op.inference`


Model loading and inference: AxRuntimeModel, OnnxModel, Pt2Model, load().

## Summary

| Name | Description |
|------|-------------|
| [load](#load) | Load a compiled Axelera model (`.axm`) or pipeline package (`.axe`). |
| [onnx_model](#onnx_model) | Run standalone ONNX model inference. |
| [OnnxModel](#onnxmodel) | ONNX model inference operator. |
| [pt2_model](#pt2_model) | Run a standalone `.pt2` (torch.export) model. |
| [Pt2Model](#pt2model) | torch.export ExportedProgram inference operator. |
| [region_graph](#region_graph) | Return a host graph the compiler left in a model, by its role or the model's names. |
| [RegionGraph](#regiongraph) | A host graph as the archive holds it: the bytes of one `.axm` member. |

---

### load

```python
load(file: str, *, name: str = '', core_allocation: int | str | None = None, using_preamble: Preamble | None = None, using_postamble: Postamble | None = None, device_config: DeviceConfig | None = None) -> Operator
```

Load a compiled Axelera model (`.axm`) or pipeline package (`.axe`).

Takes preprocessed np.ndarray input(s) and returns model output(s).

**Args:**

- **file**: path to .axm or .axe file.
- **name**: Optional name for the operator in pipeline.
- **core_allocation**: How many AIPU cores to give this model. `None` (default) shares cores equally with the other models in the pipeline; an int assigns that many cores absolutely (e.g., `2`); a percentage string (e.g., `'50%'`) takes that share of the cores left after absolute allocations, so it scales with the core count of the target hardware. A model compiled to run on N cores at once counts in whole spans of N: an int must be a multiple of N, and a share is rounded down to one.
- **using_preamble**: a `Preamble` naming a kernel to run in place of the model's preamble graph (`kernel=`), or in place of that graph and the input program (`fused_kernel=`), or, with no kernel, the onnxruntime `session_options` of the graph. `None` (default) runs the graph as the model states it. See `Preamble`.
- **using_postamble**: a `Postamble` naming a kernel to run the model's post-processing in place of the default onnxruntime tail, or, with no kernel, the onnxruntime `session_options` of that tail, e.g., `Postamble(session_options={'intra_op_num_threads': 16})`. A `Postamble` with no kernel keeps the onnx tail, and any `Postamble` stops `.optimized()` from choosing a kernel for an `.axm` whose metadata offers one. See `Postamble`. `None` (default) keeps the onnx tail and leaves that choice open. One onnxruntime session serves every copy of the model the scheduler runs. Unset, the tail keeps onnxruntime's defaults; the thread count that suits it depends on the model, the host and the copy count, so measure on your host before you set one.
- **device_config**: board settings the cores running this model must hold, e.g., `DeviceConfig({'110m': BoardConfig(mvm_limitation=57)})`. `None` (default) leaves the device alone. See `axelera.runtime.device_config`.

**Raises:**

- **ValueError**: `file` is an `.axe` and `core_allocation`, `using_preamble`, `using_postamble` or `device_config` is given: a package carries the options each of its models was loaded with.

**Examples:**

```python
# Detection model (.axm)
op.seq(
    op.letterbox(640, 640),
    op.totensor(),
    op.normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0]),
    op.load('yolov8n-coco.axm'),  # Returns raw model output
    op.decode_detections(...),
)

# Classification model (.axm)
op.seq(
    op.resize(size=256, half_pixel_centers=True),
    op.center_crop(224),
    op.totensor(),
    op.normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    op.load('resnet50-imagenet.axm'),  # Returns raw logits
    op.softmax(),
    op.ax_classification(class_id_type=op.ImagenetClasses),
    op.top_k(k=5),
)

# Load .axe file (complete pipeline)
detector = op.load('yolov8n-coco.axe')
detections = detector(image)
```

**Note:**

`op.load()` automatically handles quantization, padding, model execution, depadding,
and dequantization. Preamble and postamble ONNX graphs are also applied if present
in the model configuration.

---

### onnx_model

```python
onnx_model(path: str | Path, *, provider: str | None = None, session_options: dict | None = None, name: str = '') -> OnnxModel
```

Run standalone ONNX model inference.

Creates an operator that runs ONNX model inference using onnxruntime.
By default, automatically selects the best available execution provider
(CUDA > MPS > OpenVINO > CPU). Use the `provider` parameter to force
a specific provider.

Input (when called):
    np.ndarray - exactly the inputs the graph declares, as positional args. Any
    other count raises `ValueError`; to run the graph on some of a pipeline's
    values, select them with `op.itemgetter` and carry the rest past it with
    `op.par`.

Output (when called):
    np.ndarray for single-output models, unpack args for multi-output

**Args:**

- **path**: Path to .onnx file
- **provider**: Execution provider ('cuda', 'cpu', 'openvino', 'mps', or None for auto)
- **session_options**: onnxruntime `SessionOptions` attributes for this model's session, by onnxruntime's own names, e.g., `{'intra_op_num_threads': 4}`. None (default) keeps onnxruntime's defaults. Every caller of this operator shares the one session. An enum attribute takes its member's name.
- **name**: Optional name for the operator (used in serialization and debugging)

**Returns:** `OnnxModel`: OnnxModel operator instance

**Raises:**

- **FileNotFoundError**: If the ONNX file does not exist
- **ImportError**: If onnxruntime is not installed
- **ValueError**: If the specified provider is not available

**Examples:**

```python
# Auto-select best available provider
pipeline = op.seq(
    op.letterbox(640, 640),
    op.totensor(),
    op.onnx_model('yolov8n.onnx'),
    op.decode_detections(algo='yolov8', num_classes=80),
)

# Force CPU execution
op.onnx_model('model.onnx', provider='cpu')

# Force CUDA GPU execution
op.onnx_model('model.onnx', provider='cuda')
```

**Note:**

Available providers depend on your onnxruntime installation:
- `'cuda'`: Requires onnxruntime-gpu with CUDA support
- `'mps'`: Available on macOS with Apple Silicon
- `'openvino'`: Requires onnxruntime-openvino
- `'cpu'`: Always available

`onnxruntime.get_available_providers()` lists what your installation has,
under onnxruntime's own names (e.g., `'CUDAExecutionProvider'`).

---

### OnnxModel

**Alias:** `onnx_model`

ONNX model inference operator.

Runs ONNX model inference using onnxruntime with automatic or explicit
execution provider selection.

**Args:**

- **file**: Path to .onnx file or filename within .axm archive.
- **axm_path**: Optional path to .axm archive containing the ONNX model.
- **provider**: Execution provider ('cuda', 'cpu', 'openvino', 'mps', or None for auto).
- **session_options**: onnxruntime `SessionOptions` attributes for this model's session, by onnxruntime's own names. None (default) keeps onnxruntime's defaults.

**Constructor:**

```python
__init__(file: str | Path = '', axm_path: str | Path = '', provider: str | None = None, session_options: dict | None = None, *, name: str = '', save: str = '')
```

**Methods:**

#### model_input_spec

```python
model_input_spec() -> tuple[list[int], str]
```

Return the declared input shape and its layout, empty if it is dynamic.

The shape comes from the ONNX graph, which is NCHW. A dimension the graph
left symbolic is not a shape a package can state.

#### serialize

```python
serialize() -> dict[str, Any]
```

Serialize OnnxModel for AXE format.

Returns dict with type and file path. The ONNX file will be embedded
in the AXE archive using just the filename (not full path).

#### classmethod deserialize_impl

```python
deserialize_impl(operator_cls, spec: dict[str, Any], zf: zipfile.ZipFile, base_path: Path) -> OnnxModel
```

Deserialize OnnxModel from AXE format.

Extracts the ONNX file from the archive and creates an OnnxModel.

---

### pt2_model

```python
pt2_model(path: str | Path, *, name: str = '') -> Pt2Model
```

Run a standalone `.pt2` (torch.export) model.

Mirrors `onnx_model` but for `torch.export.ExportedProgram` files.

---

### Pt2Model

**Alias:** `pt2_model`

torch.export ExportedProgram inference operator.

Loads a `.pt2` file or a member of an `.axm` archive and runs
the exported program as a sequence operator.

**Args:**

- **file**: Path to .pt2 file or member name within an .axm archive.
- **axm_path**: Optional path to .axm archive containing the .pt2 member.

**Constructor:**

```python
__init__(file: str | Path = '', axm_path: str | Path = '', *, name: str = '', save: str = '')
```

**Properties:**

- **`input_shapes`** (`list[tuple[int, ...] | None]`): Shapes of the exported program's user inputs, in order; not its lifted parameters.
- **`input_shape`** (`tuple[int, ...] | None`): Shape of the exported program's first tensor user input, or `None`.
- **`output_count`** (`int`): The number of tensors the exported program returns to its caller.

**Methods:**

#### model_input_spec

```python
model_input_spec() -> tuple[list[int], str]
```

Return the exported program's input shape and its layout, NCHW.

A package records the size the program was exported at, a dynamic dim included.

---

### region_graph

```python
region_graph(file: str | Path, region: str) -> RegionGraph
```

Return a host graph the compiler left in a model, by its role or the model's names.

`region` is `'preamble'` or `'postamble'` for a model with one graph there, a
model input name (the preamble graph that reads that input) or a model output name
(the postamble graph that writes that output), as the execution plan names the model's
inputs and outputs. A host region is addressed by those names, never by a plan entry's
name (`'preamble_0'`), which is a counter the compiler chose.

A kernel that runs in a region's place often needs that graph's constants, such as a
patch embedding's weights. This reads the member the model's execution plan names off
the `.axm`, a zip file or its unpacked directory, and never opens the graph: no
onnxruntime session is built and torch is not imported. The plan is read from the
archive's `execution_plan.json`, not through `axelera.runtime`, so the read needs
no C runtime and no model load, and works on a batched model too.

**Raises:**

- **FileNotFoundError**: `file` does not exist.
- **ValueError**: Naming `file`: it cannot be read as an `.axm`; it holds no `execution_plan.json` or one that cannot be read; `region` is a plan entry name, or no host graph or more than one answers it (the message lists the keys to give); the plan names a member that is not a bare name, that the archive does not hold, that leaves an unpacked archive, or that is neither `.onnx` nor `.pt2`.

---

### RegionGraph

A host graph as the archive holds it: the bytes of one `.axm` member.

`member` is the archive member (`'host_pre.onnx'`), `format` is `'onnx'` or
`'pt2'`, and `data` is the file's bytes, to read with `onnx.load_from_string` or
`torch.export.load(io.BytesIO(data))`. `reads` are the model input names the graph
takes and `writes` the model output names it returns: the names `region_graph`
answers to. `entry` names the plan entry that runs the graph, for diagnostics only;
it is a compiler counter, and `region_graph` refuses it.

**Constructor:**

```python
__init__(entry: str, member: str, format: str, data: bytes, reads: tuple[str, ...] = (), writes: tuple[str, ...] = ())
```
