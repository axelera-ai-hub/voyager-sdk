---
title: "axelera.runtime API"
---
# axelera.runtime API

## Introduction

The axelera.runtime API provides low-level control over Axelera AI devices (Metis and Europa) through a hierarchical object model. All objects are owned by a Context, which manages device connections and model instances. Models run quantized INT8 inference requiring explicit padding, quantization, depadding, and dequantization transformations.

**Object Hierarchy:**
```
Context (root, manages all resources)
├── Model (loaded model metadata and weights)
└── Connection (reserved hardware resources)
    └── ModelInstance (executable model on hardware)
```

When Context is released, all child objects are automatically released.

**Quantized Inference Pipeline:**
```
Float32 Input
    ↓ Quantization
INT8 Quantized
    ↓ Padding
INT8 Padded
    ↓ Inference (AIPU)
INT8 Padded Output
    ↓ Depadding
INT8 Unpadded
    ↓ Dequantization
Float32 Output
```

For detailed tutorials and examples, see [Quick Start: Integrating Axelera Inference](../../tutorials/axruntime-python/axruntime-python-quickstart.md).

## Objects

### *class* axelera.runtime.Object

Abstract base class for all objects in the runtime.

All objects created by the runtime are owned by the Context that created
them.  When the Context is released, all objects created by it are also
released.

#### context

Reference to the [`Context`](#class-axeleraruntimecontext) that owns this object.

#### release()

Release the object and all its children.

### *class* axelera.runtime.Context

Bases: [`Object`](#class-axeleraruntimeobject)

The Context object is the root object of the runtime.

A Context is used to create and manage all other objects in the runtime. When Context is released, all child objects (Models, Connections, ModelInstances) are automatically released. This parent-child ownership model ensures proper resource cleanup.

Best practice is to use the context manager pattern:

```python
with axr.Context() as context:
    devices = context.list_devices()
    # Resources automatically released when exiting with block
```

Alternatively, you can call release() explicitly to release the context and all its children:

```python
context = axr.Context()
try:
    # Use context
finally:
    context.release()  # Ensures cleanup even if exception occurs
```

#### configure_device(device, \*\*kwargs)

Configure device clock speeds and utilization. Default settings are sufficient for most applications.

**Note:** MVM utilization must be configured for some models on Axelera Embedded M.2 boards (110m/113m). Check the compiler settings for your model, or set utilization here to apply to all models.

Returns True if the configuration setting is complete, False if it is pending. Configuration changes are asynchronous - use [`device_ready()`](#device_readydevice) to poll for completion.

**Example** (changing configuration on two devices):

```python
res0 = context.configure_device(device0, clock_profile=400)
res1 = context.configure_device(device1, clock_profile=400)
while not res0 or not res1:
    time.sleep(0.05)
    res0 = context.device_ready(device0)
    res1 = context.device_ready(device1)
```

Valid properties are:

| Property | Default | Description |
|----------|---------|-------------|
| `reboot` | 0 | If 1, reboot the device before applying the configuration. |
| `clock_profile` | 800 / 1200 | Device clock profile in MHz; the default is 800 on Metis and 1200 on Europa. |
| `clock_profile_core_N` | 800 / 1200 | Per-core clock profile in MHz, N from 0 to `subdevice_count - 1`; same defaults. |
| `mvm_utilisation_core_N` | 100 | Per-core MVM utilization limit as a percentage. Only published where the host can set a desired limit (`BoardCapability.host_mvm_limit`); absent elsewhere. |
| `device_firmware` | 0 | 1 to check and reload the firmware if necessary, `force` to force a reload. |
| `power_limit` | 0.0 | Power limit in watts before throttling is applied, within the range the board reports through libaxldev. 0 or `off` deactivates the loop where it can be deactivated (the limit is then its maximum) and is refused where the loop always runs, as on Europa. |
| `sw_throttling` | device setting | Software thermal throttling, as `temp_threshold:temp_hysteresis[:mvm_limit]`. |
| `hw_throttling` | device setting | Hardware thermal throttling, same format as `sw_throttling`. |
| `freq_downscaling` | device setting | Thermal frequency downscaling, same format as `sw_throttling`. |
| `pvt_warning_threshold` | device setting | PVT sensor warning threshold, in degrees Celsius. |
| `persist` | 1 | A reserved control key rather than a device property. Set it to 0 or `false` to apply the configuration to the live device without writing the persistent key to the device config file. |

The keyword arguments are passed to the C API unchanged, so the keys are those of [axr_configure_device](axruntime-cpp.md#function-axr_configure_device). `power_limit` is the only persistent key: it is written to the device config file and restored on the next `configure_device()` call, unless `persist=0` is given. Every other key applies to the live device only.

* **Return type:**
  `bool`

#### device_connect(device=None, num_sub_devices=1, \*\*kwargs)

Connect to one or more AIPU cores on a device.

This reserves the AIPU cores exclusively for this process. Other processes cannot use these cores until Connection.release() is called.

The returned Connection object is used to load models and run them on the reserved cores.

**Parameters:**
* `device` - Device to connect to:
  * `None`: Auto-select available device (default)
  * `int`: Device index (e.g., `0` for first device)
  * `str`: Device name (e.g., `"metis-0-4-0"` or `"europa-0-2-0"`)
* `num_sub_devices` - Number of AIPU cores to reserve (1-4 on Metis, 1-8 on Europa). Should match model batch_size.
* `**kwargs` - Connection properties, passed to the C API unchanged:

| Property | Default | Description |
|----------|---------|-------------|
| `device_firmware_check` | 1 | If 1, check the firmware version of the device and reload if necessary. Set to 0 to speed up the connection. |
| `target` | | Set to `"simulator"` to run models on the simulator instead of a physical device. Requires `axelera-runtime[simulator]` to be installed. |

Any other keyword is reserved for internal use.

* **Return type:**
  [`Connection`](#class-axeleraruntimeconnection)

**Example:**
```python
batch_size = model.inputs()[0].shape[0]  # Read from model
conn = context.device_connect(device=None, num_sub_devices=batch_size)
```

#### device_ready(device)

Returns True if the configuration setting is complete, False if it is pending.

* **Return type:**
  `bool`

#### list_devices()

List all devices on the system.

* **Return type:**
  `list`[[`DeviceInfo`](#class-axeleraruntimedeviceinfo)]

**Example:**
```python
devices = context.list_devices()
print(f"Found {len(devices)} device(s)")
for i, device in enumerate(devices):
    print(f"  Device {i}: {device.name}, {device.subdevice_count} cores")
```

Use device index, name string, or None (auto-select) with [`device_connect()`](#device_connectdevicenone-num_sub_devices1-kwargs).

#### load_model(path)

Load a compiled model from a file.

The path points to `model.json`. The model directory should also contain `manifest.json` (quantization metadata) and compiled weights. The returned Model can be loaded onto multiple Connection objects using Connection.load_model_instance().

* **Return type:**
  [`Model`](#class-axeleraruntimemodel)

**Example:**
```python
model = context.load_model("build/yolo11s-coco-onnx/model.json")
input_infos = model.inputs()
output_infos = model.outputs()
batch_size = input_infos[0].shape[0]
```

#### read_device_configuration(device)

Read all available configuration properties of the device.

* **Return type:**
  `dict`[`str`, `str`]

#### release()

Release the context and all its children.

This function is called automatically when Context is used as a context
manager.

### *class* axelera.runtime.Connection

Bases: [`Object`](#class-axeleraruntimeobject)

A connection to one or more AIPU cores on a device.

#### load_model_instance(model, \*\*kwargs)

Load a model onto the AIPU cores and create a ModelInstance.

Each ModelInstance is tied to its Connection and should only be used by one thread. For parallel execution, create multiple Connection/ModelInstance pairs.

Valid kwargs are:

| Property | Default | Description |
|----------|---------|-------------|
| `aipu_cores` | 1 | L2 resources to allocate for the model; set to the batch size. Each core is 25% of the device L2 on Metis and 12.5% on Europa. Should match `num_sub_devices`. |
| `num_sub_devices` | 1 | Number of AIPU cores for this instance; set to the batch size of the model. |
| `input_dmabuf` | 0 | True if the input arguments are dmabuf file descriptors. |
| `output_dmabuf` | 0 | True if the output arguments are dmabuf file descriptors. |
| `device_profiling` | 1 | True to enable device profiling. This is enabled by default; pass 0 to turn it off. |
| `host_profiling` | 0 | True to enable host profiling. |
| `double_buffer` | 0 | True to enable double buffering: DMA pipelining for higher throughput, at the cost of 2 frames of latency. See the [Double Buffering guide](../../tutorials/axruntime-python/double-buffering.md). |
| `stream_tasklist` | 1 | True to stream the task list to the device. |
| `elf_in_ddr` | 1 | True if the model was compiled with `elf_in_ddr` as True. |
| `async_mode` | 0 | True to submit frames with [`run_async()`](#run_asyncinputs-outputs-callback) so that several can be in flight on one instance. Supported only for batch-size-1 models. |
| `max_inflight` | 0 | Maximum number of frames executing on the device at once; the runtime keeps one set of device buffers per in-flight frame. Used only when `async_mode` is set; 0 lets the runtime choose. |
| `max_pending` | 0 | Maximum number of submitted frames the runtime holds on the host, including those in flight; a further submission is refused with `RuntimeError` until one completes. Keep it larger than `max_inflight` so that a frame is ready behind each one executing. Used only when `async_mode` is set; 0 lets the runtime choose (twice `max_inflight`). |

The keyword arguments are passed to the C API unchanged, so the keys are those of [axr_load_model_instance](axruntime-cpp.md#function-axr_load_model_instance). A key that is not in this table raises `InvalidArgument`. Boolean properties accept `1`, `0`, `True` and `False`.

* **Return type:**
  [`ModelInstance`](#class-axeleraruntimemodelinstance)

**Example:**
```python
batch_size = model.inputs()[0].shape[0]
num_cores = context.list_devices()[0].subdevice_count  # 4 on Metis, 8 on Europa
num_instances = num_cores // batch_size

instances = []
for i in range(num_instances):
    conn = context.device_connect(device=None, num_sub_devices=batch_size)
    instance = conn.load_model_instance(
        model,
        num_sub_devices=batch_size,
        aipu_cores=batch_size
    )
    instances.append(instance)
```

### *class* axelera.runtime.Model

Bases: [`Object`](#class-axeleraruntimeobject)

A model object that can be loaded onto multiple Connection objects.

#### Properties

Every key the compiler recorded in the model's properties becomes a string attribute of the `Model`. The keys are those of [axr_get_model_properties](axruntime-cpp.md#function-axr_get_model_properties); in this version they are:

| Key | Description |
|-----|-------------|
| `preamble_graph` | Relative path to a preamble ONNX file containing the initial nodes of the model, which the compiler removed for execution on the host. Empty if none were extracted. If present, execute this ONNX graph before AIPU inference. The path is relative to the model directory. |
| `postamble_graph` | Relative path to a postamble ONNX file containing the final nodes of the model, which the compiler removed for execution on the host. Empty if none were extracted. If present, execute this ONNX graph after AIPU inference (depad, transpose and dequantize first). The path is relative to the model directory. See the [Postamble Processing guide](../../tutorials/axruntime-python/postamble-processing.md). |
| `input_tensor_layout` | Always NHWC in this version. AIPU outputs are also NHWC; transpose to NCHW if an ONNX postamble graph needs it. |
| `metadata` | Model metadata recorded by the compiler. |
| `manifest_version` | Version of the model manifest. |
| `model_lib_file` | Relative path to the compiled model library. |
| `quantized_model_file` | Relative path to the quantized model. |
| `input_shapes_original` | Input shapes before any padding or reshaping applied by the compiler. |
| `output_shapes_original` | Output shapes before any padding or reshaping applied by the compiler. |

#### inputs()

Return information about the input tensors to the model.

* **Return type:**
  `list`[[`TensorInfo`](#class-axeleraruntimetensorinfo)]

Use this to get tensor shapes, quantization parameters, and padding information for preprocessing. See [`TensorInfo`](#class-axeleraruntimetensorinfo) for details.

**Example:**
```python
input_infos = model.inputs()
batch_size = input_infos[0].shape[0]
# Allocate input buffers
inputs = [np.zeros(info.shape, info.dtype) for info in input_infos]
```

#### outputs()

Return information about the output tensors of the model.

* **Return type:**
  `list`[[`TensorInfo`](#class-axeleraruntimetensorinfo)]

Use this to allocate output buffers and get quantization parameters for postprocessing.

**Example:**
```python
output_infos = model.outputs()
# Allocate output buffers
outputs = [np.zeros(info.shape, info.dtype) for info in output_infos]
```

### *class* axelera.runtime.ModelInstance

Bases: [`Object`](#class-axeleraruntimeobject)

A model instance that has been loaded onto a Connection object. Each ModelInstance should only be used by one thread.

#### run(inputs, outputs)

Execute inference synchronously. This call blocks until the AIPU completes.

For maximum throughput, create one worker thread per ModelInstance. While one thread waits for inference, the OS can schedule other workers. See [Basic Usage Tutorial - Worker Threads](../../tutorials/axruntime-python/basic-usage-tutorial.md#step-6-running-inference-with-worker-threads).

**Parameters:**
* `inputs` - List of input numpy arrays (or dmabuf file descriptors if `input_dmabuf=True`). Arrays are modified in-place and can be reused across multiple run() calls.
* `outputs` - Pre-allocated output numpy arrays (or dmabuf file descriptors if `output_dmabuf=True`). Results are written in-place.

**Buffer reuse:** The same input and output buffers can be reused for all inferences. Allocate once during initialization.

On failure, an exception is raised.

* **Return type:**
  `None`

**Example:**
```python
# Pre-allocate buffers once
inputs = [np.zeros(info.shape, info.dtype) for info in model.inputs()]
outputs = [np.zeros(info.shape, info.dtype) for info in model.outputs()]

# Reuse for all inferences
for image in images:
    inputs[0][:] = preprocess(image)  # Copy data into buffer
    instance.run(inputs, outputs)     # Blocking call
    result = postprocess(outputs[0])
```

#### run_async(inputs, outputs, callback)

Submit one frame without waiting for it. The instance must have been loaded with `async_mode=1`.

`callback(result)` is called once when the frame completes, usually from a runtime thread. A frame that fails to start is completed on the calling thread before `run_async()` returns, and a frame still queued at `release()` on the releasing thread, so do not hold a lock the callback takes across either call. The runtime thread that calls `callback` also drives every other frame on the connection, so a slow or blocking callback holds them all up: return quickly and hand postprocessing to another thread. `result` is an `axelera.runtime.axruntime.Result`. An exception raised by `callback` is logged and suppressed.

**Parameters:**
* `inputs`, `outputs` - As for [`run()`](#runinputs-outputs). Keep both alive and unmodified until `callback` runs; use a separate set of buffers for each frame in flight.
* `callback` - Called with the frame's result.

On submission failure an exception is raised and `callback` is not called. Submitting more than `max_pending` frames at once fails. Releasing the instance waits for running frames; frames still queued complete with an error.

* **Return type:**
  `None`

## Types

### *class* axelera.runtime.BoardType

```
class BoardType(enum.Enum):
    alpha_pcie = 0
    alpha_m2 = 1
    pcie = 2
    m2 = 3
    devboard = 4
    sbc = 5
    europa_devboard = 6
    europa_pcie = 7
    chipdown = 8
    unknown = 9
```

`chipdown` is a customer board design around the Metis chip. What it provides
beyond the chip is the customer's choice: check `DeviceInfo.board_capabilities`
rather than the board type.

### *class* axelera.runtime.BoardCapability

```
class BoardCapability(enum.IntFlag):
    board_controller_link = 1 << 0
    axelera_board_controller = 1 << 1
    power_sensors = 1 << 2
    power_limit = 1 << 3
    board_temp_sensors = 1 << 4
    host_mvm_limit = 1 << 5
    sw_throttling = 1 << 6
```

What a device offers to the host. Anything that depends on what a board or its
firmware provides is decided on these bits, never on the board type or the
hardware generation. A board controller counts only when the chip can talk to
it. `reboot` and the `board_controller_*` fields of `DeviceInfo` need
`board_controller_link`, `power_limit` needs `power_limit`,
`mvm_utilisation_core_N` needs `host_mvm_limit`, `sw_throttling` and
`freq_downscaling` need `sw_throttling`. A `power_limit` value must lie in the
range the board reports through libaxldev, and `off` (or 0) is accepted only
where the loop can be deactivated. `power_limit` implies
`power_sensors`; the reverse does not hold. The mask is 64 bits wide.

### *class* axelera.runtime.DeviceInfo

Information about an available Axelera device.

Returned by [`Context.list_devices()`](#list_devices). Use the `name` field to target a specific device with [`device_connect()`](#device_connectdevicenone-num_sub_devices1-kwargs).

- `name: str` <br>_Device name (e.g., "metis-0-3-0" or "europa-0-2-0"). Use this with `device_connect(device=name)`._

- `subdevice_count: int` <br>_Number of AIPU cores on the device: 4 on Metis, 8 on Europa._

- `max_memory: int` <br>_Maximum memory available on the device._

- `in_use: bool` <br>_Whether any cores are in use._

- `in_use_by: str` <br>_Username and process ID using the device, comma separated._

- `board_type: BoardType` <br>_The board type of the device._

- `firmware_version: str` <br>_The firmware version of the device, for example v1.1.0-rc5-2-g1234567._

- `board_revision: int` <br>_The board revision of the device._

- `flashed_firmware_version: str` <br>_The version of the firmware stored in flash memory of the device._

- `board_controller_firmware_version: str` <br>_The board controller firmware version on the device._

- `board_controller_board_type: str` <br>_The board controller board type, `N/A` when no board controller is linked to the chip._

- `board_capabilities: BoardCapability` <br>_What the board provides. Queried from the device on first use, so the `DeviceInfo` must come from `Context.list_devices`._

- `has_board_controller_link: bool` <br>_Shorthand for `BoardCapability.board_controller_link in board_capabilities`: a board controller is linked to the chip. One that only the host manages does not count._

**Note:** In the current SDK version, the `max_memory`, `in_use` and `in_use_by` fields are not populated.

### *class* axelera.runtime.TensorInfo

Information about a tensor input/output.

TensorInfo provides tensor shape, quantization parameters, and padding information needed for preprocessing and postprocessing. Use `unpadded_shape` for preprocessing (resize target dimensions), and `shape` for buffer allocation (includes hardware padding).

**Input preprocessing pipeline:**
```python
# 1. Quantize: float32 → int8
quantized = np.round((normalized / input_info.scale) + input_info.zero_point)
quantized = quantized.clip(-128, 127).astype(np.int8)

# 2. Pad: Add hardware alignment (skip batch dimension)
padded = np.pad(quantized, input_info.padding[1:],
                mode='constant', constant_values=input_info.zero_point)
```

**Output postprocessing pipeline:**
```python
# 1. Depad: Remove alignment padding
depadded = output[tuple(slice(b, -e if e else None)
                        for b, e in output_info.padding)]

# 2. Dequantize: int8 → float32
result = (depadded.astype(np.float32) - output_info.zero_point) * output_info.scale
```

- `shape: tuple[int, ...]` <br>_Full tensor shape including hardware padding. Use this for buffer allocation: `np.zeros(info.shape, info.dtype)`._

- `dtype: np.dtype = np.int8` <br>_Data type of the tensor. Always `np.int8` for quantized inference._

- `name: str = ''` <br>_The name of the tensor._

- `padding: list[tuple[int, int]]` <br>_Padding per dimension as `[(start0, end0), (start1, end1), ...]`. Format matches `numpy.pad`. For inputs, typically only channel dimension (index 3) has padding. For input preprocessing, use `padding[1:]` to skip batch dimension._

- `scale: float = 1.0` <br>_Quantization scale factor. Input: `quantized = (float / scale) + zero_point`. Output: `float = (int8 - zero_point) * scale`._

- `zero_point: int = 0` <br>_Quantization zero point. Use this as the constant value when padding (not zero)._

**Properties**

- `size: int` <br>_The size of the tensor in bytes._

- `unpadded_shape: tuple[int, ...]` <br>_Logical shape without padding. Use this for preprocessing resize target dimensions._

## Exceptions

### *exception* axelera.runtime.ConnectionError

Raised when device connection fails. Check device availability with [`list_devices()`](#list_devices).

### *exception* axelera.runtime.DeviceInUse

Raised when attempting to connect to AIPU cores already reserved by another process.

### *exception* axelera.runtime.IncompatibleDevice

Raised when model requires hardware features not available on the device.

### *exception* axelera.runtime.InternalError

Raised for internal runtime errors.

### *exception* axelera.runtime.InvalidArgument

Raised for invalid parameters (e.g., requesting more cores than available, invalid buffer shapes).

### *exception* axelera.runtime.InvalidConfiguration

Raised when [`configure_device()`](#configure_devicedevice-kwargs) receives invalid configuration values.

### *exception* axelera.runtime.NotImplemented

Raised when using features not yet implemented in current SDK version.

### *exception* axelera.runtime.Pending

Raised when operation is still in progress. Poll with [`device_ready()`](#device_readydevice) for configuration operations.

### *exception* axelera.runtime.UnknownError

Raised for unexpected or unknown errors.
