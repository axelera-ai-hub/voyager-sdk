---
title: "axelera.runtime.op.axe"
---
# `axelera.runtime.op.axe`


AXE format support for model pipeline packaging.

This module provides functionality for saving and loading .axe files,
which are ZIP archives containing complete inference pipelines
(preprocessing + model + postprocessing) in a portable format.

An .axe holds the pipeline as it was built. Fusion picks its kernels for the
host it runs on, so `save_axe` refuses a pipeline that `.optimized()` rewrote,
and whoever loads the package optimizes it for their own machine.

Example:
    pipeline = op.seq(
        op.letterbox(640, 640),
        op.totensor(),
        op.load('model.axm'),
        op.decode_detections(algo='yolov8', num_classes=80, name='decode'),
        op.nms(name='nms'),
        op.to_image_space(),
        op.ax_detection(class_id_type=op.CocoClasses),
    )
    pipeline.save_axe('detector.axe', name='YOLOv8n COCO', task='detection')

    # Load, optimize for this host, and use
    detector = op.load('detector.axe').optimized()
    detector.node(name='nms').max_boxes = 200  # Retune a named operator
    detections = detector(image)

## Summary

| Name | Description |
|------|-------------|
| [AxeOperator](#axeoperator) | Pipeline loaded from .axe file. |
| [IncompatibleAxeError](#incompatibleaxeerror) | Raised when this installation cannot load a package. |
| [load_axe](#load_axe) | Load an .axe pipeline package. |

---

### AxeOperator

**Alias:** `axe_operator`

Pipeline loaded from .axe file.

`op.load('pipeline.axe')` and `load_axe` return one; you do not construct it
directly.

**Attributes:**

- **op**: Reconstructed root Operator
- **name** (`str`): Pipeline name (from manifest or load param)
- **file**: Source .axe file path
- **manifest** (`dict[str, Any]`): Original pipeline.toml content

**Constructor:**

```python
__init__(op: Operator, manifest: dict[str, Any], name: str = '', file: str = '')
```

**Methods:**

#### optimized

```python
optimized(policy: str | None = 'inherit') -> AxeOperator
```

Return the package's pipeline with the registered fusions applied.

An .axe stores its pipeline unoptimized, so the process that loads it
optimizes it for its own host with this call.

#### info

```python
info() -> dict[str, Any]
```

Get pipeline metadata without running inference.

**Returns:** `dict[str, Any]`: Metadata dict with name, description, input_shape, etc.

---

### IncompatibleAxeError

Raised when this installation cannot load a package.

One class for every refusal a release difference may explain: the schema is
newer than this reader understands, the pipeline names a built-in operator this
release lacks, or the pipeline could not be rebuilt. The message names the
release that wrote the package. Where a release difference does explain the
failure it says what to install; a rebuild that failed for another reason is
raised with `remedy=False`, naming both releases and no remedy.

**Attributes:**

- **written_by**: the axelera-rt version that wrote the package; None when the package predates the field, '' when it was written with no axelera-rt installed.
- **installed**: the axelera-rt version running here, '' if it is not installed.

**Constructor:**

```python
__init__(message: str, written_by: str | None = None, installed: str = '', *, remedy: bool = True)
```

---

### load_axe

```python
load_axe(path: str, *, name: str = '') -> AxeOperator
```

Load an .axe pipeline package.

Logs a warning when the package records an axelera-rt release other than the
one running here, even though it loaded.

**Args:**

- **path**: Path to .axe file
- **name**: Optional name override

**Returns:** `AxeOperator`: AxeOperator instance

**Raises:**

- **FileNotFoundError**: If file doesn't exist
- **IncompatibleAxeError**: If the major schema version is newer than this runtime2 reads, or the pipeline cannot be rebuilt here. The cause is chained. Where a release difference explains it (a TypeError, ValueError, KeyError, AttributeError, ImportError or NotImplementedError, such as an operator, parameter or operator field this release does not have or read, or a value of the wrong declared type), the message names the axelera-rt release to install; for any other cause it names both releases and no remedy.
- **(OSError, MemoryError)**: Raised as they are when the rebuild meets them, since no release changes a missing device or a full disk.
- **ImportError**: If a step the package needs comes from a module this process has not imported.
- **ValueError**: If the pipeline names an operator its `[requires]` list does not.
