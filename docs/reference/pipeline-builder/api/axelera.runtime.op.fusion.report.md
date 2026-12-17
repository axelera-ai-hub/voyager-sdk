---
title: "axelera.runtime.op.fusion.report"
---
# `axelera.runtime.op.fusion.report`


What `optimized()` did to a pipeline, as a value: `Operator.fusion_report()`.

A report is one step per operator the profiler times, in the order they run. A step is a
`Fusion`, an operator a fusion rule built, with the operators it replaced and where it
runs, or a `Kept`, an operator that runs as it was written. Routing glue the program
implies (a private runtime operator class such as `_ListUnpack`) is profiled but is no
step. A runtime class is named by its class name, any other by its full address,
`module:QualName`.

Every value in a report is plain data, so two reports compare equal when the pipelines
run the same kernels with the same parameters, however the pipeline was grouped or
optimized. Where a step sits (`qualified_name`) is the name its profile row carries,
and is left out of that comparison.

## Summary

| Name | Description |
|------|-------------|
| [FusionReport](#fusionreport) | The steps a pipeline runs, in run order, each a `Fusion` or a `Kept`. |
| [Fusion](#fusion) | An operator a fusion rule built in place of the operators it replaced. |
| [Kept](#kept) | An operator that runs as it was written. |
| [OperatorRecord](#operatorrecord) | An operator a fused kernel replaced: its class and its parameters. |
| [Placement](#placement) | Where a fused kernel computes. |
| [fusion_report](#fusion_report) | Return what `optimized()` did to `pipeline`, as a `FusionReport`. |

---

### FusionReport

The steps a pipeline runs, in run order, each a `Fusion` or a `Kept`.

**Properties:**

- **`fusions`** (`tuple[Fusion, ...]`): The steps a fusion rule built.
- **`kept`** (`tuple[Kept, ...]`): The steps that run as written.

**Methods:**

#### as_record

```python
as_record() -> dict
```

Return the plain form, which JSON writes.

---

### Fusion

An operator a fusion rule built in place of the operators it replaced.

**Attributes:**

- **kernel** (`str`): The class of the operator built, named as `OperatorRecord.op_class` is.
- **selected_as** (`str | None`): The policy name of the kernel (see `optimizer.policies()`), for a family with several (`cl`, `simd`, `vulkan`); None for a rule that builds one kind.
- **replaced** (`tuple[OperatorRecord, ...]`): The operators it replaced, in the order they were written. A kernel that copied their parameters when it was built lists them as they were then; a fused tail kernel lists the operators it absorbed as they are now, since it reads them each time it runs.
- **placed_on** (`Placement | None`): Where the kernel was built to run; None for a kernel that does not say.
- **runs_on** (`Placement | None`): Where it runs now, which differs from `placed_on` once a kernel has fallen back to its software path. Read when the report is made.
- **qualified_name** (`str`): The name the profiler records the kernel's time under.

**Methods:**

#### as_record

```python
as_record() -> dict
```

Return the plain form, which JSON writes.

---

### Kept

An operator that runs as it was written.

**Attributes:**

- **op_class** (`str`): Its class, named as `OperatorRecord.op_class` is.
- **qualified_name** (`str`): The name the profiler records its time under.

**Methods:**

#### as_record

```python
as_record() -> dict
```

Return the plain form, which JSON writes.

---

### OperatorRecord

An operator a fused kernel replaced: its class and its parameters.

`op_class` is a runtime class's name (`Letterbox`), or another class's full
address (`my_app.steps:Decode`).
`params` are the parameters `Operator.serialize()` writes for it, every one,
None for one left unset, with arrays and model-boundary records as plain lists and
dicts. An enum member is `{'enum': ..., 'member': ...}`, a class
`{'class': ...}` and a namedtuple `{'tuple': [...], 'type': ...}`, each named
as `op_class` is, except that a name two runtime classes share keeps its full
address. A class no tag names back, such as an enum `op.load_classes` made or a
class a function builds, is `{'class': ...}` with its full address, and an enum
also with its `members`; a namedtuple of such a class is `{'tuple': [...],
'type': {'class': ...}}` and a member `{'enum': {'class': ..., 'members_digest':
...}, 'member': ...}`. These tags are the same inside another value. A value that
is neither plain data nor a dataclass is named by its class, as `'<module.Class>'`.

**Methods:**

#### classmethod of

```python
of(operator: Operator) -> OperatorRecord
```

Return the record of `operator` as it is now.

#### as_record

```python
as_record() -> dict
```

Return the plain form, which JSON writes.

---

### Placement

Where a fused kernel computes.

opencl and vulkan are GPU compute; cpu is native code on the host, whichever
instruction set it selects per call; software is the reference path a kernel runs
where it has no native one, or after its native one failed.

**Members:**

- `opencl` = `'opencl'`
- `vulkan` = `'vulkan'`
- `cpu` = `'cpu'`
- `software` = `'software'`

---

### fusion_report

```python
fusion_report(pipeline: Operator) -> FusionReport
```

Return what `optimized()` did to `pipeline`, as a `FusionReport`.

Every operator has the same call as a method, `pipeline.fusion_report()`. The
report has one step per operator the profiler times, in run order: a `Fusion`
for an operator a fusion rule built, and a `Kept` for one that runs as written.
On a pipeline that was not optimized every step is a `Kept`. `str()` of the
report prints one step per line, and `as_record()` gives the same as plain data
to write as JSON.

**Args:**

- **pipeline**: The pipeline, optimized or not.

**Examples:**

```python
pipeline = op.seq(op.letterbox(640, 640), op.to_tensor()).optimized()
print(pipeline.fusion_report())
# On a host with an OpenCL GPU (a parameter list shortened to ...):
# ResizeClOperator: ResizeClOperator [cl] on opencl, replacing
#     Letterbox(width=640, height=640, ..., fill_color={'tuple': [114, 114, 114]})
# ToImageTensor: ToImageTensor, as written
# ToDtype: ToDtype, as written
```
