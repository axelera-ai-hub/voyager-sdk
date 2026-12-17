---
title: "axelera.runtime.profiler"
---
# `axelera.runtime.profiler`


Lightweight operator profiler for Pipeline Builder pipelines.

This module provides embedded profiling for Pipeline Builder operators with minimal
overhead.
Profiling is embedded directly in the operator execution path to preserve
buffer reuse and operator fusion optimizations. Work that never becomes an Operator
(e.g., `Scheduler.stream()`'s source pull) records through `record_stage()` instead,
landing in the same `records` list and the same `summary()` table under `kind='stage'`.

Key Features:
    - Minimal overhead: ~77ns per operator when disabled (0.0023% CPU)
    - Thread-safe: one profiler instance can record from many worker threads
    - Plugin design: No hard dependencies, optional import
    - Preserves optimizations: No wrapper layers that break buffer reuse

Usage:
    Basic profiling with context manager. Import from `axelera.runtime`: the
    `axelera.runtime` facade exposes `profiler` as an attribute, so
    `from axelera.runtime.profiler import OperatorProfiler` raises ModuleNotFoundError.

        >>> from axelera.runtime import op, profiler
        >>>
        >>> pipeline = op.seq(op.letterbox(640, 640), op.load('yolov8n-coco'))
        >>> prof = profiler.OperatorProfiler()
        >>> with prof:
        ...     result = pipeline(image)
        >>> stats = prof.summary()
        >>> print(stats)

    Integration with benchmarking:
        >>> prof = profiler.OperatorProfiler()
        >>> with prof:
        ...     for _ in range(100):
        ...         result = pipeline(image)
        >>> stats = prof.summary()
        >>> for name, metrics in stats.items():
        ...     print(f"{name}: {metrics['mean_ms']:.3f} ms")

    A running app: attach a profiler to the scheduler, keep the last ten seconds, and
    read the rows from any thread while frames run.
        >>> prof = profiler.OperatorProfiler(gil=True, window_seconds=10)
        >>> scheduler.current().attach_profiler(prof)
        >>> for row in prof.rows():
        ...     print(f"{row.qualified_name}: {row.mean_ms:.3f} ms, {row.gil_mean_ms:.3f} locked")

    `rows()` and `summary()` are a snapshot of the records taken under the
    profiler's lock when they are called.

Thread Safety:
    A single OperatorProfiler instance can be shared across the scheduler's worker
    pool: the scheduler puts the submitting thread's profiler in scope for
    each task (pool threads do not inherit the caller's context vars), and appends
    are lock-protected. This is what lets a benchmark profile a pipeline running
    with `max_in_flight > 1` (multiple AIPU cores in flight) instead of falling back
    to a serial run to get a profile at all. The records of frames in flight together
    interleave and overlap in wall clock (see `summary()`).

See Also:
    The Pipeline Builder Profiling guide (profiling.md): how to read the report these
    fields produce, plus the py-spy recipe for GIL-level profiling questions
    this module does not answer.

## Summary

| Name | Description |
|------|-------------|
| [GpuTiming](#gputiming) | What the GPU did during one operator call, beside what the host did. |
| [OperatorProfiler](#operatorprofiler) | Lightweight operator profiler for Pipeline Builder pipelines. |
| [ProfileRecord](#profilerecord) | Single timing record for an operator execution or a named pipeline stage. |
| [ProfileRow](#profilerow) | The statistics of one operator or stage over the records a profiler holds. |
| [ResourceMonitor](#resourcemonitor) | Per-process CPU% and peak-RSS sampler exposed as a context manager. |
| [achieved_in_flight_depth](#achieved_in_flight_depth) | Average number of frames actually in flight, by Little's Law (L = lambda * W). |
| [blocked_label](#blocked_label) | '', 'BLOCKED', or 'STRONGLY BLOCKED' from how far wall time exceeds cpu time. |
| [boundary_sizes](#boundary_sizes) | Per boundary tensor: the bytes crossing between host and chip against their data. |
| [constant_sizes](#constant_sizes) | Per host constant the plan feeds a device input: the bytes copied into it each frame. |
| [debug_logging_warning](#debug_logging_warning) | Warning string if `logger_name` would emit DEBUG records right now, else None. |
| [device_occupancy_pct](#device_occupancy_pct) | Device occupancy: percentage of the DEVICE's core-time actually busy. |

---

### GpuTiming

What the GPU did during one operator call, beside what the host did.

The GPU, not the AIPU: everything else in this module and in `bench` calls
the AIPU "the device" (`device_ms`, `DEVICE WAIT`, `device_throughput`), so
this one is named for what it measures: the kernel an operator submits,
on OpenCL or on Vulkan compute, timed by the GPU's own clock.

**Attributes:**

- **staged** (`bool`): The result of this call had to be copied into the caller's buffer: on OpenCL the driver declined the zero-copy output map, on Vulkan the device could not import the caller's memory, and on either the model input's dma_buf was not written in place, whether the import was refused or never tried, so the operator copies into it. Always measured, whether or not the queue was armed (see below), which makes it the one fact about the GPU that a run in its shipped configuration can still report. It is also the assumption most likely to differ between platforms, and nothing else in the pipeline can report that it failed. Never set for a dma_buf output, which the kernel writes in place.
- **queue_ns** (`int | None`): QUEUED->SUBMIT: the command waiting in the host queue before the driver submitted it. OpenCL only.
- **submit_ns** (`int | None`): SUBMIT->START: the command submitted but not yet running. Waiting behind other threads' commands on the shared queue lands here or in queue_ns, depending on the driver. OpenCL only.
- **exec_ns** (`int | None`): START->END: the kernel itself.
- **copy_ns** (`int | None`): What copying a staged output into the caller's buffer cost. On OpenCL, the map that brought it back, its own START->END, plus the host memcpy; on Vulkan, the host copy back after the dispatch. A copy the operator makes itself, into a model input buffer it could not write in place, is timed on the host. Set only on a staged call, and only when the copy was measured.

`None` in an interval means it was not measured. On OpenCL that is all
three when the context was not armed, so the driver stamped nothing (arm it
with `scheduler.current().cl_profiling = True`, which only works before the
OpenCL queue exists; see `Scheduler.cl_profiling`). A Vulkan operator needs
no arming and always carries `exec_ns`, but never `queue_ns` or
`submit_ns`: Vulkan has nothing standing for QUEUED and SUBMIT. `None`
rather than `0` because "nothing was measured" and "took no measurable time"
are different answers and a report has to be able to print them
differently. Together with `ProfileRecord.gpu` being `None` for an operator
that runs no kernel at all, that is three states in three representations.
`copy_ns` is `None` when the copy was not measured: a map-back on an unarmed
OpenCL queue, which the driver does not stamp, and every call whose output was
not staged, because nothing was copied. A copy the operator times on the host
is measured on an unarmed queue too, so `copy_ns` can be set where the three
intervals are `None`.

**Constructor:**

```python
__init__(staged: bool, queue_ns: int | None = None, submit_ns: int | None = None, exec_ns: int | None = None, copy_ns: int | None = None)
```

**Methods:**

#### classmethod from_kernel_timing

```python
from_kernel_timing(timing: Any) -> GpuTiming
```

Convert one `_core.ClKernelTiming` into the reporting form above.

The three validity flags are the whole of the conversion. An interval
whose flag is false is a zero that means nothing (an unarmed OpenCL
queue, stamps out of order, a Vulkan dispatch, which has no QUEUED or
SUBMIT, or an output that was not copied), so it becomes `None` here
rather than traveling into the report as a measurement.

---

### OperatorProfiler

Lightweight operator profiler for Pipeline Builder pipelines.

Captures per-operator execution timing with minimal overhead. When enabled,
the profiler hooks into the operator execution path to time each operator.

Thread-safe: one instance can be shared across the scheduler's worker pool
(see module docstring); record() is lock-protected against concurrent
appends from multiple worker threads.

**Usage:**

Context manager (recommended):
    >>> profiler = OperatorProfiler()
    >>> with profiler:
    ...     result = pipeline(image)
    >>> stats = profiler.summary()

Manual control:
    >>> profiler = OperatorProfiler()
    >>> profiler.enable()
    >>> result = pipeline(image)
    >>> profiler.disable()
    >>> stats = profiler.summary()

Attached to a scheduler, from any thread, for the frames it runs:
    >>> profiler = OperatorProfiler(window_seconds=10)
    >>> scheduler.current().attach_profiler(profiler)
    >>> rows = profiler.rows()  # any time, from any thread
    >>> scheduler.current().detach_profiler()

**Performance:**

- Disabled overhead: ~77ns per operator (negligible)
- Enabled overhead: ~2-5 us per operator (acceptable for benchmarking)
- For 10-operator pipeline @ 30fps: 0.0023% CPU overhead when disabled

**Attributes:**

- **records** (`list[ProfileRecord]`): The ProfileRecord instances captured, oldest first. With `window_seconds`, those of the last that many seconds, plus at most an eighth of a window more until the next append drops them; `rows()` and `summary()` read the window exactly. Change it only through `reset()`.
- **gil** (`bool`): Whether records measure the time the interpreter lock was held
- **window_seconds** (`float | None`): How many seconds of records are kept, or None for all

**Constructor:**

```python
__init__(*, gil: bool = False, window_seconds: float | None = None)
```

**Properties:**

- **`gil`** (`bool`): Whether records measure the time the interpreter lock was held.
- **`window_seconds`** (`float | None`): How many seconds of records are kept, or None for all of them.

**Methods:**

#### record

```python
record(operator: Any, elapsed_seconds: float, cpu_seconds: float = 0.0, scope: tuple[str, ...] = (), *, minor_faults: int = 0, gil_seconds: float | None = None, gpu: GpuTiming | None = None) -> None
```

Record timing for one operator execution.

The pipeline calls this automatically when profiling is enabled.
Not typically called by user code. Safe to call from multiple worker threads
at once (e.g., a `Scheduler.stream()` run with `max_in_flight > 1`): appends are
lock-protected, so concurrent frames on different cores never lose a record.

**Args:**

- **operator**: Operator instance (must have name attribute or __class__.__name__)
- **elapsed_seconds**: Wall-clock execution time in seconds
- **cpu_seconds**: CPU time the executing thread spent (time.thread_time() delta)
- **scope**: Names of the containers the op ran inside, outermost first
- **minor_faults**: Minor page faults the executing thread took during the call
- **gil_seconds**: Time the executing thread held the interpreter lock during the call. The runtime passes it only to a profiler made with `gil=True`.
- **gpu**: What the GPU did during the call, from the operator's own `take_gpu_timing()`; `None` for an operator that runs no OpenCL kernel

**Example:**

>>> # Called internally by the pipeline:
>>> start = time.perf_counter()
>>> cpu_start = time.thread_time()
>>> result = operator(data)
>>> elapsed = time.perf_counter() - start
>>> cpu_elapsed = time.thread_time() - cpu_start
>>> profiler.record(operator, elapsed, cpu_elapsed, ('yolov8n-coco',),
...                 minor_faults=550)

#### record_stage

```python
record_stage(name: str, elapsed_seconds: float, cpu_seconds: float = 0.0, *, minor_faults: int = 0, gil_seconds: float | None = None) -> None
```

Record timing for one named pipeline stage that is not an Operator.

Some pipeline work never becomes an `Operator` and so cannot reach
`record()` at all: the leading example is `Scheduler.stream()`'s
source pull: a `cv.Reader`/`VideoSource` is not, and should not become,
an Operator just so its decode cost can be timed. `record_stage()` is
the entry point for that case: same lock-protected append as `record()`
so it is exactly as thread-safe, but keyed by a plain
name instead of an operator instance.

The resulting record carries `kind='stage'`, and `summary()` folds it
into the same ranked table as operators (by `total_ms`) rather than
leaving it structurally invisible to it, while still shipping `kind`
through so a renderer can mark it as not-an-operator.

Deliberately no `scope`, which is the one way this is not parallel with
`record()`. A scope names the containers an operator ran inside, and a
stage is by definition work that is not in the operator graph: the source
pull feeds the pipeline rather than sitting in it, so there is no model
or named stage that ran it and every stage groups under `pipeline`. Add
the parameter when a caller has a stage that genuinely runs inside a
model, not before: an always-empty argument would read like an
attribution that was lost rather than one that never existed.

**Args:**

- **name**: Display name for the stage (e.g., 'source_pull').
- **elapsed_seconds**: Wall-clock time in seconds.
- **cpu_seconds**: CPU time the executing thread spent (time.thread_time() delta). Pass this when available: the `blocked` classification needs it exactly as much for a stage as for an operator.
- **minor_faults**: Minor page faults the executing thread took. For `source_pull` this is the CONSUMING thread, so it counts what the pull itself takes, not what decode takes: a `cv.VideoSource` decodes on its own thread into a bounded queue and the consumer only pops from it. Expect 0 there even on a source that allocates every frame. Decode's cost shows up as this row's wall-minus-cpu (waiting on an empty queue) and in the queue-depth metric beside it, not as faults.
- **gil_seconds**: Time the executing thread held the interpreter lock. The runtime passes it only to a profiler made with `gil=True`.

#### enable

```python
enable() -> None
```

Enable profiling for operator execution.

This activates the profiling path in operator execution by:
- Enabling the global profiling fast-path switch
- Setting the current profiler in a context-local variable

After calling enable(), all operator executions in Seq and ForEach
will be timed and recorded.

**Note:**

Prefer using the context manager (with profiler:) over manual enable/disable.
Context manager ensures disable() is called even if exceptions occur.

Enabling on further threads puts the profiler in their scope too. One
`disable()` ends it on every one of them. On a thread where another profiler
is in scope, this one takes its place until this one ends.

**Raises:**

- **RuntimeError**: `gil=True` and the lock cannot be measured: the interpreter runs without it, or this build cannot read it on this CPython.

#### disable

```python
disable() -> None
```

Disable profiling for operator execution.

Ends the profiler on every thread it was enabled on and clears it from the
current one, which gets back the newest profiler this one took the place of
there that is still enabled; a thread still holding it records nothing. An
attachment to a scheduler lasts until `detach_profiler()`. A frame running
when the last profiler stops may be recorded in part.

After calling disable(), operator executions return to full-speed
with minimal overhead (~77ns per operator).

**Note:** Safe to call multiple times. If profiler was not enabled, this is a no-op.

#### summary

```python
summary() -> dict[str, dict[str, Any]]
```

Aggregate timing statistics by qualified operator or stage name.

The plain form of `rows()`: each row's `as_record()` without its
`qualified_name`, keyed by it, with the `gpu` columns in place of the `gpu`
field, in the same order. Results are sorted by total_ms (descending), so the
most expensive rows appear first regardless of kind: one ranked table, not
two. Safe to call from any thread while records arrive.

**Returns:** `dict[str, dict[str, Any]]`: Dictionary mapping qualified name to statistics:

```python
{
    'model/operator_name': {
        'count': int,        # Number of executions
        'total_ms': float,   # Total wall time in milliseconds
        'mean_ms': float,    # Average wall time per execution
        'min_ms': float,     # Minimum wall time
        'max_ms': float,     # Maximum wall time
        'cpu_total_ms': float,  # Total CPU time (time.thread_time())
        'cpu_mean_ms': float,   # Average CPU time per execution
        'cpu_min_ms': float,    # Minimum CPU time
        'cpu_max_ms': float,    # Maximum CPU time
        'faults_total': int,    # Minor page faults over every call
        'faults_mean': float,   # Minor page faults per call
        'gil_total_ms': float | None,  # Time the lock was held (gil=True)
        'gil_mean_ms': float | None,   # ... per execution
        'staged_count': int,    # calls whose output the driver staged
        'gpu_total_ms': float,  # Total OpenCL kernel execution
        'gpu_mean_ms': float,   # Kernel execution per call
        'queue_mean_ms': float, # Time per call waiting in the host queue
        'submit_mean_ms': float, # Time per call submitted but not yet running
        'copy_mean_ms': float,  # Copy per staged call, over staged calls only
        'kind': str,         # 'operator' or 'stage'
        'blocked': str,      # '', 'BLOCKED', or 'STRONGLY BLOCKED'
        'scope': tuple,      # containers that ran it, outermost first
        'operator_class': str,  # class behind a row named for its role
        'order': int,        # position the row first ran in
    },
    ...
}
```

**Example:**

>>> stats = profiler.summary()
>>> for name, metrics in stats.items():
...     print(f"{name:30s} {metrics['mean_ms']:8.3f} ms "
...           f"({metrics['count']} calls)")

Output:
    yolov8n-coco/AxRuntimeModel     42.156 ms (100 calls)
    letterbox                        5.234 ms (100 calls)
    yolov8n-coco/postamble           2.445 ms (100 calls)
    totensor                         0.892 ms (100 calls)

**Notes:**

- Returns empty dict if no records were captured
- All times are in milliseconds (ms) for readability
- The GPU keys are absent rather than zero when there is nothing
  to report, in two steps. `staged_count` appears for any row whose
  records carried a `GpuTiming` at all, because a staged output is
  measured on an unarmed queue too. The two kernel times appear only
  where the records also carried timestamps, which on OpenCL needs the
  context to have been armed (see `GpuTiming`); the queue and submit
  means only where they carried OpenCL's QUEUED and SUBMIT stamps,
  which a Vulkan dispatch has none of. So a row with no GPU keys runs
  no kernel, a row with only `staged_count` ran one on an OpenCL queue
  nobody armed, a row without the queue and submit means ran on
  Vulkan, and a row with all five was measured on OpenCL.
  `copy_mean_ms` is the mean over the staged calls alone, and appears
  only where at least one staged call was measured: a row whose output
  was never copied has no copy to report
- `order` is the position the operator was first recorded in, which a report
  uses to present a pipeline in execution order rather than by cost. It is
  the order records arrived, so read it, like the times below, off a serial
  run: with frames in flight together nothing holds two frames' operators
  apart in the record list
- `faults_mean` is what a row's memory allocation costs, which wall and cpu
  time cannot separate from arithmetic. A row doing arithmetic on a buffer
  it already owns reads 0; a row allocating a large output every call reads
  in the hundreds, because the kernel supplies and zeroes those pages inside
  the timed interval. Faults rather than bytes: the probe is ~650 ns, where
  counting bytes needs a numpy allocator handler or tracemalloc, neither of
  which belongs on a per-frame path. Always 0 where the platform has no
  `resource` module (Windows)
- A 0 means the call did not have to take pages from the kernel, which is
  not the same as "did not allocate", and is the reading you want either
  way: an allocation the allocator serves from a cached arena costs nothing
  to serve. Whether a repeated allocation keeps costing depends on the
  allocator's arena behavior, which the measured figures in the
  Pipeline Builder Profiling guide set out
- Over a concurrent run (`stream` or `batch` on more than one core) the
  operators of frames in flight together overlap in wall clock, so these
  times sum to more than the elapsed time and a mean is the cost of one
  call, not a latency. `bench.benchmark_pipeline` profiles at the
  declared concurrency for that reason, and reports frame latency from
  a separate serial pass.

#### rows

```python
rows() -> list[ProfileRow]
```

One row per qualified operator or stage name, the most expensive first.

Groups the records (operators via `record()`, named stages via
`record_stage()`) by `ProfileRecord.qualified_name`, ranked by total_ms
(descending). Computed from a snapshot of `records` taken under the
profiler's lock, so a running app can call it from any thread while frames
are recorded. Empty if nothing was recorded. `summary()` describes how to
read the fields.

#### reset

```python
reset() -> None
```

Clear all recorded timing data.

Use when you want to reuse the same profiler instance for multiple
benchmark runs without accumulated history.

**Example:**

>>> profiler = OperatorProfiler()
>>>
>>> # First benchmark run
>>> with profiler:
...     for _ in range(100):
...         pipeline(image1)
>>> stats1 = profiler.summary()
>>>
>>> # Clear data
>>> profiler.reset()
>>>
>>> # Second benchmark run (fresh statistics)
>>> with profiler:
...     for _ in range(100):
...         pipeline(image2)
>>> stats2 = profiler.summary()

**Note:**

Does not affect enabled/disabled state. If profiler was enabled,
it remains enabled after reset(). Safe to call from any thread while
records arrive.

---

### ProfileRecord

Single timing record for an operator execution or a named pipeline stage.

**Attributes:**

- **operator_name** (`str`): Display name (operator.name or class name; the stage name for a `record_stage()` record)
- **operator_class** (`str`): Class name of the operator; the stage name again for a `record_stage()` record, since a stage has no class
- **elapsed_seconds** (`float`): Wall-clock execution time in seconds
- **cpu_seconds** (`float`): CPU time the executing thread spent, from time.thread_time(); wall minus cpu is time that thread was off-CPU (GIL, a lock, waiting on the device), not computing.
- **timestamp** (`float`): Time when record was created (time.time())
- **scope** (`tuple[str, ...]`): The named containers this op ran inside, outermost first (see `qualified_name`); empty for a stage
- **kind** (`str`): 'operator' (via `record()`) or 'stage' (via `record_stage()`). Carried into `summary()` so a renderer can tell the two apart without importing anything beyond the returned dict.
- **minor_faults** (`int`): Minor page faults the executing thread took during the call: the kernel supplying and zeroing fresh pages. This is what an allocation costs, and neither wall nor cpu time separates it from arithmetic. A constant 0 wherever the probe cannot run, where it means "not measured".
- **gpu** (`GpuTiming | None`): What the GPU did during the call (see `GpuTiming`), or `None` for an operator that runs no OpenCL kernel, which is most of them. The wall and cpu columns measure the calling thread, so without this a GPU kernel is indistinguishable from an `np.argmax`.
- **gil_seconds** (`float | None`): Time the executing thread held the interpreter lock during the call, sampled about every 100 us, so read it as a mean over many calls. It counts native code that keeps the lock, not only Python. None when not measured: the profiler was made without `gil=True`.

**Constructor:**

```python
__init__(operator_name: str, operator_class: str, elapsed_seconds: float, cpu_seconds: float, timestamp: float, scope: tuple[str, ...] = (), kind: str = 'operator', minor_faults: int = 0, gpu: GpuTiming | None = None, gil_seconds: float | None = None)
```

**Properties:**

- **`qualified_name`** (`str`): `scope/.../operator_name`: the operator, and the part of the pipeline that ran it.

---

### ProfileRow

The statistics of one operator or stage over the records a profiler holds.

Times are in milliseconds. `blocked` is '', 'BLOCKED' or 'STRONGLY BLOCKED',
from how far mean wall time exceeds mean cpu time. `order` is the position the
row first ran in. The `gil_*` fields are None unless every record of the row
measured lock time. Lock time is sampled, so read it as a total or a mean over
many calls: one call can read more than its wall time, or nothing. `gpu` holds
the GPU columns the row's records measured, keyed as in `summary()`, and is
empty for a row that runs no kernel.

**Constructor:**

```python
__init__(qualified_name: str, count: int, total_ms: float, mean_ms: float, min_ms: float, max_ms: float, cpu_total_ms: float, cpu_mean_ms: float, cpu_min_ms: float, cpu_max_ms: float, faults_total: int, faults_mean: float, gil_total_ms: float | None, gil_mean_ms: float | None, gpu: dict[str, Any], operator_class: str, scope: tuple[str, ...], kind: str, order: int, blocked: str)
```

**Methods:**

#### as_record

```python
as_record() -> dict[str, Any]
```

Return the plain form: a dict of every field.

---

### ResourceMonitor

Per-process CPU% and peak-RSS sampler exposed as a context manager.

While the `with` block runs, a daemon background thread samples the
CURRENT process (`psutil.Process()`, current pid) every `interval`
seconds, so other processes on the box do not contaminate the reading.
`__exit__` stops and joins the thread.

`result()` returns:

    {'cpu_pct': <avg cpu%>, 'cpu_cores': <avg cpu% / 100>,
     'cpu_count': <logical cores available>, 'peak_mem_mb': <peak rss MB>}

`cpu_pct` is psutil's per-core-summed value (can exceed 100 on a
multi-core box); `cpu_cores` is that figure divided by 100; `cpu_count`
is the host's logical core count, so a caller can report cores used
against cores available instead of a percentage that means nothing
without knowing the box size.

Adapted from `axelera.app.utils.SystemResourceMonitor` and kept here in
runtime (rather than imported from axelera.app) to preserve the zoo/app
decouple: axzoo depends on runtime, never on axelera.app.

**Usage:**

>>> with ResourceMonitor() as m:
...     do_work()
>>> m.result()
{'cpu_pct': 142.0, 'cpu_cores': 1.42, 'cpu_count': 48, 'peak_mem_mb': 812.3}

**Constructor:**

```python
__init__(interval: float = 0.1)
```

---

### achieved_in_flight_depth

```python
achieved_in_flight_depth(throughput_fps: float, latency_ms: float) -> float
```

Average number of frames actually in flight, by Little's Law (L = lambda * W).

`throughput_fps` is the arrival/departure rate (lambda) and `latency_ms` the
average time a frame spends in the pipeline (W); their product is the average
number of frames concurrently in the system. Compare against the requested
`--in-flight` window: well below it means something other than the declared
concurrency window is limiting throughput.

`latency_ms` (W) MUST be a residency measured at the same concurrency as
`throughput_fps`, e.g., a streamed per-frame residency at that `cores`, not a
serial (single-stream) latency. Mixing regimes makes the result algebraically
`fps_concurrent / fps_serial`, a speedup ratio wearing a depth's units, and
since contention can only make W grow, a serial W turns this into a lower
bound on the depth rather than the achieved value.

---

### blocked_label

```python
blocked_label(wall_ms: float, cpu_ms: float) -> str
```

'', 'BLOCKED', or 'STRONGLY BLOCKED' from how far wall time exceeds cpu time.

A thread that is genuinely computing has wall ~= cpu; wall >> cpu means the
thread spent the rest of the interval off-CPU (GIL contention, a lock, or
waiting on the device) while nominally "running" concurrently with other
frames, which elapsed_seconds alone cannot tell apart from more compute.
`cpu_ms <= 0` with nonzero wall is the extreme of that: no CPU time at all
was attributed to this thread while it held the wall clock.

---

### boundary_sizes

```python
boundary_sizes(direction: str, tensors: list[Any], device_infos: list[Any], *, slots: list[int] | None = None, enable_swicr: bool | None = None, output_dtype_setting: str | None = None) -> list[dict[str, Any]]
```

Per boundary tensor: the bytes crossing between host and chip against their data.

`direction` is `'input'` (host to chip) or `'output'` (chip to host).
`tensors[i]` is the plan's boundary tensor i (`host_shape` and its program, `ops`),
`device_infos[i]` the device tensor (`shape`, `dtype`). The data is counted at the
device dtype, because the quantized tensor is what crosses. A tensor whose host
shape is not stated, or has a dimension that is not positive, keeps its row with
`data_mb` and `ratio` None.

`name` is the tensor's name in the plan, where it states one.

`slots[i]` is the device tensor that tensor i reads or writes (`i` by default). A
tensor whose slot an earlier one already has crosses nothing more: its `repeat_of`
is that earlier index and its `device_mb` 0.0.

`channels` and `lanes` are set on input 0 only, where its program pads an NCHW
image's channels out to the device lanes (`_lane_padding`), and None elsewhere. That
input also carries `enable_swicr`, what the build records for the compiler setting
that packs a few-channel input (None where it records nothing).

`setting` names the build setting that changes how the tensor crosses, or is None:

* `SETTING_ENABLE_SWICR`: input 0 padded to the lanes by a build that records the
  setting off (`_padded_input_setting`).
* `output_dtype_setting`: a float32 output, where the caller passes the setting by
  which the artifact's producer picks its output dtype (None where it has none).

---

### constant_sizes

```python
constant_sizes(constants: list[tuple[int, str, Any]]) -> list[dict[str, Any]]
```

Per host constant the plan feeds a device input: the bytes copied into it each frame.

`constants` holds, per device input a constant fills, that input's position, the
constant's name and the device tensor (`shape`, `dtype`). The whole tensor is data,
so its ratio is 1; `direction` is `'constant'`, `index` the device input's position
and `name` the constant's.

---

### debug_logging_warning

```python
debug_logging_warning(logger_name: str = 'axelera.runtime2') -> str | None
```

Warning string if `logger_name` would emit DEBUG records right now, else None.

The device execution path (`scheduler.Scheduler.exec_model`) logs one DEBUG
line per frame; enabling it (directly, or via a CLI verbosity flag that raises
the root logger to DEBUG, which this logger then inherits) measurably slows
the pipeline and silently distorts any timing captured in the same run. A
timed benchmark should check this before trusting its own numbers.

---

### device_occupancy_pct

```python
device_occupancy_pct(throughput_fps: float, device_ms: float, device_cores: int) -> float
```

Device occupancy: percentage of the DEVICE's core-time actually busy.

`throughput_fps * device_ms / 1000` is device-busy-seconds consumed per
wall-second; dividing by `device_cores`, the device-seconds the hardware has
available per wall-second, gives occupancy as a fraction. One number then says
whether the device or the host is the bottleneck, without hand-deriving it.

`device_cores` is the chip's core count, NOT the in-flight
window the caller asked for. Those are different numbers and only the first one
is a capacity: the window is how many frames may be outstanding, which a caller
picks freely and `axzoo benchmark --in-flight` documents as "a window, NOT a core
count". Dividing by it makes the metric scale with a knob instead of with the
hardware, and it does so in the wrong direction. Measured on a 48-core host, same
model and clip, only the window changed:

    window 4:  171.3 fps x 6.63 ms -> 1.14 core-equivalents busy
    window 8:  267.2 fps x 6.92 ms -> 1.85 core-equivalents busy

The device did 63% more work at the wider window. Over the window those read
29.0% and 23.2%, so occupancy FELL as utilization rose; over the 48 real cores
they read 2.4% and 3.9%, which tracks the work.

Both measured arguments must come from the SAME pass, not merely the same
window: profiling overhead shifts `device_ms` and `throughput_fps` by different
amounts, so pairing one pass's throughput with another pass's device_ms
multiplies two numbers that never coexisted in one run.
