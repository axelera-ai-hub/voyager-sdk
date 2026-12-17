---
title: "axelera.runtime.scheduler"
---
# `axelera.runtime.scheduler`


## Summary

| Name | Description |
|------|-------------|
| [CoreLoad](#coreload) | One AIPU core's share of a `SchedulerLoad`. |
| [DeviceTimeoutError](#devicetimeouterror) | A device call whose completion did not arrive within the scheduler's bound. |
| [Scheduler](#scheduler) | Owns the runtime connections and model instances used to run pipelines. |
| [SchedulerLoad](#schedulerload) | A snapshot of a scheduler's queue, taken by `Scheduler.load`. |
| [create](#create) | Create a scheduler and make it the current one for the enclosing block. |
| [current](#current) | Return the scheduler in scope, or the lazily-created process default. |

---

### CoreLoad

One AIPU core's share of a `SchedulerLoad`.

**Args:**

- **device**: The device the core belongs to, named as `axdevice` lists it, e.g., `'metis-0-1-0'`.
- **index**: The core's index on that device.
- **model**: The model the scheduler has filed the core under, or `''` while the core is free.
- **in_flight**: Frames reserved on the core and not yet returned: selected for it, being submitted, or on the device. At most two, the depth the scheduler keeps per core.
- **width**: How many adjacent cores, from `index`, this entry covers: more than one where a model compiled across several cores is loaded.

**Constructor:**

```python
__init__(device: str, index: int, model: str, in_flight: int, width: int = 1)
```

---

### DeviceTimeoutError

A device call whose completion did not arrive within the scheduler's bound.

The frame fails with it. The scheduler drops the core the call ran on, as it drops
one whose model switch failed, so later frames run on the cores that still answer.
The device may still read and write the call's buffers, so the scheduler keeps the
arrays it was handed alive, and a pipeline's model (`op.load`) keeps its dmabuf
frames out of their pools, until the call's late completion arrives (for the life
of the process if it never does); a direct caller of `Scheduler.exec_model` that
passes dmabuf fds must keep their owners itself.

On axelera-runtime 1.10 the async executor this scheduler submits through has no
deadline of its own (its wait timeout covers only blocking runs and teardown), so
this bound is the only thing that ends a hung device call there.
`Scheduler.stream` skips such a frame and goes on; a direct call
(`pipeline(frame)`) and `Scheduler.batch` raise it.

A `RuntimeError`, so code that caught a failed inference before still catches it,
and a `TimeoutError`, so one handler catches it with the scheduler's other device
timeouts (a board configuration that does not land). `TimeoutError` is an
`OSError`, so an `except OSError` catches it too.

**Args:**

- **message**: What happened, naming the device, the core and the time waited.
- **device**: The device the call ran on, for example `'metis-0-6-0'`.
- **cores**: The core indices of the call, one unless the model spans several.
- **elapsed**: Seconds waited for the completion.
- **timeout**: The bound, in seconds.

**Constructor:**

```python
__init__(message: str, *, device: str = '', cores: tuple[int, ...] = (), elapsed: float = 0.0, timeout: float | None = None)
```

---

### Scheduler

Owns the runtime connections and model instances used to run pipelines.

A scheduler reserves AIPU cores on the devices it is given and keeps each
model resident on its allocated core(s), spreading work across them (see
`op.load`'s `core_allocation` and `batch`). You rarely construct one
directly:

- **Implicit (default).** Running a pipeline with no scheduler in scope
  (`detections = pipeline(image)`) lazily creates a single process-wide
  default that is reused for subsequent calls and closed at interpreter exit.
  `scheduler.current().close()` tears it down early (a later call recreates it).

- **Explicit (scoped).** Use `scheduler.create` to choose devices or give a
  thread its own scheduler; it binds the scheduler as current for the block
  and closes it on exit. While one is in scope the default is never created:

      with scheduler.create(devices='metis-0-1-0'):
          for img in source:
              detections = pipeline(img)

Constructing a `Scheduler` directly owns resources but does not bind itself
as current, so pipelines won't find it via `scheduler.current`; you must
`close` it yourself when done. `scheduler.create` does both for you: it
binds the scheduler as current and closes it on exit.

Threading: each scheduler has its own worker pool, and every worker resolves
`scheduler.current` back to the scheduler that owns it, so distinct threads
can each run under their own `with scheduler.create(...)` block.

Device ownership is exclusive: a scheduler reserves the sub-devices (cores) it
connects to, so two live schedulers cannot both claim the same cores. With no
`devices` argument a scheduler grabs *all* detected cores, so a second
concurrent scheduler then fails to connect (`num_sub_devices > available`).
To run multiple schedulers at once (e.g., one per thread), give each a
disjoint set of devices via `devices=[...]`.

Load: `load` reads how many frames each core has in flight and how many wait
for a core, without connecting and without changing the scheduling. A consumer
sampling it can tell a slowdown (cores full, frames waiting) from a stall
(frames in flight that never return) or a starved pipeline (nothing in flight).

**Args:**

- **devices**: Device selector string: a comma-separated list of zero-based indices and/or names, e.g., `'0,1'` or `'metis-0-1-0'` (the same syntax as `axrunmodel`/`axdevice`'s `-d/--devices`, parsed by `axelera.runtime.select_devices`). `None` or `''` uses all devices.
- **num_workers**: Size of the worker thread pool used for parallel `batch` execution and for the frames `stream` runs concurrently. `None` (default) is two per AIPU core. Clamped to at least 1. This does not set how many frames `stream` keeps in flight; that is four per core either way; pass `max_in_flight` to change it.
- **device_config**: Board settings to write to the cores this scheduler runs models on (see `device_config.DeviceConfig`). Overrides what a model declared on `op.load`; `AXELERA_CONFIGURE_BOARD` overrides both. Resolved per board model, so a board this does not name is left to the model's own config.
- **device_timeout**: Seconds one device call may take to complete. A call past it fails its frame with `DeviceTimeoutError`, and its core is dropped so later frames run on the cores that still answer (see `DeviceTimeoutError`). `None` (the default) is 10 seconds. `math.inf` waits for ever, which leaves a chip that stops completing to park its frames unseen. The bound runs from the call's submission, and a core takes two calls at a time, so it covers the call queued ahead as well: set it above twice the slowest call. On axelera-runtime 1.10 nothing else ends a hung device call: the async executor has no deadline of its own.

**Raises:**

- **ValueError**: if `device_timeout` is not a positive number of seconds.
- **TypeError**: if `device_timeout` is a bool or not a number.

**Constructor:**

```python
__init__(devices: str | None = None, num_workers: int | None = None, device_config: DeviceConfig | None = None, device_timeout: float | None = None)
```

**Properties:**

- **`is_connected`** (`bool`): Whether this scheduler has connected to real hardware yet.
- **`device_timeout`** (`float`): Seconds one device call may take before it fails its frame; `math.inf` for no bound.
- **`cores_held_elsewhere`** (`tuple[tuple[str, int], ...]`): How many cores of each device another process held when this scheduler connected.
- **`opencl_context`**: The shared OpenCL context for this scheduler, created on first access.
- **`cl_profiling`** (`bool`): Whether this scheduler's OpenCL queue is armed for GPU kernel timings.
- **`tracing`** (`bool`): Whether runtime2 records Tracy zones: off by default.

**Methods:**

#### attach_profiler

```python
attach_profiler(profiler: OperatorProfiler) -> None
```

Profile every frame this scheduler runs with `profiler`, from the next one on.

For an app that is already running: a stream started unprofiled records its
source pull and its operators from the frame after this call, whichever
thread drives it. A profiler enabled on the driving thread (`with profiler:`)
keeps recording this scheduler's frames (`stream`, `batch` and the multistream
methods) too: each record goes to both, once if they are the same profiler. A
pipeline called directly is not run by the scheduler and is not profiled by
it. Work a frame hands to the scheduler, such as tiles spread with `batch`,
is recorded by the profilers the frame started with, so no frame is split.
Detaching does not end profiling enabled elsewhere, nor does that ending
detach this one.

**Raises:**

- **RuntimeError**: A profiler is already attached, or `profiler` has `gil=True` and the lock cannot be measured here.

#### detach_profiler

```python
detach_profiler() -> OperatorProfiler
```

Stop profiling this scheduler's frames with the attached profiler, and return it.

A frame running when it is called may be recorded in part. `close()` detaches too.

**Raises:**

- **RuntimeError**: No profiler is attached.

#### load

```python
load() -> SchedulerLoad
```

Return a snapshot of the frames in flight on each core and waiting for one.

Read under the lock the scheduler selects cores under, so the counts are
consistent with each other at one instant; they are stale as soon as it
returns. Never connects: a scheduler that has not yet needed a core reads
no cores and nothing waiting. A core discarded after a failed model switch,
or after a device call that timed out, is not counted, since it takes no
further frames.

**Returns:** `SchedulerLoad`: per-core in-flight counts, waiting frames, and totals.

**Examples:**

```python
load = scheduler.current().load()
print(load.in_flight, load.waiting)
for core in load.cores:
    print(core.device, core.index, core.model, core.in_flight)
```

#### close

```python
close() -> None
```

Release all resources owned by this scheduler.

Shuts down the worker pool, then releases the runtime context, which
cascades to every device connection and model instance created from it
(see `axelera.runtime.Context.release`). Idempotent. Models held by the
shared, process-wide model cache are not affected.

An attached profiler is detached.

A core dropped after a device call timed out (`DeviceTimeoutError`) may still
have that call on the chip. Its late completion is given a moment; if it has
not come, the runtime context is left unreleased, with a warning naming the
core, and the process exit frees it: releasing an instance the device still
works on could block here or free memory the device writes.

If this scheduler is the lazily-created process default, the default slot is
cleared too, so a later `scheduler.current()` with nothing in scope creates a
fresh one. This is how you tear the default down early,
`scheduler.current().close()`, without a dedicated free function.

#### exec_model

```python
exec_model(model: str, inputs: Sequence[np.ndarray | int], outputs: Sequence[np.ndarray | int])
```

Execute the model with the given inputs on a scheduler-selected core.

**Args:**

- **model**: The path to the model to execute.
- **inputs**: The input data (ndarrays, or dmabuf fds as ints).
- **outputs**: The output buffers to fill (ndarrays, or dmabuf fds as ints).

**Raises:**

- **DeviceTimeoutError**: if the call does not complete within `device_timeout`. The device may still read and write its buffers. The scheduler keeps the arrays it was handed alive until the call's late completion arrives, but it holds only the numbers of dmabuf fds: a caller passing fds must keep whatever owns them (a `DmaBufFrame`, say) alive too, or its pool hands the buffer to the next frame while the chip may still write it. `AxRuntimeModel` does this for its own frames.

#### batch

```python
batch(seq: op.Seq, inputs: tuple[list[_core.Tensor] | _core.Tensor, ...]) -> list[Any]
```

Process a batch of known inputs through the pipeline, in parallel.

Unlike streaming, the whole input set is known up front. As under
streaming, a registered model grows to its cap, taking idle cores of a
model holding more than its cap; past its cap a batch adds as many free
cores as it is large enough to be worth. A model at or below its cap keeps its cores even
while idle, so after two models have been registered, a batch on one of them
spreads only onto the cores the other does not hold within its cap, until the
other's pipeline is closed (`Seq.close`). Results are returned in input order.

Called from one of this scheduler's pool workers (an operator that batches
inside `stream()` or an outer `batch()`), the worker runs items itself
while idle workers join in, so it never waits on work queued behind it. That
path plans no core budget and registers nothing already known: whatever put
the caller on a worker owns the core allocation.

Called inside a frame (by an operator of a running pipeline, called directly
or by this scheduler), its items are profiled by that frame's profiler.

If an item raises, no item of the batch that has not started yet starts;
items already running finish, and the first failing input's error is raised.

It is not safe to call concurrently from two threads on the same scheduler
when the batches share a model: the results stay correct, but a batch can
lose its budget and not grow past the model's cap.

#### stream

```python
stream(source: str | cv.Reader, pipeline: op.Operator, *, frame_callback: typing.Callable | None = None, split_at: str | None = None, max_in_flight: int | None = None, queue_depths: list[int] | None = None, hardware_decoder: bool | None = None) -> typing.Generator
```

Run `pipeline` over the frames of `source`, yielding `(input, result)`.

Usually reached via `pipeline.stream(source)`, which forwards to the
current scheduler. Frames are pipelined across the available AIPU cores by
default; `max_in_flight` bounds how many frames may be in flight (submitted
but not yet yielded), and `None` resolves to four frames per AIPU core --
deeper than both the core count and the worker pool, so one frame's host
work overlaps another's device call and a finishing worker finds the next
frame already queued. Results are always yielded in source order.

Each time a frame is submitted, every finished result at the head of the
queue is yielded, so a result does not wait for the window to fill. On a
source slower than the pipeline (a live camera, say) a result therefore
trails its completion by at most about one source period; the window
holds results back only when the pipeline is the bottleneck.

When max_in_flight is 1, then the operators are called in the current thread,
this aids debugging. But if max_in_flight is greater than 1, then the operators
are called in a worker pool to utilize multiple cores.

`split_at`, if provided, is the `name` of the operator at which to split
the pipeline into a preprocessing prefix (that operator and everything before
it) and a main tail (everything after it). Name operators explicitly to mark
the split point, e.g.:

    pipeline = op.seq(
        op.perspective(matrix=homography, width=640, height=480, name='undistort'),
        op.letterbox(640, 640),
        op.totensor(),
        op.load('yolov8n-coco'),
        ...
    )
    pipeline.stream(source, frame_callback=display, split_at='undistort')

The prefix runs in the thread driving the stream and its output is fed to the
main tail, which is submitted to the worker pool; the preprocessing therefore
happens exactly once per frame. `ValueError` is raised if the pipeline has no
operator with that name.

`frame_callback`, if provided, is called as `frame_callback(frame)` immediately
after each frame has been run through the preprocessing prefix (when
`split_at` is given) and before inference is submitted. `frame` is
therefore the preprocessed image (e.g., geometrically corrected and ready for
display), not the raw decoded frame. When `split_at` is `None` there is no
preprocessing prefix, so `frame` is the raw decoded frame.

The callback runs synchronously on the thread driving the stream (the calling
thread here; the per-stream thread for `as_available`), on the frame's
critical path: the next frame is not preprocessed or submitted to inference
until it returns.  It MUST therefore be light and fast: a few cheap
operations such as handing the frame to a display or pushing it onto a queue.
Do not run heavy work (large copies, encoding, resizing) or block (contended
locks, synchronous disk/network I/O, `time.sleep`): a slow callback stalls
the decode queue and throttles the entire pipeline.  Offload any such work to
your own thread and return immediately.

Treat `frame` as read-only and short-lived.  On the threaded path it is the
same object handed to inference, and a raw decoded frame may be a view into a
recycled decoder buffer, so mutating it corrupts inference and retaining it
past the callback (e.g., queuing it for an async display) can show recycled
pixels.  Copy the frame if you need to keep it beyond the call.

An `OperatorProfiler` enabled on the calling thread records correctly either
way: the scheduler puts it in scope for each pool task. One attached with
`attach_profiler` records beside it, from the next frame, even mid-stream.
Every frame pulled from `source` is timed and, when a profiler is active,
recorded as a `record_stage('source_pull', ...)`: decode never becomes an
Operator, so `record()`, which only sees operator calls, cannot
attribute it. The pull runs on this thread either way, so it reads the
frame's profiler before each pull.

`queue_depths`, if given, is appended with the source's decode buffer
occupancy right after each pull (via `source.queue_depth()`, skipped when
the source has none). Queue depth is an occupancy, not a duration, so unlike
the pull's own cost it cannot become a profiler stage.

A frame whose device call timed out (`DeviceTimeoutError`) is skipped: it
has no result, its core is dropped, and the stream goes on over the cores
that still answer. The scheduler logs an error naming the device and core
for it. Any other error ends the stream, as does running out of cores: a
stream that skipped frames raises `RuntimeError` at its end when no core is
left or no frame came back (a still image whose one frame timed out), so it
never finishes as if it had run.

`hardware_decoder` is passed to `cv.create_source` when `source` is a
path. It is refused with `ValueError` for a source that is already open,
whose decoder was chosen when it was opened.

#### multistream

```python
multistream(streams: typing.Iterable[typing.Iterable], *, order: str = 'as_available', on_frame: typing.Callable | None = None)
```

Run several pre-built streams together under one entry point.

The three dedicated methods vary along two independent axes; this exposes
both as keywords (the methods remain as convenience shortcuts):

**Order:**

'as_available' runs each stream on its own thread and surfaces frames
in arrival order; 'round_robin' pulls one frame per stream in turn from
the calling thread (serial, strict interleave, no overlap).

on_frame:
    None -> generator mode: yields `(stream_id, input, result)` and the
    caller's loop is the single consumer. A callable -> callback mode:
    `on_frame(stream_id, input, result)` is invoked per frame and the
    call blocks until every stream finishes. With `order='as_available'`
    the callback runs on each stream's own thread (so consumer work can
    parallelize); with `order='round_robin'` it runs in the calling
    thread.

The four combinations map to:

    order='as_available', on_frame=None  -> as_available   (generator)
    order='round_robin',  on_frame=None  -> round_robin    (generator)
    order='as_available', on_frame=cb    -> with_callback  (per-stream threads)
    order='round_robin',  on_frame=cb    -> serial round-robin callback

Completion `(stream_id, None, exc_or_None)` and per-order error contracts
are exactly those of the method each case dispatches to; see those methods.

**Returns:**

A generator of `(stream_id, input, result)` in generator mode, or
`None` in callback mode (which blocks until all streams finish).

#### with_callback

```python
with_callback(streams: typing.Iterable[typing.Iterable], callback)
```

Run multiple pre-built streams concurrently, invoking *callback* for each frame.

Each stream is iterated in its own thread so they run independently and
deliver frames as they become available, not round-robin. Use a separate
pipeline copy per stream (via `pipeline.copy()`) to avoid shared operator
state.

The callback runs on each stream's own worker thread, so it is entered
concurrently (one live invocation per stream) and must be thread-safe; any
shared state it touches needs its own synchronization. That concurrency is
the point: unlike `as_available`, which funnels every frame through the
single consumer thread, `with_callback` is the one variant whose
consumer-side work parallelizes across streams, which is what makes it
worthwhile on a host-bound pipeline.

This blocks until every stream finishes, and a stream is only checked for
teardown between frames; a source that never yields another frame (e.g., a
wedged camera) will therefore block the caller. Add your own stop signal
(a flag the callback raises on, or a bounded source) if you need to bail.

Error contract: the first error (from a stream, the callback, or the final
sentinel callback) stops the other streams and is re-raised once they have
all finished. When several fail, the one that surfaces is the first thread
to *record* an error, not the first error in wall-clock time, so with
concurrent failures which exception propagates is not deterministic.

**Args:**

- **streams**: iterable of stream generators, each yielding `(input, result)` pairs (e.g., from `pipeline.copy().stream(source)`).
- **callback**: called as `callback(stream_id, img, result)` for each frame, and `callback(stream_id, None, exc)` when a stream finishes (`exc` is an exception if the stream failed, otherwise `None`).

#### round_robin

```python
round_robin(streams: typing.Iterable[typing.Iterable]) -> typing.Generator
```

Yield `(stream_id, input, result)` by cycling through streams in order.

When a stream is exhausted, yields `(stream_id, None, None)` once and
removes it. Stops when all streams are exhausted.

Frames are pulled one stream at a time via `next()` in the calling
thread, so the streams never overlap: wall-clock time is the sum of every
stream's per-frame cost, not the max across streams, and this does not
improve even when the per-frame work releases the GIL. It bites hardest
when the per-stream *source* is the slow part (e.g., several live cameras,
the case this is aimed at), where a slow stream stalls all the others.
Use `as_available` or `with_callback` when you want them to run
concurrently; reach for `round_robin` only when deterministic, strictly
interleaved ordering matters more than throughput.

Error contract: a failing stream yields `(stream_id, None, exc)` and is
dropped, but the exception is not re-raised until every remaining stream
has drained, so healthy streams always deliver all of their frames first.
(`as_available` instead raises as soon as the failing stream surfaces,
dropping other streams' undelivered frames.)

#### as_available

```python
as_available(streams: typing.Iterable[typing.Iterable]) -> typing.Generator
```

Run multiple pre-built streams concurrently, yielding `(stream_id, input, result)`.

Each stream is iterated in its own thread so they run independently and
yield frames as they become available, not round-robin. Use a separate
pipeline copy per stream (via `pipeline.copy()`) to avoid shared operator
state.

Aggregate throughput only improves when the per-frame work releases the
GIL (native or numpy-heavy post-processing). For a host/Python-bound
pipeline these threads buy latency, fairness and interleaving rather than
throughput.

Error contract: the exception is raised as soon as the failing stream's
sentinel reaches the front of the queue, so frames from other streams that
have not yet been dequeued are dropped (typically only a handful arrive
before the raise). Use `round_robin` instead if you need every other
stream drained to completion before the error surfaces.

Note: producer threads only check for teardown between frames, so a stream
parked in a blocking source decoder (e.g., a wedged camera) is not force-
stopped. The generator's cleanup waits at most 5 seconds for it
rather than blocking the caller forever; the thread is a daemon and is
reaped at interpreter exit.

**Args:**

- **streams**: iterable of stream generators, each yielding `(input, result)` pairs (e.g., from `pipeline.copy().stream(source)`).

**Returns:** `typing.Generator`: A generator of `(stream_id, input, result)` triples.

---

### SchedulerLoad

A snapshot of a scheduler's queue, taken by `Scheduler.load`.

**Args:**

- **cores**: Every core the scheduler holds, free ones included, ordered by device and index; cores running one model together are one entry. Empty until the scheduler has connected.
- **waiting_by_model**: Frames blocked waiting for a core, by model path. A waiting frame has no core yet, so it is counted against its model, not against a core. Models with none waiting are absent.

A frame `stream` has handed to the worker pool that no worker has started yet
is in neither count: it has not asked for a core.

**Constructor:**

```python
__init__(cores: tuple[CoreLoad, ...], waiting_by_model: dict[str, int])
```

**Properties:**

- **`in_flight`** (`int`): Frames reserved on every core and not yet returned.
- **`waiting`** (`int`): Frames blocked waiting for a core, over every model.

---

### create

```python
create(devices: str | None = None, num_workers: int | None = None, device_config: DeviceConfig | None = None, device_timeout: float | None = None) -> typing.Generator[Scheduler, None, None]
```

Create a scheduler and make it the current one for the enclosing block.

The scheduler owns the runtime connections and model instances for pipelines
run inside the block. Use this to target specific devices, or to give a thread
its own scheduler: each `with scheduler.create(...)` binds only the calling
context:

    with scheduler.create(devices='metis-0-1-0'):
        for img in source:
            detections = pipeline(img)

`devices` is a selector string (see `Scheduler`): a comma-separated list of
zero-based indices and/or names, e.g., `'0,1'`; `None` uses all devices.

`device_config` writes board settings to the cores this scheduler uses,
overriding what any model declared on `op.load`:

    limits = DeviceConfig({'110m': BoardConfig(mvm_limitation=90)})
    with scheduler.create(devices='metis-0-1-0', device_config=limits):
        ...

`device_timeout` bounds each device call, in seconds; see `Scheduler`. It
defaults to 10 seconds:

    with scheduler.create(device_timeout=2.0):
        ...

While a scheduler is in scope the process default is never created. On exit the
scheduler is closed and its connections and instances released.

**Raises:**

- **RuntimeError**: if the process default scheduler already owns the devices: it would be created the first time a pipeline runs with no scheduler in scope (e.g., `pipeline(img)`), leaving no devices for this one. Create the scheduler before running any pipeline, or release the default with `scheduler.current().close()`.

---

### current

```python
current() -> Scheduler
```

Return the scheduler in scope, or the lazily-created process default.

Resolves, in order: a scheduler set by `scheduler.create` in this context; the
scheduler that owns the current worker thread;
otherwise the process-wide default, created on first use. This is what lets
`pipeline(image)` just work with no explicit scheduler.
