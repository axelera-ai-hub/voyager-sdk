---
title: Running Pipelines
---

# Running Pipelines

Every pipeline runs on a scheduler. The scheduler holds the AI cores of the devices it
was given, keeps each model loaded on its cores, and runs frames on a pool of worker
threads. This page describes how you choose the devices, how models share the cores,
and what order and overlap each way of running a pipeline gives:

| Call | Input | Returns | Concurrency |
|---|---|---|---|
| `pipeline(image)` | one frame | the result | none: runs on the calling thread |
| `pipeline.stream(source)` | frames that arrive over time | a generator of `(input, result)`, in source order | up to `max_in_flight` frames at once |
| `pipeline.batch(items)` | inputs you already hold | a list of results, in input order | spread over the cores worth using for that many items |
| `as_available`, `with_callback`, `round_robin`, `multistream` | several streams | `(stream_id, input, result)` per frame | one thread per stream, or none for `round_robin` |

For worked examples of `stream()` and `batch()` on video, cameras and image folders, see
[Running a Pipeline](pipeline-overview.md#running-a-pipeline) in the Pipeline Overview.
The full signatures are in the [scheduler API reference](api/axelera.runtime.scheduler.md).

## Choosing devices

You do not have to create a scheduler. The first time a pipeline with a model runs and no
scheduler is in scope, the runtime creates a process-wide default scheduler that uses
every device, and closes it when the interpreter exits. Call
`scheduler.current().close()` to release it earlier; a later run creates it again.

To choose the devices, create a scheduler for a block of code:

```python
from axelera.runtime import op, scheduler

pipeline = op.seq(
    op.color_convert('RGB'),
    op.letterbox(640, 640),
    op.to_tensor(),
    op.load('yolov8n-coco.axm'),
    op.decode_detections(algo='yolov8', num_classes=80, confidence_threshold=0.25),
    op.nms(iou_threshold=0.45, max_boxes=300),
    op.to_image_space(),
    op.ax_detection(class_id_type=op.CocoClasses),
)

with scheduler.create(devices='0'):
    for image, detections in pipeline.stream('clip.mp4'):
        print(len(detections))
```

`scheduler.create(devices=None, num_workers=None, device_config=None, device_timeout=None)`
is a context
manager. It makes the new scheduler the current one for the block, and closes it on exit,
which releases its device connections and model instances.

- `devices` is a comma-separated list of zero-based device indices or device names, as
  `axdevice` lists them: `'0'`, `'0,1'` or `'metis-0-2d-0'`. `None` or `''` uses every
  device.
- `num_workers` is the size of the worker thread pool. The default is two per AI core. It
  does not set how many frames `stream()` keeps in flight; `max_in_flight` does.
- `device_config` writes board settings to the cores this scheduler runs models on. It
  overrides the `device_config` a model was loaded with, and the `AXELERA_CONFIGURE_BOARD`
  environment variable overrides both. See [Device config](api/axelera.runtime.device_config.md).
- `device_timeout` bounds each device call, in seconds; see
  [Cores held elsewhere, and cores that stop answering](#cores-held-elsewhere-and-cores-that-stop-answering).

A scheduler connects to the devices only when a pipeline first needs a core, so a
pipeline built only from host operators (resize, crop, normalize) never touches a device.

A scheduler owns the cores it connects to. Two live schedulers cannot claim the same
cores, and a scheduler with no `devices` argument claims all of them. So:

- Create your scheduler before you run any pipeline. If the default scheduler has already
  connected, `scheduler.create()` raises `RuntimeError`; release the default first with
  `scheduler.current().close()`.
- To run several schedulers at once, for example one per thread, give each a different set
  of devices. Each `with scheduler.create(...)` binds only the context that entered it, and
  every worker thread resolves `scheduler.current()` to the scheduler that owns it.

## How models share the cores

Each model a scheduler runs gets a cap: the most cores it may occupy. By default the cores
are split equally over the models registered on the scheduler, at least one each. When
there are more models than cores, each cap is one and a core switches between models,
loading the model it is switched to.

Set the split yourself with `core_allocation` on `op.load`:

```python
detector = op.load('yolov8n-coco.axm', core_allocation=2)       # exactly two cores
classifier = op.load('resnet50-imagenet.axm', core_allocation='50%')
```

An int is an absolute number of cores. A percentage string takes that share of the cores
left after the absolute allocations, so it scales with the hardware. A model with an
explicit allocation is loaded onto its cores when its pipeline is registered and stays
there. A model compiled to run on N cores at once counts in whole spans of N: an int must
be a multiple of N, and a share is rounded down to one.
[Multi-Core Sharding](../../tutorials/pipeline-builder/multi-core-sharding.md) covers those
models.

A model keeps its share of the cores until a pipeline that runs it is closed. Close a
pipeline you are done with, or run it in a `with pipeline:` block, before you run another
model in the same process; otherwise the second model gets only its own share. See the end
of [Running a Pipeline](pipeline-overview.md#choosing-stream-or-batch) for what closing
reaches.

## Streaming: `pipeline.stream`

```python
pipeline.stream(
    source,
    *,
    frame_callback=None,
    split_at=None,
    max_in_flight=None,
    queue_depths=None,
    hardware_decoder=None,
)
```

`source` is a path or URL string, a `cv.create_source` source, or any iterable of frames.
The call returns a generator of `(input, result)` pairs.

- Results come back in source order.
- `max_in_flight` bounds the frames that have been submitted and not yet yielded. The
  default is four per AI core the scheduler holds. That is deeper than both the core count
  and the worker pool, so one frame's host work overlaps another frame's device call, and
  a worker that finishes finds the next frame already queued.
- With `max_in_flight=1` every operator runs on the calling thread, one frame at a time.
  Use it to debug.
- Each time a frame is submitted, every finished result at the head of the queue is
  yielded. On a source slower than the pipeline, such as a live camera, a result trails
  its completion by at most about one source frame.
- The thread that iterates the generator pulls each frame from the source. The rest of the
  pipeline runs on the worker pool.

`split_at` names an operator at which to split the pipeline. That operator and everything
before it run on the iterating thread, once per frame; the rest goes to the worker pool.
The split operator must be a top-level operator of the pipeline (the search does not enter
a nested `op.seq`), it must come before the first `op.load`, and it must not be the last
operator. Otherwise `stream()` raises `ValueError`. Keep `op.letterbox` and `op.resize`
after the split, so that the geometry they record reaches `op.to_image_space()`.

`frame_callback(frame)` is called for each frame before inference is submitted. `frame` is
the output of the split operator, or the decoded frame when there is no `split_at`. The
callback runs on the iterating thread, in the frame's critical path: the next frame is not
pulled until it returns. Keep it to a few cheap operations, such as pushing the frame to a
window or onto a queue. Treat `frame` as read-only and copy it if you keep it after the
call, because it can be a view into a decoder buffer that is reused. This is the
low-latency display pattern in [Displaying Results](../../tutorials/pipeline-builder/display.md#show-each-frame-before-its-results).

`queue_depths`, when you pass a list, receives the source's decode queue occupancy after
each pull. `hardware_decoder` is passed to `cv.create_source` when `source` is a path; see
[Hardware Decode](hardware-decode.md).

Break out of the loop to stop early. To stop the stream at a known point, call the
generator's `close()`: it cancels the frames that have not started and waits for the ones
that have.

## Batching: `pipeline.batch`

```python
import cv2

images = [cv2.imread(path) for path in ('a.jpg', 'b.jpg', 'c.jpg', 'd.jpg')]
for image, detections in zip(images, pipeline.batch(images)):
    print(len(detections))
```

`pipeline.batch(*inputs)` takes one list per pipeline input, all of the same length, and
returns a list of results in input order. The items run concurrently on the worker pool. A
model can grow past its cap for the duration of a batch, onto free cores, as far as the
batch is large enough to use them.

- If an item raises, no item that has not started yet starts; the items already running
  finish, and the first failing input's error is raised.
- An operator can call `.batch()` while a frame runs, inside `stream()` or an outer
  `batch()`, for example to classify all of one frame's detections at once. The calling
  worker runs items itself and idle workers join in, so the call cannot deadlock. See
  [Classifying a frame's detections in one batch](../../tutorials/pipeline-builder/cascade-tutorial.md#classifying-a-frames-detections-in-one-batch).
- Do not call `batch()` from two threads at once on the same scheduler when the batches
  share a model. The results stay correct, but one batch can lose its growth budget and
  stay at the model's cap.

## Several streams at once

To run several sources together, build one stream generator per source and hand the list
to the current scheduler. For the same pipeline on every source, stream a
`pipeline.copy()` for each: a copy has its own buffer pools, so the copies can run
concurrently, while the model, cached by path, still shares the same cores. Pipelines that
run different models are streamed directly.

```python
import contextlib

from axelera.runtime import cv, scheduler

sources = [cv.create_source(path) for path in ('cam0.mp4', 'cam1.mp4')]
streams = [pipeline.copy().stream(source) for source in sources]
try:
    for stream_id, image, detections in scheduler.current().as_available(streams):
        if image is None:
            print(f'stream {stream_id} finished')
            continue
        print(stream_id, len(detections))
finally:
    for stream in streams:
        with contextlib.suppress(Exception):
            stream.close()
    for source in sources:
        with contextlib.suppress(Exception):
            source.close()
```

Each stream keeps its own `max_in_flight` window; the scheduler shares the cores between
them. The four methods differ in where the streams run and how you receive the frames:

| Method | Returns | Where the streams run | Frame order |
|---|---|---|---|
| `as_available(streams)` | a generator of `(stream_id, input, result)` | one thread per stream | as they arrive |
| `with_callback(streams, callback)` | `None`, after every stream ends | one thread per stream; `callback` runs on it | as they arrive, per stream |
| `round_robin(streams)` | a generator of `(stream_id, input, result)` | the calling thread, one frame per stream in turn | strict interleave |
| `multistream(streams, *, order='as_available', on_frame=None)` | either of the above | as the method it selects | as the method it selects |

`as_available` sends every frame to your loop, which is the only consumer. Per-stream
threads raise aggregate throughput only when the per-frame work releases the GIL (native or
numpy-heavy code); for a pipeline bound by Python host code they buy latency and fairness.
When a stream ends, it yields `(stream_id, None, None)`. When a stream fails, its error is
raised as soon as it reaches the front of the queue, and frames from other streams not yet
dequeued are dropped. The queue between the stream threads and your loop holds two frames
per stream, so a slow loop holds the streams back.

`with_callback` calls `callback(stream_id, input, result)` on each stream's own thread, so
the callback runs concurrently, one call per stream at a time, and must be thread-safe. It
is the variant whose consumer work runs in parallel across streams. When a stream ends,
the callback gets `(stream_id, None, None)`, or `(stream_id, None, exc)` if it failed. The
first error, from a stream or from the callback, stops the other streams and is raised
when they have all finished.

`round_robin` pulls one frame from each stream in turn on the calling thread, so the
streams never overlap and the wall time is the sum of every stream's per-frame time. Use it
only when a strict, repeatable interleave matters more than throughput. An exhausted
stream yields `(stream_id, None, None)` once; a failing one yields `(stream_id, None, exc)`,
and the error is raised after the remaining streams have delivered all their frames.

`multistream` selects among them: `order` is `'as_available'` or `'round_robin'`, and
`on_frame`, when given, is a callback with the same arguments as `with_callback`'s. With
`order='round_robin'` and `on_frame` set, the callback runs on the calling thread.

Stream threads check for teardown only between frames, so a source that blocks for ever,
such as a camera that stops sending, is not interrupted. `with_callback` then blocks your
call; `as_available` waits at most 5 seconds for such a thread when its generator closes.
Add your own stop condition, or a bounded source, if you need to stop.

Two examples show complete programs: `multipipeline_decoded_tee.py` (one pipeline copied
per source, with a display tee) and `multipipeline_multimodel.py` (five pipelines with
five different models on one set of cores), both in the
[Pipeline Builder examples](../../../examples/pipeline_builder/README.md).

## Cores held elsewhere, and cores that stop answering

When another process holds some of the AI cores, the scheduler runs on the rest and logs a
warning saying how many cores of each device it could not get.
`Scheduler.cores_held_elsewhere` lists them as `(device, count)` pairs, so an application
can report what it got. They are counts, not core numbers: the runtime picks which core a
connection gets, so which ones the other process holds is not known. A core this process
itself left behind (see below) is reported as this process's, not counted here.

```python
s = scheduler.current()
if s.cores_held_elsewhere:
    print('running without', s.cores_held_elsewhere)
```

Each device call is bounded. A call whose completion has not arrived after
`device_timeout` seconds fails its frame with `scheduler.DeviceTimeoutError` (a
`RuntimeError` and a `TimeoutError`) and logs an error naming the device, the core and the
time waited. That core is dropped, so later frames run on the cores that still answer.

- `stream()` skips such a frame and goes on, and raises `RuntimeError` at its end if no
  core is left or no frame came back (a still image whose one frame timed out). A direct
  call and `batch()` raise the error.
- The frame's buffers (its arrays, and the dmabufs of an `op.load` model) are not reused
  until the call's late completion arrives, since the device may still write into them. A
  caller that passes dmabuf fds to `Scheduler.exec_model` itself must keep their owners
  alive (see its `Raises:`).
- A scheduler closed while such a call is still on the chip keeps that core, and its
  runtime context, until the process exits.
- On axelera-runtime 1.10 this bound is the only thing that ends a hung device call.

The bound runs from the call's submission, and each core takes two calls at a time, so it
also covers the call queued ahead: set it above twice the slowest call. It is 10 seconds
unless the scheduler is created with another (`math.inf` for no bound; `None` is the
default):

```python
with scheduler.create(device_timeout=2.0):
    for img, result in pipeline.stream('clip.mp4'):
        ...
```

## Reading the scheduler's load

`Scheduler.load()` returns a snapshot of the frames in flight on each core and the frames
waiting for one. It never connects to a device and never changes the scheduling, so you
can sample it from another thread while a pipeline runs:

```python
import threading
import time

from axelera.runtime import scheduler

with scheduler.create(devices='0') as sched:
    done = threading.Event()

    def sample():
        while not done.wait(1.0):
            load = sched.load()
            print(f'in flight {load.in_flight}, waiting {load.waiting}')

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        for image, detections in pipeline.stream('clip.mp4'):
            pass
    finally:
        done.set()
        sampler.join()
```

Keep a reference to the scheduler, as here: a thread you start yourself does not see the
scheduler of a `with scheduler.create()` block, and `scheduler.current()` on it returns
the process default instead.

`SchedulerLoad` has:

- `cores`: one `CoreLoad` per core the scheduler holds, free ones included, ordered by
  device and index. Cores running one multi-core model together are one entry. Empty until
  the scheduler connects.
- `waiting_by_model`: frames blocked waiting for a core, by model path. Models with none
  waiting are absent.
- `in_flight` and `waiting`: the totals of the two.

`CoreLoad` has `device`, `index`, `model` (the model path, `''` while the core is free),
`in_flight` (at most two, the depth the scheduler keeps per core) and `width` (adjacent
cores this entry covers). A frame that `stream()` has queued for the worker pool and that
no worker has started is in neither count.

Read the counts together. Cores full and frames waiting means the device is the
bottleneck. Frames in flight that do not return mean a stall, which `device_timeout` ends
by dropping the core. Nothing in flight means the
pipeline is starved by its source or by host work; the
[Profiling](../../tutorials/pipeline-builder/profiling.md) tutorial shows how to find which.
